import Foundation
import simd

/// Sun and sky visibility on building walls, roofs and instances, worked out on the phone from the
/// area's own shells (the recipe ships no per-vertex light). A port of
/// `tools/skill-tiles/light_bake.py`:
///
/// - a 0.5 m height field of the tallest shell surface per cell (roof triangles interpolated, walls
///   drawn as their edges) plus tree canopies, each cell remembering which building wrote it;
/// - sun: march from 0.35 m off the surface toward the ground shadows' stretched sun with a widening
///   penumbra; cells of the vertex's own building are ignored, so a sunlit wall never shadows itself;
/// - sky: the open fraction over 8 horizon directions out to 30 m, weighted toward the normal.
///
/// Results go where the shader already reads them: shell vertex `pad` (low byte sun, high byte sky)
/// and instance `pad` (sun) plus flag bits 2-7 (sky). Known gaps: big walls are lit per corner (the
/// recipe keeps the reference triangle counts, so walls are not subdivided as the offline bake did),
/// and buildings in the neighbouring area do not cast into this one.
public nonisolated enum ZuriShellLight {
    public static let cell: Float = 0.5
    public static let stretch: Float = 1.7
    /// The ground shadows' sun (`ground.SUN_INTERNAL`).
    public static let sun = simd_normalize(SIMD3<Float>(-0.5, -0.45, 0.75))
    public static let canopy: [String: (height: Float, radius: Float)] = [
        "tree_puff": (5.5, 2.8), "tree_puff_hi": (5.5, 2.8), "tree_tiered": (5.0, 3.2), "tree_cypress": (4.5, 1.0),
        "tree_palm": (8.2, 2.6), "tree_palm_b": (8.2, 2.6), "bush": (0.6, 0.9),
        "bush_thicket_a": (1.8, 2.2), "bush_thicket_b": (1.5, 2.0), "bush_thicket_c": (2.1, 2.4),
        "bush_mangrove": (3.2, 2.8),
    ]

    /// Height field over the area. `owner` is the building id of the tallest writer; -1 nothing,
    /// trees are -(10 + instance index).
    public nonisolated struct Field {
        public let n: Int
        public let originX: Float, originY: Float
        public var height: [Float]
        public var owner: [Int32]
        public var top: Float = -1000

        @inline(__always) public func index(_ x: Float, _ y: Float) -> Int {
            let ix = min(max(Int((x - originX) / ZuriShellLight.cell), 0), n - 1)
            let iy = min(max(Int((y - originY) / ZuriShellLight.cell), 0), n - 1)
            return iy * n + ix
        }

        @inline(__always) public mutating func write(_ ix: Int, _ iy: Int, _ z: Float, _ id: Int32) {
            guard ix >= 0, iy >= 0, ix < n, iy < n else { return }
            let k = iy * n + ix
            if z > height[k] { height[k] = z; owner[k] = id }
        }
        public init(n: Int, originX: Float, originY: Float, height: [Float], owner: [Int32], top: Float = -1000) { self.n = n; self.originX = originX; self.originY = originY; self.height = height; self.owner = owner; self.top = top }
    }

    /// Bakes sun and sky into the shell vertices `[shellBase, vertexCount)` and every instance.
    public static func bake(vertices: UnsafeMutableRawBufferPointer, indices: UnsafeRawBufferPointer,
                     shellBase: Int, vertexCount: Int, groundIndexCount: Int, indexCount: Int,
                     instances: inout Data, modules: [DioramaBakedTile.ModuleRange], halfX: Float, halfY: Float) {
        let stride = DioramaBakedTile.vertexStride
        let count = vertexCount - shellBase
        guard count > 0 else { return }

        // Positions (cm -> m) and normals of the shells.
        var position = [SIMD3<Float>](repeating: .zero, count: count)
        var normal = [SIMD3<Float>](repeating: .zero, count: count)
        for k in 0..<count {
            let o = (shellBase + k) * stride
            position[k] = SIMD3(Float(vertices.loadUnaligned(fromByteOffset: o, as: Int16.self)),
                                Float(vertices.loadUnaligned(fromByteOffset: o + 2, as: Int16.self)),
                                Float(vertices.loadUnaligned(fromByteOffset: o + 4, as: Int16.self))) * (vertices.load(fromByteOffset: o + 13, as: UInt8.self) & 128 != 0 ? 0.02 : 0.01)
            normal[k] = octDecode(Float(vertices.load(fromByteOffset: o + 6, as: Int8.self)) / 127,
                                  Float(vertices.load(fromByteOffset: o + 7, as: Int8.self)) / 127)
        }

        // Buildings: vertices joined by shared triangles and by identical positions.
        var parent = [Int32](0..<Int32(count))
        func find(_ a: Int32) -> Int32 {
            var a = a
            while parent[Int(a)] != a { parent[Int(a)] = parent[Int(parent[Int(a)])]; a = parent[Int(a)] }
            return a
        }
        func union(_ a: Int32, _ b: Int32) {
            let ra = find(a), rb = find(b)
            if ra != rb { parent[Int(max(ra, rb))] = min(ra, rb) }
        }
        var weld: [UInt64: Int32] = [:]
        weld.reserveCapacity(count / 3)
        for k in 0..<count {
            let o = (shellBase + k) * stride
            let key = UInt64(vertices.loadUnaligned(fromByteOffset: o, as: UInt16.self))
                | UInt64(vertices.loadUnaligned(fromByteOffset: o + 2, as: UInt16.self)) << 16
                | UInt64(vertices.loadUnaligned(fromByteOffset: o + 4, as: UInt16.self)) << 32
            if let first = weld[key] { union(first, Int32(k)) } else { weld[key] = Int32(k) }
        }
        let triangleCount = (indexCount - groundIndexCount) / 3
        var triangles = [SIMD3<Int32>](repeating: .zero, count: triangleCount)
        for t in 0..<triangleCount {
            let o = (groundIndexCount + t * 3) * 4
            let a = Int32(Int(indices.loadUnaligned(fromByteOffset: o, as: UInt32.self)) - shellBase)
            let b = Int32(Int(indices.loadUnaligned(fromByteOffset: o + 4, as: UInt32.self)) - shellBase)
            let c = Int32(Int(indices.loadUnaligned(fromByteOffset: o + 8, as: UInt32.self)) - shellBase)
            guard a >= 0, b >= 0, c >= 0, Int(a) < count, Int(b) < count, Int(c) < count else { continue }
            triangles[t] = SIMD3(a, b, c)
            union(a, b); union(a, c)
        }
        var own = [Int32](repeating: 0, count: count)
        for k in 0..<count { own[k] = find(Int32(k)) }

        // Height field: the tallest surface per cell.
        let margin: Float = 4
        let extent = max(halfX, halfY) + margin
        let n = Int((2 * extent / cell).rounded(.up))
        var field = Field(n: n, originX: -extent, originY: -extent,
                          height: [Float](repeating: -1000, count: n * n), owner: [Int32](repeating: -1, count: n * n))
        let inv = 1 / cell
        for t in triangles where t != .zero {
            let p0 = position[Int(t.x)], p1 = position[Int(t.y)], p2 = position[Int(t.z)]
            let id = own[Int(t.x)]
            let area = (p1.x - p0.x) * (p2.y - p0.y) - (p2.x - p0.x) * (p1.y - p0.y)
            if abs(area) > 0.02 {
                // Roofs and slopes: every cell centre inside the triangle, height interpolated.
                let x0 = Int(((min(p0.x, p1.x, p2.x) - field.originX) * inv).rounded(.down))
                let x1 = Int(((max(p0.x, p1.x, p2.x) - field.originX) * inv).rounded(.down))
                let y0 = Int(((min(p0.y, p1.y, p2.y) - field.originY) * inv).rounded(.down))
                let y1 = Int(((max(p0.y, p1.y, p2.y) - field.originY) * inv).rounded(.down))
                let zLo = min(p0.z, p1.z, p2.z), zHi = max(p0.z, p1.z, p2.z)
                let ia = 1 / area
                guard x1 >= 0, y1 >= 0, x0 < n, y0 < n else { continue }
                for iy in max(y0, 0)...min(y1, n - 1) {
                    let cy = field.originY + (Float(iy) + 0.5) * cell
                    for ix in max(x0, 0)...min(x1, n - 1) {
                        let cx = field.originX + (Float(ix) + 0.5) * cell
                        let w0 = ((p1.x - cx) * (p2.y - cy) - (p2.x - cx) * (p1.y - cy)) * ia
                        let w1 = ((p2.x - cx) * (p0.y - cy) - (p0.x - cx) * (p2.y - cy)) * ia
                        let w2 = 1 - w0 - w1
                        guard w0 >= -0.01, w1 >= -0.01, w2 >= -0.01 else { continue }
                        let z = min(max(w0 * p0.z + w1 * p1.z + w2 * p2.z, zLo), zHi)
                        field.write(ix, iy, z, id)
                    }
                }
            } else {
                // Walls stand on their footprint edge: draw the three edges.
                for (a, b) in [(p0, p1), (p1, p2), (p2, p0)] {
                    let length = simd_length(SIMD2(b.x - a.x, b.y - a.y))
                    let steps = max(Int(length / (cell * 0.5)), 1)
                    for s in 0...steps {
                        let f = Float(s) / Float(steps)
                        let p = a + (b - a) * f
                        field.write(Int(((p.x - field.originX) * inv).rounded(.down)),
                                    Int(((p.y - field.originY) * inv).rounded(.down)), max(a.z, b.z), id)
                    }
                }
            }
        }

        // Tree canopies, from the instances.
        let instanceStride = DioramaBakedTile.instanceStride
        let instanceCount = instances.count / instanceStride
        var instanceModule = [String](repeating: "", count: instanceCount)
        for m in modules {
            let base = String(m.name.split(separator: "@").first ?? Substring(m.name))
            for k in m.first..<min(m.first + m.count, instanceCount) { instanceModule[k] = base }
        }
        instances.withUnsafeBytes { raw in
            for k in 0..<instanceCount {
                guard let tree = canopy[instanceModule[k]] else { continue }
                let o = k * instanceStride
                let p = SIMD3(raw.loadUnaligned(fromByteOffset: o, as: Float.self),
                              raw.loadUnaligned(fromByteOffset: o + 4, as: Float.self),
                              raw.loadUnaligned(fromByteOffset: o + 8, as: Float.self))
                let scale = Float(raw.loadUnaligned(fromByteOffset: o + 16, as: Float16.self))
                let r = tree.radius * 0.75 * scale, top = p.z + tree.height * 0.85 * scale
                let id = Int32(-(10 + k))
                let x0 = Int(((p.x - r - field.originX) * inv).rounded(.down)), x1 = Int(((p.x + r - field.originX) * inv).rounded(.down))
                let y0 = Int(((p.y - r - field.originY) * inv).rounded(.down)), y1 = Int(((p.y + r - field.originY) * inv).rounded(.down))
                guard x1 >= 0, y1 >= 0, x0 < n, y0 < n else { continue }
                for iy in max(y0, 0)...min(y1, n - 1) {
                    let dy = field.originY + (Float(iy) + 0.5) * cell - p.y
                    for ix in max(x0, 0)...min(x1, n - 1) {
                        let dx = field.originX + (Float(ix) + 0.5) * cell - p.x
                        if dx * dx + dy * dy <= r * r { field.write(ix, iy, top, id) }
                    }
                }
            }
        }
        field.top = field.height.max() ?? 0

        // Shell vertices, in parallel chunks. The march reads the field through raw pointers: in an
        // unoptimised (debug) build every Array subscript is a full function call with retain and
        // bounds check, which made this stage many times slower on the phone.
        let chunk = 4096
        let chunks = (count + chunk - 1) / chunk
        let frozen = field
        let sunSteps = steps, skyDirs = skyDirections, skyDist = skyDistances
        frozen.height.withUnsafeBufferPointer { heightBuffer in
        frozen.owner.withUnsafeBufferPointer { ownerBuffer in
        sunSteps.withUnsafeBufferPointer { stepBuffer in
        skyDirs.withUnsafeBufferPointer { dirBuffer in
        skyDist.withUnsafeBufferPointer { distBuffer in
            let view = FieldView(height: heightBuffer.baseAddress!, owner: ownerBuffer.baseAddress!, n: frozen.n,
                                 originX: frozen.originX, originY: frozen.originY, top: frozen.top,
                                 steps: stepBuffer.baseAddress!, stepCount: stepBuffer.count,
                                 directions: dirBuffer.baseAddress!, directionCount: dirBuffer.count,
                                 distances: distBuffer.baseAddress!, distanceCount: distBuffer.count,
                                 runLength: runLength, runDirection: runDirection)
            position.withUnsafeBufferPointer { pos in
                normal.withUnsafeBufferPointer { nrm in
                    own.withUnsafeBufferPointer { me in
                        let target = vertices
                        DispatchQueue.concurrentPerform(iterations: chunks) { c in
                            for k in (c * chunk)..<min(count, (c + 1) * chunk) {
                                let (s, sky) = view.visibility(pos[k], nrm[k], me[k])
                                let o = (shellBase + k) * stride + 14
                                target.storeBytes(of: UInt8((s * 255).rounded()), toByteOffset: o, as: UInt8.self)
                                target.storeBytes(of: UInt8((sky * 255).rounded()), toByteOffset: o + 1, as: UInt8.self)
                            }
                        }
                    }
                }
            }

            // Instances: sampled where the module faces, as the offline bake did. The module kind is
            // worked out once per module, not once per instance.
            var facadeModule = [Bool](repeating: false, count: modules.count)
            var tallModule = [Bool](repeating: false, count: modules.count)
            var moduleOf = [Int32](repeating: -1, count: instanceCount)
            for (index, m) in modules.enumerated() {
                let base = String(m.name.split(separator: "@").first ?? Substring(m.name))
                facadeModule[index] = ["window", "door", "shop_shutter", "gate", "sat_dish"].contains(where: { base.hasPrefix($0) })
                tallModule[index] = base.hasPrefix("tree") || base.hasPrefix("palm")
                for k in m.first..<min(m.first + m.count, instanceCount) { moduleOf[k] = Int32(index) }
            }
            instances.withUnsafeMutableBytes { raw in
                for k in 0..<instanceCount {
                    let o = k * instanceStride
                    // Codes 61/62 = building part / tilted wall assembly (pad holds its lean), not light.
                    let code = raw.load(fromByteOffset: o + 22, as: UInt8.self) >> 2
                    if code == 61 || code == 62 { continue }
                    let p = SIMD3(raw.loadUnaligned(fromByteOffset: o, as: Float.self),
                                  raw.loadUnaligned(fromByteOffset: o + 4, as: Float.self),
                                  raw.loadUnaligned(fromByteOffset: o + 8, as: Float.self))
                    let yaw = raw.loadUnaligned(fromByteOffset: o + 12, as: Float.self)
                    let scale = Float(raw.loadUnaligned(fromByteOffset: o + 16, as: Float16.self))
                    let mi = Int(moduleOf[k])
                    var at = p, facing = SIMD3<Float>(0, 0, 1)
                    if mi >= 0, facadeModule[mi] {
                        facing = SIMD3(sin(yaw), -cos(yaw), 0)
                        at = p + facing * 0.1 + SIMD3(0, 0, 0.7 * scale)
                    } else {
                        at = p + SIMD3(0, 0, (mi >= 0 && tallModule[mi] ? 3.0 : 0.8) * scale)
                    }
                    let (s, sky) = view.visibility(at, facing, Int32(-(10 + k)))
                    raw.storeBytes(of: UInt8((s * 255).rounded()), toByteOffset: o + 23, as: UInt8.self)
                    let flags = raw.load(fromByteOffset: o + 22, as: UInt8.self) & 0b11
                    let skyCode = UInt8((sky * 63).rounded())
                    raw.storeBytes(of: flags | ((skyCode >= 61 ? 63 : skyCode) << 2), toByteOffset: o + 22, as: UInt8.self)
                }
            }
        }
        }
        }
        }
        }
    }

    /// The frozen height field and march tables as raw pointers (valid only inside `bake`).
    public nonisolated struct FieldView: @unchecked Sendable {
        public let height: UnsafePointer<Float>
        public let owner: UnsafePointer<Int32>
        public let n: Int
        public let originX: Float, originY: Float, top: Float
        public let steps: UnsafePointer<Float>, stepCount: Int
        public let directions: UnsafePointer<SIMD2<Float>>, directionCount: Int
        public let distances: UnsafePointer<Float>, distanceCount: Int
        public let runLength: Float
        public let runDirection: SIMD2<Float>

        @inline(__always) public func index(_ x: Float, _ y: Float) -> Int {
            var ix = Int((x - originX) * 2), iy = Int((y - originY) * 2)   // cell is 0.5 m
            if ix < 0 { ix = 0 } else if ix >= n { ix = n - 1 }
            if iy < 0 { iy = 0 } else if iy >= n { iy = n - 1 }
            return iy * n + ix
        }

        /// Sun and sky visibility (0...1) at `p` facing `nrm`; cells written by `me` are ignored.
        public func visibility(_ p: SIMD3<Float>, _ nrm: SIMD3<Float>, _ me: Int32) -> (Float, Float) {
            let x0 = p.x + nrm.x * 0.35, y0 = p.y + nrm.y * 0.35
            let z0 = p.z + max(nrm.z, 0) * 0.35 + 0.05
            let limit = top + 2
            var occlusion: Float = 0
            var i = 0
            while i < stepCount {
                let s = steps[i]
                i += 1
                let z = z0 + s / runLength
                if z > limit || occlusion >= 0.999 { break }
                let k = index(x0 + runDirection.x * s, y0 + runDirection.y * s)
                if owner[k] == me { continue }
                let penumbra = 0.25 + 0.05 * s
                let o = (height[k] - z) / penumbra * 0.5 + 0.5
                if o > occlusion { occlusion = min(o, 1) }
            }

            let nxy = (nrm.x * nrm.x + nrm.y * nrm.y).squareRoot()
            let inv = 1 / max(nxy, 1e-6)
            let ndx = nrm.x * inv, ndy = nrm.y * inv
            var num: Float = 0, den: Float = 0
            var d = 0
            while d < directionCount {
                let dir = directions[d]
                d += 1
                var tangent: Float = 0
                var j = 0
                while j < distanceCount {
                    let s = distances[j]
                    j += 1
                    let k = index(x0 + dir.x * s, y0 + dir.y * s)
                    if owner[k] == me { continue }
                    let t = (height[k] - z0) / s
                    if t > tangent { tangent = t }
                }
                // 1 - sin(atan(t)) without the trigonometry.
                let open = 1 - tangent / (1 + tangent * tangent).squareRoot()
                let w = max(ndx * dir.x + ndy * dir.y, 0) * nxy + (1 - nxy)
                num += w * open; den += w
            }
            var sky = num / max(den, 1e-6)
            sky += (1 - sky) * min(max(nrm.z, 0), 1) * 0.6
            return (1 - occlusion, min(max(sky, 0), 1))
        }
        public init(height: UnsafePointer<Float>, owner: UnsafePointer<Int32>, n: Int, originX: Float, originY: Float, top: Float, steps: UnsafePointer<Float>, stepCount: Int, directions: UnsafePointer<SIMD2<Float>>, directionCount: Int, distances: UnsafePointer<Float>, distanceCount: Int, runLength: Float, runDirection: SIMD2<Float>) { self.height = height; self.owner = owner; self.n = n; self.originX = originX; self.originY = originY; self.top = top; self.steps = steps; self.stepCount = stepCount; self.directions = directions; self.directionCount = directionCount; self.distances = distances; self.distanceCount = distanceCount; self.runLength = runLength; self.runDirection = runDirection }
    }

    public static let runLength: Float = simd_length(SIMD2(sun.x, sun.y)) / sun.z * stretch
    public static let runDirection = simd_normalize(SIMD2(sun.x, sun.y))
    public static let steps: [Float] = {
        var s: [Float] = []
        var v: Float = 0.3
        while v < 12 { s.append(v); v += 0.3 }
        v = 12; while v < 40 { s.append(v); v += 0.8 }
        v = 40; while v < 85 * 1.6 { s.append(v); v += 2 }
        return s
    }()
    private static let skyDirections: [SIMD2<Float>] = (0..<8).map { SIMD2(cos(Float($0) * .pi / 4), sin(Float($0) * .pi / 4)) }
    private static let skyDistances: [Float] = [0.6, 1.2, 2.4, 4.5, 8.0, 14.0, 22.0, 30.0]

    @inline(__always)
    private static func octDecode(_ x: Float, _ y: Float) -> SIMD3<Float> {
        var v = SIMD3<Float>(x, y, 1 - abs(x) - abs(y))
        if v.z < 0 {
            let sx: Float = v.x >= 0 ? 1 : -1, sy: Float = v.y >= 0 ? 1 : -1
            let ox = (1 - abs(v.y)) * sx, oy = (1 - abs(v.x)) * sy
            v.x = ox; v.y = oy
        }
        let l = simd_length(v)
        return l > 0 ? v / l : SIMD3(0, 0, 1)
    }
}
