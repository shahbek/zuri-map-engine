import Foundation
import Metal
import simd

/// One static scenery tile baked offline by the stylized-map-renderer skill (`tools/skill-tiles/bake.py`).
///
/// Everything that used to be generated on the phone (ground, roads, buildings, trees, props) arrives
/// finished: one merged mesh, an instance table into the shared module library, a light map holding
/// the baked soft shadows and the night light pools, and the ground surface heights that landmarks
/// sit on. Lighting is fixed, so the phone only draws.
public nonisolated struct DioramaBakedTile: Sendable {
    public nonisolated struct ModuleRange: Sendable {
        public let name: String
        public let first: Int
        public let count: Int
        public init(name: String, first: Int, count: Int) { self.name = name; self.first = first; self.count = count }
    }

    /// A run of triangles inside one cell of the tile (ground or building shells), drawn only when
    /// its box is in view. Indices are reordered by cell at load, so a run is contiguous.
    public nonisolated struct Chunk: Sendable {
        public let indexStart: Int
        public let indexCount: Int
        public let minimum: SIMD3<Float>
        public let maximum: SIMD3<Float>
        public let shell: Bool
        public init(indexStart: Int, indexCount: Int, minimum: SIMD3<Float>, maximum: SIMD3<Float>, shell: Bool) { self.indexStart = indexStart; self.indexCount = indexCount; self.minimum = minimum; self.maximum = maximum; self.shell = shell }
    }

    /// Focus grid (the 16-bit mask): about 150 m, shared with the overview city.
    public static let chunkCells = 4
    /// Frustum grid. Four leaves inside each focus cell, about 75 m, so a pitched view
    /// drops the buildings beside and behind the camera instead of a whole 150 m block.
    public static let cullCells = 8

    public let tile: DioramaTileID
    /// File version: 3 carries baked sun/sky visibility on building shells and instances; 4 is the
    /// same payload compressed with LZMA2 (.xz) instead of DEFLATE, half the size.
    public let version: Int
    public let halfX: Float
    public let halfY: Float
    public let vertexCount: Int
    public let indexCount: Int
    public let vertices: Data
    public let indices: Data
    public let modules: [ModuleRange]
    public let instanceCount: Int
    public let instances: Data
    public let glows: [SIMD4<Float>]
    public let lightSize: Int
    public let light: Data
    public let heightSize: Int
    public let heights: [Float]
    /// First building-shell vertex; vertices before it are ground.
    public let shellBase: Int
    /// Indices before this are ground triangles, the rest building shells.
    public let groundIndexCount: Int
    /// Shell vertex extras (corner-bevel attributes), `extraStride` bytes per vertex from `shellBase`.
    public let extras: Data
    /// Ground chunks first, then shell chunks (frustum culled per chunk).
    public let chunks: [Chunk]

    public static let vertexStride = 16
    public static let instanceStride = 24
    public static let extraStride = 16

    /// Every area the map may show: the areas shipped as `.zrt` recipes and expanded on the phone
    /// (`ZuriRecipeTiles`). Nothing is downloaded and no finished `.zbt` areas ship any more.
    public static var available: Set<DioramaTileID> { ZuriRecipeTiles.shared.available }

    /// Reorders the ground and shell triangles by `chunkCells` x `chunkCells` cell (triangle centre)
    /// and returns one chunk per non-empty cell with its exact bounds. A pitched view then skips the
    /// parts of a tile behind or beside the camera instead of drawing the whole tile.
    public static func chunked(indices: Data, vertices: Data, vertexCount: Int, shellBase: Int, groundIndexCount: Int,
                        halfX: Float, halfY: Float) -> (Data, [Chunk]) {
        let triangles = indices.count / 12
        guard triangles > 0, halfX > 0, halfY > 0 else { return (indices, []) }
        let n = cullCells
        let cells = n * n
        var output = Data(count: indices.count)
        var chunks: [Chunk] = []
        // Typed pointers and scalar maths only: in the unoptimised test build every Array subscript,
        // SIMD operation and Range step is a full function call, which made this stage take ~1.5 s.
        let last = max(vertexCount - 1, 0)
        let sx = Float(n) / (2 * halfX), sy = Float(n) / (2 * halfY)
        let counts = UnsafeMutablePointer<Int>.allocate(capacity: cells)
        let fill = UnsafeMutablePointer<Int>.allocate(capacity: cells)
        let bounds = UnsafeMutablePointer<Float>.allocate(capacity: cells * 6)
        let cellOf = UnsafeMutablePointer<Int32>.allocate(capacity: triangles)
        defer { counts.deallocate(); fill.deallocate(); bounds.deallocate(); cellOf.deallocate() }
        indices.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            vertices.withUnsafeBytes { (vraw: UnsafeRawBufferPointer) in
                output.withUnsafeMutableBytes { (out: UnsafeMutableRawBufferPointer) in
                    let src = raw.baseAddress!.assumingMemoryBound(to: UInt32.self)
                    let dst = out.baseAddress!.assumingMemoryBound(to: UInt32.self)
                    let pos = vraw.baseAddress!.assumingMemoryBound(to: Int16.self)   // 8 per vertex
                    let groundTriangles = groundIndexCount / 3
                    var cursor = 0
                    var pass = 0
                    while pass < 2 {
                        let lo = pass == 0 ? 0 : groundTriangles
                        let hi = pass == 0 ? groundTriangles : triangles
                        let shell = pass == 1
                        pass += 1
                        if lo >= hi { continue }
                        let unit: Float = shell && shellBase < vertexCount && vraw[shellBase * 16 + 13] & 128 != 0 ? 0.02 : 0.01
                        var c = 0
                        while c < cells {
                            counts[c] = 0
                            bounds[c * 6] = .greatestFiniteMagnitude; bounds[c * 6 + 1] = .greatestFiniteMagnitude; bounds[c * 6 + 2] = .greatestFiniteMagnitude
                            bounds[c * 6 + 3] = -.greatestFiniteMagnitude; bounds[c * 6 + 4] = -.greatestFiniteMagnitude; bounds[c * 6 + 5] = -.greatestFiniteMagnitude
                            c += 1
                        }
                        var t = lo
                        while t < hi {
                            var a = Int(src[t * 3]), b = Int(src[t * 3 + 1]), d = Int(src[t * 3 + 2])
                            if a > last { a = last }
                            if b > last { b = last }
                            if d > last { d = last }
                            let x = (Float(pos[a * 8]) + Float(pos[b * 8]) + Float(pos[d * 8])) * (unit / 3)
                            let y = (Float(pos[a * 8 + 1]) + Float(pos[b * 8 + 1]) + Float(pos[d * 8 + 1])) * (unit / 3)
                            var cx = Int((x + halfX) * sx), cy = Int((y + halfY) * sy)
                            if cx < 0 { cx = 0 } else if cx > n - 1 { cx = n - 1 }
                            if cy < 0 { cy = 0 } else if cy > n - 1 { cy = n - 1 }
                            let cell = cy * n + cx
                            cellOf[t] = Int32(cell)
                            counts[cell] += 1
                            t += 1
                        }
                        var running = cursor
                        c = 0
                        while c < cells { fill[c] = running; running += counts[c] * 3; c += 1 }
                        t = lo
                        while t < hi {
                            let cell = Int(cellOf[t])
                            let at = fill[cell]
                            let bb = cell * 6
                            var k = 0
                            while k < 3 {
                                let i = src[t * 3 + k]
                                dst[at + k] = i
                                var v = Int(i)
                                if v > last { v = last }
                                let px = Float(pos[v * 8]) * unit, py = Float(pos[v * 8 + 1]) * unit, pz = Float(pos[v * 8 + 2]) * unit
                                if px < bounds[bb] { bounds[bb] = px }
                                if py < bounds[bb + 1] { bounds[bb + 1] = py }
                                if pz < bounds[bb + 2] { bounds[bb + 2] = pz }
                                if px > bounds[bb + 3] { bounds[bb + 3] = px }
                                if py > bounds[bb + 4] { bounds[bb + 4] = py }
                                if pz > bounds[bb + 5] { bounds[bb + 5] = pz }
                                k += 1
                            }
                            fill[cell] = at + 3
                            t += 1
                        }
                        c = 0
                        var start = cursor
                        while c < cells {
                            let count = counts[c]
                            if count > 0 {
                                let bb = c * 6
                                let minimum = SIMD3<Float>(bounds[bb] - 0.5, bounds[bb + 1] - 0.5, bounds[bb + 2] - 0.5)
                                let maximum = SIMD3<Float>(bounds[bb + 3] + 0.5, bounds[bb + 4] + 0.5, bounds[bb + 5] + 0.5)
                                chunks.append(Chunk(indexStart: start, indexCount: count * 3, minimum: minimum, maximum: maximum, shell: shell))
                            }
                            start += count * 3
                            c += 1
                        }
                        cursor = running
                    }
                }
            }
        }
        return (output, chunks)
    }

    /// A cached area whose shell bins are still the old ~150 m grid.
    public var cullIsCoarse: Bool {
        for chunk in chunks where chunk.shell {
            if chunk.maximum.x - chunk.minimum.x > 120 || chunk.maximum.y - chunk.minimum.y > 120 { return true }
        }
        return false
    }

    /// Same mesh, indices regrouped onto `cullCells` so the draw can reject smaller off-screen pieces.
    public func withFinerCull() -> DioramaBakedTile {
        let (sorted, finer) = Self.chunked(indices: indices, vertices: vertices, vertexCount: vertexCount, shellBase: shellBase,
                                           groundIndexCount: groundIndexCount, halfX: halfX, halfY: halfY)
        return DioramaBakedTile(tile: tile, version: version, halfX: halfX, halfY: halfY,
            vertexCount: vertexCount, indexCount: indexCount, vertices: vertices, indices: sorted, modules: modules,
            instanceCount: instanceCount, instances: instances, glows: glows, lightSize: lightSize, light: light,
            heightSize: heightSize, heights: heights, shellBase: shellBase, groundIndexCount: groundIndexCount,
            extras: extras, chunks: finer)
    }

    /// A shared-storage Metal buffer holding `data` (at least 16 bytes, Metal rejects empty buffers).
    public static func buffer(_ device: MTLDevice, _ data: Data) -> MTLBuffer? {
        guard !data.isEmpty else { return device.makeBuffer(length: 16, options: .storageModeShared) }
        return data.withUnsafeBytes { raw -> MTLBuffer? in
            guard let base = raw.baseAddress else { return nil }
            return device.makeBuffer(bytes: base, length: raw.count, options: .storageModeShared)
        }
    }

    /// The light map (R baked ground shadow, GBA night light pools) as a mipmapped texture.
    public func makeLightTexture(device: MTLDevice) -> MTLTexture? {
        let size = max(lightSize, 1)
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: size, height: size, mipmapped: true)
        descriptor.usage = [.shaderRead]
        descriptor.storageMode = .shared
        guard let texture = device.makeTexture(descriptor: descriptor), light.count >= size * size * 4 else { return nil }
        light.withUnsafeBytes { raw in
            if let base = raw.baseAddress {
                texture.replace(region: MTLRegionMake2D(0, 0, size, size), mipmapLevel: 0, withBytes: base, bytesPerRow: size * 4)
            }
        }
        if let queue = ZuriGPU.sharedQueue(for: device), let command = queue.makeCommandBuffer(), let blit = command.makeBlitCommandEncoder() {
            blit.generateMipmaps(for: texture); blit.endEncoding(); command.commit()
        }
        return texture
    }

    /// Ground surface height (m) at a tile-local point, bilinear over the baked grid. Nil outside the tile.
    public func height(at p: SIMD2<Double>) -> Double? {
        guard heightSize >= 2, abs(p.x) <= Double(halfX) + 0.01, abs(p.y) <= Double(halfY) + 0.01 else { return nil }
        let n = Double(heightSize - 1)
        let fx = (p.x + Double(halfX)) / (2 * Double(halfX)) * n
        let fy = (Double(halfY) - p.y) / (2 * Double(halfY)) * n
        let c = min(max(Int(floor(fx)), 0), heightSize - 2), r = min(max(Int(floor(fy)), 0), heightSize - 2)
        let tx = min(max(fx - Double(c), 0), 1), ty = min(max(fy - Double(r), 0), 1)
        func h(_ col: Int, _ row: Int) -> Double { Double(heights[row * heightSize + col]) }
        let top = h(c, r) * (1 - tx) + h(c + 1, r) * tx
        let bottom = h(c, r + 1) * (1 - tx) + h(c + 1, r + 1) * tx
        return top * (1 - ty) + bottom * ty
    }
    public init(tile: DioramaTileID, version: Int, halfX: Float, halfY: Float, vertexCount: Int, indexCount: Int, vertices: Data, indices: Data, modules: [ModuleRange], instanceCount: Int, instances: Data, glows: [SIMD4<Float>], lightSize: Int, light: Data, heightSize: Int, heights: [Float], shellBase: Int, groundIndexCount: Int, extras: Data, chunks: [Chunk]) { self.tile = tile; self.version = version; self.halfX = halfX; self.halfY = halfY; self.vertexCount = vertexCount; self.indexCount = indexCount; self.vertices = vertices; self.indices = indices; self.modules = modules; self.instanceCount = instanceCount; self.instances = instances; self.glows = glows; self.lightSize = lightSize; self.light = light; self.heightSize = heightSize; self.heights = heights; self.shellBase = shellBase; self.groundIndexCount = groundIndexCount; self.extras = extras; self.chunks = chunks }
}

/// Little-endian cursor over a byte buffer; sets `failed` instead of trapping on a short read.
public nonisolated struct DioramaByteReader {
    private let data: Data
    private var offset: Int = 0
    public private(set) var failed: Bool = false

    public init(_ data: Data) { self.data = data }

    private mutating func read<T: FixedWidthInteger>(_ type: T.Type) -> T {
        let size = MemoryLayout<T>.size
        guard offset + size <= data.count else { failed = true; return 0 }
        var value: T = 0
        withUnsafeMutableBytes(of: &value) { target in
            data.copyBytes(to: target, from: (data.startIndex + offset)..<(data.startIndex + offset + size))
        }
        offset += size
        return T(littleEndian: value)
    }

    public mutating func u8() -> UInt8 { read(UInt8.self) }
    public mutating func u32() -> UInt32 { read(UInt32.self) }
    public mutating func i32() -> Int32 { read(Int32.self) }
    public mutating func f32() -> Float { Float(bitPattern: read(UInt32.self)) }
    public mutating func tag() -> String {
        guard let bytes = bytes(4) else { return "" }
        return String(data: bytes, encoding: .ascii) ?? ""
    }
    public mutating func bytes(_ count: Int) -> Data? {
        guard count >= 0, offset + count <= data.count else { failed = true; return nil }
        let slice = data.subdata(in: (data.startIndex + offset)..<(data.startIndex + offset + count))
        offset += count
        return slice
    }
}
