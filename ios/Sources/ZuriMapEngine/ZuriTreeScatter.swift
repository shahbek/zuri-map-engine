import Foundation
import simd

/// Considered tree placement, added when an area is opened (no rebake). Every tree stays an instance
/// of the existing tree modules (puff, tiered, cypress, cone, palms).
///
/// A 2 m occupancy grid is built from the area: building shells and hard ground (roads, pavements,
/// plazas, water, sand) block; land and lawns are open; golf fairways, tees and greens are open play
/// that never takes a tree. Two distance fields then decide where each tree goes and how big it is:
///   - room: distance to the nearest building, road or hard edge. Tall canopy trees only where there
///     is room for their crown (> 9 m), medium trees in 5-9 m, nothing tighter than that.
///   - play: distance to golf play. The golf course gets tree lines along the rough, 5-14 m off each
///     fairway, and nothing on the fairways themselves.
/// On park lawns trees gather in groves under a slow noise, leaving open meadows between them.
/// Spacing grows with the crown so trees never crowd one another.
public nonisolated enum ZuriTreeScatter {
    public static let cell: Float = 2
    public static let maxAdded = 420
    /// No tree within this many metres of water: the shore band is painted as sand and beach.
    public static let shoreClear: Float = 18

    /// Ground patterns that may carry a tree: land grid and foliage beds. Grass stripes (11) are only
    /// ever football pitches and the stadium infield, so they block like hard ground (user 2026-11-17:
    /// no trees on football fields).
    private static let soft: Set<UInt8> = [9, 15]
    /// Of those, lawns (parks) where groves may form.
    private static let grass: Set<UInt8> = [15]
    /// Golf play (fairway, tee, green): open, but never a tree.
    private static let play: UInt8 = 30
    /// Water, pools and the sea: blocked, and the shore band around them stays treeless.
    private static let water: Set<UInt8> = [12, 25, 26]
    /// Sand, beach and pavers never carry a tree.
    private static let sandy: Set<UInt8> = [28, 29]

    /// Appends tree records behind each tree module's range and rewrites the ranges. Returns the new count.
    public static func addTrees(instances: inout Data, count: Int, modules: inout [DioramaBakedTile.ModuleRange],
                         vertices: Data, indices: Data, groundIndexCount: Int, indexCount: Int,
                         heights: [Float], heightSize: Int, halfX: Float, halfY: Float, seed: UInt64) -> Int {
        let stride = DioramaBakedTile.instanceStride
        let vStride = DioramaBakedTile.vertexStride
        guard count > 0, halfX > 0, halfY > 0, instances.count >= count * stride,
              indices.count >= indexCount * 4, heightSize >= 2, heights.count == heightSize * heightSize else { return count }
        var end = 0
        for m in modules {
            guard m.first >= end, m.count >= 0, m.first + m.count <= count else { return count }
            end = m.first + m.count
        }
        let treeModules = modules.indices.filter { modules[$0].name.hasPrefix("tree_") && modules[$0].count > 0 }
        guard !treeModules.isEmpty else { return count }

        // Occupancy grid: 0 unknown (open land outside every surface), 1 soft, 2 grass, 3 blocked, 4 golf play, 5 water or sand.
        let cols = Int(ceil(2 * halfX / cell)), rows = Int(ceil(2 * halfY / cell))
        guard cols > 0, rows > 0, cols * rows < 4_000_000 else { return count }
        var grid = [UInt8](repeating: 0, count: cols * rows)
        let vertexCount = vertices.count / vStride

        vertices.withUnsafeBytes { (vraw: UnsafeRawBufferPointer) in
            indices.withUnsafeBytes { (iraw: UnsafeRawBufferPointer) in
                guard let vb = vraw.baseAddress, let ib = iraw.baseAddress else { return }
                func point(_ i: Int) -> SIMD2<Float> {
                    let o = i * vStride
                    let unit: Float = vb.load(fromByteOffset: o + 13, as: UInt8.self) & 128 != 0 ? 0.02 : 0.01
                    return SIMD2(Float(vb.loadUnaligned(fromByteOffset: o, as: Int16.self)) * unit,
                                 Float(vb.loadUnaligned(fromByteOffset: o + 2, as: Int16.self)) * unit)
                }
                /// Calls `mark` for every cell whose centre lies in the triangle (or that it touches when thin).
                func raster(_ a: SIMD2<Float>, _ b: SIMD2<Float>, _ c: SIMD2<Float>, grow: Int, _ mark: (Int) -> Void) {
                    let lo = simd_min(a, simd_min(b, c)), hi = simd_max(a, simd_max(b, c))
                    let c0 = max(Int(floor((lo.x + halfX) / cell)) - grow, 0), c1 = min(Int(floor((hi.x + halfX) / cell)) + grow, cols - 1)
                    let r0 = max(Int(floor((lo.y + halfY) / cell)) - grow, 0), r1 = min(Int(floor((hi.y + halfY) / cell)) + grow, rows - 1)
                    guard c0 <= c1, r0 <= r1 else { return }
                    let area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
                    // Walls and other near-vertical parts project to slivers: mark their whole box.
                    let sliver = abs(area) < 0.5
                    for r in r0...r1 {
                        for k in c0...c1 {
                            if sliver || grow > 0 { mark(r * cols + k); continue }
                            let p = SIMD2(-halfX + (Float(k) + 0.5) * cell, -halfY + (Float(r) + 0.5) * cell)
                            let w0 = (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x)
                            let w1 = (c.x - b.x) * (p.y - b.y) - (c.y - b.y) * (p.x - b.x)
                            let w2 = (a.x - c.x) * (p.y - c.y) - (a.y - c.y) * (p.x - c.x)
                            if (w0 >= 0 && w1 >= 0 && w2 >= 0) || (w0 <= 0 && w1 <= 0 && w2 <= 0) { mark(r * cols + k) }
                        }
                    }
                }
                // Ground: soft first (never downgrading a block), hard surfaces block.
                var t = 0
                while t + 2 < groundIndexCount {
                    let i0 = Int(ib.loadUnaligned(fromByteOffset: t * 4, as: UInt32.self))
                    let i1 = Int(ib.loadUnaligned(fromByteOffset: t * 4 + 4, as: UInt32.self))
                    let i2 = Int(ib.loadUnaligned(fromByteOffset: t * 4 + 8, as: UInt32.self))
                    t += 3
                    guard i0 < vertexCount, i1 < vertexCount, i2 < vertexCount else { continue }
                    let pattern = vb.loadUnaligned(fromByteOffset: i0 * vStride + 12, as: UInt8.self)
                    let wet = water.contains(pattern) || sandy.contains(pattern)
                    let value: UInt8 = wet ? 5 : pattern == play ? 4 : (soft.contains(pattern) ? (grass.contains(pattern) ? 2 : 1) : 3)
                    raster(point(i0), point(i1), point(i2), grow: 0) { k in
                        if value == 5 { grid[k] = 5 } else if value == 3 { if grid[k] != 5 { grid[k] = 3 } }
                        else if grid[k] != 3 && grid[k] != 5 { grid[k] = max(grid[k], value) }
                    }
                }
                // Buildings: every shell triangle blocks its cells plus one ring (2 m clearance).
                t = groundIndexCount
                while t + 2 < indexCount {
                    let i0 = Int(ib.loadUnaligned(fromByteOffset: t * 4, as: UInt32.self))
                    let i1 = Int(ib.loadUnaligned(fromByteOffset: t * 4 + 4, as: UInt32.self))
                    let i2 = Int(ib.loadUnaligned(fromByteOffset: t * 4 + 8, as: UInt32.self))
                    t += 3
                    guard i0 < vertexCount, i1 < vertexCount, i2 < vertexCount else { continue }
                    raster(point(i0), point(i1), point(i2), grow: 1) { grid[$0] = 3 }
                }
            }
        }

        // Distance fields in metres (8-neighbour chamfer, two passes).
        func field(_ source: (UInt8) -> Bool) -> [Float] {
            var d = [Float](repeating: 1e6, count: cols * rows)
            for k in 0..<(cols * rows) where source(grid[k]) { d[k] = 0 }
            let o: Float = cell, g: Float = cell * 1.4142
            for r in 0..<rows { for k in 0..<cols {
                let i = r * cols + k; var v = d[i]
                if k > 0 { v = min(v, d[i - 1] + o) }
                if r > 0 { v = min(v, d[i - cols] + o); if k > 0 { v = min(v, d[i - cols - 1] + g) }; if k < cols - 1 { v = min(v, d[i - cols + 1] + g) } }
                d[i] = v
            } }
            for r in Swift.stride(from: rows - 1, through: 0, by: -1) { for k in Swift.stride(from: cols - 1, through: 0, by: -1) {
                let i = r * cols + k; var v = d[i]
                if k < cols - 1 { v = min(v, d[i + 1] + o) }
                if r < rows - 1 { v = min(v, d[i + cols] + o); if k < cols - 1 { v = min(v, d[i + cols + 1] + g) }; if k > 0 { v = min(v, d[i + cols - 1] + g) } }
                d[i] = v
            } }
            return d
        }
        let room = field { $0 == 0 || $0 == 3 || $0 == 5 }
        let toShore = field { $0 == 5 }
        let toPlay = field { $0 == 4 }
        let hasGolf = grid.contains(4)
        func cellIndex(_ p: SIMD2<Float>) -> Int? {
            let k = Int(floor((p.x + halfX) / cell)), r = Int(floor((p.y + halfY) / cell))
            guard k >= 0, r >= 0, k < cols, r < rows else { return nil }
            return r * cols + k
        }
        func ground(_ p: SIMD2<Float>) -> Float {
            let n = Float(heightSize - 1)
            let fx = (p.x + halfX) / (2 * halfX) * n, fy = (halfY - p.y) / (2 * halfY) * n
            let c = min(max(Int(floor(fx)), 0), heightSize - 2), r = min(max(Int(floor(fy)), 0), heightSize - 2)
            let tx = min(max(fx - Float(c), 0), 1), ty = min(max(fy - Float(r), 0), 1)
            func h(_ col: Int, _ row: Int) -> Float { heights[row * heightSize + col] }
            return (h(c, r) * (1 - tx) + h(c + 1, r) * tx) * (1 - ty) + (h(c, r + 1) * (1 - tx) + h(c + 1, r + 1) * tx) * ty
        }
        /// Slow value noise in 0...1 (about 60 m features): where park groves form.
        func grove(_ p: SIMD2<Float>) -> Float {
            func h(_ x: Int, _ y: Int) -> Float {
                var z = UInt64(bitPattern: Int64(x &* 73_856_093 ^ y &* 19_349_663)) &+ seed
                z = (z ^ (z >> 33)) &* 0xff51afd7ed558ccd; z ^= z >> 33
                return Float(z >> 40) / Float(1 << 24)
            }
            let q = p / 60, f = SIMD2(floor(q.x), floor(q.y)), t = q - f
            let x = Int(f.x), y = Int(f.y), sx = t.x * t.x * (3 - 2 * t.x), sy = t.y * t.y * (3 - 2 * t.y)
            return (h(x, y) * (1 - sx) + h(x + 1, y) * sx) * (1 - sy) + (h(x, y + 1) * (1 - sx) + h(x + 1, y + 1) * sx) * sy
        }

        // Every trunk with its crown radius; a new tree keeps both crowns apart.
        var taken: [Int64: [SIMD3<Float>]] = [:]
        func key(_ bx: Int64, _ by: Int64) -> Int64 { bx &* 100_003 &+ by }
        func free(_ p: SIMD2<Float>, crown: Float) -> Bool {
            let bx = Int64(floor(p.x / 8)), by = Int64(floor(p.y / 8))
            for dx in -2...2 { for dy in -2...2 {
                for q in taken[key(bx + Int64(dx), by + Int64(dy))] ?? [] where simd_distance(SIMD2(q.x, q.y), p) < (q.z + crown) * 0.85 { return false }
            } }
            return true
        }
        func take(_ p: SIMD2<Float>, crown: Float) {
            taken[key(Int64(floor(p.x / 8)), Int64(floor(p.y / 8))), default: []].append(SIMD3(p.x, p.y, crown))
        }

        var rng = SplitMix(seed: seed)
        var extra: [Int: [Data]] = [:]   // module index -> new records
        var added = 0
        instances.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            guard let base = raw.baseAddress else { return }
            func position(_ i: Int) -> SIMD3<Float> {
                SIMD3(base.loadUnaligned(fromByteOffset: i * stride, as: Float.self),
                      base.loadUnaligned(fromByteOffset: i * stride + 4, as: Float.self),
                      base.loadUnaligned(fromByteOffset: i * stride + 8, as: Float.self))
            }
            for m in treeModules { for i in modules[m].first..<(modules[m].first + modules[m].count) {
                let p = position(i)
                take(SIMD2(p.x, p.y), crown: 2.5)
            } }
            func record(from parent: Int, at q: SIMD2<Float>, scale: Float) -> Data {
                var d = Data(raw[(parent * stride)..<(parent * stride + stride)])
                d.withUnsafeMutableBytes { b in
                    b.storeBytes(of: q.x, toByteOffset: 0, as: Float.self)
                    b.storeBytes(of: q.y, toByteOffset: 4, as: Float.self)
                    b.storeBytes(of: ground(q), toByteOffset: 8, as: Float.self)
                    b.storeBytes(of: rng.unit() * 2 * .pi, toByteOffset: 12, as: Float.self)
                    b.storeBytes(of: Float16(scale), toByteOffset: 16, as: Float16.self)
                    b.storeBytes(of: Float16(1), toByteOffset: 18, as: Float16.self)
                    b.storeBytes(of: Float16(1), toByteOffset: 20, as: Float16.self)
                }
                return d
            }
            // Species by role: tall canopy (big room, golf lines), medium canopy, palms for variety.
            func named(_ names: [String]) -> [Int] { treeModules.filter { m in names.contains { modules[m].name == $0 } } }
            let tall = named(["tree_puff_hi", "tree_tiered"]), medium = named(["tree_puff", "tree_tiered", "tree_cone"])
            let palms = named(["tree_palm", "tree_palm_b"]), lines = named(["tree_cypress", "tree_puff_hi", "tree_tiered"])
            func plant(_ q: SIMD2<Float>, from pool: [Int], scale: Float, crown: Float) {
                let list = pool.isEmpty ? treeModules : pool
                let m = list[Int(rng.unit() * Float(list.count)) % list.count]
                let parent = modules[m].first + Int(rng.unit() * Float(modules[m].count)) % modules[m].count
                extra[m, default: []].append(record(from: parent, at: q, scale: scale))
                take(q, crown: crown)
                added += 1
            }
            // Candidates on a jittered 6 m lattice, visited in random order so no pattern shows.
            var spots: [SIMD2<Float>] = []
            let step: Float = 6
            var y = -halfY + step / 2
            while y < halfY { var x = -halfX + step / 2
                while x < halfX { spots.append(SIMD2(x, y) + SIMD2(rng.unit() - 0.5, rng.unit() - 0.5) * step * 0.8); x += step }
                y += step }
            for i in Swift.stride(from: spots.count - 1, to: 0, by: -1) { spots.swapAt(i, Int(rng.unit() * Float(i + 1)) % (i + 1)) }
            for q in spots where added < maxAdded {
                guard let c = cellIndex(q), grid[c] == 1 || grid[c] == 2 else { continue }
                let r = room[c], dp = toPlay[c]
                if toShore[c] < shoreClear { continue }                 // beaches, sand and the shore band stay open
                if hasGolf && dp < 5 { continue }                       // fairway, tee and green stay open
                if hasGolf && dp < 14 {
                    // Golf rough: tall tree lines framing each hole.
                    guard r > 4, rng.unit() < 0.75 else { continue }
                    let s: Float = 1.2 + rng.unit() * 0.35
                    let crown = 2.6 * s
                    if free(q, crown: crown) { plant(q, from: lines, scale: s, crown: crown) }
                    continue
                }
                if hasGolf && dp < 40 { continue }                      // open rough between the lines
                guard r > 5 else { continue }                           // no crown pressed against walls or kerbs
                let lawn = grid[c] == 2
                if lawn {
                    let g = grove(q)
                    guard g > 0.55, rng.unit() < (g - 0.55) * 2.4 else { continue }   // groves, with meadows between
                } else {
                    guard rng.unit() < 0.07 else { continue }           // open land: an occasional lone tree
                }
                if r > 9 {
                    let s: Float = 1.3 + rng.unit() * 0.4 * min((r - 9) / 8, 1)
                    let crown = 3.0 * s
                    if free(q, crown: crown) { plant(q, from: tall, scale: s, crown: crown) }
                } else {
                    let s: Float = 0.95 + rng.unit() * 0.25
                    let crown = 2.4 * s
                    if free(q, crown: crown) { plant(q, from: rng.unit() < 0.3 ? palms : medium, scale: s, crown: crown) }
                }
            }
        }
        guard added > 0 else { return count }

        // Rebuild: each module's own records, then its new ones.
        var out = Data(capacity: (count + added) * stride)
        var rebuilt: [DioramaBakedTile.ModuleRange] = []
        for (index, m) in modules.enumerated() {
            let first = out.count / stride
            let start = instances.startIndex + m.first * stride
            out.append(instances[start..<(start + m.count * stride)])
            for d in extra[index] ?? [] { out.append(d) }
            rebuilt.append(DioramaBakedTile.ModuleRange(name: m.name, first: first, count: out.count / stride - first))
        }
        modules = rebuilt
        instances = out
        return out.count / stride
    }

    private struct SplitMix {
        var state: UInt64
        init(seed: UInt64) { state = seed &+ 0x9E37_79B9_7F4A_7C15 }
        mutating func next() -> UInt64 {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE5_E9B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return z ^ (z >> 31)
        }
        mutating func unit() -> Float { Float(next() >> 40) / Float(1 << 24) }
    }
}
