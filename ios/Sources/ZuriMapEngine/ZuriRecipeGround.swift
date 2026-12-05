import Foundation

/// The ground of a format 2 recipe area, rebuilt on the phone exactly as the offline baker builds it
/// (`tools/zuri-recipe/ground_recipe.py`: `expand_pre`, `clip_scalar`, `finish`, step for step).
///
/// 1. grid: the landcover grid's node positions are implicit (numpy `linspace` over the disk,
///    rounded to the centimetre); only nodes a kept or clipped triangle uses carry values (pre-sink
///    height 2-D predicted, sunk bit, oct normal, colour, pattern; ocean nodes the coast distance).
/// 2. sink: sunk land nodes drop `sinkCm`.
/// 3. hand: every other pre-clip ground vertex and triangle that reaches the tile.
/// 4. clip: `bake.clip_to_square` (Sutherland-Hodgman against the tile square) in Double, with
///    the same operation order, then the `Mesh.add` compaction (unused vertices dropped, order kept).
/// 5. encode: the 16-byte vertex; the ground-level flag ships as one bit per output vertex.
///
/// Pre-clip vertices are kept compact (centimetres and bytes) and decoded to Double when used, which
/// gives the same values the Python expander holds, so the bytes match the reference bake.
public nonisolated enum ZuriRecipeGround {
    public static let oceanPattern = 26

    /// Why a rebuild was refused (logged as a `[Recipe]` line).
    public struct Failure: Error, CustomStringConvertible {
        public let description: String
        public init(description: String) { self.description = description }
    }

    public struct Result {
        public var vertices: Data
        public var indices: [UInt32]
        public var vertexCount: Int { vertices.count / DioramaBakedTile.vertexStride }
        /// Counts before the tile-edge skirts were appended (what META and the parity check describe).
        public var baseVertexCount = 0
        public var baseIndexCount = 0
        public init(vertices: Data, indices: [UInt32], baseVertexCount: Int = 0, baseIndexCount: Int = 0) { self.vertices = vertices; self.indices = indices; self.baseVertexCount = baseVertexCount; self.baseIndexCount = baseIndexCount }
    }

    /// Runtime ground sink limit: 14 cm keeps hilly 3 m terrain ridges cleanly below draped roads,
    /// dirt roads, kerbs and walkpaths without opening visible trenches or tile-cut gaps.
    public static let runtimeSinkLimitCm = 14
    /// Bedrock skirt colours: uniform top-to-bottom earth/coral-laterite gradient shared across
    /// stacked layers so coplanar skirts cannot flicker while map cuts read as carved diorama bedrock.
    private static let skirtTopRGB: (Double, Double, Double) = (176.0 / 255.0, 148.0 / 255.0, 114.0 / 255.0)
    private static let skirtBotRGB: (Double, Double, Double) = (114.0 / 255.0, 78.0 / 255.0, 58.0 / 255.0)

    /// One vertex in the baker's Double form (P, N, C with the coast distance, AO, PAT).
    public struct Vertex {
        public var px = 0.0, py = 0.0, pz = 0.0
        public var nx = 0.0, ny = 0.0, nz = 0.0
        public var c0 = 0.0, c1 = 0.0, c2 = 0.0, c3 = 0.0
        public var ao = 0.0
        public var pat = 0
        public init(px: Double = 0.0, py: Double = 0.0, pz: Double = 0.0, nx: Double = 0.0, ny: Double = 0.0, nz: Double = 0.0, c0: Double = 0.0, c1: Double = 0.0, c2: Double = 0.0, c3: Double = 0.0, ao: Double = 0.0, pat: Int = 0) {
            self.px = px; self.py = py; self.pz = pz
            self.nx = nx; self.ny = ny; self.nz = nz
            self.c0 = c0; self.c1 = c1; self.c2 = c2; self.c3 = c3
            self.ao = ao; self.pat = pat
        }
    }

    /// Compact pre-clip vertices: positions decoded once (plus exact integer centimetres for fast
    /// direct encoding without a Double/octDecode/octEncode round-trip), everything else as shipped.
    private struct Pre {
        var px: [Double], py: [Double], pz: [Double]
        var pxCm: [Int32], pyCm: [Int32], pzCm: [Int32]
        var n0: [Int8], n1: [Int8]
        var r: [UInt8], g: [UInt8], b: [UInt8], ao: [UInt8], pat: [UInt8]
        var dm: [Int32]

        init(count: Int) {
            px = [Double](repeating: 0, count: count); py = px; pz = px
            pxCm = [Int32](repeating: 0, count: count); pyCm = pxCm; pzCm = pxCm
            n0 = [Int8](repeating: 0, count: count); n1 = n0
            r = [UInt8](repeating: 0, count: count); g = r; b = r; ao = r; pat = r
            dm = [Int32](repeating: 0, count: count)
        }

        func vertex(_ i: Int) -> Vertex {
            let n = ZuriRecipeGround.octDecode(n0[i], n1[i])
            return Vertex(px: px[i], py: py[i], pz: pz[i], nx: n.0, ny: n.1, nz: n.2,
                          c0: Double(r[i]) / 255.0, c1: Double(g[i]) / 255.0, c2: Double(b[i]) / 255.0,
                          c3: Double(dm[i]) / 10.0, ao: Double(ao[i]) / 255.0, pat: Int(pat[i]))
        }
    }

    public static func build(grid g: [ZuriRecipeTiles.Column], hand h: [ZuriRecipeTiles.Column],
                      sinkLimitCm: Int? = nil, skirts: Bool = false, fastEncode: Bool = false) throws -> Result {
        guard g.count >= 13, h.count >= 13,
              let head = g[0].doubles(), head.count >= 3,
              let consts = g[1].ints(), consts.count >= 9 else { throw Failure(description: "head or consts columns missing (\(g.count) grid, \(h.count) hand columns)") }
        let radius = head[0], hx = head[1], hy = head[2]
        let n = consts[0], oceanZ = consts[2]
        let depth = sinkLimitCm.map { max(0, min(consts[1], $0)) } ?? consts[1]
        let oceanPat = consts[6], landAO = consts[7], oceanAO = consts[8]
        guard n > 0, n < 4096 else { throw Failure(description: "grid n \(n) out of range") }
        let m = n + 1
        guard let land = g[2].bits(), let ocean = g[3].bits(), land.count == m * m, ocean.count == m * m else {
            throw Failure(description: "land/ocean masks are not \(m)x\(m)")
        }

        // Step 1: implicit node positions (numpy linspace, then round to the centimetre).
        var axis = [Double](repeating: 0, count: m)
        var axisCm = [Int32](repeating: 0, count: m)
        let start = -radius, step = (radius - start) / Double(n)
        for i in 0..<m {
            let v = i == n ? radius : Double(i) * step + start
            let cm = (v * 100).rounded(.toNearestOrEven)
            axisCm[i] = Int32(min(max(cm, -2_000_000_000), 2_000_000_000))
            axis[i] = cm / 100.0
        }
        var landId = [Int32](repeating: -1, count: m * m), waterId = landId
        var nl = 0, no = 0
        for k in 0..<(m * m) where land[k] { landId[k] = Int32(nl); nl += 1 }
        for k in 0..<(m * m) where ocean[k] { waterId[k] = Int32(nl + no); no += 1 }
        let nh = h[0].count
        let total = nl + no + nh
        var pre = Pre(count: total)
        // A coast node is often both a land and a water vertex: both copies need the position
        // (only the land copy got it before, so every coastal area failed its vertex count).
        for r in 0..<m {
            let y = axis[n - r], yCm = axisCm[n - r]
            let row = r * m
            for c in 0..<m {
                let k = row + c
                let x = axis[c], xCm = axisCm[c]
                if land[k] {
                    let id = Int(landId[k])
                    pre.px[id] = x; pre.py[id] = y
                    pre.pxCm[id] = xCm; pre.pyCm[id] = yCm
                }
                if ocean[k] {
                    let id = Int(waterId[k])
                    pre.px[id] = x; pre.py[id] = y
                    pre.pxCm[id] = xCm; pre.pyCm[id] = yCm
                }
            }
        }

        // Grid triangles that reach the tile, in the baker's order (land quads, then ocean quads);
        // their nodes are the "needed" ones that carry values.
        var gridTris: [Int32] = []
        gridTris.reserveCapacity(1 << 16)
        var need = [Bool](repeating: false, count: nl + no)
        pre.px.withUnsafeBufferPointer { pxp in
        pre.py.withUnsafeBufferPointer { pyp in
        need.withUnsafeMutableBufferPointer { needp in
            guard let pxBase = pxp.baseAddress, let pyBase = pyp.baseAddress, let needBase = needp.baseAddress else { return }
            @inline(__always) func fastTouches(_ a: Int, _ b: Int, _ c: Int) -> Bool {
                let ax = pxBase[a], bx = pxBase[b], cx = pxBase[c]
                let loX = min(min(ax, bx), cx), hiX = max(max(ax, bx), cx)
                guard hiX >= -hx && loX <= hx else { return false }
                let ay = pyBase[a], by = pyBase[b], cy = pyBase[c]
                let loY = min(min(ay, by), cy), hiY = max(max(ay, by), cy)
                return hiY >= -hy && loY <= hy
            }
            for pass in 0..<2 {
                let mask = pass == 0 ? land : ocean
                let ids = pass == 0 ? landId : waterId
                mask.withUnsafeBufferPointer { mp in
                ids.withUnsafeBufferPointer { ip in
                    guard let mBase = mp.baseAddress, let iBase = ip.baseAddress else { return }
                    for r in 0..<n {
                        let rowD = r * m
                        let rowA = rowD + m
                        for q in 0..<n {
                            let kd = rowD + q, kc = kd + 1, ka = rowA + q, kb = ka + 1
                            guard mBase[ka] && mBase[kb] && mBase[kc] && mBase[kd] else { continue }
                            let a = Int(iBase[ka]), b = Int(iBase[kb]), c = Int(iBase[kc]), d = Int(iBase[kd])
                            if fastTouches(a, b, c) {
                                gridTris.append(Int32(a)); gridTris.append(Int32(b)); gridTris.append(Int32(c))
                                needBase[a] = true; needBase[b] = true; needBase[c] = true
                            }
                            if fastTouches(a, c, d) {
                                gridTris.append(Int32(a)); gridTris.append(Int32(c)); gridTris.append(Int32(d))
                                needBase[a] = true; needBase[c] = true; needBase[d] = true
                            }
                        }
                    }
                }
                }
            }
        }
        }
        }

        // Steps 1-2: values of the needed nodes (row-major, 2-D predicted), then the sink.
        guard let sunk = g[4].bits(), let zres = g[5].ints(),
              let gn0 = g[6].u8s(), let gn1 = g[7].u8s(), let gr = g[8].u8s(), let gg = g[9].u8s(), let gb = g[10].u8s(),
              let gpat = g[11].u8s(), let dres = g[12].ints() else { throw Failure(description: "grid value columns undecodable") }
        let neededLand = zres.count
        guard sunk.count == neededLand, gn0.count == neededLand, gn1.count == neededLand, gr.count == neededLand,
              gg.count == neededLand, gb.count == neededLand, gpat.count == neededLand else {
            throw Failure(description: "grid value columns disagree on the node count (\(neededLand) heights, \(sunk.count) sunk, \(gn0.count) normals, \(gr.count) colours, \(gpat.count) patterns)")
        }
        var landAvail = [Bool](repeating: false, count: m * m), waterAvail = landAvail
        for k in 0..<(m * m) {
            if land[k] { landAvail[k] = need[Int(landId[k])] }
            if ocean[k] { waterAvail[k] = need[Int(waterId[k])] }
        }
        let neededLandNodes = need[0..<nl].reduce(0) { $0 + ($1 ? 1 : 0) }, neededWaterNodes = need[nl...].reduce(0) { $0 + ($1 ? 1 : 0) }
        guard let z = unpredict(zres, avail: landAvail, m: m), let coast = unpredict(dres, avail: waterAvail, m: m) else {
            throw Failure(description: "needed nodes \(neededLandNodes) land / \(neededWaterNodes) water, shipped \(zres.count) / \(dres.count) (masks \(nl) land / \(no) water of \(m)x\(m), half \(hx)x\(hy))")
        }
        var j = 0
        for k in 0..<(m * m) where landAvail[k] {
            let id = Int(landId[k])
            let cm = z[k] - (sunk[j] ? depth : 0)
            pre.pzCm[id] = Int32(truncatingIfNeeded: cm)
            pre.pz[id] = Double(cm) / 100.0
            pre.n0[id] = Int8(bitPattern: gn0[j]); pre.n1[id] = Int8(bitPattern: gn1[j])
            pre.r[id] = gr[j]; pre.g[id] = gg[j]; pre.b[id] = gb[j]
            pre.ao[id] = UInt8(clamping: landAO); pre.pat[id] = gpat[j]
            j += 1
        }
        let oceanZCm = Int32(truncatingIfNeeded: oceanZ)
        let oceanZM = Double(oceanZ) / 100.0
        for k in 0..<(m * m) where waterAvail[k] {
            let id = Int(waterId[k])
            pre.pzCm[id] = oceanZCm
            pre.pz[id] = oceanZM
            pre.r[id] = UInt8(clamping: consts[3]); pre.g[id] = UInt8(clamping: consts[4]); pre.b[id] = UInt8(clamping: consts[5])
            pre.ao[id] = UInt8(clamping: oceanAO); pre.pat[id] = UInt8(clamping: oceanPat)
            pre.dm[id] = Int32(truncatingIfNeeded: coast[k])
        }

        // Step 3: hand vertices and triangles.
        guard let hxs = h[0].ints(), let hys = h[1].ints(), let hzs = h[2].ints(),
              let hn0 = h[3].u8s(), let hn1 = h[4].u8s(), let hr = h[5].u8s(), let hg = h[6].u8s(), let hb = h[7].u8s(),
              let hao = h[8].u8s(), let hpat = h[9].u8s(), let hdm = h[10].ints(),
              let hindex = h[11].ints(), let flags = h[12].bits(),
              hys.count == nh, hzs.count == nh, hn0.count == nh, hn1.count == nh, hr.count == nh, hg.count == nh,
              hb.count == nh, hao.count == nh, hpat.count == nh, hdm.count == nh, hindex.count % 3 == 0 else {
            throw Failure(description: "hand columns disagree on the vertex count \(nh) or undecodable")
        }
        let base = nl + no
        for k in 0..<nh {
            let id = base + k
            let hxCm = hxs[k], hyCm = hys[k], hzCm = hzs[k]
            pre.pxCm[id] = Int32(truncatingIfNeeded: hxCm)
            pre.pyCm[id] = Int32(truncatingIfNeeded: hyCm)
            pre.pzCm[id] = Int32(truncatingIfNeeded: hzCm)
            pre.px[id] = Double(hxCm) / 100.0; pre.py[id] = Double(hyCm) / 100.0; pre.pz[id] = Double(hzCm) / 100.0
            pre.n0[id] = Int8(bitPattern: hn0[k]); pre.n1[id] = Int8(bitPattern: hn1[k])
            pre.r[id] = hr[k]; pre.g[id] = hg[k]; pre.b[id] = hb[k]
            pre.ao[id] = hao[k]; pre.pat[id] = hpat[k]
            pre.dm[id] = Int32(truncatingIfNeeded: hdm[k])
        }
        guard hindex.allSatisfy({ $0 >= 0 && $0 < nh }) else { throw Failure(description: "hand index out of range (\(hindex.min() ?? 0)...\(hindex.max() ?? 0) of \(nh))") }

        // Step 4: clip. Kept triangles in order, then the fans of the clipped ones.
        var kept: [Int32] = []
        kept.reserveCapacity(gridTris.count + hindex.count)
        var added: [Vertex] = []
        var fans: [Int32] = []
        var poly: [Vertex] = [], next: [Vertex] = []
        poly.reserveCapacity(8); next.reserveCapacity(8)
        pre.px.withUnsafeBufferPointer { pxp in
        pre.py.withUnsafeBufferPointer { pyp in
            guard let pxBase = pxp.baseAddress, let pyBase = pyp.baseAddress else { return }
            @inline(__always) func inside(_ i: Int) -> Bool { abs(pxBase[i]) <= hx && abs(pyBase[i]) <= hy }
            @inline(__always) func touchesFast(_ a: Int, _ b: Int, _ c: Int) -> Bool {
                let ax = pxBase[a], bx = pxBase[b], cx = pxBase[c]
                guard max(max(ax, bx), cx) >= -hx && min(min(ax, bx), cx) <= hx else { return false }
                let ay = pyBase[a], by = pyBase[b], cy = pyBase[c]
                return max(max(ay, by), cy) >= -hy && min(min(ay, by), cy) <= hy
            }
            func consider(_ a: Int, _ b: Int, _ c: Int, known: Bool) {
                if inside(a) && inside(b) && inside(c) {
                    kept.append(Int32(a)); kept.append(Int32(b)); kept.append(Int32(c))
                    return
                }
                guard known || touchesFast(a, b, c) else { return }
                poly.removeAll(keepingCapacity: true)
                poly.append(pre.vertex(a)); poly.append(pre.vertex(b)); poly.append(pre.vertex(c))
                clip(&poly, &next, hx: hx, hy: hy)
                guard poly.count >= 3 else { return }
                let first = total + added.count
                added.append(contentsOf: poly)
                for k in 1..<(poly.count - 1) {
                    fans.append(Int32(first)); fans.append(Int32(first + k)); fans.append(Int32(first + k + 1))
                }
            }
            gridTris.withUnsafeBufferPointer { gtp in
                if let gp = gtp.baseAddress {
                    var t = 0
                    let end = gtp.count
                    while t < end {
                        consider(Int(gp[t]), Int(gp[t + 1]), Int(gp[t + 2]), known: true)
                        t += 3
                    }
                }
            }
            hindex.withUnsafeBufferPointer { hip in
                if let hp = hip.baseAddress {
                    var t = 0
                    let end = hip.count
                    while t < end {
                        consider(base + hp[t], base + hp[t + 1], base + hp[t + 2], known: false)
                        t += 3
                    }
                }
            }
        }
        }

        // Compaction: used vertices in index order, originals first, then the clip's vertices.
        let all = total + added.count
        var remap = [Int32](repeating: -1, count: all)
        var count = 0
        remap.withUnsafeMutableBufferPointer { rp in
            guard let rb = rp.baseAddress else { return }
            kept.withUnsafeBufferPointer { kp in
                if let kb = kp.baseAddress { for i in 0..<kp.count { rb[Int(kb[i])] = 0 } }
            }
            fans.withUnsafeBufferPointer { fp in
                if let fb = fp.baseAddress { for i in 0..<fp.count { rb[Int(fb[i])] = 0 } }
            }
            for i in 0..<all where rb[i] == 0 { rb[i] = Int32(count); count += 1 }
        }
        if flags.count != count {
            // Not fatal: the area still shows, with unflagged vertices treated as raised ground.
            DioramaProfiler.shared.note("[Recipe] ground: used vertices \(count) but \(flags.count) ground flags (\(kept.count / 3) kept, \(fans.count / 3) fan triangles, \(added.count) clip vertices, \(total) pre-clip)")
        }

        // Step 5: the 16-byte vertex.
        let keptCount = kept.count
        let baseIndexCount = keptCount + fans.count
        var indices = [UInt32](repeating: 0, count: baseIndexCount)
        indices.withUnsafeMutableBufferPointer { ip in
        remap.withUnsafeBufferPointer { rp in
            guard let ib = ip.baseAddress, let rb = rp.baseAddress else { return }
            kept.withUnsafeBufferPointer { kp in
                if let kb = kp.baseAddress { for k in 0..<kp.count { ib[k] = UInt32(rb[Int(kb[k])]) } }
            }
            fans.withUnsafeBufferPointer { fp in
                if let fb = fp.baseAddress { for k in 0..<fp.count { ib[keptCount + k] = UInt32(rb[Int(fb[k])]) } }
            }
        }
        }

        // Fast runtime path: write unclipped pre-clip vertices directly to the 16-byte vertex buffer
        // without allocating a ~24 MB `[Vertex]` array or round-tripping octDecode -> octEncode.
        if fastEncode && !skirts {
            var vertices = Data(count: count * DioramaBakedTile.vertexStride)
            let flagCount = flags.count
            let stride = DioramaBakedTile.vertexStride
            let oceanPatU8 = UInt8(clamping: oceanPattern)
            vertices.withUnsafeMutableBytes { (out: UnsafeMutableRawBufferPointer) in
            remap.withUnsafeBufferPointer { rp in
            flags.withUnsafeBufferPointer { flp in
            pre.pxCm.withUnsafeBufferPointer { pxp in
            pre.pyCm.withUnsafeBufferPointer { pyp in
            pre.pzCm.withUnsafeBufferPointer { pzp in
            pre.n0.withUnsafeBufferPointer { n0p in
            pre.n1.withUnsafeBufferPointer { n1p in
            pre.r.withUnsafeBufferPointer { rcp in
            pre.g.withUnsafeBufferPointer { gcp in
            pre.b.withUnsafeBufferPointer { bcp in
            pre.ao.withUnsafeBufferPointer { aop in
            pre.pat.withUnsafeBufferPointer { patp in
            pre.dm.withUnsafeBufferPointer { dmp in
                guard let rb = rp.baseAddress,
                      let pxb = pxp.baseAddress, let pyb = pyp.baseAddress, let pzb = pzp.baseAddress,
                      let n0b = n0p.baseAddress, let n1b = n1p.baseAddress,
                      let rcb = rcp.baseAddress, let gcb = gcp.baseAddress, let bcb = bcp.baseAddress,
                      let aob = aop.baseAddress, let patb = patp.baseAddress, let dmb = dmp.baseAddress else { return }
                let flb = flp.baseAddress
                @inline(__always) func clamp16(_ v: Int32) -> Int16 {
                    Int16(v < -32767 ? -32767 : (v > 32767 ? 32767 : v))
                }
                for i in 0..<total {
                    let k = Int(rb[i])
                    if k < 0 { continue }
                    let o = k * stride
                    out.storeBytes(of: clamp16(pxb[i]).littleEndian, toByteOffset: o, as: Int16.self)
                    out.storeBytes(of: clamp16(pyb[i]).littleEndian, toByteOffset: o + 2, as: Int16.self)
                    out.storeBytes(of: clamp16(pzb[i]).littleEndian, toByteOffset: o + 4, as: Int16.self)
                    out.storeBytes(of: n0b[i], toByteOffset: o + 6, as: Int8.self)
                    out.storeBytes(of: n1b[i], toByteOffset: o + 7, as: Int8.self)
                    out.storeBytes(of: rcb[i], toByteOffset: o + 8, as: UInt8.self)
                    out.storeBytes(of: gcb[i], toByteOffset: o + 9, as: UInt8.self)
                    out.storeBytes(of: bcb[i], toByteOffset: o + 10, as: UInt8.self)
                    out.storeBytes(of: aob[i], toByteOffset: o + 11, as: UInt8.self)
                    let pat = patb[i]
                    out.storeBytes(of: pat, toByteOffset: o + 12, as: UInt8.self)
                    let flag: UInt8 = (k < flagCount && flb![k]) ? 1 : 0
                    out.storeBytes(of: flag, toByteOffset: o + 13, as: UInt8.self)
                    var pad: UInt16 = 32768
                    if pat == oceanPatU8 || pat == 12 {
                        let d = dmb[i] &+ 32768
                        pad = UInt16(d < 0 ? 0 : (d > 65535 ? 65535 : d))
                    }
                    out.storeBytes(of: pad.littleEndian, toByteOffset: o + 14, as: UInt16.self)
                }
                for idx in 0..<added.count {
                    let k = Int(rb[total + idx])
                    if k < 0 { continue }
                    let flag: UInt8 = (k < flagCount && flb![k]) ? 1 : 0
                    store(added[idx], flag: flag, at: k * stride, into: out)
                }
            } } } } } } } } } } } } }
            }
            return Result(vertices: vertices, indices: indices, baseVertexCount: count, baseIndexCount: baseIndexCount)
        }

        var used: [Vertex] = []
        used.reserveCapacity(count)
        for i in 0..<all where remap[i] >= 0 { used.append(i < total ? pre.vertex(i) : added[i - total]) }
        let skirt = skirts ? edgeSkirts(used, indices, hx: hx, hy: hy, oceanPat: oceanPat, oceanZ: Double(oceanZ) / 100.0) : ([], [])
        let totalCount = count + skirt.0.count
        var vertices = Data(count: totalCount * DioramaBakedTile.vertexStride)
        vertices.withUnsafeMutableBytes { (out: UnsafeMutableRawBufferPointer) in
            for k in 0..<count {
                store(used[k], flag: k < flags.count && flags[k] ? 1 : 0, at: k * DioramaBakedTile.vertexStride, into: out)
            }
            for (k, v) in skirt.0.enumerated() {
                store(v, flag: 0, at: (count + k) * DioramaBakedTile.vertexStride, into: out)
            }
        }
        indices.append(contentsOf: skirt.1.map { UInt32(count) + $0 })
        return Result(vertices: vertices, indices: indices, baseVertexCount: count, baseIndexCount: baseIndexCount)
    }

    /// Tile-edge skirts: every ground triangle edge lying on the tile square gets a vertical curtain
    /// down to 3 m below its lower end (and at least below the sea surface), wound both ways, in one
    /// laterite colour. Neighbouring areas are clipped independently, so their edge heights differ by
    /// a few centimetres (or a whole sunk ledge); the skirt fills that slot instead of showing the sky
    /// or the sea under the map. Ocean edges get none (the sea is one level).
    private static func edgeSkirts(_ v: [Vertex], _ idx: [UInt32], hx: Double, hy: Double,
                                   oceanPat: Int, oceanZ: Double) -> ([Vertex], [UInt32]) {
        let tol = 0.015
        var out: [Vertex] = [], tris: [UInt32] = []
        func side(_ p: Vertex) -> Int {
            var s = 0
            if abs(p.px - hx) <= tol { s |= 1 }
            if abs(p.px + hx) <= tol { s |= 2 }
            if abs(p.py - hy) <= tol { s |= 4 }
            if abs(p.py + hy) <= tol { s |= 8 }
            return s
        }
        func add(_ a: Vertex, _ b: Vertex, _ normal: (Double, Double)) {
            let bottom = min(min(a.pz, b.pz) - 3.0, oceanZ - 0.5)
            func make(_ p: Vertex, _ z: Double, _ top: Bool) -> Vertex {
                let rgb = top ? skirtTopRGB : skirtBotRGB
                return Vertex(px: p.px, py: p.py, pz: z, nx: normal.0, ny: normal.1, nz: 0,
                              c0: rgb.0, c1: rgb.1, c2: rgb.2, c3: 0, ao: top ? 0.92 : 0.45, pat: 17)
            }
            let o = UInt32(out.count)
            out.append(make(a, a.pz, true)); out.append(make(b, b.pz, true))
            out.append(make(b, bottom, false)); out.append(make(a, bottom, false))
            tris.append(contentsOf: [o, o + 1, o + 2, o, o + 2, o + 3, o, o + 2, o + 1, o, o + 3, o + 2])
        }
        var t = 0
        while t + 2 < idx.count {
            let tri = [Int(idx[t]), Int(idx[t + 1]), Int(idx[t + 2])]
            t += 3
            guard tri.allSatisfy({ $0 < v.count }) else { continue }
            for e in 0..<3 {
                let a = v[tri[e]], b = v[tri[(e + 1) % 3]]
                if a.pat == oceanPat || b.pat == oceanPat { continue }
                if abs(a.px - b.px) + abs(a.py - b.py) < 0.01 { continue }
                let s = side(a) & side(b)
                if s == 0 { continue }
                let normal: (Double, Double) = s & 1 != 0 ? (1, 0) : s & 2 != 0 ? (-1, 0) : s & 4 != 0 ? (0, 1) : (0, -1)
                add(a, b, normal)
            }
        }
        return (out, tris)
    }

    // MARK: Steps

    /// `touches`: the triangle's xy bounding box meets the tile square.
    @inline(__always)
    private static func touches(_ p: Pre, _ a: Int, _ b: Int, _ c: Int, _ hx: Double, _ hy: Double) -> Bool {
        let loX = min(min(p.px[a], p.px[b]), p.px[c]), hiX = max(max(p.px[a], p.px[b]), p.px[c])
        let loY = min(min(p.py[a], p.py[b]), p.py[c]), hiY = max(max(p.py[a], p.py[b]), p.py[c])
        return hiX >= -hx && loX <= hx && hiY >= -hy && loY <= hy
    }

    /// `unpredict2d`: W + N - NW when all three are available, else W, else N, else 0.
    private static func unpredict(_ residuals: [Int], avail: [Bool], m: Int) -> [Int]? {
        var z = [Int](repeating: 0, count: m * m)
        let resCount = residuals.count
        var ok = true
        var k = 0
        z.withUnsafeMutableBufferPointer { zp in
        avail.withUnsafeBufferPointer { ap in
        residuals.withUnsafeBufferPointer { rp in
            guard let zb = zp.baseAddress, let ab = ap.baseAddress, let rb = rp.baseAddress else { ok = false; return }
            for r in 0..<m {
                let row = r * m
                for c in 0..<m {
                    let i = row + c
                    if !ab[i] { continue }
                    if k >= resCount { ok = false; return }
                    let w = c > 0 && ab[i - 1]
                    let nn = r > 0 && ab[i - m]
                    let nw = r > 0 && c > 0 && ab[i - m - 1]
                    let p: Int
                    if w && nn && nw { p = zb[i - 1] + zb[i - m] - zb[i - m - 1] }
                    else if w { p = zb[i - 1] }
                    else if nn { p = zb[i - m] }
                    else { p = 0 }
                    zb[i] = p + rb[k]
                    k += 1
                }
            }
        }
        }
        }
        return (ok && k == resCount) ? z : nil
    }

    /// Sutherland-Hodgman against x >= -hx, x <= hx, y >= -hy, y <= hy (bake.clip_to_square).
    private static func clip(_ poly: inout [Vertex], _ out: inout [Vertex], hx: Double, hy: Double) {
        for p in 0..<4 {
            let plane = (axis: p < 2 ? 0 : 1, sign: p % 2 == 0 ? -1.0 : 1.0, limit: p < 2 ? hx : hy)
            if poly.isEmpty { break }
            out.removeAll(keepingCapacity: true)
            let count = poly.count
            for k in 0..<count {
                let a = poly[k], b = poly[(k + 1) % count]
                let pa = plane.axis == 0 ? a.px : a.py, pb = plane.axis == 0 ? b.px : b.py
                let da = plane.limit - plane.sign * pa, db = plane.limit - plane.sign * pb
                if da >= 0 { out.append(a) }
                if (da >= 0) != (db >= 0) {
                    let s = da / (da - db)
                    let mx = a.nx + (b.nx - a.nx) * s, my = a.ny + (b.ny - a.ny) * s, mz = a.nz + (b.nz - a.nz) * s
                    let length = ((mx * mx + my * my) + mz * mz).squareRoot() + 1e-12
                    out.append(Vertex(
                        px: a.px + (b.px - a.px) * s, py: a.py + (b.py - a.py) * s, pz: a.pz + (b.pz - a.pz) * s,
                        nx: mx / length, ny: my / length, nz: mz / length,
                        c0: a.c0 + (b.c0 - a.c0) * s, c1: a.c1 + (b.c1 - a.c1) * s,
                        c2: a.c2 + (b.c2 - a.c2) * s, c3: a.c3 + (b.c3 - a.c3) * s,
                        ao: a.ao + (b.ao - a.ao) * s, pat: a.pat))
                }
            }
            swap(&poly, &out)
        }
    }

    /// `finish`: centimetres, oct normal, sRGB, ao, pattern, flags, pad (coast dm on the ocean).
    private static func store(_ v: Vertex, flag: UInt8, at o: Int, into out: UnsafeMutableRawBufferPointer) {
        @inline(__always) func cm(_ x: Double) -> Int16 { Int16(min(max((x * 100).rounded(.toNearestOrEven), -32767), 32767)) }
        @inline(__always) func byte(_ x: Double) -> UInt8 { UInt8(min(max((x * 255).rounded(.toNearestOrEven), 0), 255)) }
        out.storeBytes(of: cm(v.px).littleEndian, toByteOffset: o, as: Int16.self)
        out.storeBytes(of: cm(v.py).littleEndian, toByteOffset: o + 2, as: Int16.self)
        out.storeBytes(of: cm(v.pz).littleEndian, toByteOffset: o + 4, as: Int16.self)
        let e = octEncode(v.nx, v.ny, v.nz)
        out.storeBytes(of: e.0, toByteOffset: o + 6, as: Int8.self)
        out.storeBytes(of: e.1, toByteOffset: o + 7, as: Int8.self)
        out.storeBytes(of: byte(v.c0), toByteOffset: o + 8, as: UInt8.self)
        out.storeBytes(of: byte(v.c1), toByteOffset: o + 9, as: UInt8.self)
        out.storeBytes(of: byte(v.c2), toByteOffset: o + 10, as: UInt8.self)
        out.storeBytes(of: byte(v.ao), toByteOffset: o + 11, as: UInt8.self)
        out.storeBytes(of: UInt8(min(max(v.pat, 0), 255)), toByteOffset: o + 12, as: UInt8.self)
        out.storeBytes(of: flag, toByteOffset: o + 13, as: UInt8.self)
        var pad: UInt16 = 32768
        if v.pat == oceanPattern || v.pat == 12 { pad = UInt16(min(max((v.c3 * 10).rounded(.toNearestOrEven) + 32768, 0), 65535)) }
        out.storeBytes(of: pad.littleEndian, toByteOffset: o + 14, as: UInt16.self)
    }

    // MARK: Octahedral normals (ground_recipe.oct_decode / oct_encode)

    public static func octDecode(_ e0: Int8, _ e1: Int8) -> (Double, Double, Double) {
        let x = Double(e0) / 127.0, y = Double(e1) / 127.0
        let z = (1.0 - abs(x)) - abs(y)
        var nx = x, ny = y
        if z < 0 {
            nx = (1.0 - abs(y)) * (x >= 0 ? 1.0 : -1.0)
            ny = (1.0 - abs(x)) * (y >= 0 ? 1.0 : -1.0)
        }
        let length = ((nx * nx + ny * ny) + z * z).squareRoot()
        return (nx / length, ny / length, z / length)
    }

    public static func octEncode(_ x: Double, _ y: Double, _ z: Double) -> (Int8, Int8) {
        let s = (abs(x) + abs(y)) + abs(z) + 1e-12
        let nx = x / s, ny = y / s, nz = z / s
        var e0 = nx, e1 = ny
        if nz < 0 {
            e0 = (1.0 - abs(ny)) * (nx >= 0 ? 1.0 : -1.0)
            e1 = (1.0 - abs(nx)) * (ny >= 0 ? 1.0 : -1.0)
        }
        @inline(__always) func q(_ v: Double) -> Int8 { Int8(min(max((v * 127).rounded(.toNearestOrEven), -127), 127)) }
        return (q(e0), q(e1))
    }
}
