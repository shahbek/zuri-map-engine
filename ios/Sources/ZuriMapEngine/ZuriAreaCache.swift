import Foundation

/// Expanded recipe areas kept on disk (Caches, which iOS may clear), so an area is built from its
/// recipe once per app build and every later visit, or launch, only reads and inflates it (tens of
/// milliseconds instead of seconds). Files are LZFSE-compressed; the folder is trimmed to
/// `budgetBytes`, least recently used first. The key holds the app build and the recipe's size, so
/// a new build or recipe never reads a stale area.
public nonisolated enum ZuriAreaCache {
    public static let formatVersion: UInt32 = 44   // 44: cull narrow roadside drains/ditches/streams (< 2.1 m half-width). 43: new eroded coral-bluff landmass & re-baked 135 Dar .zrt tiles. 42: exact distance-buffered landmark culling (fixes concave footprint floating cornices) and ownership hash. 41: one gradient glass sheet per face, full-glass towers with connected beams, malls on gradient glass. 40: recessed gradient tower glass (pattern 81), continuous roof rails. 39: landscape (yards by fabric, thickets, mangroves, cliff crags). 38: kerbs on every paved edge (no sliver openings). 37: footbridges, kerb lip, fitted arrows. 36: kerb pattern, partial night windows, glazed doors, lane-aware arrows, per-carriageway bridges; 35: expanded Dar architecture & patterns, unified dirt-road/walkpath transitions, curved/roundabout markings, bedrock skirts & riparian banks; 34: extended shell coordinates, aligned gablets and raised pools; 33: straight-skeleton Dar roofs, context roof types and weighted wall finishes; 32: footprint-fitted Dar roof skins and coping; 31: level Dar roofs, lit openings and restored district skyline ownership; 30: fitted facade intervals, grounded returns and pitch-only roof fallback; 29: validated address-specific skyline towers own their footprints; 28: restored Dar wing roofs; 27: footprint-led Dar architecture; 26: continuous Dar roofs and expanded joinery; 25: baked shore depth on inland water; 24: no runtime trees on pitches (grass stripes block); 23: 13 bridge ways removed (runtime decks); 22: considered tree placement (room, golf lines, groves); 21: extra trees added at load; 20: overlapping footprints resolved, landmark cull by whole building; 19: City Hall courtyard wing cleared; 18: Clock Tower / City Hall footprints cleared; 17: Old Boma / Askari Monument footprints cleared; 16: brutalist Kariakoo, Spanish / Victorian centre facades; 15: Kariakoo / city centre regenerated with the skill kits; 14: landmark cull keeps module ranges
    public static let budgetBytes: Int64 = 250 * 1024 * 1024
    private static let lock = NSLock()
    /// Prefix for fast LZ4-compressed cache files (4-5x faster decompress & ~10x faster write than LZFSE).
    private static let lz4Magic: [UInt8] = Array("Z4AC".utf8)
    /// In-memory index of existing cache filenames so cache misses never re-scan the directory.
    nonisolated(unsafe) private static var knownFiles: Set<String>?

    private static let folder: URL? = {
        guard let caches = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first else { return nil }
        let url = caches.appendingPathComponent("ZuriAreas", isDirectory: true)
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }()

    private static let build: String = {
        let info = Bundle.main.infoDictionary
        let version = info?["CFBundleShortVersionString"] as? String ?? "0"
        let number = info?["CFBundleVersion"] as? String ?? "0"
        // The recipe size and formatVersion already change the file name. The executable's
        // date used to, too, so every Xcode run threw the cache away and rebuilt every tile.
        return "\(version)-\(number)"
    }()

    /// Deterministic digest of landmark ownership outlines so adding or adjusting a landmark
    /// footprint always invalidates cached expanded tiles without a manual formatVersion bump.
    /// Computed once (it ran on every cache lookup); only remembered once the host has supplied outlines.
    private static let hashLock = NSLock()
    nonisolated(unsafe) private static var cachedOwnershipHash: String?
    private static var ownershipHash: String {
        if let cached = hashLock.withLock({ cachedOwnershipHash }) { return cached }
        let outlines = ZuriMapEngineHooks.landmarkOutlines()
        let value = computeOwnershipHash(outlines)
        if !outlines.isEmpty { hashLock.withLock { cachedOwnershipHash = value } }
        return value
    }

    private static func computeOwnershipHash(_ outlines: [ZuriLandmarkOutline]) -> String {
        var h: UInt32 = 2166136261
        func mix(_ byte: UInt8) { h ^= UInt32(byte); h &*= 16777619 }
        for site in outlines {
            for b in site.id.utf8 { mix(b) }
            mix(0xFF)
            for pt in site.ring where pt.count >= 2 {
                let lon = Int32((pt[0] * 1_000_000).rounded())
                let lat = Int32((pt[1] * 1_000_000).rounded())
                withUnsafeBytes(of: lon.littleEndian) { for b in $0 { mix(b) } }
                withUnsafeBytes(of: lat.littleEndian) { for b in $0 { mix(b) } }
            }
        }
        return String(format: "%08x", h)
    }

    /// Where a new area is written. Older files for the same recipe used a longer name
    /// (they included the executable's date) and are still valid.
    private static func url(_ tile: DioramaTileID, recipeBytes: Int) -> URL? {
        let safeBuild = build.replacingOccurrences(of: "/", with: "_")
        return folder?.appendingPathComponent("\(tile.key)-\(recipeBytes)-\(safeBuild)-\(ownershipHash)-v\(formatVersion).zac")
    }

    /// The area already expanded for this recipe: the current name, or any earlier file for the
    /// same tile, recipe size, landmark ownership digest and format. A new app build must not rebuild the city.
    private static func existing(_ tile: DioramaTileID, recipeBytes: Int) -> URL? {
        guard let folder else { return nil }
        if let exact = url(tile, recipeBytes: recipeBytes), FileManager.default.fileExists(atPath: exact.path) {
            return exact
        }
        let prefix = "\(tile.key)-\(recipeBytes)-"
        let suffix = "-\(ownershipHash)-v\(formatVersion).zac"
        let names: [String] = lock.withLock {
            if let known = knownFiles { return Array(known) }
            let listed = (try? FileManager.default.contentsOfDirectory(atPath: folder.path)) ?? []
            knownFiles = Set(listed)
            return listed
        }
        var best: (url: URL, date: Date)?
        for name in names where name.hasPrefix(prefix) && name.hasSuffix(suffix) {
            let url = folder.appendingPathComponent(name)
            guard FileManager.default.fileExists(atPath: url.path) else { continue }
            let date = (try? url.resourceValues(forKeys: [.contentModificationDateKey]))?.contentModificationDate ?? .distantPast
            if best == nil || date > best!.date { best = (url, date) }
        }
        return best?.url
    }

    /// True when the area is already on disk for this recipe (no read).
    public static func contains(_ tile: DioramaTileID, recipeBytes: Int) -> Bool {
        existing(tile, recipeBytes: recipeBytes) != nil
    }

    // MARK: Load

    public static func load(_ tile: DioramaTileID, recipeBytes: Int) -> DioramaBakedTile? {
        guard let url = existing(tile, recipeBytes: recipeBytes),
              let packed = try? Data(contentsOf: url, options: .mappedIfSafe) else { return nil }
        guard let baked = decode(packed: packed, expectedTile: tile) else { return nil }
        // Touch it for the least-recently-used trim.
        try? FileManager.default.setAttributes([.modificationDate: Date()], ofItemAtPath: url.path)
        return baked
    }

    /// Decodes a packed `"Z4AC"` (LZ4) or legacy LZFSE `"ZAC1"` tile payload directly into a `DioramaBakedTile`.
    public static func decode(packed: Data, expectedTile tile: DioramaTileID) -> DioramaBakedTile? {
        let raw: Data
        if packed.count > 4 && packed.prefix(4).elementsEqual(lz4Magic) {
            guard let decompressed = try? (packed.dropFirst(4) as NSData).decompressed(using: .lz4) as Data else { return nil }
            raw = decompressed
        } else {
            guard let decompressed = try? (packed as NSData).decompressed(using: .lzfse) as Data else { return nil }
            raw = decompressed
        }
        var r = DioramaByteReader(raw)
        guard r.tag() == "ZAC1", r.u32() == formatVersion else { return nil }
        let x = Int(r.i32()), y = Int(r.i32())
        guard x == tile.x, y == tile.y else { return nil }
        let version = Int(r.i32())
        let halfX = r.f32(), halfY = r.f32()
        let vertexCount = Int(r.i32()), indexCount = Int(r.i32()), instanceCount = Int(r.i32())
        let lightSize = Int(r.i32()), heightSize = Int(r.i32()), shellBase = Int(r.i32()), groundIndexCount = Int(r.i32())
        func blob() -> Data? { let n = Int(r.u32()); return r.bytes(n) }
        guard let vertices = blob(), let indices = blob(), let instances = blob(), let light = blob(), let extras = blob(),
              let heightBytes = blob(), let glowBytes = blob() else { return nil }
        var heights = [Float](repeating: 0, count: heightBytes.count / 4)
        heights.withUnsafeMutableBytes { (target: UnsafeMutableRawBufferPointer) in _ = heightBytes.copyBytes(to: target) }
        let zero = SIMD4<Float>(repeating: 0)
        var glows = [SIMD4<Float>](repeating: zero, count: glowBytes.count / 16)
        glows.withUnsafeMutableBytes { (target: UnsafeMutableRawBufferPointer) in _ = glowBytes.copyBytes(to: target) }
        let moduleCount = Int(r.u32())
        var modules: [DioramaBakedTile.ModuleRange] = []
        for _ in 0..<min(moduleCount, 100_000) {
            let nameLength = Int(r.u32())
            guard let nameBytes = r.bytes(nameLength) else { return nil }
            let first = Int(r.i32()), count = Int(r.i32())
            modules.append(DioramaBakedTile.ModuleRange(name: String(decoding: nameBytes, as: UTF8.self), first: first, count: count))
        }
        let chunkCount = Int(r.u32())
        var chunks: [DioramaBakedTile.Chunk] = []
        for _ in 0..<min(chunkCount, 100_000) {
            let start = Int(r.i32()), count = Int(r.i32())
            let lx: Float = r.f32(), ly: Float = r.f32(), lz: Float = r.f32()
            let hx: Float = r.f32(), hy: Float = r.f32(), hz: Float = r.f32()
            let lo = SIMD3<Float>(lx, ly, lz), hi = SIMD3<Float>(hx, hy, hz)
            let shell = r.u8() != 0
            chunks.append(DioramaBakedTile.Chunk(indexStart: start, indexCount: count, minimum: lo, maximum: hi, shell: shell))
        }
        let heightsOK: Bool = heights.count == heightSize * heightSize
        let verticesOK: Bool = vertices.count == vertexCount * DioramaBakedTile.vertexStride
        let indicesOK: Bool = indices.count == indexCount * 4
        let lightOK: Bool = light.count == lightSize * lightSize * 4
        guard !r.failed, heightsOK, verticesOK, indicesOK, lightOK else { return nil }
        return DioramaBakedTile(tile: tile, version: version, halfX: halfX, halfY: halfY,
            vertexCount: vertexCount, indexCount: indexCount, vertices: vertices, indices: indices, modules: modules,
            instanceCount: instanceCount, instances: instances, glows: glows, lightSize: lightSize, light: light,
            heightSize: heightSize, heights: heights, shellBase: shellBase, groundIndexCount: groundIndexCount,
            extras: extras, chunks: chunks)
    }

    // MARK: Store

    /// Encodes a `DioramaBakedTile` into `"Z4AC"` LZ4-compressed binary data suitable for
    /// `ZuriAreaCache`, `ZuriGpuTileCache`, and `dar-gpu-tiles` uploads.
    public static func encode(_ baked: DioramaBakedTile) -> Data? {
        var w = Data()
        var capacity: Int = baked.vertices.count + baked.indices.count
        capacity += baked.light.count + baked.instances.count
        capacity += baked.extras.count + 65_536
        w.reserveCapacity(capacity)
        func u32(_ v: UInt32) { withUnsafeBytes(of: v.littleEndian) { w.append(contentsOf: $0) } }
        func i32(_ v: Int) { withUnsafeBytes(of: Int32(truncatingIfNeeded: v).littleEndian) { w.append(contentsOf: $0) } }
        func f32(_ v: Float) { u32(v.bitPattern) }
        func blob(_ d: Data) { u32(UInt32(d.count)); w.append(d) }
        w.append(contentsOf: Array("ZAC1".utf8))
        u32(formatVersion)
        i32(baked.tile.x); i32(baked.tile.y); i32(baked.version)
        f32(baked.halfX); f32(baked.halfY)
        i32(baked.vertexCount); i32(baked.indexCount); i32(baked.instanceCount)
        i32(baked.lightSize); i32(baked.heightSize); i32(baked.shellBase); i32(baked.groundIndexCount)
        blob(baked.vertices); blob(baked.indices); blob(baked.instances); blob(baked.light); blob(baked.extras)
        blob(baked.heights.withUnsafeBytes { Data($0) })
        blob(baked.glows.withUnsafeBytes { Data($0) })
        u32(UInt32(baked.modules.count))
        for module in baked.modules {
            let name = Data(module.name.utf8)
            u32(UInt32(name.count)); w.append(name)
            i32(module.first); i32(module.count)
        }
        u32(UInt32(baked.chunks.count))
        for chunk in baked.chunks {
            i32(chunk.indexStart); i32(chunk.indexCount)
            f32(chunk.minimum.x); f32(chunk.minimum.y); f32(chunk.minimum.z)
            f32(chunk.maximum.x); f32(chunk.maximum.y); f32(chunk.maximum.z)
            w.append(chunk.shell ? 1 : 0)
        }
        guard let compressed = try? (w as NSData).compressed(using: .lz4) as Data else { return nil }
        var packed = Data(capacity: 4 + compressed.count)
        packed.append(contentsOf: lz4Magic)
        packed.append(compressed)
        return packed
    }

    /// Writes the area in the background (never blocks the caller), then trims the folder.
    public static func store(_ baked: DioramaBakedTile, recipeBytes: Int) {
        guard let url = url(baked.tile, recipeBytes: recipeBytes) else { return }
        DispatchQueue.global(qos: .background).async {
            guard let packed = encode(baked) else { return }
            lock.lock(); defer { lock.unlock() }
            do { try packed.write(to: url, options: .atomic) } catch { return }
            knownFiles?.insert(url.lastPathComponent)
            trim()
        }
    }

    /// Removes stale builds' files and the least recently used areas beyond the budget.
    private static func trim() {
        guard let folder else { return }
        let keys: [URLResourceKey] = [.contentModificationDateKey, .fileSizeKey]
        guard let files = try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: keys) else { return }
        let marker = "-\(ownershipHash)-v\(formatVersion).zac"
        var current: [(url: URL, date: Date, size: Int64)] = []
        for file in files {
            guard file.lastPathComponent.hasSuffix(marker) else {
                try? FileManager.default.removeItem(at: file)
                knownFiles?.remove(file.lastPathComponent)
                continue
            }
            let values = try? file.resourceValues(forKeys: Set(keys))
            current.append((file, values?.contentModificationDate ?? .distantPast, Int64(values?.fileSize ?? 0)))
        }
        var total = current.reduce(Int64(0)) { $0 + $1.size }
        for file in current.sorted(by: { $0.date < $1.date }) where total > budgetBytes {
            try? FileManager.default.removeItem(at: file.url)
            knownFiles?.remove(file.url.lastPathComponent)
            total -= file.size
        }
    }
}
