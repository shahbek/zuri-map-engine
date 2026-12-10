import CoreLocation
import Foundation
import Accelerate

/// Central Dar areas shipped as `.zrt` recipes (see `tools/zuri-recipe/` and the recipe plan in
/// `docs/attachments/zuri-recipe-tiles-plan.md`), expanded on the phone into the very same
/// `DioramaBakedTile` a shipped `.zbt` gives, so drawing, reveal and landmarks are unchanged.
///
/// Format 2 rebuilds on the phone what the baker computes after placing shapes:
/// * the ground (`GROUND_GRID` + `GROUND_HAND`): the landcover grid from implicit positions, the
///   sink, the other ground pieces, then the tile clip and compaction (`ZuriRecipeGround`);
/// * the ground shadow (`SHADOW`): Pillow's own drawing commands replayed, blurred and sampled into
///   the light map's red channel (`ZuriShadowBake`).
/// Ground and shadow run side by side. Shells, instances, glows, heights and the night pools (light
/// map G/B/A) stay explicit column-coded sections. The reference is the shipped bake without the
/// light refine and per-vertex sun / sky (`tools/zuri-recipe/bake_reference.py`).
///
/// Every area of the map ships as a recipe; no finished `.zbt` areas ship. Debug builds check every expanded
/// area once against the CRC-32s the writer stored in `META` (reference ground vertices, ground
/// indices before the chunk sort, RGBA light map) and log `[Recipe] … parity`.
public nonisolated final class ZuriRecipeTiles: @unchecked Sendable {
    public static let shared = ZuriRecipeTiles()

    /// Recipe files shipped in the app, by area.
    public let index: [DioramaTileID: URL]
    /// Every area with a recipe: shipped, already downloaded, or listed by the hosted pack.
    public var available: Set<DioramaTileID> {
        lock.lock(); defer { lock.unlock() }
        return Set(index.keys).union(downloaded.keys).union(remote.keys)
    }
    /// Called (on any thread) when the hosted catalogue adds areas, so the host can refresh coverage.
    public nonisolated(unsafe) var onCatalogUpdated: (@Sendable () -> Void)?

    private let lock = NSLock()
    private var checked: Set<DioramaTileID> = []
    /// Recipes downloaded earlier into Application Support.
    private var downloaded: [DioramaTileID: URL] = [:]
    /// Recipes listed by the hosted pack but not on the phone yet.
    private var remote: [DioramaTileID: ZuriMapDataFile] = [:]
    /// One download per area at a time; later callers wait for the same task.
    private var inFlight: [DioramaTileID: Task<URL?, Never>] = [:]

    private static func tileID(_ name: String) -> DioramaTileID? {
        let parts = name.split(separator: "_")
        guard parts.count == 3, parts[0] == "z16", let x = Int(parts[1]), let y = Int(parts[2]) else { return nil }
        return DioramaTileID(z: 16, x: x, y: y)
    }

    private init() {
        var urls = Bundle.main.urls(forResourcesWithExtension: "zrt", subdirectory: nil) ?? []
        urls += Bundle.main.urls(forResourcesWithExtension: "zrt", subdirectory: "RecipeTiles") ?? []
        var found: [DioramaTileID: URL] = [:]
        for url in urls {
            guard let id = Self.tileID(url.deletingPathExtension().lastPathComponent) else { continue }
            found[id] = url
        }
        index = found
        // Recipes streamed in earlier sessions.
        let root = ZuriMapDataClient.shared.localDirectory(for: ZuriMapEngineHooks.hostedRecipeRegion)
        if let shards = try? FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: nil) {
            for shard in shards {
                guard let files = try? FileManager.default.contentsOfDirectory(at: shard, includingPropertiesForKeys: nil) else { continue }
                for url in files where url.pathExtension == "zrt" {
                    guard let id = Self.tileID(url.deletingPathExtension().lastPathComponent), found[id] == nil else { continue }
                    downloaded[id] = url
                }
            }
        }
    }

    /// Local file of an area's recipe (shipped or downloaded); nil when it still has to be fetched.
    public func recipeURL(_ tile: DioramaTileID) -> URL? {
        if let url = index[tile] { return url }
        lock.lock(); defer { lock.unlock() }
        return downloaded[tile]
    }

    /// Loads the hosted pack's catalogue so areas outside the shipped set can stream in on demand.
    /// Downloads nothing by itself.
    public func refreshRemoteCatalog(region: String = ZuriMapEngineHooks.hostedRecipeRegion) async {
        guard ZuriMapEngineHooks.hostedRecipeStreamingEnabled,
              let catalog = try? await ZuriMapDataClient.shared.catalog(region: region) else { return }
        let added: Bool = lock.withLock {
            var added = false
            for file in catalog.files where file.f.hasSuffix(".zrt") {
                guard let id = Self.tileID((file.f as NSString).deletingPathExtension) else { continue }
                if index[id] != nil { continue }
                if let local = downloaded[id] {
                    // A newer revision of a downloaded recipe replaces it on next use.
                    let size = (try? local.resourceValues(forKeys: [.fileSizeKey]))?.fileSize
                    if size == file.b { continue }
                    downloaded[id] = nil
                }
                if remote[id] == nil { added = true }
                remote[id] = file
            }
            return added
        }
        if added { onCatalogUpdated?() }
    }

    /// Makes sure an area's recipe is on the phone, downloading (SHA-256 verified) only that one
    /// file when it is missing. Returns the local URL, or nil when it is unavailable offline.
    @discardableResult
    public func ensureRecipe(_ tile: DioramaTileID) async -> URL? {
        if let url = recipeURL(tile) { return url }
        let region = ZuriMapEngineHooks.hostedRecipeRegion
        let pending: Task<URL?, Never>? = lock.withLock {
            if let task = inFlight[tile] { return task }
            guard ZuriMapEngineHooks.hostedRecipeStreamingEnabled, let file = remote[tile] else { return nil }
            // Inherits the caller's priority: the map's own loads come first, the idle warmer last.
            let task = Task<URL?, Never> {
                guard let data = try? await ZuriMapDataClient.shared.fetchFile(file, region: region) else { return nil }
                let dir = ZuriMapDataClient.shared.localDirectory(for: region).appendingPathComponent(file.d, isDirectory: true)
                let url = dir.appendingPathComponent(file.f)
                do {
                    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
                    try data.write(to: url, options: .atomic)
                } catch { return nil }
                DioramaProfiler.shared.note("[Recipe] \(tile.key) streamed (\(data.count / 1024) KB)")
                return url
            }
            inFlight[tile] = task
            return task
        }
        guard let task = pending else { return nil }
        let url = await task.value
        lock.withLock {
            inFlight[tile] = nil
            if let url { downloaded[tile] = url; remote[tile] = nil }
        }
        return url
    }

    /// The recipe's size in bytes (part of the area cache key).
    public func recipeBytes(_ tile: DioramaTileID) -> Int? {
        guard let url = recipeURL(tile) else { return nil }
        return (try? url.resourceValues(forKeys: [.fileSizeKey]))?.fileSize
    }

    /// True when the expanded area is already in the disk cache for this build.
    public func isCached(_ tile: DioramaTileID) -> Bool {
        guard let bytes = recipeBytes(tile) else { return false }
        return ZuriAreaCache.contains(tile, recipeBytes: bytes)
    }

    // MARK: Expansion

    /// Expands the area's recipe. Nil (with a `[Recipe]` log line) when there is none or it is malformed.
    public func expand(_ tile: DioramaTileID) -> DioramaBakedTile? {
        guard let url = recipeURL(tile) else { return nil }
        var clock = Clock()
        guard let file = try? Data(contentsOf: url, options: .mappedIfSafe) else {
            DioramaProfiler.shared.note("[Recipe] \(tile.key): unreadable"); return nil
        }
        guard let header = Header(file), header.x == tile.x, header.y == tile.y, header.z == 16 else {
            DioramaProfiler.shared.note("[Recipe] \(tile.key): unknown format or schema, or wrong area"); return nil
        }
        // Built before (this app build, this recipe): read it back instead of building it again.
        if !Self.parityCheckEnabled, let cached = ZuriAreaCache.load(tile, recipeBytes: file.count) {
            DioramaProfiler.shared.note(String(format: "[Recipe] %@ from cache: %.1f ms", tile.key, clock.total))
            return cached
        }
        // Every section inflates independently, so they all decode at once.
        let entries = header.entries
        var raw = [Data?](repeating: nil, count: entries.count)
        raw.withUnsafeMutableBufferPointer { slots in
            let base = slots
            DispatchQueue.concurrentPerform(iterations: entries.count) { k in
                base[k] = Self.inflate(file, entries[k])
            }
        }
        var sections: [ZuriRecipeSchema.Section: [Column]] = [:]
        for (k, entry) in entries.enumerated() {
            guard let section = ZuriRecipeSchema.Section(rawValue: entry.id) else { continue }
            guard let data = raw[k], let columns = Column.parse(data) else {
                DioramaProfiler.shared.note("[Recipe] \(tile.key): section \(entry.id) is damaged"); return nil
            }
            sections[section] = columns
        }
        let tDecode = clock.lap()
        // A cancelled load (the camera moved away) stops between stages instead of finishing for nothing.
        if Task.isCancelled { return nil }

        guard let meta = sections[.meta]?.first?.ints(), meta.count >= 10 else { DioramaProfiler.shared.note("[Recipe] \(tile.key): no META"); return nil }
        let zbtVersion = meta[0], metaVertexCount = meta[1], metaIndexCount = meta[2], metaShellBase = meta[3]
        let metaGroundIndexCount = meta[4], moduleCount = meta[5], instanceCount = meta[6], glowCount = meta[7]
        let metaLightSize = meta[8], heightSize = meta[9]
        let crcs = sections[.meta]?[safe: 1]?.ints() ?? []
        guard metaShellBase <= metaVertexCount, metaGroundIndexCount <= metaIndexCount, metaLightSize > 0, metaLightSize < 4096,
              let gridColumns = sections[.groundGrid], let groundColumns = sections[.groundHand],
              let shellColumns = sections[.shellHand] else {
            DioramaProfiler.shared.note("[Recipe] \(tile.key): counts, ground or shells missing"); return nil
        }
        // Light is never baked: sun, shadows, sky, AO, bounce and lamps are all worked out at draw time
        // (ZuriLighting). The old ground shadow, lamp pools and wall sun only run for the developer
        // parity check, and only when the recipe still carries its SHADOW / LIGHT sections.
        let shadowCommands = sections[.shadow].flatMap { Self.shadowCommands($0) }
        let bakeLight = Self.parityCheckEnabled && shadowCommands != nil && sections[.light] != nil
        let lightSize = bakeLight ? metaLightSize : 1

        guard let instanceColumns = sections[.instances],
              let modules = Self.modules(instanceColumns.first, count: moduleCount) else {
            DioramaProfiler.shared.note("[Recipe] \(tile.key): instances damaged"); return nil
        }

        // Three independent jobs side by side (each also spreads over cores inside):
        //   0  ground rebuild;
        //   1  ground shadow, then the night pools into the same light map;
        //   2  shells (vertices, triangles, extras) and instances in their own buffers, then the wall
        //      sun on the graphics chip, which needs only the shells, trees and instances.
        // The shells are built against index base 0 and moved behind the ground afterwards.
        let vertexStride = DioramaBakedTile.vertexStride
        let shellVertexCount = metaVertexCount - metaShellBase
        let shellIndexCount = metaIndexCount - metaGroundIndexCount
        var light = Data(count: lightSize * lightSize * 4)
        var shellVertices = Data(count: max(shellVertexCount, 0) * vertexStride)
        var shellIndices = Data(count: max(shellIndexCount, 0) * 4)
        var extras = Data(count: max(shellVertexCount, 0) * DioramaBakedTile.extraStride)
        let work = Jobs()
        let lightColumns = sections[.light]
        let halfX = header.halfX, halfY = header.halfY
        light.withUnsafeMutableBytes { (lm: UnsafeMutableRawBufferPointer) in
        shellVertices.withUnsafeMutableBytes { (sv: UnsafeMutableRawBufferPointer) in
        shellIndices.withUnsafeMutableBytes { (si: UnsafeMutableRawBufferPointer) in
        extras.withUnsafeMutableBytes { (ex: UnsafeMutableRawBufferPointer) in
            let lightTarget = lm, shellTarget = sv, indexTarget = si, extraTarget = ex
            DispatchQueue.concurrentPerform(iterations: 3) { job in
                let started = CFAbsoluteTimeGetCurrent()
                switch job {
                case 0:
                    let exact = Self.parityCheckEnabled
                    do {
                        work.ground = try ZuriRecipeGround.build(grid: gridColumns, hand: groundColumns,
                                                                 sinkLimitCm: exact ? nil : ZuriRecipeGround.runtimeSinkLimitCm,
                                                                 skirts: false,
                                                                 fastEncode: !exact)
                    }
                    catch { work.groundFailure = String(describing: error) }
                    work.groundMs = (CFAbsoluteTimeGetCurrent() - started) * 1000
                case 1:
                    // Parity check only: the exact Swift port of the reference ground shadow and pools.
                    guard bakeLight, let commands = shadowCommands else { work.shadowOK = true; work.poolsOK = true; return }
                    work.shadowOK = ZuriShadowBake.bake(commands, lightSize: lightSize, into: lightTarget)
                    work.shadowMs = (CFAbsoluteTimeGetCurrent() - started) * 1000
                    // Pools rewrite G, B, A of every texel, so they follow the shadow (R) in this job.
                    work.poolsOK = work.shadowOK && Self.pools(lightColumns, size: lightSize, into: lightTarget)
                    work.poolsMs = (CFAbsoluteTimeGetCurrent() - started) * 1000 - work.shadowMs
                default:
                    guard shellVertexCount >= 0, shellIndexCount >= 0,
                          Self.fillVertices(shellColumns, into: shellTarget, first: 0, count: shellVertexCount),
                          Self.fillIndices(shellColumns[safe: 13], into: indexTarget, first: 0, count: shellIndexCount, base: 0),
                          Self.fillExtras(shellColumns, into: extraTarget, count: shellVertexCount) else { return }
                    work.shellsOK = true
                    guard var instances = Self.instances(instanceColumns, count: instanceCount) else { return }
                    work.shellsMs = (CFAbsoluteTimeGetCurrent() - started) * 1000
                    guard bakeLight else { work.instances = instances; return }
                    // Parity check only: the reference wall sun and sky on buildings and instances.
                    let gpu = ZuriShellLightGPU.shared?.bake(vertices: shellTarget, indices: UnsafeRawBufferPointer(indexTarget),
                        shellBase: 0, vertexCount: shellVertexCount, groundIndexCount: 0, indexCount: shellIndexCount,
                        instances: &instances, modules: modules, halfX: halfX, halfY: halfY) ?? false
                    if !gpu {
                        ZuriShellLight.bake(vertices: shellTarget, indices: UnsafeRawBufferPointer(indexTarget), shellBase: 0,
                                            vertexCount: shellVertexCount, groundIndexCount: 0, indexCount: shellIndexCount,
                                            instances: &instances, modules: modules, halfX: halfX, halfY: halfY)
                    }
                    work.wallOnGPU = gpu
                    work.instances = instances
                    work.wallMs = (CFAbsoluteTimeGetCurrent() - started) * 1000 - work.shellsMs
                }
            }
        }
        }
        }
        }
        guard let ground = work.ground else {
            DioramaProfiler.shared.note("[Recipe] \(tile.key): ground rebuild failed: \(work.groundFailure)"); return nil
        }
        guard work.shadowOK else { DioramaProfiler.shared.note("[Recipe] \(tile.key): shadow bake failed"); return nil }
        guard work.shellsOK else { DioramaProfiler.shared.note("[Recipe] \(tile.key): geometry columns do not match the counts"); return nil }
        guard var instances = work.instances else { DioramaProfiler.shared.note("[Recipe] \(tile.key): instances damaged"); return nil }
        var liveInstanceCount = instanceCount
        var liveModules = modules
        guard work.poolsOK, let heights = sections[.heights]?.first?.floats(), heights.count == heightSize * heightSize else {
            DioramaProfiler.shared.note("[Recipe] \(tile.key): night pools or heights damaged"); return nil
        }
        // The rebuilt ground is used as it is: when its counts differ from META the area still shows
        // (the shells simply follow the ground), and the log says by how much.
        let groundMatches = ground.baseVertexCount == metaShellBase && ground.baseIndexCount == metaGroundIndexCount
        if !groundMatches {
            DioramaProfiler.shared.note("[Recipe] \(tile.key): ground counts differ from META: vertices \(ground.baseVertexCount) vs \(metaShellBase), indices \(ground.baseIndexCount) vs \(metaGroundIndexCount); shown anyway")
        }
        let tJobs = clock.lap()
        if Task.isCancelled { return nil }

        var glows: [SIMD4<Float>] = []
        if let g = sections[.glows]?.first?.floats(), g.count == glowCount * 8 {
            for k in 0..<glowCount {
                let o = k * 8
                glows.append(SIMD4(g[o], g[o + 1], g[o + 2], g[o + 3]))
                glows.append(SIMD4(SIMD3(g[o + 5], g[o + 6], g[o + 7]) * g[o + 4], 0))
            }
        } else if glowCount > 0 { DioramaProfiler.shared.note("[Recipe] \(tile.key): glows damaged"); return nil }

        // Ground first, shells behind it (their indices moved up by the ground's vertex count).
        let shellBase = ground.vertexCount
        var groundIndexCount = ground.indices.count
        let vertexCount = shellBase + shellVertexCount
        var indexCount = groundIndexCount + shellIndexCount
        var vertices = Data(count: vertexCount * vertexStride)
        var indices = Data(count: indexCount * 4)
        vertices.withUnsafeMutableBytes { (v: UnsafeMutableRawBufferPointer) in
            guard let to = v.baseAddress else { return }
            ground.vertices.withUnsafeBytes { (g: UnsafeRawBufferPointer) in
                if let from = g.baseAddress { memcpy(to, from, min(g.count, shellBase * vertexStride)) }
            }
            shellVertices.withUnsafeBytes { (sv: UnsafeRawBufferPointer) in
                if let from = sv.baseAddress { memcpy(to + shellBase * vertexStride, from, sv.count) }
            }
        }
        indices.withUnsafeMutableBytes { (ix: UnsafeMutableRawBufferPointer) in
            guard let to = ix.baseAddress else { return }
            ground.indices.withUnsafeBytes { (g: UnsafeRawBufferPointer) in
                if let from = g.baseAddress { memcpy(to, from, g.count) }
            }
            shellIndices.withUnsafeBytes { (si: UnsafeRawBufferPointer) in
                guard let from = si.baseAddress, shellIndexCount > 0 else { return }
                var offset = Int32(truncatingIfNeeded: shellBase)
                vDSP_vsaddi(from.assumingMemoryBound(to: Int32.self), 1, &offset,
                            (to + groundIndexCount * 4).assumingMemoryBound(to: Int32.self), 1, vDSP_Length(shellIndexCount))
            }
        }
        let tJoin = clock.lap()

        // The exactness check costs seconds in an unoptimised build, so it runs only when asked for
        // (Developer setting); every area already matches the reference offline.
        let parity = bakeLight && groundMatches
        let groundIndexBytes = parity ? indices.prefix(groundIndexCount * 4) : Data()
        // Fewer ground triangles: the land grid sunk under roads and plots is always covered, so it
        // is dropped (never when checking exactness against the reference).
        if !parity {
            if Task.isCancelled { return nil }
            let kept = Self.cullSunkGround(indices: &indices, groundIndexCount: groundIndexCount, shellIndexCount: shellIndexCount,
                                           vertices: vertices, groundVertexCount: shellBase, heights: heights,
                                           heightSize: heightSize, halfX: halfX, halfY: halfY)
            if kept < groundIndexCount {
                DioramaProfiler.shared.note("[Recipe] \(tile.key): ground \(groundIndexCount / 3) -> \(kept / 3) triangles (sunk land grid dropped)")
                indexCount -= groundIndexCount - kept
                groundIndexCount = kept
            }
            let keptWater = Self.cullNarrowWaterways(indices: &indices, groundIndexCount: groundIndexCount,
                                                     shellIndexCount: shellIndexCount, vertices: vertices,
                                                     groundVertexCount: shellBase)
            if keptWater < groundIndexCount {
                DioramaProfiler.shared.note("[Recipe] \(tile.key): dropped \((groundIndexCount - keptWater) / 3) narrow drain/ditch/stream triangles")
                indexCount -= groundIndexCount - keptWater
                groundIndexCount = keptWater
            }
        }
        let tCull = clock.lap()

        if !parity {
            if Task.isCancelled { return nil }
            let footprints = Self.landmarkFootprints(origin: tile.centre, reach: Double(Swift.max(halfX, halfY)) + 200)
            let removed = Self.cullLandmarkShells(indices: &indices, vertices: vertices, groundIndexCount: groundIndexCount,
                                                  groundVertexCount: shellBase, origin: tile.centre, footprints: footprints)
            if removed > 0 {
                indexCount -= removed
                DioramaProfiler.shared.note("[Recipe] \(tile.key): dropped \(removed / 3) shell triangles inside landmark footprints")
            }
            if Task.isCancelled { return nil }
            // More, larger trees on open land and around the existing ones (darkened in the shader);
            // before the landmark cull, so none lands inside a landmark.
            let treesBefore = liveInstanceCount
            liveInstanceCount = ZuriTreeScatter.addTrees(instances: &instances, count: liveInstanceCount, modules: &liveModules,
                vertices: vertices, indices: indices, groundIndexCount: groundIndexCount, indexCount: indexCount,
                heights: heights, heightSize: heightSize, halfX: halfX, halfY: halfY,
                seed: UInt64(truncatingIfNeeded: tile.key.utf8.reduce(5381) { ($0 &* 33) &+ Int($1) }))
            if liveInstanceCount > treesBefore {
                DioramaProfiler.shared.note("[Recipe] \(tile.key): added \(liveInstanceCount - treesBefore) trees")
            }
            let before = liveInstanceCount
            liveInstanceCount = Self.cullLandmarkInstances(instances: &instances, count: liveInstanceCount,
                                                           modules: &liveModules, origin: tile.centre, footprints: footprints)
            if liveInstanceCount < before {
                DioramaProfiler.shared.note("[Recipe] \(tile.key): dropped \(before - liveInstanceCount) instances inside landmark footprints")
            }
        }
        let tTrees = clock.lap()
        if Task.isCancelled { return nil }

        let (sorted, chunks) = DioramaBakedTile.chunked(indices: indices, vertices: vertices, vertexCount: vertexCount, shellBase: shellBase,
                                                        groundIndexCount: groundIndexCount, halfX: halfX, halfY: halfY)
        let tChunks = clock.lap()
        let baked = DioramaBakedTile(tile: tile, version: zbtVersion, halfX: halfX, halfY: halfY,
            vertexCount: vertexCount, indexCount: indexCount, vertices: vertices, indices: sorted, modules: liveModules,
            instanceCount: liveInstanceCount, instances: instances, glows: glows, lightSize: lightSize, light: light,
            heightSize: heightSize, heights: heights, shellBase: shellBase, groundIndexCount: groundIndexCount,
            extras: extras, chunks: chunks)
        DioramaProfiler.shared.note(String(format: "[Recipe] %@ %@ %.0f KB: decode %.1f ms, jobs %.1f (ground %.1f | shadow %.1f + pools %.1f | shells %.1f + wall sun %.1f %@), join %.1f, cull %.1f, trees %.1f, chunks %.1f, total %.1f ms",
                     tile.key, Self.deviceModel, Double(file.count) / 1024, tDecode, tJobs, work.groundMs, work.shadowMs, work.poolsMs,
                     work.shellsMs, work.wallMs, work.wallOnGPU ? "GPU" : "CPU", tJoin, tCull, tTrees, tChunks, clock.total))
        if parity { checkParity(baked, groundIndices: groundIndexBytes, expected: crcs) }
        else { ZuriAreaCache.store(baked, recipeBytes: file.count) }
        return baked
    }

    /// Results of the three side-by-side jobs (each slot is written by one job only).
    nonisolated private final class Jobs: @unchecked Sendable {
        var ground: ZuriRecipeGround.Result?
        var groundFailure = ""
        var shadowOK = false, poolsOK = false, shellsOK = false, wallOnGPU = false
        var instances: Data?
        var groundMs = 0.0, shadowMs = 0.0, poolsMs = 0.0, shellsMs = 0.0, wallMs = 0.0
    }

    // MARK: Parity (on request)

    public static let parityKey = "zuri.recipe.parity"
    public static var parityCheckEnabled: Bool { UserDefaults.standard.bool(forKey: parityKey) }

    /// Once per area: CRC-32 of the rebuilt ground vertices, the ground indices before the chunk
    /// sort and the RGBA light map against the reference values the writer stored in META.
    /// Format 2 is exact by design, so anything but "exact" is a bug in the phone's rebuild.
    private func checkParity(_ recipe: DioramaBakedTile, groundIndices: Data, expected: [Int]) {
        lock.lock()
        let first = checked.insert(recipe.tile).inserted
        lock.unlock()
        guard first else { return }
        guard expected.count >= 3 else { DioramaProfiler.shared.note("[Recipe] \(recipe.tile.key) parity unknown: no CRCs in META"); return }
        let got = [Self.crc32(recipe.vertices.prefix(recipe.shellBase * DioramaBakedTile.vertexStride)),
                   Self.crc32(groundIndices), Self.crc32(recipe.light)]
        let names = ["ground vertices", "ground triangles", "light map (shadow + pools)"]
        let failures = (0..<3).filter { Int(got[$0]) != expected[$0] }.map { names[$0] }
        DioramaProfiler.shared.note("[Recipe] \(recipe.tile.key) parity " + (failures.isEmpty ? "exact (ground, triangles, light map)" : "FAILED: " + failures.joined(separator: ", ")))
    }

    private static let crcTable: [UInt32] = (0..<256).map { n -> UInt32 in
        var c = UInt32(n)
        for _ in 0..<8 { c = c & 1 != 0 ? 0xEDB8_8320 ^ (c >> 1) : c >> 1 }
        return c
    }

    /// Drops whole skill-tile buildings that stand on a bespoke landmark outline (the app draws its
    /// own model there). Never single triangles: a building is the set of shell triangles joined by
    /// shared or coincident vertices (walls, roof and folded kit blocks), and it goes only when its
    /// centre lies inside the grown outline. Cutting triangle by triangle used to open see-through
    /// walls and leave windows floating on every neighbour that reached into an outline; the baker
    /// now also pulls neighbours clear of the outlines (tools/skill-tiles/scene.resolve_overlaps).
    /// Returns how many shell indices were removed.
    public nonisolated struct LandmarkMask {
        public let ring: [DV2]
        public let buffer: Double
        public init(ring: [DV2], buffer: Double) { self.ring = ring; self.buffer = buffer }
    }

    public static func cullLandmarkShells(indices: inout Data, vertices: Data, groundIndexCount: Int, groundVertexCount: Int,
                                   origin: CLLocationCoordinate2D, footprints: [LandmarkMask]? = nil) -> Int {
        let masks = footprints ?? landmarkFootprints(origin: origin)
        guard !masks.isEmpty else { return 0 }
        let stride = DioramaBakedTile.vertexStride
        let total = indices.count / 4
        let vertexCount = vertices.count / stride
        guard total > groundIndexCount, groundIndexCount % 3 == 0, total % 3 == 0,
              vertices.count >= groundVertexCount * stride, vertexCount > 0 else { return 0 }
        let boxes = masks.map { DioramaRect.bounding($0.ring).expanded(by: $0.buffer) }
        // Buildings reaching into an outline are collected from this neighbourhood only.
        let regions = boxes.map { $0.expanded(by: 150) }
        var removed = 0
        var write = groundIndexCount
        indices.withUnsafeMutableBytes { (iraw: UnsafeMutableRawBufferPointer) in
            vertices.withUnsafeBytes { (vraw: UnsafeRawBufferPointer) in
                guard let ib = iraw.baseAddress?.assumingMemoryBound(to: UInt32.self),
                      let vb = vraw.baseAddress else { return }
                func xy(_ index: UInt32) -> DV2 {
                    let o = Int(index) * stride
                    let unit = vb.load(fromByteOffset: o + 13, as: UInt8.self) & 128 != 0 ? 0.02 : 0.01
                    return DV2(Double(vb.loadUnaligned(fromByteOffset: o, as: Int16.self)) * unit,
                               Double(vb.loadUnaligned(fromByteOffset: o + 2, as: Int16.self)) * unit)
                }
                func near(_ p: DV2) -> Bool { regions.contains { $0.contains(p) } }
                let triCount = (total - groundIndexCount) / 3
                var candidate = [Bool](repeating: false, count: triCount)
                var any = false
                for t in 0..<triCount {
                    let r = groundIndexCount + t * 3
                    let a = ib[r], b = ib[r + 1], c = ib[r + 2]
                    guard Int(max(a, max(b, c))) < vertexCount else { continue }
                    if near(xy(a)) || near(xy(b)) || near(xy(c)) { candidate[t] = true; any = true }
                }
                guard any else { return }
                var parent = [Int32](repeating: -1, count: vertexCount)
                func find(_ v: Int32) -> Int32 {
                    var x = v
                    while parent[Int(x)] >= 0 && parent[Int(x)] != x { x = parent[Int(x)] }
                    var y = v
                    while parent[Int(y)] >= 0 && parent[Int(y)] != x { let n = parent[Int(y)]; parent[Int(y)] = x; y = n }
                    return x
                }
                func join(_ p: Int32, _ q: Int32) {
                    if parent[Int(p)] < 0 { parent[Int(p)] = p }
                    if parent[Int(q)] < 0 { parent[Int(q)] = q }
                    let rp = find(p), rq = find(q)
                    if rp != rq { parent[Int(max(rp, rq))] = min(rp, rq) }
                }
                var welded: [UInt64: Int32] = [:]
                func weld(_ v: UInt32) {
                    let o = Int(v) * stride
                    let key = UInt64(vb.loadUnaligned(fromByteOffset: o, as: UInt16.self))
                        | UInt64(vb.loadUnaligned(fromByteOffset: o + 2, as: UInt16.self)) << 16
                        | UInt64(vb.loadUnaligned(fromByteOffset: o + 4, as: UInt16.self)) << 32
                    if let first = welded[key] { join(first, Int32(v)) } else { welded[key] = Int32(v); join(Int32(v), Int32(v)) }
                }
                for t in 0..<triCount where candidate[t] {
                    let r = groundIndexCount + t * 3
                    let a = ib[r], b = ib[r + 1], c = ib[r + 2]
                    weld(a); weld(b); weld(c)
                    join(Int32(a), Int32(b)); join(Int32(a), Int32(c))
                }
                // Area-weighted plan centre of every building in the neighbourhood.
                var sum: [Int32: (x: Double, y: Double, w: Double)] = [:]
                for t in 0..<triCount where candidate[t] {
                    let r = groundIndexCount + t * 3
                    let pa = xy(ib[r]), pb = xy(ib[r + 1]), pc = xy(ib[r + 2])
                    let w = max(abs((pb.x - pa.x) * (pc.y - pa.y) - (pb.y - pa.y) * (pc.x - pa.x)), 1e-4)
                    let root = find(Int32(ib[r]))
                    var s = sum[root] ?? (0, 0, 0)
                    s.x += (pa.x + pb.x + pc.x) / 3 * w; s.y += (pa.y + pb.y + pc.y) / 3 * w; s.w += w
                    sum[root] = s
                }
                var drop = Set<Int32>()
                for (root, s) in sum where s.w > 0 {
                    let centre = DV2(s.x / s.w, s.y / s.w)
                    for index in masks.indices where boxes[index].contains(centre) {
                        let mask = masks[index]
                        if DioramaPolygon.contains(mask.ring, centre)
                            || DioramaPolygon.distanceToRing(mask.ring, centre) <= mask.buffer {
                            drop.insert(root); break
                        }
                    }
                }
                guard !drop.isEmpty else { return }
                for t in 0..<triCount {
                    let r = groundIndexCount + t * 3
                    let a = ib[r], b = ib[r + 1], c = ib[r + 2]
                    if candidate[t] && drop.contains(find(Int32(a))) { removed += 3; continue }
                    ib[write] = a; ib[write + 1] = b; ib[write + 2] = c
                    write += 3
                }
            }
        }
        if removed > 0 { indices.removeSubrange(write * 4..<indices.count) }
        return removed
    }

    /// True when a point is inside a landmark ring or within its exact Euclidean buffer plus
    /// `extra` metres. Points outside every ring's expanded box are rejected first: measuring the
    /// edge distance for every triangle in a tile is what held the first frame for minutes.
    /// Exact distance buffering avoids `DioramaPolygon.offset` returning nil on concave footprints
    /// (which previously dropped the buffer to 0 m and left overhanging procedural cornices/rails
    /// floating around landmark footprints).
    private static func landmarkCovers(_ masks: [LandmarkMask], _ boxes: [DioramaRect], extra: Double, _ p: DV2) -> Bool {
        for index in masks.indices {
            let box = boxes[index]
            if p.x < box.minX || p.x > box.maxX || p.y < box.minY || p.y > box.maxY { continue }
            let mask = masks[index]
            if DioramaPolygon.contains(mask.ring, p) || DioramaPolygon.distanceToRing(mask.ring, p) <= mask.buffer + extra {
                return true
            }
        }
        return false
    }

    private static var mapOutlines: [ZuriLandmarkOutline] { ZuriMapEngineHooks.landmarkOutlines() }

    /// Landmark masks in the frame of `origin`. With `reach` (metres from the origin, per axis), only
    /// the landmarks near the area: every shell triangle and instance was tested against every
    /// landmark in the city, which made each first build of an area take seconds longer.
    private static func landmarkFootprints(origin: CLLocationCoordinate2D, reach: Double? = nil) -> [LandmarkMask] {
        let projection = DioramaProjection(origin: origin)
        return mapOutlines.compactMap { site in
            let source = site.ring.map { projection.local(longitude: $0[0], latitude: $0[1]) }
            guard source.count >= 3 else { return nil }
            if let reach {
                let box = DioramaRect.bounding(source)
                if box.maxX < -reach || box.minX > reach || box.maxY < -reach || box.minY > reach { return nil }
            }
            let clean = DioramaPolygon.clean(source, flags: Array(repeating: false, count: source.count)).points
            guard clean.count >= 3 else { return nil }
            let ccw = DioramaPolygon.counterClockwise(clean)
            let buffer: Double = switch site.id {
            case "kariakoo-market": 4.0
            case "crdb-hq", "nssf-hq", "vodacom-hq", "rita-tower", "harbour-control-tower": 3.5
            default: 1.8
            }
            return LandmarkMask(ring: ccw, buffer: buffer)
        }
    }

    /// Drops prop instances (mall canopies, trees, kit blocks) whose anchor lies inside a landmark mask.
    /// Instances are drawn per module range (first, count), so the compaction runs module by module
    /// and rewrites every range: compacting the flat array alone shifted every later module onto
    /// another module's records (trees, lamps and tanks drawn at the wrong places).
    public static func cullLandmarkInstances(instances: inout Data, count: Int, modules: inout [DioramaBakedTile.ModuleRange],
                                      origin: CLLocationCoordinate2D, footprints: [LandmarkMask]? = nil) -> Int {
        let masks = footprints ?? landmarkFootprints(origin: origin)
        guard !masks.isEmpty, count > 0 else { return count }
        let stride = DioramaBakedTile.instanceStride
        guard instances.count >= count * stride else { return count }
        let extra = 0.8
        let boxes = masks.map { DioramaRect.bounding($0.ring).expanded(by: $0.buffer + extra) }
        // Ranges must be ordered and disjoint for an in-place compaction; otherwise leave all as is.
        var end = 0
        for m in modules {
            guard m.first >= end, m.count >= 0, m.first + m.count <= count else { return count }
            end = m.first + m.count
        }
        var write = 0
        var rebuilt: [DioramaBakedTile.ModuleRange] = []
        rebuilt.reserveCapacity(modules.count)
        instances.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress else { return }
            for m in modules {
                let first = write
                for i in m.first..<(m.first + m.count) {
                    let o = i * stride
                    let x = Double(base.loadUnaligned(fromByteOffset: o, as: Float.self))
                    let y = Double(base.loadUnaligned(fromByteOffset: o + 4, as: Float.self))
                    if Self.landmarkCovers(masks, boxes, extra: extra, DV2(x, y)) { continue }
                    if write != i { memmove(base + write * stride, base + o, stride) }
                    write += 1
                }
                rebuilt.append(DioramaBakedTile.ModuleRange(name: m.name, first: first, count: write - first))
            }
        }
        guard rebuilt.count == modules.count else { return count }
        modules = rebuilt
        if write * stride < instances.count { instances.removeSubrange(write * stride..<instances.count) }
        return write
    }

    public static func cullLandmarkGlows(glows: inout [SIMD4<Float>], origin: CLLocationCoordinate2D,
                                  footprints: [LandmarkMask]? = nil) -> Int {
        let masks = footprints ?? landmarkFootprints(origin: origin)
        guard !masks.isEmpty, !glows.isEmpty else { return 0 }
        let extra = 0.8
        let boxes = masks.map { DioramaRect.bounding($0.ring).expanded(by: $0.buffer + extra) }
        var kept: [SIMD4<Float>] = []
        var removed = 0
        var i = 0
        while i < glows.count {
            let p = DV2(Double(glows[i].x), Double(glows[i].y))
            if Self.landmarkCovers(masks, boxes, extra: extra, p) {
                removed += 1
                i += glows.count > i + 1 ? 2 : 1
                continue
            }
            kept.append(glows[i])
            if i + 1 < glows.count { kept.append(glows[i + 1]) }
            i += 2
        }
        glows = kept
        return removed
    }

    /// Drops land-grid ground triangles (pattern 9) whose three corners all sit more than 0.07 m below
    /// the ground surface AND that the other ground (roads, pavements, plots, parks) really covers.
    /// The runtime sink is clamped to 8 cm (ZuriRecipeGround.runtimeSinkLimitCm), hence 0.07 m.
    /// The recipe sinks every grid node within 2 m of that ground, so a sunk 3 m cell can still stick
    /// out past a plot's edge: dropping it there opened stair-stepped holes. Coverage is sampled on a
    /// 1 m lattice (cell centres inside a covering triangle); a grid triangle goes only when every
    /// lattice point of its box, grown by 1 m, is covered. Compacts the ground indices in place,
    /// moves the shell indices down behind them, and returns the new ground index count.
    /// Drops narrow roadside water drains, ditches, and tiny streams (`pattern == 12`) while keeping
    /// real rivers, canals, lakes, ponds, pools (`25`), and ocean (`26`). Groups `pattern == 12`
    /// triangles into connected components by vertex index and drops any component whose maximum
    /// `coast` (inward half-width to boundary) is under `2.1 m` (ditches <= 0.6 m, drains <= 0.8 m,
    /// narrow streams <= 1.5 m; canals >= 3 m, rivers >= 6 m).
    public static func cullNarrowWaterways(indices: inout Data, groundIndexCount: Int, shellIndexCount: Int,
                                           vertices: Data, groundVertexCount: Int) -> Int {
        guard groundIndexCount >= 3,
              indices.count >= (groundIndexCount + shellIndexCount) * 4,
              vertices.count >= groundVertexCount * DioramaBakedTile.vertexStride else { return groundIndexCount }
        let stride = DioramaBakedTile.vertexStride
        // coast is stored as UInt16 at byte offset 14: metres = (Float(raw) - 32768.0) * 0.1
        // 2.1 m => raw threshold 32789.
        let minKeepCoastRaw: UInt16 = 32789
        var kept = groundIndexCount
        vertices.withUnsafeBytes { (vraw: UnsafeRawBufferPointer) in
            indices.withUnsafeMutableBytes { (iraw: UnsafeMutableRawBufferPointer) in
                guard let vb = vraw.baseAddress,
                      let ib = iraw.baseAddress?.assumingMemoryBound(to: UInt32.self) else { return }

                // Pass 1: find all pattern == 12 triangles and build connected components over their vertices.
                var waterTris: [Int] = []
                var parent = [Int: Int]()
                var maxCoast = [Int: UInt16]()

                func find(_ x: Int) -> Int {
                    var r = x
                    while let p = parent[r], p != r { r = p }
                    var cur = x
                    while let p = parent[cur], p != r {
                        parent[cur] = r
                        cur = p
                    }
                    return r
                }
                func ensure(_ v: Int) {
                    if parent[v] == nil {
                        parent[v] = v
                        maxCoast[v] = vb.loadUnaligned(fromByteOffset: v * stride + 14, as: UInt16.self)
                    }
                }
                func unite(_ a: Int, _ b: Int) {
                    let ra = find(a), rb = find(b)
                    if ra != rb {
                        parent[rb] = ra
                        let ca = maxCoast[ra] ?? 0
                        let cb = maxCoast[rb] ?? 0
                        if cb > ca { maxCoast[ra] = cb }
                    }
                }

                var t = 0
                while t + 2 < groundIndexCount {
                    let a = Int(ib[t]), b = Int(ib[t + 1]), c = Int(ib[t + 2])
                    if a < groundVertexCount && b < groundVertexCount && c < groundVertexCount
                        && vb.load(fromByteOffset: a * stride + 12, as: UInt8.self) == 12
                        && vb.load(fromByteOffset: b * stride + 12, as: UInt8.self) == 12
                        && vb.load(fromByteOffset: c * stride + 12, as: UInt8.self) == 12 {
                        waterTris.append(t)
                        ensure(a); ensure(b); ensure(c)
                        unite(a, b); unite(b, c)
                    }
                    t += 3
                }
                guard !waterTris.isEmpty else { return }

                // Pass 2: check if any water component is narrow (< 2.1 m half-width).
                var dropSet = Set<Int>()
                for tri in waterTris {
                    let root = find(Int(ib[tri]))
                    if (maxCoast[root] ?? 0) < minKeepCoastRaw {
                        dropSet.insert(tri)
                    }
                }
                guard !dropSet.isEmpty else { return }

                // Pass 3: compact ground indices and shift shell indices down cleanly.
                var write = 0
                t = 0
                while t + 2 < groundIndexCount {
                    if !dropSet.contains(t) {
                        if write != t {
                            ib[write] = ib[t]
                            ib[write + 1] = ib[t + 1]
                            ib[write + 2] = ib[t + 2]
                        }
                        write += 3
                    }
                    t += 3
                }
                if write < groundIndexCount {
                    if shellIndexCount > 0 {
                        memmove(ib.advanced(by: write), ib.advanced(by: groundIndexCount), shellIndexCount * 4)
                    }
                    kept = write
                }
            }
        }
        return kept
    }

    public static func cullSunkGround(indices: inout Data, groundIndexCount: Int, shellIndexCount: Int, vertices: Data,
                               groundVertexCount: Int, heights: [Float], heightSize: Int, halfX: Float, halfY: Float) -> Int {
        guard heightSize >= 2, halfX > 0, halfY > 0, groundIndexCount >= 3,
              indices.count >= (groundIndexCount + shellIndexCount) * 4,
              vertices.count >= groundVertexCount * DioramaBakedTile.vertexStride else { return groundIndexCount }
        let stride = DioramaBakedTile.vertexStride
        let n = Float(heightSize - 1)
        let inv2HalfX = n / (2 * halfX)
        let inv2HalfY = n / (2 * halfY)
        var kept = groundIndexCount
        heights.withUnsafeBufferPointer { hp in
            vertices.withUnsafeBytes { (vraw: UnsafeRawBufferPointer) in
                indices.withUnsafeMutableBytes { (iraw: UnsafeMutableRawBufferPointer) in
                    guard let vb = vraw.baseAddress, let ib = iraw.baseAddress?.assumingMemoryBound(to: UInt32.self),
                          let h = hp.baseAddress else { return }
                    @inline(__always) func sunk(_ index: UInt32) -> Bool {
                        let v = Int(index)
                        guard v < groundVertexCount else { return false }
                        let o = v * stride
                        guard vb.load(fromByteOffset: o + 12, as: UInt8.self) == 9 else { return false }
                        let x = Float(vb.loadUnaligned(fromByteOffset: o, as: Int16.self)) * 0.01
                        let y = Float(vb.loadUnaligned(fromByteOffset: o + 2, as: Int16.self)) * 0.01
                        let z = Float(vb.loadUnaligned(fromByteOffset: o + 4, as: Int16.self)) * 0.01
                        let fx = (x + halfX) * inv2HalfX, fy = (halfY - y) * inv2HalfY
                        let c = min(max(Int(fx.rounded(.down)), 0), heightSize - 2)
                        let r = min(max(Int(fy.rounded(.down)), 0), heightSize - 2)
                        let tx = min(max(fx - Float(c), 0), 1), ty = min(max(fy - Float(r), 0), 1)
                        let r0 = r * heightSize + c
                        let r1 = r0 + heightSize
                        let top = h[r0] + (h[r0 + 1] - h[r0]) * tx
                        let bottom = h[r1] + (h[r1 + 1] - h[r1]) * tx
                        return z < top + (bottom - top) * ty - 0.11
                    }

                    // Pass 1: find candidate sunk pat==9 triangles FIRST (typically <1% of ground).
                    // If none exist, exit immediately without rasterizing anything.
                    var sunkTris: [Int] = []
                    var sunkMinX = Float.greatestFiniteMagnitude, sunkMaxX = -Float.greatestFiniteMagnitude
                    var sunkMinY = Float.greatestFiniteMagnitude, sunkMaxY = -Float.greatestFiniteMagnitude
                    var t = 0
                    while t + 2 < groundIndexCount {
                        let a = ib[t], b = ib[t + 1], c = ib[t + 2]
                        let ai = Int(a)
                        if ai < groundVertexCount && vb.load(fromByteOffset: ai * stride + 12, as: UInt8.self) == 9
                            && sunk(a) && sunk(b) && sunk(c) {
                            sunkTris.append(t)
                            let oa = ai * stride, ob = Int(b) * stride, oc = Int(c) * stride
                            let ax = Float(vb.loadUnaligned(fromByteOffset: oa, as: Int16.self)) * 0.01
                            let ay = Float(vb.loadUnaligned(fromByteOffset: oa + 2, as: Int16.self)) * 0.01
                            let bx = Float(vb.loadUnaligned(fromByteOffset: ob, as: Int16.self)) * 0.01
                            let by = Float(vb.loadUnaligned(fromByteOffset: ob + 2, as: Int16.self)) * 0.01
                            let cx = Float(vb.loadUnaligned(fromByteOffset: oc, as: Int16.self)) * 0.01
                            let cy = Float(vb.loadUnaligned(fromByteOffset: oc + 2, as: Int16.self)) * 0.01
                            let loX = min(ax, min(bx, cx)), hiX = max(ax, max(bx, cx))
                            let loY = min(ay, min(by, cy)), hiY = max(ay, max(by, cy))
                            if loX < sunkMinX { sunkMinX = loX }
                            if hiX > sunkMaxX { sunkMaxX = hiX }
                            if loY < sunkMinY { sunkMinY = loY }
                            if hiY > sunkMaxY { sunkMaxY = hiY }
                        }
                        t += 3
                    }
                    guard !sunkTris.isEmpty else { return }

                    // Restrict the 1 m coverage lattice to the tight bounding box of sunk candidates (+2 m margin).
                    let ox = -halfX - 4, oy = -halfY - 4
                    let cw = Int((2 * halfX + 8).rounded(.up)) + 1
                    let chh = Int((2 * halfY + 8).rounded(.up)) + 1
                    let subX0 = max(Int((sunkMinX - 1 - ox - 0.5).rounded(.down)), 0)
                    let subX1 = min(Int((sunkMaxX + 1 - ox - 0.5).rounded(.up)), cw - 1)
                    let subY0 = max(Int((sunkMinY - 1 - oy - 0.5).rounded(.down)), 0)
                    let subY1 = min(Int((sunkMaxY + 1 - oy - 0.5).rounded(.up)), chh - 1)
                    guard subX0 <= subX1 && subY0 <= subY1 else { return }
                    let subW = subX1 - subX0 + 1
                    let subH = subY1 - subY0 + 1
                    let subCount = subW * subH
                    let cover = UnsafeMutablePointer<UInt8>.allocate(capacity: subCount)
                    cover.initialize(repeating: 0, count: subCount)
                    defer { cover.deallocate() }

                    let clipMinX = ox + Float(subX0) + 0.5
                    let clipMaxX = ox + Float(subX1) + 0.5
                    let clipMinY = oy + Float(subY0) + 0.5
                    let clipMaxY = oy + Float(subY1) + 0.5

                    // Pass 2: rasterize only covering triangles intersecting the sunk sub-box,
                    // using raw pointers and incremental edge stepping.
                    t = 0
                    while t + 2 < groundIndexCount {
                        let a = ib[t], b = ib[t + 1], c = ib[t + 2]
                        t += 3
                        let ai = Int(a), bi = Int(b), ci = Int(c)
                        guard ai < groundVertexCount && bi < groundVertexCount && ci < groundVertexCount else { continue }
                        let oa = ai * stride
                        let pat = vb.load(fromByteOffset: oa + 12, as: UInt8.self)
                        if pat == 9 || pat == 26 { continue }
                        if pat == 0 || pat == 12 {
                            let r = Int(vb.load(fromByteOffset: oa + 8, as: UInt8.self))
                            let g = Int(vb.load(fromByteOffset: oa + 9, as: UInt8.self))
                            let bl = Int(vb.load(fromByteOffset: oa + 10, as: UInt8.self))
                            if pat == 0 {
                                if (abs(r - 189) <= 2 && abs(g - 183) <= 2 && abs(bl - 174) <= 2)
                                    || (abs(r - 125) <= 2 && abs(g - 140) <= 2 && abs(bl - 82) <= 2) { continue }
                            } else {
                                if (abs(r - 79) <= 2 && abs(g - 94) <= 2 && abs(bl - 85) <= 2)
                                    || (abs(r - 92) <= 2 && abs(g - 106) <= 2 && abs(bl - 82) <= 2) { continue }
                            }
                        }
                        let ob = bi * stride, oc = ci * stride
                        let pax = Float(vb.loadUnaligned(fromByteOffset: oa, as: Int16.self)) * 0.01
                        let pbx = Float(vb.loadUnaligned(fromByteOffset: ob, as: Int16.self)) * 0.01
                        let pcx = Float(vb.loadUnaligned(fromByteOffset: oc, as: Int16.self)) * 0.01
                        let triMinX = min(pax, min(pbx, pcx))
                        if triMinX > clipMaxX { continue }
                        let triMaxX = max(pax, max(pbx, pcx))
                        if triMaxX < clipMinX { continue }
                        let pay = Float(vb.loadUnaligned(fromByteOffset: oa + 2, as: Int16.self)) * 0.01
                        let pby = Float(vb.loadUnaligned(fromByteOffset: ob + 2, as: Int16.self)) * 0.01
                        let pcy = Float(vb.loadUnaligned(fromByteOffset: oc + 2, as: Int16.self)) * 0.01
                        let triMinY = min(pay, min(pby, pcy))
                        if triMinY > clipMaxY { continue }
                        let triMaxY = max(pay, max(pby, pcy))
                        if triMaxY < clipMinY { continue }

                        let abx = pbx - pax, aby = pby - pay
                        let acx = pcx - pax, acy = pcy - pay
                        let area = abx * acy - aby * acx
                        if abs(area) < 1e-6 { continue }
                        let x0 = max(Int(((triMinX - ox) - 0.5).rounded(.up)), subX0)
                        let x1 = min(Int(((triMaxX - ox) - 0.5).rounded(.down)), subX1)
                        let y0 = max(Int(((triMinY - oy) - 0.5).rounded(.up)), subY0)
                        let y1 = min(Int(((triMaxY - oy) - 0.5).rounded(.down)), subY1)
                        if x0 > x1 || y0 > y1 { continue }

                        let s: Float = area > 0 ? 1 : -1
                        let e0dx = -aby * s, e0dy = abx * s
                        let bcx = pcx - pbx, bcy = pcy - pby
                        let e1dx = -bcy * s, e1dy = bcx * s
                        let cax = pax - pcx, cay = pay - pcy
                        let e2dx = -cay * s, e2dy = cax * s

                        let px0 = ox + Float(x0) + 0.5
                        let py0 = oy + Float(y0) + 0.5
                        var rowE0 = (abx * (py0 - pay) - aby * (px0 - pax)) * s
                        var rowE1 = (bcx * (py0 - pby) - bcy * (px0 - pbx)) * s
                        var rowE2 = (cax * (py0 - pcy) - cay * (px0 - pcx)) * s
                        var rowOffset = (y0 - subY0) * subW + (x0 - subX0)
                        let cols = x1 - x0 + 1
                        for _ in y0...y1 {
                            var e0 = rowE0, e1 = rowE1, e2 = rowE2
                            var idx = rowOffset
                            for _ in 0..<cols {
                                if e0 >= -1e-4 && e1 >= -1e-4 && e2 >= -1e-4 { cover[idx] = 1 }
                                e0 += e0dx; e1 += e1dx; e2 += e2dx
                                idx += 1
                            }
                            rowE0 += e0dy; rowE1 += e1dy; rowE2 += e2dy
                            rowOffset += subW
                        }
                    }

                    // Pass 3: test coverage ONLY on the small set of sunk candidate triangles, then compact.
                    var dropTris: [Int] = []
                    dropTris.reserveCapacity(sunkTris.count)
                    for tri in sunkTris {
                        let oa = Int(ib[tri]) * stride, ob = Int(ib[tri + 1]) * stride, oc = Int(ib[tri + 2]) * stride
                        let pax = Float(vb.loadUnaligned(fromByteOffset: oa, as: Int16.self)) * 0.01
                        let pay = Float(vb.loadUnaligned(fromByteOffset: oa + 2, as: Int16.self)) * 0.01
                        let pbx = Float(vb.loadUnaligned(fromByteOffset: ob, as: Int16.self)) * 0.01
                        let pby = Float(vb.loadUnaligned(fromByteOffset: ob + 2, as: Int16.self)) * 0.01
                        let pcx = Float(vb.loadUnaligned(fromByteOffset: oc, as: Int16.self)) * 0.01
                        let pcy = Float(vb.loadUnaligned(fromByteOffset: oc + 2, as: Int16.self)) * 0.01
                        let x0 = max(Int((min(pax, min(pbx, pcx)) - 1 - ox - 0.5).rounded(.down)), subX0)
                        let x1 = min(Int((max(pax, max(pbx, pcx)) + 1 - ox - 0.5).rounded(.up)), subX1)
                        let y0 = max(Int((min(pay, min(pby, pcy)) - 1 - oy - 0.5).rounded(.down)), subY0)
                        let y1 = min(Int((max(pay, max(pby, pcy)) + 1 - oy - 0.5).rounded(.up)), subY1)
                        if x0 > x1 || y0 > y1 { continue }
                        var allCovered = true
                        var yy = y0
                        while yy <= y1 && allCovered {
                            let rowOff = (yy - subY0) * subW
                            var xx = x0 - subX0
                            let endX = x1 - subX0
                            while xx <= endX {
                                if cover[rowOff + xx] == 0 { allCovered = false; break }
                                xx += 1
                            }
                            yy += 1
                        }
                        if allCovered { dropTris.append(tri) }
                    }
                    guard !dropTris.isEmpty else { return }

                    // Compact `ib` in place skipping `dropTris` (already sorted ascending).
                    var write = 0
                    var read = 0
                    for drop in dropTris {
                        let span = drop - read
                        if span > 0 {
                            if write != read { memmove(ib + write, ib + read, span * 4) }
                            write += span
                        }
                        read = drop + 3
                    }
                    let tail = groundIndexCount - read
                    if tail > 0 {
                        if write != read { memmove(ib + write, ib + read, tail * 4) }
                        write += tail
                    }
                    kept = write
                    if kept < groundIndexCount, shellIndexCount > 0 {
                        memmove(ib + kept, ib + groundIndexCount, shellIndexCount * 4)
                    }
                }
            }
        }
        if kept < groundIndexCount { indices.removeSubrange((kept + shellIndexCount) * 4..<indices.count) }
        return kept
    }

    /// zlib's CRC-32.
    public static func crc32(_ data: Data) -> UInt32 {
        var c: UInt32 = 0xFFFF_FFFF
        let table = crcTable
        data.withUnsafeBytes { (b: UnsafeRawBufferPointer) in
            for byte in b { c = table[Int((c ^ UInt32(byte)) & 0xFF)] ^ (c >> 8) }
        }
        return c ^ 0xFFFF_FFFF
    }

    // MARK: Container

    nonisolated private struct Entry { let id: UInt32; let codec: UInt32; let offset: Int; let length: Int }

    nonisolated private struct Header {
        let x: Int, y: Int, z: Int
        let halfX: Float, halfY: Float
        let entries: [Entry]

        init?(_ file: Data) {
            guard file.count >= ZuriRecipeSchema.headerBytes else { return nil }
            var r = DioramaByteReader(file)
            guard r.tag() == "ZRT1", r.u32() == ZuriRecipeSchema.formatVersion,
                  r.u32() == ZuriRecipeSchema.schemaVersion, r.bytes(20) != nil else { return nil }
            x = Int(r.i32()); y = Int(r.i32()); z = Int(r.i32())
            halfX = r.f32(); halfY = r.f32()
            let count = Int(r.u32())
            var list: [Entry] = []
            for _ in 0..<count {
                let id = r.u32(), codec = r.u32(), offset = Int(r.u32()), length = Int(r.u32())
                guard offset + length <= file.count, length >= 4 else { return nil }
                list.append(Entry(id: id, codec: codec, offset: offset, length: length))
            }
            guard !r.failed else { return nil }
            entries = list
        }
    }

    /// The decoded payload of one stored section (`u32 rawSize` then the codec's bytes).
    private static func inflate(_ file: Data, _ entry: Entry) -> Data? {
        let start = file.startIndex + entry.offset
        var r = DioramaByteReader(file.subdata(in: start..<(start + 4)))
        let size = Int(r.u32())
        let body = file.subdata(in: (start + 4)..<(start + entry.length))
        let raw: Data?
        switch ZuriRecipeSchema.Codec(rawValue: entry.codec) {
        case .raw: raw = body
        case .lzma: raw = try? (body as NSData).decompressed(using: .lzma) as Data
        case .lzfse: raw = try? (body as NSData).decompressed(using: .lzfse) as Data
        case nil: raw = nil
        }
        guard let raw, raw.count == size else { return nil }
        return raw
    }

    // MARK: Columns

    /// One column of a section: `u8 type | u32 count | u32 byteLen | bytes`.
    public nonisolated struct Column {
        public let type: ZuriRecipeSchema.ColumnType
        public let count: Int
        public let bytes: Data

        public static func parse(_ data: Data) -> [Column]? {
            var columns: [Column] = []
            var r = DioramaByteReader(data)
            var consumed = 0
            while consumed < data.count {
                let rawType = r.u8(), count = Int(r.u32()), length = Int(r.u32())
                guard let type = ZuriRecipeSchema.ColumnType(rawValue: rawType), let bytes = r.bytes(length), !r.failed else { return nil }
                columns.append(Column(type: type, count: count, bytes: bytes))
                consumed += 9 + length
            }
            return columns
        }

        /// Integer values of a varint, i16 or u8 column (deltas summed, high-water-mark indices resolved).
        public func ints() -> [Int]? {
            var out = [Int](repeating: 0, count: count)
            var ok = true
            let n = count
            let kind = type
            // Typed pointers and while loops: in the unoptimised test build Array and raw-buffer
            // subscripts are full calls, so the old loops dominated the shell stage.
            out.withUnsafeMutableBufferPointer { (ob: inout UnsafeMutableBufferPointer<Int>) in
                guard let o = ob.baseAddress else { ok = n == 0; return }
                bytes.withUnsafeBytes { (b: UnsafeRawBufferPointer) in
                    let size = b.count
                    guard let base = b.baseAddress else { ok = n == 0; return }
                    let u = base.assumingMemoryBound(to: UInt8.self)
                    switch kind {
                    case .u8:
                        guard size >= n else { ok = false; return }
                        var k = 0
                        while k < n { o[k] = Int(u[k]); k += 1 }
                    case .i16:
                        guard size >= n * 2 else { ok = false; return }
                        var k = 0
                        while k < n { o[k] = Int(Int16(bitPattern: UInt16(u[k * 2]) | UInt16(u[k * 2 + 1]) << 8)); k += 1 }
                    case .uvarint, .zigzag, .deltaZigzag, .delta3, .hwmIndex:
                        var p = 0, running = 0, next = 0, k = 0
                        while k < n {
                            var value: UInt64 = 0, shift: UInt64 = 0
                            while true {
                                guard p < size else { ok = false; return }
                                let byte = u[p]; p += 1
                                value |= UInt64(byte & 0x7F) << shift
                                if byte < 0x80 { break }
                                shift += 7
                                guard shift < 64 else { ok = false; return }
                            }
                            if kind == .uvarint { o[k] = Int(value); k += 1; continue }
                            let signed = Int(Int64(bitPattern: value >> 1) ^ -Int64(bitPattern: value & 1))
                            switch kind {
                            case .zigzag: o[k] = signed
                            case .deltaZigzag: running += signed; o[k] = running
                            case .delta3: o[k] = (k >= 3 ? o[k - 3] : 0) + signed
                            default:
                                let index = next - signed
                                o[k] = index
                                if index >= next { next = index + 1 }
                            }
                            k += 1
                        }
                    default: ok = false
                    }
                }
            }
            return ok ? out : nil
        }

        public func doubles() -> [Double]? {
            guard type == .f64, bytes.count >= count * 8 else { return nil }
            return bytes.withUnsafeBytes { (b: UnsafeRawBufferPointer) in (0..<count).map { Double(bitPattern: UInt64(littleEndian: b.loadUnaligned(fromByteOffset: $0 * 8, as: UInt64.self))) } }
        }

        /// Bits packed least significant first (numpy `packbits(bitorder="little")`).
        public func bits() -> [Bool]? {
            guard type == .bits, bytes.count >= (count + 7) / 8 else { return nil }
            // The closure parameter is typed explicitly: an untyped `b` lets Swift pick the deprecated
            // generic `withUnsafeBytes<ContentType>` overload with `ContentType == Int`, so `b[k >> 3]`
            // read 8-byte words (8x past the column) and the masks became heap garbage on the phone.
            var out = [Bool](repeating: false, count: count)
            let n = count
            out.withUnsafeMutableBufferPointer { (ob: inout UnsafeMutableBufferPointer<Bool>) in
                guard let o = ob.baseAddress else { return }
                bytes.withUnsafeBytes { (b: UnsafeRawBufferPointer) in
                    guard let u = b.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
                    var k = 0
                    while k < n { o[k] = (u[k >> 3] >> UInt8(k & 7)) & 1 != 0; k += 1 }
                }
            }
            return out
        }

        public func u8s() -> [UInt8]? {
            guard type == .u8, bytes.count >= count else { return nil }
            return [UInt8](bytes.prefix(count))
        }

        public func floats() -> [Float]? {
            guard type == .f32, bytes.count >= count * 4 else { return nil }
            var out = [Float](repeating: 0, count: count)
            let n = count
            out.withUnsafeMutableBytes { (o: UnsafeMutableRawBufferPointer) in
                bytes.withUnsafeBytes { (b: UnsafeRawBufferPointer) in
                    if let to = o.baseAddress, let from = b.baseAddress, n > 0 { memcpy(to, from, n * 4) }
                }
            }
            return out
        }

        /// Copies a fixed-width column (u8, f16, f32: `width` bytes per value) into an interleaved buffer.
        public func scatter(into out: UnsafeMutableRawBufferPointer, first: Int, stride: Int, offset: Int, width: Int) -> Bool {
            guard bytes.count >= count * width, (first + count) * stride <= out.count, let target = out.baseAddress else { return false }
            guard count > 0 else { return true }
            // One strided copy in system code (an image of `count` rows, one pixel wide).
            var failed = false
            bytes.withUnsafeBytes { (b: UnsafeRawBufferPointer) in
                guard let source = b.baseAddress else { failed = true; return }
                var from = vImage_Buffer(data: UnsafeMutableRawPointer(mutating: source), height: vImagePixelCount(count),
                                         width: 1, rowBytes: width)
                var to = vImage_Buffer(data: target + first * stride + offset, height: vImagePixelCount(count),
                                       width: 1, rowBytes: stride)
                if vImageCopyBuffer(&from, &to, width, vImage_Flags(kvImageNoFlags)) != kvImageNoError {
                    var k = 0
                    while k < count {
                        (target + (first + k) * stride + offset).copyMemory(from: source + k * width, byteCount: width)
                        k += 1
                    }
                }
            }
            if failed { return false }
            return true
        }
        public init(type: ZuriRecipeSchema.ColumnType, count: Int, bytes: Data) { self.type = type; self.count = count; self.bytes = bytes }
    }

    /// Vertex sections: x, y, z (centimetres), then ten u8 columns landing on bytes 6...15 of the
    /// 16-byte vertex (normal, colour, ao, pattern, flags, baked sun, baked sky).
    private static func fillVertices(_ columns: [Column], into out: UnsafeMutableRawBufferPointer, first: Int, count: Int) -> Bool {
        guard columns.count >= 13, (first + count) * DioramaBakedTile.vertexStride <= out.count else { return false }
        let stride = DioramaBakedTile.vertexStride
        for axis in 0..<3 {
            guard let values = columns[axis].ints(), values.count == count, let base = out.baseAddress else { return false }
            let target = base.assumingMemoryBound(to: Int16.self)   // 8 per vertex
            values.withUnsafeBufferPointer { (v: UnsafeBufferPointer<Int>) in
                guard let src = v.baseAddress else { return }
                var k = 0
                let lane = first * 8 + axis
                while k < count { target[lane + k * 8] = Int16(truncatingIfNeeded: src[k]); k += 1 }
            }
        }
        for c in 3..<13 {
            guard columns[c].type == .u8, columns[c].count == count,
                  columns[c].scatter(into: out, first: first, stride: stride, offset: 3 + c, width: 1) else { return false }
        }
        return true
    }

    private static func fillIndices(_ column: Column?, into out: UnsafeMutableRawBufferPointer, first: Int, count: Int, base: UInt32) -> Bool {
        guard let column, column.type == .hwmIndex || column.type == .delta3, let values = column.ints(), values.count == count,
              (first + count) * 4 <= out.count, let start = out.baseAddress else { return false }
        let target = start.assumingMemoryBound(to: UInt32.self) + first
        values.withUnsafeBufferPointer { (v: UnsafeBufferPointer<Int>) in
            guard let src = v.baseAddress else { return }
            var k = 0
            while k < count { target[k] = UInt32(truncatingIfNeeded: src[k]) &+ base; k += 1 }
        }
        return true
    }

    /// Shell extras: nl, nr (4 u8), bevel (4 f16), flags and padding (4 u8), after the index column.
    private static func fillExtras(_ columns: [Column], into out: UnsafeMutableRawBufferPointer, count: Int) -> Bool {
        guard columns.count >= 26 else { return false }
        let stride = DioramaBakedTile.extraStride
        let layout: [(column: Int, offset: Int, width: Int)] = [
            (14, 0, 1), (15, 1, 1), (16, 2, 1), (17, 3, 1),
            (18, 4, 2), (19, 6, 2), (20, 8, 2), (21, 10, 2),
            (22, 12, 1), (23, 13, 1), (24, 14, 1), (25, 15, 1),
        ]
        for item in layout {
            let column = columns[item.column]
            guard column.count == count, column.scatter(into: out, first: 0, stride: stride, offset: item.offset, width: item.width) else { return false }
        }
        return true
    }

    private static func modules(_ column: Column?, count: Int) -> [DioramaBakedTile.ModuleRange]? {
        guard let column, column.type == .raw else { return nil }
        var r = DioramaByteReader(column.bytes)
        var list: [DioramaBakedTile.ModuleRange] = []
        for _ in 0..<count {
            let length = Int(r.u8())
            guard let nameBytes = r.bytes(length), let name = String(data: nameBytes, encoding: .utf8) else { return nil }
            list.append(DioramaBakedTile.ModuleRange(name: name, first: Int(r.u32()), count: Int(r.u32())))
        }
        return r.failed ? nil : list
    }

    /// Instances: x, y, z, yaw (f32), scale (3 f16), flags and padding (u8) into the 24-byte record.
    private static func instances(_ columns: [Column], count: Int) -> Data? {
        guard columns.count >= 10 else { return nil }
        var data = Data(count: count * DioramaBakedTile.instanceStride)
        let layout: [(column: Int, offset: Int, width: Int)] = [
            (1, 0, 4), (2, 4, 4), (3, 8, 4), (4, 12, 4), (5, 16, 2), (6, 18, 2), (7, 20, 2), (8, 22, 1), (9, 23, 1),
        ]
        let ok = data.withUnsafeMutableBytes { out in
            layout.allSatisfy { item in
                columns[item.column].count == count
                    && columns[item.column].scatter(into: out, first: 0, stride: DioramaBakedTile.instanceStride, offset: item.offset, width: item.width)
            }
        }
        return ok ? data : nil
    }

    /// The night pools (light map G, B, A) into the RGBA light map; R comes from the shadow bake.
    /// Format 3 stores them at half size; they are upsampled with the GPU's own linear weights
    /// (3/4, 1/4 at the texel centres, clamp to edge) in integers, exactly as
    /// `make_recipe.pools_up` does, so the light map CRC still matches.
    private static func pools(_ columns: [Column]?, size: Int, into out: UnsafeMutableRawBufferPointer) -> Bool {
        guard let columns, columns.count >= 3, size % 2 == 0, out.count >= size * size * 4 else { return false }
        let half = size / 2
        guard (0..<3).allSatisfy({ columns[$0].count == half * half && columns[$0].bytes.count >= half * half }) else { return false }
        DispatchQueue.concurrentPerform(iterations: 3) { k in
            columns[k].bytes.withUnsafeBytes { (src: UnsafeRawBufferPointer) in
                upsamplePools(src, half: half, into: out, channel: 1 + k)
            }
        }
        return true
    }

    /// 2x linear upsample of one half-size channel into byte `channel` of the RGBA light map.
    private static func upsamplePools(_ src: UnsafeRawBufferPointer, half n: Int, into out: UnsafeMutableRawBufferPointer, channel: Int) {
        let size = n * 2
        // Horizontal pass: values times 4.
        var wide = [Int32](repeating: 0, count: n * size)
        wide.withUnsafeMutableBufferPointer { w in
            for y in 0..<n {
                let row = y * n
                for x in 0..<n {
                    let c = 3 * Int32(src[row + x])
                    let l = Int32(src[row + max(x - 1, 0)]), r = Int32(src[row + min(x + 1, n - 1)])
                    w[y * size + 2 * x] = c + l
                    w[y * size + 2 * x + 1] = c + r
                }
            }
            // Vertical pass: times 16, rounded.
            for y in 0..<n {
                let up = max(y - 1, 0) * size, here = y * size, down = min(y + 1, n - 1) * size
                for x in 0..<size {
                    let c = 3 * w[here + x]
                    let top = (c + w[up + x] + 8) >> 4, bottom = (c + w[down + x] + 8) >> 4
                    out[((2 * y) * size + x) * 4 + channel] = UInt8(truncatingIfNeeded: top)
                    out[((2 * y + 1) * size + x) * 4 + channel] = UInt8(truncatingIfNeeded: bottom)
                }
            }
        }
    }

    /// SHADOW: f64 [x0, y0, cell, halfX, halfY], uvarint [size], f32 [blur radii], rings for the
    /// building shadows and contact shading, ellipse boxes for tree shadows and contacts, then the
    /// bridge quads (make_recipe.shadow_section).
    private static func shadowCommands(_ c: [Column]) -> ZuriShadowBake.Commands? {
        guard c.count >= 20, let head = c[0].doubles(), head.count >= 5, let size = c[1].ints()?.first,
              let radii = c[2].floats(), radii.count >= 2 else { return nil }
        func rings(_ k: Int) -> ZuriShadowBake.Rings? {
            guard let counts = c[k].ints(), let xs = c[k + 1].ints(), let ys = c[k + 2].ints(),
                  xs.count == ys.count, counts.reduce(0, +) == xs.count else { return nil }
            return ZuriShadowBake.Rings(counts: counts, xs: xs, ys: ys)
        }
        func ellipses(_ k: Int) -> [Int]? {
            guard let x0 = c[k].ints(), let y0 = c[k + 1].ints(), let w = c[k + 2].ints(), let h = c[k + 3].ints(),
                  y0.count == x0.count, w.count == x0.count, h.count == x0.count else { return nil }
            var boxes: [Int] = []
            boxes.reserveCapacity(x0.count * 4)
            for i in 0..<x0.count { boxes += [x0[i], y0[i], x0[i] + w[i], y0[i] + h[i]] }
            return boxes
        }
        guard let s = rings(3), let a = rings(6), let ts = ellipses(9), let ta = ellipses(13), let b = rings(17) else { return nil }
        var cmd = ZuriShadowBake.Commands()
        cmd.x0 = head[0]; cmd.y0 = head[1]; cmd.cell = head[2]; cmd.halfX = head[3]; cmd.halfY = head[4]
        cmd.size = size
        cmd.radiusShadow = radii[0]; cmd.radiusContact = radii[1]
        cmd.shadowRings = s; cmd.contactRings = a
        cmd.treeShadows = ts; cmd.treeContacts = ta
        cmd.bridgeQuads = b
        return cmd
    }

    // MARK: Timing

    nonisolated private struct Clock {
        let start = CFAbsoluteTimeGetCurrent()
        private var last = CFAbsoluteTimeGetCurrent()
        var total: Double { (CFAbsoluteTimeGetCurrent() - start) * 1000 }
        mutating func lap() -> Double {
            let now = CFAbsoluteTimeGetCurrent()
            defer { last = now }
            return (now - last) * 1000
        }
    }

    private static let deviceModel: String = {
        var info = utsname()
        uname(&info)
        return withUnsafeBytes(of: &info.machine) { raw in
            String(decoding: raw.prefix { $0 != 0 }, as: UTF8.self)
        }
    }()
}

private extension Array {
    nonisolated subscript(safe index: Int) -> Element? { indices.contains(index) ? self[index] : nil }
}
