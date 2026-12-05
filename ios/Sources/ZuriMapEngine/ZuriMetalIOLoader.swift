import Foundation
import Metal

/// Async GPU-direct buffer loader built on Metal 3's `MTLIOCommandQueue`.
///
/// Pre-baked or cached page-aligned GPU tile buffers (`*.zgpub`) stream straight from NVMe flash
/// into `MTLBuffer` storage via hardware DMA without blocking the main thread or burning CPU
/// cycles on LZFSE inflation. Falls back cleanly to memory-mapped reads on devices or simulators
/// where `MTLIOCommandQueue` is unavailable.
public nonisolated final class ZuriMetalIOLoader: @unchecked Sendable {
    public nonisolated struct Slice: Sendable {
        public let sourceOffset: Int
        public let length: Int
        public init(sourceOffset: Int, length: Int) {
            self.sourceOffset = sourceOffset
            self.length = length
        }
    }

    public let device: MTLDevice
    #if !targetEnvironment(simulator)
    private let ioQueue: MTLIOCommandQueue?
    #endif

    public init(device: MTLDevice) {
        self.device = device
        #if !targetEnvironment(simulator)
        let desc = MTLIOCommandQueueDescriptor()
        desc.type = .concurrent
        desc.priority = .normal
        self.ioQueue = try? device.makeIOCommandQueue(descriptor: desc)
        #endif
    }

    /// True when the device supports hardware `MTLIOCommandQueue` DMA streaming.
    public var supportsMetalIO: Bool {
        #if !targetEnvironment(simulator)
        ioQueue != nil
        #else
        false
        #endif
    }

    /// Loads one or more byte slices from `url` directly into newly allocated `MTLBuffer`s.
    /// Respects Swift task cancellation before and during the IO command buffer.
    public func loadBuffers(
        from url: URL,
        slices: [Slice],
        storageMode: MTLResourceOptions = .storageModeShared
    ) async throws -> [MTLBuffer] {
        try Task.checkCancellation()
        guard !slices.isEmpty else { return [] }

        #if !targetEnvironment(simulator)
        if let ioQueue, let handle = try? device.makeIOFileHandle(url: url) {
            let cmd = ioQueue.makeCommandBuffer()
            var buffers: [MTLBuffer] = []
            buffers.reserveCapacity(slices.count)
            for slice in slices {
                guard slice.length > 0,
                      let buf = device.makeBuffer(length: slice.length, options: storageMode) else {
                    throw CocoaError(.fileReadCorruptFile)
                }
                cmd.load(buf, offset: 0, size: slice.length, sourceHandle: handle, sourceHandleOffset: slice.sourceOffset)
                buffers.append(buf)
            }
            nonisolated(unsafe) let resultBuffers = buffers
            nonisolated(unsafe) let cancelCmd = cmd
            try await withTaskCancellationHandler {
                try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, Error>) in
                    cmd.addCompletedHandler { done in
                        if let error = done.error {
                            cont.resume(throwing: error)
                        } else if done.status == .cancelled {
                            cont.resume(throwing: CancellationError())
                        } else if done.status == .complete {
                            cont.resume(returning: ())
                        } else {
                            cont.resume(throwing: CocoaError(.fileReadUnknown))
                        }
                    }
                    cmd.commit()
                }
            } onCancel: {
                cancelCmd.tryCancel()
            }
            return resultBuffers
        }
        #endif

        // Fallback: background memory-mapped read into shared Metal buffers.
        try Task.checkCancellation()
        let fallbackOptions: MTLResourceOptions = storageMode.contains(.storageModePrivate) ? .storageModeShared : storageMode
        let mapped = try Data(contentsOf: url, options: .mappedIfSafe)
        var buffers: [MTLBuffer] = []
        buffers.reserveCapacity(slices.count)
        for slice in slices {
            try Task.checkCancellation()
            guard slice.length > 0,
                  slice.sourceOffset >= 0,
                  slice.sourceOffset + slice.length <= mapped.count else {
                throw CocoaError(.fileReadCorruptFile)
            }
            let buf: MTLBuffer? = mapped.withUnsafeBytes { raw in
                guard let base = raw.baseAddress else { return nil }
                return device.makeBuffer(bytes: base.advanced(by: slice.sourceOffset), length: slice.length, options: fallbackOptions)
            }
            guard let buf else { throw CocoaError(.fileReadUnknown) }
            buffers.append(buf)
        }
        return buffers
    }
}

/// On-disk LRU cache for uncompressed, page-aligned GPU buffer snapshots (`*.zgpub`) loaded by
/// `ZuriMetalIOLoader`. Strictly capped at 250 MB so the app never bloats device storage.
public nonisolated enum ZuriGpuTileCache {
    public static let budgetBytes: Int64 = 250 * 1024 * 1024
    private static let lock = NSLock()

    public static let folder: URL? = {
        guard let caches = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first else { return nil }
        let url = caches.appendingPathComponent("ZuriGpuTiles", isDirectory: true)
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }()

    public static func fileURL(for key: String) -> URL? {
        folder?.appendingPathComponent("\(key).zgpub")
    }

    /// Touches a cached tile file for LRU tracking and returns its URL if present.
    public static func existingURL(for key: String) -> URL? {
        guard let url = fileURL(for: key), FileManager.default.fileExists(atPath: url.path) else { return nil }
        try? FileManager.default.setAttributes([.modificationDate: Date()], ofItemAtPath: url.path)
        return url
    }

    /// Writes a GPU-ready tile file atomically and trims oldest entries beyond `budgetBytes`.
    public static func store(_ data: Data, key: String) {
        guard let url = fileURL(for: key) else { return }
        DispatchQueue.global(qos: .background).async {
            lock.lock(); defer { lock.unlock() }
            do { try data.write(to: url, options: .atomic) } catch { return }
            trimLocked()
        }
    }

    private static func trimLocked() {
        guard let folder else { return }
        let keys: [URLResourceKey] = [.contentModificationDateKey, .fileSizeKey]
        guard let files = try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: keys) else { return }
        var entries: [(url: URL, date: Date, size: Int64)] = []
        var total: Int64 = 0
        for file in files {
            let v = try? file.resourceValues(forKeys: Set(keys))
            let size = Int64(v?.fileSize ?? 0)
            total += size
            entries.append((file, v?.contentModificationDate ?? .distantPast, size))
        }
        guard total > budgetBytes else { return }
        for entry in entries.sorted(by: { $0.date < $1.date }) where total > budgetBytes {
            try? FileManager.default.removeItem(at: entry.url)
            total -= entry.size
        }
    }
}

/// Streams pre-baked GPU tile payloads (`dar-gpu-tiles`) directly into `DioramaBakedTile` with
/// local `ZuriGpuTileCache` persistence, skipping CPU recipe expansion when a pre-baked tile exists.
public nonisolated final class ZuriGpuTileStream: @unchecked Sendable {
    public static let shared = ZuriGpuTileStream()

    private let lock = NSLock()
    private var catalogByTileKey: [String: ZuriMapDataFile]?
    private var lastCatalogAttempt: Date?
    private var inFlightCatalog: Task<[String: ZuriMapDataFile], Never>?
    private let retryCooldown: TimeInterval = 300

    private init() {}

    /// Attempts to load a pre-baked tile from `ZuriGpuTileCache` or `dar-gpu-tiles`.
    /// Returns `nil` if no pre-baked tile is available (caller falls back to `.zrt` recipe expansion).
    public func load(_ tile: DioramaTileID) async -> DioramaBakedTile? {
        guard !Task.isCancelled else { return nil }
        let cacheKey = "\(tile.key)-v\(ZuriAreaCache.formatVersion)"

        if let localURL = ZuriGpuTileCache.existingURL(for: cacheKey),
           let packed = try? Data(contentsOf: localURL, options: .mappedIfSafe),
           let baked = ZuriAreaCache.decode(packed: packed, expectedTile: tile) {
            return baked
        }

        let catalog = await resolveCatalog()
        guard !Task.isCancelled, let entry = catalog[tile.key] else { return nil }

        guard let packed = try? await ZuriMapDataClient.shared.fetchFile(
            entry,
            region: ZuriMapDataClient.PackRegion.darGpuTiles
        ), !Task.isCancelled else {
            return nil
        }

        guard let baked = ZuriAreaCache.decode(packed: packed, expectedTile: tile) else {
            return nil
        }
        ZuriGpuTileCache.store(packed, key: cacheKey)
        return baked
    }

    private func resolveCatalog() async -> [String: ZuriMapDataFile] {
        let task: Task<[String: ZuriMapDataFile], Never> = lock.withLock {
            if let existing = catalogByTileKey {
                return Task { existing }
            }
            if let last = lastCatalogAttempt, Date().timeIntervalSince(last) < retryCooldown {
                return Task { [:] }
            }
            if let running = inFlightCatalog {
                return running
            }
            let created = Task<[String: ZuriMapDataFile], Never> {
                do {
                    let cat = try await ZuriMapDataClient.shared.catalog(region: ZuriMapDataClient.PackRegion.darGpuTiles)
                    var map: [String: ZuriMapDataFile] = [:]
                    map.reserveCapacity(cat.files.count)
                    for file in cat.files {
                        let name = file.f
                        if name.hasSuffix(".zgpub") {
                            map[String(name.dropLast(6))] = file
                        } else if name.hasSuffix(".zac") {
                            map[String(name.dropLast(4))] = file
                        }
                    }
                    self.lock.withLock {
                        self.catalogByTileKey = map
                        self.lastCatalogAttempt = Date()
                        self.inFlightCatalog = nil
                    }
                    return map
                } catch {
                    self.lock.withLock {
                        self.lastCatalogAttempt = Date()
                        self.inFlightCatalog = nil
                    }
                    return [:]
                }
            }
            inFlightCatalog = created
            return created
        }
        return await task.value
    }
}
