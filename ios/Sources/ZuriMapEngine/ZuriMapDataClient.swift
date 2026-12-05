import CryptoKit
import Foundation

/// One content-addressed file inside a hosted Zuri map-data pack.
public nonisolated struct ZuriMapDataFile: Codable, Sendable, Hashable {
    /// Directory / shard name on the server.
    public let d: String
    /// File name inside the shard.
    public let f: String
    /// Exact byte size.
    public let b: Int
    /// Lowercase hex SHA-256 digest of the file bytes.
    public let s: String

    public init(d: String, f: String, b: Int, s: String) {
        self.d = d
        self.f = f
        self.b = b
        self.s = s
    }
}

/// Published manifest for one hosted map-data region / pack.
public nonisolated struct ZuriMapDataCatalog: Codable, Sendable {
    public let revision: Int
    public let publishedAt: Double
    public let files: [ZuriMapDataFile]

    public var totalBytes: Int64 {
        files.reduce(0) { $0 + Int64($1.b) }
    }

    public init(revision: Int, publishedAt: Double, files: [ZuriMapDataFile]) {
        self.revision = revision
        self.publishedAt = publishedAt
        self.files = files
    }
}

/// Summary of one hosted map-data pack returned by `GET /map-data/packs`.
public nonisolated struct ZuriMapDataPack: Codable, Sendable, Identifiable {
    public let region: String
    public let revision: Int
    public let publishedAt: Double
    public let fileCount: Int
    public let totalBytes: Int64

    public var id: String { region }
    public var isPublished: Bool { revision > 0 && fileCount > 0 }

    public init(region: String, revision: Int, publishedAt: Double, fileCount: Int, totalBytes: Int64) {
        self.region = region
        self.revision = revision
        self.publishedAt = publishedAt
        self.fileCount = fileCount
        self.totalBytes = totalBytes
    }
}

/// Errors thrown by `ZuriMapDataClient`.
public nonisolated enum ZuriMapDataError: LocalizedError, Sendable {
    case unavailable
    case invalidPath
    case checksumMismatch(file: String)
    case rejected(String)

    public var errorDescription: String? {
        switch self {
        case .unavailable:
            return "Hosted map data is not published yet."
        case .invalidPath:
            return "Invalid map data file path."
        case .checksumMismatch(let file):
            return "Downloaded map data file failed SHA-256 verification: \(file)."
        case .rejected(let reason):
            return "Map data server rejected the request: \(reason)"
        }
    }
}

/// Shared client for Zuri's hosted map-data packs (city overview, globe, terrain,
/// recipe tiles, landmarks and pre-baked scenery). Verifies every downloaded file
/// against its SHA-256 digest and caches packs atomically in Application Support so
/// Passenger, Driver and other apps share the exact same hosted data layer.
public nonisolated final class ZuriMapDataClient: @unchecked Sendable {
    /// Default Rork-hosted map data endpoint.
    public static let defaultBaseURL = URL(string: "https://passenger-app-full-build-specification-p-backend.rork.app")!

    /// Shared client pointed at `defaultBaseURL`.
    public static let shared = ZuriMapDataClient(baseURL: defaultBaseURL)

    /// Well-known city-wide map data pack IDs.
    public nonisolated enum PackRegion {
        public static let darCity = "dar-city"
        public static let darGlobe = "dar-globe"
        public static let darTerrain = "dar-terrain"
        public static let darRecipes = "dar-recipes"
        public static let darGpuTiles = "dar-gpu-tiles"
        public static let darLandmarks = "dar-landmarks"
        public static let darSkillTiles = "dar-skill-tiles"
        public static let skillTiles = "skill-tiles"
        public static let masaki = "masaki"
        public static let harbour = "harbour"
        public static let golf = "golf"
    }

    public nonisolated struct UploadItem: Sendable {
        public let directory: String
        public let file: String
        public let url: URL

        public init(directory: String, file: String, url: URL) {
            self.directory = directory
            self.file = file
            self.url = url
        }
    }

    public let baseURL: URL
    public let cacheRoot: URL
    private let session: URLSession

    public init(
        baseURL: URL = ZuriMapDataClient.defaultBaseURL,
        cacheRoot: URL? = nil,
        session: URLSession? = nil
    ) {
        self.baseURL = baseURL
        if let cacheRoot {
            self.cacheRoot = cacheRoot
        } else {
            let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
                ?? FileManager.default.temporaryDirectory
            self.cacheRoot = support.appendingPathComponent("ZuriMapData", isDirectory: true)
        }
        if let session {
            self.session = session
        } else {
            let cfg = URLSessionConfiguration.default
            cfg.timeoutIntervalForRequest = 60
            cfg.waitsForConnectivity = false
            self.session = URLSession(configuration: cfg)
        }
    }

    /// Local cache directory for a given pack region.
    public func localDirectory(for region: String) -> URL {
        cacheRoot.appendingPathComponent(region, isDirectory: true)
    }

    /// Returns the local URL of a cached pack file if present on disk.
    public func cachedFileURL(region: String, directory: String, filename: String) -> URL? {
        let url = localDirectory(for: region)
            .appendingPathComponent(directory, isDirectory: true)
            .appendingPathComponent(filename)
        return FileManager.default.fileExists(atPath: url.path) ? url : nil
    }

    /// Lists all hosted map-data packs and their current published revision & sizes.
    public func listPacks() async throws -> [ZuriMapDataPack] {
        struct PacksResponse: Decodable { let packs: [ZuriMapDataPack] }
        let url = baseURL.appendingPathComponent("map-data/packs")
        let (data, response) = try await session.data(from: url)
        guard (response as? HTTPURLResponse)?.statusCode == 200 else {
            throw ZuriMapDataError.unavailable
        }
        return try JSONDecoder().decode(PacksResponse.self, from: data).packs
    }

    /// Fetches the published file manifest for a region / pack.
    public func catalog(region: String) async throws -> ZuriMapDataCatalog {
        guard let url = endpoint("scenery/catalog", region: region) else {
            throw ZuriMapDataError.unavailable
        }
        let (data, response) = try await session.data(from: url)
        guard (response as? HTTPURLResponse)?.statusCode == 200 else {
            throw ZuriMapDataError.unavailable
        }
        let cat = try JSONDecoder().decode(ZuriMapDataCatalog.self, from: data)
        guard cat.revision > 0, !cat.files.isEmpty else {
            throw ZuriMapDataError.unavailable
        }
        return cat
    }

    /// Downloads one file into memory and verifies its byte length and SHA-256 digest.
    public func fetchFile(
        _ file: ZuriMapDataFile,
        region: String,
        progress: (@Sendable (Int64, Int64) -> Void)? = nil
    ) async throws -> Data {
        guard isSafeComponent(file.d), isSafeComponent(file.f) else {
            throw ZuriMapDataError.invalidPath
        }
        guard let url = endpoint(
            "scenery/file",
            region: region,
            query: [
                URLQueryItem(name: "d", value: file.d),
                URLQueryItem(name: "f", value: file.f),
                URLQueryItem(name: "s", value: file.s),
            ]
        ) else {
            throw ZuriMapDataError.invalidPath
        }

        guard let progress else {
            let (data, response) = try await session.data(from: url)
            guard (response as? HTTPURLResponse)?.statusCode == 200,
                  data.count == file.b,
                  Self.sha256Hex(data) == file.s else {
                throw ZuriMapDataError.checksumMismatch(file: file.f)
            }
            return data
        }

        let (bytes, response) = try await session.bytes(from: url)
        guard (response as? HTTPURLResponse)?.statusCode == 200 else {
            throw ZuriMapDataError.checksumMismatch(file: file.f)
        }
        var data = Data(capacity: file.b)
        var hasher = SHA256()
        var chunk = [UInt8]()
        chunk.reserveCapacity(65_536)
        var reported: Int64 = 0
        for try await byte in bytes {
            chunk.append(byte)
            if chunk.count == 65_536 {
                hasher.update(data: chunk)
                data.append(contentsOf: chunk)
                chunk.removeAll(keepingCapacity: true)
                guard data.count <= file.b else { throw ZuriMapDataError.checksumMismatch(file: file.f) }
                let received = Int64(data.count)
                if received - reported >= 65_536 {
                    reported = received
                    progress(received, Int64(file.b))
                }
            }
        }
        if !chunk.isEmpty {
            hasher.update(data: chunk)
            data.append(contentsOf: chunk)
        }
        let digest = hasher.finalize().map { String(format: "%02x", $0) }.joined()
        guard data.count == file.b, digest == file.s else {
            throw ZuriMapDataError.checksumMismatch(file: file.f)
        }
        progress(Int64(data.count), Int64(file.b))
        return data
    }

    /// Reads file metadata (`Content-Length`, `ETag`, `Accept-Ranges`) with a lightweight `HEAD` call.
    public func headMetadata(
        _ file: ZuriMapDataFile,
        region: String
    ) async throws -> (contentLength: Int64, etag: String?, acceptsRanges: Bool) {
        guard isSafeComponent(file.d), isSafeComponent(file.f),
              let url = endpoint(
                  "scenery/file",
                  region: region,
                  query: [
                      URLQueryItem(name: "d", value: file.d),
                      URLQueryItem(name: "f", value: file.f),
                      URLQueryItem(name: "s", value: file.s),
                  ]
              ) else {
            throw ZuriMapDataError.invalidPath
        }
        var request = URLRequest(url: url)
        request.httpMethod = "HEAD"
        let (_, response) = try await session.data(for: request)
        guard let http = response as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
            throw ZuriMapDataError.unavailable
        }
        let len = http.expectedContentLength > 0 ? http.expectedContentLength : Int64(file.b)
        let etag = http.value(forHTTPHeaderField: "ETag")
        let accepts = (http.value(forHTTPHeaderField: "Accept-Ranges") ?? "").lowercased().contains("bytes")
        return (len, etag, accepts)
    }

    /// Fetches a half-open byte slice `[range.lowerBound, range.upperBound)` via HTTP `Range`
    /// (`206 Partial Content`), allowing GPU-ready tile chunks or headers to stream without pulling
    /// the whole file.
    public func fetchRange(
        _ file: ZuriMapDataFile,
        region: String,
        range: Range<Int64>
    ) async throws -> Data {
        guard !range.isEmpty, range.lowerBound >= 0 else { return Data() }
        guard isSafeComponent(file.d), isSafeComponent(file.f),
              let url = endpoint(
                  "scenery/file",
                  region: region,
                  query: [
                      URLQueryItem(name: "d", value: file.d),
                      URLQueryItem(name: "f", value: file.f),
                      URLQueryItem(name: "s", value: file.s),
                  ]
              ) else {
            throw ZuriMapDataError.invalidPath
        }
        var request = URLRequest(url: url)
        request.setValue("bytes=\(range.lowerBound)-\(range.upperBound - 1)", forHTTPHeaderField: "Range")
        let (data, response) = try await session.data(for: request)
        guard let http = response as? HTTPURLResponse else { throw ZuriMapDataError.unavailable }
        if http.statusCode == 206 {
            return data
        }
        if http.statusCode == 200 {
            let start = Int(range.lowerBound)
            let end = min(Int(range.upperBound), data.count)
            guard start <= end else { throw ZuriMapDataError.unavailable }
            return data.subdata(in: start..<end)
        }
        throw ZuriMapDataError.unavailable
    }

    /// Synchronises a hosted pack into `destination` (defaults to `localDirectory(for: region)`).
    /// Skips files already on disk with a matching SHA-256 digest and writes updates atomically.
    @discardableResult
    public func syncPack(
        region: String,
        into destination: URL? = nil,
        progress: (@Sendable (Int64, Int64) -> Void)? = nil
    ) async throws -> URL {
        let cat = try await catalog(region: region)
        let root = destination ?? localDirectory(for: region)
        let fm = FileManager.default
        try fm.createDirectory(at: root, withIntermediateDirectories: true)

        let total = cat.totalBytes
        var done: Int64 = 0
        for file in cat.files {
            try Task.checkCancellation()
            guard isSafeComponent(file.d), isSafeComponent(file.f) else {
                throw ZuriMapDataError.invalidPath
            }
            let dirURL = root.appendingPathComponent(file.d, isDirectory: true)
            let fileURL = dirURL.appendingPathComponent(file.f)
            if let existing = try? Data(contentsOf: fileURL, options: .mappedIfSafe),
               existing.count == file.b,
               Self.sha256Hex(existing) == file.s {
                done += Int64(file.b)
                progress?(done, total)
                continue
            }
            let bytes = try await fetchFile(file, region: region)
            try fm.createDirectory(at: dirURL, withIntermediateDirectories: true)
            try bytes.write(to: fileURL, options: .atomic)
            done += Int64(file.b)
            progress?(done, total)
        }
        return root
    }

    /// Uploads and atomically publishes a set of pack files using the owner publish key.
    @discardableResult
    public func publishPack(
        region: String,
        publishKey: String,
        files: [UploadItem],
        progress: (@Sendable (Int, Int) -> Void)? = nil
    ) async throws -> Int {
        guard !publishKey.isEmpty else { throw ZuriMapDataError.rejected("publish key missing") }
        guard !files.isEmpty else { throw ZuriMapDataError.rejected("nothing to upload") }

        func send(_ path: String, method: String, query: [URLQueryItem] = [], body: Data? = nil) async throws -> Data {
            guard let url = endpoint(path, region: region, query: query) else {
                throw ZuriMapDataError.unavailable
            }
            var req = URLRequest(url: url)
            req.httpMethod = method
            req.httpBody = body
            req.timeoutInterval = 120
            req.setValue(publishKey, forHTTPHeaderField: "X-Zuri-Scenery-Key")
            if method == "POST" { req.setValue("application/json", forHTTPHeaderField: "Content-Type") }
            let (data, response) = try await session.data(for: req)
            guard (response as? HTTPURLResponse)?.statusCode == 200 else {
                let msg = String(data: data, encoding: .utf8)?.prefix(160).description ?? "HTTP error"
                throw ZuriMapDataError.rejected(msg)
            }
            return data
        }

        struct BeginResponse: Decodable { let generation: Int }
        let beginData = try await send("scenery/begin", method: "POST")
        let generation = try JSONDecoder().decode(BeginResponse.self, from: beginData).generation

        for (index, item) in files.enumerated() {
            try Task.checkCancellation()
            let data = try Data(contentsOf: item.url, options: .mappedIfSafe)
            let sha = Self.sha256Hex(data)
            _ = try await send(
                "scenery/file",
                method: "PUT",
                query: [
                    URLQueryItem(name: "d", value: item.directory),
                    URLQueryItem(name: "f", value: item.file),
                    URLQueryItem(name: "s", value: sha),
                    URLQueryItem(name: "g", value: String(generation)),
                ],
                body: data
            )
            progress?(index + 1, files.count)
        }

        let publishBody = try JSONSerialization.data(withJSONObject: ["g": generation, "count": files.count])
        _ = try await send("scenery/publish", method: "POST", body: publishBody)
        return files.count
    }

    private func endpoint(_ path: String, region: String, query: [URLQueryItem] = []) -> URL? {
        var components = URLComponents(url: baseURL.appendingPathComponent(path), resolvingAgainstBaseURL: false)
        components?.queryItems = query + [URLQueryItem(name: "region", value: region)]
        return components?.url
    }

    private func isSafeComponent(_ value: String) -> Bool {
        !value.isEmpty && value != "." && value != ".." && !value.contains("/") && !value.contains("\\")
    }

    private static func sha256Hex(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }
}
