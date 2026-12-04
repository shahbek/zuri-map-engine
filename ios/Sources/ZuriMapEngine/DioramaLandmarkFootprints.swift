import CoreLocation
import simd

/// Footprints of the landmarks drawn with their own models. The overview city hides its plain box
/// under a landmark exactly while that landmark's tile is shown (which is when the landmark itself
/// draws), so a landmark and a low-detail box never show at the same time.
public nonisolated enum DioramaLandmarkFootprints {
    public struct Entry {
        public var origin: CLLocationCoordinate2D
        public var minimum: SIMD2<Float>
        public var maximum: SIMD2<Float>
        public var tiles: [DioramaTileID]
        public init(origin: CLLocationCoordinate2D, minimum: SIMD2<Float>, maximum: SIMD2<Float>, tiles: [DioramaTileID]) { self.origin = origin; self.minimum = minimum; self.maximum = maximum; self.tiles = tiles }
    }
    private static let lock = NSLock()
    nonisolated(unsafe) private static var entries: [String: Entry] = [:]

    public static func register(name: String, origin: CLLocationCoordinate2D, minimum: SIMD3<Float>, maximum: SIMD3<Float>, tiles: [DioramaTileID]) {
        let key = "\(name)@\(Int(origin.latitude * 1e6)),\(Int(origin.longitude * 1e6))"
        lock.lock(); defer { lock.unlock() }
        entries[key] = Entry(origin: origin, minimum: SIMD2(minimum.x, minimum.y), maximum: SIMD2(maximum.x, maximum.y), tiles: tiles)
    }

    /// Rectangles (x0, y0, x1, y1, local to `projection`) of the landmarks drawn now, grown by `margin` metres.
    /// When `near` is supplied, landmarks closest to that city-frame focus win the `limit` slots first.
    public static func shown(in projection: DioramaProjection, near focus: SIMD2<Float>? = nil,
                      margin: Float = 2, limit: Int = 16) -> [SIMD4<Float>] {
        lock.lock(); let all = Array(entries.values); lock.unlock()
        var candidates: [(rect: SIMD4<Float>, distSq: Float)] = []
        candidates.reserveCapacity(all.count)
        for e in all where e.tiles.contains(where: DioramaBakedReveal.isShown) {
            let c = projection.local(longitude: e.origin.longitude, latitude: e.origin.latitude)
            let o = SIMD2(Float(c.x), Float(c.y))
            let rect = SIMD4(o.x + e.minimum.x - margin, o.y + e.minimum.y - margin, o.x + e.maximum.x + margin, o.y + e.maximum.y + margin)
            let dSq: Float
            if let focus {
                let mid = SIMD2((rect.x + rect.z) * 0.5, (rect.y + rect.w) * 0.5)
                dSq = simd_length_squared(mid - focus)
            } else {
                dSq = 0
            }
            candidates.append((rect, dSq))
        }
        if focus != nil && candidates.count > limit {
            candidates.sort { $0.distSq < $1.distSq }
        }
        return candidates.prefix(limit).map(\.rect)
    }
}
