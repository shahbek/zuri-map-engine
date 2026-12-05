import Foundation

/// Zuri 3D Map Engine — reusable Apple Metal 3D city renderer, globe, lighting,
/// shaders, tile formats and shared hosted map-data client.
public nonisolated enum ZuriMapEngine {
    public static let version = "0.7.0"
}

/// Footprint of a bespoke landmark owned by the host app so procedural recipe
/// buildings and props leave that footprint clear.
public nonisolated struct ZuriLandmarkOutline: Sendable {
    public let id: String
    public let ring: [[Double]]
    public let osmWay: Int?

    public init(id: String, ring: [[Double]], osmWay: Int? = nil) {
        self.id = id
        self.ring = ring
        self.osmWay = osmWay
    }
}

/// The zone the app serves: a geographic outline drawn on the globe and map, named by its 3D label.
public nonisolated struct ZuriServiceArea: Sendable, Equatable {
    /// Where the 3D label stands and where taps on it fly to.
    public var latitude: Double
    public var longitude: Double
    /// Radius in kilometres; used only when `outline` is empty (a circle is then drawn).
    public var radiusKm: Double
    /// Text of the 3D label (stroke-font letters A–Z and spaces).
    public var label: String
    /// The zone's boundary as (latitude, longitude) vertices in order, not closed. Edges that run over
    /// water are hidden, so the sea side may be traced loosely offshore and the coast closes the shape.
    public var outline: [SIMD2<Double>]

    public init(latitude: Double, longitude: Double, radiusKm: Double, label: String) {
        self.latitude = latitude
        self.longitude = longitude
        self.radiusKm = radiusKm
        self.label = label
        self.outline = []
    }

    public init(label: String, labelAt centre: SIMD2<Double>, outline: [SIMD2<Double>]) {
        self.latitude = centre.x
        self.longitude = centre.y
        self.radiusKm = 0
        self.label = label
        self.outline = outline
    }

    /// The boundary used for drawing and hit tests: the outline, or a 64-sided circle.
    public var polygon: [SIMD2<Double>] {
        if outline.count >= 3 { return outline }
        guard radiusKm > 0 else { return [] }
        let kLat = radiusKm / 111.32, kLon = radiusKm / (111.32 * cos(latitude * .pi / 180))
        return (0..<64).map { i in
            let a = Double(i) / 64 * 2 * .pi
            return SIMD2(latitude + kLat * sin(a), longitude + kLon * cos(a))
        }
    }

    /// True when a coordinate is inside the zone.
    public func contains(latitude lat: Double, longitude lon: Double) -> Bool {
        let ring = polygon
        guard ring.count >= 3 else { return false }
        var inside = false
        var j = ring.count - 1
        for i in 0..<ring.count {
            let a = ring[i], b = ring[j]
            if (a.x > lat) != (b.x > lat), lon < (b.y - a.y) * (lat - a.x) / (b.x - a.x) + a.y { inside.toggle() }
            j = i
        }
        return inside
    }

    /// Approximate distance in kilometres from a coordinate to the zone (0 when inside).
    public func distanceKm(latitude lat: Double, longitude lon: Double) -> Double {
        if contains(latitude: lat, longitude: lon) { return 0 }
        let ring = polygon
        guard ring.count >= 3 else {
            let dLat = (lat - latitude) * 111.32
            let dLon = (lon - longitude) * 111.32 * cos(latitude * .pi / 180)
            return max(0, hypot(dLat, dLon) - radiusKm)
        }
        let cosLat = cos(latitude * .pi / 180)
        let px = lon * 111.32 * cosLat, py = lat * 111.32
        var bestSq = Double.greatestFiniteMagnitude
        var j = ring.count - 1
        for i in 0..<ring.count {
            let a = SIMD2(ring[i].y * 111.32 * cosLat, ring[i].x * 111.32)
            let b = SIMD2(ring[j].y * 111.32 * cosLat, ring[j].x * 111.32)
            let e = b - a
            let w = SIMD2(px, py) - a
            let denom = max(e.x * e.x + e.y * e.y, 1e-12)
            let t = min(max((w.x * e.x + w.y * e.y) / denom, 0), 1)
            let d = w - e * t
            bestSq = min(bestSq, d.x * d.x + d.y * d.y)
            j = i
        }
        return bestSq.squareRoot()
    }
}

/// Host-app integration hooks so the engine stays decoupled from city-specific
/// landmark catalogues and app-specific render layers.
public nonisolated enum ZuriMapEngineHooks {
    /// Supplies bespoke landmark footprints for the active city (configured once at app launch).
    public nonisolated(unsafe) static var landmarkOutlinesProvider: (@Sendable () -> [ZuriLandmarkOutline]) = { [] }

    public static func landmarkOutlines() -> [ZuriLandmarkOutline] {
        landmarkOutlinesProvider()
    }

    /// Service area outlined on the globe and named by its 3D label. Defaults to a Dar es Salaam circle;
    /// the host app sets the real launch-zone outline.
    public nonisolated(unsafe) static var serviceArea = ZuriServiceArea(
        latitude: -6.8160, longitude: 39.2800, radiusKm: 45, label: "DAR ES SALAAM")

    /// When on, recipe tiles missing from the app bundle and disk cache are fetched from the hosted
    /// map-data service the first time the map needs them (instead of being pre-generated on device).
    public nonisolated(unsafe) static var hostedRecipeStreamingEnabled = true

    /// Hosted pack that holds the recipe tiles.
    public nonisolated(unsafe) static var hostedRecipeRegion = ZuriMapDataClient.PackRegion.darRecipes
}
