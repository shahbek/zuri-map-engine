import Foundation

/// Zuri 3D Map Engine — reusable Apple Metal 3D city renderer, globe, lighting,
/// shaders, tile formats and shared hosted map-data client.
public nonisolated enum ZuriMapEngine {
    public static let version = "0.6.0"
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

/// The city the app serves: drawn as an outline on the globe and named by its 3D label.
public nonisolated struct ZuriServiceArea: Sendable, Equatable {
    public var latitude: Double
    public var longitude: Double
    /// Radius of the outline circle in kilometres.
    public var radiusKm: Double
    /// Text of the 3D label (stroke-font letters A–Z and spaces).
    public var label: String

    public init(latitude: Double, longitude: Double, radiusKm: Double, label: String) {
        self.latitude = latitude
        self.longitude = longitude
        self.radiusKm = radiusKm
        self.label = label
    }

    /// True when a coordinate is inside the outline.
    public func contains(latitude lat: Double, longitude lon: Double) -> Bool {
        let dLat = (lat - latitude) * 111.32
        let dLon = (lon - longitude) * 111.32 * cos(latitude * .pi / 180)
        return (dLat * dLat + dLon * dLon).squareRoot() <= radiusKm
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

    /// Service area outlined on the globe and named by its 3D label. Defaults to Dar es Salaam.
    public nonisolated(unsafe) static var serviceArea = ZuriServiceArea(
        latitude: -6.8160, longitude: 39.2800, radiusKm: 45, label: "DAR ES SALAAM")

    /// When on, recipe tiles missing from the app bundle and disk cache are fetched from the hosted
    /// map-data service the first time the map needs them (instead of being pre-generated on device).
    public nonisolated(unsafe) static var hostedRecipeStreamingEnabled = true

    /// Hosted pack that holds the recipe tiles.
    public nonisolated(unsafe) static var hostedRecipeRegion = ZuriMapDataClient.PackRegion.darRecipes
}
