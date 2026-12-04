import Foundation

/// Zuri 3D Map Engine — reusable Apple Metal 3D city renderer, globe, lighting,
/// shaders, tile formats and shared hosted map-data client.
public nonisolated enum ZuriMapEngine {
    public static let version = "0.3.0"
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

/// Host-app integration hooks so the engine stays decoupled from city-specific
/// landmark catalogues and app-specific render layers.
public nonisolated enum ZuriMapEngineHooks {
    /// Supplies bespoke landmark footprints for the active city (configured once at app launch).
    public nonisolated(unsafe) static var landmarkOutlinesProvider: (@Sendable () -> [ZuriLandmarkOutline]) = { [] }

    public static func landmarkOutlines() -> [ZuriLandmarkOutline] {
        landmarkOutlinesProvider()
    }
}
