import Foundation

/// Profiling switches for Zuri's own map: the scripted test in the profiler turns one layer off at
/// a time so the report shows what each costs on the GPU. Never persisted; empty in normal use.
public final class ZuriDiagnostics: @unchecked Sendable {
    public static let shared = ZuriDiagnostics()

    public enum Layer: String, CaseIterable, Sendable {
        case sky = "Sky"
        case globe = "Globe ground"
        case patch = "Raised Dar ground"
        case props = "Globe trees, clouds and tanzanite"
        case city = "Overview city"
        case areas = "Detailed areas"
        case landmarks = "Landmarks"
        case lighting = "Runtime shadows, AO and GI"
        case labels = "Street names"
        case places = "Place labels"
        case trip = "Route and vehicles"
    }

    private let lock = NSLock()
    private var stored: Set<Layer> = []

    public init() {}

    public var skipped: Set<Layer> {
        get { lock.lock(); defer { lock.unlock() }; return stored }
        set { lock.lock(); stored = newValue; lock.unlock() }
    }

    public func draws(_ layer: Layer) -> Bool { !skipped.contains(layer) }
}
