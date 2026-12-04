import Foundation
import QuartzCore
import simd

/// Arrival and departure of baked tiles: a round, softly uneven shape with a wide feather that grows
/// from the tile centre until the whole tile shows, and shrinks back into the centre when the tile
/// leaves. One clock per tile, shared by the tile and every landmark drawn inside it, so they appear
/// and disappear together and a landmark is never drawn while its tile is not shown. The effect is a
/// single term in the baked fragment shader (`bakedReveal`).
public nonisolated enum DioramaBakedReveal {
    public static let duration: CFTimeInterval = 2.2
    public static let concealDuration: CFTimeInterval = 0.9

    private enum State { case armed, started(CFTimeInterval), concealing(CFTimeInterval) }
    private static let lock = NSLock()
    nonisolated(unsafe) private static var states: [DioramaTileID: State] = [:]
    /// Keeps a tile repainting until this time (a landmark running its own late reveal).
    nonisolated(unsafe) private static var holds: [DioramaTileID: CFTimeInterval] = [:]

    public static func hold(_ tile: DioramaTileID, seconds: CFTimeInterval) {
        lock.lock(); holds[tile] = max(holds[tile] ?? 0, CACurrentMediaTime() + seconds); lock.unlock()
    }

    /// Called when a tile is attached: the reveal starts on its first drawn frame.
    public static func arm(_ tile: DioramaTileID) {
        lock.lock(); states[tile] = .armed; lock.unlock()
    }

    /// Shows a tile at once, with no growing reveal (Zuri's own engine: the city beneath already
    /// shows the same streets and buildings, so the detailed tile simply takes over).
    public static func show(_ tile: DioramaTileID) {
        lock.lock(); states[tile] = .started(CACurrentMediaTime() - duration - 1); lock.unlock()
    }

    public static func disarm(_ tile: DioramaTileID) {
        lock.lock(); states[tile] = nil; lock.unlock()
    }

    /// Starts shrinking the tile (and its landmarks) back into its centre.
    public static func conceal(_ tile: DioramaTileID) {
        lock.lock(); defer { lock.unlock() }
        switch states[tile] {
        case .none, .concealing: return
        case .armed: states[tile] = nil
        case .started: states[tile] = .concealing(CACurrentMediaTime())
        }
    }

    /// True while the tile is attached and not fully concealed. Landmarks inside a baked tile draw
    /// only while this holds.
    public static func isShown(_ tile: DioramaTileID) -> Bool {
        lock.lock(); defer { lock.unlock() }
        switch states[tile] {
        case .none: return false
        case .concealing(let start): return CACurrentMediaTime() - start < concealDuration
        default: return true
        }
    }

    /// True while the tile is still revealing or concealing (callers keep repainting).
    public static func isAnimating(_ tile: DioramaTileID) -> Bool {
        lock.lock(); defer { lock.unlock() }
        if let hold = holds[tile], CACurrentMediaTime() < hold { return true }
        switch states[tile] {
        case .none: return false
        case .armed: return true
        case .started(let start): return CACurrentMediaTime() - start < duration
        case .concealing(let start): return CACurrentMediaTime() - start < concealDuration
        }
    }

    /// Shader uniform for `tile` this frame (radius, feather, active). Starts the clock on first use;
    /// an attached tile whose reveal has finished is fully shown, a tile that is not attached is
    /// fully hidden.
    public static func uniform(for tile: DioramaTileID, halfX: Float, halfY: Float) -> SIMD4<Float> {
        let now = CACurrentMediaTime()
        let feather = max(halfX, halfY) * 0.32
        let reach = (halfX * halfX + halfY * halfY).squareRoot() + feather * 1.4
        let hidden = SIMD4<Float>(-feather * 2, feather, 1, 0)
        lock.lock()
        let start: CFTimeInterval
        switch states[tile] {
        case .none:
            lock.unlock(); return hidden
        case .armed:
            states[tile] = .started(now); start = now
        case .started(let s):
            start = s
        case .concealing(let s):
            lock.unlock()
            let t = Float(min(max((now - s) / concealDuration, 0), 1))
            let eased = t * t * t
            return SIMD4(reach - eased * (reach + feather * 2), feather, 1, 0)
        }
        lock.unlock()
        let t = min(max((now - start) / duration, 0), 1)
        guard t < 1 else { return .zero }
        let eased = Float(1 - pow(1 - t, 3))
        return SIMD4(eased * reach, feather, 1, 0)
    }
}
