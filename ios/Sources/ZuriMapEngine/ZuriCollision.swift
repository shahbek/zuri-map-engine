import Foundation
import simd

/// Building footprints of the whole city (the overview city's houses and blocks, in the city's local
/// metres) in a coarse grid, so walkers on the map can never step into or through a building.
/// Built once with the city; read from the main actor.
public nonisolated final class ZuriCollision: @unchecked Sendable {
    public nonisolated(unsafe) private(set) static var shared: ZuriCollision?

    private struct Footprint { let points: [SIMD2<Float>]; let low: SIMD2<Float>; let high: SIMD2<Float> }
    private static let cell: Float = 40
    private var footprints: [Footprint] = []
    private var grid: [SIMD2<Int32>: [Int32]] = [:]

    public static func install(_ polygons: [[SIMD2<Float>]]) {
        let c = ZuriCollision()
        c.footprints.reserveCapacity(polygons.count)
        for pts in polygons where pts.count >= 3 {
            let low = pts.reduce(pts[0]) { simd_min($0, $1) }, high = pts.reduce(pts[0]) { simd_max($0, $1) }
            guard high.x - low.x < 2000, high.y - low.y < 2000 else { continue }
            let index = Int32(c.footprints.count)
            c.footprints.append(Footprint(points: pts, low: low, high: high))
            let a = key(low), b = key(high)
            for x in a.x...b.x { for y in a.y...b.y { c.grid[SIMD2(x, y), default: []].append(index) } }
        }
        shared = c
    }

    private static func key(_ p: SIMD2<Float>) -> SIMD2<Int32> {
        SIMD2(Int32((p.x / cell).rounded(.down)), Int32((p.y / cell).rounded(.down)))
    }

    private func nearby(_ p: SIMD2<Float>, _ r: Float) -> [Int32] {
        let a = Self.key(p - r), b = Self.key(p + r)
        var out: [Int32] = []
        for x in a.x...b.x { for y in a.y...b.y { if let list = grid[SIMD2(x, y)] { out.append(contentsOf: list) } } }
        return out
    }

    /// Signed distance from `p` to a footprint (negative inside) and the outward direction.
    private func distance(_ p: SIMD2<Float>, _ f: Footprint) -> (d: Float, out: SIMD2<Float>) {
        var best = Float.greatestFiniteMagnitude, nearest = p
        var inside = false
        let pts = f.points
        var j = pts.count - 1
        for i in 0..<pts.count {
            let a = pts[j], b = pts[i]
            if (b.y > p.y) != (a.y > p.y), p.x < (a.x - b.x) * (p.y - b.y) / (a.y - b.y) + b.x { inside.toggle() }
            let ab = a - b, len2 = simd_length_squared(ab)
            let t = len2 > 1e-6 ? simd_clamp(simd_dot(p - b, ab) / len2, 0, 1) : 0
            let q = b + ab * t, d = simd_distance(p, q)
            if d < best { best = d; nearest = q }
            j = i
        }
        var dir = p - nearest
        let len = simd_length(dir)
        dir = len > 1e-5 ? dir / len : SIMD2(1, 0)
        return inside ? (-best, -dir) : (best, dir)
    }

    /// True when a circle of `radius` at `p` overlaps a building.
    public func blocked(_ p: SIMD2<Float>, radius: Float) -> Bool {
        for i in nearby(p, radius) {
            let f = footprints[Int(i)]
            guard p.x + radius > f.low.x, p.x - radius < f.high.x, p.y + radius > f.low.y, p.y - radius < f.high.y else { continue }
            if distance(p, f).d < radius { return true }
        }
        return false
    }

    /// Pushes a circle out of every building it overlaps (a few relaxation passes), so it slides
    /// along walls instead of passing through them.
    public func resolve(_ start: SIMD2<Float>, radius: Float) -> SIMD2<Float> {
        var p = start
        for _ in 0..<4 {
            var moved = false
            for i in nearby(p, radius) {
                let f = footprints[Int(i)]
                guard p.x + radius > f.low.x, p.x - radius < f.high.x, p.y + radius > f.low.y, p.y - radius < f.high.y else { continue }
                let (d, out) = distance(p, f)
                if d < radius { p += out * (radius - d + 0.01); moved = true }
            }
            if !moved { break }
        }
        return p
    }

    /// True when a circle can travel in a straight line from `a` to `b` without touching a building.
    public func clear(_ a: SIMD2<Float>, _ b: SIMD2<Float>, radius: Float) -> Bool {
        let steps = max(1, Int((simd_distance(a, b) / max(radius * 0.8, 0.2)).rounded(.up)))
        for k in 0...steps where blocked(simd_mix(a, b, SIMD2(repeating: Float(k) / Float(steps))), radius: radius) { return false }
        return true
    }
    public init() {}
}
