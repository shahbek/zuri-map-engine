import Foundation
import CoreLocation
import simd

/// Parks map cars on real streets: the nearest drivable, non-bridge road of the overview city, at the
/// left kerb (Tanzania drives on the left), facing along the road. Built once with the city.
public nonisolated final class ZuriRoadSnap: @unchecked Sendable {
    public nonisolated(unsafe) private(set) static var shared: ZuriRoadSnap?
    private static let lock = NSLock()

    private struct Segment { let a: SIMD2<Float>; let b: SIMD2<Float>; let cls: Int }
    private static let cell: Float = 200
    private static let roadMetres: [Float] = [14, 13, 11, 9, 7.5, 6, 4.5]
    private var grid: [SIMD2<Int32>: [Segment]] = [:]
    private let projection = DioramaProjection(origin: ZuriCityRenderer.origin)

    public static func install(_ roads: [ZuriCityRenderer.NamedRoad]) {
        let snap = ZuriRoadSnap()
        for road in roads where road.points.count >= 2 {
            for i in 0..<(road.points.count - 1) {
                let s = Segment(a: road.points[i], b: road.points[i + 1], cls: road.roadClass)
                let lo = simd_min(s.a, s.b), hi = simd_max(s.a, s.b)
                let x0 = Int32((lo.x / cell).rounded(.down)), x1 = Int32((hi.x / cell).rounded(.down))
                let y0 = Int32((lo.y / cell).rounded(.down)), y1 = Int32((hi.y / cell).rounded(.down))
                guard x1 - x0 < 20, y1 - y0 < 20 else { continue }
                for x in x0...x1 { for y in y0...y1 { snap.grid[SIMD2(x, y), default: []].append(s) } }
            }
        }
        lock.lock(); shared = snap; lock.unlock()
    }

    /// The parked pose for a car near `point`, or nil when no road lies within `reach` metres.
    public func park(_ point: CLLocationCoordinate2D, heading: Double, reach: Float = 300) -> (coordinate: CLLocationCoordinate2D, heading: Double)? {
        let l = projection.local(longitude: point.longitude, latitude: point.latitude)
        let q = SIMD2<Float>(Float(l.x), Float(l.y))
        let c = SIMD2<Int32>(Int32((q.x / Self.cell).rounded(.down)), Int32((q.y / Self.cell).rounded(.down)))
        let r = Int32((reach / Self.cell).rounded(.up))
        var bestD2 = reach * reach
        var best: (p: SIMD2<Float>, ab: SIMD2<Float>, len2: Float, cls: Int)?
        for x in (c.x - r)...(c.x + r) {
            for y in (c.y - r)...(c.y + r) {
                for s in grid[SIMD2(x, y)] ?? [] {
                    let ab = s.b - s.a, len2 = simd_length_squared(ab)
                    guard len2 > 1 else { continue }
                    let t = simd_clamp(simd_dot(q - s.a, ab) / len2, 0, 1)
                    let p = s.a + ab * t, d2 = simd_distance_squared(p, q)
                    if d2 < bestD2 { bestD2 = d2; best = (p, ab, len2, s.cls) }
                }
            }
        }
        guard let best else { return nil }
        // Face the way the car was heading, then keep to the left kerb of that direction.
        let h = heading * .pi / 180
        var dir = best.ab / best.len2.squareRoot()
        if simd_dot(dir, SIMD2(Float(sin(h)), Float(cos(h)))) < 0 { dir = -dir }
        let left = SIMD2<Float>(-dir.y, dir.x)
        let half = Self.roadMetres[min(max(best.cls, 0), 6)] / 2
        let p = best.p + left * max(half - 1.3, 0.8)
        let g = projection.coordinate(DV2(Double(p.x), Double(p.y)))
        let bearing = atan2(Double(dir.x), Double(dir.y)) * 180 / .pi
        return (CLLocationCoordinate2D(latitude: g.latitude, longitude: g.longitude), bearing < 0 ? bearing + 360 : bearing)
    }
    public init() {}
}
