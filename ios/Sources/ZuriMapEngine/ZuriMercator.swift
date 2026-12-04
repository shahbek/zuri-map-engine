import CoreLocation
import Foundation
import simd

/// Web Mercator maths shared by Zuri's own map engine and the scenery draws (the same numbers
/// Mapbox uses: 512-point tiles on the WGS84 equatorial radius).
public enum ZuriMercator {
    public static let earthRadius: Double = 6_378_137
    public static let tileSize: Double = 512
    public static let maximumLatitude: Double = 85.051_128_78

    /// Metres per Mercator world unit at Dar es Salaam's origin latitude (2πR·cos(-6.835°)).
    public static let darWorldMetres: Float = 39_790_203.3
    /// Dar es Salaam city origin in Mercator world units (x east, y south, 0...1).
    public static let darMercator = SIMD2<Double>(0.6091666666666667, 0.519031303499069)

    public static func worldSize(zoom: Double) -> Double { tileSize * pow(2, zoom) }

    /// Mercator position in [0, 1] (x east, y south).
    public static func unit(latitude: Double, longitude: Double) -> SIMD2<Double> {
        let lat = min(max(latitude, -maximumLatitude), maximumLatitude) * .pi / 180
        let x = (longitude + 180) / 360
        let y = 0.5 - log(tan(.pi / 4 + lat / 2)) / (2 * .pi)
        return SIMD2(x, y)
    }

    public static func coordinate(unit: SIMD2<Double>) -> CLLocationCoordinate2D {
        let longitude = unit.x * 360 - 180
        let latitude = atan(sinh(.pi * (1 - 2 * unit.y))) * 180 / .pi
        return CLLocationCoordinate2D(latitude: latitude, longitude: longitude)
    }

    /// World pixels at `zoom` (Mapbox's `Projection.project(_:zoomScale:)`).
    public static func project(_ coordinate: CLLocationCoordinate2D, zoom: Double) -> SIMD2<Double> {
        unit(latitude: coordinate.latitude, longitude: coordinate.longitude) * worldSize(zoom: zoom)
    }

    /// Ground metres covered by one screen point (Mapbox's `Projection.metersPerPoint(for:zoom:)`).
    public static func metresPerPoint(latitude: Double, zoom: Double) -> Double {
        cos(latitude * .pi / 180) * 2 * .pi * earthRadius / worldSize(zoom: zoom)
    }
}
