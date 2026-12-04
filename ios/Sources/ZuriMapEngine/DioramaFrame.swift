import CoreLocation
import Foundation
import simd
import ZuriMapEngine

/// Everything a scenery draw needs from the camera for one frame. Built from Mapbox's custom-layer
/// parameters on the Mapbox map, and by `ZuriCamera` in Zuri's own engine. The projection takes
/// world pixels at `zoom` (x east, y south) with heights in metres, like Mapbox's custom layers.
public nonisolated struct DioramaFrame {
    public var projection: simd_double4x4
    public var zoom: Double
    public var latitude: Double
    public var longitude: Double
    public var bearing: Double
    public var pitch: Double
    /// Vertical field of view in degrees.
    public var fieldOfView: Double
    /// Drawable size in points.
    public var width: Double
    public var height: Double
    public var depthMin: Float = 0
    public var depthMax: Float = 1
    /// Book in AR: the real camera position in `eyeOverrideOrigin`'s local metres (the AR projection
    /// is a full 6-DoF camera, so the eye is known exactly instead of solved).
    public var eyeOverride: SIMD3<Double>? = nil
    public var eyeOverrideOrigin: CLLocationCoordinate2D? = nil

    /// Clip transform for a mesh in local metres around `origin` (x east, y north, z up) raised by `height`.
    public func transform(origin: CLLocationCoordinate2D, height: Double = 0) -> simd_double4x4 {
        let point = ZuriMercator.project(origin, zoom: zoom)
        let metresToPixels = 1 / ZuriMercator.metresPerPoint(latitude: origin.latitude, zoom: zoom)
        var model = matrix_identity_double4x4
        model[0, 0] = metresToPixels
        model[1, 1] = -metresToPixels
        // Heights stay in metres (the projection scales them).
        model[3, 0] = point.x
        model[3, 1] = point.y
        model[3, 2] = height
        return projection * model
    }

    public static func float(_ m: simd_double4x4) -> simd_float4x4 {
        simd_float4x4(columns: (SIMD4<Float>(m.columns.0), SIMD4<Float>(m.columns.1),
                               SIMD4<Float>(m.columns.2), SIMD4<Float>(m.columns.3)))
    }

    /// The camera position in `origin`'s local metres, solved from the transform; falls back to an
    /// estimate from zoom, pitch and bearing when the projection is (nearly) orthographic.
    public func eye(transform: simd_double4x4, origin: CLLocationCoordinate2D) -> (position: SIMD3<Float>, usedFallback: Bool) {
        if let known = eyeOverride, let knownOrigin = eyeOverrideOrigin {
            let shift = DioramaProjection(origin: knownOrigin).local(longitude: origin.longitude, latitude: origin.latitude)
            return (SIMD3<Float>(Float(known.x - shift.x), Float(known.y - shift.y), Float(known.z)), false)
        }
        let fallback = estimatedEye(origin: origin)
        let homogeneous = simd_inverse(transform) * SIMD4<Double>(0, 0, 1, 0)
        if homogeneous.w.isFinite, abs(homogeneous.w) > 1e-8 {
            let p = SIMD3<Float>(Float(homogeneous.x / homogeneous.w), Float(homogeneous.y / homogeneous.w), Float(homogeneous.z / homogeneous.w))
            // Straight top-down the projection is nearly orthographic and the solved "eye" lands far
            // from any camera; anything well beyond the camera distance is that artefact.
            let limit = simd_length(fallback.eye - fallback.centre) * 4
            if p.x.isFinite, p.y.isFinite, p.z.isFinite, p.z > 1, simd_length(p - fallback.centre) < limit { return (p, false) }
        }
        return (fallback.eye, true)
    }

    private func estimatedEye(origin: CLLocationCoordinate2D) -> (eye: SIMD3<Float>, centre: SIMD3<Float>) {
        let projection = DioramaProjection(origin: origin)
        let centre = projection.local(longitude: longitude, latitude: latitude)
        let metresPerPoint = ZuriMercator.metresPerPoint(latitude: latitude, zoom: zoom)
        let fov = max(1, min(120, fieldOfView)) * .pi / 180
        let distance = max(10, height * metresPerPoint / (2 * tan(fov / 2)))
        let pitch = self.pitch * .pi / 180, bearing = self.bearing * .pi / 180
        let horizontal = distance * sin(pitch)
        let eye = SIMD3(Float(centre.x - sin(bearing) * horizontal), Float(centre.y - cos(bearing) * horizontal), Float(max(10, distance * cos(pitch))))
        return (eye, SIMD3(Float(centre.x), Float(centre.y), 0))
    }
    public init(projection: simd_double4x4, zoom: Double, latitude: Double, longitude: Double, bearing: Double, pitch: Double, fieldOfView: Double, width: Double, height: Double, depthMin: Float = 0, depthMax: Float = 1, eyeOverride: SIMD3<Double>? = nil, eyeOverrideOrigin: CLLocationCoordinate2D? = nil) { self.projection = projection; self.zoom = zoom; self.latitude = latitude; self.longitude = longitude; self.bearing = bearing; self.pitch = pitch; self.fieldOfView = fieldOfView; self.width = width; self.height = height; self.depthMin = depthMin; self.depthMax = depthMax; self.eyeOverride = eyeOverride; self.eyeOverrideOrigin = eyeOverrideOrigin }
}

nonisolated extension ZuriCamera {
    /// The scenery frame: world pixels at `zoom` (Mapbox's custom-layer convention) to clip.
    public func frame(size: CGSize, matrices precomputed: Matrices? = nil) -> DioramaFrame {
        let m = precomputed ?? matrices(size: size)
        let centre = ZuriMercator.project(self.centre, zoom: zoom)
        var toLocal = matrix_identity_double4x4
        toLocal[0, 0] = m.metresPerPoint
        toLocal[1, 1] = -m.metresPerPoint
        toLocal[3, 0] = -centre.x * m.metresPerPoint
        toLocal[3, 1] = centre.y * m.metresPerPoint
        return DioramaFrame(projection: m.viewProjection * toLocal, zoom: zoom, latitude: latitude, longitude: longitude,
                            bearing: bearing, pitch: pitch, fieldOfView: m.fieldOfView,
                            width: Double(size.width), height: Double(size.height))
    }
}
