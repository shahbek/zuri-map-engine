import CoreLocation
import Foundation
import simd

/// Zuri's own map camera: a centre, zoom, bearing and pitch, viewed through the same 36.87° lens and
/// 512-point Mercator tiles as Mapbox, so the baked scenery draws exactly as it does there.
///
/// Two spaces:
/// - "world pixels" at the current zoom (x east, y south, heights in metres) for the scenery draws;
/// - "local metres" around the camera centre (x east, y north, z up) for the globe, where the Earth
///   is a sphere of radius R whose top touches the origin. Zoomed out the ground is that sphere; it
///   unrolls into the flat Mercator plane between zoom 4.5 and 6.
public struct ZuriCamera: Equatable, Sendable {
    public var latitude: Double
    public var longitude: Double
    public var zoom: Double
    /// Degrees clockwise from north the camera faces.
    public var bearing: Double
    /// Degrees away from straight down.
    public var pitch: Double
    /// Chase camera: the eye's distance as a fraction of the normal distance at this zoom (1 = the
    /// map camera). Below 1 the eye comes in close behind the target with a stronger perspective,
    /// while tile detail stays sized on `zoom`.
    public var eyeScale: Double = 1
    /// Vertical lens in degrees for the chase camera; 0 keeps the map's 36.87 degree lens.
    public var lens: Double = 0
    /// Height (metres) of the point the camera orbits and looks at. The map camera orbits the sea-level
    /// plane (0); the chase camera orbits the car on the raised ground, so the eye stays above it.
    public var pivotHeight: Double = 0

    public init(latitude: Double, longitude: Double, zoom: Double, bearing: Double, pitch: Double,
                eyeScale: Double = 1, lens: Double = 0, pivotHeight: Double = 0) {
        self.latitude = latitude
        self.longitude = longitude
        self.zoom = zoom
        self.bearing = bearing
        self.pitch = pitch
        self.eyeScale = eyeScale
        self.lens = lens
        self.pivotHeight = pivotHeight
    }

    public static let fieldOfView: Double = 36.869_897_645_844_02
    /// Settings > Map > Orthographic: zoomed in, the city is drawn without perspective (parallel
    /// lines stay parallel, an architect's model). It blends in between `orthographicZoom` and
    /// `orthographicZoom + 2` so the globe and the wide map keep their perspective.
    nonisolated(unsafe) public static var orthographicEnabled = UserDefaults.standard.bool(forKey: "zuri.camera.orthographic")
    public static let orthographicZoom: Double = 13.5
    public static let minimumZoom: Double = 1.2
    public static let maximumZoom: Double = 21.5
    /// Zoom cap outside the active service area so users cannot dive into empty world ground.
    public static let outsideServiceAreaMaximumZoom: Double = 6.8
    /// When on, zooming outside the active service area smoothly caps at `outsideServiceAreaMaximumZoom`.
    /// Developer tools (such as the Paris test flight) may disable this temporarily.
    nonisolated(unsafe) public static var enforcesServiceAreaZoomCap = true
    /// Globe fully round below this zoom, fully flat above `flatZoom`.
    public static let globeZoom: Double = 4.5
    public static let flatZoom: Double = 6

    /// Maximum allowed zoom at a coordinate: full zoom everywhere inside Tanzania (including
    /// Kilimanjaro, Arusha, Zanzibar, Serengeti, Ngorongoro and Dar) and inside the active service
    /// area, tapering smoothly down to `outsideServiceAreaMaximumZoom` outside Tanzania.
    public static func maximumZoom(latitude: Double, longitude: Double) -> Double {
        guard enforcesServiceAreaZoomCap else { return maximumZoom }
        // Tanzania bounds matching globe.json (south -12.5, west 28.5, north -0.5, east 41.5).
        let dLat = max(0, max(-12.5 - latitude, latitude - (-0.5)))
        let dLon = max(0, max(28.5 - longitude, longitude - 41.5))
        if dLat == 0 && dLon == 0 { return maximumZoom }
        let tzKm = hypot(dLat * 111.32, dLon * 111.32 * cos(latitude * .pi / 180))
        let saKm = ZuriMapEngineHooks.serviceArea.distanceKm(latitude: latitude, longitude: longitude)
        let km = min(tzKm, saKm)
        if km <= 12 { return maximumZoom }
        let t = min(max((km - 12) / 72, 0), 1)
        let s = t * t * (3 - 2 * t)
        return maximumZoom + (outsideServiceAreaMaximumZoom - maximumZoom) * s
    }

    public var centre: CLLocationCoordinate2D { CLLocationCoordinate2D(latitude: latitude, longitude: longitude) }

    /// 0 with perspective, 1 fully orthographic (the setting, blended in by zoom).
    public var orthographic: Double {
        guard Self.orthographicEnabled else { return 0 }
        let t = min(max((zoom - Self.orthographicZoom) / 2, 0), 1)
        let chase = min(max((eyeScale - 0.5) / 0.5, 0), 1)   // the chase camera is always in perspective
        return t * t * (3 - 2 * t) * chase
    }

    /// 0 on the globe, 1 on the flat map.
    public var flatness: Double {
        let t = min(max((zoom - Self.globeZoom) / (Self.flatZoom - Self.globeZoom), 0), 1)
        return t * t * (3 - 2 * t)
    }

    /// Highest pitch allowed at this zoom: none on the globe, rising to 72° over the city, then on to
    /// 86° close in so the camera can look out along the streets to the horizon and the sky.
    public static func maximumPitch(zoom: Double) -> Double {
        let t = min(max((zoom - 5) / 9, 0), 1)
        let low = min(max((zoom - 14) / 2.5, 0), 1)
        return 72 * t + 14 * low * low * (3 - 2 * low)
    }

    public mutating func clamp() {
        latitude = min(max(latitude, -85), 85)
        longitude = (longitude + 540).truncatingRemainder(dividingBy: 360) - 180
        let maxZ = Self.maximumZoom(latitude: latitude, longitude: longitude)
        zoom = min(max(zoom, Self.minimumZoom), maxZ)
        bearing = (bearing + 360).truncatingRemainder(dividingBy: 360)
        eyeScale = min(max(eyeScale, 0.05), 1)
        lens = min(max(lens, 0), 70)
        pivotHeight = min(max(pivotHeight, -50), 500)
        // A close chase eye may sit lower behind the car than the map camera ever does.
        let chase = 1 - eyeScale
        pitch = min(max(pitch, 0), min(Self.maximumPitch(zoom: zoom) + 8 * min(chase / 0.5, 1), 88))
    }

    // MARK: Matrices

    /// Matrices for a drawable of `size` points.
    public struct Matrices: Sendable {
        /// Local metres (camera centre at the origin) to clip.
        public var viewProjection: simd_double4x4
        /// Eye in local metres.
        public var eye: SIMD3<Double>
        /// Eye distance to the centre, metres (backed away when orthographic).
        public var distance: Double
        /// The distance of the plain perspective camera at this zoom: the detail reach is sized on it.
        public var focusDistance: Double
        /// Effective vertical field of view, degrees (narrow when orthographic).
        public var fieldOfView: Double
        public var metresPerPoint: Double
        public var near: Double
        public var far: Double

        public init(viewProjection: simd_double4x4, eye: SIMD3<Double>, distance: Double,
                    focusDistance: Double, fieldOfView: Double, metresPerPoint: Double,
                    near: Double, far: Double) {
            self.viewProjection = viewProjection
            self.eye = eye
            self.distance = distance
            self.focusDistance = focusDistance
            self.fieldOfView = fieldOfView
            self.metresPerPoint = metresPerPoint
            self.near = near
            self.far = far
        }
    }

    /// Sub-pixel clip-space (NDC) offset for the frame being rendered; see `ZuriTemporal`.
    nonisolated(unsafe) public static var jitter = SIMD2<Double>(0, 0)

    /// `m` (any clip-space matrix made this frame) without the jitter.
    public static func unjittered(_ m: simd_double4x4) -> simd_double4x4 {
        guard jitter != .zero else { return m }
        var shift = matrix_identity_double4x4
        shift.columns.3.x = -jitter.x
        shift.columns.3.y = -jitter.y
        return shift * m
    }

    public func matrices(size: CGSize) -> Matrices {
        let height = max(Double(size.height), 1), width = max(Double(size.width), 1)
        let mpp = ZuriMercator.metresPerPoint(latitude: latitude, zoom: zoom)
        let nominal = height / 2 / tan(Self.fieldOfView * .pi / 360) * mpp
        // Orthographic: a dolly zoom. The eye backs away up to 32 times while the lens narrows so the
        // centre plane keeps its scale; at full strength the view is parallel for every purpose, and
        // every shader's eye-relative shading, haze and reach stay consistent along the way.
        let dolly = (1 + 31 * orthographic) * eyeScale
        let distance = nominal * dolly
        let baseLens = lens > 0 ? lens + (Self.fieldOfView - lens) * eyeScale : Self.fieldOfView
        let fov = 2 * atan(tan(baseLens * .pi / 360) / max(1 + 31 * orthographic, 1))
        let p = pitch * .pi / 180, b = bearing * .pi / 180
        let forward = SIMD3<Double>(sin(b), cos(b), 0)
        let target = SIMD3<Double>(0, 0, pivotHeight)
        let eye = target + SIMD3<Double>(-forward.x * distance * sin(p), -forward.y * distance * sin(p), distance * cos(p))
        let view = Self.lookAt(eye: eye, target: target, up: forward)
        // Near: close enough for towers right under a steep camera; far: past the horizon of the
        // tilted plane, or the far side of the globe.
        let near = max(distance * 0.04, 0.5)
        let globeDepth = (1 - flatness) * 2 * ZuriMercator.earthRadius
        let far = distance * (2 + 60 * pow(sin(p), 2)) + globeDepth
        var projection = Self.perspective(fovy: fov, aspect: width / height, near: near, far: far)
        // Temporal anti-aliasing: a sub-pixel shift of the whole picture in clip space, set only while
        // the map renders a frame (zero for picking, layout and everything else).
        if Self.jitter != .zero {
            var shift = matrix_identity_double4x4
            shift.columns.3.x = Self.jitter.x
            shift.columns.3.y = Self.jitter.y
            projection = shift * projection
        }
        return Matrices(viewProjection: projection * view, eye: eye, distance: distance, focusDistance: nominal,
                        fieldOfView: fov * 180 / .pi, metresPerPoint: mpp, near: near, far: far)
    }

    // MARK: Screen and ground

    /// Local metres on the flat map for a coordinate (exact Mercator offset scaled at the centre).
    public func local(_ coordinate: CLLocationCoordinate2D) -> SIMD2<Double> {
        let world = ZuriMercator.worldSize(zoom: zoom)
        let a = ZuriMercator.unit(latitude: latitude, longitude: longitude)
        let c = ZuriMercator.unit(latitude: coordinate.latitude, longitude: coordinate.longitude)
        let mpp = ZuriMercator.metresPerPoint(latitude: latitude, zoom: zoom)
        var dx = c.x - a.x
        if dx > 0.5 { dx -= 1 } else if dx < -0.5 { dx += 1 }
        return SIMD2(dx * world * mpp, -(c.y - a.y) * world * mpp)
    }

    public func coordinate(local: SIMD2<Double>) -> CLLocationCoordinate2D {
        let world = ZuriMercator.worldSize(zoom: zoom)
        let mpp = ZuriMercator.metresPerPoint(latitude: latitude, zoom: zoom)
        let a = ZuriMercator.unit(latitude: latitude, longitude: longitude)
        return ZuriMercator.coordinate(unit: SIMD2(a.x + local.x / (world * mpp), a.y - local.y / (world * mpp)))
    }

    /// Screen point (points, top-left origin) to the ground: the flat plane, or the sphere on the globe.
    public func coordinate(for point: CGPoint, size: CGSize) -> CLLocationCoordinate2D? {
        let m = matrices(size: size)
        let ndc = SIMD2<Double>(Double(point.x) / max(Double(size.width), 1) * 2 - 1, 1 - Double(point.y) / max(Double(size.height), 1) * 2)
        let inverse = m.viewProjection.inverse
        let a = inverse * SIMD4<Double>(ndc.x, ndc.y, 0, 1), b = inverse * SIMD4<Double>(ndc.x, ndc.y, 1, 1)
        let origin = SIMD3(a.x, a.y, a.z) / a.w, end = SIMD3(b.x, b.y, b.z) / b.w
        let direction = simd_normalize(end - origin)
        if flatness > 0.5 {
            guard direction.z < -1e-6 else { return nil }
            let t = (pivotHeight - origin.z) / direction.z
            let hit = origin + direction * t
            return coordinate(local: SIMD2(hit.x, hit.y))
        }
        // Globe: the sphere of radius R whose top touches the origin.
        let r = ZuriMercator.earthRadius
        let centre = SIMD3<Double>(0, 0, -r)
        let oc = origin - centre
        let bq = simd_dot(oc, direction), c = simd_dot(oc, oc) - r * r
        let disc = bq * bq - c
        guard disc >= 0 else { return nil }
        let t = -bq - sqrt(disc)
        let hit = origin + direction * t - centre
        return Self.coordinate(sphereLocal: hit, around: self.centre)
    }

    public func point(for coordinate: CLLocationCoordinate2D, size: CGSize, height: Double = 0, matrices precomputed: Matrices? = nil) -> CGPoint? {
        let m = precomputed ?? matrices(size: size)
        let p: SIMD3<Double>
        if flatness > 0.5 {
            let l = local(coordinate); p = SIMD3(l.x, l.y, height)
        } else {
            p = Self.sphereLocal(coordinate, around: centre) * (ZuriMercator.earthRadius + height) / ZuriMercator.earthRadius
                - SIMD3(0, 0, ZuriMercator.earthRadius)
        }
        let clip = m.viewProjection * SIMD4(p, 1)
        guard clip.w > 1e-9 else { return nil }
        return CGPoint(x: (clip.x / clip.w + 1) / 2 * Double(size.width), y: (1 - clip.y / clip.w) / 2 * Double(size.height))
    }

    /// Unit-radius-R point on the sphere for a coordinate, in the frame whose +z is the centre's up,
    /// +y its north and +x its east (sphere centre at the origin).
    public static func sphereLocal(_ c: CLLocationCoordinate2D, around o: CLLocationCoordinate2D) -> SIMD3<Double> {
        let r = ZuriMercator.earthRadius
        let lat = c.latitude * .pi / 180, lon = c.longitude * .pi / 180
        let lat0 = o.latitude * .pi / 180, lon0 = o.longitude * .pi / 180
        let p = SIMD3(cos(lat) * cos(lon), cos(lat) * sin(lon), sin(lat))
        let up = SIMD3(cos(lat0) * cos(lon0), cos(lat0) * sin(lon0), sin(lat0))
        let east = SIMD3(-sin(lon0), cos(lon0), 0.0)
        let north = simd_cross(up, east)
        return SIMD3(simd_dot(p, east), simd_dot(p, north), simd_dot(p, up)) * r
    }

    public static func coordinate(sphereLocal q: SIMD3<Double>, around o: CLLocationCoordinate2D) -> CLLocationCoordinate2D {
        let lat0 = o.latitude * .pi / 180, lon0 = o.longitude * .pi / 180
        let up = SIMD3(cos(lat0) * cos(lon0), cos(lat0) * sin(lon0), sin(lat0))
        let east = SIMD3(-sin(lon0), cos(lon0), 0.0)
        let north = simd_cross(up, east)
        let n = simd_normalize(q)
        let p = east * n.x + north * n.y + up * n.z
        return CLLocationCoordinate2D(latitude: asin(min(max(p.z, -1), 1)) * 180 / .pi, longitude: atan2(p.y, p.x) * 180 / .pi)
    }

    // MARK: Fitting

    /// Zoom at which `spanKm` fits across `width` points at `latitude`.
    public static func zoom(spanKm: Double, width: Double, latitude: Double) -> Double {
        let mpp = spanKm * 1000 / max(width, 1)
        return log2(cos(latitude * .pi / 180) * 2 * .pi * ZuriMercator.earthRadius / (ZuriMercator.tileSize * mpp))
    }

    // MARK: Maths

    public static func lookAt(eye: SIMD3<Double>, target: SIMD3<Double>, up: SIMD3<Double>) -> simd_double4x4 {
        let z = simd_normalize(eye - target)
        var x = simd_cross(up, z)
        if simd_length(x) < 1e-9 { x = SIMD3(1, 0, 0) }
        x = simd_normalize(x)
        let y = simd_cross(z, x)
        return simd_double4x4(columns: (SIMD4(x.x, y.x, z.x, 0), SIMD4(x.y, y.y, z.y, 0), SIMD4(x.z, y.z, z.z, 0),
                                        SIMD4(-simd_dot(x, eye), -simd_dot(y, eye), -simd_dot(z, eye), 1)))
    }

    /// Right-handed perspective onto Metal's 0...1 depth.
    public static func perspective(fovy: Double, aspect: Double, near: Double, far: Double) -> simd_double4x4 {
        let y = 1 / tan(fovy / 2), x = y / aspect
        let z = far / (near - far)
        return simd_double4x4(columns: (SIMD4(x, 0, 0, 0), SIMD4(0, y, 0, 0), SIMD4(0, 0, z, -1), SIMD4(0, 0, z * near, 0)))
    }
}
