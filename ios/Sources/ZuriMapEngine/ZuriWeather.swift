import Foundation
import Metal
import QuartzCore
import simd
import UIKit

/// Weather over the map: clear, rain or a thunderstorm. Chosen in Settings > Developer > Weather.
public enum ZuriWeatherKind: String, CaseIterable, Identifiable, Sendable {
    case clear, rain, thunderstorm
    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .clear: "Clear"
        case .rain: "Rain"
        case .thunderstorm: "Thunderstorm"
        }
    }

    public var summary: String {
        switch self {
        case .clear: "A few fair-weather clouds; the sky only moves while you look at it."
        case .rain: "Low grey cloud, soft light and fine rain slanted by the wind."
        case .thunderstorm: "Dark monsoon cloud, heavy rain, lightning bolts and a rumble a moment later."
        }
    }

    /// Cloud cover (0..1), cloud darkness (0..1), rain (0..1), screen grade strength (0..1).
    public var cover: Float { switch self { case .clear: 0.32; case .rain: 0.82; case .thunderstorm: 0.97 } }
    public var darkness: Float { switch self { case .clear: 0; case .rain: 0.45; case .thunderstorm: 1 } }
    public var rain: Float { switch self { case .clear: 0; case .rain: 0.55; case .thunderstorm: 1 } }
    public var grade: Float { switch self { case .clear: 0; case .rain: 0.4; case .thunderstorm: 0.85 } }
    /// Sun and sky multipliers for the lighting: cloud dims the sun and evens out the light.
    public var sunScale: Float { switch self { case .clear: 1; case .rain: 0.42; case .thunderstorm: 0.22 } }
    public var skyScale: Float { switch self { case .clear: 1; case .rain: 1.3; case .thunderstorm: 1.2 } }
}

/// The two monsoon winds of the Swahili coast, plus calm.
public enum ZuriWind: String, CaseIterable, Identifiable, Sendable {
    case calm, kaskazi, kusi
    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .calm: "Calm"
        case .kaskazi: "Kaskazi breeze"
        case .kusi: "Kusi gale"
        }
    }

    public var summary: String {
        switch self {
        case .calm: "No wind: clouds stand still and rain falls straight down."
        case .kaskazi: "The north-east monsoon: a warm steady breeze off the sea."
        case .kusi: "The south-east monsoon: strong gusts that drive the cloud and slant the rain."
        }
    }

    /// Direction the wind blows toward (east, north), unit length, and its strength (0..1).
    public var toward: SIMD2<Float> {
        switch self {
        case .calm: SIMD2(0, -1)
        case .kaskazi: simd_normalize(SIMD2(-0.75, -0.66))   // from the north-east
        case .kusi: simd_normalize(SIMD2(-0.45, 0.89))       // from the south-south-east
        }
    }
    public var strength: Float { switch self { case .calm: 0; case .kaskazi: 0.45; case .kusi: 1 } }
}

/// Sky uniforms. Layout matches `SkyParams` in the globe shader.
public struct ZuriSkyParams: Sendable {
    public init() {}
    /// xyz toward the sun (day) or moon (night) in local east/north/up, w night (0/1).
    public var sun: SIMD4<Float> = SIMD4(0, 0, 1, 0)
    /// rgb the sun's colour (normalised), w how low the sun is (0 high .. 1 on the horizon).
    public var sunColour: SIMD4<Float> = .zero
    /// x cover, y darkness, z / w the cloud field's offset in metres (camera position plus wind drift).
    public var clouds: SIMD4<Float> = .zero
    /// x lightning flash (0..1), y bolt bearing (radians from north), z bolt seed, w bolt brightness (0..1).
    public var flash: SIMD4<Float> = .zero
    /// x seconds (weather clock), y wind strength, z rain, w unused.
    public var misc: SIMD4<Float> = .zero
}

/// Rain overlay uniforms. Layout matches `RainParams` in `ZuriWeatherOverlay.source`.
public struct ZuriRainParams: Sendable {
    public init() {}
    /// x width, y height (pixels), z seconds, w streak length scale.
    public var screen: SIMD4<Float> = .zero
    /// x rain (0..1), y grade (0..1), z night (0/1), w flash (0..1).
    public var rain: SIMD4<Float> = .zero
    /// xy the rain's vanishing point in pixels (where the falling streaks converge), z 1 if it lies
    /// behind the camera (streaks then diverge), w unused.
    public var vanish: SIMD4<Float> = .zero
    /// Skyfall through the cloud deck while zooming from the globe to the city: x zoom, y amount,
    /// z cover, w cloud drift seconds.
    public var veil: SIMD4<Float> = .zero
}

/// Shared weather state and its clocks. Set on the main actor; read by the renderers.
public enum ZuriWeather {
    nonisolated(unsafe) public static var kind: ZuriWeatherKind = .clear
    nonisolated(unsafe) public static var wind: ZuriWind = .kaskazi
    public static let changed = Notification.Name("ZuriWeatherChanged")

    /// Cloud drift clock (seconds); only advances while the weather animates, so a still map stays still.
    nonisolated(unsafe) public private(set) static var clock: Double = 0
    nonisolated(unsafe) private static var drift = SIMD2<Double>(0, 0)
    // Lightning: the current strike and when the next comes.
    nonisolated(unsafe) private static var strikeStart: Double = -100
    nonisolated(unsafe) private static var strikeBearing: Float = 0
    nonisolated(unsafe) private static var strikeSeed: Float = 0
    nonisolated(unsafe) private static var strikeVisible: Bool = false
    nonisolated(unsafe) private static var nextStrike: Double = 0
    nonisolated(unsafe) private static var now: Double = 0

    /// The sky is on screen: the top edge of the view reaches above the horizon.
    public static func skyVisible(_ camera: ZuriCamera) -> Bool {
        camera.flatness > 0.5 && camera.pitch + ZuriCamera.fieldOfView / 2 > 88
    }

    /// Rain or storm keeps the map drawing; wind alone only while the sky is on screen.
    @MainActor public static func animates(_ camera: ZuriCamera) -> Bool {
        guard !UIAccessibility.isReduceMotionEnabled, camera.flatness > 0.5 else { return false }
        return kind != .clear || (wind != .calm && skyVisible(camera))
    }

    /// Advances the clocks and the lightning; called once per tick by the map.
    @MainActor public static func advance(now t: Double, dt: Double, camera: ZuriCamera) {
        now = t
        guard animates(camera) else { return }
        clock += dt
        // Clouds drift with the wind (metres per second), faster in the gale.
        let speed = Double(6 + 30 * wind.strength) * (wind == .calm ? 0 : 1)
        drift += SIMD2(Double(wind.toward.x), Double(wind.toward.y)) * speed * dt
        drift.x = drift.x.truncatingRemainder(dividingBy: cloudPeriod)
        drift.y = drift.y.truncatingRemainder(dividingBy: cloudPeriod)
        guard kind == .thunderstorm else { return }
        if nextStrike == 0 { nextStrike = t + Double.random(in: 1.5...4) }
        if t >= nextStrike {
            strikeStart = t
            // Bolts land somewhere in the half of the sky the camera faces, so they are seen.
            let b = Float(camera.bearing * .pi / 180)
            strikeBearing = b + Float.random(in: -0.45...0.45)
            strikeSeed = Float.random(in: 0...97)
            strikeVisible = Double.random(in: 0...1) < 0.75
            nextStrike = t + Double.random(in: 5...12)
            // Thunder a moment later: one heavy, soft rumble.
            let delay = Double.random(in: 0.9...2.4)
            DispatchQueue.main.asyncAfter(deadline: .now() + delay) {
                guard kind == .thunderstorm else { return }
                let rumble = UIImpactFeedbackGenerator(style: .heavy)
                rumble.impactOccurred(intensity: CGFloat.random(in: 0.55...0.95))
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.12) {
                    UIImpactFeedbackGenerator(style: .soft).impactOccurred(intensity: 0.6)
                }
            }
        }
    }

    /// The flash brightness now: two or three quick flickers that fade over about 0.7 s.
    public static var flash: Float {
        guard kind == .thunderstorm else { return 0 }
        let a = now - strikeStart
        guard a >= 0, a < 0.8 else { return 0 }
        let pulses = exp(-a * 9) + 0.75 * exp(-max(a - 0.16, 0) * 12) * (a > 0.16 ? 1 : 0)
            + 0.5 * exp(-max(a - 0.34, 0) * 10) * (a > 0.34 ? 1 : 0)
        return Float(min(pulses, 1))
    }

    /// The noise lattice wraps every 289 cells of 1400 m: the drift and the camera wrap on that period.
    public static let cloudPeriod: Double = 289 * 1400

    // MARK: Lighting

    /// The mood's light under the current weather: cloud dims the sun and lifts / greys the sky fill.
    public static func adjust(_ l: ZuriLightingMood.Light) -> ZuriLightingMood.Light {
        guard kind != .clear else { return l }
        var o = l
        o.sunColour = l.sunColour * kind.sunScale
        let grey = SIMD3<Float>(repeating: simd_dot(l.sky, SIMD3(0.33, 0.34, 0.33)))
        o.sky = simd_mix(l.sky, grey * SIMD3(0.92, 0.97, 1.08), SIMD3(repeating: kind.darkness * 0.6)) * kind.skyScale
        return o
    }

    // MARK: Sky

    public static func skyParams(camera: ZuriCamera, night: Bool) -> ZuriSkyParams {
        var p = ZuriSkyParams()
        let l = ZuriLightingMood.active(night: night).light
        let s = simd_normalize(l.sun)
        p.sun = SIMD4(s, night ? 1 : 0)
        let c = l.sunColour / max(l.sunColour.max(), 1e-3)
        p.sunColour = SIMD4(c, 1 - min(max(s.z / 0.6, 0), 1))
        let unit = ZuriMercator.unit(latitude: camera.latitude, longitude: camera.longitude)
        var fromDar = SIMD2<Double>(unit.x, unit.y) - ZuriMercator.darMercator
        fromDar.x -= fromDar.x.rounded()
        // Mercator y grows to the south; the sky's north is +y.
        let metres = SIMD2<Double>(fromDar.x, -fromDar.y) * Double(ZuriMercator.darWorldMetres) + drift
        let wrapped = SIMD2<Double>(metres.x.truncatingRemainder(dividingBy: cloudPeriod),
                                    metres.y.truncatingRemainder(dividingBy: cloudPeriod))
        p.clouds = SIMD4(kind.cover, kind.darkness, Float(wrapped.x), Float(wrapped.y))
        let f = flash
        p.flash = SIMD4(f, strikeBearing, strikeSeed, strikeVisible ? f : 0)
        p.misc = SIMD4(Float(clock.truncatingRemainder(dividingBy: 3600)), wind.strength, kind.rain, 0)
        return p
    }
}

/// Draws rain streaks, the storm grade and lightning flashes over the finished picture (after any
/// upscaling, so temporal anti-aliasing never smears the fast streaks). Reads the picture under each
/// pixel with framebuffer fetch: one light full-screen pass, only while it rains.
@MainActor
public final class ZuriWeatherOverlay {
    private var pipeline: MTLRenderPipelineState?
    private let format: MTLPixelFormat
    private let renderPass: MTLRenderPassDescriptor = {
        let p = MTLRenderPassDescriptor()
        p.colorAttachments[0].loadAction = .load
        p.colorAttachments[0].storeAction = .store
        return p
    }()

    public init(device: MTLDevice, format: MTLPixelFormat) {
        self.format = format
        do {
            let library = try ZuriShaderCache.library(device, source: Self.source)
            let d = MTLRenderPipelineDescriptor()
            d.label = "Zuri weather overlay"
            d.vertexFunction = library.makeFunction(name: "zuriRainVertex")
            d.fragmentFunction = library.makeFunction(name: "zuriRainFragment")
            d.colorAttachments[0].pixelFormat = format
            pipeline = try ZuriPipelineArchive.shared.makePipeline(device: device, descriptor: d)
        } catch {
            ZuriPerfLog.log("[Weather] overlay disabled: \(error.localizedDescription)")
        }
    }

    /// True when the overlay has something to draw.
    public static var active: Bool { ZuriWeather.kind != .clear }

    /// How thick the cloud deck around the camera is at a zoom: the camera falls through it between
    /// the globe and the city (thickest near zoom 8.3), clear below the cloud base.
    public static func veil(zoom: Double) -> Float {
        func ss(_ a: Double, _ b: Double, _ x: Double) -> Double { let t = min(max((x - a) / (b - a), 0), 1); return t * t * (3 - 2 * t) }
        return Float(ss(5.6, 7.4, zoom) * (1 - ss(9.2, 11.2, zoom)))
    }

    /// Draws onto `target` (the drawable) in its own pass.
    public func encode(_ commandBuffer: MTLCommandBuffer, target: MTLTexture, camera: ZuriCamera, size: CGSize, night: Bool,
                matrices precomputedMatrices: ZuriCamera.Matrices? = nil) {
        let veil = Self.veil(zoom: camera.zoom)
        let weather = Self.active && camera.flatness > 0.3
        guard let pipeline, weather || veil > 0.002 else { return }
        renderPass.colorAttachments[0].texture = target
        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: renderPass) else { return }
        encoder.label = "Zuri weather"
        var p = ZuriRainParams()
        let w = Float(target.width), h = Float(target.height)
        p.screen = SIMD4(w, h, Float(ZuriWeather.clock.truncatingRemainder(dividingBy: 600)), 1)
        let kind = ZuriWeather.kind
        p.veil = SIMD4(Float(camera.zoom), veil, max(kind.cover, 0.45), Float(ZuriWeather.clock.truncatingRemainder(dividingBy: 3600)))
        // Rain thins out as the camera climbs above the cloud base; none from high above.
        let fade = Float(min(max((camera.zoom - 10) / 3, 0), 1))
        p.rain = weather ? SIMD4(kind.rain * fade, kind.grade * Float(camera.flatness), night ? 1 : 0, ZuriWeather.flash)
                         : SIMD4(0, 0, night ? 1 : 0, 0)
        // The direction the drops fall, tilted by the wind, projected to find where streaks converge.
        let windTilt = ZuriWeather.wind.toward * ZuriWeather.wind.strength * 0.55
        let fall = SIMD4<Double>(Double(windTilt.x), Double(windTilt.y), -1, 0)
        let m = precomputedMatrices ?? camera.matrices(size: size)
        let clip = ZuriCamera.unjittered(m.viewProjection) * fall
        let wClip = abs(clip.w) < 1e-6 ? 1e-6 : clip.w
        let ndc = SIMD2<Double>(clip.x / wClip, clip.y / wClip)
        let px = SIMD2<Float>(Float((ndc.x * 0.5 + 0.5) * Double(w)), Float((0.5 - ndc.y * 0.5) * Double(h)))
        let far: Float = 1e6
        p.vanish = SIMD4(min(max(px.x, -far), far), min(max(px.y, -far), far), clip.w < 0 ? 1 : 0, 0)
        encoder.setRenderPipelineState(pipeline)
        encoder.setFragmentBytes(&p, length: MemoryLayout<ZuriRainParams>.stride, index: 0)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        encoder.endEncoding()
    }

    nonisolated public static let source = """
    #include <metal_stdlib>
    using namespace metal;

    struct RainParams { float4 screen; float4 rain; float4 vanish; float4 veil; };

    float veilHash(float2 p) { return fract(sin(dot(p, float2(41.3, 289.1))) * 15731.7); }
    float veilNoise(float2 p) {
        float2 i = floor(p), f = fract(p);
        f = f * f * (3.0 - 2.0 * f);
        return mix(mix(veilHash(i), veilHash(i + float2(1, 0)), f.x), mix(veilHash(i + float2(0, 1)), veilHash(i + 1.0), f.x), f.y);
    }
    float veilFbm(float2 p) {
        float s = 0.0, a = 0.5;
        for (int k = 0; k < 5; k++) { s += a * veilNoise(p); p = p * 2.03 + float2(17.1, 9.7); a *= 0.5; }
        return s;
    }
    struct RainOut { float4 position [[position]]; };

    vertex RainOut zuriRainVertex(uint vid [[vertex_id]]) {
        float2 p = float2((vid << 1) & 2, vid & 2) * 2.0 - 1.0;
        RainOut o; o.position = float4(p, 0.0, 1.0); return o;
    }

    float rainHash(float2 p) { return fract(sin(dot(p, float2(127.1, 311.7))) * 43758.5453); }

    // One layer of streaks around the vanishing point: columns in angle, drops moving toward it
    // along the log of the radius (so near streaks are long and fast, far ones short and fine).
    float rainLayer(float ang, float logR, float r, float columns, float k, float speed, float len, float density, float t, float seed) {
        float x = ang * columns;
        float col = floor(x);
        float jitter = rainHash(float2(col, seed)) - 0.5;
        float fx = fract(x) - 0.5 - jitter * 0.5;
        float y = logR * k + t * speed * (0.85 + 0.3 * rainHash(float2(col, seed + 3.0))) + jitter * 13.0;
        float cell = floor(y);
        float fy = fract(y);
        float present = step(rainHash(float2(col * 1.7 + seed, cell)), density);
        float along = smoothstep(0.0, 0.06, fy) * (1.0 - smoothstep(len * 0.4, len, fy));
        // Width in pixels stays about 1.2 px whatever the column spacing.
        float pxWide = abs(fx) * r / max(columns, 1.0);
        float across = 1.0 - smoothstep(0.35, 1.25, pxWide);
        return present * along * across;
    }

    fragment half4 zuriRainFragment(RainOut in [[stage_in]], constant RainParams &p [[buffer(0)]],
                                    half4 dst [[color(0)]]) {
        float3 c = float3(dst.rgb);
        float rain = p.rain.x, grade = p.rain.y, night = p.rain.z, flash = p.rain.w;
        float2 pos = in.position.xy;
        float2 uv = pos / p.screen.xy;
        // Storm grade: cooler, a little desaturated and darker, heavier toward the edges.
        float lum = dot(c, float3(0.2126, 0.7152, 0.0722));
        c = mix(c, float3(lum), 0.30 * grade);
        c *= mix(float3(1.0), night > 0.5 ? float3(0.86, 0.90, 1.0) : float3(0.80, 0.86, 0.94), grade);
        float2 e = uv - 0.5;
        c *= 1.0 - grade * 0.22 * smoothstep(0.15, 0.75, dot(e, e) * 2.2);
        // Rain streaks, three depths.
        if (rain > 0.001) {
            float2 v = (pos - p.vanish.xy) * (p.vanish.z > 0.5 ? -1.0 : 1.0);
            float r = length(v);
            // Drops move toward the vanishing point (away from it when it lies behind the camera).
            float t = p.screen.z * (p.vanish.z > 0.5 ? -1.0 : 1.0);
            float dist = length(p.vanish.xy - p.screen.xy * 0.5);
            // Column count per radian: about one column every 26 px at the screen's centre.
            float base = max(dist, p.screen.y * 0.35) / 26.0;
            // Cells along the fall about 110 px long on screen, however far the vanishing point is.
            float k = max(9.0, dist / 110.0);
            float ang = atan2(v.x, v.y);
            float logR = log(max(r, 1.0));
            float s = rainLayer(ang, logR, r, base * 1.0, k, 14.0, 0.55, 0.30 * rain, t, 1.0) * 0.85
                    + rainLayer(ang, logR, r, base * 1.9, k, 10.0, 0.45, 0.38 * rain, t, 7.0) * 0.55
                    + rainLayer(ang, logR, r, base * 3.4, k, 7.0, 0.35, 0.45 * rain, t, 13.0) * 0.32;
            float3 streak = night > 0.5 ? float3(0.62, 0.66, 0.78) : float3(0.88, 0.92, 0.97);
            c = mix(c, streak, saturate(s) * 0.26);
            // A faint veil of falling water softens the far city.
            float veil = rain * 0.07 * (1.0 - uv.y * 0.6);
            c = mix(c, night > 0.5 ? float3(0.10, 0.12, 0.18) : float3(0.72, 0.77, 0.84), veil);
        }
        // Skyfall: three cloud sheets around the camera at different depths. Each grows outward
        // from the screen centre as the zoom rises (the camera falls through it), thickens, then
        // thins and is gone once passed, so the city opens up below the cloud base.
        float veil = p.veil.y;
        if (veil > 0.002) {
            float2 cpos = (pos - p.screen.xy * 0.5) / p.screen.y;
            float drift = p.veil.w * 0.004;
            float3 litC = night > 0.5 ? float3(0.13, 0.15, 0.22) : float3(0.97, 0.96, 0.95);
            float3 shadeC = night > 0.5 ? float3(0.04, 0.05, 0.09) : float3(0.60, 0.67, 0.78);
            for (int k = 0; k < 3; k++) {
                float peak = 7.2 + float(k) * 0.95;
                float rel = p.veil.x - peak;                       // < 0 approaching, > 0 passed
                float scale = exp2(-rel * 1.1);
                float pass = exp(-rel * rel * 1.6);
                float2 q = cpos * 2.4 * scale + float2(float(k) * 31.7 + drift, float(k) * 11.3);
                float n = veilFbm(q);
                float cover = smoothstep(0.62 - p.veil.z * 0.22, 0.86 - p.veil.z * 0.22, n + pass * 0.18);
                float shade = saturate((n - veilFbm(q + float2(0.06, 0.09))) * 6.0 + 0.55);
                float3 cc = mix(shadeC, litC, shade);
                // City glow lights night cloud from beneath.
                if (night > 0.5) cc += float3(1.0, 0.62, 0.30) * 0.08 * (1.0 - shade);
                c = mix(c, cc, cover * pass * veil * 0.92);
            }
            // A soft haze in the thick of it.
            c = mix(c, night > 0.5 ? float3(0.06, 0.07, 0.11) : float3(0.88, 0.90, 0.94), veil * veil * 0.25);
        }
        // Lightning lights everything for a moment, a cold blue-white.
        c += flash * float3(0.62, 0.70, 0.92) * (0.18 + 0.55 * lum) * (night > 0.5 ? 1.4 : 0.8);
        return half4(half3(saturate(c)), dst.a);
    }
    """
}
