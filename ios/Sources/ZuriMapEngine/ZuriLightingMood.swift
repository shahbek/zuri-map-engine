import Foundation
import simd

/// Lighting moods: one sun (or moon), sky and bounce light plus a matching screen grade. Everything
/// stays runtime PBR; a mood only changes the light and the grade, never the textures.
/// Chosen in Settings > Developer > Lighting; one day mood and one night mood are active at a time.
public enum ZuriLightingMood: String, CaseIterable, Identifiable, Sendable {
    // Day
    case tropical, goldenHour, highNoon, morningHaze, stormLight, cinematicDay
    // Night
    case moonlit, sodium, blueHour, midnightNoir, cinematicNight

    public var id: String { rawValue }

    public static let dayMoods: [ZuriLightingMood] = [.tropical, .goldenHour, .highNoon, .morningHaze, .stormLight, .cinematicDay]
    public static let nightMoods: [ZuriLightingMood] = [.moonlit, .sodium, .blueHour, .midnightNoir, .cinematicNight]

    public var title: String {
        switch self {
        case .tropical: "Clear tropical"
        case .goldenHour: "Golden hour"
        case .highNoon: "Equatorial noon"
        case .morningHaze: "Humid morning"
        case .stormLight: "Monsoon break"
        case .moonlit: "Full moon"
        case .sodium: "Sodium city"
        case .blueHour: "Blue hour"
        case .midnightNoir: "Overcast city night"
        case .cinematicDay: "Cinematic miniature (test)"
        case .cinematicNight: "Cinematic miniature night (test)"
        }
    }

    public var summary: String {
        switch self {
        case .tropical: "Clear mid-morning over the coast: near-white sun, deep blue sky fill, crisp shadows."
        case .goldenHour: "Low western sun, long amber shadows, cool blue shade."
        case .highNoon: "Sun almost straight overhead: tiny shadows, bright roofs, a strong blue sky."
        case .morningHaze: "Low eastern sun through humid sea air: soft peach light, pale sky, gentle shadows."
        case .stormLight: "Sun breaking under a dark monsoon sky: bright walls against slate shade."
        case .moonlit: "Full moon high overhead: cool silver light, soft shadows, warm windows."
        case .sodium: "Orange street-light glow, dim moon, warm haze."
        case .blueHour: "Twenty minutes after sunset: the sky lights the city, a last rose glow in the west."
        case .midnightNoir: "Low cloud lit by the city from below: no moon, warm brown sky, glowing windows."
        case .cinematicDay: "Warm city, cool sky: peach-gold sun 15° up from the west-northwest, violet-blue shade, peachy-blue distance."
        case .cinematicNight: "Islands of light: faint blue moon, glowing main roads and beacons, quiet homes, indigo-to-teal sky."
        }
    }

    /// Direction toward the sun / moon (z up), its colour, the sky fill and the ground bounce (linear).
    public struct Light: Sendable {
        public var sun: SIMD3<Float>
        public var sunColour: SIMD3<Float>
        public var sky: SIMD3<Float>
        public var bounce: SIMD3<Float>
        public init(sun: SIMD3<Float>, sunColour: SIMD3<Float>, sky: SIMD3<Float>, bounce: SIMD3<Float>) {
            self.sun = sun; self.sunColour = sunColour; self.sky = sky; self.bounce = bounce
        }
    }

    /// Screen grade: shadow and highlight tints, contrast (0..1 S-curve mix), saturation, vignette, exposure.
    public struct Grade: Sendable {
        public var shadow: SIMD3<Float>
        public var light: SIMD3<Float>
        public var contrast: Float
        public var saturation: Float
        public var vignette: Float
        public var exposure: Float
        public init(shadow: SIMD3<Float>, light: SIMD3<Float>, contrast: Float, saturation: Float, vignette: Float, exposure: Float) {
            self.shadow = shadow; self.light = light; self.contrast = contrast; self.saturation = saturation; self.vignette = vignette; self.exposure = exposure
        }
    }

    /// Dull, even Apple Maps 3D lighting for Plain white mode: high soft neutral sun (short soft
    /// architectural shadows), bright neutral overcast sky fill and low contrast, independent of
    /// cinematic moods and weather.
    public static let plainWhiteLight = Light(
        sun: SIMD3(-0.32, -0.38, 0.86),
        sunColour: SIMD3(0.98, 0.98, 0.97) * 0.72,
        sky: SIMD3(0.76, 0.79, 0.84) * 0.68,
        bounce: SIMD3(0.72, 0.72, 0.73) * 0.24
    )

    /// Neutral, understated grade for Plain white mode: no colour tint, no contrast S-curve, no vignette.
    public static let plainWhiteGrade = Grade(
        shadow: SIMD3(1, 1, 1),
        light: SIMD3(1, 1, 1),
        contrast: 0,
        saturation: 0.92,
        vignette: 0,
        exposure: 1.0
    )

    /// The mood's light under the current weather (cloud dims the sun and evens the sky fill).
    public var light: Light { ZuriWeather.adjust(baseLight) }

    public var baseLight: Light {
        switch self {
        case .tropical:
            return Light(sun: SIMD3(-0.46, -0.52, 0.72), sunColour: SIMD3(1.0, 0.93, 0.82) * 1.38,
                         sky: SIMD3(0.40, 0.56, 0.92) * 0.40, bounce: SIMD3(0.62, 0.54, 0.42) * 0.22)
        case .goldenHour:
            return Light(sun: SIMD3(-0.82, -0.30, 0.34), sunColour: SIMD3(1.0, 0.60, 0.32) * 1.55,
                         sky: SIMD3(0.40, 0.50, 0.80) * 0.40, bounce: SIMD3(0.78, 0.46, 0.26) * 0.26)
        case .highNoon:
            return Light(sun: SIMD3(-0.14, -0.18, 0.97), sunColour: SIMD3(1.0, 0.97, 0.93) * 1.5,
                         sky: SIMD3(0.38, 0.55, 0.96) * 0.36, bounce: SIMD3(0.66, 0.58, 0.46) * 0.30)
        case .morningHaze:
            return Light(sun: SIMD3(0.86, 0.26, 0.44), sunColour: SIMD3(1.0, 0.78, 0.58) * 1.08,
                         sky: SIMD3(0.66, 0.70, 0.80) * 0.58, bounce: SIMD3(0.70, 0.58, 0.46) * 0.28)
        case .stormLight:
            return Light(sun: SIMD3(-0.70, 0.36, 0.40), sunColour: SIMD3(1.0, 0.86, 0.66) * 1.72,
                         sky: SIMD3(0.28, 0.34, 0.44) * 0.30, bounce: SIMD3(0.52, 0.46, 0.38) * 0.16)
        case .moonlit:
            return Light(sun: SIMD3(-0.25, -0.35, 0.90), sunColour: SIMD3(0.58, 0.70, 1.0) * 0.38,
                         sky: SIMD3(0.07, 0.11, 0.28) * 0.40, bounce: SIMD3(0.55, 0.36, 0.22) * 0.05)
        case .sodium:
            return Light(sun: SIMD3(-0.55, -0.70, 0.46), sunColour: SIMD3(0.62, 0.70, 1.0) * 0.24,
                         sky: SIMD3(0.20, 0.14, 0.20) * 0.32, bounce: SIMD3(0.85, 0.44, 0.15) * 0.16)
        case .blueHour:
            return Light(sun: SIMD3(-0.95, -0.25, 0.12), sunColour: SIMD3(0.92, 0.52, 0.58) * 0.16,
                         sky: SIMD3(0.18, 0.30, 0.72) * 0.72, bounce: SIMD3(0.50, 0.38, 0.34) * 0.08)
        case .midnightNoir:
            return Light(sun: SIMD3(-0.30, -0.58, 0.76), sunColour: SIMD3(0.75, 0.66, 0.58) * 0.08,
                         sky: SIMD3(0.30, 0.20, 0.15) * 0.34, bounce: SIMD3(0.80, 0.45, 0.20) * 0.10)
        case .cinematicDay:
            // One key light: a peach-gold sun (stylised ~3600 K) about 15° up from the west-northwest,
            // a violet-blue sky fill and a warm bounce off pavement and facades.
            return Light(sun: SIMD3(-0.892, 0.370, 0.259), sunColour: SIMD3(1.0, 0.74, 0.50) * 1.62,
                         sky: SIMD3(0.44, 0.46, 0.88) * 0.42, bounce: SIMD3(0.88, 0.58, 0.36) * 0.30)
        case .cinematicNight:
            // A faint cool moon from roughly opposite the day sun (east-southeast), an indigo sky fill and
            // a quiet bounce: the practicals carry the warmth.
            return Light(sun: SIMD3(0.77, -0.32, 0.57), sunColour: SIMD3(0.55, 0.68, 1.0) * 0.22,
                         sky: SIMD3(0.10, 0.15, 0.34) * 0.36, bounce: SIMD3(0.42, 0.32, 0.30) * 0.06)
        }
    }

    public var grade: Grade {
        switch self {
        case .tropical:
            return Grade(shadow: SIMD3(0.94, 0.98, 1.06), light: SIMD3(1.03, 1.0, 0.96), contrast: 0.18, saturation: 1.0, vignette: 0.22, exposure: 1.0)
        case .goldenHour:
            return Grade(shadow: SIMD3(0.86, 0.93, 1.10), light: SIMD3(1.12, 0.98, 0.82), contrast: 0.32, saturation: 1.1, vignette: 0.38, exposure: 1.0)
        case .highNoon:
            return Grade(shadow: SIMD3(0.92, 0.98, 1.08), light: SIMD3(1.02, 1.01, 0.98), contrast: 0.26, saturation: 1.02, vignette: 0.18, exposure: 1.0)
        case .morningHaze:
            return Grade(shadow: SIMD3(0.98, 0.99, 1.03), light: SIMD3(1.06, 1.0, 0.92), contrast: 0.06, saturation: 0.9, vignette: 0.2, exposure: 1.04)
        case .stormLight:
            return Grade(shadow: SIMD3(0.86, 0.94, 1.06), light: SIMD3(1.08, 1.0, 0.88), contrast: 0.36, saturation: 0.9, vignette: 0.4, exposure: 0.98)
        case .moonlit:
            return Grade(shadow: SIMD3(0.88, 0.98, 1.10), light: SIMD3(1.08, 0.99, 0.88), contrast: 0.22, saturation: 0.82, vignette: 0.42, exposure: 1.0)
        case .sodium:
            return Grade(shadow: SIMD3(0.92, 0.95, 1.04), light: SIMD3(1.18, 0.96, 0.74), contrast: 0.3, saturation: 1.05, vignette: 0.5, exposure: 1.0)
        case .blueHour:
            return Grade(shadow: SIMD3(0.88, 0.96, 1.12), light: SIMD3(1.10, 0.98, 0.88), contrast: 0.16, saturation: 1.06, vignette: 0.34, exposure: 1.06)
        case .midnightNoir:
            return Grade(shadow: SIMD3(0.98, 0.96, 0.98), light: SIMD3(1.12, 0.98, 0.84), contrast: 0.26, saturation: 0.9, vignette: 0.48, exposure: 1.0)
        case .cinematicDay:
            return Grade(shadow: SIMD3(0.88, 0.92, 1.10), light: SIMD3(1.08, 1.0, 0.88), contrast: 0.26, saturation: 1.12, vignette: 0.26, exposure: 1.02)
        case .cinematicNight:
            return Grade(shadow: SIMD3(0.86, 0.95, 1.12), light: SIMD3(1.10, 0.99, 0.88), contrast: 0.22, saturation: 0.96, vignette: 0.38, exposure: 1.05)
        }
    }

    /// The Cinematic Miniature look ("warm city, cool sky"); nil for every other mood, which keeps its
    /// exact current output. Haze, horizon and zenith colours are display (sRGB) values shared by the
    /// sky, the globe's ground, the overview city and the tiles' post pass, so distance melts into one
    /// sky with no seam; `fill` is a linear coloured shadow floor so shade never goes black.
    public struct Look: Sendable {
        public var hazeSun: SIMD3<Float>, hazeAway: SIMD3<Float>, zenith: SIMD3<Float>
        /// Most haze far away (0..1) and its depth scale (metres, plus a few camera distances).
        public var hazeMax: Float, hazeScale: Float
        /// Bloom only on real emitters: a high threshold, modest strength.
        public var bloomThreshold: Float, bloomStrength: Float
        /// Light hierarchy: street lamps (secondary), residential windows (tertiary), landmarks (primary).
        public var lampGain: Float, windowGain: Float, beaconGain: Float
        public var fill: SIMD3<Float>
        /// Saturation on coloured surfaces only (roads and neutral walls keep theirs).
        public var saturation: Float
        public init(hazeSun: SIMD3<Float>, hazeAway: SIMD3<Float>, zenith: SIMD3<Float>,
                    hazeMax: Float, hazeScale: Float, bloomThreshold: Float, bloomStrength: Float,
                    lampGain: Float, windowGain: Float, beaconGain: Float, fill: SIMD3<Float>, saturation: Float) {
            self.hazeSun = hazeSun; self.hazeAway = hazeAway; self.zenith = zenith
            self.hazeMax = hazeMax; self.hazeScale = hazeScale
            self.bloomThreshold = bloomThreshold; self.bloomStrength = bloomStrength
            self.lampGain = lampGain; self.windowGain = windowGain; self.beaconGain = beaconGain
            self.fill = fill; self.saturation = saturation
        }
    }

    public var look: Look? {
        switch self {
        case .cinematicDay:
            return Look(hazeSun: SIMD3(0.98, 0.84, 0.68), hazeAway: SIMD3(0.70, 0.73, 0.90), zenith: SIMD3(0.38, 0.50, 0.82),
                        hazeMax: 0.82, hazeScale: 2600, bloomThreshold: 0.9, bloomStrength: 0.14,
                        lampGain: 1, windowGain: 1, beaconGain: 1, fill: SIMD3(0.050, 0.044, 0.095), saturation: 1.16)
        case .cinematicNight:
            return Look(hazeSun: SIMD3(0.075, 0.165, 0.235), hazeAway: SIMD3(0.135, 0.110, 0.175), zenith: SIMD3(0.018, 0.024, 0.085),
                        hazeMax: 0.72, hazeScale: 3000, bloomThreshold: 0.6, bloomStrength: 0.7,
                        lampGain: 1.4, windowGain: 0.5, beaconGain: 1.35, fill: SIMD3(0.010, 0.014, 0.036), saturation: 1.0)
        default:
            return nil
        }
    }

    /// The active look packed for the shaders: h0 rgb haze toward the sun, w most haze; h1 rgb haze away
    /// from the sun, w 1 when cinematic; h2 xyz toward the sun, w haze scale (m); h3 rgb zenith.
    /// All zero for the other moods (their shaders keep today's path).
    public static func atmosphere(night: Bool) -> (SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>) {
        let mood = active(night: night)
        guard let l = mood.look else { return (.zero, .zero, .zero, .zero) }
        // Cloud greys the haze toward the sky's overcast colour.
        let kind = ZuriWeather.kind
        let cover: Float = kind == .clear ? 0 : 0.25 + kind.darkness * 0.45
        let grey: SIMD3<Float> = night ? SIMD3(0.07, 0.08, 0.10) : SIMD3(0.66, 0.68, 0.72)
        let sun = simd_normalize(mood.baseLight.sun)
        return (SIMD4(simd_mix(l.hazeSun, grey, SIMD3(repeating: cover)), l.hazeMax),
                SIMD4(simd_mix(l.hazeAway, grey, SIMD3(repeating: cover)), 1),
                SIMD4(sun, l.hazeScale),
                SIMD4(l.zenith, 0))
    }

    // Active moods, read by the renderers on any thread (set on the main actor by the settings).
    nonisolated(unsafe) public static var day: ZuriLightingMood = .goldenHour
    nonisolated(unsafe) public static var night: ZuriLightingMood = .sodium
    /// Bumped on every change, so the map redraws its sun shadow.
    nonisolated(unsafe) public static var revision = 0
    public static let changed = Notification.Name("ZuriLightingMoodChanged")

    public static func active(night: Bool) -> ZuriLightingMood { night ? Self.night : day }

    /// Cinematic atmosphere shared by every layer (packed as in `atmosphere(night:)`). Haze is aerial
    /// perspective, not fog: the first ~250 m (or about one camera distance) stay crisp, further away
    /// colour eases toward the horizon colour of that bearing (warm toward the sun, cool away), so
    /// distant districts lose contrast into the same sky the horizon shows.
    public static let msl = """
    float3 zuriCineHorizon(float2 flat, float4 h0, float4 h1, float4 h2) {
        float2 f = flat / max(length(flat), 1e-4);
        float2 s = h2.xy / max(length(h2.xy), 1e-4);
        float toward = saturate(dot(f, s) * 0.5 + 0.5);
        return mix(h1.rgb, h0.rgb, toward * toward * (3.0 - 2.0 * toward));
    }
    float zuriCineHazeAmount(float d, float camDist, float4 h0, float4 h2) {
        float near = max(250.0, camDist * 1.1);
        return h0.w * (1.0 - exp(-max(d - near, 0.0) / (h2.w + camDist * 3.0)));
    }
    // `rel`: the point relative to the eye (x east, y north, z up), colours in display space.
    float3 zuriCineHaze(float3 c, float3 rel, float camDist, float4 h0, float4 h1, float4 h2) {
        float t = zuriCineHazeAmount(length(rel), camDist, h0, h2);
        return mix(c, zuriCineHorizon(rel.xy, h0, h1, h2), t);
    }
    """
}
