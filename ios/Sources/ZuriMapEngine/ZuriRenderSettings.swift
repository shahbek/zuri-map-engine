import Foundation
import Darwin
import Observation
import QuartzCore

/// Renderer quality preset, picked in Settings > Developer. Max is the full renderer.
public nonisolated enum ZuriQuality: String, CaseIterable, Identifiable, Sendable {
    case ultra, performance, medium, max
    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .ultra: "Ultra performance"
        case .performance: "Performance"
        case .medium: "Medium"
        case .max: "Max"
        }
    }

    public var summary: String {
        switch self {
        case .ultra: "For hot or older phones: 50% internal resolution upscaled, sun shadows read directly (no ambient occlusion, bounce light or lamp pools), smaller shadow map, full buildings only near the centre, no ray tracing or post effects beyond a soft glow. Holds 30 fps as soon as the phone warms."
        case .performance: "67% internal resolution upscaled, glow only, no reflections, depth of field or frame smoothing. Coolest and longest battery."
        case .medium: "80% internal resolution upscaled, glow, water reflections and tilt-shift. No focus blur or wet streets."
        case .max: "Everything at its limit: 75% internal resolution rebuilt to native by MetalFX (native without it), no dynamic drop, 4096 sun shadows, long reflections, focus blur, tilt-shift, wet streets and frame smoothing. With MetalFX on, temporal anti-aliasing at native size gives the cleanest edges."
        }
    }

    /// Fraction of the screen's pixels rendered before upscaling.
    public var resolution: Double {
        switch self { case .ultra: 0.5; case .performance: 0.67; case .medium: 0.8; case .max: 1.0 }
    }
    /// With MetalFX temporal on: the upscaler rebuilds detail from jittered frames, so every preset
    /// renders fewer pixels (the phone log showed Max's main and post passes pixel-bound at native).
    public var temporalResolution: Double {
        switch self { case .ultra: 0.5; case .performance: 0.58; case .medium: 0.67; case .max: 0.75 }
    }
    public var depthOfField: Bool { self == .max }
    public var wetStreets: Bool { self == .max }
    public var waterReflections: Bool { self == .medium || self == .max }
    public var temporal: Bool { self == .max }
    public var tiltShift: Double { switch self { case .ultra, .performance: 0; case .medium: 0.6; case .max: 1 } }
    public var bloom: Double { switch self { case .ultra: 0.5; case .performance: 0.7; case .medium: 0.9; case .max: 1 } }
    /// Max only: lighting (G-buffer, AO, GI, lamps) at full instead of half resolution.
    /// Off on every preset now: Max at native lighting cost 20+ ms in the resolve on a warm phone.
    public var fullResolutionLighting: Bool { false }
    /// Sun shadow map size in texels.
    public var shadowMapSize: Int { switch self { case .ultra, .performance: 1024; case .medium: 2048; case .max: 4096 } }
    /// Ultra only: no G-buffer, AO / bounce resolve or lamp pools; the main pass reads the sun shadow
    /// map directly (the baked vertex AO stays). Saves a whole second geometry pass every frame.
    public var forwardLighting: Bool { self == .ultra }
    /// Effective forward-lighting flag accounting for phone heat: steps down to lightweight forward
    /// shading from `.fair` heat on non-Max presets, and always on `.serious`/`.critical`.
    public func usesForwardLighting(thermal: ProcessInfo.ThermalState) -> Bool {
        if forwardLighting { return true }
        switch thermal {
        case .nominal: return false
        case .fair: return self != .max
        case .serious, .critical: return true
        @unknown default: return true
        }
    }
    /// Ray-traced light is allowed (where the phone supports it and the toggle is on).
    public var allowsRayTracing: Bool { self != .ultra }
    /// Radius of the full building meshes around the view centre, relative to the default (past it the
    /// overview city's simple buildings stand in).
    public var detailReach: Double { self == .ultra ? 0.7 : 1.0 }
    /// Holds 30 fps from "fair" heat, before the phone is properly warm.
    /// Every preset but Max holds 30 fps from "fair" heat, before the phone is properly warm.
    public var capsWhenWarm: Bool { self != .max }
    /// Shadow map size stepped down as the phone heats up (half from "fair", quarter from "serious").
    public func effectiveShadowMapSize(thermal: ProcessInfo.ThermalState) -> Int {
        switch thermal {
        case .nominal: return shadowMapSize
        case .fair: return Swift.max(1024, shadowMapSize / 2)
        case .serious, .critical: return 1024
        @unknown default: return Swift.max(1024, shadowMapSize / 2)
        }
    }
    /// Max only: finer, longer screen-space reflection march.
    public var fineReflections: Bool { self == .max }
    /// Max never drops resolution on its own (heat protection still applies).
    public var dynamicResolution: Bool { self != .max }
    /// Output size relative to the screen when MetalFX is on: Max supersamples at 1.5x.
    /// Temporal MetalFX already anti-aliases at native size, so no preset supersamples any more (Max
    /// used to output 1.5x: 2.25x the pixels for the upscaler, the post effects and the screen).
    public var metalFXOutputScale: Double { 1.0 }
}

/// Developer settings for the map renderer plus the live numbers shown by the Home HUD.
@Observable
@MainActor
public final class ZuriRenderSettings {
    public static let shared = ZuriRenderSettings()
    /// Host-app hook notified whenever `mutedLighting` changes (e.g. syncing `DioramaBakedTileLayer.mutedLighting`).
    public static var onMutedLightingChanged: (@MainActor (Bool) -> Void)?
    /// Thread-safe mirror of `mutedLighting` readable from render threads.
    public nonisolated(unsafe) static var isMutedLighting: Bool = false

    public var quality: ZuriQuality {
        didSet { UserDefaults.standard.set(quality.rawValue, forKey: "ZuriQuality") }
    }
    public var showsHUD: Bool {
        didSet { UserDefaults.standard.set(showsHUD, forKey: "ZuriDevHUD") }
    }
    /// MetalFX upscaling on or off (on devices that support it).
    public var metalFX: Bool {
        didSet { UserDefaults.standard.set(metalFX, forKey: "ZuriMetalFX") }
    }
    /// MetalFX frame interpolation while driving (iOS 26, with the temporal upscaler).
    public var frameInterpolation: Bool {
        didSet { UserDefaults.standard.set(frameInterpolation, forKey: "ZuriFrameInterpolation") }
    }

    /// Ray-traced sun shadows and ambient occlusion (A17 Pro and later).
    public var rayTracing: Bool {
        didSet { UserDefaults.standard.set(rayTracing, forKey: "ZuriRayTracing") }
    }

    /// Dull, even Apple Maps 3D lighting (forward sun shadow map only, soft neutral shadows, no
    /// ray tracing, deferred AO/GI, bloom, SSR, DoF, tilt-shift or haze). Applies in regular
    /// colour mode as well as Plain white mode.
    public var mutedLighting: Bool {
        didSet {
            UserDefaults.standard.set(mutedLighting, forKey: "ZuriMutedLighting")
            Self.isMutedLighting = mutedLighting
            Self.onMutedLightingChanged?(mutedLighting)
            ZuriLightingMood.revision += 1
            NotificationCenter.default.post(name: ZuriLightingMood.changed, object: nil)
        }
    }

    /// Lighting moods (one for day, one for night).
    public var dayMood: ZuriLightingMood {
        didSet { UserDefaults.standard.set(dayMood.rawValue, forKey: "ZuriDayMood"); Self.applyMoods(dayMood, nightMood) }
    }
    public var nightMood: ZuriLightingMood {
        didSet { UserDefaults.standard.set(nightMood.rawValue, forKey: "ZuriNightMood"); Self.applyMoods(dayMood, nightMood) }
    }

    /// Weather over the map and the monsoon wind.
    public var weather: ZuriWeatherKind {
        didSet { UserDefaults.standard.set(weather.rawValue, forKey: "ZuriWeather"); Self.applyWeather(weather, wind) }
    }
    public var wind: ZuriWind {
        didSet { UserDefaults.standard.set(wind.rawValue, forKey: "ZuriWind"); Self.applyWeather(weather, wind) }
    }

    private static func applyWeather(_ kind: ZuriWeatherKind, _ wind: ZuriWind) {
        ZuriWeather.kind = kind
        ZuriWeather.wind = wind
        // Cloud dims the sun: the lighting and its shadow are redrawn like a mood change.
        ZuriLightingMood.revision += 1
        NotificationCenter.default.post(name: ZuriLightingMood.changed, object: nil)
        NotificationCenter.default.post(name: ZuriWeather.changed, object: nil)
    }

    private static func applyMoods(_ day: ZuriLightingMood, _ night: ZuriLightingMood) {
        ZuriLightingMood.day = ZuriLightingMood.dayMoods.contains(day) ? day : .tropical
        ZuriLightingMood.night = ZuriLightingMood.nightMoods.contains(night) ? night : .moonlit
        ZuriLightingMood.revision += 1
        NotificationCenter.default.post(name: ZuriLightingMood.changed, object: nil)
    }

    public struct Live: Equatable {
        public var fps: Double = 0
        public var cpuMS: Double = 0
        public var gpuMS: Double = 0
        public var cpuPercent: Double = 0
        public var thermal: String = "nominal"
        public var internalSize = "-"
        public var outputSize = "-"
        public var upscaler = "none"
        public var drawing = false
        public init() {}
    }
    public private(set) var live = Live()

    // Accumulation between HUD refreshes (2 per second).
    @ObservationIgnored private var frames = 0
    @ObservationIgnored private var cpuSum = 0.0
    @ObservationIgnored private var gpuSum = 0.0
    @ObservationIgnored private var windowStart: CFTimeInterval = 0
    @ObservationIgnored private var lastCPUTime: Double = 0
    @ObservationIgnored private var lastWall: CFTimeInterval = 0

    private init() {
        let d = UserDefaults.standard
        // One-time thermal migration: older / lower-RAM phones (<= 4.5 GiB, e.g. iPhone 12/13/SE)
        // default to Performance so they never overheat; newer phones default to Medium without RT.
        let lowRAM = ProcessInfo.processInfo.physicalMemory <= 4_800_000_000
        let defaultQuality: ZuriQuality = lowRAM ? .performance : .medium
        if !d.bool(forKey: "ZuriThermalDefaultsV2") {
            d.set(defaultQuality.rawValue, forKey: "ZuriQuality")
            d.set(false, forKey: "ZuriRayTracing")
            d.set(true, forKey: "ZuriThermalDefaultsV1")
            d.set(true, forKey: "ZuriThermalDefaultsV2")
        }
        quality = ZuriQuality(rawValue: d.string(forKey: "ZuriQuality") ?? "") ?? defaultQuality
        showsHUD = d.bool(forKey: "ZuriDevHUD")
        metalFX = d.object(forKey: "ZuriMetalFX") as? Bool ?? true
        frameInterpolation = d.object(forKey: "ZuriFrameInterpolation") as? Bool ?? true
        rayTracing = d.object(forKey: "ZuriRayTracing") as? Bool ?? false
        mutedLighting = d.bool(forKey: "ZuriMutedLighting")
        dayMood = ZuriLightingMood(rawValue: d.string(forKey: "ZuriDayMood") ?? "") ?? .goldenHour
        nightMood = ZuriLightingMood(rawValue: d.string(forKey: "ZuriNightMood") ?? "") ?? .sodium
        weather = ZuriWeatherKind(rawValue: d.string(forKey: "ZuriWeather") ?? "") ?? .clear
        wind = ZuriWind(rawValue: d.string(forKey: "ZuriWind") ?? "") ?? .kaskazi
        Self.isMutedLighting = mutedLighting
        Self.onMutedLightingChanged?(mutedLighting)
        Self.applyMoods(dayMood, nightMood)
        ZuriWeather.kind = weather
        ZuriWeather.wind = wind
    }

    /// One finished frame from the map (main actor).
    public func record(cpuMS: Double, gpuMS: Double, internalSize: (Int, Int), outputSize: (Int, Int), upscaler: String) {
        guard showsHUD else { return }
        let now = CACurrentMediaTime()
        if windowStart == 0 { windowStart = now }
        frames += 1; cpuSum += cpuMS; gpuSum += gpuMS
        let span = now - windowStart
        guard span >= 0.5 else { return }
        var next = live
        next.fps = Double(frames) / span
        next.cpuMS = cpuSum / Double(frames)
        next.gpuMS = gpuSum / Double(frames)
        next.cpuPercent = processCPUPercent(now: now)
        next.thermal = Self.thermalName
        next.internalSize = "\(internalSize.0)×\(internalSize.1)"
        next.outputSize = "\(outputSize.0)×\(outputSize.1)"
        next.upscaler = upscaler
        next.drawing = true
        live = next
        frames = 0; cpuSum = 0; gpuSum = 0; windowStart = now
    }

    /// The map stopped drawing (still camera): the HUD shows idle instead of stale numbers.
    public func markIdle() {
        guard showsHUD, live.drawing else { return }
        var next = live
        next.fps = 0; next.drawing = false
        next.thermal = Self.thermalName
        next.cpuPercent = processCPUPercent(now: CACurrentMediaTime())
        live = next
        windowStart = 0; frames = 0; cpuSum = 0; gpuSum = 0
    }

    public static var thermalName: String {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: "nominal"
        case .fair: "fair"
        case .serious: "serious"
        case .critical: "critical"
        @unknown default: "unknown"
        }
    }

    /// Whole-process CPU use since the last sample, as a percentage of one core (can pass 100%).
    private func processCPUPercent(now: CFTimeInterval) -> Double {
        var usage = rusage()
        getrusage(RUSAGE_SELF, &usage)
        let t = Double(usage.ru_utime.tv_sec) + Double(usage.ru_utime.tv_usec) / 1e6
            + Double(usage.ru_stime.tv_sec) + Double(usage.ru_stime.tv_usec) / 1e6
        defer { lastCPUTime = t; lastWall = now }
        guard lastWall > 0, now > lastWall else { return 0 }
        return max(0, (t - lastCPUTime) / (now - lastWall) * 100)
    }
}
