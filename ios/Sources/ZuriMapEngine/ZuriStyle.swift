import Foundation
import Metal
import simd

/// The one shared look of the engine's ground, set once per frame and bound to the globe and the
/// city ground (fragment buffer 2): the sun (the baked tiles' own sun, so hills, buildings and tile
/// shadows are lit from one direction), the Fenn relief tints, and the terrain window.
///
/// Layout matches the MSL `ZuriStyle` in `msl` (nine float4).
public nonisolated struct ZuriStyle {
    /// xyz toward the sun in east / north / up; w 1 at night.
    public var sun: SIMD4<Float>
    /// Warm key colour; w wrap.
    public var litTint: SIMD4<Float>
    /// Cool shade colour; w how far shade shifts toward that hue (0 grey, 1 full).
    public var shadeTint: SIMD4<Float>
    /// Sky fill; w ambient-occlusion strength in valleys.
    public var skyAmbient: SIMD4<Float>
    /// Bare earth on steep slopes; w slope (1 - n.z) where it begins.
    public var bareSteep: SIMD4<Float>
    /// Green on high ground; w metres above which it is full.
    public var greenHigh: SIMD4<Float>
    /// x height exaggeration, y curvature radius in screen pixels, z coast band (m) where bluffs read
    /// as bare, w metres for a DEM value of 1.
    public var terrain: SIMD4<Float>
    /// The DEM window: south, west, north, east (degrees).
    public var window: SIMD4<Float>
    /// xy metres per DEM texel (east, north), z zoom, w relief strength (0 off).
    public var dem: SIMD4<Float>

    /// The Dar window shared by the coast field and the DEM (1280 x 2048, about 86 m per texel).
    public static let darWindow = SIMD4<Float>(-7.6, 38.9, -6.0, 39.9)

    public static func make(zoom: Double, night: Bool) -> ZuriStyle {
        let sunDir = DioramaBakedUniforms.lighting(night: night).sun
        let z = Float(zoom)
        let c = min(max((z - 6) / 10, 0), 1)
        let t = c * c * (3 - 2 * c)
        // Real relief at every zoom: slopes are shaded from true metres (user, 2026-10-31).
        _ = t
        let exaggeration: Float = 1
        let texelEast = Float(1.0 * 111_320 * cos(6.8 * Double.pi / 180) / 1280)
        let texelNorth = Float(1.6 * 110_574 / 2048)
        if night {
            return ZuriStyle(sun: SIMD4(sunDir.x, sunDir.y, sunDir.z, 1),
                             litTint: SIMD4(0.70, 0.78, 1.0, 0.45),
                             shadeTint: SIMD4(0.36, 0.40, 0.62, 0.85),
                             skyAmbient: SIMD4(0.42, 0.48, 0.70, 0.75),
                             bareSteep: SIMD4(0.50, 0.40, 0.42, 0.30),
                             greenHigh: SIMD4(0.40, 0.48, 0.42, 180),
                             terrain: SIMD4(exaggeration, 6, 450, 512),
                             window: darWindow,
                             dem: SIMD4(texelEast, texelNorth, z, 1))
        }
        return ZuriStyle(sun: SIMD4(sunDir.x, sunDir.y, sunDir.z, 0),
                         litTint: SIMD4(1.0, 0.93, 0.82, 0.45),
                         shadeTint: SIMD4(0.494, 0.490, 0.702, 0.85),
                         skyAmbient: SIMD4(0.70, 0.78, 0.94, 0.9),
                         bareSteep: SIMD4(0.875, 0.655, 0.565, 0.30),   // terracotta #DFA790
                         greenHigh: SIMD4(0.580, 0.690, 0.400, 180),     // hill scrub #94B066
                         terrain: SIMD4(exaggeration, 6, 450, 512),
                         window: darWindow,
                         dem: SIMD4(texelEast, texelNorth, z, 1))
    }

    /// Fenn hill shading from the DEM (skill `assets/ZuriTerrainShading.metal`). It returns the light
    /// relative to flat ground, so flat ground, the coast and every tile edge keep exactly the colour
    /// they had: only slopes, valleys and ridges change. Sample it outside branches (it takes mips).
    ///
    /// Zoomed out the light is realistic (`zuriRealRelief`): a Lambert sun key, a sky fill that dims in
    /// valleys and on slopes turned from the zenith, and soft cast shadows marched toward the sun through
    /// the (exaggerated) elevation model, all continuous, so hills read as one real 3D surface with no
    /// bands or contours. From zoom 14 to 16 it eases back into the soft wrap light, so at street level the
    /// ground still matches the baked areas' own shading.
    public static let msl = """
    struct ZuriStyle {
        float4 sun;
        float4 litTint;
        float4 shadeTint;
        float4 skyAmbient;
        float4 bareSteep;
        float4 greenHigh;
        float4 terrain;
        float4 window;
        float4 dem;
    };

    struct ZuriRelief {
        float3 light;   // multiply the lit colour by this (1 on flat ground)
        float bare;     // 0..1 bare earth on steep ground (already 0 where built up)
        float high;     // 0..1 green on high ground (already 0 where built up)
    };

    // Realistic relief light relative to flat, unshadowed ground (exactly 1 there). `N` is the surface
    // normal in east / north / up, `curv` positive in valleys and negative on ridges (about -1..1),
    // `shadow` 1 in sun and 0 in a terrain's cast shadow. Sun: Lambert with a hair of wrap so the
    // terminator on a slope is soft; sky: a hemisphere fill (less on steep ground, less in valleys).
    // In shade only the cool sky light remains, so shadows turn naturally blue instead of grey.
    float3 zuriRealRelief(float3 N, float curv, float shadow, constant ZuriStyle &st) {
        float3 L = normalize(st.sun.xyz);
        float key = saturate((dot(N, L) + 0.08) / 1.08) * shadow;
        float key0 = saturate((L.z + 0.08) / 1.08);
        float occ = saturate(1.0 - max(curv, 0.0) * st.skyAmbient.w * 0.6);
        float sky = (0.55 + 0.45 * N.z) * occ;
        float skyK = st.sun.w > 0.5 ? 0.70 : 0.45;   // moonlight is flatter
        float3 lit = st.litTint.rgb * key + st.skyAmbient.rgb * (skyK * sky);
        float3 flatL = st.litTint.rgb * key0 + st.skyAmbient.rgb * skyK;
        return clamp(lit / max(flatL, float3(1e-3)), float3(0.30), float3(1.35));
    }

    // Soft cast shadow (1 lit, 0 shadowed) of the Dar elevation model at `uv`, ground height `h0` metres
    // (unexaggerated): 14 samples marched toward the sun with growing steps (about 80 x the first step,
    // which is one DEM texel or 1.5 screen pixels), each at the mip that matches its step, with a
    // penumbra that widens with distance. Explicit mip levels, so it may run inside branches.
    float zuriDemShadow(texture2d<float> dem, sampler s, float2 uv, float h0, float mpp, constant ZuriStyle &st) {
        float3 L = normalize(st.sun.xyz);
        float lh = length(L.xy);
        if (lh < 1e-3) return 1.0;
        float2 size = float2(dem.get_width(), dem.get_height());
        float2 tm = max(st.dem.xy, float2(1.0));
        float exag = st.terrain.x, hs = st.terrain.w;
        float2 dir = L.xy / lh;
        float rise = L.z / lh;
        float texM = min(tm.x, tm.y);
        float base = max(texM, mpp * 1.5);
        float ray0 = h0 * exag + 0.05 * base;
        float stepM = base * 0.75, d = 0.0, occ = 0.0;
        for (int i = 0; i < 14; i++) {
            d += stepM;
            float2 o = float2(dir.x * d / tm.x, -dir.y * d / tm.y) / size;   // v grows southward
            float hI = dem.sample(s, uv + o, level(max(log2(stepM / texM), 0.0))).r * hs * exag;
            occ = max(occ, (hI - ray0 - d * rise) / (0.12 * d + 0.35 * base));
            stepM *= 1.28;
        }
        float t = saturate(occ);
        return 1.0 - t * t * (3.0 - 2.0 * t);
    }

    float2 zuriDemUV(float lat, float lon, constant ZuriStyle &st) {
        float4 w = st.window;
        return float2((lon - w.y) / (w.w - w.y), (w.z - lat) / (w.z - w.x));
    }

    ZuriRelief zuriRelief(texture2d<float> dem, sampler s, float2 uv, float mpp, float shoreM, float built,
                          constant ZuriStyle &st) {
        ZuriRelief r;
        float2 size = float2(dem.get_width(), dem.get_height());
        float2 tm = max(st.dem.xy, float2(1.0));
        float hs = st.terrain.w;
        float exag = st.terrain.x;
        // Normal from a stencil two texels wide, or 1.5 screen pixels once a texel is smaller than that.
        float2 stepT = max(float2(2.0), 1.5 * mpp / tm);
        float2 t = stepT / size;
        float hC = dem.sample(s, uv).r * hs;
        float hW = dem.sample(s, uv - float2(t.x, 0.0)).r * hs;
        float hE = dem.sample(s, uv + float2(t.x, 0.0)).r * hs;
        float hN = dem.sample(s, uv - float2(0.0, t.y)).r * hs;   // v grows southward
        float hS = dem.sample(s, uv + float2(0.0, t.y)).r * hs;
        float3 N = normalize(float3((hW - hE) * exag / (2.0 * stepT.x * tm.x),
                                    (hS - hN) * exag / (2.0 * stepT.y * tm.y), 1.0));
        // Curvature over a radius that stays the same on screen: positive in valleys (ambient
        // occlusion), negative on ridges (a lift of key light).
        float2 rT = clamp(st.terrain.y * mpp / tm, float2(1.5), float2(24.0));
        float2 rr = rT / size;
        float ring = dem.sample(s, uv + float2(rr.x, 0.0)).r + dem.sample(s, uv - float2(rr.x, 0.0)).r
                   + dem.sample(s, uv + float2(0.0, rr.y)).r + dem.sample(s, uv - float2(0.0, rr.y)).r;
        float curv = clamp((ring * hs - 4.0 * hC) * exag / (rT.x * tm.x) * 2.0, -1.0, 1.0);

        float3 L = normalize(st.sun.xyz);
        float wrapK = st.litTint.w;
        float d = smoothstep(0.0, 1.0, saturate((dot(N, L) + wrapK) / (1.0 + wrapK)));
        float d0 = smoothstep(0.0, 1.0, saturate((L.z + wrapK) / (1.0 + wrapK)));
        // Hue-shifted wrap diffuse: shade turns toward the cool tint instead of grey.
        float3 shade = mix(float3(0.62), st.shadeTint.rgb, st.shadeTint.w);
        float ao = saturate(1.0 - max(curv, 0.0) * st.skyAmbient.w);
        float3 aoTint = mix(st.shadeTint.rgb, float3(1.0), ao);
        float ridge = max(-curv, 0.0) * 0.10;
        float3 lit = (mix(shade, st.litTint.rgb, d) * 0.78 + st.skyAmbient.rgb * (0.30 * (0.6 + 0.4 * N.z))) * aoTint
                   + ridge * st.litTint.rgb;
        float3 flatL = mix(shade, st.litTint.rgb, d0) * 0.78 + st.skyAmbient.rgb * 0.30;
        float3 soft = lit / max(flatL, float3(1e-3));
        // The hill-shadow march fades out before city zoom (Dar's low hills read fine with the soft
        // light there), so street-level frames skip its texture loop entirely.
        float realW = 1.0 - smoothstep(12.5, 14.5, st.dem.z);
        float shadow = 1.0;
        if (realW > 0.0 && st.dem.w > 0.0) shadow = zuriDemShadow(dem, s, uv, hC, mpp, st);   // uniform branch
        float3 realL = zuriRealRelief(N, curv, shadow, st);
        r.light = mix(float3(1.0), clamp(mix(soft, realL, realW), float3(0.30), float3(1.35)), saturate(st.dem.w));

        float open = 1.0 - built;
        float slope = 1.0 - N.z;
        float coast = 1.0 - smoothstep(0.0, st.terrain.z, max(shoreM, 0.0));
        r.bare = smoothstep(st.bareSteep.w, st.bareSteep.w + 0.2, slope + coast * slope * 2.0) * open;
        r.high = smoothstep(25.0, st.greenHigh.w, hC) * open;
        return r;
    }
    """
    public init(sun: SIMD4<Float>, litTint: SIMD4<Float>, shadeTint: SIMD4<Float>, skyAmbient: SIMD4<Float>, bareSteep: SIMD4<Float>, greenHigh: SIMD4<Float>, terrain: SIMD4<Float>, window: SIMD4<Float>, dem: SIMD4<Float>) { self.sun = sun; self.litTint = litTint; self.shadeTint = shadeTint; self.skyAmbient = skyAmbient; self.bareSteep = bareSteep; self.greenHigh = greenHigh; self.terrain = terrain; self.window = window; self.dem = dem }
}

/// The Dar elevation model (`tools/zuri-terrain/make_dem.py`, Copernicus GLO-30 smoothed for the clay
/// look), loaded once and shared by the globe and the city ground.
public nonisolated enum ZuriTerrain {
    nonisolated(unsafe) private static var cached: (device: UInt64, texture: MTLTexture)?
    private static let lock = NSLock()

    public static func dem(device: MTLDevice) -> MTLTexture? {
        lock.lock(); defer { lock.unlock() }
        if let cached, cached.device == device.registryID { return cached.texture }
        guard let texture = ZuriTextures.loadR16(device: device, name: "dar_dem") else {
            print("[ZuriEngine] no dar_dem.zr16: relief shading off"); return nil
        }
        cached = (device.registryID, texture)
        return texture
    }

    /// A flat 1 x 1 stand-in, so the shaders always have a texture bound (relief strength is 0 then).
    public static func flat(device: MTLDevice) -> MTLTexture? {
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r16Unorm, width: 1, height: 1, mipmapped: false)
        d.usage = .shaderRead
        guard let texture = device.makeTexture(descriptor: d) else { return nil }
        var zero: UInt16 = 0
        texture.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0, withBytes: &zero, bytesPerRow: 2)
        return texture
    }
}
