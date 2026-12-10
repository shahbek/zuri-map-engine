import Foundation
import Metal
import simd

/// Uniforms shared by the baked-tile shaders. Layout matches `BakedUniforms` in the MSL below.
public nonisolated struct DioramaBakedUniforms {
    public var matrix: simd_float4x4 = matrix_identity_float4x4
    /// xyz camera position in the tile frame, w unused (0).
    public var eye: SIMD4<Float> = .zero
    /// xyz direction towards the sun (moon at night), w 1 at night.
    public var sun: SIMD4<Float> = .zero
    /// rgb sun colour, w 1 when the drawable needs sRGB encoding in the shader.
    public var sunColour: SIMD4<Float> = .zero
    /// x: vertex position unit in metres for landmark draws (0 = the tiles' centimetres; the
    /// kilometre-long Tanzanite bridge uses 2 cm so it fits the 16-bit positions). y: 1 = Zuri engine
    /// water style (the engine's shared stylized sea). zw: the tile centre in the Zuri city frame
    /// (metres), which anchors that sea to the globe's and overview city's.
    public var shadowColour: SIMD4<Float> = .zero
    public var skyColour: SIMD4<Float> = .zero
    public var bounceColour: SIMD4<Float> = .zero
    /// xy: centre of the reveal circle in the tile frame (zero = tile centre; a landmark arriving
    /// after its tile runs its own reveal round itself). Fog is not used.
    public var fogColour: SIMD4<Float> = .zero
    /// halfX, halfY, seconds (water drift), w: 0 no baked building light (old tiles), 1 baked building
    /// light in shell vertices and instances (tiles v3), 2 a landmark drawn into the tile.
    public var tile: SIMD4<Float> = .zero
    /// xy: offset from the drawn mesh's origin to the tile centre (light-map lookup; zero for tiles,
    /// the landmark's position for landmarks drawn into the tile's light), zw drawable size in pixels.
    public var frame: SIMD4<Float> = .zero
    /// Arrival reveal: x radius (m) from the tile centre, y feather width (m), z 1 while revealing,
    /// w dithered fade-in amount (0 = off; Zuri engine crossfade with the overview city).
    public var reveal: SIMD4<Float> = .zero
    /// Runtime lighting (`ZuriLighting`): x 1 when the half-resolution lighting buffers (G-buffer,
    /// resolved shadow / AO / GI, lamp light) are valid for this frame, y 1 when the sun shadow map
    /// is valid, z normal-offset bias in metres, w constant depth bias (shadow clip units).
    public var lighting: SIMD4<Float> = .zero
    /// Mesh-local position -> the sun shadow map's clip space (valid when `lighting.y` is 1).
    public var shadowMatrix: simd_float4x4 = matrix_identity_float4x4
    /// Cinematic Miniature mood (zero for every other mood): x 1 when on, y street-lamp gain,
    /// z residential window gain, w landmark (beacon) gain.
    public var look: SIMD4<Float> = .zero
    /// rgb coloured shadow fill (linear) so shade never goes black, w saturation of coloured surfaces.
    public var fill: SIMD4<Float> = .zero

    /// The fixed light the tiles were baked for (linear). Day: the skill's ground-shadow sun as a
    /// strong warm key, a blue sky fill and a warm ground bounce; the bake supplies how much of each
    /// reaches every vertex (`tools/skill-tiles/light_bake.py`). Night: dramatic moonlight - a bright
    /// silver-blue moon raking in low from the baked sun's side (the baked shadows still agree, walls
    /// facing it glow cool while the far sides fall into deep blue), a stronger night-sky fill so the
    /// city reads, a warm city bounce from below, and the orange windows, lamps and pools against it.
    /// Brighter than before (user, 2026-10-19) but still unmistakably night.
    public static func lighting(night: Bool, plainWhite: Bool = false) -> DioramaBakedUniforms {
        // The active lighting mood (Settings > Developer > Lighting); Tropical and Moonlit are the
        // original day and night values. Plain white mode uses a flat, dull Apple Maps 3D light
        // with no mood fill or cinematic saturation/bloom overrides.
        var u = DioramaBakedUniforms()
        if plainWhite && !night {
            let l = ZuriLightingMood.plainWhiteLight
            u.sun = SIMD4(simd_normalize(l.sun), 0)
            u.sunColour = SIMD4(l.sunColour, 0)
            u.skyColour = SIMD4(l.sky, 0)
            u.bounceColour = SIMD4(l.bounce, 0)
            return u
        }
        let l = ZuriLightingMood.active(night: night).light
        u.sun = SIMD4(simd_normalize(l.sun), night ? 1 : 0)
        u.sunColour = SIMD4(l.sunColour, 0)
        u.skyColour = SIMD4(l.sky, 0)
        u.bounceColour = SIMD4(l.bounce, 0)
        if let look = ZuriLightingMood.active(night: night).look {
            u.look = SIMD4(1, look.lampGain, look.windowGain, look.beaconGain)
            u.fill = SIMD4(look.fill, look.saturation)
        }
        return u
    }
    public init() {}
}

/// Per-draw module constants for instanced draws: x = position unit (m), y 1 = road paint (clipped
/// to the asphalt), z 1 = tree (foliage varied and deepened per instance), w unused.
public nonisolated struct DioramaBakedModuleConstants {
    public var module: SIMD4<Float> = .zero
    public init() {}
}

public nonisolated enum DioramaBakedShader {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var cached: (device: ObjectIdentifier, library: MTLLibrary)?

    public static func library(for device: MTLDevice) -> MTLLibrary? {
        lock.lock(); defer { lock.unlock() }
        if let cached, cached.device == ObjectIdentifier(device) { return cached.library }
        do {
            let library = try ZuriShaderCache.library(device, source: source)
            cached = (ObjectIdentifier(device), library)
            return library
        } catch {
            print("[Baked] shader compile failed: \(error.localizedDescription)")
            return nil
        }
    }

    /// The baked fragment, compiled opaque (no blending, no discard, so the GPU can drop hidden
    /// fragments before shading) or for the arrival reveal (feathered alpha).
    public static func fragment(_ library: MTLLibrary, revealing: Bool, clipPaint: Bool = false, translucent: Bool = false) -> MTLFunction? {
        let values = MTLFunctionConstantValues()
        var flag = revealing
        values.setConstantValue(&flag, type: .bool, index: 0)
        var clip = clipPaint
        values.setConstantValue(&clip, type: .bool, index: 1)
        var trans = translucent
        values.setConstantValue(&trans, type: .bool, index: 2)
        return try? library.makeFunction(name: "bakedFragment", constantValues: values)
    }

    /// Opaque and reveal pipelines for one baked vertex function.
    /// Shared across tiles (one compile per kind, not per tile) and recorded in the pipeline archive.
    /// `sampleCount` is 4 in Zuri's own engine (MSAA) and 1 on Mapbox.
    public static func pipelines(device: MTLDevice, library: MTLLibrary, vertex: MTLFunction, color: MTLPixelFormat,
                          depth: MTLPixelFormat, sampleCount: Int = 1, clipPaint: Bool = false,
                          translucent: Bool = false) -> (opaque: MTLRenderPipelineState, reveal: MTLRenderPipelineState)? {
        func make(_ revealing: Bool) -> MTLRenderPipelineState? {
            guard let fragment = fragment(library, revealing: revealing, clipPaint: clipPaint, translucent: translucent) else { return nil }
            let d = MTLRenderPipelineDescriptor()
            // The pipeline cache keys on function names; the label keeps specialized variants apart.
            if clipPaint { d.label = "bakedPaintClip" }
            else if translucent { d.label = revealing ? "bakedTransReveal" : "bakedTrans" }
            d.vertexFunction = vertex
            d.fragmentFunction = fragment
            d.colorAttachments[0].pixelFormat = color
            if revealing || translucent {
                d.colorAttachments[0].isBlendingEnabled = true
                d.colorAttachments[0].sourceRGBBlendFactor = .sourceAlpha
                d.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
                d.colorAttachments[0].sourceAlphaBlendFactor = .one
                d.colorAttachments[0].destinationAlphaBlendFactor = .oneMinusSourceAlpha
            }
            d.depthAttachmentPixelFormat = depth
            if depth == .depth32Float_stencil8 || depth == .x32_stencil8 { d.stencilAttachmentPixelFormat = depth }
            d.rasterSampleCount = sampleCount
            do { return try DioramaPipelineCache.shared.state(device: device, descriptor: d) } catch {
                print("[Baked] pipeline creation failed: \(error.localizedDescription)"); return nil
            }
        }
        guard let opaque = make(false), let reveal = make(true) else { return nil }
        return (opaque, reveal)
    }

    public static let source = """
    #include <metal_stdlib>
    using namespace metal;

    \(ZuriWaterShader.msl)

    struct BakedVertex {
        packed_short3 p;
        packed_char2 n;
        packed_uchar3 c;
        uchar ao;
        uchar pattern;
        uchar flags;
        ushort coast;
    };

    struct BakedInstance {
        packed_float3 p;
        float yaw;
        packed_half3 s;
        uchar flags;
        uchar pad;
    };

    struct BakedUniforms {
        float4x4 matrix;
        float4 eye;
        float4 sun;
        float4 sunColour;
        float4 shadowColour;
        float4 skyColour;
        float4 bounceColour;
        float4 fogColour;
        float4 tile;
        float4 frame;
        float4 reveal;
        float4 lighting;
        float4x4 shadowMatrix;
        float4 look;
        float4 fill;
    };

    constant bool kRevealing [[function_constant(0)]];
    constant bool kClipPaintValue [[function_constant(1)]];
    constant bool kClipPaint = is_function_constant_defined(kClipPaintValue) && kClipPaintValue;
    constant bool kTranslucentValue [[function_constant(2)]];
    constant bool kTranslucent = is_function_constant_defined(kTranslucentValue) && kTranslucentValue;

    // p: xyz centre, w half width | n: xyz facing (zero = faces the camera), w half height |
    // c: rgb linear colour, w glow spread (m).
    struct BakedGlow {
        float4 p;
        float4 n;
        float4 c;
    };

    struct GlowOut {
        float4 position [[position]];
        float2 q;
        float2 half_;
        float spread;
        float3 colour;
    };

    // Shell vertices only: the skill's corner-bevel attributes (shellFS) and pattern coordinates.
    struct BakedExtra {
        packed_char2 nl;
        packed_char2 nr;
        packed_half4 bev;
        uchar flags;
        uchar pad0;
        uchar pad1;
        uchar pad2;
    };

    struct BakedOut {
        float4 position [[position]];
        float3 world;
        float3 normal;
        float3 colour;
        float ao;
        float pattern [[flat]];
        float ground;
        float coast;
        float3 nl;
        float3 nr;
        float4 bev;
        float shell [[flat]];
        float2 light;
        float wallH;
        float rnd [[flat]];
        float building [[flat]];
    };

    static float bakedHashI(float3 p) {
        float h = sin(p.x * 12.9898 + p.y * 78.233 + p.z * 37.719) * 43758.5453;
        return h - floor(h);
    }

    static float3 bakedOct(float2 e) {
        float3 n = float3(e, 1.0 - abs(e.x) - abs(e.y));
        if (n.z < 0.0) {
            float2 s = float2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
            n.xy = (1.0 - abs(n.yx)) * s;
        }
        return normalize(n);
    }

    static BakedOut bakedStatic(uint vid, const device BakedVertex *vertices, constant BakedUniforms &u) {
        BakedVertex v = vertices[vid];
        BakedOut o;
        float3 p = float3(short3(v.p)) * (u.shadowColour.x > 0.0 ? u.shadowColour.x : 0.01) * ((v.flags & 128) ? 2.0 : 1.0);
        o.world = p;
        o.position = u.matrix * float4(p, 1.0);
        o.normal = bakedOct(float2(char2(v.n)) / 127.0);
        o.colour = float3(uchar3(v.c)) / 255.0;
        o.ao = float(v.ao) / 255.0;
        o.pattern = float(v.pattern);
        o.ground = (v.flags & 1) != 0 ? 1.0 : 0.0;
        o.coast = (float(v.coast) - 32768.0) * 0.1;
        o.nl = o.normal; o.nr = o.normal; o.bev = float4(0, 0, 1000, 0); o.shell = 0.0;
        // Landmarks (tile.w 2) are lit in full with a little sky occlusion and take night spill on
        // their lower walls; other static geometry is ground or sits on it.
        bool landmark = u.tile.w > 1.5;
        o.light = landmark ? float2(1.0, 0.85) : float2(1.0, 1.0);
        o.wallH = landmark ? p.z : 100.0;
        if (landmark) o.ground = 0.0;
        o.rnd = 0.0;
        o.building = landmark ? 1.0 : 0.0;
        return o;
    }

    // Depth layering of the flat ground. Land, paths, asphalt, kerbs/pavements and markings lie a few
    // centimetres apart on the same draped surface; with Mapbox's depth slice that is below depth
    // precision a few hundred metres away, so they flickered through each other (speckled ground,
    // roads that seemed not to load). Each layer is moved towards the eye along the view ray - the
    // same pixel, only nearer in depth - by a distance that grows with range.
    static float4 bakedLayered(float3 p, float layer, constant BakedUniforms &u) {
        if (layer <= 0.0) return u.matrix * float4(p, 1.0);
        float3 toEye = u.eye.xyz - p;
        float d = max(length(toEye), 1e-3);
        float step_ = clamp(d * 1.2e-4, 0.006, 0.35);
        return u.matrix * float4(p + toEye / d * (layer * step_), 1.0);
    }

    static float bakedGroundLayer(float pattern) {
        if (pattern == 61.0) return 5.0;                                  // court lines over their slab
        if (pattern == 62.0) return 4.0;                                  // tennis inner court, basketball keys
        if (pattern == 60.0) return 3.0;                                  // court slab
        if (pattern == 10.0 || pattern == 27.0) return 1.0;               // asphalt, dirt roads
        if (pattern == 28.0 || pattern == 0.0 || pattern == 13.0 || pattern == 14.0 || pattern == 80.0) return 2.0;  // pavements, kerbs, paving
        if (pattern == 12.0 || pattern == 26.0 || pattern == 25.0) return 0.0; // water
        return 0.0;                                                       // land
    }

    vertex BakedOut bakedVertex(uint vid [[vertex_id]],
                                const device BakedVertex *vertices [[buffer(0)]],
                                constant BakedUniforms &u [[buffer(1)]]) {
        BakedOut o = bakedStatic(vid, vertices, u);
        // Drains and ditches beside roads are removed: their lips (pattern 0) and murky water
        // (pattern 12) carry fixed colours, so those triangles collapse.
        if (u.tile.w < 1.5) {
            float3 c = o.colour * 255.0;
            bool lip = o.pattern == 0.0 && (all(abs(c - float3(189.0, 183.0, 174.0)) < 2.5) || all(abs(c - float3(125.0, 140.0, 82.0)) < 2.5));
            bool murk = o.pattern == 12.0 && (all(abs(c - float3(79.0, 94.0, 85.0)) < 2.5) || all(abs(c - float3(92.0, 106.0, 82.0)) < 2.5));
            if (lip || murk) { o.position = float4(0.0, 0.0, 2.0, 1.0); return o; }
        }
        if (u.tile.w < 1.5 && abs(o.normal.z) > 0.5) o.position = bakedLayered(o.world, bakedGroundLayer(o.pattern), u);
        return o;
    }

    // Decal mask pass (top-down, max blend) into a two-channel picture: R asphalt, G dirt.
    fragment float4 bakedDecalFragment(BakedOut in [[stage_in]]) {
        if (in.pattern == 10.0) return float4(1.0, 0.0, 0.0, 0.0);
        if (in.pattern == 27.0) return float4(0.0, 1.0, 0.0, 0.0);
        discard_fragment();
        return float4(0.0);
    }

    // Ground colour picture (top-down, highest surface wins by depth): the colour of the land itself
    // (land grid and land/park/plot ground), so the land is shaded from one smooth picture instead of
    // per-vertex grid colours, and boundaries between land types can be warped into soft, organic edges.
    fragment float4 bakedGroundColourFragment(BakedOut in [[stage_in]]) {
        float p = in.pattern;
        if (!(p == 0.0 || p == 9.0) || in.normal.z < 0.5) discard_fragment();
        return float4(in.colour, 1.0);
    }


    vertex BakedOut bakedShellVertex(uint vid [[vertex_id]],
                                     const device BakedVertex *vertices [[buffer(0)]],
                                     constant BakedUniforms &u [[buffer(1)]],
                                     const device BakedExtra *extras [[buffer(2)]],
                                     constant uint &shellBase [[buffer(3)]]) {
        BakedOut o = bakedStatic(vid, vertices, u);
        BakedExtra e = extras[vid - shellBase];
        o.nl = bakedOct(float2(char2(e.nl)) / 127.0);
        o.nr = bakedOct(float2(char2(e.nr)) / 127.0);
        o.bev = float4(half4(e.bev));
        o.shell = ((e.flags & 1) != 0 ? 2.0 : 1.0) + ((e.flags & 2) != 0 ? 2.0 : 0.0);
        // Baked sun (low byte) and sky (high byte) visibility; walls never read the ground map.
        BakedVertex v = vertices[vid];
        if (u.tile.w > 0.5) {
            uint bits = uint(v.coast);
            o.light = float2(float(bits & 255u), float(bits >> 8)) / 255.0;
            o.ground = 0.0;
        }
        o.wallH = max(o.bev.w, 0.0);
        o.building = 1.0;
        return o;
    }

    // Wall assemblies on cartoon-warped walls lean with the wall: flag bits 2-7 == 62 mark the
    // record, pad then holds the lean as int8 in 0.25 degree steps (+ = top leans outward). The
    // lean is a turn about the module's own x axis (local -y faces outward), applied before yaw.
    static float bakedInstanceTilt(BakedInstance inst) {
        if ((uint(inst.flags) >> 2) != 62u) return 0.0;
        return float(as_type<char>(inst.pad)) * (0.25 * M_PI_F / 180.0);
    }
    static float3 bakedTiltX(float3 l, float ct, float st) {
        return float3(l.x, l.y * ct - l.z * st, l.y * st + l.z * ct);
    }

    vertex BakedOut bakedInstanceVertex(uint vid [[vertex_id]], uint iid [[instance_id]],
                                        const device BakedVertex *vertices [[buffer(0)]],
                                        constant BakedUniforms &u [[buffer(1)]],
                                        const device BakedInstance *instances [[buffer(2)]],
                                        const device float4 *slots [[buffer(3)]],
                                        const device uint *slotOf [[buffer(4)]]) {
        // The whole instance buffer is bound and draws start at their base instance (GPU-culled
        // indirect draws and the CPU path alike); the module's constants come from its slot.
        BakedVertex v = vertices[vid];
        BakedInstance inst = instances[iid];
        float4 module = slots[slotOf[iid] & 0xFFFFu];
        float3 stretch = float3(float(inst.s[1]), 1.0, float(inst.s[2]));
        float scale = float(inst.s[0]);
        float3 local = float3(short3(v.p)) * module.x * stretch;
        float c = cos(inst.yaw), s = sin(inst.yaw);
        float tilt = bakedInstanceTilt(inst);
        float ct = cos(tilt), st = sin(tilt);
        float3 leaned = bakedTiltX(local, ct, st);
        float3 rotated = float3(c * leaned.x - s * leaned.y, s * leaned.x + c * leaned.y, leaned.z);
        float3 p = rotated * scale + float3(inst.p);
        float3 n = bakedTiltX(bakedOct(float2(char2(v.n)) / 127.0) / stretch, ct, st);
        n = normalize(float3(c * n.x - s * n.y, s * n.x + c * n.y, n.z));
        BakedOut o;
        o.world = p;
        o.position = u.matrix * float4(p, 1.0);
        o.normal = n;
        o.colour = float3(uchar3(v.c)) / 255.0;
        if (module.z > 0.5) {
            // Trees: each canopy its own deeper green (big ones darkest), so stands of trees read as
            // rich, shaded masses instead of one flat tone. Trunks (not green) stay as they are.
            float3 c3 = o.colour;
            if (c3.g > c3.r * 1.04 && c3.g >= c3.b) {
                float k = bakedHashI(float3(inst.p) + 17.0);
                float depth = mix(0.9, 0.56, k) * mix(1.0, 0.82, saturate((scale - 1.0) * 1.2));
                float3 deep = c3 * float3(0.78, 0.96, 0.86);   // toward a cooler, deeper green
                o.colour = mix(c3, deep, k) * depth;
            }
        }
        o.ao = float(v.ao) / 255.0;
        float pattern = float(v.pattern);
        if ((inst.flags & 1) != 0 && pattern == 33.0) pattern = 38.0;
        o.pattern = pattern;
        bool baked = u.tile.w > 0.5;
        // Flat ground decals (road markings) keep the ground map's shadows; everything else standing
        // on the ground uses its baked visibility (old tiles: the previous low-part rule).
        o.ground = ((inst.flags & 2) != 0 && local.z * scale < (baked ? 0.06 : 0.35)) ? 1.0 : 0.0;
        // Road markings and other flat decals sit above every ground layer.
        if (o.ground > 0.5 && abs(n.z) > 0.9) o.position = bakedLayered(p, 3.0, u);
        o.coast = 0.0;
        // Road paint is marked with shell -1 (still "not a shell" everywhere else) so the paint-clip
        // pipeline can cut it to the asphalt.
        o.nl = n; o.nr = n; o.bev = float4(0, 0, 1000, 0); o.shell = module.y > 0.5 ? -1.0 : 0.0;
        // Baked per instance: sun visibility in pad, sky visibility in flag bits 2-7 (tilted
        // records carry their lean there instead and count as fully open).
        o.light = (baked && (uint(inst.flags) >> 2) < 61u)
            ? float2(float(inst.pad) / 255.0, float(inst.flags >> 2) / 63.0) : float2(1.0);
        o.wallH = (inst.flags & 2) != 0 ? max(local.z * scale, 0.0) : 100.0;
        o.rnd = bakedHashI(float3(inst.p));
        // 1: part of a building (bits 2-7 61 or 62), 0.75: a free object (tree, prop, furniture).
        uint code = uint(inst.flags) >> 2;
        o.building = (code == 61u || code == 62u) ? 1.0 : 0.75;
        return o;
    }

    // Integer hash of a lattice point (every caller passes whole numbers): exact at any distance from
    // the origin, so patterns stay clean in the city-wide frame they now run in.
    static float bakedHash(float2 p) {
        uint2 q = as_type<uint2>(int2(round(p)));
        uint h = (q.x * 2654435761u) ^ (q.y * 2246822519u) ^ 0x9E3779B9u;
        h ^= h >> 15; h *= 2246822519u; h ^= h >> 13; h *= 3266489917u; h ^= h >> 16;
        return float(h) * (1.0 / 4294967295.0);
    }
    static float bakedNoise(float2 p) {
        float2 i = floor(p), f = p - i;
        float2 w = f * f * (3.0 - 2.0 * f);
        float a = bakedHash(i), b = bakedHash(i + float2(1, 0));
        float c = bakedHash(i + float2(0, 1)), d = bakedHash(i + float2(1, 1));
        return mix(mix(a, b, w.x), mix(c, d, w.x), w.y);
    }
    static float bakedFbm(float2 p) {
        return bakedNoise(p) * 0.5 + bakedNoise(p * 2.03) * 0.25 + bakedNoise(p * 4.12) * 0.125;
    }
    static float3 bakedLinear(float3 c) { return pow(max(c, float3(0.0)), float3(2.2)); }
    static float bakedHash3(float3 p) {
        float h = sin(p.x * 127.1 + p.y * 311.7 + p.z * 74.7) * 43758.5453;
        return h - floor(h);
    }
    static float bakedFbm2(float2 p) { return bakedNoise(p) * 0.5 + bakedNoise(p * 2.03) * 0.25; }

    // Soft ground noise: an integer hash (no sine precision loss far from the tile centre), quintic
    // easing and octaves rotated against each other, so no square cells or grid lines show.
    static float bakedHashU(float2 p) {
        uint2 q = as_type<uint2>(int2(p));
        uint h = q.x * 1597334677u ^ q.y * 3812015801u;
        h *= 1597334677u; h ^= h >> 16; h *= 2246822519u; h ^= h >> 13;
        return float(h) * (1.0 / 4294967295.0);
    }
    static float bakedSoft(float2 p) {
        float2 i = floor(p), f = p - i;
        float2 w = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
        float a = bakedHashU(i), b = bakedHashU(i + float2(1, 0));
        float c = bakedHashU(i + float2(0, 1)), d = bakedHashU(i + float2(1, 1));
        return mix(mix(a, b, w.x), mix(c, d, w.x), w.y);
    }
    // High-precision value noise for close-up micro-detail at large world coordinates (cityQ ~10 km).
    // Splits uv into integer + fractional parts before scaling by an integer frequency so fract()
    // keeps full 24-bit precision and finite-difference normals never stair-step into square flecks.
    static float bakedSoftHP(float2 uv, float intFreq, float2 offset) {
        float2 ui = floor(uv);
        float2 uf = uv - ui;
        float2 sf = uf * intFreq + offset;
        float2 sfi = floor(sf);
        float2 f = sf - sfi;
        float2 i = ui * intFreq + sfi;
        float2 w = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
        float a = bakedHashU(i), b = bakedHashU(i + float2(1, 0));
        float c = bakedHashU(i + float2(0, 1)), d = bakedHashU(i + float2(1, 1));
        return mix(mix(a, b, w.x), mix(c, d, w.x), w.y);
    }
    static float bakedSoftFbm(float2 p) {
        float s = bakedSoft(p) * 0.5;
        p = float2(0.8 * p.x - 0.6 * p.y, 0.6 * p.x + 0.8 * p.y) * 2.03 + 3.1;
        s += bakedSoft(p) * 0.3;
        p = float2(0.8 * p.x - 0.6 * p.y, 0.6 * p.x + 0.8 * p.y) * 2.01 + 7.7;
        s += bakedSoft(p) * 0.2;
        return s;
    }
    // One planar layer of the coral limestone (case 17): x = tone, yz = bump slope along the plane.
    // Fine pits and grain fade with the footprint of a pixel so they never alias into stripes.
    // 2026-11-16 round 2 ("blotchy, pitted cliff"): pits are broad soft hollows (~0.5 m) and the grain
    // a faint 0.25 m texture instead of 12 cm dark dashes; the bump is half as strong and fades early.
    static float3 bakedRockLayer(float2 q) {
        float fine = 1.0 - saturate(length(fwidth(q)) * 4.0);
        float m = bakedSoftFbm(q * 0.4);
        float g0 = bakedSoft(q * 2.5), gx = bakedSoft((q + float2(0.08, 0.0)) * 2.5), gy = bakedSoft((q + float2(0.0, 0.08)) * 2.5);
        float pit = smoothstep(0.6, 0.92, bakedSoft(q * 2.0 + 5.3)) * fine;
        float grain = (bakedSoft(q * 4.0) - 0.5) * fine;
        float tone = (0.9 + 0.14 * m) * (1.0 - 0.1 * pit) * (1.0 + 0.05 * grain);
        return float3(tone, (g0 - gx) * 1.5 * fine, (g0 - gy) * 1.5 * fine);
    }

    // Arrival reveal: a round shape growing from the tile centre. Its rim is gently uneven (two slow
    // lobes and a soft noise round the circle, small against the feather, no streaks) and fades over
    // a wide feather into the map underneath.
    // 4x4 ordered dither threshold for a pixel, in (0, 1). The Zuri overview city uses the same
    // pattern the other way round, so a tile and the city never both cover a pixel mid-fade.
    constant float BAKED_BAYER[16] = { 0.0, 8.0, 2.0, 10.0, 12.0, 4.0, 14.0, 6.0, 3.0, 11.0, 1.0, 9.0, 15.0, 7.0, 13.0, 5.0 };
    static float bakedBayer(float2 pixel) {
        uint2 q = uint2(pixel) & 3u;
        return (BAKED_BAYER[q.y * 4u + q.x] + 0.5) / 16.0;
    }

    static float bakedReveal(float2 q, float4 r) {
        if (r.z < 0.5) return 1.0;
        float d = length(q);
        float2 dir = d > 1e-3 ? q / d : float2(1.0, 0.0);
        float a = atan2(dir.y, dir.x);
        float uneven = sin(a * 3.0 + 1.3) * 0.45 + sin(a * 5.0 - 0.7) * 0.25
                     + (bakedNoise(dir * 1.7 + float2(7.3, 2.1)) - 0.5) * 0.8;
        float edge = r.x + r.y * 0.3 * uneven;
        float t = saturate((d - (edge - r.y)) / (2.0 * r.y));
        return 1.0 - t * t * (3.0 - 2.0 * t);
    }

    // Night bloom quad: lies on the window's wall (or faces the camera for lamps), slightly larger
    // than the light so the glow spreads round it. Its size is fixed in metres (it used to widen with
    // distance, which coated whole facades zoomed out and, with the top-down eye artefact, the whole
    // ground). Level of detail: it fades out between `lod.x` and `lod.y` metres, where the lit pane
    // itself (pattern 38) carries the light; up close it fades too, and it is screen-blended.
    static GlowOut bakedGlowQuad(uint vid, float3 centre, float3 normal, float2 half_, float spread, float3 colour,
                                 float reveal, float2 lod, constant BakedUniforms &u) {
        GlowOut o;
        float2 corner = float2((vid & 1) != 0 ? 1.0 : -1.0, (vid & 2) != 0 ? 1.0 : -1.0);
        float3 toEye = u.eye.xyz - centre;
        float dist = max(length(toEye), 1e-3);
        float3 v = toEye / dist;
        float3 axisU, axisV;
        float facing = 1.0;
        if (dot(normal, normal) < 0.01) {
            axisU = cross(v, float3(0, 0, 1));
            axisU = length(axisU) < 1e-4 ? float3(1, 0, 0) : normalize(axisU);
            axisV = cross(axisU, v);
            centre += v * min(spread, dist * 0.5);
        } else {
            axisU = cross(float3(0, 0, 1), normal);
            axisU = length(axisU) < 1e-4 ? float3(1, 0, 0) : normalize(axisU);
            axisV = cross(normal, axisU);
            facing = dot(normal, v);
            centre += normal * 0.06;
        }
        float s = spread;
        float nearFade = mix(0.3, 1.0, smoothstep(10.0, 110.0, dist));
        float farFade = 1.0 - smoothstep(lod.x, lod.y, dist);
        float2 ext = half_ + s;
        float3 world = centre + axisU * corner.x * ext.x + axisV * corner.y * ext.y;
        bool shown = facing > 0.02 && farFade > 0.0;
        o.position = shown ? u.matrix * float4(world, 1.0) : float4(2.0, 2.0, 2.0, 1.0);
        o.q = corner * ext;
        o.half_ = half_;
        o.spread = s;
        o.colour = colour * nearFade * farFade * smoothstep(0.02, 0.35, facing) * reveal;
        return o;
    }

    vertex GlowOut bakedGlowVertex(uint vid [[vertex_id]], uint iid [[instance_id]],
                                   const device BakedGlow *glows [[buffer(0)]],
                                   constant BakedUniforms &u [[buffer(1)]]) {
        BakedGlow g = glows[iid];
        float reveal = bakedReveal(g.p.xy + u.frame.xy - u.fogColour.xy, u.reveal);
        // Lamps and landmark panes: halos to 700 m, gone by 1.3 km.
        return bakedGlowQuad(vid, g.p.xyz, g.n.xyz, float2(g.p.w, g.n.w), g.c.w, g.c.rgb, reveal, float2(700.0, 1300.0), u);
    }

    // One bloom shape per window module (pane centre, size, colour in `shape`), instanced over the
    // tile's own window instances: unlit windows are dropped in the vertex stage.
    vertex GlowOut bakedWindowGlowVertex(uint vid [[vertex_id]], uint iid [[instance_id]],
                                         const device BakedInstance *instances [[buffer(0)]],
                                         constant BakedUniforms &u [[buffer(1)]],
                                         constant float4 *shape [[buffer(2)]]) {
        BakedInstance inst = instances[iid];
        if ((inst.flags & 1) == 0) {
            GlowOut o;
            o.position = float4(2.0, 2.0, 2.0, 1.0);
            o.q = float2(0.0); o.half_ = float2(0.0); o.spread = 1.0; o.colour = float3(0.0);
            return o;
        }
        float sc = float(inst.s[0]), sx = float(inst.s[1]), sy = float(inst.s[2]);
        float c = cos(inst.yaw), s = sin(inst.yaw);
        float tilt = bakedInstanceTilt(inst);
        float ct = cos(tilt), st = sin(tilt);
        float3 lc = bakedTiltX(shape[0].xyz * float3(sx, 1.0, sy), ct, st);
        float3 centre = float3(c * lc.x - s * lc.y, s * lc.x + c * lc.y, lc.z) * sc + float3(inst.p);
        float3 normal = float3(s * ct, -c * ct, -st);
        float2 half_ = shape[1].xy * float2(sx, sy) * sc;
        float h = bakedHashI(float3(inst.p));
        float reveal = bakedReveal(float2(inst.p[0], inst.p[1]) + u.frame.xy - u.fogColour.xy, u.reveal);
        // Ordinary windows: bloom to 380 m, gone by 800 m (beyond that a pane is a pixel or two and
        // the lit glass alone reads as a lit window).
        return bakedGlowQuad(vid, centre, normal, half_, shape[1].z, shape[2].rgb * (0.6 + 0.55 * h), reveal, float2(380.0, 800.0), u);
    }

    fragment float4 bakedGlowFragment(GlowOut in [[stage_in]]) {
        float2 e = max(abs(in.q) - in.half_, float2(0.0));
        float k;
        if (e.x <= 0.0 && e.y <= 0.0) {
            // On the pane: a soft lamp-lit gradient, brightest in the middle.
            float2 r = in.q / max(in.half_, float2(0.05));
            k = 0.85 - 0.3 * saturate(dot(r, r) * 0.5);
        } else {
            float d = length(e) / in.spread;
            k = max(exp(-d * d * 2.2) - 0.03, 0.0) * 0.85;
        }
        return float4(saturate(in.colour * k), 0.0);
    }

    // shellFS bevelNormal (z up): bends the normal toward the neighbouring wall near hard corners and
    // toward the sky near the wall top, so every block reads rounded with no extra triangles.
    static float3 bakedBevel(float3 n, float3 nl, float3 nr, float4 b) {
        const float r = 0.55;
        float wl = 1.0 - smoothstep(0.0, r, b.x);
        float wr = 1.0 - smoothstep(0.0, r, b.y - b.x);
        float wt = 1.0 - smoothstep(0.0, r, b.z);
        float3 m = normalize(mix(n, normalize(n + nl), wl));
        m = normalize(mix(m, normalize(n + nr), wr));
        return normalize(mix(m, normalize(m + float3(0, 0, 1)), wt));
    }

    static float bakedArch(float2 q, float w, float spring, bool pointed) {
        float r = w * 0.5;
        if (q.y > 0.0 && q.y < spring && abs(q.x) < r) return 1.0;
        if (q.y < spring) return 0.0;
        if (!pointed) return step(length(q - float2(0, spring)), r);
        float R = w * 0.85, cx = r - R;
        return step(length(q - float2(cx, spring)), R) * step(length(q - float2(-cx, spring)), R);
    }

    // The skill's pattern shader (metal-renderer.md §15/§16, preview_render.apply_patterns), z up.
    // F is the flat face normal: the pattern's tangent follows the face, not the bevelled or smoothed
    // normal, so mullions and courses stay straight up to a corner instead of bending into it.
    // Pixel-filtered mullion mask (s in mullion spacings): a 9 cm bar with its edges spread over the
    // pixel's footprint, fading to the bar's average coverage once a spacing gets under a few pixels.
    // A hard threshold here turned whole towers into thousands of flickering sparks.
    static float bakedMullion(float s) {
        float w = max(fwidth(s), 1e-4);
        float d = abs(s - round(s));
        float bar = 0.04;
        float m = saturate((bar - d) / w + 0.5);
        return mix(m, bar * 2.0, smoothstep(0.12, 0.4, w));
    }

    // The recipe carries an 8-bit material, not texture UVs. Resolve every roof ID explicitly.
    static int bakedRoofID(float pat) {
        switch (int(pat)) {
        case 51: return 20; case 52: return 32; case 53: return 22;
        case 6: case 7: case 8: case 20: case 22: case 32:
        case 64: case 65: case 66: case 67: case 68: case 69: case 70: case 71: case 73: return int(pat);
        default: return 0;
        }
    }
    static bool bakedSheetID(int id) { return id==6 || id==32 || id==64 || id==65; }
    // Average a periodic strip over a pixel using the integral of its box profile. Keep its
    // actual duty cycle when unresolved. Wrapping the centre first avoids subtracting large floats.
    static float bakedStrip(float phase, float width, float duty) {
        float w = max(width, 0.018), c = fract(phase + duty * 0.5);
        float lo = c - 0.5*w, hi = c + 0.5*w;
        float cover = ((floor(hi)-floor(lo))*duty + min(fract(hi),duty)-min(fract(lo),duty))/w;
        return mix(saturate(cover), duty, smoothstep(0.48, 1.0, w));
    }
    static void bakedRoofPattern(int id, float3 p, float3 F, float3 dx, float3 dy, thread float3 &N, thread float3 &a) {
        // On offset and deck meshes the finish is continuous in plan: a triangulation
        // edge is not a roofing joint. The fine grain fades independently of the lap.
        if (id>=68) {
            float2 w=abs(dx.xy)+abs(dy.xy);
            if (id==68 || id==73) {
                if (max(w.x,w.y)<2.8) {
                    float2 q=p.xy/2.8;
                    float seams=max(bakedStrip(q.x,w.x/2.8,.014),bakedStrip(q.y,w.y/2.8,.014));
                    float tone=bakedSoft(q*.94+float2(2.3,7.2))-.5;
                    a*=1.0-0.075*seams+0.065*tone*(1.0-smoothstep(.3,2.6,max(w.x,w.y)));
                }
                return;
            }
            float row=id==69 ? .48 : id==71 ? .51 : 2.0;
            float bay=id==69 ? .37 : id==71 ? .68 : .62;
            float v=p.y/row,x=p.x/bay;
            float lap=bakedStrip(v,w.y/row,.095);
            float join=bakedStrip(x,w.x/bay,.08);
            if (id!=70) join=mix(join,bakedStrip(x+.5,w.x/bay,.08),bakedStrip(v*.5+.25,w.y/row*.5,.5));
            a*=1.0-0.105*max(lap,join);
            return;
        }
        // F is the authored plane normal, before facing the eye or applying the bevel. T follows
        // the eave, S the pitch. Project position gradients, never derivatives of a wrapped phase.
        float3 T = abs(F.z)>0.999 ? float3(1,0,0) : normalize(float3(-F.y,F.x,0));
        float3 S = normalize(cross(F,T));
        T = cross(S,F);
        float u=dot(p,T), s=dot(p,S);
        float wu=abs(dot(dx,T))+abs(dot(dy,T)), ws=abs(dot(dx,S))+abs(dot(dy,S));
        // Both axes are unresolved here, even at the longest sheet lap. Skip every wave/joint
        // evaluation and return the same mean as the filtered path (not a different far colour).
        if (wu>=2.0 && ws>=2.4) {
            if (id==22 || id==20 || id==67) a *= 1.0-.15*(.10+.90*.075);
            else if (id==32 || id==65) a *= .98+.10*(id==32 ? .09 : .31);
            else if (id==7) a *= 1.0-.12*.16;
            else a *= (id==8 || id==66) ? 1.0-.12*.115 : 1.0-.08*.07;
            return;
        }
        if (id==22 || id==20 || id==67) {
            float bw=id==22 ? 2.0 : (id==20 ? 0.92 : 0.58);
            float bh=id==22 ? 2.0 : (id==20 ? 0.56 : 0.78);
            float x=u/bw, y=s/bh, wx=wu/bw, wy=ws/bh;
            float joint=bakedStrip(x,wx,0.075);
            if (id!=22) joint=mix(joint,bakedStrip(x+0.5,wx,0.075), bakedStrip(y*0.5+0.25,wy*0.5,0.5));
            float lap=bakedStrip(y,wy,0.10);
            a *= 1.0-0.15*(lap+(1.0-lap)*joint);
            N=normalize(N+S*(0.13*(bakedStrip(y-.06,wy,.09)-bakedStrip(y+.06,wy,.09))));
        } else if (id==32 || id==65) {
            float pitch=id==32 ? 0.85 : 0.67;
            float x=u/pitch,w=wu/pitch, duty=id==32 ? .09 : .31;
            float rib=bakedStrip(x,w,duty);
            float shoulders=bakedStrip(x+duty*.5,w,.10)-bakedStrip(x-duty*.5,w,.10);
            a *= 0.98 + 0.10*rib;
            N=normalize(N+T*(0.20*shoulders));
        } else if (id==7) {
            float lip=bakedStrip(s/.55,ws/.55,.16);
            a *= 1.0-.12*lip;
            N=normalize(N+S*(.14*(lip-.16)));
        } else {
            bool tile=(id==8 || id==66);
            float pitch=id==6 ? .45 : id==64 ? .56 : id==66 ? .60 : .75;
            float x=u/pitch, w=wu/pitch;
            // Low-order profile: the pantile has an offset return; folded sheet has a broad pan.
            float phase=6.2831853*fract(x), vis=1.0-smoothstep(.21,.52,w);
            float ridge=cos(phase)*vis, slope=sin(phase)*vis;
            if (id==66 || id==64) {
                float f=1.0-smoothstep(.21,.52,2.0*w), off=id==66 ? 1.15 : 0.0;
                ridge+=.24*cos(2.0*phase+off)*f; slope+=.42*sin(2.0*phase+off)*f;
            }
            float bh=tile ? .86 : 2.4, duty=tile ? .115 : .07;
            float lap=bakedStrip(s/bh,ws/bh,duty);
            a *= (1.0+(tile ? .065 : .045)*ridge)*(1.0-(tile ? .12 : .08)*lap);
            N=normalize(N+T*((tile ? .26 : .21)*slope)+S*(.10*(lap-duty)));
        }
    }

    static void bakedPattern(float pat, float3 p, thread float3 &N, float3 F, float4 bev, thread float3 &a, float mpp = 0.05, bool darWall = false) {
        bool richWall = pat >= 74.0 && pat <= 79.0;
        if (pat < 0.5 || pat == 12.0 || pat == 25.0 || pat == 26.0 || (pat >= 33.0 && pat <= 34.0) || (pat >= 37.0 && !richWall && pat != 41.0 && pat != 42.0 && pat != 43.0 && pat != 44.0 && pat != 45.0 && pat != 63.0 && !(darWall && (pat == 55.0 || pat == 56.0)))) return;
        float3 T = abs(F.z) > 0.999 ? float3(1, 0, 0) : normalize(cross(float3(0, 0, 1), F));
        float u = dot(p, T);
        float v = bev.y > 0.0 ? bev.w : p.z;
        float3 S = cross(F, T);
        float s = dot(p, S);
        int id = int(pat + 0.5);
        switch (id) {
        case 1: case 14: {
            float bh = id == 1 ? 0.8 : 0.9, bw = id == 1 ? 1.7 : 2.0;   // diorama scale
            float row = floor(v / bh), x = u / bw + 0.5 * fmod(row, 2.0);
            float j = min(abs(v / bh - round(v / bh)) * bh, abs(x - round(x)) * bw);
            float k = (1.0 - smoothstep(0.03, 0.09, j)) * (id == 1 ? step(v, 3.6) : 1.0);
            a *= 1.0 - 0.2 * k;
            N = normalize(N + T * (0.25 * k * sign(sin(x * 6.283)))); break; }
        case 2: {
            float g = atan2(N.x, N.y);
            a *= 0.9 + 0.1 * cos(g * 20.0); N = normalize(N + T * 0.3 * sin(g * 20.0)); break; }
        case 3: case 4: {
            float2 q = float2(fmod(fmod(u, 2.6) + 2.6, 2.6) - 1.3, fmod(fmod(v, 4.4) + 4.4, 4.4) - 0.6);
            float inside = bakedArch(q, 1.5, 2.2, id == 3);
            float rim = bakedArch(q, 1.75, 2.2, id == 3) * (1.0 - inside);
            a *= inside > 0.0 ? 0.82 : (rim > 0.0 ? 1.07 : 1.0); break; }
        case 5: {
            float2 q = fract(float2(u, v) / 1.4) - 0.5;
            float d = min(abs(max(abs(q.x), abs(q.y)) - 0.28), abs((abs(q.x) + abs(q.y)) * 0.7071 - 0.28));
            float k = 1.0 - smoothstep(0.015, 0.04, d);
            a = a * (1.0 - 0.22 * k) + float3(0.05, 0.08, 0.1) * k; break; }
        case 63: { // Broad overlapping hand-floated lime coats, without fine pixel grain.
            a *= 0.965 + 0.065 * bakedSoft(float2(u * 0.78 + v * 0.23, v * 1.7)); break; }
        case 56: {
            // 1930s rendered wall: limewash gone thin, rain streaks from each sill line,
            // and patches of the grey render showing through. Pigment only.
            float row = floor(v / 3.2);
            float streak = smoothstep(0.62, 0.9, bakedNoise(float2(u * 1.4, row * 6.0))) * (1.0 - fract(v / 3.2));
            float worn = smoothstep(0.4, 0.78, bakedFbm(float2(u, v) * 0.22));
            float lime = smoothstep(0.72, 0.9, bakedNoise(float2(u * 0.7, v * 0.9)));
            float l = dot(a, float3(0.2126, 0.7152, 0.0722));
            a = mix(a, a * float3(0.9, 0.88, 0.82), worn * 0.45);
            a = mix(a, float3(l * 0.72, l * 0.7, l * 0.66), lime * 0.35);
            a *= 1.0 - 0.16 * streak;
            a *= 0.96 + 0.06 * bakedNoise(float2(u, v) * 2.0);
            break; }
        case 55: {
            // Board-formed concrete. Timber shuttering reads as horizontal boards with a
            // seam between them, a small tone change per board, and the odd tie hole.
            float board = 0.4;
            float row = floor(v / board);
            float fy = fract(v / board);
            float seam = 1.0 - smoothstep(0.01, 0.03, min(fy, 1.0 - fy));
            float tone = 0.93 + 0.09 * bakedHash(float2(floor(u / 2.2), row));
            float grain = 0.97 + 0.04 * bakedNoise(float2(u * 2.4, row));
            float2 cell = fract(float2(u / 1.5, v / (board * 5.0))) - 0.5;
            float tie = 1.0 - smoothstep(0.035, 0.06, length(cell));
            a *= tone * grain;
            a = mix(a, a * float3(0.78, 0.77, 0.74), seam * 0.45);
            a = mix(a, a * 0.62, tie * 0.25);
            N = normalize(N + S * (seam * 0.12));
            break; }
        case 9: {
            // Bare earth: gentle soft relief and low-contrast patches (no square value-noise cells).
            float h0 = bakedSoftFbm(p.xy * 0.12), hx = bakedSoftFbm((p.xy + float2(0.5, 0)) * 0.12), hy = bakedSoftFbm((p.xy + float2(0, 0.5)) * 0.12);
            N = normalize(N + float3((h0 - hx) * 1.6, (h0 - hy) * 1.6, 0.0));
            a *= (0.95 + 0.1 * bakedSoftFbm(p.xy * 0.22)) * (0.97 + 0.06 * bakedSoft(p.xy * 2.3)); break; }
        case 10: {
            // Weathered Dar asphalt at diorama scale. Broad age tone (greyer, sun-bleached spans and
            // darker newer ones), dark machine-laid repair patches with a tar-sealed seam, oil and
            // tyre staining, hairline cracks in older stretches, and a speckle of pale aggregate in
            // dark binder with a fine bump. Each layer fades by the pixel's ground footprint (`mpp`),
            // finest first, to its own mean, so the road never shimmers and keeps its tone far off.
            float2 q = p.xy;
            float age = bakedSoftFbm(q * 0.035 + 11.0);
            // 2026-11-20: no repair patches; they read as dark blotches across the carriageway and
            // their hard rim aliased. One even surface, so road and bridge deck asphalt match.
            float tone = mix(0.96, 1.03, age);
            float rep = 0.0;
            float stain = smoothstep(0.52, 0.8, bakedSoftFbm(q * 0.16 + 7.0)) * (1.0 - rep);
            tone *= 1.0 - 0.1 * stain;
            float cf = bakedSoftFbm(q * 0.32 + 57.0);
            float crackAt = smoothstep(0.58, 0.68, age) * (1.0 - rep);
            float crack = (1.0 - smoothstep(0.0025, 0.007, abs(cf - 0.5))) * crackAt * (1.0 - smoothstep(0.05, 0.14, mpp));
            tone *= 1.0 - 0.3 * crack;
            float fine = 1.0 - smoothstep(0.025, 0.09, mpp);
            float2 g = q / 0.07;
            float hs = bakedHash(floor(g));
            float stone = smoothstep(0.82, 0.92, hs), binder = 1.0 - smoothstep(0.0, 0.18, hs);
            float speck = 1.0 + (0.16 * stone - 0.07 * binder) * (1.0 - 0.5 * rep);
            tone *= mix(1.0 + 0.16 * 0.13 - 0.07 * 0.18, speck, fine);
            tone *= mix(1.0, 0.97 + 0.06 * bakedNoise(q * 1.7), 1.0 - smoothstep(0.15, 0.5, mpp));
            a *= tone;
            float bx = bakedNoise(g * 0.5 + float2(0.5, 0.0)) - bakedNoise(g * 0.5);
            float by = bakedNoise(g * 0.5 + float2(0.0, 0.5)) - bakedNoise(g * 0.5);
            N = normalize(N + float3(bx, by, 0.0) * 0.18 * fine * (1.0 - 0.6 * rep));
            break; }
        case 11: a *= fmod(floor(p.x / 5.0) + floor(p.y / 5.0) + 1000.0, 2.0) > 0.5 ? 1.05 : 0.95; break;
        case 13: {
            float row = floor(v / 0.5), x = u / 1.0 + 0.5 * fmod(row, 2.0);
            float j = min(abs(v / 0.5 - round(v / 0.5)) * 0.5, abs(x - round(x)) * 1.0);
            float k = 1.0 - smoothstep(0.02, 0.05, j);
            a *= (1.0 + 0.14 * k) * (0.9 + 0.2 * bakedHash(float2(round(x), row))); break; }
        case 15: a *= 0.93 + 0.14 * bakedNoise(float2(p.x * 7.0, p.z * 7.0 + p.y * 3.0)); break;
        case 16: a *= 0.86 + 0.18 * bakedNoise(float2(atan2(N.x, N.y) * 6.0, p.z * 0.8)); break;
        case 17: {
            // Pitted coral limestone (2026-11-15, rev 2): triplanar, three fixed world planes blended
            // by the normal. The earlier along-the-face frame was built from the normal's horizontal
            // part, which flips from pixel to pixel on near-flat lips and drew barcode stripes. Lower
            // pit and grain frequencies, faded harder with distance.
            float3 w = pow(abs(N), float3(4.0));
            w /= (w.x + w.y + w.z + 1e-5);
            float3 lx = bakedRockLayer(p.yz);              // always evaluated: fwidth needs uniform flow
            float3 ly = bakedRockLayer(p.xz + 11.7);
            float3 lz = bakedRockLayer(p.xy + 23.1);
            a *= lx.x * w.x + ly.x * w.y + lz.x * w.z;
            float3 bump = w.x * float3(0, lx.y, lx.z) + w.y * float3(ly.y, 0, ly.z) + w.z * float3(lz.y, lz.z, 0);
            N = normalize(N + bump); break; }
        case 18: {
            float row = fract(v / 0.4);
            float k = 1.0 - smoothstep(0.0, 0.1, min(row, 1.0 - row));
            a *= (1.0 - 0.18 * k) * (0.92 + 0.14 * bakedNoise(float2(u * 0.6, floor(v / 0.4) * 3.1)));
            N = normalize(N + float3(0, 0, 1) * 0.25 * (row - 0.5)); break; }
        case 19: {
            float g = atan2(N.x, N.y) / 6.2832 * 20.0;
            float f = fract(g) - 0.5;
            float k = 1.0 - smoothstep(0.0, 0.06, abs(f));
            a *= 1.0 - 0.12 * k;
            N = normalize(N + T * 0.18 * sign(f) * k); break; }
        case 21: a *= 0.95 + 0.07 * bakedFbm2(float2(u, v) * 0.9) + 0.03 * bakedNoise(float2(u, v) * 6.0); break;
        case 23: {
            float row = floor(v / 0.45), x = u / 0.9 + 0.5 * fmod(row, 2.0);
            float j = min(abs(v / 0.45 - round(v / 0.45)) * 0.45, abs(x - round(x)) * 0.9);
            float bf = 1.0 - smoothstep(0.05, 0.16, max(fwidth(v / 0.45), fwidth(x)));
            float k = (1.0 - smoothstep(0.02, 0.05, j)) * bf + 0.07 * (1.0 - bf);
            a *= (1.0 - 0.2 * k) * mix(0.99, 0.88 + 0.22 * bakedHash(float2(round(x), row)), bf); break; }
        case 24: {
            // Mullions only: the floor slab bands are real geometry at the tower's own floor height
            // (a 4 m shader transom beside them read as doubled lines).
            float mm = bakedMullion(u / 1.5);
            a *= 0.9 + 0.25 * saturate(v / 120.0);
            a = mix(a, a * 0.6 + 0.35, mm); break; }
        case 27: {
            // Graded Tanzanian laterite dirt road: broad damp/packed earth patches, subtle dusty
            // shoulder variation, and crisp anti-aliased laterite pebble grain without distant shimmer.
            float macro = bakedFbm2(p.xy * 0.11);
            float track = bakedSoft(p.xy * 0.42 + float2(macro * 1.4, -macro * 0.9));
            float gf = 1.0 - smoothstep(0.08, 0.28, length(fwidth(p.xy)));
            float grit = (bakedNoise(p.xy * 4.5) - 0.5) * 0.11 * gf;
            float3 packed = a * float3(0.92, 0.87, 0.82);
            float3 dusty  = a * float3(1.08, 1.05, 0.99);
            a = mix(packed, dusty, smoothstep(0.28, 0.76, macro * 0.65 + track * 0.35));
            a *= 1.0 + grit;
            N = normalize(N + float3((bakedNoise(p.xy * 3.1) - 0.5), (bakedNoise(p.xy * 3.1 + 7.3) - 0.5), 0.0) * (0.09 * gf));
            break; }
        case 28: {
            float row = floor(p.y / 0.8), x = p.x / 1.2 + 0.5 * fmod(row, 2.0);
            float j = min(abs(p.y / 0.8 - round(p.y / 0.8)) * 0.8, abs(x - round(x)) * 1.2);
            a *= (1.0 - 0.16 * (1.0 - smoothstep(0.02, 0.05, j))) * (0.94 + 0.12 * bakedHash(float2(round(x), row))); break; }
        case 29: {
            float r = sin(p.x * 1.7 + p.y * 0.9 + bakedNoise(p.xy * 0.3) * 4.0);
            N = normalize(N + float3(r * 0.05, r * 0.03, 0));
            a *= 0.96 + 0.06 * bakedNoise(p.xy * 6.0); break; }
        case 30: {
            // Golf play, told apart by the mapped colour (green brightest, then tee, then fairway):
            // fairways in broad soft mowing bands with a faint cross-cut, tees in a tight checker,
            // greens finely striped and smooth; a fine sward grain under all of it. Soft bands (sin),
            // so the stripes never shimmer when far.
            float2 d1 = float2(0.7071, 0.7071), d2 = float2(0.7071, -0.7071);
            float grain = 0.97 + 0.06 * bakedNoise(p.xy * 3.1);
            if (a.g > 0.64) {
                float st = sin(dot(p.xy, d1) * 3.14159265 / 2.4);
                a *= (1.04 + 0.05 * smoothstep(-0.35, 0.35, st)) * (0.99 + 0.02 * bakedNoise(p.xy * 6.0));
            } else if (a.g > 0.57) {
                float c1 = sin(dot(p.xy, d1) * 3.14159265 / 1.6), c2 = sin(dot(p.xy, d2) * 3.14159265 / 1.6);
                a *= (0.98 + 0.06 * smoothstep(-0.3, 0.3, c1 * c2)) * grain;
            } else {
                float st = sin(dot(p.xy, d1) * 3.14159265 / 9.0);
                float xcut = sin(dot(p.xy, d2) * 3.14159265 / 9.0);
                a *= (0.93 + 0.12 * smoothstep(-0.25, 0.25, st)) * (0.985 + 0.03 * smoothstep(-0.25, 0.25, xcut)) * grain;
            }
            break; }
        case 31: a *= 0.97 + 0.04 * sin(p.x * 6.0 + p.y * 2.0); break;
        case 35: a *= sin(v * 7.0) > 0.0 ? 1.0 : 0.88; break;
        case 41: {
            // Terracotta tiles (the Slipway's courtyard paving): 42 cm square clay tiles in a running
            // grid, each its own fired shade (warm orange to dusky rose), pale lime grout, soft wear and
            // a slight cushion on every tile so low sun picks out the grid.
            float2 q = p.xy / 0.8;   // diorama scale (life 0.42 m)
            float2 id = floor(q), f = fract(q) - 0.5;
            float edge = 0.5 - max(abs(f.x), abs(f.y));
            float grout = 1.0 - smoothstep(0.018, 0.045, edge);
            float h = bakedHash(id), h2 = bakedHash(id + float2(17.0, 3.0));
            float3 fired = mix(float3(1.10, 0.96, 0.86), float3(0.84, 0.74, 0.76), h);
            fired *= 0.93 + 0.14 * h2;
            float wear = 0.94 + 0.1 * bakedNoise(p.xy * 2.7) - 0.06 * smoothstep(0.55, 0.8, bakedNoise(p.xy * 0.35 + 9.0));
            a = a * fired * wear;
            a = mix(a, float3(0.52, 0.47, 0.40), grout * 0.75);
            float cushion = 1.0 - smoothstep(0.30, 0.5, max(abs(f.x), abs(f.y)));
            N = normalize(N + float3(f * 0.35 * (1.0 - cushion), 0.0));
            break; }
        case 43: {
            // Weathered render at diorama scale (Kariakoo): sun-faded blotches metres across, rain
            // streaks running down from every floor band and sill (every 3 m), and a grimy plinth
            // band at street level. Pigment variation only: no light or shadow is painted in.
            float blot = bakedFbm(float2(u, v) * 0.18 + float2(p.x, p.y) * 0.01);
            float fadeOut = smoothstep(0.35, 0.75, blot);
            float streak = bakedNoise(float2(u * 1.6, floor(v / 3.0) * 7.3)) * (1.0 - fract(v / 3.0));
            float streaks = smoothstep(0.55, 0.85, streak);
            float plinth = 1.0 - smoothstep(0.6, 1.4, v);
            float l = dot(a, float3(0.2126, 0.7152, 0.0722));
            a = mix(a, float3(l) * 1.02 + 0.05, fadeOut * 0.5);                     // bleached, chalky
            // old age: grime gathers in broad patches, damp darkens under sills, flaking shows grey
            // patches of bare block. Exaggerated so a 60 year old wall reads from street-zoom height.
            float grime = smoothstep(0.45, 0.8, bakedFbm(float2(u, v) * 0.32 + 11.0));
            float flake = smoothstep(0.78, 0.9, bakedNoise(float2(u * 0.9, v * 1.3) + 5.0));
            a = mix(a, a * float3(0.78, 0.76, 0.72), grime * 0.55);
            a = mix(a, float3(0.52, 0.51, 0.49), flake * 0.6);
            a *= 1.0 - 0.26 * streaks - 0.3 * plinth * (0.7 + 0.3 * bakedNoise(float2(u * 2.0, v * 3.0)));
            a *= 0.93 + 0.1 * bakedNoise(float2(u, v) * 2.2);
            break; }
        case 44: {
            // Limestone ashlar (skill pattern 39, remapped: 39 is the Morocco LED strip here).
            float2 uv = float2(u, v);
            float row = floor(uv.y / 0.75);
            float x = uv.x / 1.5 + 0.37 * fmod(row, 3.0);
            float j = min(abs(uv.y / 0.75 - round(uv.y / 0.75)) * 0.75, abs(x - round(x)) * 1.5);
            float k = 1.0 - smoothstep(0.006, 0.028, j);
            float h = bakedHash(float2(floor(x), row));
            float fade = saturate(1.0 - length(fwidth(uv)) * 4.0);
            a *= (0.95 + 0.075 * h) * (0.955 + 0.07 * bakedFbm2(uv * 0.32 + float2(floor(x) * 3.1, row * 1.7)));
            a *= 1.0 - 0.09 * k * fade;
            N = normalize(N + T * (0.18 * k * fade * sign(sin(x * 6.2831853))));
            break; }
        case 45: {
            // Louvre blades (skill pattern 40, remapped: 40 is the Airtel sign here).
            float2 uv = float2(u, v);
            float ph = uv.y * 6.2831853 / 0.32;
            float fade = saturate(1.0 - length(fwidth(uv)) * 3.0);
            float gap = step(-0.35, cos(ph));
            a *= mix(0.93, 0.86 + 0.14 * gap, fade);
            N = normalize(N + S * (0.38 * sin(ph) * fade));
            break; }
        case 42: {
            // Weathered copper (mosque domes, minaret caps, kiosk eaves): verdigris turquoise-green
            // mottled with blue-grey oxide, paler where rain sits on the crown, and long vertical drip
            // streaks keyed on the surface's azimuth (atan2 of the normal) so every dome streaks
            // round its own centre. The vertex colour's luminance only carries
            // the geometry's own occlusion (seams, gore ribs, drum shadow). The baker writes the mean
            // patina colour pre-compensated for the building chroma boost (luminance 0.28 after it),
            // so zoomed out, where patterns are skipped, the dome keeps the same average colour.
            float shade = clamp(dot(a, float3(0.2126, 0.7152, 0.0722)) / 0.28, 0.45, 1.15);
            float az = atan2(N.x, N.y);
            float3 verdigris = float3(0.105, 0.36, 0.29), pale = float3(0.25, 0.52, 0.43);
            float3 slate = float3(0.15, 0.22, 0.26), dark = float3(0.07, 0.14, 0.13);
            float mottle = bakedFbm(p.xy * 0.45 + float2(p.z * 0.35, -p.z * 0.2));
            float3 c = mix(slate, verdigris, smoothstep(0.32, 0.68, mottle + 0.22 * N.z));
            c = mix(c, pale, smoothstep(0.55, 0.95, N.z) * (0.35 + 0.4 * bakedNoise(p.xy * 0.9)));
            float drip = bakedNoise(float2(az * 15.0, p.z * 0.28)) * (0.6 + 0.4 * bakedNoise(float2(az * 41.0, p.z * 1.7)));
            float streak = smoothstep(0.5, 0.78, drip) * (1.0 - smoothstep(0.75, 0.98, N.z));
            c = mix(c, pale * 1.05, streak * 0.55);
            c = mix(c, dark, smoothstep(0.62, 0.85, bakedNoise(float2(az * 9.0 + 3.0, p.z * 0.45))) * 0.3 * (1.0 - N.z));
            a = c * shade;
            break; }
        case 36: {
            float m = max(abs(fract(u / 1.5) - 0.5), abs(fract(v / 0.75) - 0.5));
            // Clean panel grid lines without per-tile tone hash, fading to their mean before they alias.
            float gf = 1.0 - smoothstep(0.06, 0.2, max(fwidth(u / 1.5), fwidth(v / 0.75)));
            float gl = (1.0 - smoothstep(0.0, 0.04, 0.5 - m)) * gf + 0.1 * (1.0 - gf);
            a *= 1.0 - 0.14 * gl; break; }
        case 74: {
            // Architectural vertical fluted concrete with subtle horizontal lift joints every 2.8 m.
            float fu = u / 0.34;
            float ff = 1.0 - smoothstep(0.14, 0.45, fwidth(fu));
            float flute = cos(fu * 6.2831853);
            float lift = 1.0 - smoothstep(0.015, 0.05, abs(v / 2.8 - round(v / 2.8)) * 2.8);
            float lf = 1.0 - smoothstep(0.04, 0.18, fwidth(v / 2.8));
            a *= (0.96 + 0.055 * flute * ff) * (1.0 - 0.11 * lift * lf) * (0.96 + 0.06 * bakedSoft(float2(u, v) * 0.45));
            N = normalize(N + T * (0.24 * sin(fu * 6.2831853) * ff));
            break; }
        case 75: {
            // Swahili coastal coral-ragstone masonry: coursed porous warm stone blocks + pale lime mortar.
            float bh = 0.52, bw = 1.05;
            float row = floor(v / bh);
            float shift = 0.43 * fmod(row, 3.0) + 0.15 * bakedHash(float2(row, 1.7));
            float x = u / bw + shift;
            float j = min(abs(v / bh - round(v / bh)) * bh, abs(x - round(x)) * bw);
            float fade = 1.0 - smoothstep(0.08, 0.28, max(fwidth(v / bh), fwidth(x)));
            float mortar = (1.0 - smoothstep(0.018, 0.052, j)) * fade;
            float stoneTone = 0.91 + 0.16 * bakedHash(float2(round(x), row));
            float pores = 0.96 + 0.08 * bakedSoft(float2(u, v) * 2.4);
            a = mix(a * stoneTone * pores, a * float3(1.06, 1.04, 0.99), mortar * 0.55);
            N = normalize(N + T * (0.19 * mortar * sign(sin(x * 6.2831853))) + S * (0.14 * mortar * sign(sin(v / bh * 6.2831853))));
            break; }
        case 76: {
            // Ventilated tropical concrete breeze-block screen: crisp geometric diamond apertures.
            float2 q = float2(u, v) / 0.44;
            float bf = 1.0 - smoothstep(0.10, 0.34, max(fwidth(q.x), fwidth(q.y)));
            float2 f = fract(q) - 0.5;
            float d = abs(f.x) + abs(f.y);
            float hole = (1.0 - smoothstep(0.22, 0.31, d)) * bf;
            float rib = smoothstep(0.32, 0.46, max(abs(f.x), abs(f.y))) * bf;
            a *= mix(0.95, 1.0 - 0.42 * hole + 0.05 * rib, bf);
            N = normalize(N + T * (0.22 * sign(f.x) * hole) + S * (0.22 * sign(f.y) * hole));
            break; }
        case 77: {
            // Lapped horizontal coastal hardwood siding with bevelled shadow lines and subtle grain.
            float bh = 0.28;
            float row = floor(v / bh);
            float fy = fract(v / bh);
            float bf = 1.0 - smoothstep(0.12, 0.38, fwidth(v / bh));
            float lap = (1.0 - smoothstep(0.0, 0.16, fy)) * bf;
            float grain = 0.95 + 0.09 * bakedSoft(float2(u * 0.45, row * 2.7));
            a *= grain * (1.0 - 0.19 * lap);
            N = normalize(N + S * (0.20 * (fy - 0.5) * bf));
            break; }
        case 78: {
            // Glazed architectural ceramic facade tiles with fine grout and gentle kiln tint variation.
            float2 q = float2(u / 0.48, v / 0.24);
            float tf = 1.0 - smoothstep(0.12, 0.35, max(fwidth(q.x), fwidth(q.y)));
            float2 id = floor(q), f = fract(q) - 0.5;
            float edge = 0.5 - max(abs(f.x), abs(f.y));
            float grout = (1.0 - smoothstep(0.025, 0.07, edge)) * tf;
            float tint = 0.94 + 0.11 * bakedHash(id);
            a = mix(a * mix(1.0, tint, tf), a * 0.84 + float3(0.08), grout * 0.65);
            break; }
        case 79: {
            // Banded architectural limewash stucco: clean horizontal rustication grooves every 0.95 m.
            float bh = 0.95;
            float gf = 1.0 - smoothstep(0.06, 0.22, fwidth(v / bh));
            float groove = (1.0 - smoothstep(0.014, 0.042, abs(v / bh - round(v / bh)) * bh)) * gf;
            float coat = 0.96 + 0.07 * bakedSoft(float2(u * 0.7 + v * 0.2, v * 1.4));
            a *= coat * (1.0 - 0.16 * groove);
            N = normalize(N + S * (0.20 * groove * sign(sin(v / bh * 6.2831853))));
            break; }
        default: break;
        }
    }

    // Surface albedo (linear) shared by the forward pass and the G-buffer: vertex colour with the
    // building chroma boost (deeper, more saturated pigments so colour pops; the skill's palette reads
    // pastel once lit). No light or occlusion is ever baked into it.
    static float3 bakedAlbedo(float3 colour, float building) {
        float3 albedo = bakedLinear(colour);
        if (building > 0.5) {
            float l = dot(albedo, float3(0.2126, 0.7152, 0.0722));
            albedo = max(mix(float3(l), albedo, 2.0), float3(0.0));
            albedo *= mix(1.0, 0.8, smoothstep(0.3, 0.8, l));
            albedo = min(pow(albedo, float3(1.05)), float3(0.92));
        }
        return albedo;
    }

    // Plain-white map style (eye.w 1): building shells, building parts (instances with bits 2-7 61/62,
    // `building` 1) and the land turn plain white. Roads, paint, water, glass, lamps, vegetation,
    // free objects (`building` 0.75), vehicles and landmarks (tile.w 2) keep their colour.
    constant float3 BAKED_PLAIN_WHITE = float3(0.80);
    static bool bakedPlainWhite(BakedOut in, float pattern, float3 albedo, constant BakedUniforms &u) {
        if (u.eye.w < 1.5 || u.tile.w > 1.5 || in.shell < -0.5) return false;
        switch (int(pattern + 0.5)) {
        case 10: case 27: case 12: case 25: case 26: case 24: case 82: case 81: case 33: case 38: case 34: case 37:
        case 11: case 15: case 16: case 30: case 31: case 39: case 40: case 57: case 58: case 59: case 60: case 61: case 62: return false;
        default: break;
        }
        if (in.shell > 0.5 || in.building > 0.9) return true;
        if (in.building > 0.5) return false;
        return !(albedo.g > albedo.r * 1.08 && albedo.g > albedo.b * 1.08);   // grass and parks stay green
    }

    // Applies the decal mask to land: asphalt / dirt albedo and paint; returns the effective pattern.
    constant float3 BAKED_DIRT_ALBEDO = float3(0.411631, 0.258842, 0.128134);
    constant float3 BAKED_ASPHALT_ALBEDO = float3(0.378498, 0.354329, 0.399529);
    static float bakedApplyDecal(float4 d, float pattern, thread float3 &albedo) {
        // Asphalt always wins: wherever the asphalt mask covers, the surface is asphalt, and dirt only
        // shows where there is no asphalt (no dirt haze fading over the tarmac).
        float road = smoothstep(0.35, 0.65, d.r), dirt = smoothstep(0.25, 0.75, d.g) * (1.0 - road);
        float p = pattern;
        float cover = max(road, dirt);
        float3 surf = mix(BAKED_DIRT_ALBEDO, BAKED_ASPHALT_ALBEDO, road);
        albedo = mix(albedo, surf, cover);
        if (cover > 0.5) p = road > 0.5 ? 10.0 : 27.0;
        return p;
    }

    static bool bakedDecalLand(BakedOut in, float rawNormalZ, constant BakedUniforms &u) {
        float p = in.pattern;
        // Every flat ground surface (land, asphalt, dirt) shades from the same mask, so overlapping
        // layers look identical and any depth fight between them is invisible.
        return u.tile.w < 1.5 && fract(u.tile.w) > 0.1 && in.shell < 0.5 && in.building < 0.5
            && (in.ground > 0.5 || p == 10.0 || p == 27.0 || p == 9.0)
            && rawNormalZ > 0.7 && p != 12.0 && p != 25.0 && p != 26.0 && p < 59.5;
    }


    // Sun shadow map lookup: normal-offset position, 4 rotated Poisson taps with hardware 2x2 PCF.
    constant float2 BAKED_POISSON[4] = { float2(-0.613, 0.354), float2(0.471, 0.617), float2(0.592, -0.452), float2(-0.381, -0.711) };
    static float bakedSunShadow(depth2d<float> map, float4x4 m, float3 p, float3 n, float normalBias, float depthBias, float rot) {
        constexpr sampler cmp(coord::normalized, filter::linear, address::clamp_to_edge, compare_func::less_equal);
        float4 c = m * float4(p + n * normalBias, 1.0);
        float3 s = c.xyz / c.w;
        float2 uv = float2(s.x * 0.5 + 0.5, 0.5 - s.y * 0.5);
        if (uv.x <= 0.0 || uv.y <= 0.0 || uv.x >= 1.0 || uv.y >= 1.0 || s.z >= 1.0) return 1.0;
        float texelStep = 1.5 / float(map.get_width());
        float vis = 0.0;
        if (rot == 0.0) {
            for (int i = 0; i < 4; i++) {
                vis += map.sample_compare(cmp, uv + BAKED_POISSON[i] * texelStep, s.z - depthBias);
            }
        } else {
            float cs = cos(rot), sn = sin(rot);
            for (int i = 0; i < 4; i++) {
                float2 d = BAKED_POISSON[i];
                float2 o = float2(cs * d.x - sn * d.y, sn * d.x + cs * d.y) * texelStep;
                vis += map.sample_compare(cmp, uv + o, s.z - depthBias);
            }
        }
        // Fade out towards the map's edge so the shadow region never shows a border.
        float2 e = min(uv, 1.0 - uv);
        float edge = smoothstep(0.0, 0.06, min(e.x, e.y));
        return mix(1.0, vis * 0.25, edge);
    }

    // Material response by pattern (roughness, metalness) for the PBR shading.
    // Runtime grime over any building (geometry and bakes untouched): soot-dark rain streaks from
    // every floor line and the roof edge, damp and splash dirt rising from the base, mottled
    // blotches with a faint algae tint. Roof finishes do not receive wall grime. Strength varies (hashed on
    // a ~14 m cell) so a block reads as many owners and ages. Returns the extra roughness.
    constant float kGrime = 1.0;   // grime strength (0 off)
    static float bakedGrime(float3 p, float3 N, float4 bev, float pat, int roofID, thread float3 &a) {
        if (pat == 24.0 || pat == 82.0 || pat == 81.0 || pat == 33.0 || pat == 34.0 || pat == 38.0 || pat == 42.0 || pat == 57.0 || pat == 58.0 || pat == 59.0) return 0.0;
        if (N.z > 0.55 || pat == 19.0 || (roofID!=0 && (!bakedSheetID(roofID) || abs(N.z)>0.12))) return 0.0;
        float2 cell = floor(p.xy / 14.0);
        // Age is skewed young: most owners keep their walls clean, a few let them go. Only bare
        // concrete, block and already-worn render take the full dirt; tile, metal, cut stone and
        // ornament barely hold any.
        float age = fract(sin(dot(cell, float2(127.1, 311.7))) * 43758.5453);
        age = 0.07 + 0.93 * age * age * age;
        float hold = 0.6;
        if (pat == 23.0 || pat == 43.0 || pat == 46.0 || pat == 47.0 || pat == 48.0 || pat == 55.0 || pat == 56.0 || pat == 75.0 || pat == 76.0) hold = 1.0;
        else if (pat == 32.0 || pat == 36.0 || pat == 45.0 || pat == 49.0 || pat == 52.0 || pat == 54.0 || pat == 78.0) hold = 0.25;
        float k = age * hold;
        k *= (pat == 48.0 || pat == 55.0 || pat == 56.0) ? 0.22 : 0.62; // worn finishes already carry their own marks
        float h = bev.y > 0.0 ? bev.w : p.z;
        float3 T = abs(N.z) > 0.999 ? float3(1, 0, 0) : normalize(cross(float3(0, 0, 1), N));
        float u = dot(p, T);
        float fl = fract(h / 3.2);
        float run = bakedNoise(float2(u * 2.3, floor(h / 3.2) * 5.1)) * bakedNoise(float2(u * 7.0, h * 0.35));
        float streak = smoothstep(0.18, 0.55, run) * (1.0 - fl * 0.8);
        float longRun = smoothstep(0.55, 0.85, bakedNoise(float2(u * 1.1, 3.7))) * (0.55 + 0.45 * bakedNoise(float2(u * 5.0, h * 0.12)));
        float damp = (1.0 - smoothstep(0.0, 1.4 + 1.2 * bakedNoise(float2(u * 0.8, 1.3)), h));
        float blot = smoothstep(0.5, 0.85, bakedFbm2(float2(u, h) * 0.35 + cell));
        float dirt = clamp(0.32 * streak + 0.22 * longRun + 0.38 * damp + 0.2 * blot, 0.0, 0.75) * k;
        float3 soot = a * float3(0.42, 0.40, 0.36);
        float3 algae = a * float3(0.62, 0.68, 0.52);
        a = mix(a, soot, dirt);
        a = mix(a, algae, damp * blot * 0.5 * k);
        a *= 1.0 - (0.04 * k) * (1.0 - bakedNoise(float2(u, h) * 3.1));
        return 0.25 * dirt;
    }

    static float2 bakedMaterial(float pattern) {
        int id = int(pattern + 0.5);
        switch (id) {
        case 33: case 38: case 57: case 58: return float2(0.08, 0.0);   // glass
        case 59: return float2(0.5, 0.7);             // woven steel mesh
        case 32: case 52: return float2(0.65, 0.22);
        case 6: case 64: case 65: return float2(0.72, 0.12);            // corrugated sheet: dull, not chrome
        case 55: return float2(0.94, 0.0);            // board-formed concrete, matte
        case 56: return float2(0.9, 0.0);             // weathered render, matte
        case 42: return float2(0.55, 0.15);           // weathered copper
        case 66: case 67: return float2(0.63, 0.0);
        case 8: case 36: return float2(0.42, 0.0);    // glazed / clay roof tiles
        case 78: return float2(0.36, 0.0);            // architectural glazed ceramic tile
        case 74: return float2(0.88, 0.0);            // fluted concrete
        case 75: return float2(0.92, 0.0);            // coral ragstone
        case 76: return float2(0.86, 0.0);            // concrete breeze screen
        case 77: return float2(0.74, 0.0);            // hardwood siding
        case 79: return float2(0.82, 0.0);            // banded limewash stucco
        case 41: return float2(0.6, 0.0);             // terracotta paving
        case 10: case 27: return float2(0.9, 0.0);    // asphalt, dirt
        default: return float2(0.8, 0.0);
        }
    }

    // Curtain-wall frame mask (pattern 24): 1 on the aluminium mullions and floor transoms, 0 on the glass.
    static float bakedCurtainFrame(float3 p, float3 N, float4 bev) {
        float3 T = abs(N.z) > 0.999 ? float3(1, 0, 0) : normalize(cross(float3(0, 0, 1), N));
        return bakedMullion(dot(p, T) / 1.5);
    }

    // NSSF House glass (pattern 82): the curtain wall with mullions 4.5 m apart and a transom every
    // two floors (6.4 m), so the facade reads as windows rather than tight pinstripes.
    static float bakedWideCurtainFrame(float3 p, float3 N) {
        float3 T = abs(N.z) > 0.999 ? float3(1, 0, 0) : normalize(cross(float3(0, 0, 1), N));
        return max(bakedMullion(dot(p, T) / 4.5), bakedMullion((p.z - 6.5) / 6.4));
    }

    // Box-filtered hairline (s in spacings, `bar` = half width in spacings): exact pixel coverage, so a
    // joint thinner than a pixel fades instead of thickening or sparkling.
    static float bakedHairline(float s, float bar) {
        float w = max(fwidth(s), 1e-4);
        float d = abs(s - round(s));
        float cov = saturate((min(d + 0.5 * w, bar) - max(d - 0.5 * w, -bar)) / w);
        return mix(cov, bar * 2.0, smoothstep(0.25, 0.6, w));
    }

    // Faceted structural-glazing joints (pattern 57): tall narrow panes, 1.2 m apart with a 4 cm dark
    // silicone joint running down each facet's own slope, and fainter stack joints every 3.6 m.
    static float bakedTransCurtainFrame(float3 p, float3 N) {
        float3 T = abs(N.z) > 0.999 ? float3(1, 0, 0) : normalize(cross(float3(0, 0, 1), N));
        float3 S = normalize(cross(N, T));
        return max(bakedHairline(dot(p, T) / 1.2, 0.017), bakedHairline(dot(p, S) / 3.6, 0.0055) * 0.7);
    }

    // Woven metal mesh screen (pattern 59): wire coverage of a 22 cm diorama-scale weave.
    static float bakedMeshWeave(float3 p, float3 N) {
        float3 T = abs(N.z) > 0.999 ? float3(1, 0, 0) : normalize(cross(float3(0, 0, 1), N));
        float3 S = normalize(cross(N, T));
        float a = bakedHairline(dot(p, T) / 0.22, 0.15), b = bakedHairline(dot(p, S) / 0.22, 0.15);
        return 1.0 - (1.0 - a) * (1.0 - b);
    }

    static float bakedIGN(float2 p) { return fract(52.9829189 * fract(dot(p, float2(0.06711056, 0.00583715)))); }

    // Faces turned almost edge-on to the sun (the far slopes of hip roofs at golden hour) read their
    // own surface in the shadow map, and the rotated taps turned that self-shadow into per-pixel
    // speckle. The normal offset grows as the face turns away, and visibility follows a soft
    // terminator on the true face normal, so such a face is evenly shaded instead of noisy.
    static float bakedSlopeBias(float ndl) { return 1.0 + 3.0 * (1.0 - saturate(ndl)); }
    static float bakedTerminator(float ndl) { return smoothstep(0.02, 0.2, ndl); }

    struct BakedGBuffer {
        float4 position [[color(0)]];
        float4 normal [[color(1)]];
        float4 albedo [[color(2)]];
    };

    // Half-resolution G-buffer: eye-relative position (w = distance), normal, linear albedo.
    fragment BakedGBuffer bakedGBufferFragment(BakedOut in [[stage_in]], constant BakedUniforms &u [[buffer(0)]],
                                               texture2d<float> decal [[texture(7)]]) {
        float2 tileXY = in.world.xy + u.frame.xy;
        if (u.reveal.z > 0.5 && bakedReveal(tileXY - u.fogColour.xy, u.reveal) < 0.5) discard_fragment();
        if (in.shell < -0.5 && fract(u.tile.w) > 0.1) {
            constexpr sampler cs(filter::linear, address::clamp_to_edge);
            float2 cuv = float2(in.world.x / u.tile.x * 0.5 + 0.5, 0.5 - in.world.y / u.tile.y * 0.5);
            if (decal.sample(cs, cuv, level(0.0)).r < 0.5) discard_fragment();   // paint stays on the asphalt
        }
        float3 rel = in.world - u.eye.xyz;
        float3 rawN = normalize(in.normal);
        float3 n = dot(rawN, -rel) < 0.0 ? -rawN : rawN;
        float p = in.pattern;
        bool water = p == 26.0 || p == 12.0 || p == 25.0;
        // Water writes its warped surface normal so the screen-space reflections ripple with it.
        float2 waveP = tileXY + (u.shadowColour.y > 0.5 ? u.shadowColour.zw : float2(0.0));
        float waveMpp = zwPixelMetres(waveP) * 2.0;   // half-resolution target; outside branches
        if (water) n = zwWaveNormal(waveP, waveMpp, u.tile.z);
        float3 albedo = water ? float3(0.03, 0.06, 0.07) : bakedAlbedo(in.colour, in.building);
        if (bakedPlainWhite(in, p, albedo, u)) albedo = BAKED_PLAIN_WHITE;
        float2 duv = float2(in.world.x / u.tile.x * 0.5 + 0.5, 0.5 - in.world.y / u.tile.y * 0.5);
        float roadCover = p == 10.0 ? 1.0 : 0.0;
        if (bakedDecalLand(in, rawN.z, u)) {
            constexpr sampler ds(filter::linear, mip_filter::linear, address::clamp_to_edge);
            float4 dk = decal.sample(ds, duv, level(0.0));
            bakedApplyDecal(dk, p, albedo);
            roadCover = max(roadCover, dk.r);
        }
        // Road paint thinner than a pixel: blend toward asphalt by its true pixel coverage (0.22 m
        // stripe), and fade it out completely below about 0.3 px, so markings never shimmer.
        if (in.building > 0.5 && in.ground > 0.5 && n.z > 0.9 && !water && p != 10.0 && p != 61.0 && min(in.colour.r, in.colour.g) > 0.7) {
            float paintMpp = max(length(fwidth(in.world.xy)) * 0.7071, 1e-4);
            float cover = saturate(0.22 / paintMpp);
            cover *= smoothstep(0.2, 0.4, cover);
            albedo = mix(BAKED_ASPHALT_ALBEDO, albedo, cover);
        }
        float relLen = length(rel);
        float emit = 1.0;
        // Night emitters (lit windows, lamp heads) close up: their glow lights nearby walls and ground
        // through the one-bounce resolve (alpha 0 marks an emitter, rgb its radiance).
        if (u.sun.w > 0.5 && relLen < 600.0 && (p == 38.0 || p == 34.0)) {
            albedo = p == 34.0 ? float3(1.0, 0.42, 0.12) * 2.4 : float3(1.0, 0.36, 0.08) * 1.2;
            emit = 0.0;
        }
        BakedGBuffer o;
        o.position = float4(rel, relLen);
        bool wet = u.sun.w > 0.5 && !water && n.z > 0.7 && roadCover > 0.6;   // asphalt only: grass and dirt never mirror
        // Glass panes (alpha 0.25) mirror the buildings around them in the screen-space reflections;
        // curtain-wall mullions and night-lit windows do not.
        bool pane = abs(n.z) < 0.5 && emit > 0.5 && (p == 33.0 || (p == 38.0 && u.sun.w < 0.5)
                    || (p == 24.0 && bakedCurtainFrame(in.world, n, in.bev) < 0.5)
                    || (p == 82.0 && bakedWideCurtainFrame(in.world, n) < 0.5) || p == 81.0);
        o.normal = float4(n * 0.5 + 0.5, water ? 0.5 : (wet ? 0.75 : (pane ? 0.25 : 1.0)));
        o.albedo = float4(albedo, emit);
        return o;
    }

    struct BakedFullOut { float4 position [[position]]; };

    vertex BakedFullOut bakedFullscreenVertex(uint vid [[vertex_id]]) {
        float2 p = float2(vid == 1 ? 3.0 : -1.0, vid == 2 ? 3.0 : -1.0);
        BakedFullOut o; o.position = float4(p, 0.0, 1.0); return o;
    }

    struct BakedResolveUniforms {
        float4x4 viewProj;      // eye-relative -> clip (this frame)
        float4x4 prevViewProj;  // eye-relative (this frame's eye) -> last frame's clip
        float4x4 shadowMatrix;  // eye-relative -> sun shadow clip
        float4 sun;             // xyz towards the sun (moon), w 1 at night
        float4 sunColour;       // rgb, w 1 when the shadow map is valid
        float4 sky;             // rgb, w frame index
        float4 prevEye;         // xyz last frame's eye relative to this frame's eye, w 1 when history is valid
        float4 params;          // xy target size, z normal bias (m), w depth bias
        float4 rt;              // x 1 when the ray-traced light texture is valid (A17 Pro and later), z AO / bounce samples
    };

    struct BakedResolved {
        float4 b [[color(0)]];   // r sun visibility, g ambient occlusion, a distance
        float4 a [[color(1)]];   // rgb one-bounce indirect light
    };

    // Lighting resolve at half resolution: sun visibility from the shadow map, ambient occlusion and
    // one bounce of indirect light from 8 world-space hemisphere samples found in the G-buffer, all
    // accumulated over frames (reprojected, rejected where the surface changed).
    fragment BakedResolved bakedResolveFragment(BakedFullOut in [[stage_in]],
                                                constant BakedResolveUniforms &r [[buffer(0)]],
                                                texture2d<float> gPos [[texture(0)]],
                                                texture2d<float> gNormal [[texture(1)]],
                                                texture2d<float> gAlbedo [[texture(2)]],
                                                depth2d<float> shadowMap [[texture(3)]],
                                                texture2d<float> lamps [[texture(4)]],
                                                texture2d<float> histB [[texture(5)]],
                                                texture2d<float> histA [[texture(6)]],
                                                texture2d<float> rtLight [[texture(7)]]) {
        uint2 px = uint2(in.position.xy);
        float4 P = gPos.read(px);
        BakedResolved o;
        if (P.w <= 0.0) { o.b = float4(1.0, 1.0, 0.0, 0.0); o.a = float4(0.0); return o; }
        float3 N = normalize(gNormal.read(px).xyz * 2.0 - 1.0);
        float noise = bakedIGN(in.position.xy + r.sky.w * 5.588238);
        bool shadowed = r.sunColour.w > 0.5;
        float ndlSun = dot(N, r.sun.xyz);
        float vis = shadowed ? bakedSunShadow(shadowMap, r.shadowMatrix, P.xyz, N, r.params.z * bakedSlopeBias(ndlSun), r.params.w, 0.0) : 1.0;

        float3 T = abs(N.z) < 0.95 ? normalize(cross(float3(0, 0, 1), N)) : float3(1, 0, 0);
        float3 B = cross(N, T);
        float R = clamp(P.w * 0.01, 2.5, 8.0);
        float R2 = R * R;
        bool night = r.sun.w > 0.5;
        float occluded = 0.0;
        float3 gi = float3(0.0);
        float2 size = r.params.xy;
        // 8 samples when still, 4 while the camera moves (the accumulation restarts in motion anyway).
        int samples = r.rt.z > 0.5 ? int(r.rt.z) : 8;
        for (int i = 0; i < samples; i++) {
            float2 h = fract(float2(noise, fract(noise * 7.31)) + float2(0.7548776662, 0.5698402910) * float(i + 1));
            float rr = sqrt(h.x), phi = 6.2831853 * h.y;
            float3 d = T * (rr * cos(phi)) + B * (rr * sin(phi)) + N * sqrt(max(1.0 - h.x, 0.0));
            float t = R * mix(0.15, 1.0, fract(noise * 13.13 + float(i) * 0.618034));
            float3 q = P.xyz + N * 0.08 + d * t;
            float4 c = r.viewProj * float4(q, 1.0);
            if (c.w <= 1e-4) continue;
            float2 uv = float2(c.x / c.w * 0.5 + 0.5, 0.5 - c.y / c.w * 0.5);
            if (uv.x < 0.0 || uv.y < 0.0 || uv.x >= 1.0 || uv.y >= 1.0) continue;
            uint2 sp = uint2(uv * size);
            float4 S = gPos.read(sp);
            if (S.w <= 0.0) continue;
            float behind = length(q) - S.w;
            if (behind < 0.04 || behind > R * 1.5) continue;
            // A grazing camera ray can hit this very same roof plane. Only a sample
            // above the receiver's tangent plane can occlude its outward hemisphere.
            float3 toS = S.xyz - P.xyz;
            float horizon = dot(toS, N);
            if (horizon <= 0.055) continue;
            occluded += smoothstep(0.055, 0.26, horizon);
            // The surface in front of the sample is a small emitter: its albedo times the light on it.
            float3 Ns = normalize(gNormal.read(sp).xyz * 2.0 - 1.0);
            float l2 = max(dot(toS, toS), 1e-4);
            float3 w = toS * rsqrt(l2);
            float sender = saturate(dot(Ns, -w)) * saturate(dot(N, w));
            if (sender <= 1e-4) continue;
            float4 As = gAlbedo.read(sp);
            if (As.a < 0.5) {
                // Emitter (night window or lamp head): its own radiance, not reflected light.
                gi += As.rgb * sender * min(R2 / (l2 + 0.5), 1.5) * 0.7;
                continue;
            }
            float ndlS = saturate(dot(Ns, r.sun.xyz));
            float sunS = (shadowed && ndlS > 0.0) ? bakedSunShadow(shadowMap, r.shadowMatrix, S.xyz, Ns, r.params.z, r.params.w, 0.0) : 1.0;
            float3 lampS = night ? lamps.read(sp).rgb : float3(0.0);
            float3 Es = r.sunColour.rgb * ndlS * sunS + lampS + r.sky.rgb * 0.5;
            gi += As.rgb * Es * sender * min(R2 / (l2 + 0.5), 2.0);
        }
        float ao = 1.0 - occluded / float(samples);
        gi /= float(samples);
        if (r.rt.x > 0.5) {
            // Ray-traced tier: traced sun ray and AO against the real area geometry. The darker of the
            // two keeps what only the raster path sees (trees, street pieces, landmarks).
            float2 t = rtLight.read(px).rg;
            vis = min(vis, t.r);
            ao = min(ao, t.g);
        }
        if (shadowed) vis = min(vis, bakedTerminator(ndlSun));
        float4 nowB = float4(vis, ao, 0.0, P.w);
        float4 nowA = float4(gi, 1.0);
        float alpha = 1.0;
        if (r.prevEye.w > 0.5) {
            float4 pc = r.prevViewProj * float4(P.xyz, 1.0);
            if (pc.w > 1e-4) {
                float2 puv = float2(pc.x / pc.w * 0.5 + 0.5, 0.5 - pc.y / pc.w * 0.5);
                if (puv.x > 0.0 && puv.y > 0.0 && puv.x < 1.0 && puv.y < 1.0) {
                    constexpr sampler nearestS(filter::nearest, address::clamp_to_edge);
                    float4 hb = histB.sample(nearestS, puv);
                    float prevDist = length(P.xyz - r.prevEye.xyz);
                    if (abs(hb.a - prevDist) < 0.04 * prevDist + 0.3) {
                        alpha = 0.2;
                        nowB.rg = mix(hb.rg, nowB.rg, alpha);
                        nowA.rgb = mix(histA.sample(nearestS, puv).rgb, nowA.rgb, alpha);
                    }
                }
            }
        }
        o.b = nowB; o.a = nowA;
        return o;
    }

    // Deferred night lamps: one camera-facing quad per lamp covering its light sphere, additive into
    // a half-resolution light buffer; windowed inverse-square falloff (UE4) with N.L.
    struct BakedLampOut {
        float4 position [[position]];
        float3 centre;
        float radius [[flat]];
        float3 colour [[flat]];
    };

    vertex BakedLampOut bakedLampVertex(uint vid [[vertex_id]], uint iid [[instance_id]],
                                        const device float4 *lights [[buffer(0)]],
                                        constant BakedUniforms &u [[buffer(1)]]) {
        float4 p = lights[iid * 2], c = lights[iid * 2 + 1];
        float2 corner = float2((vid & 1) != 0 ? 1.0 : -1.0, (vid & 2) != 0 ? 1.0 : -1.0);
        float3 toEye = u.eye.xyz - p.xyz;
        float dist = max(length(toEye), 1e-3);
        float3 v = toEye / dist;
        float3 axisU = cross(v, float3(0, 0, 1));
        axisU = length(axisU) < 1e-4 ? float3(1, 0, 0) : normalize(axisU);
        float3 axisV = cross(axisU, v);
        float3 world = p.xyz + v * min(p.w, dist * 0.5) + (axisU * corner.x + axisV * corner.y) * p.w * 1.5;
        BakedLampOut o;
        // Small (window) lights fade out by 450 m and their quads collapse beyond it (fill-rate).
        float fade = p.w < 10.0 ? 1.0 - smoothstep(300.0, 450.0, dist) : 1.0;
        o.position = fade > 0.0 ? u.matrix * float4(world, 1.0) : float4(0.0, 0.0, 2.0, 1.0);
        o.centre = p.xyz - u.eye.xyz;
        o.radius = p.w;
        o.colour = c.rgb * fade;
        return o;
    }

    fragment float4 bakedLampFragment(BakedLampOut in [[stage_in]],
                                      texture2d<float> gPos [[texture(0)]],
                                      texture2d<float> gNormal [[texture(1)]]) {
        uint2 px = uint2(in.position.xy);
        float4 P = gPos.read(px);
        if (P.w <= 0.0) discard_fragment();
        float3 L = in.centre - P.xyz;
        float d2 = dot(L, L);
        float r2 = in.radius * in.radius;
        if (d2 >= r2) discard_fragment();
        float3 N = normalize(gNormal.read(px).xyz * 2.0 - 1.0);
        float x2 = d2 / r2;
        float window = saturate(1.0 - x2 * x2);
        float falloff = window * window / (d2 + 1.0);
        return float4(in.colour * falloff * saturate(dot(N, L * rsqrt(max(d2, 1e-6)))), 0.0);
    }

    // Band-limited 5-scale isotropic ridged 3D rock (exact verify_area.py method — rotated octaves
    // break axis grids, ZERO horizontal strata stripes, ZERO Voronoi grids, zero aliasing at distance)
    static inline float3 zuriRockEval(float2 uv, float wMeso, float wDet, float wFine, float wMicro) {
        float2 u1 = uv * 0.22;
        float n1 = bakedSoft(u1);
        float r1 = 1.0 - abs(n1 * 2.0 - 1.0);

        float r2 = 0.55;
        if (wMeso > 0.005) {
            float2 u2 = float2(0.8 * u1.x - 0.6 * u1.y, 0.6 * u1.x + 0.8 * u1.y) * 2.35 + float2(17.3, -11.7);
            float n2 = bakedSoft(u2);
            r2 = 1.0 - abs(n2 * 2.0 - 1.0);
        }

        float r3 = 0.52;
        if (wDet > 0.005) {
            float2 u3 = float2(0.36 * u1.x - 0.93 * u1.y, 0.93 * u1.x + 0.36 * u1.y) * 5.6 + float2(-31.1, 23.4);
            float n3 = bakedSoft(u3);
            r3 = 1.0 - abs(n3 * 2.0 - 1.0);
        }

        float n4 = 0.5;
        if (wFine > 0.005) {
            float2 u4 = float2(-0.6 * u1.x - 0.8 * u1.y, 0.8 * u1.x - 0.6 * u1.y) * 13.8 + float2(7.1, -5.9);
            n4 = bakedSoft(u4);
        }

        float n5 = 0.5;
        if (wMicro > 0.005) {
            float2 u5 = float2(0.8 * u1.x + 0.6 * u1.y, -0.6 * u1.x + 0.8 * u1.y) * 29.0 + float2(-9.3, 14.2);
            n5 = bakedSoft(u5);
        }

        float h = r1 * 0.42
                + mix(0.55, r2, wMeso) * 0.30
                + mix(0.52, r3, wDet)  * 0.18
                + mix(0.50, n4, wFine) * 0.06
                + mix(0.50, n5, wMicro) * 0.04;

        float minR = min(r1, mix(1.0, r2, wMeso));
        float crack = pow(saturate((0.19 - minR) / 0.19), 1.6);
        return float3(h, crack, n5);
    }

    // Band-limited 5-scale sculpted pillowy 3D turf (exact verify_area.py _turf_height — rotated
    // octaves, crisp mossy cushions, ZERO grass strands)
    static inline float3 zuriTurfEval(float2 uv, float wMeso, float wDet, float wFine, float wMicro) {
        float2 u1 = uv * 0.30;
        float g1 = bakedSoft(u1 + float2(4.1, 9.7));
        float g2 = 0.55;
        if (wMeso > 0.005) {
            float2 u2 = float2(0.8 * u1.x - 0.6 * u1.y, 0.6 * u1.x + 0.8 * u1.y) * 2.3 + float2(-13.2, 21.5);
            g2 = bakedSoft(u2);
        }
        float g3 = 0.50;
        if (wDet > 0.005) {
            float2 u3 = float2(0.36 * u1.x - 0.93 * u1.y, 0.93 * u1.x + 0.36 * u1.y) * 5.6 + float2(27.4, -19.1);
            g3 = bakedSoft(u3);
        }
        float g4 = 0.50;
        if (wFine > 0.005) {
            g4 = bakedSoftHP(uv, 4.0, float2(-6.3, 8.9));
        }
        float g5 = 0.50;
        if (wMicro > 0.005) {
            g5 = bakedSoftHP(uv, 9.0, float2(11.2, -8.4));
        }
        float h = sqrt(saturate(g1)) * 0.44
                + mix(0.70, sqrt(saturate(g2)), wMeso) * 0.32
                + mix(0.50, g3, wDet) * 0.16
                + mix(0.50, g4, wFine) * 0.055
                + mix(0.50, g5, wMicro) * 0.025;
        float tone = g1 * 0.55 + mix(0.55, g2, wMeso) * 0.30 + mix(0.50, g3, wDet) * 0.15;
        return float3(h, tone, g5);
    }

    // Band-limited 5-scale compacted bare earth / laterite soil & coastal coral beach sand.
    // Uses high-precision integer-frequency noise for fine/micro octaves so close-up sand and dirt
    // stay silky-smooth with zero float32 stair-step flecks.
    static inline float3 zuriSoilSandEval(float2 uv, float isSand, float wMeso, float wDet, float wFine, float wMicro) {
        float m1 = bakedSoft(uv * 0.18 + float2(-5.3, 12.4));
        float2 p2 = float2(0.8 * uv.x - 0.6 * uv.y, 0.6 * uv.x + 0.8 * uv.y) * 0.68 + float2(9.1, -14.8);
        float m2 = bakedSoft(p2);

        float m3 = 0.5;
        if (wDet > 0.005) {
            if (isSand > 0.5) {
                // Soft wind-blown coastal sand ripples (~0.6 m wavelength), gently meandering
                float2 uvLocal = uv - floor(uv * (1.0 / 64.0)) * 64.0;
                float phase = (uvLocal.x * 0.72 + uvLocal.y * 0.69) * 9.5 + m1 * 4.2 + m2 * 1.8;
                float ripple = 0.5 + 0.5 * sin(phase);
                m3 = mix(ripple, bakedSoftHP(uv, 2.0, float2(3.2, -7.1)), 0.42);
            } else {
                float n3 = bakedSoftHP(uv, 2.0, float2(11.3, -8.7));
                m3 = 1.0 - abs(n3 * 2.0 - 1.0) * 0.48;
            }
        }

        float pebble = 0.0, m4 = 0.5;
        if (wFine > 0.005) {
            m4 = bakedSoftHP(uv, 5.0, float2(-17.3, 6.4));
            float pv = bakedSoftHP(uv, 8.0, float2(23.1, -15.9));
            pebble = smoothstep(0.76, 0.94, pv) * mix(0.85, 0.25, isSand);
        }

        float g5 = 0.5;
        if (wMicro > 0.005) {
            g5 = bakedSoftHP(uv, 14.0, float2(5.1, -18.4));
        }

        // Keep fine/micro height amplitude gentle so close-up sand reads as fine grains, not pits
        float fineW = mix(0.12, 0.06, isSand);
        float microW = mix(0.04, 0.02, isSand);
        float h = m1 * 0.30
                + mix(0.5, m2, wMeso) * 0.26
                + mix(0.5, m3, wDet)  * 0.24
                + mix(0.5, m4 + pebble * 0.28, wFine) * fineW
                + mix(0.5, g5, wMicro) * microW;
        return float3(h, pebble * wFine, g5);
    }

    // Band-limited multi-scale weathered Dar asphalt (same PBR rigor as terrain & mountains):
    // macro age/sun-bleach drift, subtle worn tire-track sheen, fine crushed-basalt mineral
    // aggregate with smooth micro-normals, and subtle hairline tar-sealed cracks up close.
    static inline float4 zuriAsphaltEval(float2 uv, float wMeso, float wDet, float wFine, float wMicro) {
        float a1 = bakedSoft(uv * 0.045 + float2(11.3, -4.7));
        float a2 = mix(0.5, bakedSoft(uv * 0.22 + float2(-7.1, 15.2)), wMeso);
        float a3 = mix(0.5, bakedSoftHP(uv, 2.0, float2(4.3, -9.8)), wDet);
        float agg = mix(0.5, bakedSoftHP(uv, 7.0, float2(-13.7, 8.2)), wFine);
        float micro = mix(0.5, bakedSoftHP(uv, 16.0, float2(19.4, -11.6)), wMicro);
        float mineral = smoothstep(0.78, 0.95, bakedSoftHP(uv, 12.0, float2(-5.2, 17.9))) * wFine;
        // Hairline sealed crack on older weathered stretches
        float cf = bakedSoft(uv * 0.34 + float2(57.0, 23.0));
        float crack = (1.0 - smoothstep(0.003, 0.011, abs(cf - 0.5))) * smoothstep(0.56, 0.72, a1) * wDet;
        float h = a2 * 0.32 + a3 * 0.28 + agg * 0.24 + micro * 0.16 - crack * 0.18;
        // x: height, y: macro age, z: mineral glint, w: crack
        return float4(h, a1 * 0.65 + a2 * 0.35, mineral, crack);
    }

    fragment float4 bakedFragment(BakedOut in [[stage_in]],
                                  constant BakedUniforms &u [[buffer(0)]],
                                  texture2d<float> lightMap [[texture(0)]],
                                  texture2d<float> coastMap [[texture(1)]],
                                  depth2d<float> shadowMap [[texture(2)]],
                                  texture2d<float> gPosition [[texture(3)]],
                                  texture2d<float> resolvedB [[texture(4)]],
                                  texture2d<float> resolvedA [[texture(5)]],
                                  texture2d<float> lampLight [[texture(6)]],
                                  texture2d<float> decal [[texture(7)]],
                                  texture2d<float> groundColour [[texture(8)]]) {
        bool night = u.sun.w > 0.5;
        float2 tileXY = in.world.xy + u.frame.xy;
        float revealed = 1.0;
        if (kRevealing) {
            revealed = bakedReveal(tileXY - u.fogColour.xy, u.reveal);
            if (revealed < 0.01) discard_fragment();
            if (u.reveal.w > 0.0 && bakedBayer(in.position.xy) >= u.reveal.w) discard_fragment();
        }
        // Landmark light with its own implementation (never the orange window light): the Morocco
        // Square LED strip (39) shows its own colours day and night; the Airtel logo and fixtures (40)
        // emit their own colour at night (hue-preserving clamp, as the landmark shader) and are lit
        // like paint by day.
        if (in.pattern == 39.0 || (in.pattern == 40.0 && night)) {
            float3 c = in.colour * (in.pattern == 39.0 ? 1.0 : 1.45);
            c /= max(1.0, max(c.r, max(c.g, c.b)));
            if (u.sunColour.w < 0.5) c = bakedLinear(c);
            return float4(c, kRevealing ? revealed : 1.0);
        }
        // No light is baked: albedo is the material alone; every bit of light below is worked out now.
        float3 albedo = bakedAlbedo(in.colour, in.building);
        // Road decals: uv and its gradients outside the branch (derivatives need every lane).
        float2 duv = float2(in.world.x / u.tile.x * 0.5 + 0.5, 0.5 - in.world.y / u.tile.y * 0.5);
        float2 dgx = dfdx(duv), dgy = dfdy(duv);
        float pattern = in.pattern;
        if (kClipPaint && in.shell < -0.5 && fract(u.tile.w) > 0.1) {
            // Road paint is cut to the asphalt, so it never spills over the kerb or the pavement.
            constexpr sampler cs(filter::linear, address::clamp_to_edge);
            if (decal.sample(cs, duv, level(0.0)).r < 0.5) discard_fragment();
        }
        float2 cityQ = tileXY + (u.shadowColour.y > 0.5 ? u.shadowColour.zw : float2(0.0));
        float3 rawN = normalize(in.normal);
        bool decalLand = bakedDecalLand(in, rawN.z, u);
        bool land = decalLand && (pattern == 0.0 || pattern == 9.0);
        if (land && fract(u.tile.w) > 0.3) {
            // Ground colour picture: the land's colour from one smooth top-down picture, read through
            // a soft noise warp so edges between grass, earth and plots wander organically instead of
            // following polygon edges or the 3 m land grid.
            // The picture ends at the tile border: the warp fades out over the last 6 m, so it never reads
            // past the edge and both neighbours show the same border colour.
            float edgeDist = min(u.tile.x - abs(in.world.x), u.tile.y - abs(in.world.y));
            float warpW = smoothstep(0.0, 6.0, edgeDist);
            float2 cuv = duv;
            if (warpW > 0.0) {
                float2 warp = ((float2(bakedSoftFbm(cityQ * 0.22), bakedSoftFbm(cityQ * 0.22 + float2(17.3, 5.1))) - 0.5) * 1.35
                             + (float2(bakedSoft(cityQ * 1.1), bakedSoft(cityQ * 1.1 + 9.4)) - 0.5) * 0.25) * warpW;
                cuv += float2(warp.x / u.tile.x * 0.5, -warp.y / u.tile.y * 0.5);
            }
            constexpr sampler gs(filter::linear, mip_filter::linear, address::clamp_to_edge);
            float4 gc = groundColour.sample(gs, cuv, gradient2d(dgx, dgy));
            if (gc.a > 0.3) albedo = bakedAlbedo(gc.rgb / gc.a, 0.0);
        }
        bool plainWhite = bakedPlainWhite(in, pattern, albedo, u);
        bool whitePart = plainWhite && (in.shell > 0.5 || in.building > 0.5);
        if (plainWhite && !whitePart) albedo = BAKED_PLAIN_WHITE;   // land: roads mix in over it below
        if (decalLand) {
            constexpr sampler ds(filter::linear, mip_filter::linear, address::clamp_to_edge, max_anisotropy(4));
            pattern = bakedApplyDecal(decal.sample(ds, duv, gradient2d(dgx, dgy)), pattern, albedo);
        }
        if (plainWhite && !whitePart && pattern == in.pattern) pattern = 0.0;   // plain land, no grain
        // Pixel footprint in metres. The bevel and non-roof patterns have a detail cutoff;
        // roofs keep their independently filtered along-eave and along-pitch response.
        float3 roofDx=dfdx(in.world), roofDy=dfdy(in.world);
        float footprint=length(abs(roofDx)+abs(roofDy));
        int roofID=bakedRoofID(pattern);
        bool detailed = footprint < 0.8;
        float waterMpp = zwPixelMetres(tileXY);   // outside the branches: derivatives need every lane
        float3 n = rawN;
        float3 toEye = u.eye.xyz - in.world;
        float eyeDist = length(toEye);
        float3 view = toEye / max(eyeDist, 1e-6);
        bool backFace = dot(n, view) < 0.0;
        if (backFace) n = -n;
        float3 geometric = n;
        float3 authoredN=backFace ? -n : n;
        // Flat face normal from screen derivatives (reusing roofDx/roofDy).
        float3 faceN = cross(roofDx, roofDy);
        faceN = length_squared(faceN) > 1e-12 ? normalize(faceN) : n;
        if (dot(faceN, n) < 0.0) faceN = -faceN;
        if (detailed) {
            // The 0.55 m corner bevel fades to the plain normal once it spans under ~1.5 pixels, so roof
            // and wall edges do not flicker far off (2026-11-17).
            if (abs(in.shell - 2.0) < 0.25 || in.shell > 3.5) {
                float3 bent = bakedBevel(n, normalize(in.nl), normalize(in.nr), in.bev);
                n = normalize(mix(bent, n, smoothstep(0.12, 0.4, footprint)));
            }
        }
        if (roofID!=0) {
            bakedRoofPattern(roofID,in.world,authoredN,roofDx,roofDy,n,albedo);
        } else if (detailed) {
            // Ground patterns run in the city-wide frame (tile centre added), so they continue across
            // tile borders; far test areas (Paris) wrap their offset to keep float precision. Building
            // patterns stay in the tile's own frame: a building never spans two tiles, and sin() of a
            // 15 km city coordinate lost enough precision to make roof ribs noisy and sparkle.
            float2 patOff = u.shadowColour.y > 0.5 ? u.shadowColour.zw : float2(0.0);
            if (max(abs(patOff.x), abs(patOff.y)) > 60000.0) patOff = fmod(patOff, 4096.0);
            if (in.shell > 0.5 || in.building > 0.5) patOff = float2(0.0);
            bool zuriPbrTerrainPat = !plainWhite && u.shadowColour.y > 0.5 && in.shell < 0.5 && in.building < 0.5
                                  && (pattern == 17.0 || pattern == 27.0);
            if (!zuriPbrTerrainPat) {
                bakedPattern(pattern, in.world + float3(patOff, 0.0), n, faceN, in.bev, albedo, footprint * 0.7071, in.shell > 2.5);
            }
            if (!whitePart && in.shell > 2.5 && abs(faceN.z) < 0.25 && pattern != 24.0 && pattern != 82.0 && pattern != 57.0 && pattern != 81.0) {
                // Painted reveals on the wall itself, with matching courses on both returns.
                // Only actual changes of direction receive a pier, never a triangulation edge.
                float nearLeft = step(in.bev.x, in.bev.y * 0.5);
                float dist = min(in.bev.x, in.bev.y-in.bev.x);
                float3 neighbour = mix(in.nr, in.nl, nearLeft);
                float turn = 1.0 - smoothstep(0.72, 0.985, dot(neighbour,faceN));
                float course = fract(in.bev.w / 0.55);
                float width = min(in.bev.y * 0.24, mix(0.26,0.48,fmod(floor(in.bev.w / 0.55),2.0)));
                float aa = max(0.03, footprint*0.6);
                float edge = (1.0-smoothstep(width-aa,width+aa,dist))*turn;
                float fade = 1.0-smoothstep(0.14,0.48,footprint);
                float coat = bakedSoft(float2(in.bev.x*.68,in.bev.w*1.1));
                albedo *= 1.0+fade*(0.09*(coat-.5)+edge*(0.13-0.24*(1.0-smoothstep(.025,.14,min(course,1.0-course)))));
            }
        }
        // Natural ground & coastal cliffs in the Zuri engine: unified band-limited multi-scale 3D
        // triplanar PBR (coral limestone / volcanic basalt crags, sculpted earthy olive-moss 3D turf,
        // crisp scalloped turf-over-rock overhang, compacted laterite earth, coastal sand & moving swash).
        float shoreWet = 0.0, sheet = 0.0, sheetFoam = 0.0;
        float terrainRough = -1.0;
        float2 shoreP = tileXY + u.shadowColour.zw;
        bool isBuildingFrag = in.shell > 0.5 || in.building > 0.5;
        bool cliffRock = !isBuildingFrag && pattern == 17.0;
        bool naturalTerrain = ((land && pattern == in.pattern) || cliffRock) && !plainWhite && u.shadowColour.y > 0.5;
        if (naturalTerrain) {
            constexpr sampler ls(filter::linear, address::clamp_to_edge);
            float2 luv = float2(shoreP.x * u.fogColour.z + u.skyColour.w, shoreP.y * u.fogColour.w + u.bounceColour.w);
            float landD = max(coastMap.sample(ls, saturate(luv), level(0.0)).r - 0.5, 0.0) * 4176.0;
            float nearSea = 1.0 - smoothstep(40.0, 90.0, landD);
            float z = in.world.z;
            float mpp = max(waterMpp, footprint * 0.7071);
            float pbrFade = 1.0 - smoothstep(3.0, 14.0, mpp);

            if (pbrFade > 0.005) {
                float wMeso  = 1.0 - smoothstep(0.55, 2.40, mpp);
                float wDet   = 1.0 - smoothstep(0.16, 0.62, mpp);
                float wFine  = 1.0 - smoothstep(0.045, 0.17, mpp);
                float wMicro = 1.0 - smoothstep(0.014, 0.055, mpp);
                float eps = clamp(mpp * 1.15, 0.022, 0.36);

                float3 aw = pow(abs(geometric), float3(4.0));
                aw /= max(aw.x + aw.y + aw.z, 1e-5);

                float greenRatio = albedo.g / max(albedo.r, 1e-4);
                float grassSignal = smoothstep(1.04, 1.36, greenRatio) * smoothstep(0.018, 0.065, albedo.g);
                float steep = smoothstep(0.84, 0.56, geometric.z);
                float rockShare = cliffRock ? 1.0 : smoothstep(0.20, 0.72, steep);
                float gentleSlope = smoothstep(0.72, 0.90, geometric.z);
                float sandShare = cliffRock ? 0.0 : (1.0 - smoothstep(0.35, 1.15, z)) * nearSea * gentleSlope * (1.0 - grassSignal * 0.6);

                // 1) Sculpted 3D Triplanar Rock (weathered coral-limestone on coast, volcanic basalt inland)
                float hRock = 0.5, rCrack = 0.0, rGrain = 0.5;
                float3 rockBump = float3(0.0);
                float3 rockAlb = albedo;
                if (rockShare > 0.01 || cliffRock) {
                    float3 rSum = float3(0.0);
                    if (aw.x > 0.02) {
                        float3 c = zuriRockEval(float2(shoreP.y, z), wMeso, wDet, wFine, wMicro);
                        float hu = zuriRockEval(float2(shoreP.y + eps, z), wMeso, wDet, wFine, wMicro).x;
                        float hv = zuriRockEval(float2(shoreP.y, z + eps), wMeso, wDet, wFine, wMicro).x;
                        rSum += c * aw.x;
                        rockBump.y += aw.x * (hu - c.x) / eps;
                        rockBump.z += aw.x * (hv - c.x) / eps;
                    }
                    if (aw.y > 0.02) {
                        float3 c = zuriRockEval(float2(shoreP.x + 11.7, z), wMeso, wDet, wFine, wMicro);
                        float hu = zuriRockEval(float2(shoreP.x + 11.7 + eps, z), wMeso, wDet, wFine, wMicro).x;
                        float hv = zuriRockEval(float2(shoreP.x + 11.7, z + eps), wMeso, wDet, wFine, wMicro).x;
                        rSum += c * aw.y;
                        rockBump.x += aw.y * (hu - c.x) / eps;
                        rockBump.z += aw.y * (hv - c.x) / eps;
                    }
                    if (aw.z > 0.02) {
                        float3 c = zuriRockEval(shoreP + float2(23.1, -13.7), wMeso, wDet, wFine, wMicro);
                        float hu = zuriRockEval(shoreP + float2(23.1 + eps, -13.7), wMeso, wDet, wFine, wMicro).x;
                        float hv = zuriRockEval(shoreP + float2(23.1, -13.7 + eps), wMeso, wDet, wFine, wMicro).x;
                        rSum += c * aw.z;
                        rockBump.x += aw.z * (hu - c.x) / eps;
                        rockBump.y += aw.z * (hv - c.x) / eps;
                    }
                    hRock = rSum.x; rCrack = rSum.y; rGrain = rSum.z;

                    float coastalRock = max(nearSea, cliffRock ? 1.0 : 0.0);
                    float3 rDark = mix(float3(0.0331, 0.0331, 0.0369), float3(0.0953, 0.0685, 0.0437), coastalRock);
                    float3 rMid  = mix(float3(0.1195, 0.1070, 0.0953), float3(0.2961, 0.2346, 0.1559), coastalRock);
                    float3 rHi   = mix(float3(0.2747, 0.2423, 0.2051), float3(0.5711, 0.4793, 0.3419), coastalRock);
                    rockAlb = mix(rDark, rMid, hRock);
                    rockAlb = mix(rockAlb, rHi, saturate((hRock - 0.64) * 2.8) * 0.58);
                    float tideBand = (1.0 - smoothstep(0.10, 1.25, z)) * coastalRock;
                    rockAlb = mix(rockAlb, rockAlb * float3(0.58, 0.58, 0.48), tideBand * 0.48);
                    float rockCrevAO = clamp(0.60 + 0.40 * hRock - 0.44 * rCrack, 0.24, 1.0);
                    float rockMicroAmb = clamp(0.97 - dot(rockBump, u.sun.xyz) * 0.14, 0.80, 1.18);
                    rockAlb *= (0.88 + 0.24 * rGrain) * rockCrevAO * rockMicroAmb;
                }

                // 2) Compacted Laterite Earth OR Coastal Coral Sand
                float hSoil = 0.5, sPebble = 0.0, sGrain = 0.5;
                float3 soilBump = float3(0.0);
                float3 soilAlb = albedo;
                if (rockShare < 0.99 && !cliffRock) {
                    float isSandF = sandShare > 0.5 ? 1.0 : 0.0;
                    float3 s0 = zuriSoilSandEval(shoreP, isSandF, wMeso, wDet, wFine, wMicro);
                    float su = zuriSoilSandEval(shoreP + float2(eps, 0.0), isSandF, wMeso, wDet, wFine, wMicro).x;
                    float sv = zuriSoilSandEval(shoreP + float2(0.0, eps), isSandF, wMeso, wDet, wFine, wMicro).x;
                    hSoil = s0.x; sPebble = s0.y; sGrain = s0.z;
                    soilBump = float3((su - hSoil) / eps, (sv - hSoil) / eps, 0.0);

                    float3 earthBase = grassSignal > 0.35 ? float3(0.245, 0.175, 0.105) : albedo;
                    float3 earthDark = earthBase * float3(0.72, 0.67, 0.62);
                    float3 earthHi   = earthBase * float3(1.16, 1.13, 1.06);
                    float3 earthCol  = mix(earthDark, earthHi, smoothstep(0.22, 0.78, hSoil));
                    earthCol = mix(earthCol, earthHi * 1.12, sPebble * 0.55) * (0.92 + 0.16 * sGrain);

                    float3 sandCol = mix(float3(0.50, 0.43, 0.31), float3(0.74, 0.66, 0.49), smoothstep(0.18, 0.82, hSoil));
                    sandCol = mix(sandCol, float3(0.84, 0.78, 0.65), sPebble * 0.30) * (0.965 + 0.07 * sGrain);
                    soilAlb = mix(earthCol, sandCol, sandShare);
                }

                // 3) Sculpted Pillowy 3D Turf (earthy olive-moss palette + mid-cliff turf ledges)
                float ledgePatch = smoothstep(0.34, 0.66, bakedSoft(shoreP * 0.11 + float2(2.3, -5.1)));
                float cliffTopTurf = smoothstep(0.42, 0.76, geometric.z) * 0.94 * smoothstep(1.4, 2.8, z);
                float cliffLedgeTurf = smoothstep(0.24, 0.50, geometric.z) * ledgePatch * 0.68 * smoothstep(1.2, 2.2, z);
                float vegMask = cliffRock
                    ? max(cliffTopTurf, cliffLedgeTurf)
                    : grassSignal * smoothstep(0.56, 0.84, geometric.z);

                float hTurf = 0.5;
                float3 turfBump = float3(0.0);
                float3 turfAlb = albedo;
                if (vegMask > 0.04) {
                    float3 t0 = zuriTurfEval(shoreP, wMeso, wDet, wFine, wMicro);
                    float tu = zuriTurfEval(shoreP + float2(eps, 0.0), wMeso, wDet, wFine, wMicro).x;
                    float tv = zuriTurfEval(shoreP + float2(0.0, eps), wMeso, wDet, wFine, wMicro).x;
                    hTurf = t0.x;
                    float tTone = t0.y, tMicro = t0.z;
                    turfBump = float3((tu - hTurf) / eps, (tv - hTurf) / eps, 0.0);

                    float3 gShadow = float3(0.0116, 0.0369, 0.0086);
                    float3 gMid    = float3(0.0467, 0.1274, 0.0194);
                    float3 gCrown  = float3(0.1620, 0.2747, 0.0369);
                    turfAlb = mix(gShadow, gMid, hTurf);
                    turfAlb = mix(turfAlb, gCrown, saturate((hTurf - 0.58) * 2.6) * 0.65);
                    float tileLuma = clamp(dot(albedo, float3(0.2126, 0.7152, 0.0722)), 0.04, 0.55);
                    float lawnMod = mix(0.86, 1.18, smoothstep(0.08, 0.38, tileLuma));
                    float turfAO = clamp(0.48 + 0.56 * hTurf, 0.34, 1.0);
                    float turfMicroAmb = clamp(0.98 - dot(turfBump, u.sun.xyz) * 0.16, 0.82, 1.16);
                    turfAlb *= turfAO * turfMicroAmb * lawnMod * (0.90 + 0.20 * tTone) * (0.92 + 0.16 * tMicro);
                }

                // 4) Combine under-layer + crisp scalloped 3D turf-over-rock overhang
                float underH = mix(hSoil, hRock, rockShare);
                float3 underAlb = mix(soilAlb, rockAlb, rockShare);
                float3 underBump = mix(soilBump * mix(0.32, 0.22, sandShare), rockBump * 0.36, rockShare);
                float underRough = mix(mix(0.90, 0.84, sandShare), mix(0.76, 0.96, rCrack), rockShare);

                float edgeField = vegMask + (hTurf - underH) * 0.34;
                float edgeAA = clamp(0.032 + mpp * 0.035, 0.032, 0.10);
                float mTurf = smoothstep(0.46 - edgeAA, 0.46 + edgeAA, edgeField);
                float rimHL = smoothstep(0.46, 0.55, edgeField) * (1.0 - smoothstep(0.55, 0.65, edgeField));
                float lipBevel = saturate(mTurf * (1.0 - mTurf) * 4.0);
                float underShadow = smoothstep(0.24, 0.46, edgeField) * (1.0 - mTurf);

                float cliffEdgeStr = mix(0.55, 1.0, rockShare);
                float3 soilLip = float3(0.0116, 0.0086, 0.0048);
                float3 underShaded = underAlb * (1.0 - (0.28 + 0.28 * cliffEdgeStr) * underShadow);
                float3 turfShaded  = turfAlb * (1.0 + (0.16 + 0.14 * cliffEdgeStr) * rimHL);

                float3 pbrAlb = mix(underShaded, turfShaded, mTurf);
                pbrAlb = mix(pbrAlb, soilLip, lipBevel * (0.42 + 0.28 * cliffEdgeStr));

                float3 edgeGrad = turfBump - underBump;
                float3 finalBump = mix(underBump, turfBump * 0.42, mTurf) + edgeGrad * (lipBevel * 0.40);
                float3 tangBump = finalBump - geometric * dot(finalBump, geometric);
                float bumpLen = length(tangBump);
                if (bumpLen > 1.15) tangBump *= 1.15 / bumpLen;
                n = normalize(n - tangBump * pbrFade);

                float turfRough = mix(0.76, 0.90, 1.0 - hTurf);
                terrainRough = mix(0.84, mix(underRough, turfRough, mTurf), pbrFade);
                albedo = mix(albedo, pbrAlb, pbrFade);
            }

            // Animated coastal swash on gentle beaches only (never on vertical coral cliffs)
            if (!cliffRock && nearSea > 0.0 && z < 0.9 && geometric.z > 0.72) {
                float surfVis = 1.0 - smoothstep(1.5, 5.0, waterMpp);
                if (surfVis > 0.0) {
                    float t = u.tile.z;
                    float along = zwNoise(shoreP * 0.015) * 0.7 + zwNoise(shoreP * 0.06) * 0.15;
                    float ph = fract(t / 8.0 + along);
                    float s = ph < 0.28 ? smoothstep(0.0, 0.28, ph) : 1.0 - smoothstep(0.28, 1.0, ph);
                    float reach = -0.02 + 0.36 * s * (0.7 + 0.3 * zwNoise(shoreP * 0.11 + 3.1));
                    float edge = reach + (zwNoise(shoreP * 0.7 + float2(t * 0.1, 0.0)) - 0.5) * 0.03;
                    sheet = (1.0 - smoothstep(edge - 0.03, edge, z)) * nearSea * surfVis;
                    float lace = smoothstep(0.35, 0.7, zwNoise(shoreP * 0.9 + zwNoise(shoreP * 0.23) * 3.0));
                    float ef = (z - edge) / 0.014;
                    sheetFoam = exp(-ef * ef) * (0.5 + 0.5 * lace) * s * nearSea * surfVis;
                    shoreWet = (1.0 - smoothstep(0.32, 0.42, z)) * nearSea * surfVis;
                }
            }
            albedo *= 1.0 - 0.4 * shoreWet;
        } else if (!isBuildingFrag && !plainWhite && u.shadowColour.y > 0.5 && pattern == 10.0) {
            // Band-limited realistic weathered Dar asphalt with mineral aggregate, subtle worn
            // tire-track sheen, hairline tar-sealed cracks and smooth close-up PBR micro-normals.
            float mpp = max(waterMpp, footprint * 0.7071);
            float wMeso  = 1.0 - smoothstep(0.60, 2.60, mpp);
            float wDet   = 1.0 - smoothstep(0.18, 0.68, mpp);
            float wFine  = 1.0 - smoothstep(0.050, 0.19, mpp);
            float wMicro = 1.0 - smoothstep(0.016, 0.065, mpp);
            float eps = clamp(mpp * 0.85, 0.012, 0.26);
            float4 a0 = zuriAsphaltEval(shoreP, wMeso, wDet, wFine, wMicro);
            float au = zuriAsphaltEval(shoreP + float2(eps, 0.0), wMeso, wDet, wFine, wMicro).x;
            float av = zuriAsphaltEval(shoreP + float2(0.0, eps), wMeso, wDet, wFine, wMicro).x;
            // Macro sun-bleached warm grey vs darker fresh bitumen + subtle mineral quartz flecks
            float3 darkBitumen = albedo * float3(0.84, 0.83, 0.85);
            float3 wornGrey    = albedo * float3(1.10, 1.08, 1.05);
            albedo = mix(darkBitumen, wornGrey, smoothstep(0.25, 0.78, a0.y));
            albedo = mix(albedo, albedo * float3(1.24, 1.22, 1.18), a0.z * 0.42);
            albedo *= 1.0 - 0.28 * a0.w; // hairline tar-sealed crack
            float3 ab = float3((au - a0.x) / eps, (av - a0.x) / eps, 0.0);
            float abLen = length(ab);
            if (abLen > 0.85) ab *= 0.85 / abLen;
            n = normalize(n - ab * 0.22);
            // Worn tracks slightly smoother (0.72), coarse aggregate rougher (0.90)
            terrainRough = mix(0.72, 0.90, smoothstep(0.30, 0.75, a0.x));
        } else if (!isBuildingFrag && !plainWhite && u.shadowColour.y > 0.5 && pattern == 27.0) {
            // Band-limited compacted Tanzanian laterite dirt road with smooth PBR micro-normals
            float mpp = max(waterMpp, footprint * 0.7071);
            float wMeso  = 1.0 - smoothstep(0.55, 2.40, mpp);
            float wDet   = 1.0 - smoothstep(0.16, 0.62, mpp);
            float wFine  = 1.0 - smoothstep(0.045, 0.17, mpp);
            float wMicro = 1.0 - smoothstep(0.014, 0.055, mpp);
            float eps = clamp(mpp * 0.85, 0.012, 0.26);
            float3 d0 = zuriSoilSandEval(shoreP, 0.0, wMeso, wDet, wFine, wMicro);
            float du = zuriSoilSandEval(shoreP + float2(eps, 0.0), 0.0, wMeso, wDet, wFine, wMicro).x;
            float dv = zuriSoilSandEval(shoreP + float2(0.0, eps), 0.0, wMeso, wDet, wFine, wMicro).x;
            float3 packed = albedo * float3(0.84, 0.78, 0.72);
            float3 dusty  = albedo * float3(1.13, 1.09, 1.02);
            albedo = mix(packed, dusty, smoothstep(0.25, 0.78, d0.x));
            albedo = mix(albedo, dusty * 1.10, d0.y * 0.42) * (0.96 + 0.08 * d0.z);
            float3 db = float3((du - d0.x) / eps, (dv - d0.x) / eps, 0.0);
            float dbLen = length(db);
            if (dbLen > 0.85) db *= 0.85 / dbLen;
            n = normalize(n - db * 0.24);
            terrainRough = mix(0.84, 0.96, smoothstep(0.30, 0.78, d0.x));
        }
        float grimeRough = 0.0;
        if (detailed && !whitePart && kGrime > 0.0 && (in.shell > 0.5 || in.building > 0.5)) {
            float3 clean = albedo;
            grimeRough = bakedGrime(in.world, geometric, in.bev, pattern, roofID, albedo) * kGrime;
            albedo = mix(clean, albedo, kGrime);
        }
        // White buildings keep their surface relief (arches, ribs, joints) but none of its colour.
        if (whitePart) { albedo = BAKED_PLAIN_WHITE; pattern = 0.0; }

        // Runtime light: joint-bilateral upsample of the half-resolution lighting (4 nearest texels,
        // weighted by how close their surface distance is to this pixel's); where none match (thin
        // parts, landmarks' edges, a first frame) the shadow map is read directly.
        // Opaque pitched roof skins use deterministic shadow filtering and sky fill (skipping
        // resolvedB/resolvedA reads completely; during daytime the entire upsample is skipped).
        bool pitchedRoof = in.shell > 0.5 && geometric.z > 0.45 && geometric.z < 0.999;
        bool roofDirect = pitchedRoof && u.lighting.y > 0.5;
        float sunVis = 1.0, ao = 1.0;
        float3 gi = float3(0.0), lampE = float3(0.0);
        bool upsampled = false;
        if (u.lighting.x > 0.5 && (!roofDirect || night)) {
            float myD = eyeDist;
            int2 size = int2(gPosition.get_width(), gPosition.get_height());
            float2 hp = in.position.xy * 0.5 - 0.5;
            int2 base = int2(floor(hp));
            float2 f = hp - floor(hp);
            float tol = 0.02 * myD + 0.15;
            float wsum = 0.0;
            float2 accB = float2(0.0);
            float3 accA = float3(0.0), accL = float3(0.0);
            for (int j = 0; j < 4; j++) {
                int2 o = int2(j & 1, j >> 1);
                uint2 c = uint2(clamp(base + o, int2(0), size - 1));
                float g = gPosition.read(c).w;
                float dw = g > 0.0 ? saturate(1.0 - abs(g - myD) / tol) : 0.0;
                if (dw <= 0.0) continue;
                float bw = (o.x == 1 ? f.x : 1.0 - f.x) * (o.y == 1 ? f.y : 1.0 - f.y) + 0.02;
                float w = bw * dw * dw;
                if (!roofDirect) {
                    accB += resolvedB.read(c).rg * w;
                    accA += resolvedA.read(c).rgb * w;
                }
                if (night) accL += lampLight.read(c).rgb * w;
                wsum += w;
            }
            if (wsum > 0.02) {
                upsampled = true;
                float invW = 1.0 / wsum;
                if (!roofDirect) {
                    sunVis = accB.x * invW; ao = accB.y * invW;
                    gi = accA * invW;
                    gi = 1.2 * (1.0 - exp(-gi / 1.2));
                }
                if (night) {
                    lampE = accL * invW;
                    // Soft shoulder: many overlapping lights saturate gently (~2.2) instead of burning white.
                    lampE = 2.2 * (1.0 - exp(-lampE / 2.2));
                }
            }
        }
        if (pitchedRoof) {
            ao = 1.0; gi = float3(0.0);
        }
        if ((roofDirect || !upsampled) && u.lighting.y > 0.5) {
            float ndlG = dot(geometric, u.sun.xyz);
            sunVis = bakedSunShadow(shadowMap, u.shadowMatrix, in.world, geometric, u.lighting.z * bakedSlopeBias(ndlG), u.lighting.w,
                                    0.0);
            sunVis = min(sunVis, bakedTerminator(ndlG));
        }
        float3 sun = u.sun.xyz, sunColour = u.sunColour.rgb, sky = u.skyColour.rgb, bounce = u.bounceColour.rgb;
        // Plain white mode: dull Apple Maps 3D lighting — soft translucent cast shadows instead of
        // deep high-contrast silhouettes, with no cinematic look overrides.
        bool plainMode = u.eye.w > 0.5 && !night;
        if (plainMode) sunVis = mix(0.58, 1.0, sunVis);
        float shadow = 1.0 - sunVis;
        // Cinematic Miniature: street lamps are the secondary light, so their pools read on the pavement.
        bool cine = !plainMode && u.look.x > 0.5;
        if (cine) lampE *= u.look.y;
        float3 pools = lampE * 0.6;

        float3 colour;
        float transFrame = 0.0;
        if (pattern == 26.0 && u.shadowColour.y > 0.5) {
            // Zuri engine: the same still skill ocean as the overview city and globe (shared function,
            // anchored to the city frame). The shore distance is the tile's own inside, easing to the
            // engine's Dar coast field over the last 80 m to each tile edge, so tile water and city
            // water meet with no seam.
            float2 cityP = tileXY + u.shadowColour.zw;
            constexpr sampler coastSampler(filter::linear, address::clamp_to_edge);
            float2 cuv = float2(cityP.x * u.fogColour.z + u.skyColour.w, cityP.y * u.fogColour.w + u.bounceColour.w);
            float field = max(0.5 - coastMap.sample(coastSampler, saturate(cuv), level(0.0)).r, 0.0) * 4176.0;
            float edgeDist = min(u.tile.x - abs(tileXY.x), u.tile.y - abs(tileXY.y));
            float d = mix(field, max(in.coast, 0.0), smoothstep(0.0, 80.0, edgeDist));
            colour = zuriOceanLinear(d, in.coast, cityP, view, waterMpp, night, sun, sunColour, sky, shadow, pools, u.tile.z);
        } else if (pattern == 26.0) {
            // Ocean: depth ramp from the mapped coast, reef and sand patches, fresnel sky, glint, foam.
            float d = max(in.coast, 0.0);
            float3 shallow = float3(0.404883, 0.858499, 0.773852), reef = float3(0.073890, 0.639320, 0.632446);
            float3 mid = float3(0.014289, 0.368216, 0.572395), deep = float3(0.007173, 0.121767, 0.339510);
            float3 base = mix(shallow, reef, smoothstep(0.0, 7.0, d));
            base = mix(base, mid, smoothstep(7.0, 32.0, d));
            base = mix(base, deep, smoothstep(32.0, 140.0, d));
            float band = smoothstep(1.5, 4.0, d) * (1.0 - smoothstep(18.0, 40.0, d));
            float coral = smoothstep(0.5, 0.58, bakedFbm(in.world.xy * 0.06 + float2(3.0, -1.0))) * band;
            base = mix(base, float3(0.024132, 0.215727, 0.194413), coral * 0.6);
            if (night) base *= 0.13;
            float2 w = float2(sin(in.world.x * 0.22 + in.world.y * 0.17 + u.tile.z * 0.6), cos(in.world.y * 0.41 - in.world.x * 0.16 + u.tile.z * 0.8));
            float3 wn = normalize(float3(w * 0.05, 1.0));
            float nv = saturate(dot(wn, view));
            float fnv = 1.0 - nv; float fnv2 = fnv * fnv;
            float fresnel = 0.03 + 0.97 * (fnv2 * fnv2 * fnv);
            float3 r = reflect(-view, wn);
            float glint = night ? pow(saturate(dot(r, sun)), 40.0) * 2.4 : pow(saturate(dot(r, sun)), 120.0) * 1.6;
            float foam = (1.0 - smoothstep(0.0, 1.6, abs(in.coast))) * (0.55 + 0.45 * bakedNoise(in.world.xy * 0.7 + u.tile.z * 0.3));
            colour = base * (1.0 - fresnel) + sky * fresnel * 1.2 + sunColour * glint * sunVis;
            colour = mix(colour, (night ? float3(0.05) : float3(0.95, 0.97, 0.98)), foam * 0.6);
            if (!night) colour *= 1.0 - 0.45 * shadow;
            else colour = colour * 0.35 + pools * 0.9;
        } else if (pattern == 12.0 && u.shadowColour.y > 0.5) {
            // 2026-11-16 (user: streams and rivers in the ocean's water style): the ocean's own surface,
            // seabed, caustics and light, with banks five times steeper than the sea's 1:20 shelf, so a
            // 10 m wide creek is clear over sand at the edge and about 2.5 m deep in the middle.
            float2 wp = tileXY + u.shadowColour.zw;
            colour = zuriOceanLinear(max(in.coast, 0.0) * 5.0, 99.0, wp, view, waterMpp, night,
                                     sun, sunColour, sky, shadow, pools, u.tile.z);
        } else if (pattern == 12.0 || pattern == 25.0) {
            float3 base = pattern == 25.0 ? float3(0.121767, 0.632446, 0.766221) * (night ? 1.6 : 1.0) : albedo * (night ? 0.15 : 1.0);
            // Rivers, creeks, ponds and pools: the shared moving water, darker with depth toward the
            // middle (the baked coast distance doubles as the distance from the bank).
            float2 wp = tileXY + (u.shadowColour.y > 0.5 ? u.shadowColour.zw : float2(0.0));
            if (pattern == 25.0 && !night) {
                // 2026-11-16 (user: pools with real depth): 1.5 m of clear water over pale tiles. Light runs
                // down to the floor and back through the refracting surface, so the pool is aqua from
                // above and deepens to blue seen low; the floor (its tile grid and the sun's caustics) is
                // shifted by refraction, and both fade out before they could alias.
                float nv = saturate(view.z);
                float cosT = sqrt(1.0 - (1.0 - nv * nv) * 0.565);
                float poolPath = 1.5 * (1.0 + 1.0 / max(cosT, 0.2));
                float3 trans = exp(-float3(0.30, 0.055, 0.04) * poolPath);
                float2 bedP = wp - view.xy / max(view.z, 0.25) * 1.1;
                float3 bed = float3(0.717623, 0.893289, 0.935186);
                float fine = 1.0 - smoothstep(0.05, 0.25, waterMpp);
                if (fine > 0.0) {
                    float2 g = abs(fract(bedP / 0.3) - 0.5);
                    float grout = 1.0 - smoothstep(0.0, 0.04, 0.5 - max(g.x, g.y));
                    bed *= 1.0 - 0.12 * fine * grout;
                }
                float caustVis = (1.0 - smoothstep(0.4, 2.5, waterMpp)) * (1.0 - 0.8 * shadow);
                if (caustVis > 0.02) {
                    float caust = 1.0 - abs(bakedNoise(bedP * 1.4 + bakedNoise(bedP * 0.5 + u.tile.z * 0.07) * 2.0 + u.tile.z * 0.2) * 2.0 - 1.0);
                    float c2 = caust * caust; c2 *= c2 * c2;
                    bed *= 1.0 + c2 * 0.8 * caustVis;
                }
                float3 body = float3(0.000446, 0.133209, 0.349351);
                base = bed * trans + body * (1.0 - trans);
            }
            if (pattern == 12.0) base = mix(base * 1.15, base * float3(0.55, 0.7, 0.8), smoothstep(0.0, 12.0, max(in.coast, 0.0)));
            colour = zuriInlandLinear(base, wp, view, waterMpp, night, sun, sunColour, sky, shadow, pools, u.tile.z,
                                      pattern == 25.0 ? 0.35 : 0.7);
        } else {
            // Physically based shading (GGX / Smith / Schlick, light in pi-scaled units so diffuse is
            // albedo x irradiance): sun with its shadow, sky and ground bounce with ambient occlusion,
            // one bounce of indirect light and, at night, the street lamps.
            float2 mr = bakedMaterial(pattern);
            float rough = terrainRough > 0.0 ? terrainRough : min(mr.x + grimeRough, 1.0), metal = mr.y;
            // Skyscraper curtain walls: tinted glass panes in brushed aluminium mullions and transoms.
            bool curtain = pattern == 24.0 || pattern == 82.0;
            bool transCurtain = pattern == 57.0;
            bool transGlass = pattern == 58.0;
            // Windows and landmark glass (33, lit 38) are the same reflective glass as the curtain panes.
            bool glass = pattern == 33.0 || pattern == 38.0;
            // Gradient tower / mall glass (81): one quad per face, light blue at its foot fading to pale
            // at the top (vertex colour, interpolated per pixel), no painted mullions or seams; the
            // frame and beams are real geometry round it.
            bool gradGlass = pattern == 81.0;
            // Height along the gradient (0 foot .. 1 top), from the vertex colour's brightness (night only).
            float gradT = (gradGlass && night) ? saturate((dot(albedo, float3(0.2126, 0.7152, 0.0722)) - 0.26) / 0.52) : 0.0;
            float frame = curtain ? (detailed ? (pattern == 82.0 ? bakedWideCurtainFrame(in.world, faceN) : bakedCurtainFrame(in.world, faceN, in.bev)) : 0.25)
                        : (transCurtain ? (detailed ? bakedTransCurtainFrame(in.world, faceN) : 0.03) : 0.0);
            if (transCurtain) transFrame = frame;
            float pane = (glass || transGlass || gradGlass) ? 1.0 : ((curtain || transCurtain) ? 1.0 - frame : 0.0);
            if (curtain) {
                albedo = mix(albedo * 0.3, float3(0.56, 0.58, 0.60), frame);
                rough = mix(0.04, 0.3, frame);
                metal = mix(0.0, 0.9, frame);
            }
            if (transCurtain) {
                // Thick, dark, deep-blue coated glass; the joints are near-black silicone, not aluminium.
                albedo = mix(albedo * 0.36, float3(0.012, 0.018, 0.028), frame);
                rough = mix(0.04, 0.55, frame);
                metal = 0.0;
            }
            if (glass) { albedo *= 0.3; rough = 0.04; metal = 0.0; }
            if (gradGlass) { albedo *= 0.3; rough = 0.04; metal = 0.0; }
            if (transGlass) { albedo *= 0.50; rough = 0.04; metal = 0.0; }
            bool sheet = !whitePart && bakedSheetID(roofID);
            bool glossy = curtain || transCurtain || glass || transGlass || gradGlass || sheet;
            // Specular anti-aliasing (Tokuyoshi-Kaplanyan): widen the highlight lobe by how much the
            // normal changes across the pixel, so bevels, ribs and tile crowns do not sparkle or crawl
            // when the camera moves; MSAA handles geometric edges.
            float3 dnx = dfdx(n), dny = dfdy(n);
            // (not named `kernel`: that is a reserved Metal keyword and broke the whole shader)
            // Stronger on curved bevels (a mirror-smooth pane on a tight curve threw single-pixel orange
            // sparks), and a roughness floor that grows with distance so a far tower's glass blurs its
            // sun glint over the pixel instead of sparkling.
            float widen = min(0.35, 2.0 * (dot(dnx, dnx) + dot(dny, dny)));
            float rough2 = rough * rough + widen;
            rough = sqrt(saturate(rough2));
            rough = max(rough, glossy ? clamp(0.10 + footprint * 0.08, 0.10, 0.45) : 0.0);
            if (plainMode) rough = max(rough, glossy ? 0.55 : 0.88);
            rough = mix(rough, 0.22, shoreWet);   // wet sand is glossier
            float NdotL = saturate(dot(n, sun));
            float NdotV = max(dot(n, view), 1e-3);
            float3 H = normalize(sun + view);
            float NdotH = saturate(dot(n, H)), VdotH = saturate(dot(view, H));
            float a = rough * rough, a2 = a * a;
            float dd = NdotH * NdotH * (a2 - 1.0) + 1.0;
            float D = a2 / (3.14159265 * dd * dd);
            float k = (rough + 1.0) * (rough + 1.0) / 8.0;
            float G = NdotL / (NdotL * (1.0 - k) + k) * NdotV / (NdotV * (1.0 - k) + k);
            float3 F0 = mix(float3(0.04), albedo, metal);
            // Coated architectural glass: its reflective film reflects about 20% head-on (bare glass
            // 4%), faintly tinted by the pane; solar-teal translucent curtain glass carries a stronger cyan film.
            // Gradient glass is reflective coated glass too, a slightly lighter film so its blue still shows.
            float3 glassF0 = (transCurtain || transGlass)
                ? (float3(0.05, 0.14, 0.22) + albedo * 0.42)
                : float3(0.16) + albedo * 0.25;
            F0 = mix(F0, glassF0, pane);
            float fvh = 1.0 - VdotH; float fvh2 = fvh * fvh;
            float3 F = F0 + (1.0 - F0) * (fvh2 * fvh2 * fvh);
            float3 specular = D * G * F / (4.0 * NdotL * NdotV + 1e-4);
            specular = min(specular, float3(transCurtain ? 1.2 : (glossy ? 3.0 : 1.5)));   // a soft glint, never a firefly
            specular = select(specular, float3(0.0), isnan(specular) || isinf(specular));
            if (plainMode) specular *= 0.22;
            float3 kd = (1.0 - F) * (1.0 - metal);
            float3 direct = (kd * albedo + specular * 3.14159265) * sunColour * NdotL * sunVis;
            float hemi = 0.62 + 0.38 * n.z;
            float fnv = 1.0 - NdotV; float fnv2 = fnv * fnv;
            float3 Fa = F0 + (max(float3(1.0 - rough), F0) - F0) * (fnv2 * fnv2 * fnv);
            if (plainMode) Fa *= 0.25;
            float3 ambientE = (sky * hemi + bounce * saturate(0.55 - 0.45 * n.z)) * ao + gi;
            // Cinematic: a coloured fill keeps shade blue-violet (never black) and roofs pick up the sky.
            if (cine) ambientE += (u.fill.rgb + sky * 0.16 * saturate(n.z)) * ao;
            // Glass and metal reflect a sky with a real gradient (pale haze at the horizon, deeper
            // overhead, the ground's bounce below it) instead of one flat sky colour.
            float3 env = sky;
            if (glossy) {
                // Sheet roofs reflect along the flat face, not the rib relief, and the sky/ground switch
                // widens with roughness: rib-scale bright and dark crawling read as sparkle (2026-11-17).
                float3 rv = reflect(-view, sheet ? geometric : n);
                float3 upper = mix(sky * 1.7 + (night ? float3(0.01) : float3(0.06)), sky * 0.85, smoothstep(0.0, 0.5, rv.z));
                // Deep-blue solar film on the station's curtain glass: the reflected sky comes back darker and bluer.
                if (transCurtain) upper *= float3(0.36, 0.56, 0.86);
                float3 lowerEnv = (transCurtain || transGlass)
                    ? (sky * float3(0.24, 0.42, 0.54) + bounce * 0.22)
                    : (bounce * 1.1 + sky * 0.25);
                float spread = sheet ? 0.25 + 0.5 * rough : 0.0;
                env = mix(lowerEnv, upper, smoothstep(-0.15 - spread, 0.05 + spread, rv.z));
            }
            float3 ambient = ambientE * albedo * (1.0 - metal) + Fa * env * ao * (1.0 - rough * 0.7);
            colour = direct + ambient + albedo * lampE;
            if (night) {
                bool darInterior = u.shadowColour.y > 1.5 && in.shell > 0.5;
                float rnd = in.rnd > 0.0 ? in.rnd : (darInterior ? 0.55 : bakedHash3(round(in.world * 0.8)));
                float3 tint = mix(float3(1.0, 0.30, 0.07), float3(1.0, 0.5, 0.2), rnd) * 1.5;
                // Cinematic light hierarchy: landmarks are beacons, homes stay quiet (dimmer, some dark).
                bool beacon = u.tile.w > 1.5;
                if (cine) tint *= beacon ? u.look.w : u.look.z * (rnd < 0.3 ? 0.25 : 0.55 + 0.45 * rnd);
                if (pattern == 38.0) colour = tint * 0.85 + env * 0.05;
                else if (gradGlass) {
                    // One smooth glow per face, no office cells: warm at the foot fading up into dark
                    // reflective glass, following the same gradient as the day glass.
                    // Deep orange, bright enough at the foot (HDR > 1) to pass the night bloom threshold
                    // so each tower base glows softly into the street; the top stays dark glass.
                    float3 dark = colour * 0.5 + sky * 0.15;
                    float glow = (1.0 - gradT) * (1.0 - gradT) * (0.8 + 0.2 * rnd) * (darInterior ? 1.0 : 0.85);
                    float3 amber = float3(1.0, 0.44 + 0.08 * rnd, 0.12);
                    colour = dark * (1.0 - 0.85 * glow) + amber * (1.7 * glow);
                }
                else if (curtain) {
                    // Dark reflective glass with a few offices lit flat behind it (two panes by one floor).
                    float3 dark = colour * 0.5 + sky * 0.15;
                    // Far away the offices fade to a dark glass with only a faint warm average (a solid
                    // 30% orange mix turned whole towers orange from the bird's-eye view); near, the
                    // individual lit offices show, crossfaded so nothing pops.
                    float3 lit = mix(dark, tint * 0.6, darInterior ? 0.19 : 0.08);
                    if (abs(faceN.z) < 0.5) {
                        // Snap the face direction (derivative normals wobble per pixel quad), so each
                        // office cell keeps one hash across the facade instead of sparkling.
                        float ang = round(atan2(faceN.y, faceN.x) * 57.2958 / 2.0) * 2.0 / 57.2958;
                        float3 fN = float3(cos(ang), sin(ang), 0.0);
                        float3 T = normalize(cross(float3(0, 0, 1), fN));
                        float2 cell = floor(float2(dot(in.world, T) / 3.0, (in.bev.y > 0.0 ? in.bev.w : in.world.z) / 4.0));
                        float office = bakedHash(cell + float2(round(fN.x * 8.0) * 31.0, round(fN.y * 8.0) * 17.0));
                        float3 near = darInterior ? mix(dark, tint * 0.65, 0.13 + 0.59 * office) : (office > 0.78 ? tint * 0.5 + env * 0.04 : dark);
                        lit = mix(near, lit, smoothstep(0.6, 1.6, footprint));
                    } else {
                        lit = dark;
                    }
                    colour = mix(lit, colour, frame);
                }
                else if (pattern == 33.0) colour = colour * 0.5 + sky * 0.15;
                else if (transCurtain || transGlass) {
                    float3 glassNight = colour * 0.65 + sky * 0.22;
                    colour = mix(glassNight, colour, frame);
                }
                else if (pattern == 34.0) colour = float3(1.0, 0.24, 0.03) * 1.6;
                else if (pattern == 37.0) colour = albedo * 3.0 * (cine && beacon ? u.look.w : 1.0);
            }
        }
        if (sheet > 0.0 || sheetFoam > 0.0) {
            // The swash sheet: a few centimetres of clear water over the sand (the wet sand shows through,
            // tinted shallow green, with the sky and sun on top) and a lacy foam line at its edge.
            float3 under = mix(albedo * 0.55, float3(0.349351, 0.717623, 0.612066) * 0.8, 0.15);
            float3 water = zuriInlandLinear(under * (night ? 0.15 : 1.0), shoreP, view, waterMpp, night, sun, sunColour, sky,
                                            shadow, pools, u.tile.z, 0.3);
            colour = mix(colour, water, saturate(sheet) * 0.75);
            float3 foamC = night ? float3(0.05) : min(sunColour * max(sun.z, 0.0) * 0.55 + sky * 0.9, float3(1.0));
            if (!night) foamC *= 1.0 - 0.45 * shadow;
            colour = mix(colour, foamC, saturate(sheetFoam) * 0.8);
        }
        if (night) {
            // Cinematic: a gentler curve keeps the quiet blocks dark so the lit islands stand out.
            colour = 1.0 - exp(-colour * (cine ? 1.15 : 1.3));
        } else {
            float luma = dot(colour, float3(0.2126, 0.7152, 0.0722));
            float satT = plainMode ? 0.94 : 1.18;
            if (cine) {
                // Saturation on coloured surfaces only: asphalt, concrete and render stay neutral.
                float chroma = max(colour.r, max(colour.g, colour.b)) - min(colour.r, min(colour.g, colour.b));
                satT = mix(1.02, u.fill.w, smoothstep(0.02, 0.12, chroma / max(luma, 0.05) * 0.25));
            }
            colour = max(mix(float3(luma), colour, satT), float3(0.0));
            // Soft shoulder above 0.72 so sunlit pale walls keep their shape instead of clipping.
            float3 over = max(colour - 0.72, float3(0.0));
            colour = min(colour, float3(0.72)) + 0.28 * (1.0 - exp(-over / 0.28));
        }
        colour = saturate(colour);
        if (u.sunColour.w > 0.5) colour = pow(colour, float3(1.0 / 2.2));
        float outAlpha = 1.0;
        if (kTranslucent && (pattern == 57.0 || pattern == 58.0)) {
            float tFrame = pattern == 57.0 ? transFrame : 0.0;
            float fresnelA = pow(1.0 - saturate(dot(n, view)), 2.4);
            float skyTilt = saturate(n.z * 0.65);
            // Thick coated glass: barely see-through by day, a little more at night when the hall is lit.
            float basePaneA = pattern == 57.0 ? (night ? 0.80 : 0.90) : (night ? 0.50 : 0.66);
            float paneA = clamp(basePaneA + 0.20 * fresnelA + 0.14 * skyTilt, 0.30, 0.98);
            if (backFace) paneA *= (pattern == 57.0 ? 0.38 : 0.32);
            float frameA = backFace ? 0.76 : 0.97;
            outAlpha = mix(paneA, frameA, tFrame);
        }
        if (kTranslucent && pattern == 59.0) {
            // Metal mesh: opaque wires, the rest lets the roof plant show through.
            float weave = detailed ? bakedMeshWeave(in.world, faceN) : 0.5;
            outAlpha = mix(0.34, 0.97, weave);
        }
        if (kRevealing) outAlpha *= revealed;
        return float4(colour, outAlpha);
    }
    """
}
