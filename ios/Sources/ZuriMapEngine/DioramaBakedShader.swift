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
    // Shared Slipway-terracotta (case 41) tactile helpers: independent per-axis edge bevel on N
    // (no X-shaped radial pillowing on rectangular bricks/shingles) and two-scale organic wear.
    static float3 bakedCushion(float3 N, float3 T, float3 S, float2 f, float strength, float r0, float r1) {
        float bx = smoothstep(r0, r1, abs(f.x)) * (f.x < 0.0 ? -1.0 : 1.0);
        float by = smoothstep(r0, r1, abs(f.y)) * (f.y < 0.0 ? -1.0 : 1.0);
        return normalize(N + (T * bx + S * by) * strength);
    }
    static float bakedWear(float2 uv, float microFreq, float macroFreq, float microAmp, float macroAmp, float seed) {
        return (1.0 - microAmp * 0.5) + microAmp * bakedSoft(uv * microFreq)
             - macroAmp * smoothstep(0.54, 0.82, bakedSoft(uv * macroFreq + seed));
    }

    static void bakedRoofPattern(int id, float3 p, float3 F, float3 dx, float3 dy, thread float3 &N, thread float3 &a) {
        // On offset and deck meshes the finish is continuous in plan: a triangulation
        // edge is not a roofing joint. The fine grain fades independently of the lap.
        if (id>=68) {
            float2 w=abs(dx.xy)+abs(dy.xy);
            float wm=max(w.x,w.y);
            if (id==68 || id==73) {
                if (wm<2.8) {
                    float2 q=p.xy/3.0;
                    float fade=1.0-smoothstep(.35,2.2,wm);
                    float seams=max(bakedStrip(q.x,w.x/3.0,.009),bakedStrip(q.y,w.y/3.0,.009));
                    float2 cell=floor(q), f=fract(q)-0.5;
                    float h1=bakedHash(cell), h2=bakedHash(cell+float2(17.0,3.0));
                    float3 slab=mix(float3(1.03,1.01,0.97),float3(0.95,0.96,0.98),h1)*(0.96+0.08*h2);
                    float wear=bakedWear(p.xy,1.1,0.22,0.08,0.06,8.0);
                    a*=mix(float3(1.0),slab*wear,fade);
                    a=mix(a,a*float3(0.68,0.67,0.65),seams*0.42*fade);
                    N=bakedCushion(N,float3(1,0,0),float3(0,1,0),f,0.14*fade,0.42,0.50);
                }
                return;
            }
            float row=id==69 ? .48 : id==71 ? .51 : 2.0;
            float bay=id==69 ? .37 : id==71 ? .68 : .62;
            float v=p.y/row, x=p.x/bay;
            float rowId=floor(v);
            float xs=id!=70 ? (x+0.5*fmod(rowId,2.0)) : x;
            float lap=bakedStrip(v,w.y/row,.035);
            float join=bakedStrip(xs,w.x/bay,.026);
            float fade=1.0-smoothstep(.16,.55,max(w.x/bay,w.y/row));
            float2 cell=float2(floor(xs),rowId), f=float2(fract(xs),fract(v))-0.5;
            float h1=bakedHash(cell), h2=bakedHash(cell+float2(17.0,3.0));
            float3 unit=mix(float3(1.07,1.02,0.95),float3(0.90,0.93,0.98),h1)*(0.93+0.14*h2);
            float wear=bakedWear(p.xy,2.2,0.36,0.08,0.05,5.0);
            a*=mix(float3(1.0),unit*wear,fade);
            a=mix(a,a*float3(0.60,0.58,0.56),max(lap,join*0.8)*0.44);
            N=bakedCushion(N,float3(1,0,0),float3(0,1,0),f,0.20*fade,0.34,0.50);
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
            if (id==22 || id==20 || id==67) a *= 1.0-.10*(id==22 ? .025 : .065);
            else if (id==32 || id==65) a *= .99+.07*(id==32 ? .05 : .18);
            else if (id==7) a *= 1.0-.10*.12;
            else a *= (id==8 || id==66) ? 1.0-.09*.05 : 1.0-.05*.02;
            return;
        }
        if (id==22 || id==20 || id==67) {
            float bw=id==22 ? 2.4 : (id==20 ? 0.88 : 0.54);
            float bh=id==22 ? 2.4 : (id==20 ? 0.52 : 0.72);
            float x=u/bw, y=s/bh, wx=wu/bw, wy=ws/bh;
            float rowId=floor(y);
            float xs=id!=22 ? (x+0.5*fmod(rowId,2.0)) : x;
            float joint=bakedStrip(xs,wx,id==22 ? 0.012 : 0.026);
            float lap=bakedStrip(y,wy,id==22 ? 0.014 : 0.044);
            float fade=1.0-smoothstep(.16,.55,max(wx,wy));
            float2 cell=float2(floor(xs),rowId), f=float2(fract(xs),fract(y))-0.5;
            float h1=bakedHash(cell), h2=bakedHash(cell+float2(17.0,3.0));
            float3 warmT=id==22 ? float3(1.04,1.01,0.97) : (id==67 ? float3(1.09,0.99,0.90) : float3(1.07,1.04,0.99));
            float3 coolT=id==22 ? float3(0.94,0.95,0.98) : (id==67 ? float3(0.88,0.84,0.86) : float3(0.90,0.94,1.01));
            float3 unit=mix(warmT,coolT,h1)*(id==22 ? (0.96+0.08*h2) : (0.92+0.16*h2));
            float wear=bakedWear(float2(u,s),id==22 ? 1.1 : 2.4,id==22 ? 0.25 : 0.36,0.08,id==22 ? 0.06 : 0.05,7.0);
            float seam=lap+(1.0-lap)*joint*0.8;
            a*=mix(float3(1.0),unit*wear,fade);
            float3 seamCol=id==22 ? a*float3(0.66,0.65,0.63) : a*float3(0.56,0.57,0.60);
            a=mix(a*(1.0-0.10*seam),mix(a,seamCol,seam*0.50),fade);
            N=bakedCushion(N,T,S,f,(id==22 ? 0.16 : 0.24)*fade,id==22 ? 0.42 : 0.34,0.50);
        } else if (id==32 || id==65) {
            float pitch=id==32 ? 0.72 : 0.58;
            float x=u/pitch, w=wu/pitch, duty=id==32 ? .05 : .18;
            float rib=bakedStrip(x,w,duty);
            float shoulders=bakedStrip(x+duty*.5,w,.06)-bakedStrip(x-duty*.5,w,.06);
            float fade=1.0-smoothstep(.20,.65,max(w,ws/2.8));
            float2 cell=float2(floor(x),floor(s/2.8));
            float h1=bakedHash(cell), h2=bakedHash(cell+float2(17.0,3.0));
            float3 pan=mix(float3(1.04,1.03,1.00),float3(0.94,0.96,1.01),h1)*(0.96+0.08*h2);
            float wear=bakedWear(float2(u,s),1.2,0.30,0.06,0.04,5.0);
            float xlap=bakedStrip(s/2.8,ws/2.8,.012)*fade;
            a*=mix(float3(1.0),pan*wear,fade)*(0.99+0.07*rib);
            a=mix(a,a*float3(0.72,0.73,0.75),xlap*0.32);
            N=normalize(N+T*(0.26*shoulders)+S*(0.08*xlap));
        } else if (id==7) {
            float y=s/.55, wy=ws/.55;
            float lip=bakedStrip(y,wy,.12);
            float fade=1.0-smoothstep(.18,.58,max(wu/.78,wy));
            float rowId=floor(y);
            float bx=u/0.78+0.37*fmod(rowId,2.0)+(bakedSoft(float2(u*4.5,s*1.8))-0.5)*0.28;
            float2 cell=float2(floor(bx),rowId);
            float h1=bakedHash(cell), h2=bakedHash(cell+float2(17.0,3.0));
            float3 palm=mix(float3(1.10,1.02,0.88),float3(0.87,0.86,0.84),h1)*(0.92+0.16*h2);
            float reeds=0.92+0.14*bakedSoft(float2(u*14.0,s*2.2))-0.07*smoothstep(0.54,0.80,bakedSoft(float2(u,s)*0.45+3.0));
            float fy=fract(y)-0.5;
            a*=mix(float3(1.0),palm*reeds,fade);
            a=mix(a*(1.0-.10*lip),mix(a,a*float3(0.58,0.52,0.43),lip*0.46),fade);
            N=normalize(N+S*(.16*(lip-.12)+.13*fy*fade)+T*(.12*(bakedSoft(float2(u*12.0,s*2.0))-0.5)*fade));
        } else if (id==8 || id==66) {
            // Kiln-fired clay barrel / pantiles: sculpted curved wave, crisp course lip, rich per-tile variation.
            float pitch=id==66 ? .46 : .52;
            float x=u/pitch, w=wu/pitch;
            float phase=6.2831853*fract(x), vis=1.0-smoothstep(.20,.50,w);
            float ridge=cos(phase)*vis, slope=sin(phase)*vis;
            if (id==66) {
                float f=1.0-smoothstep(.20,.50,2.0*w);
                ridge+=.22*cos(2.0*phase+1.15)*f; slope+=.38*sin(2.0*phase+1.15)*f;
            }
            float bh=.68, duty=.048;
            float y=s/bh, wy=ws/bh;
            float lap=bakedStrip(y,wy,duty);
            float fade=1.0-smoothstep(.18,.58,max(w,wy));
            float2 cell=float2(floor(x+0.5),floor(y));
            float h1=bakedHash(cell), h2=bakedHash(cell+float2(17.0,3.0));
            float3 unit=mix(float3(1.10,0.97,0.87),float3(0.86,0.80,0.81),h1)*(0.93+0.14*h2);
            float wear=bakedWear(float2(u,s),2.1,0.32,0.08,0.06,9.0);
            a*=mix(float3(1.0),unit*wear,fade)*(1.0+.08*ridge);
            a=mix(a*(1.0-.09*lap),mix(a,a*float3(0.54,0.47,0.43),lap*0.52),fade);
            float fy=fract(y)-0.5;
            float cushY=1.0-smoothstep(0.34,0.50,abs(fy));
            N=normalize(N+T*(.30*slope)+S*(.14*(lap-duty)+.14*fy*(1.0-cushY)*fade));
        } else {
            // Corrugated iron / mabati (id 6) and folded box-profile sheet (id 64):
            // Fine crisp corrugation ribs, hairline sheet overlaps (never heavy grid bars), and
            // authentic East African weathered/rusted galvanized mabati with per-sheet age contrast
            // and pitch-aligned rain-runoff iron-oxide rust streaks.
            bool mabati = (id == 6);
            float pitch = mabati ? 0.22 : 0.34;
            float x = u / pitch, w = wu / pitch;
            float phase = 6.2831853 * fract(x), vis = 1.0 - smoothstep(.18, .48, w);
            float ridge = cos(phase) * vis, slope = sin(phase) * vis;
            if (!mabati) {
                float f2 = 1.0 - smoothstep(.18, .48, 2.0 * w);
                ridge += 0.24 * cos(2.0 * phase) * f2;
                slope += 0.42 * sin(2.0 * phase) * f2;
            }
            float sheetW = mabati ? 0.92 : 1.08;
            float bh = mabati ? 2.6 : 3.2;
            float y = s / bh, wy = ws / bh;
            float uSheet = u / sheetW + 0.5;
            float wSheet = wu / sheetW;
            // Subtle hairline overlaps: thin shadow lip instead of thick brown grid lines.
            float lap = bakedStrip(y, wy, 0.016);
            float sideLap = bakedStrip(uSheet, wSheet, 0.013);
            float fade = 1.0 - smoothstep(.22, .72, max(wSheet, wy));
            float2 cell = float2(floor(uSheet), floor(y));
            float h1 = bakedHash(cell), h2 = bakedHash(cell + float2(17.0, 3.0));
            float h3 = bakedHash(cell + float2(41.0, 11.0));

            // Detect unpainted / grey / weathered / rusty-brown mabati vs vivid painted roofs.
            float maxC = max(a.r, max(a.g, a.b));
            float minC = min(a.r, min(a.g, a.b));
            float chroma = (maxC - minC) / max(maxC, 0.04);
            bool warmEarthy = (a.r >= a.g * 1.05) && (a.r >= a.b * 1.15);
            // Low-chroma silver/grey sheets and earthy/rust-toned mabati take full East African rust;
            // bright painted roofs (blue, green, vivid red) stay mostly painted with light wear.
            float rustEligible = mabati ? mix(1.0, warmEarthy ? 0.72 : 0.14, smoothstep(0.24, 0.58, chroma))
                                        : mix(0.45, 0.08, smoothstep(0.22, 0.50, chroma));
            // Per-roof macro age so neighbouring informal roofs naturally mix fresh zinc and deep rust.
            float roofAge = bakedSoft(p.xy * 0.09 + float2(3.7, 11.2));
            // Individual sheet rust state: some sheets freshly replaced (galvanized silver), some
            // half-rusted with streaked runoff, some heavily oxidized iron-oxide brown.
            float sheetRustBias = mix(-0.18, 0.85, h1 * 0.65 + roofAge * 0.35);
            // Ragged rain-runoff rust streaks stretched along the roof pitch (S axis).
            float runoff = bakedSoft(float2(u * 2.6 + h3 * 13.0, s * 0.58 + h2 * 7.0));
            float mottle = bakedSoft(float2(u * 6.8 + h2 * 5.0, s * 1.9 + h3 * 9.0));
            float streakField = runoff * 0.65 + mottle * 0.35;
            // Extra corrosion pooling slightly near horizontal sheet overlaps.
            float fy = fract(y);
            float lapPool = (1.0 - smoothstep(0.0, 0.22, min(fy, 1.0 - fy))) * 0.18;
            float rustMask = smoothstep(0.36, 0.74, streakField + sheetRustBias + lapPool - 0.35) * rustEligible;
            // Keep a handful of sheets cleanly galvanized silver right next to rusted ones (authentic repair).
            if (h3 > 0.80 && mabati && chroma < 0.30) rustMask *= 0.15;

            float3 zincSheet = a * mix(float3(1.10, 1.11, 1.13), float3(0.84, 0.86, 0.89), h2);
            // Linear-space iron-oxide rust tones sampled from Dar es Salaam / Nairobi aerial mabati.
            float3 brightRust = float3(0.30, 0.082, 0.024);
            float3 deepRust   = float3(0.125, 0.034, 0.014);
            float3 darkOxide  = float3(0.058, 0.020, 0.011);
            float oxideDepth = saturate(mottle * 0.7 + h2 * 0.45);
            float3 rustCol = mix(brightRust, mix(deepRust, darkOxide, smoothstep(0.45, 0.90, oxideDepth)), smoothstep(0.20, 0.78, rustMask));
            // Subtle dusty highlight on corrugation crests even in rusted areas.
            rustCol *= (0.94 + 0.12 * ridge);

            float3 weathered = mix(zincSheet, rustCol, rustMask);
            float fineDust = 0.95 + 0.10 * bakedSoft(float2(u * 3.5, s * 1.4));
            a = mix(a, weathered * fineDust, fade);
            // Crisp corrugation shading (stronger contrast on bright metal, subtler in matte rust).
            float ribGain = mix(mabati ? 0.085 : 0.068, 0.055, rustMask);
            a *= (1.0 + ribGain * ridge);
            // Clean hairline overlap shadows (subtle, never thick brown grid lines).
            float seam = max(lap, sideLap * 0.55);
            a = mix(a * (1.0 - 0.05 * lap), a * mix(1.0, 0.72, seam * 0.65), fade);
            N = normalize(N + T * ((mabati ? 0.28 : 0.25) * slope) + S * (0.09 * (lap - 0.016)) + T * (0.05 * sideLap * fade));
        }
    }

    \(DioramaBakedMaterials.msl)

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
        {
            // Sampled outside the branch so the edge width (fwidth) has well-defined derivatives.
            // Up close (a pixel smaller than ~1.5 mask texels) the B-spline sample rounds the texel
            // staircase into a smooth curve; further out the mipmapped sample already averages it.
            constexpr sampler ds(filter::linear, mip_filter::linear, address::clamp_to_edge, max_anisotropy(4));
            constexpr sampler dsc(filter::linear, address::clamp_to_edge);
            float texPerPx = max(length(dgx), length(dgy)) * float(decal.get_width());
            float4 dm = texPerPx < 1.5 ? bakedDecalCubic(decal, dsc, duv) : decal.sample(ds, duv, gradient2d(dgx, dgy));
            float aa = clamp(fwidth(dm.r) * 0.75, 0.04, 0.30);
            if (decalLand) pattern = bakedApplyDecal(dm, pattern, albedo, aa);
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
        // Use the exact vertex face normal (before bakedBevel) instead of cross(dfdx, dfdy):
        // screen-space derivatives of world position lose float precision at close range and jitter
        // per 2x2 quad, which shattered vertical mortar joints and brick hashes on close-up walls.
        float3 faceN = geometric;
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
                float lushPark = smoothstep(1.30, 1.55, greenRatio) * smoothstep(0.03, 0.08, albedo.g);
                float baseGreen = smoothstep(1.04, 1.36, greenRatio) * smoothstep(0.018, 0.065, albedo.g);
                // Real Dar es Salaam satellite ground cover: break up generic urban green with
                // organic sun-baked laterite dirt, dusty sandy earth, and dry clearings while
                // keeping mapped parks/lawns/golf lush green.
                float darMacro = bakedSoft(shoreP * 0.009 + float2(3.7, -8.2));
                float darMeso  = bakedSoft(shoreP * 0.038 + float2(-11.4, 6.1));
                float darPatch = darMacro * 0.62 + darMeso * 0.38;
                float urbanGrass = baseGreen * smoothstep(0.40, 0.68, darPatch);
                float grassSignal = max(lushPark, urbanGrass);
                // Kick in triplanar rock earlier on slopes so steep/sloped ground never stretches or blurs
                float steep = smoothstep(0.90, 0.62, geometric.z);
                float rockShare = cliffRock ? 1.0 : smoothstep(0.14, 0.62, steep);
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

                    // Distinct weathered East African coral limestone (pale chalky bone-grey & cool
                    // weathered stone, never golden sand) + warm laterite dirt tucked into crevices.
                    float coastalRock = max(nearSea, cliffRock ? 1.0 : 0.0);
                    float3 rDark = mix(float3(0.036, 0.036, 0.040), float3(0.088, 0.084, 0.078), coastalRock);
                    float3 rMid  = mix(float3(0.125, 0.120, 0.114), float3(0.265, 0.255, 0.232), coastalRock);
                    float3 rHi   = mix(float3(0.285, 0.275, 0.258), float3(0.510, 0.492, 0.452), coastalRock);
                    rockAlb = mix(rDark, rMid, hRock);
                    rockAlb = mix(rockAlb, rHi, saturate((hRock - 0.58) * 2.6) * 0.65);
                    // Trapped red-brown laterite dirt in rock cracks and upward-facing ledges
                    float dirtPocket = saturate(rCrack * 0.75 + smoothstep(0.25, 0.65, geometric.z) * (1.0 - hRock) * 0.65);
                    float3 creviceDirt = float3(0.145, 0.095, 0.058);
                    rockAlb = mix(rockAlb, creviceDirt, dirtPocket * 0.58);
                    float tideBand = (1.0 - smoothstep(0.10, 1.25, z)) * coastalRock;
                    rockAlb = mix(rockAlb, rockAlb * float3(0.52, 0.54, 0.48), tideBand * 0.55);
                    float rockCrevAO = clamp(0.54 + 0.46 * hRock - 0.48 * rCrack, 0.20, 1.0);
                    float rockMicroAmb = clamp(0.97 - dot(rockBump, u.sun.xyz) * 0.16, 0.78, 1.20);
                    rockAlb *= (0.90 + 0.20 * rGrain) * rockCrevAO * rockMicroAmb;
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

                    // Mix sun-baked Tanzanian red-ochre laterite dirt & dusty pale-sandy earth
                    // across urban/peri-urban Dar clearings
                    float dustMix = smoothstep(0.28, 0.72, bakedSoft(shoreP * 0.015 + float2(-6.1, 14.3)));
                    float3 lateriteSoil = float3(0.255, 0.162, 0.096);
                    float3 dustyEarth   = float3(0.355, 0.298, 0.215);
                    float3 darEarth     = mix(lateriteSoil, dustyEarth, dustMix);
                    float3 earthBase    = baseGreen > 0.25 ? darEarth : albedo;
                    float3 earthDark = earthBase * float3(0.74, 0.69, 0.64);
                    float3 earthHi   = earthBase * float3(1.16, 1.13, 1.06);
                    float3 earthCol  = mix(earthDark, earthHi, smoothstep(0.22, 0.78, hSoil));
                    earthCol = mix(earthCol, earthHi * 1.10, sPebble * 0.48) * (0.95 + 0.10 * sGrain);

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

                    // Brighter lush tropical grass shadow & tightened shade range so dark grass patches
                    // stay clean and vibrant without heavy multi-shade contrast noise.
                    float3 gShadow = float3(0.0380, 0.0950, 0.0200);
                    float3 gMid    = float3(0.0680, 0.1580, 0.0280);
                    float3 gCrown  = float3(0.1550, 0.2550, 0.0420);
                    turfAlb = mix(gShadow, gMid, hTurf);
                    turfAlb = mix(turfAlb, gCrown, saturate((hTurf - 0.56) * 2.4) * 0.58);
                    float tileLuma = clamp(dot(albedo, float3(0.2126, 0.7152, 0.0722)), 0.04, 0.55);
                    float lawnMod = mix(0.94, 1.08, smoothstep(0.08, 0.38, tileLuma));
                    float turfAO = clamp(0.76 + 0.26 * hTurf, 0.72, 1.0);
                    float turfMicroAmb = clamp(0.99 - dot(turfBump, u.sun.xyz) * 0.11, 0.88, 1.10);
                    turfAlb *= turfAO * turfMicroAmb * lawnMod * (0.96 + 0.08 * tTone) * (0.96 + 0.08 * tMicro);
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
            // Darker realistic charcoal gravel/asphalt with fine crushed-stone aggregate, subtle
            // worn wheel-path variation, hairline tar-sealed cracks, smooth PBR micro-normals, and
            // noticeably darker grime/wear bands along curb edges (matching HD streetview roads).
            float mpp = max(waterMpp, footprint * 0.7071);
            float wMeso  = 1.0 - smoothstep(0.60, 2.60, mpp);
            float wDet   = 1.0 - smoothstep(0.18, 0.68, mpp);
            // Fine aggregate only appears very close and never at full strength: smooth tarmac.
            float wFine  = (1.0 - smoothstep(0.025, 0.10, mpp)) * 0.6;
            float wMicro = (1.0 - smoothstep(0.010, 0.035, mpp)) * 0.4;
            float eps = clamp(mpp * 1.2, 0.03, 0.30);
            float4 a0 = zuriAsphaltEval(shoreP, wMeso, wDet, wFine, wMicro);
            float au = zuriAsphaltEval(shoreP + float2(eps, 0.0), wMeso, wDet, wFine, wMicro).x;
            float av = zuriAsphaltEval(shoreP + float2(0.0, eps), wMeso, wDet, wFine, wMicro).x;
            // Measure proximity to the asphalt boundary/curb edge using the tile's decal road mask
            float curbGrime = 0.0;
            if (decalLand) {
                // Soft gutter band ~1 m wide: blurred mip taps averaged (no min(), which traced the
                // mask's texel staircase as a jagged dark line).
                constexpr sampler csCurb(filter::linear, mip_filter::linear, address::clamp_to_edge);
                float2 mUV = float2(0.5 / max(u.tile.x, 1.0), 0.5 / max(u.tile.y, 1.0));
                float r1 = 1.2, r2 = 2.4;
                float near4 = 0.25 * (decal.sample(csCurb, duv + float2( mUV.x * r1, 0.0), level(1.5)).r
                                    + decal.sample(csCurb, duv + float2(-mUV.x * r1, 0.0), level(1.5)).r
                                    + decal.sample(csCurb, duv + float2(0.0,  mUV.y * r1), level(1.5)).r
                                    + decal.sample(csCurb, duv + float2(0.0, -mUV.y * r1), level(1.5)).r);
                float mid4 = 0.25 * (decal.sample(csCurb, duv + float2( mUV.x * r2,  mUV.y * r2), level(2.0)).r
                                   + decal.sample(csCurb, duv + float2(-mUV.x * r2,  mUV.y * r2), level(2.0)).r
                                   + decal.sample(csCurb, duv + float2( mUV.x * r2, -mUV.y * r2), level(2.0)).r
                                   + decal.sample(csCurb, duv + float2(-mUV.x * r2, -mUV.y * r2), level(2.0)).r);
                curbGrime = smoothstep(0.02, 0.45, saturate((1.0 - near4) * 0.7 + (1.0 - mid4) * 0.5));
            }
            // Darker cool-charcoal gravel/tarmac with crisp crushed-stone aggregate & dark curb edges
            float3 baseTarmac  = min(albedo, float3(0.135, 0.138, 0.145));
            float3 darkBitumen = baseTarmac * float3(0.76, 0.77, 0.80);
            float3 wornGravel  = baseTarmac * float3(1.12, 1.11, 1.08);
            albedo = mix(darkBitumen, wornGravel, smoothstep(0.24, 0.78, a0.y));
            // Crisp gravel aggregate contrast & quartz mineral specks
            // Smooth, even tarmac: only a gentle tonal drift, faint aggregate and rare dull specks.
            float gravelGrain = 0.965 + 0.07 * a0.x;
            albedo *= gravelGrain;
            albedo = mix(albedo, albedo * float3(1.10, 1.10, 1.08), a0.z * 0.18);
            albedo *= 1.0 - 0.16 * a0.w; // hairline tar-sealed crack
            // Darken softly along the curb edge (gutter grime, rubber/brake dust, dampness)
            albedo *= mix(1.0, 0.80, curbGrime);
            float3 ab = float3((au - a0.x) / eps, (av - a0.x) / eps, 0.0);
            float abLen = length(ab);
            if (abLen > 0.6) ab *= 0.6 / abLen;
            n = normalize(n - ab * 0.10);
            // Satin tarmac: worn tracks smoother (0.62), edges a little rougher (0.82)
            terrainRough = mix(0.62, 0.82, saturate(smoothstep(0.30, 0.80, a0.x) * 0.6 + curbGrime * 0.3));
        } else if (in.shell < -0.5 && !plainWhite && u.shadowColour.y > 0.5) {
            // Road paint actually painted onto the tarmac: inherits the exact asphalt aggregate
            // height, micro-normals, hairline cracks, tire-track wear and aggregate show-through.
            float mpp = max(waterMpp, footprint * 0.7071);
            float wMeso  = 1.0 - smoothstep(0.60, 2.60, mpp);
            float wDet   = 1.0 - smoothstep(0.18, 0.68, mpp);
            float wFine  = (1.0 - smoothstep(0.025, 0.10, mpp)) * 0.65;
            float wMicro = (1.0 - smoothstep(0.010, 0.035, mpp)) * 0.45;
            float eps = clamp(mpp * 1.2, 0.03, 0.30);
            float4 a0 = zuriAsphaltEval(shoreP, wMeso, wDet, wFine, wMicro);
            float au = zuriAsphaltEval(shoreP + float2(eps, 0.0), wMeso, wDet, wFine, wMicro).x;
            float av = zuriAsphaltEval(shoreP + float2(0.0, eps), wMeso, wDet, wFine, wMicro).x;
            // Underlying charcoal tarmac colour for chipped/worn paint show-through
            float3 baseTarmac  = float3(0.115, 0.118, 0.125);
            float3 asphaltCol  = mix(baseTarmac * 0.78, baseTarmac * 1.12, smoothstep(0.24, 0.78, a0.y));
            asphaltCol *= (0.965 + 0.07 * a0.x) * (1.0 - 0.16 * a0.w);
            // Tire-scuff & weathering mask: macro wheel-path wear + fine aggregate pitting
            float macroWear = bakedSoft(shoreP * 0.36 + float2(9.1, -3.4));
            float scuff = bakedSoftHP(shoreP, 3.0, float2(-6.2, 11.7));
            float pit = smoothstep(0.56, 0.86, a0.x) * wFine;
            float wear = saturate(smoothstep(0.42, 0.84, macroWear * 0.62 + scuff * 0.38) * 0.58 + pit * 0.28 + a0.w * 0.75);
            // Subtle rubber/dust grime on the paint surface + aggregate grain
            float3 paintCol = albedo * (0.92 + 0.09 * a0.x) * mix(float3(1.0), float3(0.84, 0.83, 0.81), macroWear * 0.45);
            albedo = mix(paintCol, asphaltCol, wear * 0.72);
            // Conforms to the road's micro-normals so light catches the tarmac grain through the paint
            float3 ab = float3((au - a0.x) / eps, (av - a0.x) / eps, 0.0);
            float abLen = length(ab);
            if (abLen > 0.6) ab *= 0.6 / abLen;
            n = normalize(n - ab * 0.10);
            // Thermoplastic road paint: satin where intact (0.48), rougher where worn down to asphalt (0.76)
            terrainRough = mix(0.48, 0.76, wear);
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
        } else if (!isBuildingFrag && !plainWhite && u.shadowColour.y > 0.5 && (pattern == 30.0 || pattern == 11.0)) {
            // Apply the exact same band-limited terrain turf micro-relief, micro-normals & roughness
            // to golf courses (30) and football pitches (11) while keeping their base colour & mowing
            // stripes, so transitions with surrounding Dar grass blend smoothly without sharp seams.
            float mpp = max(waterMpp, footprint * 0.7071);
            float wMeso  = 1.0 - smoothstep(0.55, 2.40, mpp);
            float wDet   = 1.0 - smoothstep(0.16, 0.62, mpp);
            float wFine  = 1.0 - smoothstep(0.045, 0.17, mpp);
            float wMicro = 1.0 - smoothstep(0.014, 0.055, mpp);
            float eps = clamp(mpp * 0.85, 0.012, 0.26);
            float3 t0 = zuriTurfEval(shoreP, wMeso, wDet, wFine, wMicro);
            float tu = zuriTurfEval(shoreP + float2(eps, 0.0), wMeso, wDet, wFine, wMicro).x;
            float tv = zuriTurfEval(shoreP + float2(0.0, eps), wMeso, wDet, wFine, wMicro).x;
            float hTurf = t0.x;
            float3 turfBump = float3((tu - hTurf) / eps, (tv - hTurf) / eps, 0.0);
            float turfAO = clamp(0.84 + 0.18 * hTurf, 0.80, 1.0);
            float turfMicroAmb = clamp(0.99 - dot(turfBump, u.sun.xyz) * 0.09, 0.90, 1.08);
            albedo *= turfAO * turfMicroAmb * (0.97 + 0.06 * t0.y) * (0.97 + 0.06 * t0.z);
            float3 tangBump = turfBump * 0.30;
            float bLen = length(tangBump);
            if (bLen > 0.75) tangBump *= 0.75 / bLen;
            n = normalize(n - tangBump);
            terrainRough = mix(0.76, 0.88, 1.0 - hTurf);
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
