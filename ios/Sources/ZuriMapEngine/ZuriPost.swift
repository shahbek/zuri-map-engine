import Metal
import simd

/// Subtle post-processing in one fullscreen pass after the scene: bloom, minimal tilt-shift, depth of
/// field and screen-space reflections on water (both from the half-resolution G-buffer), and a
/// neighbourhood-clamped temporal blend. The MSAA scene resolves into a mipmapped texture whose
/// mips are the blur source, so every effect costs a few texture reads per pixel.
@MainActor public final class ZuriPost {
    public struct Inputs {
        public var gPos: MTLTexture
        public var gNormal: MTLTexture
        /// Eye-relative position -> clip, this frame (the G-buffer's own matrix).
        public var viewProj: simd_float4x4
        public init(gPos: MTLTexture, gNormal: MTLTexture, viewProj: simd_float4x4) { self.gPos = gPos; self.gNormal = gNormal; self.viewProj = viewProj }
    }

    private struct Uniforms {
        var viewProj = matrix_identity_float4x4
        /// x night, y tilt-shift strength, z focus distance (0: no DoF / SSR inputs), w SSR on
        var a = SIMD4<Float>(repeating: 0)
        /// x history valid, y bloom strength, z bloom threshold, w history weight
        var b = SIMD4<Float>(repeating: 0)
        /// Quality preset: x depth of field on, y wet streets on, z water reflections on, w unused
        var q = SIMD4<Float>(repeating: 1)
        /// Lighting-mood grade: xyz shadow tint, w contrast; xyz highlight tint, w saturation;
        /// x vignette, y exposure.
        var g0 = SIMD4<Float>(0.95, 0.99, 1.05, 0.2)
        var g1 = SIMD4<Float>(1.05, 1.0, 0.94, 1.04)
        var g2 = SIMD4<Float>(0.28, 1, 0, 0)
        /// Cinematic atmosphere (`ZuriLightingMood.atmosphere`): h1.w 1 turns on aerial haze on the
        /// tiles, emitter-only bloom and neutral-protecting saturation. c: x camera distance (m).
        var h0 = SIMD4<Float>(repeating: 0)
        var h1 = SIMD4<Float>(repeating: 0)
        var h2 = SIMD4<Float>(repeating: 0)
        var c = SIMD4<Float>(repeating: 0)
    }

    /// Effects switched by the quality preset (Settings > Developer).
    public var quality: ZuriQuality = .max
    /// True while MetalFX's temporal scaler accumulates frames: the post then keeps no history of its own.
    public var externalTemporal = false

    private let device: MTLDevice
    private var pipeline: MTLRenderPipelineState?
    private var pipelineSingle: MTLRenderPipelineState?
    public private(set) var scene: MTLTexture?
    private var history: [MTLTexture] = []
    private var current = 0
    private var historyValid = false
    private var size = SIMD2<Int>(0, 0)
    private var format: MTLPixelFormat = .bgra8Unorm
    private var dummy: MTLTexture?
    private let passDescriptor = MTLRenderPassDescriptor()

    public init?(device: MTLDevice, format: MTLPixelFormat) {
        self.device = device
        self.format = format
        do {
            let library = try ZuriShaderCache.library(device, source: Self.source)
            let vert = library.makeFunction(name: "zuriPostVertex")
            let d = MTLRenderPipelineDescriptor()
            d.vertexFunction = vert
            d.fragmentFunction = library.makeFunction(name: "zuriPostFragment")
            d.colorAttachments[0].pixelFormat = format
            d.colorAttachments[1].pixelFormat = format
            pipeline = try ZuriPipelineArchive.shared.makePipeline(device: device, descriptor: d)

            let s = MTLRenderPipelineDescriptor()
            s.vertexFunction = vert
            s.fragmentFunction = library.makeFunction(name: "zuriPostFragmentSingle")
            s.colorAttachments[0].pixelFormat = format
            pipelineSingle = try ZuriPipelineArchive.shared.makePipeline(device: device, descriptor: s)
        } catch {
            print("[Post] disabled: \(error.localizedDescription)")
            return nil
        }
        dummy = ZuriLightingDummies.textures(device)?.black
    }

    private var usesInternalTemporal: Bool { !externalTemporal && quality.temporal }

    /// Makes the scene (and history, when internal temporal blending is active) targets for a drawable size.
    public func target(width: Int, height: Int, format: MTLPixelFormat) -> MTLTexture? {
        if size.x != width || size.y != height || scene == nil || self.format != format {
            let levels = min(6, Int(log2(Double(max(width, height)))) + 1)
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: width, height: height, mipmapped: true)
            d.mipmapLevelCount = levels
            d.usage = [.renderTarget, .shaderRead]; d.storageMode = .private
            scene = device.makeTexture(descriptor: d)
            history = []
            historyValid = false
            size = SIMD2(width, height)
            self.format = format
        }
        if usesInternalTemporal {
            if history.count != 2 {
                let h = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: width, height: height, mipmapped: false)
                h.usage = [.renderTarget, .shaderRead]; h.storageMode = .private
                history = (0..<2).compactMap { _ in device.makeTexture(descriptor: h) }
                historyValid = false
            }
            return history.count == 2 ? scene : nil
        } else if !history.isEmpty {
            history = []
            historyValid = false
        }
        return scene
    }

    public func invalidateHistory() { historyValid = false }

    /// Mipmaps the scene and writes the final picture into `drawable` (and the next history when used).
    public func encode(_ commandBuffer: MTLCommandBuffer, output drawable: MTLTexture, night: Bool, plainWhite: Bool = false,
                zoom: Double, focusDistance: Double, moving: Bool, inputs: Inputs?) {
        guard let scene, let dummy else { return }
        let keepHistory = usesInternalTemporal
        if keepHistory && history.count != 2 {
            let h = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: size.x, height: size.y, mipmapped: false)
            h.usage = [.renderTarget, .shaderRead]; h.storageMode = .private
            history = (0..<2).compactMap { _ in device.makeTexture(descriptor: h) }
            historyValid = false
        }
        guard let activePipeline = keepHistory ? pipeline : pipelineSingle else { return }
        if keepHistory && history.count != 2 { return }
        let plain = plainWhite && !night
        let needsMips = !plain && (
            quality.tiltShift > 0
            || quality.bloom > 0
            || (inputs != nil && (quality.depthOfField || quality.waterReflections || (night && quality.wetStreets)))
        )
        if needsMips, let blit = commandBuffer.makeBlitCommandEncoder() {
            blit.label = "Zuri post mips"
            blit.generateMipmaps(for: scene)
            blit.endEncoding()
        }
        let next = 1 - current
        let pass = passDescriptor
        pass.colorAttachments[0].texture = drawable
        pass.colorAttachments[0].loadAction = .dontCare
        pass.colorAttachments[0].storeAction = .store
        if keepHistory {
            pass.colorAttachments[1].texture = history[next]
            pass.colorAttachments[1].loadAction = .dontCare
            pass.colorAttachments[1].storeAction = .store
        } else {
            pass.colorAttachments[1].texture = nil
        }
        ZuriPassTimer.time(pass, "post")
        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: pass) else { return }
        encoder.label = "Zuri post"
        // The history has no reprojection, so any camera motion would leave faint copies of lights and
        // reflections behind (the "stuck" ghosts). Moving frames use no history at all; it restarts
        // from a clean frame once the camera is still.
        if moving || !keepHistory { historyValid = false }
        var u = Uniforms()
        // Tilt-shift: only at city zooms, fading in from 13 and out past 17.5; disabled in Plain white mode.
        let city = smooth(12.0, 13.5, zoom) * (1 - smooth(18.5, 19.5, zoom))
        let hasInputs = !plain && inputs != nil
        u.a = SIMD4(night ? 1 : 0, plain ? 0 : Float(city * 0.8 * quality.tiltShift), hasInputs ? Float(focusDistance) : 0, hasInputs ? 1 : 0)
        let histW: Float = moving || !keepHistory ? 0.0 : 0.35
        u.b = SIMD4(keepHistory && historyValid ? 1 : 0, plain ? 0 : Float((night ? 0.85 : 0.2) * quality.bloom), night ? 0.5 : 0.85, histW)
        let grade = plain ? ZuriLightingMood.plainWhiteGrade : ZuriLightingMood.active(night: u.a.x > 0.5).grade
        u.g0 = SIMD4(grade.shadow, grade.contrast)
        u.g1 = SIMD4(grade.light, grade.saturation)
        u.g2 = SIMD4(grade.vignette, grade.exposure, 0, 0)
        if plain {
            u.h0 = .zero; u.h1 = .zero; u.h2 = .zero
        } else {
            let atmosphere = ZuriLightingMood.atmosphere(night: u.a.x > 0.5)
            u.h0 = atmosphere.0; u.h1 = atmosphere.1; u.h2 = atmosphere.2
        }
        u.c = SIMD4(Float(focusDistance), 0, 0, 0)
        if !plain, let look = ZuriLightingMood.active(night: u.a.x > 0.5).look {
            // Bloom only on real emitters (lamps, signs, sun glints, wet roads): a high threshold.
            u.b.y = look.bloomStrength * Float(quality.bloom)
            u.b.z = look.bloomThreshold
        }
        u.q = plain ? .zero : SIMD4(quality.depthOfField ? 1 : 0, quality.wetStreets ? 1 : 0, quality.waterReflections ? 1 : 0, quality.fineReflections ? 1 : 0)
        if hasInputs, let inputs { u.viewProj = inputs.viewProj }
        encoder.setRenderPipelineState(activePipeline)
        encoder.setFragmentBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 0)
        encoder.setFragmentTexture(scene, index: 0)
        encoder.setFragmentTexture(keepHistory ? history[current] : dummy, index: 1)
        encoder.setFragmentTexture(inputs?.gPos ?? dummy, index: 2)
        encoder.setFragmentTexture(inputs?.gNormal ?? dummy, index: 3)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        encoder.endEncoding()
        if keepHistory {
            current = next
            historyValid = true
        }
    }

    private func smooth(_ a: Double, _ b: Double, _ x: Double) -> Double {
        let t = min(max((x - a) / (b - a), 0), 1)
        return t * t * (3 - 2 * t)
    }

    // Note: no variable may be named with a reserved MSL word (kernel, vertex, fragment, device, constant).
    public static let source = """
    #include <metal_stdlib>
    using namespace metal;

    struct PostU { float4x4 viewProj; float4 a; float4 b; float4 q; float4 g0; float4 g1; float4 g2;
                   float4 h0; float4 h1; float4 h2; float4 c; };

    \(ZuriLightingMood.msl)
    struct PostOut { float4 position [[position]]; float2 uv; };
    struct PostColours { float4 screen [[color(0)]]; float4 next [[color(1)]]; };

    vertex PostOut zuriPostVertex(uint vid [[vertex_id]]) {
        float2 p = float2(vid == 1 ? 3.0 : -1.0, vid == 2 ? 3.0 : -1.0);
        PostOut o; o.position = float4(p, 0.0, 1.0); o.uv = float2(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5); return o;
    }

    static inline float3 zuriPostShade(PostOut in, constant PostU &u,
                                       texture2d<float> scene, texture2d<float> past,
                                       texture2d<float> gPos, texture2d<float> gNormal,
                                       bool useHistory, thread float3 &outUngraded) {
        constexpr sampler ls(filter::linear, mip_filter::linear, address::clamp_to_edge);
        constexpr sampler ns(filter::nearest, address::clamp_to_edge);   // 32-bit float: no filtering
        float2 uv = in.uv;
        uint2 px = uint2(in.position.xy);
        float4 raw4 = scene.read(px, 0);
        float3 c = raw4.rgb;
        // Vehicles write alpha 0: they are not in the G-buffer, so no reflection / wet-street pass may
        // paint the buildings or street behind them onto their bodies.
        bool vehicle = raw4.a < 0.02;

        // Depth of field + tilt-shift: one blur amount, read from the scene's mips.
        float blur = u.a.y * smoothstep(0.15, 0.5, abs(uv.y - 0.5));
        float4 P = float4(0.0);
        if (u.a.z > 0.0) {
            P = gPos.sample(ns, uv, level(0.0));
            if (u.q.x < 0.5) {
                // Preset without focus blur: tilt-shift only.
            } else if (P.w > 0.0) {
                float off = abs(P.w - u.a.z) / u.a.z;
                blur = max(blur, smoothstep(0.45, 1.8, off) * 0.85);
            } else {
                blur = max(blur, u.a.y * 0.6);
            }
        }
        if (blur > 0.02) {
            float lod = min(blur * 3.0, 3.0);
            float2 px1 = exp2(lod) / float2(scene.get_width(), scene.get_height());
            float3 soft = (scene.sample(ls, uv + float2(px1.x, 0.0) * 0.7, level(lod)).rgb + scene.sample(ls, uv - float2(px1.x, 0.0) * 0.7, level(lod)).rgb
                         + scene.sample(ls, uv + float2(0.0, px1.y) * 0.7, level(lod)).rgb + scene.sample(ls, uv - float2(0.0, px1.y) * 0.7, level(lod)).rgb) * 0.25;
            c = mix(c, soft, saturate(blur * 1.5));
        }

        // Sample G-buffer normal once when SSR or wet streets can read it.
        bool wantSSR = !vehicle && u.a.w > 0.5 && u.q.z > 0.5 && P.w > 0.0;
        bool wantWet = !vehicle && u.a.x > 0.5 && u.q.y > 0.5 && P.w > 0.0 && P.w < 900.0;
        float4 gNorm = (wantSSR || wantWet) ? gNormal.sample(ns, uv, level(0.0)) : float4(0.0);

        // Screen-space reflections on water (G-buffer normal alpha 0.5) and glass panes (alpha 0.25):
        // short march; glass mirrors the neighbouring buildings and street like real coated glass.
        if (wantSSR) {
            float flag = gNorm.a;
            bool isWater = abs(flag - 0.5) < 0.04;
            bool isGlass = abs(flag - 0.25) < 0.04;
            if (isWater || isGlass) {
                float3 V = P.xyz / P.w;
                // The G-buffer carries the warped water normal: reflections ripple with the surface.
                float3 Nw = normalize(gNorm.xyz * 2.0 - 1.0);
                if (isWater) Nw = normalize(mix(float3(0.0, 0.0, 1.0), Nw, 0.6));
                float3 R = reflect(V, Nw);
                if (R.z > (isGlass ? -0.6 : 0.02)) {
                    float t = max(P.w * 0.02, 1.0);
                    // Max: 24 finer steps (about the same reach) instead of 10 coarse ones.
                    int steps = u.q.w > 0.5 ? 24 : 10;
                    float grow = u.q.w > 0.5 ? 1.17 : 1.45;
                    float4 cP = u.viewProj * float4(P.xyz, 1.0);
                    float4 cR = u.viewProj * float4(R, 0.0);
                    for (int i = 0; i < steps; i++) {
                        float4 cq = cP + cR * t;
                        if (cq.w <= 1e-3) break;
                        float2 suv = float2(cq.x / cq.w * 0.5 + 0.5, 0.5 - cq.y / cq.w * 0.5);
                        if (suv.x < 0.0 || suv.y < 0.0 || suv.x > 1.0 || suv.y > 1.0) break;
                        float S = gPos.sample(ns, suv, level(0.0)).w;
                        float behind = length(P.xyz + R * t) - S;
                        if (S > 0.0 && behind > 0.2 && behind < t * 0.6 + 2.0) {
                            if (scene.sample(ns, suv, level(0.0)).a < 0.02) break;   // never mirror a vehicle's hole
                            float fnv = 1.0 - saturate(dot(-V, Nw)); float fnv2 = fnv * fnv;
                            float fres = (isGlass ? 0.2 : 0.02) + (isGlass ? 0.8 : 0.98) * (fnv2 * fnv2 * fnv);
                            float edge = smoothstep(0.0, 0.08, min(min(suv.x, suv.y), min(1.0 - suv.x, 1.0 - suv.y)));
                            float fadeT = 1.0 - smoothstep(0.6, 1.0, float(i) / float(steps));
                            float amount = isGlass ? saturate(0.15 + fres) * 0.55 : saturate(0.25 + fres * 0.6) * 0.6;
                            float3 hit;
                            if (isGlass && u.a.x > 0.5) {
                                // Night glass: lit windows and lamps of the neighbours no longer splash
                                // across whole facades; a dim, blurred, capped reflection only.
                                hit = min(scene.sample(ls, suv, level(1.5)).rgb, c + 0.06);
                                amount *= 0.3;
                            } else {
                                hit = scene.sample(ls, suv, level(isGlass ? 0.0 : 0.5)).rgb;
                            }
                            c = mix(c, hit, amount * edge * fadeT);
                            break;
                        }
                        t *= grow;
                    }
                }
            }
        }

        // Night wet streets: roads (normal alpha 0.75) mirror the lights above them with a vertical
        // smear, like asphalt after rain. Three taps up the screen along the reflection.
        if (wantWet) {
            float flag = gNorm.a;
            if (abs(flag - 0.75) < 0.04) {
                float3 V = P.xyz / P.w;
                float3 R = reflect(V, float3(0.0, 0.0, 1.0));
                float fnv = 1.0 - saturate(-V.z); float fnv2 = fnv * fnv;
                float fres = 0.04 + 0.96 * (fnv2 * fnv2 * fnv);
                float3 acc = float3(0.0);
                float t = max(P.w * 0.08, 4.0);
                float4 cP = u.viewProj * float4(P.xyz, 1.0);
                float4 cR = u.viewProj * float4(R, 0.0);
                for (int i = 0; i < 3; i++) {
                    float4 cq = cP + cR * t;
                    if (cq.w <= 1e-3) break;
                    float2 suv = float2(cq.x / cq.w * 0.5 + 0.5, 0.5 - cq.y / cq.w * 0.5);
                    if (suv.x < 0.0 || suv.y < 0.0 || suv.x > 1.0 || suv.y > 1.0) break;
                    float3 s = scene.sample(ls, suv, level(1.0)).rgb;
                    // Only real light sources mirror (lamps, lit windows), never walls or roofs.
                    acc += max(s - 0.7, float3(0.0)) * 2.0;
                    t *= 1.8;
                }
                c += acc * (0.25 + fres) * 0.28 * (1.0 - smoothstep(500.0, 900.0, P.w));
            }
        }

        // Cinematic aerial perspective on the detailed city: near buildings stay crisp and saturated,
        // distant districts lose contrast toward the horizon colour of their bearing (the overview city,
        // globe ground and sky use the same function, so nothing seams where they meet).
        bool cine = u.h1.w > 0.5;
        if (cine && !vehicle && P.w > 0.0) {
            c = zuriCineHaze(c, P.xyz, u.c.x, u.h0, u.h1, u.h2);
        }

        // Bloom: soft-knee threshold on luminance over mips 2-5, so lit windows, lamps and sunlit
        // highlights glow visibly. Threshold the sharp picture once (mip 1) outside the loop.
        if (u.b.y > 1e-4) {
            float3 glow = float3(0.0);
            float wsum[4] = { 0.35, 0.3, 0.2, 0.15 };
            float maxLod = float(scene.get_num_mip_levels() - 1);
            float3 sharp = scene.sample(ls, uv, level(1.0)).rgb;
            float lumSharp = dot(sharp, float3(0.2126, 0.7152, 0.0722));
            for (int m = 0; m < 4; m++) {
                float lod = min(float(m + 2), maxLod);
                float3 s = scene.sample(ls, uv, level(lod)).rgb;
                float lumB = dot(s, float3(0.2126, 0.7152, 0.0722));
                float knee = smoothstep(u.b.z - 0.1, u.b.z + 0.25, max(lumSharp, lumB * 1.1));
                glow += max(s - u.b.z * 0.6, float3(0.0)) * knee * wsum[m];
            }
            c += glow * u.b.y;
        }

        // Temporal stabilisation: history clamped to this pixel's neighbourhood, then blended.
        float3 out_ = c;
        if (useHistory && u.b.x > 0.5) {
            uint2 sz = uint2(scene.get_width(), scene.get_height());
            float3 raw = raw4.rgb;
            float3 lo = raw, hi = raw;
            for (int j = 0; j < 4; j++) {
                int2 o = int2(j == 0 ? 1 : (j == 1 ? -1 : 0), j == 2 ? 1 : (j == 3 ? -1 : 0));
                uint2 q = uint2(clamp(int2(px) + o, int2(0), int2(sz) - 1));
                float3 n = scene.read(q, 0).rgb;
                lo = min(lo, n); hi = max(hi, n);
            }
            float3 shift = c - raw;   // the effects above, so history is clamped in the same space
            float3 h = clamp(past.read(px).rgb, lo + shift, hi + shift);
            out_ = mix(c, h, u.b.w);
        }
        outUngraded = out_;
        // Cinematic grade (screen only, history stays ungraded): filmic contrast, warm highlights,
        // cool shadows (teal / orange at night) and a soft vignette.
        // Tints, contrast, saturation, vignette and exposure come from the lighting mood.
        float3 g = saturate(out_ * u.g2.y);
        float lum = dot(g, float3(0.2126, 0.7152, 0.0722));
        g *= mix(u.g0.xyz, u.g1.xyz, smoothstep(0.15, 0.75, lum));
        g = saturate(g);
        g = mix(g, g * g * (3.0 - 2.0 * g), u.g0.w);
        if (cine) {
            // Stylised saturation on coloured surfaces only: roads, neutral architecture and skin-like
            // hues keep their own.
            float chroma = max(g.r, max(g.g, g.b)) - min(g.r, min(g.g, g.b));
            float hue = (g.g - g.b) / max(g.r - g.b, 1e-4);
            float skin = (g.r > g.g && g.g > g.b) ? smoothstep(0.15, 0.35, hue) * (1.0 - smoothstep(0.65, 0.85, hue)) : 0.0;
            float sat = mix(1.0, u.g1.w, smoothstep(0.04, 0.22, chroma) * (1.0 - 0.7 * skin));
            g = mix(float3(lum), g, sat);
        } else {
            g = mix(float3(lum), g, u.g1.w);
        }
        float2 vq = uv - 0.5;
        g *= 1.0 - dot(vq, vq) * u.g2.x;
        return saturate(g);
    }

    fragment PostColours zuriPostFragment(PostOut in [[stage_in]], constant PostU &u [[buffer(0)]],
                                          texture2d<float> scene [[texture(0)]],
                                          texture2d<float> past [[texture(1)]],
                                          texture2d<float> gPos [[texture(2)]],
                                          texture2d<float> gNormal [[texture(3)]]) {
        float3 ungraded;
        float3 graded = zuriPostShade(in, u, scene, past, gPos, gNormal, true, ungraded);
        PostColours o;
        o.next = float4(saturate(ungraded), 1.0);
        o.screen = float4(graded, 1.0);
        return o;
    }

    fragment float4 zuriPostFragmentSingle(PostOut in [[stage_in]], constant PostU &u [[buffer(0)]],
                                           texture2d<float> scene [[texture(0)]],
                                           texture2d<float> past [[texture(1)]],
                                           texture2d<float> gPos [[texture(2)]],
                                           texture2d<float> gNormal [[texture(3)]]) {
        float3 ungraded;
        float3 graded = zuriPostShade(in, u, scene, past, gPos, gNormal, false, ungraded);
        return float4(graded, 1.0);
    }
    """
}
