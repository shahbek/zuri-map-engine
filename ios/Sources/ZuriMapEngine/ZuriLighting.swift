import CoreLocation
import Foundation
import Metal
import simd

/// Swift mirror of `BakedResolveUniforms` (same field order).
public nonisolated struct ZuriResolveUniforms {
    public var viewProj: simd_float4x4 = matrix_identity_float4x4
    public var prevViewProj: simd_float4x4 = matrix_identity_float4x4
    public var shadowMatrix: simd_float4x4 = matrix_identity_float4x4
    public var sun: SIMD4<Float> = .zero
    public var sunColour: SIMD4<Float> = .zero
    public var sky: SIMD4<Float> = .zero
    public var prevEye: SIMD4<Float> = .zero
    public var params: SIMD4<Float> = .zero
    public var rt: SIMD4<Float> = .zero
    public init() {}
}

/// One runtime lighting pass handed to the scene's draws (areas and landmarks).
/// - `shadow`: depth only, from the sun, into the shadow map;
/// - `gbuffer`: half resolution eye-relative position, normal and albedo;
/// - `lamps`: night street lamps added into the half-resolution light buffer;
/// - `main`: the normal MSAA pass, which reads the resolved lighting.
public nonisolated struct ZuriLightPass {
    public enum Mode { case main, gbuffer, shadow, lamps }
    public var mode: Mode
    /// Viewport of this pass in pixels (half size for the G-buffer and lamps, the shadow map's size).
    public var viewport: SIMD2<Int>
    /// Scene anchor: every lighting matrix is in this point's local metres.
    public var anchor: CLLocationCoordinate2D
    /// Anchor-local metres -> sun shadow clip.
    public var shadow: simd_double4x4
    public var shadowValid: Bool
    public var buffersValid: Bool
    public var normalBias: Float
    public var depthBias: Float
    /// Main pass: shadow map, G position, resolved B, resolved A, lamp light (fragment textures 2...6).
    public var textures: [MTLTexture]
    public var staticPipeline: MTLRenderPipelineState?
    public var shellPipeline: MTLRenderPipelineState?
    public var instancePipeline: MTLRenderPipelineState?
    public var lampPipeline: MTLRenderPipelineState?
    public var depthState: MTLDepthStencilState?

    /// Offset of a mesh origin (raised by `height`) in anchor-local metres.
    public func offset(of origin: CLLocationCoordinate2D, height: Double = 0) -> SIMD3<Double> {
        let l = DioramaProjection(origin: anchor).local(longitude: origin.longitude, latitude: origin.latitude)
        return SIMD3(l.x, l.y, height)
    }

    /// Mesh-local metres -> shadow clip.
    public func shadowMatrix(origin: CLLocationCoordinate2D, height: Double = 0) -> simd_float4x4 {
        var t = matrix_identity_double4x4
        t.columns.3 = SIMD4(offset(of: origin, height: height), 1)
        return DioramaFrame.float(shadow * t)
    }

    /// Main pass: fills the runtime-lighting uniforms and binds fragment textures 2...6.
    public func bindMain(_ encoder: MTLRenderCommandEncoder, uniforms: inout DioramaBakedUniforms,
                  origin: CLLocationCoordinate2D, height: Double = 0) {
        uniforms.lighting = SIMD4(buffersValid ? 1 : 0, shadowValid ? 1 : 0, normalBias, depthBias)
        uniforms.shadowMatrix = shadowValid ? shadowMatrix(origin: origin, height: height) : matrix_identity_float4x4
        for (k, texture) in textures.prefix(5).enumerated() { encoder.setFragmentTexture(texture, index: 2 + k) }
    }
    public init(mode: Mode, viewport: SIMD2<Int>, anchor: CLLocationCoordinate2D, shadow: simd_double4x4, shadowValid: Bool, buffersValid: Bool, normalBias: Float, depthBias: Float, textures: [MTLTexture], staticPipeline: MTLRenderPipelineState? = nil, shellPipeline: MTLRenderPipelineState? = nil, instancePipeline: MTLRenderPipelineState? = nil, lampPipeline: MTLRenderPipelineState? = nil, depthState: MTLDepthStencilState? = nil) { self.mode = mode; self.viewport = viewport; self.anchor = anchor; self.shadow = shadow; self.shadowValid = shadowValid; self.buffersValid = buffersValid; self.normalBias = normalBias; self.depthBias = depthBias; self.textures = textures; self.staticPipeline = staticPipeline; self.shellPipeline = shellPipeline; self.instancePipeline = instancePipeline; self.lampPipeline = lampPipeline; self.depthState = depthState }
}

/// 1 x 1 stand-ins so every texture slot of the baked fragment is always bound (AR, Mapbox, first frames).
public nonisolated enum ZuriLightingDummies {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var made: (device: ObjectIdentifier, black: MTLTexture, depth: MTLTexture)?

    public static func textures(_ device: MTLDevice) -> (black: MTLTexture, depth: MTLTexture)? {
        lock.lock(); defer { lock.unlock() }
        if let made, made.device == ObjectIdentifier(device) { return (made.black, made.depth) }
        let b = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: 1, height: 1, mipmapped: false)
        b.usage = [.shaderRead]; b.storageMode = .shared
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .depth32Float, width: 1, height: 1, mipmapped: false)
        d.usage = [.shaderRead, .renderTarget]; d.storageMode = .private
        guard let black = device.makeTexture(descriptor: b), let depth = device.makeTexture(descriptor: d) else { return nil }
        var zero: UInt32 = 0
        black.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0, withBytes: &zero, bytesPerRow: 4)
        made = (ObjectIdentifier(device), black, depth)
        return (black, depth)
    }

    /// No runtime lighting: zero lighting uniforms and dummies in fragment textures 2...6.
    public static func bind(_ encoder: MTLRenderCommandEncoder, uniforms: inout DioramaBakedUniforms) {
        uniforms.lighting = .zero
        guard let t = textures(encoder.device) else { return }
        encoder.setFragmentTexture(t.depth, index: 2)
        for k in 3...6 { encoder.setFragmentTexture(t.black, index: k) }
    }
}

/// Zuri's runtime lighting (nothing is baked): a sun shadow map, a half-resolution G-buffer of the
/// detailed areas and landmarks, deferred night lamps and a resolve that works out sun visibility,
/// ambient occlusion and one bounce of indirect light, accumulated over frames. The normal MSAA pass
/// then shades every material with PBR and reads that light (joint-bilateral upsample).
public nonisolated final class ZuriLighting {
    /// Sun shadow map size (4096 on the Max preset).
    public var shadowSize = 2048
    /// Max preset: the G-buffer, lamps and light resolve run at full instead of half resolution.
    public var fullResolution = false
    /// Ultra performance or Plain white mode: only the sun shadow map; the main pass reads it
    /// directly (no G-buffer, resolve, lamp pools or ray tracing).
    public var forwardOnly = false
    /// Plain white map style: builds the shadow map for the high, soft Apple Maps 3D sun instead
    /// of the active lighting mood.
    public var plainWhite = false
    private var shadowTextureSize = 0
    /// Frames the resolve keeps accumulating once the camera is still.
    public static let convergeFrames = 10

    private let device: MTLDevice
    private var gStatic: MTLRenderPipelineState?
    private var gShell: MTLRenderPipelineState?
    private var gInstance: MTLRenderPipelineState?
    private var sStatic: MTLRenderPipelineState?
    private var sShell: MTLRenderPipelineState?
    private var sInstance: MTLRenderPipelineState?
    private var lampPipeline: MTLRenderPipelineState?
    /// Night lamps drawn inside the G-buffer pass (tile-memory read of position and normal), so the
    /// separate lamp pass and its G-buffer reload disappear. Nil where the GPU cannot read its own
    /// attachments (the simulator): the separate lamp pass is used there.
    private var mergedLampPipeline: MTLRenderPipelineState?
    private var lampDepthState: MTLDepthStencilState?
    private var resolvePipeline: MTLRenderPipelineState?
    private var depthState: MTLDepthStencilState?
    private var ok = false

    private var shadowTexture: MTLTexture?
    private var gPos: MTLTexture?
    private var gNormal: MTLTexture?
    private var gAlbedo: MTLTexture?
    private var gDepth: MTLTexture?
    private var lampTexture: MTLTexture?
    private var resolvedB: [MTLTexture] = []
    private var resolvedA: [MTLTexture] = []
    private var current = 0
    private var size = SIMD2<Int>(0, 0)

    private struct AnchorKey: Equatable {
        let latE6: Int64
        let lonE6: Int64
        init(_ c: CLLocationCoordinate2D) {
            latE6 = Int64((c.latitude * 1_000_000).rounded())
            lonE6 = Int64((c.longitude * 1_000_000).rounded())
        }
    }

    private var hasShadow = false
    /// The shadow map in use: the anchor and region it was rendered for. It is kept while the view
    /// stays inside its region (re-expressed when the scene anchor moves to another area), so a pan
    /// no longer redraws every building into it every few frames.
    private var shadowRegion: (anchor: CLLocationCoordinate2D, cx: Double, cy: Double, radius: Double,
                               night: Bool, plainWhite: Bool, sceneKey: String, matrix: simd_double4x4)?
    /// Shadow map renders since launch (frame log).
    public nonisolated(unsafe) static var shadowRenders = 0
    /// Set by the map each frame: the camera is moving. Lighting then takes 4 instead of 8 AO / bounce
    /// samples and the ray tracer skips its AO rays (accumulation restarts in motion anyway).
    public var moving = false
    private var shadowAnchorMatrix = matrix_identity_double4x4
    private var shadowNormalBias: Float = 0.5
    private var shadowDepthBias: Float = 0.001

    private var history: (anchor: AnchorKey, night: Bool, size: SIMD2<Int>, viewProj: simd_double4x4, eye: SIMD3<Double>)?
    private var frameIndex = 0
    private var stillFrames = 0

    /// Ray-traced tier (nil on GPUs without hardware ray tracing or when switched off) and the areas
    /// on screen it traces against, set by the map view each frame.
    public var rayTracing: ZuriRayTracing?
    public var rayTiles: [ZuriRayTracing.Tile] = []
    /// True when the last frame used the ray-traced light.
    public private(set) var rayTraced = false

    /// True while the resolve has not converged on a still camera: the view keeps drawing.
    public var wantsMoreFrames: Bool { ok && stillFrames < Self.convergeFrames }

    public init(device: MTLDevice) {
        self.device = device
        build()
    }

    private func build() {
        guard let library = DioramaBakedShader.library(for: device),
              let vStatic = library.makeFunction(name: "bakedVertex"),
              let vShell = library.makeFunction(name: "bakedShellVertex"),
              let vInstance = library.makeFunction(name: "bakedInstanceVertex"),
              let fG = library.makeFunction(name: "bakedGBufferFragment"),
              let vLamp = library.makeFunction(name: "bakedLampVertex"),
              let fLamp = library.makeFunction(name: "bakedLampFragment"),
              let vFull = library.makeFunction(name: "bakedFullscreenVertex"),
              let fResolve = library.makeFunction(name: "bakedResolveFragment") else {
            print("[Lighting] shaders unavailable"); return
        }
        func state(_ d: MTLRenderPipelineDescriptor) -> MTLRenderPipelineState? {
            do { return try DioramaPipelineCache.shared.state(device: device, descriptor: d) } catch {
                print("[Lighting] pipeline failed: \(error.localizedDescription)"); return nil
            }
        }
        // Merged lamps need framebuffer fetch (Apple GPUs on a device); compiled in its own small
        // library so a compiler without it never breaks the main shaders.
        var fLampMerged: MTLFunction?
        #if !targetEnvironment(simulator)
        if device.supportsFamily(.apple4) {
            do {
                let lib = try ZuriShaderCache.library(device, source: Self.mergedLampSource)
                fLampMerged = lib.makeFunction(name: "bakedLampMergedFragment")
            } catch {
                print("[Lighting] merged lamps unavailable: \(error.localizedDescription)")
            }
        }
        #endif
        if let fLampMerged {
            let m = MTLRenderPipelineDescriptor()
            m.label = "bakedLampMerged"
            m.vertexFunction = vLamp; m.fragmentFunction = fLampMerged
            m.colorAttachments[0].pixelFormat = .rgba32Float
            m.colorAttachments[1].pixelFormat = .rgba8Unorm
            m.colorAttachments[2].pixelFormat = .rgba8Unorm
            for k in 0..<3 { m.colorAttachments[k].writeMask = [] }
            m.colorAttachments[3].pixelFormat = .rgba16Float
            m.colorAttachments[3].isBlendingEnabled = true
            m.colorAttachments[3].sourceRGBBlendFactor = .one
            m.colorAttachments[3].destinationRGBBlendFactor = .one
            m.colorAttachments[3].sourceAlphaBlendFactor = .one
            m.colorAttachments[3].destinationAlphaBlendFactor = .one
            m.depthAttachmentPixelFormat = .depth32Float
            mergedLampPipeline = state(m)
            let ld = MTLDepthStencilDescriptor()
            ld.depthCompareFunction = .always
            ld.isDepthWriteEnabled = false
            lampDepthState = device.makeDepthStencilState(descriptor: ld)
            if mergedLampPipeline == nil || lampDepthState == nil {
                print("[Lighting] merged lamps failed, using the separate lamp pass")
                mergedLampPipeline = nil
            }
        }
        let merged = mergedLampPipeline != nil
        func gbuffer(_ v: MTLFunction) -> MTLRenderPipelineState? {
            let d = MTLRenderPipelineDescriptor()
            d.vertexFunction = v; d.fragmentFunction = fG
            d.colorAttachments[0].pixelFormat = .rgba32Float
            d.colorAttachments[1].pixelFormat = .rgba8Unorm
            d.colorAttachments[2].pixelFormat = .rgba8Unorm
            if merged {
                d.colorAttachments[3].pixelFormat = .rgba16Float
                d.colorAttachments[3].writeMask = []
            }
            d.depthAttachmentPixelFormat = .depth32Float
            return state(d)
        }
        func shadow(_ v: MTLFunction) -> MTLRenderPipelineState? {
            let d = MTLRenderPipelineDescriptor()
            d.vertexFunction = v; d.fragmentFunction = nil
            d.depthAttachmentPixelFormat = .depth32Float
            return state(d)
        }
        gStatic = gbuffer(vStatic); gShell = gbuffer(vShell); gInstance = gbuffer(vInstance)
        sStatic = shadow(vStatic); sShell = shadow(vShell); sInstance = shadow(vInstance)
        let lamp = MTLRenderPipelineDescriptor()
        lamp.vertexFunction = vLamp; lamp.fragmentFunction = fLamp
        lamp.colorAttachments[0].pixelFormat = .rgba16Float
        lamp.colorAttachments[0].isBlendingEnabled = true
        lamp.colorAttachments[0].sourceRGBBlendFactor = .one
        lamp.colorAttachments[0].destinationRGBBlendFactor = .one
        lamp.colorAttachments[0].sourceAlphaBlendFactor = .one
        lamp.colorAttachments[0].destinationAlphaBlendFactor = .one
        lampPipeline = state(lamp)
        let resolve = MTLRenderPipelineDescriptor()
        resolve.vertexFunction = vFull; resolve.fragmentFunction = fResolve
        resolve.colorAttachments[0].pixelFormat = .rgba16Float
        resolve.colorAttachments[1].pixelFormat = .rgba16Float
        resolvePipeline = state(resolve)
        let depth = MTLDepthStencilDescriptor()
        depth.depthCompareFunction = .lessEqual
        depth.isDepthWriteEnabled = true
        depthState = device.makeDepthStencilState(descriptor: depth)
        ok = gStatic != nil && gShell != nil && gInstance != nil && sStatic != nil && sShell != nil && sInstance != nil
            && lampPipeline != nil && resolvePipeline != nil && depthState != nil
        if !ok { print("[Lighting] disabled: a pipeline failed") }
    }

    /// The merged lamp fragment: reads the G-buffer position and normal from tile memory.
    public static let mergedLampSource = """
    #include <metal_stdlib>
    using namespace metal;
    struct BakedLampOut {
        float4 position [[position]];
        float3 centre;
        float radius [[flat]];
        float3 colour [[flat]];
    };
    struct BakedLampMergedOut { float4 light [[color(3)]]; };
    fragment BakedLampMergedOut bakedLampMergedFragment(BakedLampOut in [[stage_in]],
                                                        float4 gp [[color(0)]],
                                                        float4 gn [[color(1)]]) {
        if (gp.w <= 0.0) discard_fragment();
        float3 L = in.centre - gp.xyz;
        float d2 = dot(L, L);
        float r2 = in.radius * in.radius;
        if (d2 >= r2) discard_fragment();
        float3 N = normalize(gn.xyz * 2.0 - 1.0);
        float x2 = d2 / r2;
        float fall = saturate(1.0 - x2 * x2);
        BakedLampMergedOut o;
        o.light = float4(in.colour * (fall * fall / (d2 + 1.0)) * saturate(dot(N, L * rsqrt(max(d2, 1e-6)))), 0.0);
        return o;
    }
    """

    private func texture(_ format: MTLPixelFormat, _ w: Int, _ h: Int, storage: MTLStorageMode = .private,
                         usage: MTLTextureUsage = [.renderTarget, .shaderRead]) -> MTLTexture? {
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: w, height: h, mipmapped: false)
        d.usage = usage; d.storageMode = storage
        return device.makeTexture(descriptor: d)
    }

    private func ensureTargets(_ half: SIMD2<Int>, deferred: Bool) -> Bool {
        if shadowTexture == nil || shadowTextureSize != shadowSize {
            shadowTexture = texture(.depth32Float, shadowSize, shadowSize)
            shadowTextureSize = shadowSize
            hasShadow = false; shadowRegion = nil
        }
        if !deferred {
            if gPos != nil {
                gPos = nil; gNormal = nil; gAlbedo = nil; gDepth = nil
                lampTexture = nil; resolvedB = []; resolvedA = []
                size = SIMD2(0, 0); history = nil
            }
            return shadowTexture != nil
        }
        if half != size || gPos == nil {
            gPos = texture(.rgba32Float, half.x, half.y)
            gNormal = texture(.rgba8Unorm, half.x, half.y)
            gAlbedo = texture(.rgba8Unorm, half.x, half.y)
            gDepth = texture(.depth32Float, half.x, half.y, storage: ZuriGPU.attachmentStorage, usage: .renderTarget)
            lampTexture = texture(.rgba16Float, half.x, half.y)
            resolvedB = (0..<2).compactMap { _ in texture(.rgba16Float, half.x, half.y) }
            resolvedA = (0..<2).compactMap { _ in texture(.rgba16Float, half.x, half.y) }
            size = half
            history = nil
        }
        return shadowTexture != nil && gPos != nil && gNormal != nil && gAlbedo != nil && gDepth != nil
            && lampTexture != nil && resolvedB.count == 2 && resolvedA.count == 2
    }

    /// Forgets the accumulated light (the map was hidden, the scene was emptied).
    public func reset() { history = nil; hasShadow = false; shadowRegion = nil; stillFrames = 0; postInputs = nil; rayTraced = false }

    /// This frame's G-buffer position / normal and its eye-relative view-projection, for post effects.
    public private(set) var postInputs: (gPos: MTLTexture, gNormal: MTLTexture, viewProj: simd_float4x4)?

    /// Encodes the shadow (when the scene or region changed), G-buffer, lamp and resolve passes, and
    /// returns the main pass's lighting. `draw` encodes the areas and landmarks for a pass.
    public func prepare(commandBuffer: MTLCommandBuffer, frame: DioramaFrame, anchor: CLLocationCoordinate2D,
                 centre: CLLocationCoordinate2D, reach: Double, night: Bool, sceneKey: String, targetSize: SIMD2<Int>,
                 draw: (ZuriLightPass, MTLRenderCommandEncoder) -> Void) -> ZuriLightPass? {
        guard ok, targetSize.x > 1, targetSize.y > 1 else { return nil }
        let div = fullResolution ? 1 : 2
        let half = SIMD2(max(1, targetSize.x / div), max(1, targetSize.y / div))
        guard ensureTargets(half, deferred: !forwardOnly), let shadowTexture,
              let dummies = ZuriLightingDummies.textures(device) else { return nil }

        let light = DioramaBakedUniforms.lighting(night: night, plainWhite: plainWhite)
        let sun = simd_normalize(SIMD3<Double>(Double(light.sun.x), Double(light.sun.y), Double(light.sun.z)))
        let anchorKey = AnchorKey(anchor)

        // Sun shadow region: centred on the camera (snapped to 64 m), sized to the focus reach.
        let projection = DioramaProjection(origin: anchor)
        let c = projection.local(longitude: centre.longitude, latitude: centre.latitude)
        let wanted = min(2048, ceil((reach * 1.15 + 40) / 128) * 128)
        // Reuse the current shadow map while the wanted region still fits inside it. In motion a new
        // map is drawn 1.5x larger than needed so the next ~second of panning fits; once still, a map
        // much larger than needed is redrawn tight for full sharpness.
        var reuse = false
        if hasShadow, let region = shadowRegion, region.night == night, region.plainWhite == plainWhite, region.sceneKey == sceneKey {
            let off = DioramaProjection(origin: region.anchor).local(longitude: anchor.longitude, latitude: anchor.latitude)
            let dist = hypot(c.x + off.x - region.cx, c.y + off.y - region.cy)
            let fits = dist + wanted * 0.9 <= region.radius
            let sharpEnough = region.radius <= wanted * (moving ? 2.2 : 1.3)
            if fits && sharpEnough {
                reuse = true
                var t = matrix_identity_double4x4
                t.columns.3 = SIMD4(off.x, off.y, 0, 1)
                shadowAnchorMatrix = region.matrix * t
            }
        }
        let radius = min(2600, moving ? ceil(wanted * 1.5 / 128) * 128 : wanted)
        let cx = (c.x / 32).rounded() * 32, cy = (c.y / 32).rounded() * 32
        var base = MTLRenderPassDescriptor()
        if !reuse {
            let r = simd_normalize(simd_cross(sun, SIMD3(0, 0, 1)))
            let u = simd_cross(sun, r)
            let texel = 2 * radius / Double(shadowSize)
            let centreP = SIMD3(cx, cy, 0)
            let sx = (simd_dot(r, centreP) / texel).rounded() * texel
            let sy = (simd_dot(u, centreP) / texel).rounded() * texel
            var zMin = Double.greatestFiniteMagnitude, zMax = -Double.greatestFiniteMagnitude
            for k in 0..<8 {
                let p = SIMD3(cx + (k & 1 == 0 ? -radius : radius), cy + (k & 2 == 0 ? -radius : radius), k & 4 == 0 ? -20.0 : 250.0)
                let z = simd_dot(sun, p)
                zMin = min(zMin, z); zMax = max(zMax, z)
            }
            zMin -= 10; zMax += 10
            let span = zMax - zMin
            shadowAnchorMatrix = simd_double4x4(rows: [
                SIMD4(r.x / radius, r.y / radius, r.z / radius, -sx / radius),
                SIMD4(u.x / radius, u.y / radius, u.z / radius, -sy / radius),
                SIMD4(-sun.x / span, -sun.y / span, -sun.z / span, zMax / span),
                SIMD4(0, 0, 0, 1),
            ])
            shadowNormalBias = Float(texel * 1.5)
            shadowDepthBias = Float(0.15 / span)
            base.depthAttachment.texture = shadowTexture
            base.depthAttachment.loadAction = .clear
            base.depthAttachment.clearDepth = 1
            base.depthAttachment.storeAction = .store
            ZuriPassTimer.time(base, "shadow")
            if let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: base) {
                encoder.label = "Zuri sun shadow"
                encoder.setDepthBias(0, slopeScale: 1.5, clamp: 0.01)
                let pass = ZuriLightPass(mode: .shadow, viewport: SIMD2(shadowSize, shadowSize), anchor: anchor,
                                         shadow: shadowAnchorMatrix, shadowValid: true, buffersValid: false,
                                         normalBias: shadowNormalBias, depthBias: shadowDepthBias, textures: [],
                                         staticPipeline: sStatic, shellPipeline: sShell, instancePipeline: sInstance,
                                         lampPipeline: nil, depthState: depthState)
                draw(pass, encoder)
                encoder.endEncoding()
                hasShadow = true
                shadowRegion = (anchor, cx, cy, radius, night, plainWhite, sceneKey, shadowAnchorMatrix)
                Self.shadowRenders &+= 1
            }
        }

        if forwardOnly {
            // Ultra performance: the main pass samples the shadow map itself; nothing accumulates.
            history = nil; postInputs = nil; rayTraced = false
            stillFrames = Self.convergeFrames
            return ZuriLightPass(mode: .main, viewport: targetSize, anchor: anchor, shadow: shadowAnchorMatrix,
                                 shadowValid: hasShadow, buffersValid: false, normalBias: shadowNormalBias,
                                 depthBias: shadowDepthBias,
                                 textures: [hasShadow ? shadowTexture : dummies.depth, dummies.black, dummies.black,
                                            dummies.black, dummies.black],
                                 staticPipeline: nil, shellPipeline: nil, instancePipeline: nil, lampPipeline: nil, depthState: nil)
        }

        guard let gPos, let gNormal, let gAlbedo, let gDepth, let lampTexture else { return nil }

        // G-buffer at half resolution.
        base = MTLRenderPassDescriptor()
        for (k, t) in [gPos, gNormal, gAlbedo].enumerated() {
            base.colorAttachments[k].texture = t
            base.colorAttachments[k].loadAction = .clear
            base.colorAttachments[k].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
            base.colorAttachments[k].storeAction = .store
        }
        let merged = mergedLampPipeline != nil
        if merged {
            // Lamp light accumulates in the same pass; stored only at night.
            base.colorAttachments[3].texture = lampTexture
            base.colorAttachments[3].loadAction = .clear
            base.colorAttachments[3].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
            base.colorAttachments[3].storeAction = night ? .store : .dontCare
        }
        base.depthAttachment.texture = gDepth
        base.depthAttachment.loadAction = .clear
        base.depthAttachment.clearDepth = 1
        base.depthAttachment.storeAction = .dontCare
        ZuriPassTimer.time(base, "gbuffer")
        guard let gEncoder = commandBuffer.makeRenderCommandEncoder(descriptor: base) else { return nil }
        gEncoder.label = "Zuri G-buffer"
        var pass = ZuriLightPass(mode: .gbuffer, viewport: half, anchor: anchor, shadow: shadowAnchorMatrix, shadowValid: true,
                                 buffersValid: false, normalBias: shadowNormalBias, depthBias: shadowDepthBias, textures: [],
                                 staticPipeline: gStatic, shellPipeline: gShell, instancePipeline: gInstance,
                                 lampPipeline: merged ? mergedLampPipeline : lampPipeline, depthState: depthState)
        draw(pass, gEncoder)
        if night, merged, let lampDepthState {
            // Night street lamps in the same pass, reading position and normal from tile memory.
            gEncoder.setDepthStencilState(lampDepthState)
            pass.mode = .lamps
            draw(pass, gEncoder)
        }
        gEncoder.endEncoding()

        // Night street lamps, added into the light buffer (GPUs without tile-memory reads).
        if night, !merged {
            base = MTLRenderPassDescriptor()
            base.colorAttachments[0].texture = lampTexture
            base.colorAttachments[0].loadAction = .clear
            base.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
            base.colorAttachments[0].storeAction = .store
            ZuriPassTimer.time(base, "lamps")
            if let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: base) {
                encoder.label = "Zuri lamps"
                encoder.setFragmentTexture(gPos, index: 0)
                encoder.setFragmentTexture(gNormal, index: 1)
                pass.mode = .lamps
                draw(pass, encoder)
                encoder.endEncoding()
            }
        }
        let lamps: MTLTexture = night ? lampTexture : dummies.black

        // Resolve: sun visibility, AO and one bounce, accumulated with the previous frame.
        let transform = frame.transform(origin: anchor)
        let eye = frame.eye(transform: transform, origin: anchor).position
        let eyeD = SIMD3<Double>(Double(eye.x), Double(eye.y), Double(eye.z))
        var toEye = matrix_identity_double4x4
        toEye.columns.3 = SIMD4(eyeD, 1)
        let valid = history.map { $0.anchor == anchorKey && $0.night == night && $0.size == half } ?? false
        // The temporal anti-aliasing jitter shifts every frame slightly: still means still without it.
        let steady = ZuriCamera.unjittered(transform)
        if let h = history, valid, h.viewProj == steady, simd_length(h.eye - eyeD) < 1e-6 {
            stillFrames += 1
        } else {
            stillFrames = 0
        }
        var uniforms = ZuriResolveUniforms()
        uniforms.viewProj = DioramaFrame.float(transform * toEye)
        uniforms.prevViewProj = valid ? DioramaFrame.float(history!.viewProj * toEye) : uniforms.viewProj
        uniforms.shadowMatrix = DioramaFrame.float(shadowAnchorMatrix * toEye)
        uniforms.sun = SIMD4(SIMD3<Float>(sun), night ? 1 : 0)
        uniforms.sunColour = SIMD4(light.sunColour.x, light.sunColour.y, light.sunColour.z, 1)
        uniforms.sky = SIMD4(light.skyColour.x, light.skyColour.y, light.skyColour.z, Float(frameIndex % 64))
        let prevEye = valid ? history!.eye - eyeD : .zero
        uniforms.prevEye = SIMD4(SIMD3<Float>(prevEye), valid ? 1 : 0)
        uniforms.params = SIMD4(Float(half.x), Float(half.y), shadowNormalBias, shadowDepthBias)
        // Ray-traced sun shadow and AO (A17 Pro and later), traced against the areas on screen.
        let traced = rayTracing?.encode(commandBuffer, tiles: rayTiles, anchor: anchor, eye: SIMD3<Float>(eyeD),
                                        sun: SIMD3<Float>(sun), frameIndex: frameIndex, moving: moving,
                                        gPos: gPos, gNormal: gNormal)
        // Switching to (or from) the traced light starts a new accumulation on a still camera.
        if (traced != nil) != rayTraced { stillFrames = 0 }
        rayTraced = traced != nil
        uniforms.rt = SIMD4(traced != nil ? 1 : 0, 0, moving ? 4 : 8, 0)
        let target = current, previous = 1 - current
        base = MTLRenderPassDescriptor()
        base.colorAttachments[0].texture = resolvedB[target]
        base.colorAttachments[1].texture = resolvedA[target]
        for k in 0..<2 {
            base.colorAttachments[k].loadAction = .dontCare
            base.colorAttachments[k].storeAction = .store
        }
        ZuriPassTimer.time(base, "resolve")
        guard let rEncoder = commandBuffer.makeRenderCommandEncoder(descriptor: base), let resolvePipeline else { return nil }
        rEncoder.label = "Zuri light resolve"
        rEncoder.setRenderPipelineState(resolvePipeline)
        rEncoder.setFragmentBytes(&uniforms, length: MemoryLayout<ZuriResolveUniforms>.stride, index: 0)
        rEncoder.setFragmentTexture(gPos, index: 0)
        rEncoder.setFragmentTexture(gNormal, index: 1)
        rEncoder.setFragmentTexture(gAlbedo, index: 2)
        rEncoder.setFragmentTexture(hasShadow ? shadowTexture : dummies.depth, index: 3)
        rEncoder.setFragmentTexture(lamps, index: 4)
        rEncoder.setFragmentTexture(resolvedB[previous], index: 5)
        rEncoder.setFragmentTexture(resolvedA[previous], index: 6)
        rEncoder.setFragmentTexture(traced ?? dummies.black, index: 7)
        rEncoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        rEncoder.endEncoding()
        current = previous
        frameIndex &+= 1
        history = (anchorKey, night, half, steady, eyeD)
        postInputs = (gPos, gNormal, uniforms.viewProj)

        return ZuriLightPass(mode: .main, viewport: targetSize, anchor: anchor, shadow: shadowAnchorMatrix,
                             shadowValid: hasShadow, buffersValid: true, normalBias: shadowNormalBias,
                             depthBias: shadowDepthBias,
                             textures: [hasShadow ? shadowTexture : dummies.depth, gPos, resolvedB[target], resolvedA[target], lamps],
                             staticPipeline: nil, shellPipeline: nil, instancePipeline: nil, lampPipeline: nil, depthState: nil)
    }
}
