import Metal
import simd
#if canImport(MetalFX) && !targetEnvironment(simulator)
import MetalFX
#endif

/// MetalFX behind a small wrapper. The scene and its effects render at the quality preset's internal
/// resolution into `input`; MetalFX then reconstructs the full-resolution picture, which is copied into
/// the drawable. The simulator SDK has no MetalFX, so there `supported` is false and the map shrinks the
/// drawable instead.
///
/// Two modes:
/// - **Temporal** (A14 and later, the default): every frame is rendered with a tiny sub-pixel camera
///   shift (Halton 2,3 jitter, see `ZuriCamera.jitter`). A motion pass turns the resolved depth into
///   per-pixel motion vectors (the map is static, so camera reprojection is exact for everything but
///   the vehicles, which get zero motion: in the chase camera they ride with the view). MetalFX
///   accumulates the jittered frames into a clean, stable, sharper picture: anti-aliasing on thin
///   railings, wires and roof edges that MSAA alone leaves crawling, at a lower internal resolution.
///   After the camera stops, a few more frames converge the still image, then drawing stops again.
/// - **Spatial** (older GPUs, or if the temporal scaler cannot be made): edge-aware upscale only.
@MainActor public final class ZuriUpscaler {
    public static let supported: Bool = {
        #if canImport(MetalFX) && !targetEnvironment(simulator)
        guard let device = MTLCreateSystemDefaultDevice() else { return false }
        return MTLFXSpatialScalerDescriptor.supportsDevice(device)
        #else
        return false
        #endif
    }()

    public static let temporalSupported: Bool = {
        #if canImport(MetalFX) && !targetEnvironment(simulator)
        guard let device = MTLCreateSystemDefaultDevice() else { return false }
        return MTLFXTemporalScalerDescriptor.supportsDevice(device)
        #else
        return false
        #endif
    }()

    /// MetalFX frame interpolation (iOS 26): only alongside the temporal scaler, whose depth and motion
    /// it reuses.
    public static let interpolationSupported: Bool = {
        #if canImport(MetalFX) && !targetEnvironment(simulator)
        guard temporalSupported, #available(iOS 26, *), let device = MTLCreateSystemDefaultDevice() else { return false }
        return MTLFXFrameInterpolatorDescriptor.supportsDevice(device)
        #else
        return false
        #endif
    }()

    /// Frames rendered after the camera stops so the temporal history converges (one Halton cycle).
    public static let settleFrames = 8

    private var key: [Int] = []
    public private(set) var input: MTLTexture?
    private var output: MTLTexture?
    /// Temporal mode: two outputs used in turn, so the previous real frame survives for interpolation.
    private var outputs: [MTLTexture] = []
    private var outputIndex = 0
    /// The real frame finished by the last `encode`, and the one before it (interpolation only).
    private var latest: MTLTexture?
    private var previous: MTLTexture?
    /// Interpolation: its own output texture and the interpolator (iOS 26 type, kept untyped).
    private var interpolated: MTLTexture?
    private var interpolator: AnyObject?
    private var interpolatorFailed = false
    private var device: MTLDevice?
    private var format: MTLPixelFormat = .bgra8Unorm
    private var sizes = (input: (0, 0), output: (0, 0))
    /// Temporal mode only: the resolved depth (written by the main pass) and the motion vectors.
    public private(set) var depth: MTLTexture?
    private var motion: MTLTexture?
    public private(set) var temporal = false
    private var motionPipeline: MTLRenderPipelineState?
    private var frameIndex = 0
    private var stillFrames = 0
    private var resetNext = true
    #if canImport(MetalFX) && !targetEnvironment(simulator)
    private var spatial: MTLFXSpatialScaler?
    private var temporalScaler: MTLFXTemporalScaler?
    #endif

    /// Halton (2, 3) sequence, 8 entries, centred on 0: the pixel offset of each frame's samples.
    private static let halton: [SIMD2<Double>] = (1...8).map { i in
        func h(_ index: Int, _ base: Int) -> Double {
            var f = 1.0, r = 0.0, n = index
            while n > 0 { f /= Double(base); r += f * Double(n % base); n /= base }
            return r
        }
        return SIMD2(h(i, 2) - 0.5, h(i, 3) - 0.5)
    }

    /// Pixel jitter of the frame about to be rendered (zero outside temporal mode).
    public private(set) var pixelJitter = SIMD2<Double>(0, 0)

    /// True while the temporal history still wants frames after the camera stopped.
    public var wantsMoreFrames: Bool { temporal && stillFrames < Self.settleFrames }

    /// Makes (or reuses) the scaler and textures; returns the internal-size texture to render into.
    /// `allowTemporal` false forces the spatial scaler.
    public func prepare(device: MTLDevice, format: MTLPixelFormat, depthFormat: MTLPixelFormat, input inSize: (Int, Int),
                 output outSize: (Int, Int), allowTemporal: Bool) -> MTLTexture? {
        #if canImport(MetalFX) && !targetEnvironment(simulator)
        let wantTemporal = allowTemporal && Self.temporalSupported
        let k = [inSize.0, inSize.1, outSize.0, outSize.1, wantTemporal ? 1 : 0]
        if k != key || (spatial == nil && temporalScaler == nil) {
            key = k
            spatial = nil; temporalScaler = nil; temporal = false
            input = nil; output = nil; depth = nil; motion = nil
            outputs = []; latest = nil; previous = nil; interpolated = nil; interpolator = nil; interpolatorFailed = false
            self.device = device; self.format = format; sizes = (inSize, outSize)
            resetNext = true
            if wantTemporal { makeTemporal(device: device, format: format, depthFormat: depthFormat, inSize, outSize) }
            if !temporal { makeSpatial(device: device, format: format, inSize, outSize) }
        }
        return output != nil ? input : nil
        #else
        return nil
        #endif
    }

    #if canImport(MetalFX) && !targetEnvironment(simulator)
    private func makeTemporal(device: MTLDevice, format: MTLPixelFormat, depthFormat: MTLPixelFormat,
                              _ inSize: (Int, Int), _ outSize: (Int, Int)) {
        if motionPipeline == nil { motionPipeline = Self.makeMotionPipeline(device) }
        guard motionPipeline != nil else { return }
        let d = MTLFXTemporalScalerDescriptor()
        d.inputWidth = inSize.0; d.inputHeight = inSize.1
        d.outputWidth = outSize.0; d.outputHeight = outSize.1
        d.colorTextureFormat = format; d.outputTextureFormat = format
        d.depthTextureFormat = depthFormat
        d.motionTextureFormat = .rg16Float
        d.isAutoExposureEnabled = false
        guard let s = d.makeTemporalScaler(device: device) else { return }
        func tex(_ f: MTLPixelFormat, _ size: (Int, Int), _ usage: MTLTextureUsage) -> MTLTexture? {
            let t = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: f, width: size.0, height: size.1, mipmapped: false)
            t.usage = usage; t.storageMode = .private
            return device.makeTexture(descriptor: t)
        }
        input = tex(format, inSize, s.colorTextureUsage.union(.renderTarget))
        depth = tex(depthFormat, inSize, s.depthTextureUsage.union([.renderTarget, .shaderRead]))
        // Shader-read too: the frame interpolator reads the motion and both real frames.
        motion = tex(.rg16Float, inSize, s.motionTextureUsage.union([.renderTarget, .shaderRead]))
        output = tex(format, outSize, s.outputTextureUsage.union(.shaderRead))
        let second = tex(format, outSize, s.outputTextureUsage.union(.shaderRead))
        guard input != nil, depth != nil, motion != nil, let output, let second else {
            input = nil; depth = nil; motion = nil; self.output = nil
            return
        }
        outputs = [output, second]
        s.isDepthReversed = false
        s.motionVectorScaleX = Float(inSize.0)
        s.motionVectorScaleY = Float(inSize.1)
        temporalScaler = s
        temporal = true
    }

    private func makeSpatial(device: MTLDevice, format: MTLPixelFormat, _ inSize: (Int, Int), _ outSize: (Int, Int)) {
        let d = MTLFXSpatialScalerDescriptor()
        d.inputWidth = inSize.0; d.inputHeight = inSize.1
        d.outputWidth = outSize.0; d.outputHeight = outSize.1
        d.colorTextureFormat = format; d.outputTextureFormat = format
        d.colorProcessingMode = .perceptual
        spatial = d.makeSpatialScaler(device: device)
        if let s = spatial {
            let i = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: inSize.0, height: inSize.1, mipmapped: false)
            i.usage = s.colorTextureUsage.union(.renderTarget); i.storageMode = .private
            let o = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: outSize.0, height: outSize.1, mipmapped: false)
            o.usage = s.outputTextureUsage; o.storageMode = .private
            input = device.makeTexture(descriptor: i)
            output = device.makeTexture(descriptor: o)
        }
    }
    #endif

    /// Starts a frame: picks this frame's jitter and returns it in clip space (NDC) for the camera.
    /// `moving` restarts the settle count; `cut` (a jump, a size change) clears the history.
    public func beginFrame(inputSize: (Int, Int), moving: Bool, cut: Bool) -> SIMD2<Double> {
        guard temporal else { pixelJitter = .zero; return .zero }
        if moving { stillFrames = 0 } else { stillFrames += 1 }
        if cut { resetNext = true }
        frameIndex = (frameIndex + 1) % Self.halton.count
        pixelJitter = Self.halton[frameIndex]
        // Pixel offset (x right, y up in clip space) -> NDC.
        return SIMD2(pixelJitter.x * 2 / Double(max(inputSize.0, 1)), pixelJitter.y * 2 / Double(max(inputSize.1, 1)))
    }

    /// Temporal mode: writes the motion vectors. `reproject` maps this frame's jittered NDC
    /// (x, y, depth, 1) to the previous frame's unjittered clip space; `jitter` is this frame's NDC shift.
    /// `scene` is the resolved colour whose alpha marks vehicles (alpha 0).
    public func encodeMotion(_ commandBuffer: MTLCommandBuffer, reproject: simd_float4x4, jitter: SIMD2<Float>, scene: MTLTexture) {
        guard temporal, let motion, let depth, let motionPipeline else { return }
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = motion
        pass.colorAttachments[0].loadAction = .dontCare
        pass.colorAttachments[0].storeAction = .store
        ZuriPassTimer.time(pass, "motion")
        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: pass) else { return }
        encoder.label = "Zuri motion vectors"
        var u = MotionUniforms(reproject: reproject, jitter: SIMD4(jitter.x, jitter.y, 0, 0))
        encoder.setRenderPipelineState(motionPipeline)
        encoder.setFragmentBytes(&u, length: MemoryLayout<MotionUniforms>.stride, index: 0)
        encoder.setFragmentTexture(depth, index: 0)
        encoder.setFragmentTexture(scene, index: 1)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        encoder.endEncoding()
    }

    /// Upscales `input` and copies the result into `drawable` (same pixel format, full size). With no
    /// drawable the result is only kept (`latest`), for `encodeInterpolated` and `presentLatest`.
    public func encode(_ commandBuffer: MTLCommandBuffer, contentSize: (Int, Int), into drawable: MTLTexture?) {
        #if canImport(MetalFX) && !targetEnvironment(simulator)
        guard let input, var output else { return }
        if temporal, let s = temporalScaler, let depth, let motion {
            if outputs.count == 2 {
                outputIndex = 1 - outputIndex
                output = outputs[outputIndex]
            }
            previous = latest
            latest = output
            if resetNext { previous = nil }
            s.colorTexture = input
            s.depthTexture = depth
            s.motionTexture = motion
            s.outputTexture = output
            s.inputContentWidth = contentSize.0
            s.inputContentHeight = contentSize.1
            // MetalFX takes the jitter in pixels with y down; ours is y up (clip space).
            s.jitterOffsetX = Float(pixelJitter.x)
            s.jitterOffsetY = Float(-pixelJitter.y)
            s.reset = resetNext
            resetNext = false
            s.encode(commandBuffer: commandBuffer)
        } else if let s = spatial {
            s.colorTexture = input
            s.outputTexture = output
            s.inputContentWidth = contentSize.0
            s.inputContentHeight = contentSize.1
            s.encode(commandBuffer: commandBuffer)
        } else {
            return
        }
        if let drawable { copy(commandBuffer, output, to: drawable, label: "Zuri MetalFX present") }
        #endif
    }

    private func copy(_ commandBuffer: MTLCommandBuffer, _ source: MTLTexture, to target: MTLTexture, label: String) {
        guard let blit = commandBuffer.makeBlitCommandEncoder() else { return }
        blit.label = label
        blit.copy(from: source, to: target)
        blit.endEncoding()
    }

    /// The real frame kept by the last `encode(into: nil)`, copied to the screen. Returns false if none.
    public func presentLatest(_ commandBuffer: MTLCommandBuffer, into drawable: MTLTexture) -> Bool {
        guard let latest, latest.width == drawable.width, latest.height == drawable.height else { return false }
        copy(commandBuffer, latest, to: drawable, label: "Zuri held real frame")
        return true
    }

    /// Camera facts the interpolator needs, matching the projection the frame was rendered with.
    public struct InterpolationCamera {
        public var deltaTime: Float
        public var near: Float
        public var far: Float
        public var fieldOfView: Float
        public var aspect: Float
        public init(deltaTime: Float, near: Float, far: Float, fieldOfView: Float, aspect: Float) { self.deltaTime = deltaTime; self.near = near; self.far = far; self.fieldOfView = fieldOfView; self.aspect = aspect }
    }

    /// Frame interpolation: right after `encode(into: nil)`, writes the frame halfway between the
    /// previous real frame and the latest one into `drawable`. The latest real frame is then shown on
    /// the next display refresh with `presentLatest`. Returns false (nothing written) when there is no
    /// previous frame or the interpolator is unavailable; the caller then shows the latest frame itself.
    public func encodeInterpolated(_ commandBuffer: MTLCommandBuffer, camera: InterpolationCamera, into drawable: MTLTexture) -> Bool {
        #if canImport(MetalFX) && !targetEnvironment(simulator)
        guard #available(iOS 26, *), Self.interpolationSupported, temporal,
              let latest, let previous, let depth, let motion else { return false }
        guard let fi = makeInterpolator(), let interpolated else { return false }
        fi.colorTexture = latest
        fi.prevColorTexture = previous
        fi.depthTexture = depth
        fi.motionTexture = motion
        fi.outputTexture = interpolated
        fi.motionVectorScaleX = Float(sizes.input.0)
        fi.motionVectorScaleY = Float(sizes.input.1)
        fi.jitterOffsetX = Float(pixelJitter.x)
        fi.jitterOffsetY = Float(-pixelJitter.y)
        fi.isDepthReversed = false
        fi.deltaTime = camera.deltaTime
        fi.nearPlane = camera.near
        fi.farPlane = camera.far
        fi.fieldOfView = camera.fieldOfView
        fi.aspectRatio = camera.aspect
        fi.shouldResetHistory = false
        fi.encode(commandBuffer: commandBuffer)
        copy(commandBuffer, interpolated, to: drawable, label: "Zuri interpolated frame")
        return true
        #else
        return false
        #endif
    }

    #if canImport(MetalFX) && !targetEnvironment(simulator)
    @available(iOS 26, *)
    private func makeInterpolator() -> MTLFXFrameInterpolator? {
        if let existing = interpolator as? MTLFXFrameInterpolator { return existing }
        guard !interpolatorFailed, let device else { return nil }
        let d = MTLFXFrameInterpolatorDescriptor()
        d.colorTextureFormat = format
        d.outputTextureFormat = format
        d.depthTextureFormat = .depth32Float
        d.motionTextureFormat = .rg16Float
        d.inputWidth = sizes.input.0
        d.inputHeight = sizes.input.1
        d.outputWidth = sizes.output.0
        d.outputHeight = sizes.output.1
        guard let fi = d.makeFrameInterpolator(device: device) else {
            interpolatorFailed = true
            print("[Upscaler] frame interpolator could not be made")
            return nil
        }
        let t = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: sizes.output.0,
                                                         height: sizes.output.1, mipmapped: false)
        t.usage = fi.outputTextureUsage
        t.storageMode = .private
        guard let out = device.makeTexture(descriptor: t) else { interpolatorFailed = true; return nil }
        interpolated = out
        interpolator = fi
        return fi
    }
    #endif

    // MARK: Motion pass

    private struct MotionUniforms {
        var reproject: simd_float4x4
        var jitter: SIMD4<Float>
    }

    private static let motionPipelineLock = NSLock()
    nonisolated(unsafe) private static var cachedMotionPipeline: (device: ObjectIdentifier, state: MTLRenderPipelineState)?

    private static func makeMotionPipeline(_ device: MTLDevice) -> MTLRenderPipelineState? {
        motionPipelineLock.lock(); defer { motionPipelineLock.unlock() }
        let id = ObjectIdentifier(device)
        if let cachedMotionPipeline, cachedMotionPipeline.device == id { return cachedMotionPipeline.state }
        do {
            let library = try ZuriShaderCache.library(device, source: motionSource)
            let d = MTLRenderPipelineDescriptor()
            d.label = "Zuri motion"
            d.vertexFunction = library.makeFunction(name: "zuriMotionVertex")
            d.fragmentFunction = library.makeFunction(name: "zuriMotionFragment")
            d.colorAttachments[0].pixelFormat = .rg16Float
            let state = try ZuriPipelineArchive.shared.makePipeline(device: device, descriptor: d)
            cachedMotionPipeline = (id, state)
            return state
        } catch {
            print("[Upscaler] motion pass disabled: \(error.localizedDescription)")
            return nil
        }
    }

    public nonisolated static let motionSource = """
    #include <metal_stdlib>
    using namespace metal;

    struct MotionU { float4x4 reproject; float4 jitter; };
    struct MotionOut { float4 position [[position]]; };

    vertex MotionOut zuriMotionVertex(uint vid [[vertex_id]]) {
        float2 p = float2(vid == 1 ? 3.0 : -1.0, vid == 2 ? 3.0 : -1.0);
        MotionOut o; o.position = float4(p, 0.0, 1.0); return o;
    }

    // Motion in UV units (MetalFX scales by the texture size), pointing from this frame's position to
    // the previous frame's, both without jitter.
    fragment float2 zuriMotionFragment(MotionOut in [[stage_in]], constant MotionU &u [[buffer(0)]],
                                       depth2d<float> depthTex [[texture(0)]],
                                       texture2d<float> scene [[texture(1)]]) {
        uint2 px = uint2(in.position.xy);
        float2 size = float2(depthTex.get_width(), depthTex.get_height());
        // Vehicles (alpha 0 in the scene) move with their own motion; in the chase camera they ride
        // with the view, so zero is the closest single answer and keeps the car crisp.
        if (scene.read(px * uint2(scene.get_width(), scene.get_height()) / uint2(size), 0).a < 0.02) return float2(0.0);
        float d = depthTex.read(px);
        float2 uv = (float2(px) + 0.5) / size;
        float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
        float4 prev = u.reproject * float4(ndc, d, 1.0);
        if (prev.w <= 1e-6) return float2(0.0);
        float2 prevNdc = prev.xy / prev.w;
        float2 curNdc = ndc - u.jitter.xy;
        float2 delta = prevNdc - curNdc;
        return float2(delta.x * 0.5, -delta.y * 0.5);
    }
    """
    public init() {}
}
