import Metal
import simd

/// Night bloom for the baked scenery, drawn after the opaque geometry with depth testing and no depth
/// writes, blended as a screen so overlapping glows can never wash out to white.
///
/// * Lit windows: one light shape per window module (its pane size), instanced over that module's own
///   instances in the tile (`bakedWindowGlowVertex`); unlit windows are dropped on the GPU.
/// * Lamps and landmark panes: an explicit list (three float4 each, `BakedGlow` in the shader).
///
/// Glows lie on their wall at a fixed size in metres, fade out with distance (windows by 800 m, lamps
/// by 1.3 km, where the lit pane alone carries the light) and fade up close so a facade seen from a
/// few metres is not blown out.
public nonisolated final class DioramaBakedGlowDraw: @unchecked Sendable {
    /// One instanced window bloom draw: instance range in the tile's instance buffer, the module's
    /// shape (`DioramaBakedLibrary.Pane.shape`) and conservative bounds.
    public nonisolated struct WindowDraw: Sendable {
        public let first: Int
        public let count: Int
        public let shape: [SIMD4<Float>]
        public let minimum: SIMD3<Float>
        public let maximum: SIMD3<Float>
        public init(first: Int, count: Int, shape: [SIMD4<Float>], minimum: SIMD3<Float>, maximum: SIMD3<Float>) { self.first = first; self.count = count; self.shape = shape; self.minimum = minimum; self.maximum = maximum }
    }

    /// Three float4 per glow: (centre, half width), (facing normal or zero, half height), (colour, spread).
    private let glows: [SIMD4<Float>]
    public var count: Int { glows.count / 3 }

    private var pipeline: MTLRenderPipelineState?
    private var windowPipeline: MTLRenderPipelineState?
    private var depthState: MTLDepthStencilState?
    private var buffer: MTLBuffer?

    public init(glows: [SIMD4<Float>]) {
        self.glows = glows
    }

    /// Display-space orange (glows are screen-blended onto the encoded image, not lit).
    public static let windowColour = SIMD3<Float>(1.0, 0.50, 0.16) * 0.72

    /// A round, camera-facing lamp halo from the bake's (x, y, z, radius) + (colour × intensity) pair.
    public static func lamp(_ pair: (SIMD4<Float>, SIMD4<Float>)) -> [SIMD4<Float>] {
        let strength = min(max(pair.1.x, pair.1.y, pair.1.z) * 0.35, 0.9)
        let colour = SIMD3<Float>(1.0, 0.48, 0.14) * strength
        return [SIMD4(pair.0.x, pair.0.y, pair.0.z, 0), .zero, SIMD4(colour, max(min(pair.0.w, 4), 0.6))]
    }

    /// A lit pane on a wall: centre, outward normal, half size and display-space colour.
    public static func pane(centre: SIMD3<Float>, normal: SIMD3<Float>, half: SIMD2<Float>, colour: SIMD3<Float> = windowColour) -> [SIMD4<Float>] {
        let spread = max(0.6, min(half.x, half.y) * 1.4)
        return [SIMD4(centre, half.x), SIMD4(normal, half.y), SIMD4(colour, spread)]
    }

    public func prepare(device: MTLDevice, library: MTLLibrary, color: MTLPixelFormat, depth: MTLPixelFormat, sampleCount: Int = 1) {
        guard let fragment = library.makeFunction(name: "bakedGlowFragment") else { return }
        func make(_ name: String) -> MTLRenderPipelineState? {
            guard let vertex = library.makeFunction(name: name) else { return nil }
            let d = MTLRenderPipelineDescriptor()
            d.vertexFunction = vertex
            d.fragmentFunction = fragment
            d.colorAttachments[0].pixelFormat = color
            d.colorAttachments[0].isBlendingEnabled = true
            d.colorAttachments[0].rgbBlendOperation = .add
            d.colorAttachments[0].sourceRGBBlendFactor = .one
            d.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceColor
            d.colorAttachments[0].alphaBlendOperation = .add
            d.colorAttachments[0].sourceAlphaBlendFactor = .zero
            d.colorAttachments[0].destinationAlphaBlendFactor = .one
            d.depthAttachmentPixelFormat = depth
            if depth == .depth32Float_stencil8 || depth == .x32_stencil8 { d.stencilAttachmentPixelFormat = depth }
            d.rasterSampleCount = sampleCount
            return try? DioramaPipelineCache.shared.state(device: device, descriptor: d)
        }
        pipeline = make("bakedGlowVertex")
        windowPipeline = make("bakedWindowGlowVertex")
        let depthDescriptor = MTLDepthStencilDescriptor()
        depthDescriptor.depthCompareFunction = .lessEqual
        depthDescriptor.isDepthWriteEnabled = false
        depthState = device.makeDepthStencilState(descriptor: depthDescriptor)
        if count > 0 {
            buffer = glows.withUnsafeBytes { raw in
                raw.baseAddress.flatMap { device.makeBuffer(bytes: $0, length: raw.count, options: .storageModeShared) }
            }
        }
    }

    /// Encodes the explicit glows into an open encoder whose uniforms already describe this frame.
    public func draw(_ encoder: MTLRenderCommandEncoder, uniforms: inout DioramaBakedUniforms) {
        guard let pipeline, let depthState, let buffer, count > 0 else { return }
        encoder.setRenderPipelineState(pipeline)
        encoder.setDepthStencilState(depthState)
        encoder.setVertexBuffer(buffer, offset: 0, index: 0)
        encoder.setVertexBytes(&uniforms, length: MemoryLayout<DioramaBakedUniforms>.stride, index: 1)
        encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4, instanceCount: count)
    }

    /// Encodes the instanced window bloom: one draw per window module over its instance range.
    public func drawWindows(_ encoder: MTLRenderCommandEncoder, uniforms: inout DioramaBakedUniforms, instances: MTLBuffer, draws: [WindowDraw]) {
        guard let windowPipeline, let depthState, !draws.isEmpty else { return }
        encoder.setRenderPipelineState(windowPipeline)
        encoder.setDepthStencilState(depthState)
        encoder.setVertexBytes(&uniforms, length: MemoryLayout<DioramaBakedUniforms>.stride, index: 1)
        for draw in draws where draw.count > 0 && draw.shape.count == 3 {
            var shape = draw.shape
            encoder.setVertexBuffer(instances, offset: draw.first * DioramaBakedTile.instanceStride, index: 0)
            encoder.setVertexBytes(&shape, length: MemoryLayout<SIMD4<Float>>.stride * 3, index: 2)
            encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4, instanceCount: draw.count)
        }
    }

    public func release() {
        pipeline = nil; windowPipeline = nil; depthState = nil; buffer = nil
    }
}
