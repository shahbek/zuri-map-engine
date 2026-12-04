import Foundation
import Metal

/// Immutable pipeline states are shared across tile hosts; buffers and render targets stay per tile.
/// Only for the diorama's fixed library and vertex layouts (no function constants/descriptors).
public nonisolated final class DioramaPipelineCache: @unchecked Sendable {
    public static let shared = DioramaPipelineCache()
    private let lock = NSLock()
    private var states: [String: MTLRenderPipelineState] = [:]

    public func state(device: MTLDevice, descriptor d: MTLRenderPipelineDescriptor) throws -> MTLRenderPipelineState {
        // Instanced parts are drawn from GPU-encoded indirect command buffers (`DioramaGPUCull`),
        // which inherit the pipeline: every pipeline of that vertex function must allow it.
        // Only when GPU culling is switched on, and never at the cost of the pipeline itself.
        if d.vertexFunction?.name == "bakedInstanceVertex" && DioramaGPUCull.enabled {
            d.supportIndirectCommandBuffers = true
            if let state = try? stateCached(device: device, descriptor: d) { return state }
            print("[Pipeline] indirect drawing unsupported for this pipeline; GPU culling off")
            DioramaGPUCull.disableForLaunch()
            d.supportIndirectCommandBuffers = false
        }
        return try stateCached(device: device, descriptor: d)
    }

    private func stateCached(device: MTLDevice, descriptor d: MTLRenderPipelineDescriptor) throws -> MTLRenderPipelineState {
        var parts = [String(device.registryID), d.vertexFunction?.name ?? "", d.fragmentFunction?.name ?? "",
                     String(d.depthAttachmentPixelFormat.rawValue), String(d.stencilAttachmentPixelFormat.rawValue),
                     String(d.rasterSampleCount), String(d.isAlphaToCoverageEnabled), String(d.isRasterizationEnabled), String(d.supportIndirectCommandBuffers),
                     d.label ?? ""]   // the label separates function-constant variants of one function
        for i in 0..<8 {
            guard let a = d.colorAttachments[i] else { continue }
            parts.append("\(a.pixelFormat.rawValue):\(a.writeMask.rawValue):\(a.isBlendingEnabled):\(a.sourceRGBBlendFactor.rawValue):\(a.destinationRGBBlendFactor.rawValue):\(a.rgbBlendOperation.rawValue):\(a.sourceAlphaBlendFactor.rawValue):\(a.destinationAlphaBlendFactor.rawValue):\(a.alphaBlendOperation.rawValue)")
        }
        let key = parts.joined(separator: "|")
        lock.lock(); defer { lock.unlock() }
        if let existing = states[key] { return existing }
        // Through the shared pipeline archive: from the second launch the GPU compile is read from disk.
        let state = try ZuriPipelineArchive.shared.makePipeline(device: device, descriptor: d)
        states[key] = state
        return state
    }
    public init() {}
}
