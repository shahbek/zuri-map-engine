import Foundation
import Metal
import QuartzCore
import UIKit
#if canImport(MetalFX)
import MetalFX
#endif

/// Engine-wide GPU settings and helpers (skill `references/performance.md`):
/// - 4x MSAA into memoryless attachments (the samples never leave the GPU's tile memory; only the
///   resolved picture is written to the screen), so building edges and road casings stop crawling;
/// - one pipeline archive on disk, so the second launch skips the shader back-end compile;
/// - static geometry moved into private (GPU-only) memory once it is built.
public enum ZuriGPU {
    /// Samples per pixel for every pipeline drawn in the engine's pass, decided at launch. 1 when
    /// MetalFX's temporal scaler is on (it anti-aliases from the jittered frames, so 4x MSAA only cost
    /// fill and bandwidth twice over); 4 otherwise. The `ZuriMSAA` user default (1 or 4) overrides.
    public static let samples: Int = {
        let defaults = UserDefaults.standard
        if defaults.object(forKey: "ZuriMSAA") != nil { return defaults.integer(forKey: "ZuriMSAA") >= 4 ? 4 : 1 }
        guard let device = MTLCreateSystemDefaultDevice(), device.supportsTextureSampleCount(4) else { return 1 }
        let metalFXOn = defaults.object(forKey: "ZuriMetalFX") as? Bool ?? true
        #if canImport(MetalFX) && !targetEnvironment(simulator)
        if metalFXOn && MTLFXTemporalScalerDescriptor.supportsDevice(device) { return 1 }
        #endif
        _ = metalFXOn
        return 4
    }()

    /// Multisampled attachments live only in tile memory on the phone; the simulator has no memoryless
    /// storage, so it keeps them in private memory.
    public static var attachmentStorage: MTLStorageMode {
        #if targetEnvironment(simulator)
        return .private
        #else
        return .memoryless
        #endif
    }

    /// The engine's colour and depth targets for one drawable size.
    public static func makeTargets(device: MTLDevice, width: Int, height: Int, color: MTLPixelFormat,
                            depth: MTLPixelFormat) -> (color: MTLTexture?, depth: MTLTexture?) {
        func make(_ format: MTLPixelFormat, multisampled: Bool) -> MTLTexture? {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: width, height: height, mipmapped: false)
            d.usage = .renderTarget
            d.storageMode = attachmentStorage
            if multisampled { d.textureType = .type2DMultisample; d.sampleCount = samples }
            return device.makeTexture(descriptor: d)
        }
        let msaa = samples > 1
        return (msaa ? make(color, multisampled: true) : nil, make(depth, multisampled: msaa))
    }

    private static let queueLock = NSLock()
    nonisolated(unsafe) private static var cachedQueue: (device: ObjectIdentifier, queue: MTLCommandQueue)?

    /// One shared command queue per Metal device for background uploads, blits and mipmap generation.
    public static func sharedQueue(for device: MTLDevice) -> MTLCommandQueue? {
        queueLock.lock(); defer { queueLock.unlock() }
        let id = ObjectIdentifier(device)
        if let cachedQueue, cachedQueue.device == id { return cachedQueue.queue }
        guard let queue = device.makeCommandQueue() else { return nil }
        cachedQueue = (id, queue)
        return queue
    }

    /// Copies finished, never-rewritten buffers into private storage with one blit and waits for it.
    /// Returns the inputs unchanged if anything fails, so drawing never loses its geometry.
    public static func privateCopies(_ buffers: [MTLBuffer?], device: MTLDevice) -> [MTLBuffer?] {
        guard let queue = sharedQueue(for: device), let commands = queue.makeCommandBuffer(),
              let blit = commands.makeBlitCommandEncoder() else { return buffers }
        var out: [MTLBuffer?] = []
        for buffer in buffers {
            guard let buffer, buffer.length > 0,
                  let copy = device.makeBuffer(length: buffer.length, options: .storageModePrivate) else { out.append(buffer); continue }
            blit.copy(from: buffer, sourceOffset: 0, to: copy, destinationOffset: 0, size: buffer.length)
            copy.label = buffer.label
            out.append(copy)
        }
        blit.endEncoding()
        commands.commit()
        commands.waitUntilCompleted()
        return commands.status == .completed ? out : buffers
    }
}

/// One `MTLBinaryArchive` for every engine and baked-tile pipeline, kept in Caches per app build.
/// The Metal source is still compiled at launch, but the GPU back-end compile (the slow part, and the
/// reason a first tile used to hitch) is read from the archive from the second launch on.
public final class ZuriPipelineArchive: @unchecked Sendable {
    public static let shared = ZuriPipelineArchive()
    private let lock = NSLock()
    private var archive: MTLBinaryArchive?
    private var archiveDevice: UInt64 = 0
    private var dirty = false
    private var observer: NSObjectProtocol?

    private static var url: URL? {
        let build = Bundle.main.infoDictionary?["CFBundleVersion"] as? String ?? "0"
        return FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first?
            .appendingPathComponent("zuri-pipelines-\(build).metallib")
    }

    /// Must be called with the lock held.
    private func archive(for device: MTLDevice) -> MTLBinaryArchive? {
        #if targetEnvironment(simulator)
        return nil
        #else
        if let archive, archiveDevice == device.registryID { return archive }
        let descriptor = MTLBinaryArchiveDescriptor()
        if let url = Self.url, FileManager.default.fileExists(atPath: url.path) { descriptor.url = url }
        var made = try? device.makeBinaryArchive(descriptor: descriptor)
        if made == nil, descriptor.url != nil {
            // A stale or damaged file: start a fresh archive.
            if let url = Self.url { try? FileManager.default.removeItem(at: url) }
            descriptor.url = nil
            made = try? device.makeBinaryArchive(descriptor: descriptor)
        }
        archive = made; archiveDevice = device.registryID
        if observer == nil {
            observer = NotificationCenter.default.addObserver(forName: UIApplication.didEnterBackgroundNotification,
                                                              object: nil, queue: nil) { [weak self] _ in self?.save() }
        }
        return made
        #endif
    }

    /// Makes a pipeline state through the archive (and records it there for the next launch).
    public func makePipeline(device: MTLDevice, descriptor d: MTLRenderPipelineDescriptor) throws -> MTLRenderPipelineState {
        lock.lock(); defer { lock.unlock() }
        let archive = archive(for: device)
        if let archive { d.binaryArchives = [archive] }
        let state = try device.makeRenderPipelineState(descriptor: d)
        if let archive {
            if (try? archive.addRenderPipelineFunctions(descriptor: d)) != nil { dirty = true }
        }
        return state
    }

    /// Writes the archive out (in the background) if anything new was recorded.
    public func save() {
        DispatchQueue.global(qos: .utility).async { [self] in
            lock.lock(); defer { lock.unlock() }
            guard dirty, let archive, let url = Self.url else { return }
            do { try archive.serialize(to: url); dirty = false; print("[ZuriEngine] pipeline archive saved") } catch {
                print("[ZuriEngine] pipeline archive not saved: \(error.localizedDescription)")
            }
        }
    }
}

