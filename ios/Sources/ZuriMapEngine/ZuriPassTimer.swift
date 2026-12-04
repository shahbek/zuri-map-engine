import Foundation
import Metal
import QuartzCore

/// GPU time per pass for the performance log: stage-boundary timestamps (Apple GPUs) around each
/// render or compute pass of a map frame, averaged per 5 s window. MetalFX passes cannot carry
/// timestamps; they show up as the part of the frame no pass accounts for ("other").
public enum ZuriPassTimer {
    public final class Frame: @unchecked Sendable {
        public let buffer: MTLCounterSampleBuffer
        public var names: [String] = []
        public var compute: [Bool] = []
        public init(buffer: MTLCounterSampleBuffer) { self.buffer = buffer }
    }

    nonisolated private static let maxPasses = 16
    nonisolated private static let lock = NSLock()
    nonisolated(unsafe) private static var supported: Bool?
    nonisolated(unsafe) private static var counterSet: MTLCounterSet?
    nonisolated(unsafe) private static var pool: [MTLCounterSampleBuffer] = []
    nonisolated(unsafe) private static var made = 0
    nonisolated(unsafe) private static var calibration: (cpu: MTLTimestamp, gpu: MTLTimestamp, at: CFTimeInterval)?
    nonisolated(unsafe) private static var nsPerTick: Double = 1
    // Window totals: per pass name, the summed ms and how many frames ran it.
    nonisolated(unsafe) private static var order: [String] = []
    nonisolated(unsafe) private static var totals: [String: (ms: Double, runs: Int)] = [:]
    nonisolated(unsafe) private static var frames = 0

    /// The frame being encoded (main thread), or nil when timing is unavailable.
    nonisolated(unsafe) public static var current: Frame?

    public static func begin(device: MTLDevice) {
        current = nil
        if supported == nil {
            counterSet = device.counterSets?.first { $0.name == MTLCommonCounterSet.timestamp.rawValue }
            supported = counterSet != nil && device.supportsCounterSampling(.atStageBoundary)
        }
        guard supported == true, let counterSet else { return }
        let now = CACurrentMediaTime()
        if calibration == nil || now - (calibration?.at ?? 0) > 2 {
            let (c, g) = device.sampleTimestamps()
            if let last = calibration, g > last.gpu, c > last.cpu {
                nsPerTick = Double(c - last.cpu) / Double(g - last.gpu)
            }
            calibration = (c, g, now)
        }
        lock.lock()
        var buffer = pool.popLast()
        lock.unlock()
        if buffer == nil, made < 8 {
            let d = MTLCounterSampleBufferDescriptor()
            d.counterSet = counterSet
            d.sampleCount = maxPasses * 4
            d.storageMode = .shared
            d.label = "Zuri pass timer"
            buffer = try? device.makeCounterSampleBuffer(descriptor: d)
            if buffer != nil { made += 1 } else { supported = false }
        }
        if let buffer { current = Frame(buffer: buffer) }
    }

    public static func time(_ pass: MTLRenderPassDescriptor, _ name: String) {
        guard let f = current, f.names.count < maxPasses, let a = pass.sampleBufferAttachments[0] else { return }
        let i = f.names.count * 4
        a.sampleBuffer = f.buffer
        a.startOfVertexSampleIndex = i
        a.endOfVertexSampleIndex = i + 1
        a.startOfFragmentSampleIndex = i + 2
        a.endOfFragmentSampleIndex = i + 3
        f.names.append(name); f.compute.append(false)
    }

    public static func time(_ pass: MTLComputePassDescriptor, _ name: String) {
        guard let f = current, f.names.count < maxPasses, let a = pass.sampleBufferAttachments[0] else { return }
        let i = f.names.count * 4
        a.sampleBuffer = f.buffer
        a.startOfEncoderSampleIndex = i
        a.endOfEncoderSampleIndex = i + 1
        f.names.append(name); f.compute.append(true)
    }

    /// Hands the frame's samples to the command buffer's completion.
    public static func finish(_ commandBuffer: MTLCommandBuffer) {
        guard let f = current else { return }
        current = nil
        commandBuffer.addCompletedHandler { _ in collect(f) }
    }

    nonisolated private static func collect(_ f: Frame) {
        defer { lock.lock(); pool.append(f.buffer); lock.unlock() }
        guard !f.names.isEmpty,
              let data = try? f.buffer.resolveCounterRange(0..<(f.names.count * 4)) else { return }
        let stamps: [UInt64] = data.withUnsafeBytes { raw in
            Array(raw.bindMemory(to: MTLCounterResultTimestamp.self).map(\.timestamp))
        }
        lock.lock(); defer { lock.unlock() }
        let scale = nsPerTick / 1_000_000
        var seen = Set<String>()
        for (k, name) in f.names.enumerated() {
            let s = Array(stamps[(k * 4)..<min(k * 4 + 4, stamps.count)])
            let valid = { (v: UInt64) in v != MTLCounterErrorValue && v != 0 }
            let starts = (f.compute[k] ? [s.first] : [s.first, s.count > 2 ? s[2] : nil]).compactMap { $0 }.filter(valid)
            let ends = (f.compute[k] ? [s.count > 1 ? s[1] : nil] : [s.count > 1 ? s[1] : nil, s.count > 3 ? s[3] : nil])
                .compactMap { $0 }.filter(valid)
            guard let a = starts.min(), let b = ends.max(), b > a else { continue }
            let ms = Double(b - a) * scale
            guard ms < 1000 else { continue }
            if totals[name] == nil { order.append(name) }
            var t = totals[name] ?? (0, 0)
            t.ms += ms
            if !seen.contains(name) { t.runs += 1; seen.insert(name) }
            totals[name] = t
        }
        frames += 1
    }

    /// " | passes main 21.3, gbuffer 9.1, shadow 14.0 x9 ..." for the window, then resets. `gpuMean` is
    /// the window's mean frame GPU time, to show what no timed pass covers (MetalFX, blits).
    public static func summary(gpuMean: Double) -> String {
        lock.lock(); defer { lock.unlock() }
        guard frames > 0, !order.isEmpty else { return "" }
        var parts: [String] = []
        var perFrame = 0.0
        for name in order {
            guard let t = totals[name], t.runs > 0 else { continue }
            let avg = t.ms / Double(t.runs)
            perFrame += t.ms / Double(frames)
            parts.append(t.runs < frames ? String(format: "%@ %.1f x%d", name, avg, t.runs) : String(format: "%@ %.1f", name, avg))
        }
        parts.append(String(format: "other %.1f", max(0, gpuMean - perFrame)))
        order.removeAll(); totals.removeAll(); frames = 0
        return " | passes ms " + parts.joined(separator: ", ")
    }
}
