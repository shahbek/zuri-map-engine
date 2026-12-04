import Foundation
import Metal

/// The map's Metal shaders are compiled from source on the phone. Compiled one after another on the
/// main thread when the map opens, they held the first picture back for many seconds. This cache
/// compiles every library once, all at the same time on background threads as soon as the app
/// starts, and hands the finished library to whoever asks; a caller that arrives while its library
/// is still compiling waits only for that one.
public enum ZuriShaderCache {
    private final class Entry: @unchecked Sendable {
        let done = DispatchSemaphore(value: 0)
        var library: MTLLibrary?
        var error: Error?
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var entries: [String: Entry] = [:]

    /// The library for `source`, compiled once per launch.
    public static func library(_ device: MTLDevice, source: String) throws -> MTLLibrary {
        lock.lock()
        if let entry = entries[source] {
            lock.unlock()
            entry.done.wait(); entry.done.signal()
            if let library = entry.library, library.device === device { return library }
            if let error = entry.error { throw error }
            return try device.makeLibrary(source: source, options: nil)
        }
        let entry = Entry()
        entries[source] = entry
        lock.unlock()
        compile(entry, device: device, source: source)
        if let library = entry.library { return library }
        throw entry.error ?? NSError(domain: "ZuriShaderCache", code: 1)
    }

    private static func compile(_ entry: Entry, device: MTLDevice, source: String) {
        let start = CFAbsoluteTimeGetCurrent()
        do { entry.library = try device.makeLibrary(source: source, options: nil) } catch { entry.error = error }
        let ms = Int((CFAbsoluteTimeGetCurrent() - start) * 1000)
        ZuriPerfLog.log("[Shaders] compiled \(source.utf8.count / 1024) KB in \(ms) ms\(entry.error == nil ? "" : " (failed)")")
        entry.done.signal()
    }

    /// Starts compiling the provided shader sources in parallel on a background queue.
    public static func prewarm(sources: @escaping @Sendable (MTLDevice) -> [String]) {
        DispatchQueue.global(qos: .userInitiated).async {
            guard let device = MTLCreateSystemDefaultDevice() else { return }
            let start = CFAbsoluteTimeGetCurrent()
            let list = sources(device)
            DispatchQueue.concurrentPerform(iterations: list.count) { i in
                _ = try? library(device, source: list[i])
            }
            ZuriPerfLog.launch("all map shaders ready")
            ZuriPerfLog.log("[Shaders] all map shaders ready in \(Int((CFAbsoluteTimeGetCurrent() - start) * 1000)) ms")
        }
    }
}
