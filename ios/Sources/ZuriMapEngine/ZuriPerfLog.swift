import Foundation
import UIKit

/// The map's performance lines ([ZuriFPS] and heat changes), also kept in a small file on the phone so
/// they can be shared from Settings > Developer without a Mac. Keeps the newest ~400 KB.
public enum ZuriPerfLog {
    private static let queue = DispatchQueue(label: "zuri.perflog", qos: .utility)
    private static let limit = 400_000

    public static var url: URL {
        FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0].appendingPathComponent("zuri-performance.log")
    }

    /// Prints the line and appends it, time-stamped, to the file.
    public static func log(_ line: String) {
        print(line)
        let stamp = ISO8601DateFormatter().string(from: Date())
        let data = Data("\(stamp) \(line)\n".utf8)
        queue.async {
            let fm = FileManager.default
            if !fm.fileExists(atPath: url.path) { fm.createFile(atPath: url.path, contents: header()) }
            guard let handle = try? FileHandle(forWritingTo: url) else { return }
            defer { try? handle.close() }
            let size = (try? handle.seekToEnd()) ?? 0
            try? handle.write(contentsOf: data)
            if size > UInt64(limit) * 2, let all = try? Data(contentsOf: url) {
                try? (header() + all.suffix(limit)).write(to: url)
            }
        }
    }

    /// A copy named for sharing, with the device and settings at the top. Nil when nothing is logged.
    public static func exportCopy() -> URL? {
        queue.sync {
            guard let data = try? Data(contentsOf: url), !data.isEmpty else { return nil }
            let name = "Zuri performance \(Int(Date().timeIntervalSince1970)).txt"
            let out = FileManager.default.temporaryDirectory.appendingPathComponent(name)
            try? (header() + data).write(to: out)
            return out
        }
    }

    /// Seconds since the app process started (the moment the phone launched it).
    public static var sinceLaunch: Double {
        var info = kinfo_proc(); var size = MemoryLayout<kinfo_proc>.stride
        var mib: [Int32] = [CTL_KERN, KERN_PROC, KERN_PROC_PID, getpid()]
        guard sysctl(&mib, 4, &info, &size, nil, 0) == 0 else { return -1 }
        let t = info.kp_proc.p_starttime
        return Date().timeIntervalSince1970 - (Double(t.tv_sec) + Double(t.tv_usec) / 1e6)
    }

    private static let launchLock = NSLock()
    nonisolated(unsafe) private static var launchSeen = Set<String>()

    /// Logs a launch milestone once per launch, e.g. "[Launch] first map frame at 4.2 s".
    public static func launch(_ step: String) {
        launchLock.lock(); let fresh = launchSeen.insert(step).inserted; launchLock.unlock()
        guard fresh else { return }
        log(String(format: "[Launch] %@ at %.1f s", step, sinceLaunch))
    }

    public static func clear() { queue.async { try? FileManager.default.removeItem(at: url) } }

    private static func header() -> Data {
        var info = utsname(); uname(&info)
        let model = withUnsafeBytes(of: &info.machine) { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) }
        let d = UserDefaults.standard
        let build = Bundle.main.infoDictionary?["CFBundleVersion"] as? String ?? "?"
        #if DEBUG
        let config = "Debug"
        #else
        let config = "Release"
        #endif
        return Data("# \(model) iOS \(ProcessInfo.processInfo.operatingSystemVersionString) build \(build) \(config) | quality \(d.string(forKey: "ZuriQuality") ?? "max") metalFX \(d.object(forKey: "ZuriMetalFX") as? Bool ?? true) rayTracing \(d.object(forKey: "ZuriRayTracing") as? Bool ?? true)\n".utf8)
    }
}
