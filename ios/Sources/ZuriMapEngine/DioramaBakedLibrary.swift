import Foundation
import Metal
import simd

/// The skill's instanced module library (windows, doors, tanks, trees, cars, boats, markings...),
/// shared by every baked tile. Baked once by `tools/skill-tiles/bake.py --library`.
public nonisolated final class DioramaBakedLibrary: @unchecked Sendable {
    public nonisolated struct Module: Sendable {
        public let vertexStart: Int
        public let vertexCount: Int
        public let indexStart: Int
        public let indexCount: Int
        public let radius: Float
        public let unit: Float
        /// Bounding-box centre and half extent in metres (module frame), for night halos.
        public var centre: SIMD3<Float> = .zero
        public var halfExtent: SIMD3<Float> = .zero
        /// The glass pane of a window module (pattern 33), when it has one: its bloom shape.
        public var pane: Pane?
        public var windowCull = false
        public init(vertexStart: Int, vertexCount: Int, indexStart: Int, indexCount: Int, radius: Float, unit: Float, centre: SIMD3<Float> = .zero, halfExtent: SIMD3<Float> = .zero, pane: Pane? = nil, windowCull: Bool = false) { self.vertexStart = vertexStart; self.vertexCount = vertexCount; self.indexStart = indexStart; self.indexCount = indexCount; self.radius = radius; self.unit = unit; self.centre = centre; self.halfExtent = halfExtent; self.pane = pane; self.windowCull = windowCull }
    }

    /// A window module's light shape: pane centre (module frame, metres), half width and height on the
    /// wall, how far the glow spreads, and its colour. Shared by every instance of that module.
    public nonisolated struct Pane: Sendable {
        public let centre: SIMD3<Float>
        public let half: SIMD2<Float>

        /// Three float4 for `bakedWindowGlowVertex`: centre, (half w, half h, spread), colour.
        public var shape: [SIMD4<Float>] {
            let spread = max(0.6, min(half.x, half.y) * 1.4)
            return [SIMD4(centre, 0), SIMD4(half.x, half.y, spread, 0), SIMD4(DioramaBakedGlowDraw.windowColour, 0)]
        }
        public init(centre: SIMD3<Float>, half: SIMD2<Float>) { self.centre = centre; self.half = half }
    }

    public let modules: [String: Module]
    public let vertexBuffer: MTLBuffer
    public let indexBuffer: MTLBuffer
    public let device: MTLDevice

    private static let lock = NSLock()
    nonisolated(unsafe) private static var cached: DioramaBakedLibrary?

    /// The library on this device, loaded once.
    public static func shared(device: MTLDevice) -> DioramaBakedLibrary? {
        lock.lock(); defer { lock.unlock() }
        if let cached, cached.device === device { return cached }
        let loaded = load(device: device)
        cached = loaded
        return loaded
    }

    private init(modules: [String: Module], vertexBuffer: MTLBuffer, indexBuffer: MTLBuffer, device: MTLDevice) {
        self.modules = modules; self.vertexBuffer = vertexBuffer; self.indexBuffer = indexBuffer; self.device = device
    }

    private static func load(device: MTLDevice) -> DioramaBakedLibrary? {
        guard let url = Bundle.main.url(forResource: "skill_library", withExtension: "zbl")
                ?? Bundle.main.url(forResource: "skill_library", withExtension: "zbl", subdirectory: "SkillTiles"),
              let file = try? Data(contentsOf: url), file.count > 12 else {
            print("[Baked] module library missing"); return nil
        }
        var header = DioramaByteReader(file)
        guard header.tag() == "ZBL1", header.u32() == 1 else { print("[Baked] module library: bad header"); return nil }
        let rawBytes = Int(header.u32())
        guard let body = try? (file.subdata(in: 12..<file.count) as NSData).decompressed(using: .zlib) as Data,
              body.count == rawBytes else { print("[Baked] module library: bad payload"); return nil }
        var r = DioramaByteReader(body)
        let moduleCount = Int(r.u32()), vertexCount = Int(r.u32()), indexCount = Int(r.u32())
        var modules: [String: Module] = [:]
        for _ in 0..<moduleCount {
            let length = Int(r.u8())
            guard let nameBytes = r.bytes(length), let name = String(data: nameBytes, encoding: .utf8) else { return nil }
            let vs = Int(r.u32()), vc = Int(r.u32()), istart = Int(r.u32()), ic = Int(r.u32())
            modules[name] = Module(vertexStart: vs, vertexCount: vc, indexStart: istart, indexCount: ic, radius: r.f32(), unit: r.f32())
        }
        guard let vertices = r.bytes(vertexCount * DioramaBakedTile.vertexStride), let indices = r.bytes(indexCount * 2), !r.failed,
              let vbShared = DioramaBakedTile.buffer(device, vertices), let ibShared = DioramaBakedTile.buffer(device, indices) else {
            print("[Baked] module library: truncated"); return nil
        }
        let copied = ZuriGPU.privateCopies([vbShared, ibShared], device: device)
        let vb = copied[0] ?? vbShared
        let ib = copied[1] ?? ibShared
        vertices.withUnsafeBytes { raw in
            for (name, module) in modules where module.vertexCount > 0 {
                var lo = SIMD3<Float>(repeating: .greatestFiniteMagnitude), hi = -lo
                var glassLo = lo, glassHi = hi
                for v in module.vertexStart..<min(module.vertexStart + module.vertexCount, vertexCount) {
                    let o = v * DioramaBakedTile.vertexStride
                    let p = SIMD3<Float>(Float(raw.loadUnaligned(fromByteOffset: o, as: Int16.self)),
                                         Float(raw.loadUnaligned(fromByteOffset: o + 2, as: Int16.self)),
                                         Float(raw.loadUnaligned(fromByteOffset: o + 4, as: Int16.self))) * module.unit
                    lo = simd_min(lo, p); hi = simd_max(hi, p)
                    if raw.load(fromByteOffset: o + 12, as: UInt8.self) == 33 {
                        glassLo = simd_min(glassLo, p); glassHi = simd_max(glassHi, p)
                    }
                }
                guard lo.x <= hi.x else { continue }
                modules[name]?.centre = (lo + hi) * 0.5
                modules[name]?.halfExtent = (hi - lo) * 0.5
                let window = name.hasPrefix("window") || (name.hasPrefix("vk:") && name.contains(":win"))
                let kitPart = name.split(separator: ":").last.map(String.init) ?? name
                let kitOpening = name.hasPrefix("vk:") && ["win","door","zdoor","entry","duka","shutter","arcade","claustra","veranda","pilotis"].contains { kitPart.hasPrefix($0) }
                let opening = window || kitOpening || ["door","gallery_","kd:win","kd:duka","mk:win","skylight","dh_","da_","dc_","shop_shutter"].contains { name.hasPrefix($0) }
                modules[name]?.windowCull = window && glassLo.x < glassHi.x
                if opening, glassLo.x < glassHi.x, glassLo.z < glassHi.z {
                    let c = (glassLo + glassHi) * 0.5
                    modules[name]?.pane = Pane(centre: c, half: SIMD2((glassHi.x - glassLo.x) * 0.5, (glassHi.z - glassLo.z) * 0.5))
                }
            }
        }
        print("[Baked] module library: \(moduleCount) modules, \(vertexCount) vertices, \(indexCount / 3) triangles")
        return DioramaBakedLibrary(modules: modules, vertexBuffer: vb, indexBuffer: ib, device: device)
    }
}
