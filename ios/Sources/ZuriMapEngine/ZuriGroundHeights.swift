import CoreLocation
import Foundation
import Metal
import simd

/// The one ground height of the engine. Inside the baked area it is the tiles' own terrain
/// (`dar_heights.zhm`, made from the height grids inside the baked tiles by
/// `tools/zuri-city/make_heights.py`); everywhere else in the Dar window it is the elevation model
/// (`dar_dem.zr16`), feathered over about 300 m at the baked area's edge. The globe's Dar patch, the
/// overview city, its roads, buildings, street names, trips and the tiles built on the phone all
/// stand on it, so nothing steps or floats where two layers meet.
///
/// Heights are real metres times `scale`: 1 at city and tile zooms (so baked tiles fit exactly),
/// rising to ×3 when the whole region is in view so the hills read as shape, not only shading.
public nonisolated final class ZuriGroundHeights: @unchecked Sendable {
    public static let shared = ZuriGroundHeights()

    /// Geometric exaggeration for this frame (set by the map view before drawing).
    public nonisolated(unsafe) static var scale: Float = 1

    /// The exaggeration at a zoom: always real height (×1).
    public static func geometricScale(zoom: Double) -> Float {
        // Real elevations at every zoom (user, 2026-10-31: "accurate ones, don't tone down or up").
        return 1
    }

    public let width: Int
    public let height: Int
    /// Texels of padding round the baked area's grid (blending starts inside it).
    public let pad: Int
    /// The elevation model on the CPU (metres), its size and the local-metres-to-uv mapping.
    private let dem: [Float]
    public let demWidth: Int
    public let demHeight: Int
    public let demMapping: SIMD4<Float>
    private let demMappingD: SIMD4<Double>
    /// Highest ground anywhere (metres, unscaled), for culling bounds.
    public let maxMetres: Float
    /// Half-float heights (metres), row 0 = north.
    private let raw: [UInt16]
    private let values: [Float]
    /// Local metres around `ZuriCityRenderer.origin` to texture coordinates: u = x * m.x + m.y, v = y * m.z + m.w.
    public let mapping: SIMD4<Float>
    private let mappingD: SIMD4<Double>

    private init() {
        var w = 0, h = 0
        var raw: [UInt16] = []
        var mapping = SIMD4<Double>(0, -1, 0, -1)
        var padTexels = 0
        if let url = Bundle.main.url(forResource: "dar_heights", withExtension: "zhm")
            ?? Bundle.main.url(forResource: "dar_heights", withExtension: "zhm", subdirectory: "ZuriCity"),
           let data = try? Data(contentsOf: url), data.count > 28,
           String(data: data.prefix(4), encoding: .ascii) == "ZHM1" {
            func u32(_ o: Int) -> Int { Int(data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: o, as: UInt32.self) }) }
            let x0 = Double(u32(4)), y0 = Double(u32(8))
            w = u32(12); h = u32(16)
            let per = Double(u32(20)), pad = Double(u32(24))
            padTexels = u32(24)
            if data.count >= 28 + w * h * 2 {
                raw = data.withUnsafeBytes { bytes in
                    (0..<(w * h)).map { bytes.loadUnaligned(fromByteOffset: 28 + $0 * 2, as: UInt16.self) }
                }
                let origin = ZuriCityRenderer.origin
                let n = 65536.0, r = 6_378_137.0
                let cosLat = cos(origin.latitude * .pi / 180)
                let metresPerDegree = Double.pi / 180 * r * cosLat
                let mercator0 = log(tan(Double.pi / 4 + origin.latitude * .pi / 360))
                let ax = n / 360 / metresPerDegree * per / Double(w)
                let bx = (((origin.longitude + 180) / 360 * n - x0) * per + pad + 0.5) / Double(w)
                let ay = -n / (2 * .pi * r * cosLat) * per / Double(h)
                let by = (((1 - mercator0 / .pi) / 2 * n - y0) * per + pad + 0.5) / Double(h)
                mapping = SIMD4(ax, bx, ay, by)
            } else { w = 0; h = 0 }
        }
        width = w; height = h
        pad = padTexels
        self.raw = raw
        values = raw.map(Self.float)
        mappingD = mapping
        self.mapping = SIMD4<Float>(Float(mapping.x), Float(mapping.y), Float(mapping.z), Float(mapping.w))
        if let grid = ZuriTextures.decodeR16(name: "dar_dem") {
            demWidth = grid.width; demHeight = grid.height
            dem = grid.values.map { Float($0) / 65535 * Self.demMetres }
        } else {
            demWidth = 0; demHeight = 0; dem = []
        }
        let dm = ZuriWaterShader.coastMapping(window: ZuriStyle.darWindow)
        demMapping = dm
        demMappingD = SIMD4<Double>(Double(dm.x), Double(dm.y), Double(dm.z), Double(dm.w))
        maxMetres = max(dem.max() ?? 0, values.max() ?? 0)
        print("[ZuriEngine] ground heights \(w) x \(h), elevation \(demWidth) x \(demHeight), highest \(Int(maxMetres)) m")
    }

    /// Metres for a DEM value of 1 (`dar_dem.zr16`).
    public static let demMetres: Float = 512

    public var isAvailable: Bool { width > 1 && height > 1 }
    public var hasElevation: Bool { demWidth > 1 && demHeight > 1 }

    /// Ground height at a point in local metres around `ZuriCityRenderer.origin`, times this frame's
    /// `scale` (what the drawn ground is at).
    public func height(local p: SIMD2<Double>) -> Float { metres(local: p) * Self.scale }

    public func height(local p: SIMD2<Float>) -> Float { height(local: SIMD2<Double>(Double(p.x), Double(p.y))) }

    /// Real ground height (metres, no exaggeration): the baked area's grid, the elevation model
    /// outside it, feathered between the two.
    public func metres(local p: SIMD2<Double>) -> Float {
        let d = elevation(local: p)
        guard isAvailable else { return d }
        let fx = (p.x * mappingD.x + mappingD.y) * Double(width) - 0.5
        let fy = (p.y * mappingD.z + mappingD.w) * Double(height) - 0.5
        let inside = Float(min(min(fx, fy), min(Double(width - 1) - fx, Double(height - 1) - fy)))
        let w = Self.smooth(Float(pad) + 2, Float(pad) + 14, inside)
        if w <= 0 { return d }
        let cx = min(max(fx, 0), Double(width - 1)), cy = min(max(fy, 0), Double(height - 1))
        let c = min(Int(cx), width - 2), r = min(Int(cy), height - 2)
        let tx = Float(cx - Double(c)), ty = Float(cy - Double(r))
        func v(_ col: Int, _ row: Int) -> Float { values[row * width + col] }
        let top = v(c, r) * (1 - tx) + v(c + 1, r) * tx
        let bottom = v(c, r + 1) * (1 - tx) + v(c + 1, r + 1) * tx
        return d + (top * (1 - ty) + bottom * ty - d) * w
    }

    /// The elevation model alone (metres; 0 at sea and outside the Dar window).
    public func elevation(local p: SIMD2<Double>) -> Float {
        guard hasElevation else { return 0 }
        let fx = (p.x * demMappingD.x + demMappingD.y) * Double(demWidth) - 0.5
        let fy = (p.y * demMappingD.z + demMappingD.w) * Double(demHeight) - 0.5
        if fx < -0.5 || fy < -0.5 || fx > Double(demWidth) - 0.5 || fy > Double(demHeight) - 0.5 { return 0 }
        let cx = min(max(fx, 0), Double(demWidth - 1)), cy = min(max(fy, 0), Double(demHeight - 1))
        let c = min(Int(cx), demWidth - 2), r = min(Int(cy), demHeight - 2)
        let tx = Float(cx - Double(c)), ty = Float(cy - Double(r))
        func v(_ col: Int, _ row: Int) -> Float { dem[row * demWidth + col] }
        let top = v(c, r) * (1 - tx) + v(c + 1, r) * tx
        let bottom = v(c, r + 1) * (1 - tx) + v(c + 1, r + 1) * tx
        return top * (1 - ty) + bottom * ty
    }

    private static func smooth(_ a: Float, _ b: Float, _ x: Float) -> Float {
        let t = min(max((x - a) / (b - a), 0), 1)
        return t * t * (3 - 2 * t)
    }

    /// The MSL twin of `metres` (times `scale`), shared by the city and globe shaders: `ground` is
    /// the baked-area mapping (xyzw as `mapping`), `demMap` the elevation mapping, `info` x scale,
    /// y pad texels.
    public static let msl = """
    float zuriGroundMetres(float2 p, float4 ground, float4 demMap, float2 info, texture2d<float> zhm, texture2d<float> dem) {
        constexpr sampler s(filter::linear, address::clamp_to_edge);
        float2 duv = float2(p.x * demMap.x + demMap.y, p.y * demMap.z + demMap.w);
        float d = dem.sample(s, saturate(duv), level(0.0)).r * 512.0;
        if (duv.x < 0.0 || duv.y < 0.0 || duv.x > 1.0 || duv.y > 1.0) d = 0.0;
        float2 size = float2(zhm.get_width(), zhm.get_height());
        float2 uv = float2(p.x * ground.x + ground.y, p.y * ground.z + ground.w);
        float2 t = uv * size - 0.5;
        float inside = min(min(t.x, t.y), min(size.x - 1.0 - t.x, size.y - 1.0 - t.y));
        float w = size.x > 1.5 ? smoothstep(info.y + 2.0, info.y + 14.0, inside) : 0.0;
        float b = zhm.sample(s, uv, level(0.0)).r;
        return mix(d, b, w) * info.x;
    }
    """

    /// The grid as an r16Float texture for the city shaders (1 x 1 zero texture when missing).
    public func makeTexture(device: MTLDevice) -> MTLTexture? {
        let w = max(width, 1), h = max(height, 1)
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r16Float, width: w, height: h, mipmapped: false)
        d.usage = .shaderRead
        d.storageMode = .shared
        guard let texture = device.makeTexture(descriptor: d) else { return nil }
        let data = isAvailable ? raw : [0]
        data.withUnsafeBytes { bytes in
            if let base = bytes.baseAddress {
                texture.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0, withBytes: base, bytesPerRow: w * 2)
            }
        }
        return texture
    }

    /// IEEE half to float (no Float16 dependency).
    private static func float(_ h: UInt16) -> Float {
        let sign: UInt32 = UInt32(h & 0x8000) << 16
        let exponent = Int((h >> 10) & 0x1F), mantissa = UInt32(h & 0x3FF)
        if exponent == 0 {
            let v = Float(mantissa) / 1024 / 16384
            return sign != 0 ? -v : v
        }
        if exponent == 31 { return Float(bitPattern: sign | 0x7F80_0000 | (mantissa << 13)) }
        return Float(bitPattern: sign | (UInt32(exponent - 15 + 127) << 23) | (mantissa << 13))
    }
}
