import CoreGraphics
import CoreLocation
import Foundation
import Metal
import simd
import UIKit

/// Uniforms for the sky, globe and globe-prop shaders. Layout matches `GlobeUniforms` in the MSL below.
public nonisolated struct ZuriGlobeUniforms {
    public var viewProjection: simd_float4x4 = matrix_identity_float4x4
    public var inverseViewProjection: simd_float4x4 = matrix_identity_float4x4
    /// Earth-fixed (ECEF unit) to the camera centre's east/north/up frame, as three columns + padding.
    public var earthToLocal: simd_float4x4 = matrix_identity_float4x4
    /// xyz eye in local metres, w camera distance.
    public var eye: SIMD4<Float> = .zero
    /// x centre latitude, y centre longitude (degrees), z flatness (0 globe, 1 flat), w zoom.
    public var camera: SIMD4<Float> = .zero
    /// x centre Mercator x, y centre Mercator y, z metres across the whole Mercator world at the centre, w night (0/1).
    public var mercator: SIMD4<Float> = .zero
    /// Tanzania texture window: south, west, north, east.
    public var tanzania: SIMD4<Float> = .zero
    /// Dar coast texture window: south, west, north, east.
    public var dar: SIMD4<Float> = .zero
    /// x drawable width, y height (pixels), z seconds, w props fade (0 hidden .. 1 shown).
    public var screen: SIMD4<Float> = .zero
    /// Key light in local space (toward the light), w metres per Mercator world unit at the Dar city origin.
    public var light: SIMD4<Float> = .zero
    /// x, y: the low-order remainder of the centre's Mercator position (centre minus its Float value), so the flat
    /// map is placed with double precision and never steps in 2 m jumps while panning. z, w: the centre minus
    /// the Dar city origin in Mercator units (double precision), for world-anchored patterns in city metres.
    public var mercatorLow: SIMD4<Float> = .zero
    /// The Dar patch's ground: the baked area's height mapping (`ZuriGroundHeights.mapping`).
    public var ground: SIMD4<Float> = .zero
    /// Local metres to the elevation model's uv (`ZuriGroundHeights.demMapping`).
    public var terrain: SIMD4<Float> = .zero
    /// x geometric height scale, y the baked grid's pad texels, z 1 while the raised Dar patch is drawn
    /// (the coarse globe then leaves the Dar window to it).
    public var relief: SIMD4<Float> = .zero
    /// Cinematic atmosphere (`ZuriLightingMood.atmosphere`): sky horizon, zenith and ground haze;
    /// h1.w 0 keeps today's sky.
    public var h0: SIMD4<Float> = .zero
    public var h1: SIMD4<Float> = .zero
    public var h2: SIMD4<Float> = .zero
    public var h3: SIMD4<Float> = .zero
    public init() {}
}

/// One generated low-poly tree on the globe: latitude, longitude (degrees), height (metres), yaw (radians).
public nonisolated struct ZuriGlobeTree {
    public var anchor: SIMD4<Float>
    public init(anchor: SIMD4<Float>) { self.anchor = anchor }
}

/// One puff of a globe prop (tree clump or cloud), drawn instanced from a tiny round mesh.
public nonisolated struct ZuriGlobePuff {
    /// latitude, longitude (degrees), altitude (metres), radius (metres)
    public var anchor: SIMD4<Float>
    /// east, north, up offset (metres), kind (0 tree, 1 cloud)
    public var offset: SIMD4<Float>
    public init(anchor: SIMD4<Float>, offset: SIMD4<Float>) { self.anchor = anchor; self.offset = offset }
}

/// Draws the sky and the ground beyond the 3D city in the Fenn / Zenly clay style: a soft lit globe of
/// biomes (lush green, savanna, sand, ice) with realistic relief and cast shadows, a dark ocean that
/// lightens over the shelf, dark space with a thin
/// atmosphere rim, puff-ball forests and drifting clouds; at night a navy globe glittering with city lights,
/// stars and an aurora. It unrolls into the flat map around Dar es Salaam as you zoom in.
public nonisolated final class ZuriGlobeRenderer: @unchecked Sendable {
    /// The plain-white map style: the city ground turns white (greens and water keep their colour).
    public var plainWhite = false
    /// Dull Apple Maps 3D lighting without atmospheric haze.
    public var mutedLighting = false
    private var skyPipeline: MTLRenderPipelineState?
    private var globePipeline: MTLRenderPipelineState?
    private var puffPipeline: MTLRenderPipelineState?
    private var noDepth: MTLDepthStencilState?
    private var puffDepth: MTLDepthStencilState?
    private var vertexBuffer: MTLBuffer?
    private var indexBuffer: MTLBuffer?
    private var indexCount = 0
    private var puffVertices: MTLBuffer?
    private var puffIndices: MTLBuffer?
    private var puffIndexCount = 0
    private var puffs: MTLBuffer?
    private var puffCount = 0
    private var treePipeline: MTLRenderPipelineState?
    private var treeVertices: MTLBuffer?
    private var treeIndices: MTLBuffer?
    private var treeInstances: MTLBuffer?
    /// One draw per tree kind: byte offsets into the shared buffers.
    private var treeKinds: [(vertexOffset: Int, indexOffset: Int, indexCount: Int, instanceOffset: Int, instanceCount: Int)] = []
    private var treeCount = 0
    /// Tree shadows: the tree meshes flattened onto the ground along the light.
    private var treeShadowPipeline: MTLRenderPipelineState?
    private var shadowDepth: MTLDepthStencilState?
    private var beamDepth: MTLDepthStencilState?
    /// Soft, non-stacking tree shadows: the alpha channel is cleared, every shadow writes its strength
    /// there with a max blend (overlaps never darken twice), then one full-screen pass darkens the
    /// colour by that mask and restores the alpha.
    private var shadowClearPipeline: MTLRenderPipelineState?
    private var shadowResolvePipeline: MTLRenderPipelineState?
    /// The guide gem: one tanzanite floating over Tanzania.
    private var gemPipeline: MTLRenderPipelineState?
    private var gemVertices: MTLBuffer?
    private var gemVertexCount = 0
    private let started = CACurrentMediaTime()
    /// True when the last frame drew the tanzanite on screen (the map keeps drawing it floating).
    public private(set) var gemOnScreen = false
    private var coastCPU: (width: Int, height: Int, values: [UInt16])?
    private var coastCPULoaded = false

    /// Signed metres to the Dar shoreline at a point (+ land, - sea); nil outside the Dar window.
    public func shoreMetres(latitude: Double, longitude: Double) -> Float? {
        if !coastCPULoaded { coastCPULoaded = true; coastCPU = ZuriTextures.decodeR16(name: "dar_coast") }
        guard let c = coastCPU else { return nil }
        let w = windows.dar
        let u = (longitude - Double(w.y)) / Double(w.w - w.y), v = (Double(w.z) - latitude) / Double(w.z - w.x)
        guard u >= 0, u < 1, v >= 0, v < 1 else { return nil }
        let x = min(Int(u * Double(c.width)), c.width - 1), y = min(Int(v * Double(c.height)), c.height - 1)
        return (Float(c.values[y * c.width + x]) / 65535 - 0.5) * 4176
    }
    private var land: MTLTexture?
    private var tanzania: MTLTexture?
    public private(set) var darCoast: MTLTexture?
    private var biome: MTLTexture?
    private var detail: MTLTexture?
    /// Night light over the Dar window (`tools/zuri-globe/make_glow.py`): multi-scale blur of the real
    /// city's buildings and streets, 16-bit, sampled linearly.
    private var darGlow: MTLTexture?
    /// The Dar elevation model for the Fenn relief (`ZuriStyle.msl`), or a flat stand-in.
    private var dem: MTLTexture?
    private var hasDEM = false
    private var sampler: MTLSamplerState?
    /// The raised Dar patch: a fine grid over the Dar window displaced by the engine's one ground
    /// height (`ZuriGroundHeights`), drawn with the globe's own shading in place of the coarse grid.
    private var patchPipeline: MTLRenderPipelineState?
    private var patchVertices: MTLBuffer?
    /// Four triangle orders (north, south, east, west rows first), so the patch paints far to near.
    private var patchIndices: [MTLBuffer] = []
    private var patchIndexCount = 0
    private var heightTexture: MTLTexture?
    public private(set) var windows: (tanzania: SIMD4<Float>, dar: SIMD4<Float>) = (SIMD4(-12.5, 28.5, -0.5, 41.5), SIMD4(-7.6, 38.9, -6.0, 39.9))

    public init?(device: MTLDevice, color: MTLPixelFormat, depth: MTLPixelFormat) {
        let library: MTLLibrary
        do { library = try ZuriShaderCache.library(device, source: Self.source) } catch {
            print("[ZuriEngine] globe shaders failed: \(error.localizedDescription)"); return nil
        }
        func pipeline(_ vertex: String, _ fragment: String, blend: Bool,
                      configure: ((MTLRenderPipelineColorAttachmentDescriptor) -> Void)? = nil) -> MTLRenderPipelineState? {
            let d = MTLRenderPipelineDescriptor()
            d.vertexFunction = library.makeFunction(name: vertex)
            d.fragmentFunction = library.makeFunction(name: fragment)
            d.colorAttachments[0].pixelFormat = color
            if blend {
                d.colorAttachments[0].isBlendingEnabled = true
                d.colorAttachments[0].sourceRGBBlendFactor = .sourceAlpha
                d.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
                d.colorAttachments[0].sourceAlphaBlendFactor = .one
                d.colorAttachments[0].destinationAlphaBlendFactor = .oneMinusSourceAlpha
            }
            configure?(d.colorAttachments[0])
            d.depthAttachmentPixelFormat = depth
            if depth == .depth32Float_stencil8 || depth == .x32_stencil8 { d.stencilAttachmentPixelFormat = depth }
            d.rasterSampleCount = ZuriGPU.samples
            do { return try ZuriPipelineArchive.shared.makePipeline(device: device, descriptor: d) } catch {
                print("[ZuriEngine] pipeline \(fragment) failed: \(error.localizedDescription)"); return nil
            }
        }
        skyPipeline = pipeline("zuriSkyVertex", "zuriSkyFragment", blend: false)
        globePipeline = pipeline("zuriGlobeVertex", "zuriGlobeFragment", blend: true)
        puffPipeline = pipeline("zuriPuffVertex", "zuriPuffFragment", blend: true)
        treePipeline = pipeline("zuriTreeVertex", "zuriTreeFragment", blend: true)
        patchPipeline = pipeline("zuriGlobePatchVertex", "zuriGlobeFragment", blend: true)
        treeShadowPipeline = pipeline("zuriTreeShadowVertex", "zuriShadowFragment", blend: true) { c in
            c.writeMask = .alpha
            c.alphaBlendOperation = .max
            c.sourceAlphaBlendFactor = .one
            c.destinationAlphaBlendFactor = .one
        }
        shadowClearPipeline = pipeline("zuriSkyVertex", "zuriShadowClearFragment", blend: false) { c in c.writeMask = .alpha }
        shadowResolvePipeline = pipeline("zuriSkyVertex", "zuriShadowResolveFragment", blend: true) { c in
            c.writeMask = .all
            c.sourceRGBBlendFactor = .destinationAlpha
            c.destinationRGBBlendFactor = .oneMinusDestinationAlpha
            c.sourceAlphaBlendFactor = .one
            c.destinationAlphaBlendFactor = .zero
        }
        // Premultiplied: the crystal glows (light added) while staying see-through.
        gemPipeline = pipeline("zuriGemVertex", "zuriGemFragment", blend: true) { c in c.sourceRGBBlendFactor = .one }
        let depthDescriptor = MTLDepthStencilDescriptor()
        depthDescriptor.depthCompareFunction = .always
        depthDescriptor.isDepthWriteEnabled = false
        noDepth = device.makeDepthStencilState(descriptor: depthDescriptor)
        let puffDescriptor = MTLDepthStencilDescriptor()
        puffDescriptor.depthCompareFunction = .less
        puffDescriptor.isDepthWriteEnabled = true
        puffDepth = device.makeDepthStencilState(descriptor: puffDescriptor)
        // Shadows lie flat on the ground: each pixel is darkened once (a second, coplanar triangle of
        // the same shadow fails the depth test) and they never hide the trees drawn after them.
        let shadowDescriptor = MTLDepthStencilDescriptor()
        shadowDescriptor.depthCompareFunction = .less
        shadowDescriptor.isDepthWriteEnabled = true
        shadowDepth = device.makeDepthStencilState(descriptor: shadowDescriptor)
        let beamDescriptor = MTLDepthStencilDescriptor()
        beamDescriptor.depthCompareFunction = .less
        beamDescriptor.isDepthWriteEnabled = false
        beamDepth = device.makeDepthStencilState(descriptor: beamDescriptor)
        let s = MTLSamplerDescriptor()
        s.minFilter = .linear; s.magFilter = .linear; s.mipFilter = .linear
        s.sAddressMode = .repeat; s.tAddressMode = .clampToEdge
        s.maxAnisotropy = 16
        sampler = device.makeSamplerState(descriptor: s)
        buildMesh(device: device)
        buildPuffMesh(device: device)
        buildGemMesh(device: device)
        let started = CACurrentMediaTime()
        land = ZuriTextures.load(device: device, name: "globe_land", ext: "png", gray: true)
        tanzania = ZuriTextures.load(device: device, name: "tanzania", ext: "png", gray: true)
        darCoast = ZuriTextures.loadR16(device: device, name: "dar_coast")
            ?? ZuriTextures.load(device: device, name: "dar_coast", ext: "png", gray: true)
        biome = ZuriTextures.load(device: device, name: "globe_biome", ext: "png", gray: false)
        detail = ZuriTextures.load(device: device, name: "globe_detail", ext: "png", gray: false)
        darGlow = ZuriTextures.loadR16(device: device, name: "dar_glow") ?? Self.blackTexture(device: device)
        let relief = ZuriTerrain.dem(device: device)
        hasDEM = relief != nil
        dem = relief ?? ZuriTerrain.flat(device: device)
        loadWindows()
        if hasDEM {
            heightTexture = ZuriGroundHeights.shared.makeTexture(device: device)
            buildPatch(device: device)
        }
        buildPuffs(device: device)
        loadTrees(device: device)
        // Move static globe, cloud, gem, patch and tree buffers into private GPU memory in one blit.
        let staticBuffers: [MTLBuffer?] = [
            vertexBuffer, indexBuffer, puffVertices, puffIndices, puffs, gemVertices,
            patchVertices, treeVertices, treeIndices, treeInstances
        ] + patchIndices.map { Optional($0) }
        let copied = ZuriGPU.privateCopies(staticBuffers, device: device)
        if copied.count == staticBuffers.count {
            vertexBuffer = copied[0]; indexBuffer = copied[1]
            puffVertices = copied[2]; puffIndices = copied[3]; puffs = copied[4]
            gemVertices = copied[5]; patchVertices = copied[6]
            treeVertices = copied[7]; treeIndices = copied[8]; treeInstances = copied[9]
            if !patchIndices.isEmpty {
                patchIndices = copied[10...].compactMap { $0 }
            }
        }
        guard skyPipeline != nil, globePipeline != nil, land != nil else {
            print("[ZuriEngine] globe unavailable (pipelines or land texture missing)"); return nil
        }
        print("[ZuriEngine] globe ready: \(indexCount / 3) triangles, \(puffCount) cloud puffs, \(treeCount) trees, textures in \(String(format: "%.3f", CACurrentMediaTime() - started))s")
    }

    /// A latitude/longitude grid (0.5° x 0.5°, poles at ±89.5°) carrying each vertex's Mercator position;
    /// fine enough for the exaggerated mountains and deserts to rise out of it.
    private func buildMesh(device: MTLDevice) {
        let columns = 720, rows = 360
        var vertices: [SIMD2<Float>] = []
        vertices.reserveCapacity((columns + 1) * (rows + 1))
        for row in 0...rows {
            let lat = 89.5 - 179.0 * Double(row) / Double(rows)
            let latRad = lat * .pi / 180
            let y = 0.5 - log(tan(.pi / 4 + latRad / 2)) / (2 * .pi)
            for column in 0...columns {
                vertices.append(SIMD2(Float(Double(column) / Double(columns)), Float(y)))
            }
        }
        var indices: [UInt32] = []
        for row in 0..<rows {
            for column in 0..<columns {
                let a = UInt32(row * (columns + 1) + column), b = a + 1
                let c = a + UInt32(columns + 1), d = c + 1
                indices += [a, c, b, b, c, d]
            }
        }
        vertexBuffer = device.makeBuffer(bytes: vertices, length: vertices.count * MemoryLayout<SIMD2<Float>>.stride)
        indexBuffer = device.makeBuffer(bytes: indices, length: indices.count * 4)
        indexCount = indices.count
    }

    /// A cut gem (eight-sided table, crown and pavilion), flat shaded: position.xyz + 0, normal.xyz + facet
    /// shade, 32 bytes per vertex, 96 vertices. Height 2 (culet at z -1.1, table at z 0.55), girdle radius 1.
    private func buildGemMesh(device: MTLDevice) {
        let sides = 8
        func ring(_ r: Float, _ z: Float, _ phase: Float) -> [SIMD3<Float>] {
            (0..<sides).map { k in
                let a = (Float(k) + phase) / Float(sides) * 2 * .pi
                return SIMD3(cos(a) * r, sin(a) * r, z)
            }
        }
        let table = ring(0.52, 0.55, 0.5), girdle = ring(1.0, 0.12, 0), culet = SIMD3<Float>(0, 0, -1.1)
        let top = SIMD3<Float>(0, 0, 0.55)
        var out: [SIMD4<Float>] = []
        func tri(_ a: SIMD3<Float>, _ b: SIMD3<Float>, _ c: SIMD3<Float>, _ shade: Float) {
            var n = simd_normalize(simd_cross(b - a, c - a))
            if simd_dot(n, (a + b + c) / 3) < 0 { n = -n }
            for p in [a, b, c] { out.append(SIMD4(p, 0)); out.append(SIMD4(n, shade)) }
        }
        for k in 0..<sides {
            let k1 = (k + 1) % sides, km = (k + sides - 1) % sides
            tri(top, table[km], table[k], 1.0)                       // table
            tri(table[km], girdle[k], table[k], 0.85)                // star facets
            tri(table[k], girdle[k], girdle[k1], 0.7)                // kite facets
            tri(girdle[k], culet, girdle[k1], Float(k % 2) * 0.1 + 0.45) // pavilion (shade < 0.6: also the halo fan)
        }
        gemVertexCount = out.count / 2
        gemVertices = device.makeBuffer(bytes: out, length: out.count * MemoryLayout<SIMD4<Float>>.stride)
    }

    /// The guide gem: where, how visible and how big (points on screen), for drawing and taps. A
    /// tanzanite floats over Tanzania from orbit and fades as you come down toward Dar; it never turns
    /// into anything else.
    public nonisolated struct Guide {
        public let latitude: Double, longitude: Double
        public let alpha: Float
        public let points: Float
        public let kind: Float   // 0 tanzanite
        public init(latitude: Double, longitude: Double, alpha: Float, points: Float, kind: Float) { self.latitude = latitude; self.longitude = longitude; self.alpha = alpha; self.points = points; self.kind = kind }
    }

    public static let tanzaniaCentre = (latitude: -6.37, longitude: 34.89)
    public static let darCentre = (latitude: -6.815, longitude: 39.285)

    public static func guides(zoom: Double) -> [Guide] {
        let z = Float(zoom)
        func ss(_ a: Float, _ b: Float, _ x: Float) -> Float { let t = min(max((x - a) / (b - a), 0), 1); return t * t * (3 - 2 * t) }
        let tz = 1 - ss(5.2, 6.4, z)
        return [Guide(latitude: tanzaniaCentre.latitude, longitude: tanzaniaCentre.longitude, alpha: tz, points: 30, kind: 0)]
    }

    /// A once-subdivided icosahedron (80 triangles) with smooth normals: one puff.
    private func buildPuffMesh(device: MTLDevice) {
        let t = Float((1 + 5.0.squareRoot()) / 2)
        var v: [SIMD3<Float>] = [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
                                 [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]].map { simd_normalize($0) }
        var f: [SIMD3<UInt16>] = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
                                  [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]]
        var cache: [UInt32: UInt16] = [:]
        func mid(_ a: UInt16, _ b: UInt16) -> UInt16 {
            let key = UInt32(min(a, b)) << 16 | UInt32(max(a, b))
            if let m = cache[key] { return m }
            v.append(simd_normalize(v[Int(a)] + v[Int(b)]))
            let m = UInt16(v.count - 1); cache[key] = m; return m
        }
        var next: [SIMD3<UInt16>] = []
        for tri in f {
            let a = mid(tri.x, tri.y), b = mid(tri.y, tri.z), c = mid(tri.z, tri.x)
            next += [[tri.x, a, c], [tri.y, b, a], [tri.z, c, b], [a, b, c]]
        }
        f = next
        let packed = v.map { SIMD4<Float>($0, 0) }
        let indices = f.flatMap { [$0.x, $0.y, $0.z] }
        puffVertices = device.makeBuffer(bytes: packed, length: packed.count * MemoryLayout<SIMD4<Float>>.stride)
        puffIndices = device.makeBuffer(bytes: indices, length: indices.count * 2)
        puffIndexCount = indices.count
    }

    /// Globe trees in the city's own procedural puff style (the same recipes the 3D city uses), placed
    /// from `globe_tree_spots.bin` (made by tools/zuri-globe/make_globe_trees.py):
    /// "ZGP1", u32 kinds (acacia, palm, baobab, pine, broadleaf); per kind u32 count, then count × float4
    /// (latitude, longitude, height in metres, yaw). Meshes are built here, normalised to height 1.
    private func loadTrees(device: MTLDevice) {
        guard let url = ZuriTextures.resource("globe_tree_spots", "bin"), let data = try? Data(contentsOf: url), data.count > 8,
              data.prefix(4) == Data("ZGP1".utf8) else {
            print("[ZuriEngine] globe tree spots missing"); return
        }
        var cursor = 4
        func u32() -> Int? {
            guard cursor + 4 <= data.count else { return nil }
            let v = data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: cursor, as: UInt32.self) }
            cursor += 4; return Int(v)
        }
        guard let kinds = u32(), kinds > 0, kinds < 32 else { return }
        let meshes = Self.treeMeshes()
        var vertexBytes = Data(), indexBytes = Data(), instanceBytes = Data()
        var list: [(Int, Int, Int, Int, Int)] = []
        for k in 0..<kinds {
            guard let count = u32() else { return }
            let instLen = count * 16
            guard cursor + instLen <= data.count else { return }
            let spots = data.subdata(in: cursor..<(cursor + instLen)); cursor += instLen
            guard k < meshes.count, count > 0 else { continue }
            let mesh = meshes[k]
            let entry = (vertexBytes.count, indexBytes.count, mesh.indices.count, instanceBytes.count, count)
            vertexBytes.append(mesh.vertices)
            mesh.indices.withUnsafeBufferPointer { indexBytes.append(Data(buffer: $0)) }
            while indexBytes.count % 4 != 0 { indexBytes.append(0) }
            instanceBytes.append(spots)
            list.append(entry)
            treeCount += count
        }
        func buffer(_ d: Data) -> MTLBuffer? {
            d.isEmpty ? nil : d.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: d.count) }
        }
        treeVertices = buffer(vertexBytes)
        treeIndices = buffer(indexBytes)
        treeInstances = buffer(instanceBytes)
        treeKinds = list.map { (vertexOffset: $0.0, indexOffset: $0.1, indexCount: $0.2, instanceOffset: $0.3, instanceCount: $0.4) }
    }

    /// Five puff-style tree meshes in spot-file order (acacia, palm, baobab, pine, broadleaf), packed
    /// as 20-byte tree vertices (3 floats, 4 int8 normal, 4 uint8 colour) with u16 indices.
    private static func treeMeshes() -> [(vertices: Data, indices: [UInt16])] {
        var baobab = DioramaMesh()
        Kit.limb(&baobab, from: DV3(0, 0, -0.05), to: DV3(0, 0, 4.6), r0: 1.15, r1: 0.8, light: true)
        for a in stride(from: 0.3, to: Double.pi * 2, by: Double.pi * 2 / 4) {
            Kit.limb(&baobab, from: DV3(0, 0, 4.3), to: DV3(cos(a) * 1.6, sin(a) * 1.6, 5.6), r0: 0.36, r1: 0.18, light: true)
        }
        Kit.canopy(&baobab, [Kit.Blob(DV3(0, 0, 5.8), 1.5, squash: 0.55), Kit.Blob(DV3(1.3, 0.4, 5.6), 1.0, squash: 0.6),
                             Kit.Blob(DV3(-1.1, -0.6, 5.6), 1.0, squash: 0.6)], Kit.olive, light: true)
        let built: [DioramaMesh] = [
            Kit.puffTree(seed: 3, trunkHeight: 3.0, radius: 3.0, squash: 0.36, ring: 6, spread: 0.72, Kit.olive, light: true),
            Kit.palm(seed: 5, lean: 0.8, light: true),
            baobab,
            Kit.tieredTree(seed: 7, trunkHeight: 1.2, tiers: 4, radius: 1.9, taper: 0.7, step: 1.5, Kit.deep, light: true),
            Kit.puffTree(seed: 9, trunkHeight: 2.6, radius: 2.6, Kit.green, light: true)
        ]
        return built.map(pack)
    }

    private static func pack(_ m: DioramaMesh) -> (vertices: Data, indices: [UInt16]) {
        guard m.positions.count > 0, m.positions.count < 65_535 else { return (Data(), []) }
        let top = max(m.positions.map(\.z).max() ?? 1, 0.01)
        var bytes = Data(capacity: m.positions.count * 20)
        func put<T>(_ value: T) { withUnsafeBytes(of: value) { bytes.append(contentsOf: $0) } }
        for i in m.positions.indices {
            let p = m.positions[i], n = m.normals[i].normalized
            put(Float(p.x / top)); put(Float(p.y / top)); put(Float(p.z / top))
            func s8(_ v: Double) -> Int8 { Int8(max(-127, min(127, (v * 127).rounded()))) }
            put(s8(n.x)); put(s8(n.y)); put(s8(n.z)); put(Int8(0))
            var rgb = SIMD3<Float>(repeating: 1)
            if let hit = DioramaAtlas.lookup(m.uvs[i]) {
                rgb = Kit.rgb(DioramaSwatch.defaultPalette[hit.swatch] ?? 0xFFFFFF) * (hit.dark ? 0.8 : 1)
            }
            if i < m.tints.count { rgb *= m.tints[i] }
            func u8(_ v: Float) -> UInt8 { UInt8(max(0, min(255, (v * 255).rounded()))) }
            put(u8(rgb.x)); put(u8(rgb.y)); put(u8(rgb.z)); put(UInt8(255))
        }
        return (bytes, m.indices.map { UInt16(truncatingIfNeeded: $0) })
    }
    private typealias Kit = DioramaPuffKit

    /// Soft clouds spread round the world (puffs and the procedural trees above).
    private func buildPuffs(device: MTLDevice) {
        var list: [ZuriGlobePuff] = []
        var rng = SplitMix(seed: 11)
        let R = Float(ZuriMercator.earthRadius)
        // Clouds: clusters of 4-6 puffs, a long flat base, kept out of the polar caps.
        for _ in 0..<42 {
            let lat = (rng.next() * 2 - 1) * 62, lon = rng.next() * 360 - 180
            let altitude = R * (0.05 + 0.02 * rng.next())
            let base = R * (0.022 + 0.014 * rng.next())
            let count = 4 + Int(rng.next() * 3)
            for i in 0..<count {
                let k = Float(i) / Float(count - 1) - 0.5
                let size = base * (1.0 - abs(k) * 0.9) * (0.85 + 0.3 * rng.next())
                list.append(ZuriGlobePuff(anchor: SIMD4(lat, lon, altitude, size),
                                          offset: SIMD4(k * base * 3.2, (rng.next() - 0.5) * base * 0.8, size * 0.35, 1)))
            }
        }
        puffCount = list.count
        if !list.isEmpty { puffs = device.makeBuffer(bytes: list, length: list.count * MemoryLayout<ZuriGlobePuff>.stride) }
    }

    /// 1x1 black stand-in so a missing optional texture adds nothing.
    /// The Dar patch: 201 x 321 vertices (about 550 m apart) evenly spaced in Mercator across the Dar
    /// window, each carrying its Mercator position and its local city metres.
    private func buildPatch(device: MTLDevice) {
        let columns = 200, rows = 320
        let w = windows.dar
        let projection = DioramaProjection(origin: ZuriCityRenderer.origin)
        func mercatorY(_ lat: Double) -> Double { 0.5 - log(tan(.pi / 4 + lat * .pi / 360)) / (2 * .pi) }
        let y0 = mercatorY(Double(w.z)), y1 = mercatorY(Double(w.x))
        var vertices: [SIMD4<Float>] = []
        vertices.reserveCapacity((columns + 1) * (rows + 1))
        for row in 0...rows {
            let my = y0 + (y1 - y0) * Double(row) / Double(rows)
            let lat = atan(sinh(.pi * (1 - 2 * my))) * 180 / .pi
            for column in 0...columns {
                let lon = Double(w.y) + Double(w.w - w.y) * Double(column) / Double(columns)
                let mx = (lon + 180) / 360
                let local = projection.local(longitude: lon, latitude: lat)
                vertices.append(SIMD4(Float(mx), Float(my), Float(local.x), Float(local.y)))
            }
        }
        func quad(_ row: Int, _ column: Int) -> [UInt16] {
            let a = UInt16(row * (columns + 1) + column), b = a + 1
            let c = a + UInt16(columns + 1), d = c + 1
            return [a, c, b, b, c, d]
        }
        var orders: [[UInt16]] = [[], [], [], []]
        for row in 0..<rows { for column in 0..<columns { orders[0] += quad(row, column) } }                  // north first
        for row in (0..<rows).reversed() { for column in 0..<columns { orders[1] += quad(row, column) } }       // south first
        for column in (0..<columns).reversed() { for row in 0..<rows { orders[2] += quad(row, column) } }    // east first
        for column in 0..<columns { for row in 0..<rows { orders[3] += quad(row, column) } }                 // west first
        patchVertices = device.makeBuffer(bytes: vertices, length: vertices.count * MemoryLayout<SIMD4<Float>>.stride)
        patchIndices = orders.compactMap { device.makeBuffer(bytes: $0, length: $0.count * 2) }
        patchIndexCount = orders[0].count
    }

    private static func blackTexture(device: MTLDevice) -> MTLTexture? {
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r8Unorm, width: 1, height: 1, mipmapped: false)
        guard let t = device.makeTexture(descriptor: d) else { return nil }
        var zero: UInt8 = 0
        t.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0, withBytes: &zero, bytesPerRow: 1)
        return t
    }

    private func loadWindows() {
        guard let url = ZuriTextures.resource("globe", "json"), let data = try? Data(contentsOf: url),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: [String: Double]] else { return }
        func window(_ key: String) -> SIMD4<Float>? {
            guard let w = json[key], let s = w["south"], let west = w["west"], let n = w["north"], let e = w["east"] else { return nil }
            return SIMD4(Float(s), Float(west), Float(n), Float(e))
        }
        if let t = window("tanzania") { windows.tanzania = t }
        if let d = window("dar") { windows.dar = d }
    }

    public func draw(_ encoder: MTLRenderCommandEncoder, camera: ZuriCamera, size: CGSize, pixels: CGSize, night: Bool, style: ZuriStyle,
              matrices precomputedMatrices: ZuriCamera.Matrices? = nil) {
        guard let skyPipeline, let globePipeline, let vertexBuffer, let indexBuffer, let land else { return }
        let m = precomputedMatrices ?? camera.matrices(size: size)
        var u = ZuriGlobeUniforms()
        u.viewProjection = DioramaFrame.float(m.viewProjection)
        u.inverseViewProjection = DioramaFrame.float(m.viewProjection.inverse)
        u.eye = SIMD4(Float(m.eye.x), Float(m.eye.y), Float(m.eye.z), Float(m.distance))
        u.camera = SIMD4(Float(camera.latitude), Float(camera.longitude), Float(camera.flatness), Float(camera.zoom))
        let unit = ZuriMercator.unit(latitude: camera.latitude, longitude: camera.longitude)
        let worldMetres = ZuriMercator.worldSize(zoom: camera.zoom) * m.metresPerPoint
        u.mercator = SIMD4(Float(unit.x), Float(unit.y), Float(worldMetres), night ? 1 : 0)
        var fromDar = SIMD2<Double>(unit.x, unit.y) - ZuriWaterShader.darMercator
        fromDar.x -= fromDar.x.rounded()
        u.mercatorLow = SIMD4(Float(unit.x - Double(Float(unit.x))), Float(unit.y - Double(Float(unit.y))), Float(fromDar.x), Float(fromDar.y))
        u.tanzania = windows.tanzania
        u.dar = windows.dar
        let propsFade = Float(1 - min(max((camera.zoom - 3.4) / 1.3, 0), 1))
        u.screen = SIMD4(Float(pixels.width), Float(pixels.height), 0, propsFade)
        // Earth-fixed to local east/north/up at the centre.
        let lat0 = camera.latitude * .pi / 180, lon0 = camera.longitude * .pi / 180
        let east = SIMD3<Float>(Float(-sin(lon0)), Float(cos(lon0)), 0)
        let north = SIMD3<Float>(Float(-sin(lat0) * cos(lon0)), Float(-sin(lat0) * sin(lon0)), Float(cos(lat0)))
        let up = SIMD3<Float>(Float(cos(lat0) * cos(lon0)), Float(cos(lat0) * sin(lon0)), Float(sin(lat0)))
        // Rows east/north/up: columns of the transpose.
        u.earthToLocal = simd_float4x4(columns: (SIMD4(east.x, north.x, up.x, 0), SIMD4(east.y, north.y, up.y, 0),
                                                 SIMD4(east.z, north.z, up.z, 0), SIMD4(0, 0, 0, 1)))
        // Key light fixed to the viewer: from the upper left, slightly behind (Zenly-style studio light).
        let eye = simd_normalize(SIMD3<Float>(Float(m.eye.x), Float(m.eye.y), Float(m.eye.z)))
        let b = camera.bearing * .pi / 180
        let hint = SIMD3<Float>(Float(sin(b)), Float(cos(b)), 0)
        let forward = -eye
        let right = simd_normalize(simd_cross(forward, simd_length(simd_cross(forward, hint)) > 1e-4 ? hint : SIMD3(0, 1, 0)))
        let screenUp = simd_cross(right, forward)
        // From orbit the sun comes in low from the side (a dramatic raking light with a visible soft
        // terminator); as the globe unrolls it eases back to the map's studio light so the flat map
        // and the city keep their look.
        let studio = simd_normalize(-0.55 * right + 0.62 * screenUp + 0.56 * eye)
        let raking = simd_normalize(-0.80 * right + 0.50 * screenUp + 0.22 * eye)
        let f = Float(min(max(camera.flatness, 0), 1))
        let orbitBlend = Float(min(max((camera.zoom - 4.5) / 3.0, 0), 1))
        let lightDir = simd_normalize(simd_mix(raking, studio, SIMD3(repeating: max(f, orbitBlend))))
        u.light = SIMD4(lightDir, ZuriWaterShader.darWorldMetres)
        let heights = ZuriGroundHeights.shared
        let usePatch = patchPipeline != nil && patchVertices != nil && patchIndices.count == 4 && heightTexture != nil
            && camera.zoom >= 7 && camera.flatness > 0.5
        u.ground = heights.mapping
        u.terrain = heights.demMapping
        u.relief = SIMD4(ZuriGroundHeights.scale, Float(heights.pad), usePatch ? 1 : 0, plainWhite ? 1 : 0)
        if (plainWhite || mutedLighting) && !night {
            u.h0 = .zero; u.h1 = .zero; u.h2 = .zero; u.h3 = .zero
        } else {
            let atmosphere = ZuriLightingMood.atmosphere(night: night)
            u.h0 = atmosphere.0; u.h1 = atmosphere.1; u.h2 = atmosphere.2; u.h3 = atmosphere.3
        }

        let diagnostics = ZuriDiagnostics.shared.skipped
        encoder.pushDebugGroup("Zuri sky and globe")
        encoder.setDepthStencilState(noDepth)
        encoder.setCullMode(.none)
        encoder.setVertexBytes(&u, length: MemoryLayout<ZuriGlobeUniforms>.stride, index: 1)
        encoder.setFragmentBytes(&u, length: MemoryLayout<ZuriGlobeUniforms>.stride, index: 0)
        if !diagnostics.contains(.sky) {
            encoder.setRenderPipelineState(skyPipeline)
            var sky = ZuriWeather.skyParams(camera: camera, night: night)
            encoder.setFragmentBytes(&sky, length: MemoryLayout<ZuriSkyParams>.stride, index: 1)
            encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        }

        encoder.setRenderPipelineState(globePipeline)
        encoder.setVertexBuffer(vertexBuffer, offset: 0, index: 0)
        bindLift(encoder, land: land)
        encoder.setFragmentTexture(land, index: 0)
        encoder.setFragmentTexture(tanzania ?? land, index: 1)
        encoder.setFragmentTexture(darCoast ?? land, index: 2)
        encoder.setFragmentTexture(biome ?? land, index: 3)
        encoder.setFragmentTexture(detail ?? land, index: 4)
        encoder.setFragmentTexture(darGlow, index: 5)
        encoder.setFragmentTexture(dem, index: 6)
        var look = style
        if !hasDEM { look.dem.w = 0 }
        encoder.setFragmentBytes(&look, length: MemoryLayout<ZuriStyle>.stride, index: 2)
        encoder.setFragmentSamplerState(sampler, index: 0)
        if !diagnostics.contains(.globe) {
            encoder.drawIndexedPrimitives(type: .triangle, indexCount: indexCount, indexType: .uint32, indexBuffer: indexBuffer, indexBufferOffset: 0)
        }

        // The raised Dar patch, painted far to near (no depth: the globe is the backdrop).
        if usePatch, !diagnostics.contains(.patch), let patchPipeline, let patchVertices {
            let b = camera.bearing.truncatingRemainder(dividingBy: 360)
            let bearing = b < 0 ? b + 360 : b
            // Looking north the far rows are the northern ones, so they go first.
            let order = bearing < 45 || bearing >= 315 ? 0 : bearing < 135 ? 2 : bearing < 225 ? 1 : 3
            encoder.setRenderPipelineState(patchPipeline)
            encoder.setVertexBuffer(patchVertices, offset: 0, index: 0)
            encoder.setVertexTexture(heightTexture, index: 0)
            encoder.setVertexTexture(dem, index: 1)
            encoder.drawIndexedPrimitives(type: .triangle, indexCount: patchIndexCount, indexType: .uint16,
                                          indexBuffer: patchIndices[order], indexBufferOffset: 0)
        }

        let props = !diagnostics.contains(.props)
        if props, propsFade > 0.01, let treePipeline, let treeVertices, let treeIndices, let treeInstances, treeCount > 0 {
            // The patch rebinds vertex textures 0/1; the props stand on the raised globe again.
            bindLift(encoder, land: land)
            encoder.setVertexBuffer(treeVertices, offset: 0, index: 0)
            encoder.setVertexBuffer(treeInstances, offset: 0, index: 2)
            func drawTrees() {
                for kind in treeKinds where kind.instanceCount > 0 && kind.indexCount > 0 {
                    encoder.setVertexBufferOffset(kind.vertexOffset, index: 0)
                    encoder.setVertexBufferOffset(kind.instanceOffset, index: 2)
                    encoder.drawIndexedPrimitives(type: .triangle, indexCount: kind.indexCount, indexType: .uint16, indexBuffer: treeIndices,
                                                  indexBufferOffset: kind.indexOffset, instanceCount: kind.instanceCount)
                }
            }
            // Shadows first (flat on the ground along the light) into the alpha mask, then one
            // darkening pass, then the trees standing in them.
            if let treeShadowPipeline, let shadowClearPipeline, let shadowResolvePipeline {
                encoder.setDepthStencilState(noDepth)
                encoder.setRenderPipelineState(shadowClearPipeline)
                encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
                encoder.setRenderPipelineState(treeShadowPipeline)
                encoder.setDepthStencilState(shadowDepth)
                drawTrees()
                encoder.setDepthStencilState(noDepth)
                encoder.setRenderPipelineState(shadowResolvePipeline)
                encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
            }
            encoder.setRenderPipelineState(treePipeline)
            encoder.setDepthStencilState(puffDepth)
            drawTrees()
        }
        if props, propsFade > 0.01, let puffPipeline, let puffVertices, let puffIndices, let puffs, puffCount > 0 {
            encoder.setRenderPipelineState(puffPipeline)
            encoder.setDepthStencilState(puffDepth)
            encoder.setVertexBuffer(puffVertices, offset: 0, index: 0)
            encoder.setVertexBuffer(puffs, offset: 0, index: 2)
            encoder.drawIndexedPrimitives(type: .triangle, indexCount: puffIndexCount, indexType: .uint16, indexBuffer: puffIndices,
                                          indexBufferOffset: 0, instanceCount: puffCount)
        }
        if props {
            drawGuides(encoder, camera: camera, matrices: m, size: size, land: land)
        } else {
            gemOnScreen = false
        }
        encoder.popDebugGroup()
    }

    /// The ground-lift inputs (`globeLift`) for vertex functions: land at 0, biome at 1, the sampler.
    private func bindLift(_ encoder: MTLRenderCommandEncoder, land: MTLTexture) {
        encoder.setVertexTexture(land, index: 0)
        encoder.setVertexTexture(biome ?? land, index: 1)
        encoder.setVertexSamplerState(sampler, index: 0)
    }

    private struct GemInstance {
        var anchor: SIMD4<Float>
        var colour: SIMD4<Float>
        var params: SIMD4<Float>
    }

    /// Tanzanite: deep violet-blue.
    private static let tanzaniteColour = SIMD3<Float>(0.36, 0.30, 0.88)

    /// Gem size and hover height in metres for a guide at the current scale (shared with tapping).
    public static func guideMetrics(_ g: Guide, metresPerPoint: Double) -> (size: Double, hover: Double) {
        let size = Double(g.points) * 0.5 * metresPerPoint
        return (size, size * 2.6)
    }

    private func drawGuides(_ encoder: MTLRenderCommandEncoder, camera: ZuriCamera, matrices: ZuriCamera.Matrices,
                            size: CGSize, land: MTLTexture) {
        gemOnScreen = false
        guard let gemPipeline, let gemVertices, gemVertexCount > 0 else { return }
        // Seconds since launch, kept small so the float stays precise.
        let seconds = Float((CACurrentMediaTime() - started).truncatingRemainder(dividingBy: 3600))
        var back: [GemInstance] = [], front: [GemInstance] = [], halos: [GemInstance] = []
        for g in Self.guides(zoom: camera.zoom) where g.alpha > 0.01 {
            let metrics = Self.guideMetrics(g, metresPerPoint: matrices.metresPerPoint)
            let anchor = SIMD4<Float>(Float(g.latitude), Float(g.longitude), Float(metrics.hover), Float(metrics.size))
            let colour = SIMD4<Float>(Self.tanzaniteColour, g.alpha)
            // params: x kind (0 crystal, 3 halo; no ground shadow), y side (0 back faces, 1 front), w seconds.
            halos.append(GemInstance(anchor: anchor, colour: colour, params: SIMD4(3, 0, 0, seconds)))
            back.append(GemInstance(anchor: anchor, colour: colour, params: SIMD4(0, 0, 0, seconds)))
            front.append(GemInstance(anchor: anchor, colour: colour, params: SIMD4(0, 1, 0, seconds)))
            // On screen and on the near side of the globe: the map keeps drawing it floating.
            if !gemOnScreen, let p = camera.point(for: CLLocationCoordinate2D(latitude: g.latitude, longitude: g.longitude),
                                                  size: size, height: metrics.hover, matrices: matrices) {
                let visibleSide = camera.flatness >= 0.5
                    || ZuriCamera.sphereLocal(CLLocationCoordinate2D(latitude: g.latitude, longitude: g.longitude), around: camera.centre).z
                        > ZuriMercator.earthRadius * 0.17
                let margin = 60.0
                gemOnScreen = visibleSide && p.x > -margin && p.x < size.width + margin && p.y > -margin && p.y < size.height + margin
            }
        }
        guard !front.isEmpty else { return }
        encoder.setRenderPipelineState(gemPipeline)
        bindLift(encoder, land: land)
        encoder.setVertexBuffer(gemVertices, offset: 0, index: 0)
        // The soft glow behind, then the crystal's far facets seen through its near ones (no depth
        // writes, so it stays see-through). It floats free: no shadow on the ground.
        let groups: [([GemInstance], MTLDepthStencilState?)] = [(halos, beamDepth), (back, beamDepth), (front, beamDepth)]
        for (list, depth) in groups where !list.isEmpty {
            var items = list
            encoder.setDepthStencilState(depth)
            encoder.setVertexBytes(&items, length: items.count * MemoryLayout<GemInstance>.stride, index: 2)
            encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: gemVertexCount, instanceCount: items.count)
        }
    }

    public static let source = """
    #include <metal_stdlib>
    using namespace metal;

    struct GlobeUniforms {
        float4x4 viewProjection;
        float4x4 inverseViewProjection;
        float4x4 earthToLocal;
        float4 eye;
        float4 camera;
        float4 mercator;
        float4 tanzania;
        float4 dar;
        float4 screen;
        float4 light;
        float4 mercatorLow;
        float4 ground;
        float4 terrain;
        float4 relief;
        float4 h0;
        float4 h1;
        float4 h2;
        float4 h3;
    };

    \(ZuriLightingMood.msl)

    constant float R = 6378137.0;

    \(ZuriGroundHeights.msl)
    constant float PI_F = 3.14159265358979;

    // Palette (sRGB), from the city's style: pale sky-blue sea, dusty Dar ground, purple-blue shadows.
    constant float3 DAY_DEEP = float3(0.510, 0.769, 0.910);
    constant float3 DAY_SEA = float3(0.620, 0.835, 0.937);
    constant float3 DAY_SHALLOW = float3(0.761, 0.918, 0.957);
    constant float3 CITY_GROUND = float3(0.804, 0.733, 0.596);   // #CDBB98, the baked tiles' residential ground
    constant float3 DAY_OUTLINE = float3(0.851, 0.596, 0.329);
    constant float3 DAY_SPACE_TOP = float3(0.659, 0.792, 0.925);
    constant float3 DAY_SPACE = float3(0.812, 0.890, 0.961);    // #CFE3F5 haze top
    constant float3 DAY_HALO = float3(0.957, 0.984, 1.0);
    constant float3 DAY_HORIZON = float3(0.663, 0.796, 0.922);  // #A9CBEB fog
    constant float3 SHADOW_TINT = float3(0.494, 0.490, 0.702);   // #7E7DB3
    // The globe from orbit: dark space with only the globe lit, a thin blue rim of atmosphere, a dark
    // ocean that lightens over the shelf, and a natural dim far side (no purple dusk).
    constant float3 GLOBE_SPACE_TOP = float3(0.004, 0.006, 0.016);   // #010204 near black
    constant float3 GLOBE_SPACE = float3(0.012, 0.020, 0.047);       // #03050C
    constant float3 GLOBE_HALO = float3(0.380, 0.600, 1.0);          // #6199FF
    constant float3 GLOBE_SHADE = float3(0.150, 0.165, 0.230);       // the dim far side of the land
    constant float3 GLOBE_DEEP = float3(0.031, 0.106, 0.212);        // #081B36 open ocean
    constant float3 GLOBE_SEA = float3(0.051, 0.165, 0.302);         // #0D2A4D offshore
    constant float3 GLOBE_SHELF = float3(0.110, 0.322, 0.420);       // #1C526B continental shelf
    constant float3 GLOBE_NIGHT_DEEP = float3(0.012, 0.031, 0.082);
    constant float3 GLOBE_NIGHT_SEA = float3(0.020, 0.051, 0.125);
    constant float3 ROCK = float3(0.612, 0.553, 0.529);              // warm stone #9C8D87
    constant float3 ROCK_HIGH = float3(0.545, 0.522, 0.580);         // cool high rock #8B8594
    constant float3 NIGHT_DEEP = float3(0.055, 0.137, 0.322);
    constant float3 NIGHT_SEA = float3(0.082, 0.200, 0.420);
    constant float3 NIGHT_SHALLOW = float3(0.133, 0.302, 0.553);
    constant float3 NIGHT_LAND_TINT = float3(0.17, 0.20, 0.30);
    constant float3 NIGHT_OUTLINE = float3(0.957, 0.659, 0.353);
    constant float3 NIGHT_SPACE = float3(0.008, 0.012, 0.035);
    constant float3 NIGHT_HALO = float3(0.310, 0.545, 1.0);
    constant float3 NIGHT_HORIZON = float3(0.105, 0.180, 0.380);
    constant float3 CITY_LIGHT = float3(1.0, 0.74, 0.40);

    float hash(float2 p) { return fract(sin(dot(p, float2(127.1, 311.7))) * 43758.5453); }
    float noise(float2 p) {
        float2 i = floor(p), f = fract(p);
        float2 w = f * f * (3.0 - 2.0 * f);
        return mix(mix(hash(i), hash(i + float2(1, 0)), w.x), mix(hash(i + float2(0, 1)), hash(i + float2(1, 1)), w.x), w.y);
    }
    // Value noise on a lattice that wraps every 289 cells, so it stays well behaved at the huge cell
    // numbers of a street-level Mercator position (and has no seam where it wraps).
    float wrappedNoise(float2 p) {
        float2 i = floor(p), f = fract(p);
        float2 w = f * f * (3.0 - 2.0 * f);
        float2 a = fmod(i, 289.0), b = fmod(i + 1.0, 289.0);
        return mix(mix(hash(a), hash(float2(b.x, a.y)), w.x), mix(hash(float2(a.x, b.y)), hash(b), w.x), w.y);
    }

    \(ZuriWaterShader.msl)

    \(ZuriStyle.msl)

    // Physical light from orbit: a warm, softened sun (golden near the terminator) and a deep cool sky
    // by day, moonlight by night. Lower than full white so the globe reads dramatic, not blown out.
    constant float3 SUN_DAY = float3(0.98, 0.86, 0.70);
    constant float3 SUN_LOW = float3(1.00, 0.56, 0.30);
    constant float3 SKY_DAY = float3(0.15, 0.20, 0.32);
    constant float3 SUN_MOON = float3(0.30, 0.38, 0.62);
    constant float3 SKY_MOON = float3(0.05, 0.07, 0.13);

    // The sun's colour at a point by its height above the local horizon (n.l): warm gold at the
    // terminator, a soft warm white high up.
    float3 globeSun(float ndl, bool night) { return night ? SUN_MOON : mix(SUN_LOW, SUN_DAY, smoothstep(0.0, 0.5, ndl)); }
    // A filmic shoulder so lit land never clips to white.
    float3 globeTone(float3 c) { return 1.0 - exp(-c * 1.3); }

    float2 globeWorldUV(float latDeg, float lonDeg) { return float2((lonDeg + 180.0) / 360.0, (90.0 - latDeg) / 180.0); }

    // How far the globe's ground stands out of the sphere (metres). Mountains are removed at the
    // owner's request: the globe is a smooth sphere and its relief is light and shadow only. Kept as
    // one function so every globe vertex and prop still asks the same place.
    // Every globe vertex and every prop standing on it uses this, so trees and gems sit on the ground.
    float globeLift(float2 world, float zoom, float flat, texture2d<float> biome, texture2d<float> land, sampler s) {
        return 0.0;
    }

    struct SkyOut { float4 position [[position]]; float2 ndc; };

    vertex SkyOut zuriSkyVertex(uint vid [[vertex_id]], constant GlobeUniforms &u [[buffer(1)]]) {
        float2 p = float2((vid << 1) & 2, vid & 2) * 2.0 - 1.0;
        SkyOut o; o.position = float4(p, 0.0, 1.0); o.ndc = p; return o;
    }

    // Latitude (degrees) of a point given in the centre's local frame (sphere centre at (0,0,-R)).
    float localLatitude(float3 q, float lat0) {
        float3 s = normalize(q + float3(0.0, 0.0, R));
        return asin(clamp(s.y * cos(lat0) + s.z * sin(lat0), -1.0, 1.0)) * 180.0 / PI_F;
    }

    // Weather and sun for the flat map's sky (`ZuriSkyParams`).
    struct SkyParams { float4 sun; float4 sunColour; float4 clouds; float4 flash; float4 misc; };

    // Cloud field: five octaves of wrapped value noise (each octave exactly twice the last, so the
    // whole field repeats on the lattice's 289-cell period and the drift can wrap without a seam).
    // `detail` (1..5) fades the fine octaves out with distance so far cloud never sparkles.
    float skyCloudNoise(float2 p, float detail) {
        float n = 0.0, a = 0.5, sum = 0.0;
        for (int i = 0; i < 5; i++) {
            float k = saturate(detail - float(i));
            if (k <= 0.0) break;
            n += (wrappedNoise(p) - 0.5) * a * k; sum += a; p *= 2.0; a *= 0.5;
        }
        return 0.5 + n / max(sum, 1e-3) * 1.6;
    }

    // 3D value noise for cloud billows (no wrap needed: only fine detail, it may repeat).
    float cloudHash3(float3 p) { return fract(sin(dot(p, float3(127.1, 311.7, 74.7))) * 43758.5453); }
    float cloudNoise3(float3 p) {
        float3 i = floor(p), f = fract(p);
        f = f * f * (3.0 - 2.0 * f);
        float a = mix(mix(cloudHash3(i), cloudHash3(i + float3(1, 0, 0)), f.x),
                      mix(cloudHash3(i + float3(0, 1, 0)), cloudHash3(i + float3(1, 1, 0)), f.x), f.y);
        float b = mix(mix(cloudHash3(i + float3(0, 0, 1)), cloudHash3(i + float3(1, 0, 1)), f.x),
                      mix(cloudHash3(i + float3(0, 1, 1)), cloudHash3(i + float3(1, 1, 1)), f.x), f.y);
        return mix(a, b, f.z);
    }
    // Density of the cumulus slab at a point: `xy` metres (wind applied), `h` 0 at the base, 1 at the top.
    float cloudDensity(float2 xy, float h, float threshold, float dist, float dark) {
        if (h <= 0.0 || h >= 1.0) return 0.0;
        // Where clouds stand: cells of about 1.4 km of the wrapped field (same period as the drift wrap).
        float cov = skyCloudNoise(xy / 1400.0, 3.0);
        // Flat base, domed tops: the threshold rises with height, more steeply near the top.
        float need = threshold + 0.10 * h + 0.32 * h * h;
        float d = cov - need;
        if (d < -0.12) return 0.0;
        // Billows: 3D noise eats the edges; fine octave only while near enough to see it.
        float3 p = float3(xy, h * 1800.0) / 420.0;
        float e = cloudNoise3(p) * 0.65;
        float fine = 1.0 - smoothstep(6000.0, 16000.0, dist);
        e += cloudNoise3(p * 2.7 + 5.3) * 0.35 * fine;
        d -= (e - 0.35) * 0.20 * (0.6 + h);
        // Soft underside in the first metres of the base.
        d *= smoothstep(0.0, 0.06, h);
        return saturate(d * mix(7.0, 5.0, dark));
    }

    // The flat map's sky along `dir` (local, z up): a soft gradient that meets the ground haze exactly
    // at the horizon, the sun (or moon and stars), and one layer of painterly cumulus that drifts with
    // the wind, greys and lowers in rain, and lights up with lightning.
    float3 flatSkyColour(float3 dir, float3 eye, float2 pix, constant SkyParams &w, bool night, constant GlobeUniforms &gu) {
        // Cinematic Miniature: the horizon is the haze colour of this bearing (pale gold toward the sun,
        // soft blue-violet opposite; teal toward the moon and a warm city glow away at night).
        bool cine = gu.h1.w > 0.5;
        float3 horizon = cine ? zuriCineHorizon(dir.xy, gu.h0, gu.h1, gu.h2) : (night ? NIGHT_HORIZON : DAY_HORIZON * 1.12);
        float cover = w.clouds.x, dark = w.clouds.y;
        float3 S = normalize(w.sun.xyz);
        float low = w.sunColour.w;
        float el = dir.z;
        float rise = smoothstep(-0.02, 0.62, el);
        float3 zenith = cine ? gu.h3.rgb : (night ? float3(0.010, 0.018, 0.055) : float3(0.30, 0.50, 0.84));
        zenith = mix(zenith, night ? float3(0.035, 0.040, 0.055) : float3(0.40, 0.44, 0.50), dark * 0.85);
        float3 sky = mix(horizon, zenith, pow(rise, 0.8));
        // Above the horizon (never at it, so the ground haze stays seamless): a warm band toward a low
        // sun, a cooler one opposite, and the glow around the sun or moon.
        float above = smoothstep(0.0, 0.035, el);
        float mu = dot(dir, S);
        float2 hd = normalize(dir.xy + 1e-5), hs = normalize(S.xy + 1e-5);
        float toward = dot(hd, hs) * 0.5 + 0.5;
        float clearSky = 1.0 - dark * 0.8;
        if (!night) {
            float band = exp(-max(el, 0.0) * 7.0) * low * clearSky;
            sky = mix(sky, sky * float3(1.20, 0.96, 0.82) + w.sunColour.rgb * 0.10, above * band * pow(toward, 2.5));
            sky = mix(sky, sky * float3(0.92, 0.94, 1.06), above * band * (1.0 - toward) * 0.5);
            sky += w.sunColour.rgb * (pow(max(mu, 0.0), 6.0) * 0.16 + pow(max(mu, 0.0), 90.0) * 0.45) * above * clearSky;
        } else {
            sky += float3(0.30, 0.38, 0.60) * pow(max(mu, 0.0), 40.0) * 0.18 * above * clearSky;
            // The city's sodium glow lifts the lowest sky.
            sky += CITY_LIGHT * 0.06 * exp(-max(el, 0.0) * 9.0) * above;
            // Stars, fixed to the sky (cells on the direction, round points about 2 px wide).
            float3 g = dir * 300.0;
            float3 cell = floor(g);
            float hs3 = fract(sin(dot(cell, float3(12.9898, 78.233, 37.719))) * 43758.5453);
            float3 off = float3(fract(hs3 * 13.1), fract(hs3 * 71.7), fract(hs3 * 29.3)) * 0.5 + 0.25;
            float d = length(fract(g) - off);
            float star = step(0.9965, hs3) * smoothstep(0.30, 0.0, d) * (0.55 + 0.45 * fract(hs3 * 977.0));
            float twinkle = 0.75 + 0.25 * sin(w.misc.x * 3.0 + hs3 * 400.0);
            sky += float3(0.92, 0.95, 1.0) * star * twinkle * smoothstep(0.03, 0.25, el) * (1.0 - dark);
        }
        // Sun disc or moon, softened at the rim.
        float disc = smoothstep(0.99955, 0.99975, mu);
        float3 discColour = night ? float3(0.86, 0.90, 1.0) * (0.85 + 0.15 * noise(dir.xy * 900.0))
                                  : mix(float3(1.0, 0.97, 0.90), w.sunColour.rgb, 0.45) * 1.6;
        float sunVisible = above;

        // Clouds: a layer at 1.8 km (1.1 km in storms) above the ground, seen from below.
        float3 colour = sky;
        // High cirrus at 7.5 km first (behind everything): thin wind-combed streaks.
        if (el > 0.01 && eye.z < 7000.0) {
            float t = (7500.0 - eye.z) / el;
            float2 p = (eye.xy + dir.xy * t + w.clouds.zw * 1.7) / 5200.0;
            float2 st = float2(p.x * 0.45 + p.y * 0.2, p.y * 2.4 - p.x * 0.3);
            float c = skyCloudNoise(st, clamp(4.0 - log2(max(t, 1.0) / 9000.0), 1.0, 4.0));
            float cir = smoothstep(0.55, 0.85, c) * smoothstep(0.01, 0.12, el) * (0.55 - 0.4 * dark);
            float3 cc = night ? float3(0.10, 0.12, 0.18) : mix(float3(1.0, 0.97, 0.93), w.sunColour.rgb, 0.4 * low);
            colour = mix(colour, cc, cir * 0.6);
        }
        // Volumetric cumulus: a real slab of cloud (base 1.5 km, 1.1 km in storms) marched through
        // along the view ray. A wide coverage field decides where clouds stand, the height profile
        // rounds every cloud into a flat-bottomed, domed tower, and 3D noise erodes the edges into
        // billows. Each step is lit by a short shadow probe toward the sun (Beer-Lambert plus the
        // "powder" darkening of dense cores), so tops glow, bases shade and towers cast onto each other.
        float shape = 0.0;
        float base = mix(1500.0, 1050.0, dark);
        float topH = base + mix(1300.0, 2400.0, dark);
        if (el > 0.003 && eye.z < base) {
            float t0 = (base - eye.z) / el;
            float t1 = min((topH - eye.z) / el, t0 + 9000.0);
            if (t0 < 70000.0) {
                float threshold = mix(0.62, 0.36, cover);
                float3 sunL = night ? normalize(float3(-0.35, 0.45, 0.82)) : S;
                float3 litC = night ? float3(0.20, 0.23, 0.32) : mix(float3(1.0, 0.985, 0.96), w.sunColour.rgb, 0.45 * low) * 1.05;
                litC = mix(litC, night ? float3(0.08, 0.085, 0.10) : float3(0.62, 0.64, 0.68), dark);
                float3 ambTop = night ? float3(0.06, 0.07, 0.11) : mix(zenith, float3(0.80, 0.84, 0.90), 0.55);
                float3 ambBase = night ? float3(0.03, 0.035, 0.06) : float3(0.46, 0.52, 0.62);
                ambBase = mix(ambBase, night ? float3(0.02, 0.022, 0.03) : float3(0.24, 0.26, 0.31), dark);
                float phase = 0.55 + 0.9 * pow(max(dot(dir, sunL), 0.0), 6.0);
                const int STEPS = 22;
                float dt = (t1 - t0) / float(STEPS);
                float jitter = fract(sin(dot(pix + dir.xy * 997.0, float2(12.9898, 78.233))) * 43758.5453);
                float trans = 1.0;
                float3 acc = float3(0.0);
                float2 wind = w.clouds.zw;
                for (int k = 0; k < STEPS; k++) {
                    float t = t0 + (float(k) + jitter) * dt;
                    float3 q = eye + dir * t;
                    float2 xy = q.xy + wind;
                    float h = (q.z - base) / (topH - base);
                    float d = cloudDensity(xy, h, threshold, t, dark);
                    if (d <= 0.0) continue;
                    // Shadow probe toward the light: two samples up the slope of the sun.
                    float3 s1 = q + sunL * 220.0, s2 = q + sunL * 650.0;
                    float o1 = cloudDensity(s1.xy + wind, (s1.z - base) / (topH - base), threshold, t * 2.0, dark);
                    float o2 = cloudDensity(s2.xy + wind, (s2.z - base) / (topH - base), threshold, t * 3.0, dark);
                    float sunT = exp(-(o1 * 1.6 + o2 * 1.2) * 2.2);
                    float powder = 1.0 - exp(-d * 4.0);
                    float3 amb = mix(ambBase, ambTop, saturate(h * 1.2));
                    float3 c = amb * (0.65 + 0.35 * h) + litC * sunT * phase * mix(0.6, 1.0, powder) * 1.1;
                    if (night) c += CITY_LIGHT * 0.10 * (1.0 - h) * (0.4 + 0.6 * dark);
                    float a = 1.0 - exp(-d * dt * 0.0045);
                    acc += trans * a * c;
                    trans *= 1.0 - a;
                    if (trans < 0.02) break;
                }
                shape = 1.0 - trans;
                // Lightning lights the deck from inside, brightest toward the strike.
                if (w.flash.x > 0.0) {
                    float2 boltDir = float2(sin(w.flash.y), cos(w.flash.y));
                    float nearBolt = pow(saturate(dot(hd, boltDir)), 12.0);
                    acc += float3(0.70, 0.76, 1.0) * w.flash.x * (0.25 + 1.1 * nearBolt) * shape;
                }
                // Far clouds melt into the horizon haze (aerial perspective).
                float haze = 1.0 - exp(-t0 / 26000.0);
                float3 cloud = shape > 1e-4 ? acc / shape : sky;
                cloud = mix(cloud, horizon, haze * 0.85);
                shape *= smoothstep(0.003, 0.03, el);
                colour = mix(sky, cloud, shape);
            }
        }
        colour = mix(colour, discColour, disc * sunVisible * (1.0 - shape) * (1.0 - dark));
        // Storm sky flashes as a whole too.
        colour += float3(0.55, 0.60, 0.80) * w.flash.x * 0.18 * dark * above;
        // The bolt: a jagged white line from the cloud base down to the horizon.
        if (w.flash.w > 0.01) {
            float az = atan2(dir.x, dir.y);
            float da = az - w.flash.y;
            da -= 6.2831853 * floor(da / 6.2831853 + 0.5);
            float top = 0.16;
            float y = saturate(el / top);
            float seed = w.flash.z;
            float x = (noise(float2(y * 6.0, seed)) - 0.5) * 0.050 + (noise(float2(y * 23.0, seed + 5.0)) - 0.5) * 0.016
                    + (noise(float2(y * 70.0, seed + 9.0)) - 0.5) * 0.005;
            // A fork leaving the main channel halfway down.
            float fx = x + (0.5 - y) * 0.06 * step(y, 0.5) + (noise(float2(y * 40.0, seed + 2.0)) - 0.5) * 0.01;
            float pxAngle = 0.6435 / max(pix.x, 1.0);   // radians per pixel at the map's lens
            float d1 = abs(da - x), d2 = abs(da - fx) + step(0.5, y);
            float core = 1.0 - smoothstep(pxAngle * 0.8, pxAngle * 2.2, d1);
            core = max(core, (1.0 - smoothstep(pxAngle * 0.5, pxAngle * 1.6, d2)) * smoothstep(0.0, 0.25, y) * 0.8);
            float glow = exp(-d1 / (pxAngle * 14.0)) * 0.45;
            float span = step(0.0, el) * (1.0 - smoothstep(top * 0.92, top, el));
            colour += float3(0.85, 0.90, 1.0) * (core + glow) * span * w.flash.w * 1.6;
        }
        return colour;
    }

    fragment float4 zuriSkyFragment(SkyOut in [[stage_in]], constant GlobeUniforms &u [[buffer(0)]],
                                    constant SkyParams &w [[buffer(1)]]) {
        bool night = u.mercator.w > 0.5;
        float4 a = u.inverseViewProjection * float4(in.ndc, 0.0, 1.0);
        float4 b = u.inverseViewProjection * float4(in.ndc, 1.0, 1.0);
        float3 origin = a.xyz / a.w;
        float3 dir = normalize(b.xyz / b.w - origin);
        float flat = u.camera.z;
        // Uniform fast path: flat city zooms skip the globe rim, starfield and polar aurora.
        if (flat >= 0.999) {
            return float4(flatSkyColour(dir, u.eye.xyz, float2(u.screen.y, u.camera.w), w, night, u), 1.0);
        }
        // Space: near black by day and night (only the globe is lit), with faint stars.
        float3 space = night ? NIGHT_SPACE : mix(GLOBE_SPACE, GLOBE_SPACE_TOP, smoothstep(-0.9, 0.9, in.ndc.y));
        float3 halo = night ? NIGHT_HALO : GLOBE_HALO;
        float3 oc = u.eye.xyz - float3(0.0, 0.0, -R);
        float closest = length(cross(oc, dir));
        float along = dot(-oc, dir);
        float h = max(closest - R, 0.0) / R;            // height of the ray's closest pass above the surface
        float front = along > 0.0 ? 1.0 : 0.0;
        // Atmosphere: a bright rim hugging the limb, fading out in a wide soft glow.
        float rim = night ? front * (exp(-h * 45.0) * 0.80 + exp(-h * 11.0) * 0.22)
                          : front * (exp(-h * 70.0) * 0.85 + exp(-h * 16.0) * 0.14);
        float3 globeSky = night ? space + halo * rim * 0.45 : mix(space, halo, saturate(rim));
        {
            float2 cell = floor(in.position.xy / 2.5);
            float star = step(0.9955, hash(cell));
            float big = step(0.9993, hash(cell + 19.0));
            float twinkle = 0.45 + 0.55 * hash(cell + 3.0);
            globeSky += (star * 0.5 + big * 0.6) * twinkle * (night ? 1.0 : 0.45) * (1.0 - saturate(rim * 1.5))
                      * (1.0 - flat) * float3(0.92, 0.95, 1.0);
        }
        if (night) {
            // Aurora: soft green-to-violet curtains above the polar limb.
            float3 nearest = u.eye.xyz + dir * along;
            float lat = localLatitude(nearest, u.camera.x * PI_F / 180.0);
            float polar = smoothstep(52.0, 70.0, abs(lat));
            float band = smoothstep(0.004, 0.03, h) * (1.0 - smoothstep(0.05, 0.16, h));
            float2 sp = in.position.xy / max(u.screen.y, 1.0);
            float curtain = noise(float2(sp.x * 22.0, 0.5)) * 0.6 + noise(float2(sp.x * 55.0 + 3.0, 1.0)) * 0.4;
            float3 aurora = mix(float3(0.25, 1.0, 0.65), float3(0.62, 0.35, 1.0), smoothstep(0.03, 0.12, h));
            globeSky += aurora * polar * band * curtain * front * 0.55;
        }
        // Flat map: sky fades from a pale horizon haze into the sky colour above.
        float3 flatSky = flat > 0.001 ? flatSkyColour(dir, u.eye.xyz, float2(u.screen.y, u.camera.w), w, night, u) : float3(0.0);
        return float4(mix(globeSky, flatSky, flat), 1.0);
    }

    struct GlobeOut {
        float4 position [[position]];
        float2 mercator;
        float3 normal;
        float3 local;
        float2 delta;
        float patch;
    };

    vertex GlobeOut zuriGlobeVertex(uint vid [[vertex_id]], const device float2 *grid [[buffer(0)]],
                                    constant GlobeUniforms &u [[buffer(1)]],
                                    texture2d<float> land [[texture(0)]], texture2d<float> biome [[texture(1)]],
                                    sampler ls [[sampler(0)]]) {
        float2 m = grid[vid];
        float lon = (m.x * 360.0 - 180.0) * PI_F / 180.0;
        float lat = atan(sinh(PI_F * (1.0 - 2.0 * m.y)));
        float lat0 = u.camera.x * PI_F / 180.0, lon0 = u.camera.y * PI_F / 180.0;
        float dl = lon - lon0;
        float3 s = float3(cos(lat) * sin(dl),
                          sin(lat) * cos(lat0) - cos(lat) * sin(lat0) * cos(dl),
                          sin(lat) * sin(lat0) + cos(lat) * cos(lat0) * cos(dl));
        float3 sphere = s * R - float3(0.0, 0.0, R);
        // Two-step difference (high part, then the low remainder) keeps the flat map steady to the millimetre.
        float dx = (m.x - u.mercator.x) - u.mercatorLow.x;
        dx -= round(dx);
        float dy = (m.y - u.mercator.y) - u.mercatorLow.y;
        float3 plane = float3(dx * u.mercator.z, -dy * u.mercator.z, 0.0);
        float t = u.camera.z;
        float3 n = normalize(mix(s, float3(0.0, 0.0, 1.0), t));
        float lift = globeLift(globeWorldUV(lat * 180.0 / PI_F, lon * 180.0 / PI_F), u.camera.w, t, biome, land, ls);
        float3 p = mix(sphere, plane, t) + n * lift;
        GlobeOut o;
        o.position = u.viewProjection * float4(p, 1.0);
        o.mercator = m;
        o.normal = n;
        o.local = p;
        o.delta = float2(dx, dy);
        o.patch = 0.0;
        return o;
    }

    // The Dar patch: the same placement as the globe grid, lifted along the up direction by the
    // engine's one ground height (exaggerated when zoomed out, real metres at city zooms).
    vertex GlobeOut zuriGlobePatchVertex(uint vid [[vertex_id]], const device float4 *grid [[buffer(0)]],
                                         constant GlobeUniforms &u [[buffer(1)]],
                                         texture2d<float> zhm [[texture(0)]], texture2d<float> dem [[texture(1)]]) {
        float4 g = grid[vid];
        float2 m = g.xy;
        float lon = (m.x * 360.0 - 180.0) * PI_F / 180.0;
        float lat = atan(sinh(PI_F * (1.0 - 2.0 * m.y)));
        float lat0 = u.camera.x * PI_F / 180.0, lon0 = u.camera.y * PI_F / 180.0;
        float dl = lon - lon0;
        float3 s = float3(cos(lat) * sin(dl),
                          sin(lat) * cos(lat0) - cos(lat) * sin(lat0) * cos(dl),
                          sin(lat) * sin(lat0) + cos(lat) * cos(lat0) * cos(dl));
        float3 sphere = s * R - float3(0.0, 0.0, R);
        float dx = (m.x - u.mercator.x) - u.mercatorLow.x;
        dx -= round(dx);
        float dy = (m.y - u.mercator.y) - u.mercatorLow.y;
        float3 plane = float3(dx * u.mercator.z, -dy * u.mercator.z, 0.0);
        float t = u.camera.z;
        float3 n = normalize(mix(s, float3(0.0, 0.0, 1.0), t));
        float h = zuriGroundMetres(g.zw, u.ground, u.terrain, u.relief.xy, zhm, dem);
        float3 p = mix(sphere, plane, t) + n * h;
        GlobeOut o;
        o.position = u.viewProjection * float4(p, 1.0);
        o.mercator = m;
        o.normal = n;
        o.local = p;
        o.delta = float2(dx, dy);
        o.patch = 1.0;
        return o;
    }

    float edge(float sdf) {
        float w = max(fwidth(sdf), 1e-4);
        return smoothstep(0.5 - w, 0.5 + w, sdf);
    }

    // The world normal map's east / north slope, stored as 0.5 + 0.5 * sign(n) * sqrt(|n|).
    float2 globeNormal(float2 c) { float2 v = c * 2.0 - 1.0; return sign(v) * v * v; }

    // Value-noise clay patches for the ground (warped, two layers), in octave cells.
    float zgPatchField(float2 q) {
        float2 w = float2(zwNoise(q * 0.5 + 3.1), zwNoise(q * 0.5 + 9.7));
        return zwNoise(q + w * 0.9) * 0.65 + zwNoise(q * 2.3 + 17.0) * 0.35;
    }

    fragment float4 zuriGlobeFragment(GlobeOut in [[stage_in]], constant GlobeUniforms &u [[buffer(0)]],
                                      texture2d<float> land [[texture(0)]], texture2d<float> tanzania [[texture(1)]],
                                      texture2d<float> darCoast [[texture(2)]], texture2d<float> biome [[texture(3)]],
                                      texture2d<float> detail [[texture(4)]], texture2d<float> darGlow [[texture(5)]],
                                      texture2d<float> dem [[texture(6)]], constant ZuriStyle &style [[buffer(2)]],
                                      sampler s [[sampler(0)]]) {
        // Facing and distance come from the interpolated position (exact). Interpolated per vertex across
        // the grid's 160 km cells they were wrong up close: the ground under the camera read as far away
        // and was hazed to a flat blue.
        float3 N = normalize(in.normal);
        float3 toEye = u.eye.xyz - in.local;
        float dist = length(toEye);
        float facing = dot(N, toEye / max(dist, 1e-3));
        if (facing < -0.02) discard_fragment();
        bool night = u.mercator.w > 0.5;
        float flat = u.camera.z;
        float zoom = u.camera.w;
        float lon = in.mercator.x * 360.0 - 180.0;
        float lat = atan(sinh(PI_F * (1.0 - 2.0 * in.mercator.y))) * 180.0 / PI_F;
        // While the raised Dar patch is drawn, the coarse grid leaves its window to it.
        if (in.patch < 0.5 && u.relief.z > 0.5 && lat > u.dar.x && lat < u.dar.z && lon > u.dar.y && lon < u.dar.w) discard_fragment();
        float2 world = float2((lon + 180.0) / 360.0, (90.0 - lat) / 180.0);
        // World position in metres of the Dar city frame, exact near the camera (the vertex's Mercator
        // offset from the centre plus the centre's offset from Dar, both small numbers). Every
        // procedural pattern is anchored to it, so nothing swims or turns blocky at street level.
        float2 md = in.delta + u.mercatorLow.zw;
        float2 P = float2(md.x, -md.y) * u.light.w;
        float mpp = zwPixelMetres(P);

        float landSDF = land.sample(s, world).r;
        // Signed distance to the shore in metres (+ land, - sea). The global field reaches +-98 km at
        // ~10 km/px; around Dar the OpenStreetMap coastline (16-bit, +-2088 m) takes over. The Dar field
        // saturates 2 km offshore, so beyond that its distance hands back to the global one (never less
        // than 2 km), and the window fades in over its outer 18 km, so both fields agree at the edge and
        // no rectangle shows in the sea (Zanzibar sits across the window's north edge).
        float shoreM = (landSDF - 0.5) * 196000.0;
        float4 dw = u.dar;
        float2 darUV = float2((lon - dw.y) / (dw.w - dw.y), (dw.z - lat) / (dw.z - dw.x));
        float2 insetKm = min(darUV, 1.0 - darUV) * float2((dw.w - dw.y) * 110.4, (dw.z - dw.x) * 110.6);
        float darWeight = smoothstep(0.0, 18.0, min(insetKm.x, insetKm.y));
        // Sampled outside any branch so its mip level comes from clean derivatives.
        float darLight = darGlow.sample(s, saturate(darUV)).r * smoothstep(0.0, 4.0, min(insetKm.x, insetKm.y));
        if (darWeight > 0.0) {
            float darSDF = darCoast.sample(s, saturate(darUV)).r;
            float darM = (darSDF - 0.5) * 4176.0;
            float far = abs(shoreM) * smoothstep(1200.0, 2000.0, abs(darM));
            float darShore = sign(darM) * max(abs(darM), far);
            shoreM = mix(shoreM, darShore, darWeight);
            landSDF = mix(landSDF, darSDF, darWeight);
        }
        // The shoreline itself: the field's 0.5 contour, anti-aliased by its own screen derivative.
        float isLand = edge(landSDF);
        // Sea shading reads the metric distance in global-field units, the same curve inside and
        // outside the Dar window.
        float seaSDF = 0.5 + shoreM / 196000.0;

        float countryFade = 1.0 - smoothstep(8.5, 10.5, zoom);
        float4 tw = u.tanzania;
        float2 tzUV = float2((lon - tw.y) / (tw.w - tw.y), (tw.z - lat) / (tw.z - tw.x));
        // Past zoom 10.5 the outline is gone, so its texture is not read at all.
        float inTZWindow = countryFade > 0.0 && all(tzUV > 0.0) && all(tzUV < 1.0) ? 1.0 : 0.0;
        float tzSDF = inTZWindow > 0.5 ? tanzania.sample(s, tzUV).r : 0.0;
        float tzWidth = max(fwidth(tzSDF), 1e-4);
        float outline = (1.0 - smoothstep(tzWidth * 0.8, tzWidth * 2.6, abs(tzSDF - 0.5))) * isLand * inTZWindow;
        // Only the land borders carry the outline. Along the coast the country edge is the shoreline,
        // and in this style the coast is drawn by the water / land colour change alone (no stroke).
        float shorePx = max(mpp, 1.0);
        outline *= smoothstep(max(3.0 * shorePx, 2500.0), max(8.0 * shorePx, 7000.0), shoreM);

        // Surface frame (east, north) for tilting the normal by procedural relief.
        float lat0 = u.camera.x * PI_F / 180.0;
        float3 axis = float3(0.0, cos(lat0), sin(lat0));
        float3 east = cross(axis, N);
        float el = length(east);
        east = el > 1e-4 ? east / el : float3(1.0, 0.0, 0.0);
        float3 north = cross(N, east);

        // Biomes: wide, smooth blends in saturated game-map colours (rainforest, grass, savanna, dry
        // grass, sand, erg) whose borders wander with world-anchored noise.
        float cityBlend = smoothstep(7.5, 11.5, zoom);
        float gExag = mix(2.6, 1.8, smoothstep(2.0, 7.0, zoom));
        float wild = 1.0 - cityBlend;
        // Past zoom 11.5 the city ground replaces the biomes completely, so the whole world-surface
        // block (two textures and about ten noise octaves per pixel) is skipped: a uniform branch.
        float3 bm = float3(0.5, 0.0, 0.0);
        float3 dt = float3(0.5, 0.0, 0.5);
        float3 Ng = float3(0.0, 0.0, 1.0);
        float forest = 0.0;
        float3 albedo = CITY_GROUND;
        if (cityBlend < 1.0) {
        bm = biome.sample(s, world).rgb;              // r dryness, g snow, b relief height
        forest = saturate(1.0 - bm.r * 1.5) * (1.0 - bm.g);
        float2 gq = world * float2(2048.0, 1024.0);   // ~20 km cells
        float wander = (zwNoise(gq * 0.5) - 0.5) * 0.10 + (zwNoise(gq * 1.7 + 7.0) - 0.5) * 0.05;
        float dry = bm.r + wander;
        float bw = max(fwidth(dry) * 2.0, 0.10);
        albedo = float3(0.247, 0.541, 0.243);                                     // rainforest #3F8A3E
        albedo = mix(albedo, float3(0.416, 0.682, 0.259), smoothstep(0.30 - bw, 0.30 + bw, dry)); // grass #6AAE42
        albedo = mix(albedo, float3(0.639, 0.745, 0.322), smoothstep(0.47 - bw, 0.47 + bw, dry)); // savanna #A3BE52
        albedo = mix(albedo, float3(0.851, 0.769, 0.447), smoothstep(0.62 - bw, 0.62 + bw, dry)); // dry grass #D9C472
        albedo = mix(albedo, float3(0.925, 0.792, 0.549), smoothstep(0.76 - bw, 0.76 + bw, dry)); // sand #ECCA8C
        albedo = mix(albedo, float3(0.910, 0.800, 0.620), smoothstep(0.90 - bw, 0.90 + bw, dry)); // erg sand #E8CC9E

        // World relief from the normal map (east, north), exaggerated for a game-map read: steep ground
        // turns to stone (cooler up high) and the highest rugged ground carries snow caps.
        dt = detail.sample(s, world).rgb;             // r normal east, g city lights, b normal north
        float2 nC = globeNormal(dt.rb);
        Ng = normalize(float3(nC * gExag, 1.0));
        float steep = 1.0 - Ng.z;
        float rockNoise = zwNoise(gq * 2.0 + 5.0) - 0.5;
        float rock = smoothstep(0.24, 0.42, steep + bm.b * 0.15 + rockNoise * 0.05) * wild;
        albedo = mix(albedo, mix(ROCK, ROCK_HIGH, smoothstep(0.35, 0.70, bm.b)), rock * 0.9);
        float snowCap = smoothstep(0.62, 0.72, bm.b + rockNoise * 0.08) * smoothstep(0.10, 0.22, steep) * wild;
        float sw = max(fwidth(bm.g) * 1.5, 0.06);
        float snow = max(smoothstep(0.5 - sw, 0.5 + sw, bm.g), snowCap);
        albedo = mix(albedo, float3(0.93, 0.95, 0.98), snow);
        // Subtle natural variation so wide biomes are never one flat colour: three broad octaves of
        // smooth noise (about 25, 8 and 3 km) at a few percent, with a faint green / ochre drift; the
        // finest fades out long before it could read as grain.
        {
            float n1 = zwNoise(gq * 0.8 + 1.3), n2 = zwNoise(gq * 2.4 + 4.1), n3 = zwNoise(gq * 7.0 + 2.2);
            float fineFade = 1.0 - smoothstep(0.2, 0.7, length(fwidth(gq * 7.0)));
            float vary = (n1 - 0.5) * 0.07 + (n2 - 0.5) * 0.035 + (n3 - 0.5) * 0.015 * fineFade;
            albedo *= 1.0 + vary * wild;
            albedo = mix(albedo, albedo * float3(1.05, 0.98, 0.90), saturate((n2 - 0.5) * 2.0) * 0.25 * wild * (1.0 - snow));
        }
        }
        float2 tilt = float2(0.0);

        // Close to Dar the land settles into the city's dusty ground so the 3D tiles sit in it seamlessly.
        // Wherever no mapped city covers it, the ground carries clay patches of scrub and drier flats at
        // two scales (2.6 km and 330 m), each shown only while its patches are a comfortable size on
        // screen, anti-aliased, and raised slightly so their rims catch the key light like the buildings.
        // Where Dar is built up (its footprint glow) the patches stay away, so the city reads as one calm
        // ground instead of a patchwork.
        float builtUp = smoothstep(0.10, 0.40, darLight);
        float patches = smoothstep(7.5, 9.5, zoom) * (1.0 - builtUp);
        float scrub = 0.0, flats = 0.0;
        float2 rim = float2(0.0);
        if (patches > 0.0) {
            const float patchScales[2] = { 2600.0, 330.0 };
            for (int k = 0; k < 2; k++) {
                float S = patchScales[k];
                float px = S / mpp;
                float vis = smoothstep(5.0, 16.0, px) * (1.0 - smoothstep(3000.0, 9000.0, px)) * patches;
                if (vis <= 0.0) continue;
                float2 q = P / S + float2(float(k) * 31.0, 0.0);
                float f = zgPatchField(q);
                float fx = zgPatchField(q + float2(0.04, 0.0));
                float fy = zgPatchField(q + float2(0.0, 0.04));
                float aa = 1.2 / px;
                scrub = max(scrub, smoothstep(0.62 - aa, 0.62 + aa, f) * vis);
                flats = max(flats, smoothstep(0.32 + aa, 0.32 - aa, f) * vis);
                float m0 = smoothstep(0.55, 0.69, f);
                rim += float2(smoothstep(0.55, 0.69, fx) - m0, smoothstep(0.55, 0.69, fy) - m0) * 1.2 * vis;
            }
        }
        float3 ground = mix(CITY_GROUND, float3(0.66, 0.71, 0.45), forest * 0.35 * (1.0 - smoothstep(7.5, 9.5, zoom)));
        ground = mix(ground, float3(0.663, 0.714, 0.416), scrub);   // scrub #A9B66A
        ground = mix(ground, float3(0.875, 0.820, 0.690), flats);   // dry flat #DFD1B0
        // Plain-white style: built and dry ground white, scrub and forest keep their green.
        if (u.relief.w > 0.5) ground = mix(float3(0.80), ground, saturate(scrub + forest * 0.35 * (1.0 - smoothstep(7.5, 9.5, zoom))));
        albedo = mix(albedo, ground, cityBlend);
        tilt += rim * cityBlend;

        // Fenn relief from the Dar elevation model: hue-shifted hill light, valley occlusion, ridge
        // light, terracotta on steep ground and scrub green up high (none of it where the city is
        // built up). Only inside the Dar window, only on land; flat ground keeps its colour exactly.
        float reliefW = darWeight * isLand * (style.dem.w > 0.0 ? 1.0 : 0.0);
        ZuriRelief R = { float3(1.0), 0.0, 0.0 };
        if (style.dem.w > 0.0 && darWeight > 0.0) {
            float2 dvuv = saturate(darUV);
            R = zuriRelief(dem, s, float2(dvuv.x, dvuv.y), mpp, shoreM, smoothstep(0.12, 0.45, darLight), style);
        }
        albedo = mix(albedo, style.greenHigh.rgb, R.high * 0.45 * reliefW);
        albedo = mix(albedo, style.bareSteep.rgb, R.bare * 0.6 * reliefW);
        // Soft cast shadows of the world relief (biome B, integrated from the normals: about 4 per unit of
        // slope per texel), marched toward the style sun with growing steps at matching mips. Only while
        // the world relief shows on land (zoom < 8.5; the samples use explicit levels).
        float2 gSize = float2(biome.get_width(), biome.get_height());
        float gTexPx = max(length(fwidth(world * gSize)), 1e-4);
        float gShadow = 1.0;
        // From orbit the shadows fall from the same light that lights the globe (projected into this
        // point's east / north / up), easing into the style sun as the map flattens.
        float3 Lw = normalize(u.light.xyz);
        float3 Lenu = float3(dot(Lw, east), dot(Lw, north), dot(Lw, N));
        float orbitW = 1.0 - flat;
        if (zoom < 8.5 && isLand > 0.0) {
            float3 Lm = mix(normalize(style.sun.xyz), Lenu, orbitW);
            float3 Ls = length(Lm) > 1e-4 ? normalize(Lm) : float3(0.0, 0.0, 1.0);
            float lh = length(Ls.xy);
            if (lh > 1e-3) {
                float2 gdir = Ls.xy / lh;
                float rise = Ls.z / lh;
                float hK = 14.0 * gExag;
                float base = max(1.0, gTexPx * 1.5);
                float h0 = bm.b * hK + 0.05 * base;
                float stepT = base * 0.75, d = 0.0, occ = 0.0;
                for (int i = 0; i < 14; i++) {
                    d += stepT;
                    float2 o = float2(gdir.x, -gdir.y) * d / gSize;   // v grows southward
                    float hb = biome.sample(s, world + o, level(max(log2(stepT), 0.0))).b;
                    float hI = hb * hK;
                    // A wide penumbra: shadows soften with distance from what casts them.
                    occ = max(occ, (hI - h0 - d * rise) / (0.24 * d + 0.6 * base));
                    stepT *= 1.28;
                }
                float t = saturate(occ);
                gShadow = 1.0 - t * t * (3.0 - 2.0 * t);
            }
        }
        float3 globeRelief = (zoom < 8.5 && isLand > 0.0) ? zuriRealRelief(Ng, 0.0, gShadow, style) : float3(1.0);

        // Land: clay lighting like the buildings. Wrapped key light on the tilted normal, purple-blue
        // shadow tint and a soft sky fill from above (the flat map keeps exactly this, so the ground
        // meets the baked areas without a seam).
        float3 L = normalize(u.light.xyz);
        float3 Nl = normalize(N - (east * tilt.x + north * tilt.y) * isLand);
        float wrapLand = saturate((dot(Nl, L) + 0.45) / 1.45);
        float wrap = saturate((dot(N, L) + 0.45) / 1.45);
        float lit = wrapLand;
        float3 lightTint = mix(SHADOW_TINT, float3(1.0), smoothstep(0.0, 0.85, lit));
        float hemi = 0.96 + 0.06 * saturate(dot(Nl, N));
        float3 landColour = night ? albedo * NIGHT_LAND_TINT * (0.75 + 0.5 * lit) : albedo * lightTint * (0.86 + 0.22 * lit) * hemi;
        // Realistic relief on the flat map: the world normal map and relief height (faded out as Dar's
        // own data takes over), the Dar elevation model inside its window.
        float orbit = orbitW;
        float globeReliefW = isLand * (1.0 - smoothstep(6.5, 8.5, zoom)) * (1.0 - reliefW);
        landColour *= mix(float3(1.0), globeRelief, globeReliefW);
        // From orbit the light is physical, with nothing painted: sunlight (moonlight at night) on the
        // relief normal, cut by the relief's own cast shadows and by the planet itself (the terminator
        // is simply where the sphere turns away from the light), plus the cool sky, which fades through
        // twilight. Every dark area on the globe is a real shadow.
        float ndl = dot(N, L);
        float3 Nw = normalize(east * Ng.x + north * Ng.y + N * Ng.z);
        // A soft, wide terminator; the sun turns golden as it nears it; relief shadows keep some
        // bounced light so they read deep but never black or harsh.
        float planetDay = smoothstep(-0.10, 0.28, ndl);
        float twilight = smoothstep(-0.30, 0.35, ndl);
        float3 sunC = globeSun(ndl, night);
        float3 skyC = night ? SKY_MOON : SKY_DAY;
        float lambert = saturate((dot(Nw, L) + 0.06) / 1.06);
        float sunK = lambert * mix(0.28, 1.0, gShadow) * planetDay;
        float skyK = (0.5 + 0.5 * Ng.z) * twilight;
        float3 physLand = albedo * (sunC * sunK + skyC * skyK + 0.02) * (night ? 0.7 : 1.0);
        physLand = night ? physLand : globeTone(physLand);
        landColour = mix(landColour, physLand, orbit);
        landColour *= mix(float3(1.0), R.light, reliefW);

        // Ocean: from orbit a dark, deep ocean that lightens over the continental shelf; zooming in it
        // eases (zoom 5.5 to 9.5) into the map's pale sea, and close in settles into exactly the overview
        // city's water colour, so all water is one sea at city zooms.
        float depthT = smoothstep(0.15, 0.42, seaSDF);
        float shelf = smoothstep(0.40, 0.5, seaSDF) * (1.0 - isLand);
        float citySea = smoothstep(8.6, 10.2, zoom);
        float3 mapSea = night ? mix(NIGHT_DEEP, NIGHT_SEA, depthT) : mix(DAY_DEEP, DAY_SEA, depthT);
        mapSea = mix(mapSea, night ? NIGHT_SHALLOW : DAY_SHALLOW, shelf * 0.35 * (1.0 - citySea));
        float3 orbitSea = night ? mix(GLOBE_NIGHT_DEEP, GLOBE_NIGHT_SEA, depthT) : mix(GLOBE_DEEP, GLOBE_SEA, depthT);
        orbitSea = mix(orbitSea, night ? NIGHT_DEEP : GLOBE_SHELF, shelf * 0.55);
        float3 sea = mix(orbitSea, mapSea, smoothstep(5.5, 9.5, zoom));
        float3 seaColour = night ? sea * (0.7 + 0.45 * wrap) : sea * mix(float3(0.80, 0.84, 0.97), float3(1.0), wrap);
        // The same physical light on the ocean from orbit (normalised so the lit sea keeps its colour).
        float3 physSea = sea * (sunC * saturate(ndl) * planetDay + skyC * twilight + 0.025) * (night ? 1.6 : 1.05);
        seaColour = mix(seaColour, physSea, orbit);
        // Close in the sea becomes the shared still skill ocean (the baked tiles' water), with its
        // depth read from the coast field, so globe, city and tiles are one sea.
        if (citySea > 0.0) {
            float depth = max(-shoreM, 0.0);
            float3 ocean = zuriOcean(depth, P, toEye / max(dist, 1e-3), mpp, night, style.sun.xyz, 0.0);
            seaColour = mix(seaColour, ocean, citySea);
        }

        // A soft glint where the key light reflects off the sea (fades as the map flattens).
        if (flat < 0.999 && isLand < 0.999) {
            float3 V = toEye / max(dist, 1e-3);
            // A tight glint plus a broad sheen, as sunlight off a real ocean seen from orbit.
            float hv = saturate(dot(N, normalize(L + V)));
            float spec = (pow(hv, 90.0) * 0.28 + pow(hv, 12.0) * 0.06) * (1.0 - isLand) * (1.0 - flat);
            seaColour += (night ? float3(0.45, 0.55, 0.85) * 0.8 : mix(float3(1.0, 0.96, 0.90), sunC, orbit * 0.6)) * spec;
        }

        float3 colour = mix(seaColour, landColour, isLand);
        colour = mix(colour, night ? NIGHT_OUTLINE : DAY_OUTLINE, outline * countryFade * (night ? 0.7 : 0.55));

        if (night) {
            // City lights of the world: the light map, smooth (no per-cell sparkle, which drew a grid of
            // squares), strongest from far away; inside the Dar window Dar's own glow replaces it.
            float lightsFade = 1.0 - smoothstep(7.0, 10.0, zoom);
            colour += CITY_LIGHT * dt.g * dt.g * 1.1 * lightsFade * (1.0 - darWeight);
            // Dar es Salaam: light spilling from its real buildings and streets (a sum of 300 m, 1.2 km
            // and 4 km blurs of the city's footprints), soft at every zoom and gone once the city's own
            // lights take over. A faint wide halo keeps Dar findable from orbit.
            float dLat = (lat - (-6.80)) * 111.0;
            float dLon = (lon - 39.28) * 111.0 * cos(6.8 * PI_F / 180.0);
            float km = length(float2(dLat, dLon));
            float halo = exp(-km * km / (2.0 * 45.0 * 45.0)) * 0.30 * (1.0 - smoothstep(5.0, 8.0, zoom));
            float spill = darLight * mix(0.95, 0.6, smoothstep(6.0, 10.0, zoom));
            colour += CITY_LIGHT * (halo + spill) * (1.0 - smoothstep(9.5, 12.5, zoom)) * mix(0.35, 1.0, isLand);
        }

        // Atmosphere on the globe: the limb brightens into the halo (fresnel).
        if (flat < 0.999) {
            float limb = saturate(facing);
            float3 halo = night ? NIGHT_HALO : GLOBE_HALO;
            float fres = pow(1.0 - limb, night ? 3.5 : 4.0) * (1.0 - flat);
            colour = mix(colour, halo, fres * (night ? 0.40 : 0.42) * mix(1.0, twilight, orbit));
        }
        // A hair of screen dither from orbit so the smooth dark gradients never band.
        colour += (hash(in.position.xy) - 0.5) * 0.008 * orbit;

        // Flat map: distant ground melts into the horizon haze.
        if (u.h1.w > 0.5) {
            colour = mix(colour, zuriCineHaze(colour, -toEye, u.eye.w, u.h0, u.h1, u.h2), flat);
        } else {
            float haze = smoothstep(u.eye.w * 2.5, u.eye.w * 20.0, dist) * flat;
            colour = mix(colour, night ? NIGHT_HORIZON : DAY_HORIZON * 1.12, haze);
        }
        float alpha = smoothstep(-0.02, 0.02, facing);
        return float4(colour, alpha);
    }

    // Globe props: puff-ball forest clumps and drifting clouds.
    struct Puff { float4 anchor; float4 offset; };
    struct PuffOut {
        float4 position [[position]];
        float3 normal;
        float shade;      // vertical position inside the puff (0 bottom, 1 top)
        float kind;
        float visible;
    };

    vertex PuffOut zuriPuffVertex(uint vid [[vertex_id]], uint iid [[instance_id]],
                                  const device float4 *mesh [[buffer(0)]], constant GlobeUniforms &u [[buffer(1)]],
                                  const device Puff *puffs [[buffer(2)]]) {
        Puff p = puffs[iid];
        float lat = p.anchor.x * PI_F / 180.0;
        float lon = p.anchor.y * PI_F / 180.0;
        // Clouds drift slowly eastward with time.
        if (p.offset.w > 0.5) lon += u.screen.z * 0.004;
        float3 up = float3(cos(lat) * cos(lon), cos(lat) * sin(lon), sin(lat));
        float3 east = float3(-sin(lon), cos(lon), 0.0);
        float3 north = cross(up, east);
        float3x3 toLocal = float3x3(u.earthToLocal[0].xyz, u.earthToLocal[1].xyz, u.earthToLocal[2].xyz);
        float3 lu = toLocal * up, le = toLocal * east, ln = toLocal * north;
        float3 v = mesh[vid].xyz;
        float cloud = p.offset.w;
        // Clouds are squashed puffs; trees are slightly tall.
        float3 stretch = cloud > 0.5 ? float3(1.15, 1.0, 0.72) : float3(1.0, 1.0, 1.12);
        float size = p.anchor.w * u.screen.w;
        float3 world = lu * (R + p.anchor.z) + le * p.offset.x + ln * p.offset.y + lu * p.offset.z
                     + (le * v.x * stretch.x + ln * v.y * stretch.y + lu * v.z * stretch.z) * size;
        float3 local = world - float3(0.0, 0.0, R);
        PuffOut o;
        o.position = u.viewProjection * float4(local, 1.0);
        o.normal = normalize(le * v.x / stretch.x + ln * v.y / stretch.y + lu * v.z / stretch.z);
        o.shade = v.z * 0.5 + 0.5;
        o.kind = cloud;
        // Hidden behind the globe: the anchor is past the horizon seen from the eye.
        float3 c = float3(0.0, 0.0, -R);
        float3 toEye = u.eye.xyz - c;
        float horizon = R / length(toEye);
        o.visible = dot(lu, normalize(toEye)) - horizon + (p.anchor.z + p.anchor.w) / R * 0.8;
        return o;
    }

    fragment float4 zuriPuffFragment(PuffOut in [[stage_in]], constant GlobeUniforms &u [[buffer(0)]]) {
        if (in.visible < 0.0) discard_fragment();
        bool night = u.mercator.w > 0.5;
        float3 L = normalize(u.light.xyz);
        float3 N = normalize(in.normal);
        float wrap = saturate((dot(N, L) + 0.5) / 1.5);
        float3 colour;
        if (in.kind > 0.5) {
            float3 top = night ? float3(0.80, 0.74, 0.90) : float3(1.0, 0.975, 0.985);
            float3 bottom = night ? float3(0.46, 0.40, 0.62) : float3(0.86, 0.78, 0.90);
            colour = mix(bottom, top, smoothstep(0.15, 0.9, in.shade)) * (0.78 + 0.3 * wrap);
        } else {
            float3 top = night ? float3(0.20, 0.34, 0.30) : float3(0.725, 0.839, 0.290);    // #B9D64A
            float3 bottom = night ? float3(0.07, 0.14, 0.14) : float3(0.373, 0.541, 0.165); // #5F8A2A
            colour = mix(bottom, top, smoothstep(0.0, 1.0, in.shade * 0.6 + wrap * 0.5));
            colour *= mix(SHADOW_TINT * 1.2, float3(1.0), wrap);
        }
        // Rim light picks the silhouette out of the globe behind it.
        float3 V = normalize(u.eye.xyz);
        float rim = pow(1.0 - saturate(abs(dot(N, V))), 3.0);
        colour += (night ? NIGHT_HALO * 0.35 : float3(0.25)) * rim;
        float alpha = u.screen.w * smoothstep(0.0, 0.01, in.visible);
        return float4(colour, alpha);
    }

    // Procedural puff trees (city recipes) standing on the globe, in their own baked colours with clay light.
    struct TreeVertex { packed_float3 position; packed_char4 normal; packed_uchar4 colour; };
    struct TreeOut {
        float4 position [[position]];
        float3 normal;
        float3 colour;
        float3 up;
        float height;
        float visible;
        float day;        // the planet's facing to the light at this tree (sun elevation, -1..1)
    };

    // One tree's frame on the (raised) globe: the earth-centred ground point and its local axes.
    struct TreeFrame { float3 ground; float3 up; float3 east; float3 north; float size; float visible; };

    TreeFrame treeFrame(float4 t, constant GlobeUniforms &u, texture2d<float> land, texture2d<float> biome, sampler ls) {
        float lat = t.x * PI_F / 180.0, lon = t.y * PI_F / 180.0;
        float3 up = float3(cos(lat) * cos(lon), cos(lat) * sin(lon), sin(lat));
        float3 east = float3(-sin(lon), cos(lon), 0.0);
        float3 north = cross(up, east);
        float3x3 toLocal = float3x3(u.earthToLocal[0].xyz, u.earthToLocal[1].xyz, u.earthToLocal[2].xyz);
        float3 lu = toLocal * up, le = toLocal * east, ln = toLocal * north;
        float c = cos(t.w), sn = sin(t.w);
        TreeFrame f;
        f.up = lu;
        f.east = le * c + ln * sn;
        f.north = -le * sn + ln * c;
        float lift = globeLift(globeWorldUV(t.x, t.y), u.camera.w, u.camera.z, biome, land, ls);
        f.ground = lu * (R + lift);
        // Trees grow out of the ground as the globe comes into view and sink back as it unrolls.
        f.size = t.z * smoothstep(0.0, 1.0, u.screen.w);
        float3 toEye = u.eye.xyz - float3(0.0, 0.0, -R);
        f.visible = dot(lu, normalize(toEye)) - R / length(toEye) + (t.z + lift) / R * 0.5;
        return f;
    }

    vertex TreeOut zuriTreeVertex(uint vid [[vertex_id]], uint iid [[instance_id]],
                                  const device TreeVertex *mesh [[buffer(0)]], constant GlobeUniforms &u [[buffer(1)]],
                                  const device float4 *trees [[buffer(2)]],
                                  texture2d<float> land [[texture(0)]], texture2d<float> biome [[texture(1)]],
                                  sampler ls [[sampler(0)]]) {
        TreeFrame f = treeFrame(trees[iid], u, land, biome, ls);
        TreeVertex v = mesh[vid];
        float3 p = float3(v.position);
        float3 world = f.ground + (f.east * p.x + f.north * p.y + f.up * p.z) * f.size;
        TreeOut o;
        o.position = u.viewProjection * float4(world - float3(0.0, 0.0, R), 1.0);
        float3 n = float3(v.normal.xyz) / 127.0;
        o.normal = normalize(f.east * n.x + f.north * n.y + f.up * n.z);
        o.colour = float3(v.colour.rgb) / 255.0;
        o.up = f.up;
        o.height = p.z;
        o.visible = f.visible;
        o.day = dot(f.up, normalize(u.light.xyz));
        return o;
    }

    // Trees receive the globe's physical light: sun (moon) Lambert, cut where the planet turns from the
    // light, plus the sky from above that fades through twilight. No painted tint.
    fragment float4 zuriTreeFragment(TreeOut in [[stage_in]], constant GlobeUniforms &u [[buffer(0)]]) {
        if (in.visible < 0.0) discard_fragment();
        bool night = u.mercator.w > 0.5;
        float3 L = normalize(u.light.xyz);
        float3 N = normalize(in.normal);
        float day = smoothstep(-0.10, 0.28, in.day);
        float twilight = smoothstep(-0.30, 0.35, in.day);
        float3 sunC = globeSun(in.day, night);
        float3 skyC = night ? SKY_MOON : SKY_DAY;
        float sunK = saturate(dot(N, L)) * day;
        float skyK = (0.55 + 0.45 * dot(N, normalize(in.up))) * twilight;
        float3 colour = in.colour * (sunC * sunK + skyC * skyK * 1.3 + 0.03) * (0.9 + 0.12 * saturate(in.height));
        float3 V = normalize(u.eye.xyz);
        float rim = pow(1.0 - saturate(abs(dot(N, V))), 3.0);
        colour += (night ? NIGHT_HALO * 0.10 : float3(0.06)) * rim * twilight;
        colour = night ? colour * 0.8 : globeTone(colour);
        return float4(colour, smoothstep(0.0, 0.01, in.visible));
    }

    // Tree shadows: each tree mesh flattened onto its ground along the light (a planar cast shadow),
    // drawn before the trees as a soft blue darkening that fades as the sun sets at that spot.
    struct ShadowOut { float4 position [[position]]; float alpha; float visible; float2 blob; };

    vertex ShadowOut zuriTreeShadowVertex(uint vid [[vertex_id]], uint iid [[instance_id]],
                                          const device TreeVertex *mesh [[buffer(0)]], constant GlobeUniforms &u [[buffer(1)]],
                                          const device float4 *trees [[buffer(2)]],
                                          texture2d<float> land [[texture(0)]], texture2d<float> biome [[texture(1)]],
                                          sampler ls [[sampler(0)]]) {
        TreeFrame f = treeFrame(trees[iid], u, land, biome, ls);
        float3 p = float3(mesh[vid].position);
        float3 offset = (f.east * p.x + f.north * p.y + f.up * p.z) * f.size;
        float3 L = normalize(u.light.xyz);
        float lz = dot(L, f.up);
        float height = max(dot(offset, f.up), 0.0);
        float3 flatOffset = offset - L * (height / max(lz, 0.2));
        flatOffset -= f.up * dot(flatOffset, f.up);
        // A hair below the ground so the trunk's foot always wins the depth test.
        float3 world = f.ground + flatOffset - f.up * f.size * 0.02;
        ShadowOut o;
        o.position = u.viewProjection * float4(world - float3(0.0, 0.0, R), 1.0);
        bool night = u.mercator.w > 0.5;
        o.alpha = 0.30 * smoothstep(0.05, 0.30, lz) * u.screen.w * (night ? 0.4 : 1.0);
        o.visible = f.visible;
        // Where this point lies in the shadow's own footprint (along the light, across it), 0 at the
        // trunk, 1 at the far soft edge: the shadow fades out toward its tip and sides (a penumbra).
        float3 Lg = L - f.up * lz;
        float lg = length(Lg);
        float3 dirL = lg > 1e-4 ? -Lg / lg : f.east;
        float3 side = cross(f.up, dirL);
        float q = f.size;
        float reach = 0.55 + 1.0 / max(lz, 0.2);
        o.blob = float2(dot(flatOffset, dirL) / (q * reach), dot(flatOffset, side) / (q * 0.75));
        return o;
    }

    // Writes only the shadow strength into the alpha mask (max blend: overlapping shadows never stack).
    fragment float4 zuriShadowFragment(ShadowOut in [[stage_in]]) {
        if (in.visible < 0.0 || in.alpha <= 0.002) discard_fragment();
        float r = length(float2(max(in.blob.x, 0.0) * 1.0 + min(in.blob.x, 0.0) * 2.5, in.blob.y));
        float a = in.alpha * (1.0 - smoothstep(0.25, 1.0, r));
        return float4(0.0, 0.0, 0.0, a);
    }
    fragment float4 zuriShadowClearFragment(SkyOut in [[stage_in]]) { return float4(0.0); }
    // Darkens by the mask toward a cool shadow colour, and puts the alpha back to opaque.
    fragment float4 zuriShadowResolveFragment(SkyOut in [[stage_in]], constant GlobeUniforms &u [[buffer(0)]]) {
        bool night = u.mercator.w > 0.5;
        return float4(night ? float3(0.01, 0.015, 0.04) : float3(0.03, 0.05, 0.11), 1.0);
    }

    // The tanzanite. kind 0: the crystal floating over its place (y: 0 its far facets, 1 its near ones);
    // 1: its shadow on the ground along the light; 3: a soft violet glow behind it. w: seconds.
    struct GemInstance {
        float4 anchor;    // latitude, longitude (degrees), hover height (metres), size (metres)
        float4 colour;    // rgb, alpha
        float4 params;    // x kind, y side, w seconds
    };
    struct GemVertex { float4 position; float4 normal; };
    struct GemOut {
        float4 position [[position]];
        float3 normal;
        float3 local;
        float3 colour;
        float2 disc;
        float alpha;
        float kind;
        float side;
        float shade;
        float time;
        float visible;
    };

    float3 gemRotate(float3 v, float yaw, float tilt) {
        float c = cos(yaw), s = sin(yaw);
        v = float3(v.x * c - v.y * s, v.x * s + v.y * c, v.z);
        float ct = cos(tilt), st = sin(tilt);
        return float3(v.x, v.y * ct - v.z * st, v.y * st + v.z * ct);
    }

    vertex GemOut zuriGemVertex(uint vid [[vertex_id]], uint iid [[instance_id]],
                                const device GemVertex *mesh [[buffer(0)]], constant GlobeUniforms &u [[buffer(1)]],
                                constant GemInstance *gems [[buffer(2)]],
                                texture2d<float> land [[texture(0)]], texture2d<float> biome [[texture(1)]],
                                sampler ls [[sampler(0)]]) {
        GemInstance g = gems[iid];
        float t = u.camera.z;
        float lat = g.anchor.x * PI_F / 180.0, lon = g.anchor.y * PI_F / 180.0;
        float3 up = float3(cos(lat) * cos(lon), cos(lat) * sin(lon), sin(lat));
        float3 east = float3(-sin(lon), cos(lon), 0.0);
        float3 north = cross(up, east);
        float3x3 toLocal = float3x3(u.earthToLocal[0].xyz, u.earthToLocal[1].xyz, u.earthToLocal[2].xyz);
        // The frame eases from the sphere to the flat map exactly like the ground does.
        float3 lu = normalize(mix(toLocal * up, float3(0.0, 0.0, 1.0), t));
        float3 le = normalize(mix(toLocal * east, float3(1.0, 0.0, 0.0), t));
        float3 ln = normalize(cross(lu, le));
        float mx = (g.anchor.y + 180.0) / 360.0;
        float my = 0.5 - log(tan(PI_F / 4.0 + lat / 2.0)) / (2.0 * PI_F);
        float dx = (mx - u.mercator.x) - u.mercatorLow.x;
        dx -= round(dx);
        float dy = (my - u.mercator.y) - u.mercatorLow.y;
        float3 plane = float3(dx * u.mercator.z, -dy * u.mercator.z, 0.0);
        float3 sphere = (toLocal * up) * R - float3(0.0, 0.0, R);
        float ground = globeLift(globeWorldUV(g.anchor.x, g.anchor.y), u.camera.w, t, biome, land, ls);
        float3 base = mix(sphere, plane, t) + lu * ground;
        GemVertex mv = mesh[vid];
        float3 v = mv.position.xyz, n = mv.normal.xyz;
        float size = g.anchor.w;
        float seconds = g.params.w;
        // Floating: a slow bob, a slow turn and a gentle sway.
        float bob = sin(seconds * 1.25);
        float hover = g.anchor.z + size * 0.32 * bob;
        float yaw = 0.35 + seconds * 0.42;
        float tilt = 0.10 * sin(seconds * 0.83);
        float kind = g.params.x;
        float3 centre = base + lu * hover;
        float3 local;
        float3 normal = lu;
        float2 disc = float2(0.0);
        if (kind < 0.5) {
            // A slightly taller crystal than a cut stone.
            float3 rv = gemRotate(v * float3(1.0, 1.0, 1.25), yaw, tilt);
            float3 rn = gemRotate(n * float3(1.0, 1.0, 0.8), yaw, tilt);
            local = centre + (le * rv.x + ln * rv.y + lu * rv.z) * size;
            normal = normalize(le * rn.x + ln * rn.y + lu * rn.z);
        } else {
            // The glow: the pavilion fan (shade < 0.6, it covers the girdle disc exactly once) turned
            // to face the camera; every other facet collapses away.
            float3 V = normalize(u.eye.xyz - centre);
            float3 bx = cross(lu, V);
            bx = length(bx) > 1e-4 ? normalize(bx) : le;
            float3 by = cross(V, bx);
            float keep = mv.normal.w < 0.6 ? 1.0 : 0.0;
            disc = v.xy * keep;
            local = centre + (bx * disc.x + by * disc.y) * size * 3.4;
        }
        GemOut o;
        o.position = u.viewProjection * float4(local, 1.0);
        o.normal = normal;
        o.local = local;
        o.colour = g.colour.rgb;
        o.alpha = g.colour.a;
        o.kind = kind;
        o.side = g.params.y;
        o.shade = mv.normal.w;
        o.time = seconds;
        o.disc = disc;
        float3 toEye = u.eye.xyz - float3(0.0, 0.0, -R);
        float horizon = dot(toLocal * up, normalize(toEye)) - R / length(toEye) + (ground + hover) / R;
        o.visible = mix(horizon, 1.0, step(0.5, t));
        return o;
    }

    // Premultiplied output: the crystal is see-through glass that adds its own violet light.
    fragment float4 zuriGemFragment(GemOut in [[stage_in]], constant GlobeUniforms &u [[buffer(0)]]) {
        if (in.visible < 0.0 || in.alpha <= 0.002) discard_fragment();
        bool night = u.mercator.w > 0.5;
        float t = in.time;
        float3 violet = float3(0.46, 0.30, 0.98);
        float3 blue = float3(0.26, 0.42, 1.0);
        float3 deep = float3(0.14, 0.08, 0.50);
        if (in.kind > 2.5) {
            float r = length(in.disc);
            if (r >= 1.0) discard_fragment();
            float pulse = 0.82 + 0.18 * sin(t * 1.6);
            float g = (exp(-r * r * 5.0) * 0.40 + exp(-r * r * 22.0) * 0.45) * (1.0 - smoothstep(0.75, 1.0, r));
            float3 c = mix(violet, blue, 0.35) * g * pulse * (night ? 1.25 : 0.9);
            return float4(c * in.alpha, g * 0.10 * in.alpha);
        }
        float3 N = normalize(in.normal);
        float3 V = normalize(u.eye.xyz - in.local);
        float3 L = normalize(u.light.xyz);
        float ndv = dot(N, V);
        bool farSide = in.side < 0.5;
        if (farSide ? ndv > 0.0 : ndv < 0.0) discard_fragment();
        // Tanzanite's pleochroism: violet, blue and a hint of deep wine shift with the facet and the
        // view as it turns.
        float facet = fract(sin(dot(N, float3(12.9898, 78.233, 37.719))) * 43758.5453);
        float hue = 0.5 + 0.5 * sin(facet * 6.2831853 + t * 0.7 + ndv * 3.0);
        float3 body = mix(violet, blue, hue);
        body = mix(body, float3(0.55, 0.16, 0.48), smoothstep(0.80, 1.0, facet) * 0.45);
        if (farSide) {
            // Light passing through the stone and out of its far facets: the inner glow.
            float through = 0.55 + 0.45 * saturate(dot(-N, L));
            float3 c = mix(deep, body, 0.7) * through * (night ? 1.25 : 1.0) + body * 0.25;
            float a = 0.50;
            return float4(c * a * in.alpha, a * in.alpha);
        }
        float fres = pow(1.0 - saturate(ndv), 2.5);
        float3 H = normalize(L + V);
        float spec = pow(saturate(dot(N, H)), 70.0) * 1.5;
        // Facets flash one after another as the crystal turns.
        float flash = pow(saturate(sin(t * 2.1 + facet * 37.0)), 28.0) * 0.9;
        float3 rim = mix(violet, float3(0.88, 0.84, 1.0), 0.45);
        float3 c = body * 0.22 + rim * fres * 0.95 + float3(1.0, 0.97, 0.94) * (spec + flash * (0.4 + 0.6 * in.shade));
        if (night) c *= 1.25;
        float a = saturate(0.22 + fres * 0.55 + spec * 0.4);
        return float4(c * in.alpha, a * in.alpha);
    }
    """
}

/// Deterministic random numbers for prop placement.
public nonisolated struct SplitMix {
    private var state: UInt64
    public init(seed: UInt64) { state = seed }
    public mutating func next() -> Float {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        z ^= z >> 31
        return Float(z >> 40) / Float(1 << 24)
    }
}

/// Bundled engine textures (greyscale distance fields or colour images), with mipmaps.
public nonisolated enum ZuriTextures {
    public static func resource(_ name: String, _ ext: String) -> URL? {
        Bundle.main.url(forResource: name, withExtension: ext)
            ?? Bundle.main.url(forResource: name, withExtension: ext, subdirectory: "ZuriGlobe")
            ?? Bundle.main.url(forResource: name, withExtension: ext, subdirectory: "ZuriCity")
            ?? Bundle.main.url(forResource: name, withExtension: ext, subdirectory: "ZuriTerrain")
    }

    /// A 16-bit single-channel field (`.zr16`, `tools/zuri-globe/make_globe.py`): "ZR16", u32 width,
    /// u32 height, u32 flags (1 = wrapping u16 deltas along each row), then an xz body. Sampled as
    /// `r16Unorm`, so distance fields keep sub-metre steps (8 bits drew rings in the shallows).
    public static func loadR16(device: MTLDevice, name: String) -> MTLTexture? {
        guard let (width, height, values) = decodeR16(name: name) else { return nil }
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r16Unorm, width: width, height: height, mipmapped: true)
        descriptor.usage = .shaderRead
        guard let texture = device.makeTexture(descriptor: descriptor) else { return nil }
        texture.replace(region: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0, withBytes: values, bytesPerRow: width * 2)
        generateMipmaps(device: device, texture: texture)
        return texture
    }

    /// A `.zr16` grid's raw 16-bit values (row 0 north), for CPU lookups and textures.
    public static func decodeR16(name: String) -> (width: Int, height: Int, values: [UInt16])? {
        guard let url = resource(name, "zr16"), let file = try? Data(contentsOf: url), file.count > 16 else { return nil }
        var header = DioramaByteReader(file)
        let tag = header.tag(), width = Int(header.u32()), height = Int(header.u32()), flags = header.u32()
        guard tag == "ZR16", width > 0, height > 0,
              let body = try? (file.subdata(in: 16..<file.count) as NSData).decompressed(using: .lzma) as Data,
              body.count == width * height * 2 else {
            print("[ZuriEngine] bad \(name).zr16"); return nil
        }
        var values = [UInt16](repeating: 0, count: width * height)
        values.withUnsafeMutableBytes { out in body.withUnsafeBytes { out.copyMemory(from: $0) } }
        if flags & 1 != 0 {
            for row in 0..<height {
                var running: UInt16 = 0
                let base = row * width
                for column in 0..<width {
                    running = running &+ UInt16(littleEndian: values[base + column])
                    values[base + column] = running
                }
            }
        }
        return (width, height, values)
    }

    public static func generateMipmaps(device: MTLDevice, texture: MTLTexture) {
        guard texture.mipmapLevelCount > 1, let queue = device.makeCommandQueue(), let buffer = queue.makeCommandBuffer(),
              let blit = buffer.makeBlitCommandEncoder() else { return }
        blit.generateMipmaps(for: texture)
        blit.endEncoding()
        buffer.commit()
        buffer.waitUntilCompleted()
    }

    public static func load(device: MTLDevice, name: String, ext: String, gray: Bool) -> MTLTexture? {
        guard let url = resource(name, ext), let image = UIImage(contentsOfFile: url.path)?.cgImage else {
            print("[ZuriEngine] missing \(name).\(ext)"); return nil
        }
        let width = image.width, height = image.height
        let channels = gray ? 1 : 4
        var pixels = [UInt8](repeating: 0, count: width * height * channels)
        let drawn: Bool = pixels.withUnsafeMutableBytes { raw in
            let space = gray ? CGColorSpaceCreateDeviceGray() : CGColorSpaceCreateDeviceRGB()
            let info = gray ? CGImageAlphaInfo.none.rawValue : CGImageAlphaInfo.noneSkipLast.rawValue
            guard let context = CGContext(data: raw.baseAddress, width: width, height: height, bitsPerComponent: 8,
                                          bytesPerRow: width * channels, space: space, bitmapInfo: info) else { return false }
            context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
            return true
        }
        guard drawn else { return nil }
        let format: MTLPixelFormat = gray ? .r8Unorm : .rgba8Unorm
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: width, height: height, mipmapped: true)
        descriptor.usage = .shaderRead
        guard let texture = device.makeTexture(descriptor: descriptor) else { return nil }
        texture.replace(region: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0, withBytes: pixels, bytesPerRow: width * channels)
        if texture.mipmapLevelCount > 1, let queue = device.makeCommandQueue(), let buffer = queue.makeCommandBuffer(),
           let blit = buffer.makeBlitCommandEncoder() {
            blit.generateMipmaps(for: texture)
            blit.endEncoding()
            buffer.commit()
            buffer.waitUntilCompleted()
        }
        return texture
    }
}
