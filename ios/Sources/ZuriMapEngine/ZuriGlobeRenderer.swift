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
    /// The app's service area: label latitude, longitude (degrees), 1 when its outline field is bound,
    /// w the globe height mip.
    public var serviceArea: SIMD4<Float> = .zero
    /// The service area outline field's box: south, west, north, east (degrees).
    public var areaBox: SIMD4<Float> = .zero
    public init() {}
}

/// One generated low-poly tree on the globe: latitude, longitude (degrees), height (metres), yaw (radians).
public nonisolated struct ZuriGlobeTree {
    public var anchor: SIMD4<Float>
    public init(anchor: SIMD4<Float>) { self.anchor = anchor }
}

/// One sculpted cloud on the globe, drawn instanced from one of three cumulus meshes.
public nonisolated struct ZuriGlobePuff {
    /// latitude, longitude (degrees), altitude (metres), size (metres)
    public var anchor: SIMD4<Float>
    /// yaw (radians), mesh variant, horizontal stretch, 1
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
    /// The globe's ground is 32 x 16 chunks of 11.25°, each an n x n grid the vertex function builds
    /// from the vertex number: one index buffer holds the grid for every detail level.
    private var chunkIndices: MTLBuffer?
    private var chunkLevels: [(cells: Int, offset: Int, count: Int)] = []
    /// The world's real elevation (`globe_height.zr16`, 0...1, sea exactly 0), mip-mapped: the globe
    /// mesh is pushed out by it and shaded from it.
    private var globeHeight: MTLTexture?
    /// The highest ground (0...1) in each chunk, for the in-view test.
    private var chunkTop = [Float](repeating: 0, count: 512)
    /// Empties the depth buffer after the raised globe, so the rest of the frame draws as before.
    private var depthResetPipeline: MTLRenderPipelineState?
    private var depthReset: MTLDepthStencilState?
    /// Triangles in the last globe draw (diagnostics).
    public private(set) var globeTriangles = 0
    private var puffVertices: MTLBuffer?
    private var puffIndices: MTLBuffer?
    /// One draw per cumulus variant: index range in the shared buffer and its instances.
    private var cloudVariants: [(indexOffset: Int, indexCount: Int, instanceOffset: Int, instanceCount: Int)] = []
    private var puffs: MTLBuffer?
    private var puffCount = 0
    private var cloudShadowPipeline: MTLRenderPipelineState?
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
    /// The guide labels: extruded 3D "TANZANIA" and "DAR ES SALAAM" lettering with arrows.
    private var labelPipeline: MTLRenderPipelineState?
    private var labelVertices: MTLBuffer?
    /// Vertex ranges per label (0 Tanzania, 1 Dar es Salaam) in `labelVertices`.
    private var labelRanges: [(start: Int, count: Int)] = []
    /// Kept for host compatibility: the labels are static, so the map never needs an idle redraw loop.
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
    /// Signed distance to the service area outline in km (negative inside), over `areaFieldBox`.
    private var areaField: MTLTexture?
    private var areaFieldSource: ZuriServiceArea?
    private var areaFieldBox: SIMD4<Float> = .zero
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
        cloudShadowPipeline = pipeline("zuriCloudShadowVertex", "zuriShadowFragment", blend: true) { c in
            c.writeMask = .alpha
            c.alphaBlendOperation = .max
            c.sourceAlphaBlendFactor = .one
            c.destinationAlphaBlendFactor = .one
        }
        labelPipeline = pipeline("zuriLabelVertex", "zuriLabelFragment", blend: true)
        depthResetPipeline = pipeline("zuriDepthResetVertex", "zuriShadowClearFragment", blend: false) { c in c.writeMask = [] }
        let resetDescriptor = MTLDepthStencilDescriptor()
        resetDescriptor.depthCompareFunction = .always
        resetDescriptor.isDepthWriteEnabled = true
        depthReset = device.makeDepthStencilState(descriptor: resetDescriptor)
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
        buildChunkMesh(device: device)
        buildPuffMesh(device: device)
        buildLabelMesh(device: device)
        let started = CACurrentMediaTime()
        land = ZuriTextures.load(device: device, name: "globe_land", ext: "png", gray: true)
        tanzania = ZuriTextures.load(device: device, name: "tanzania", ext: "png", gray: true)
        darCoast = ZuriTextures.loadR16(device: device, name: "dar_coast")
            ?? ZuriTextures.load(device: device, name: "dar_coast", ext: "png", gray: true)
        biome = ZuriTextures.load(device: device, name: "globe_biome", ext: "png", gray: false)
        detail = ZuriTextures.load(device: device, name: "globe_detail", ext: "png", gray: false)
        loadGlobeHeight(device: device)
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
            chunkIndices, puffVertices, puffIndices, puffs, labelVertices,
            patchVertices, treeVertices, treeIndices, treeInstances
        ] + patchIndices.map { Optional($0) }
        let copied = ZuriGPU.privateCopies(staticBuffers, device: device)
        if copied.count == staticBuffers.count {
            chunkIndices = copied[0]
            puffVertices = copied[1]; puffIndices = copied[2]; puffs = copied[3]
            labelVertices = copied[4]; patchVertices = copied[5]
            treeVertices = copied[6]; treeIndices = copied[7]; treeInstances = copied[8]
            if !patchIndices.isEmpty {
                patchIndices = copied[9...].compactMap { $0 }
            }
        }
        guard skyPipeline != nil, globePipeline != nil, land != nil, chunkIndices != nil else {
            print("[ZuriEngine] globe unavailable (pipelines or land texture missing)"); return nil
        }
        print("[ZuriEngine] globe ready: \(chunkLevels.count) mesh levels, peak \(chunkTop.max() ?? 0), \(puffCount) clouds, \(treeCount) trees, textures in \(String(format: "%.3f", CACurrentMediaTime() - started))s")
    }

    /// Grid indices for one chunk at each detail level (8, 32, 64 and 128 cells a side: 1.4° down to
    /// 0.09°, one height texel). `zuriGlobeVertex` turns a vertex number into its place on the globe.
    private func buildChunkMesh(device: MTLDevice) {
        var indices: [UInt16] = []
        indices.reserveCapacity((64 + 1024 + 4096 + 16384) * 6)
        for cells in [8, 32, 64, 128] {
            let start = indices.count
            let stride = cells + 1
            for row in 0..<cells {
                for column in 0..<cells {
                    let a = UInt16(row * stride + column), b = a + 1
                    let c = a + UInt16(stride), d = c + 1
                    indices.append(a); indices.append(c); indices.append(b)
                    indices.append(b); indices.append(c); indices.append(d)
                }
            }
            chunkLevels.append((cells: cells, offset: start * 2, count: indices.count - start))
        }
        chunkIndices = device.makeBuffer(bytes: indices, length: indices.count * 2)
    }

    /// The elevation texture and each chunk's highest ground. Without the file the globe stays flat.
    private func loadGlobeHeight(device: MTLDevice) {
        guard let grid = ZuriTextures.decodeR16(name: "globe_height") else {
            print("[ZuriEngine] globe_height.zr16 missing: the globe has no relief")
            globeHeight = Self.blackTexture(device: device)
            return
        }
        let width = grid.width, height = grid.height
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r16Unorm, width: width, height: height, mipmapped: true)
        descriptor.usage = .shaderRead
        guard let texture = device.makeTexture(descriptor: descriptor) else {
            globeHeight = Self.blackTexture(device: device)
            return
        }
        texture.replace(region: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0, withBytes: grid.values, bytesPerRow: width * 2)
        ZuriTextures.generateMipmaps(device: device, texture: texture)
        globeHeight = texture
        grid.values.withUnsafeBufferPointer { values in
            for cy in 0..<16 {
                // Chunk rows run from 89.5° north in steps of 179° / 16; texture rows from 90° north.
                let north = 89.5 - 179.0 * Double(cy) / 16, south = 89.5 - 179.0 * Double(cy + 1) / 16
                let y0 = max(Int((90 - north) / 180 * Double(height)) - 2, 0)
                let y1 = min(Int((90 - south) / 180 * Double(height)) + 3, height)
                for cx in 0..<32 {
                    let x0 = max(cx * width / 32 - 2, 0), x1 = min((cx + 1) * width / 32 + 3, width)
                    var top: UInt16 = 0
                    for y in y0..<y1 {
                        let rowStart = y * width
                        top = max(top, UnsafeBufferPointer(rebasing: values[(rowStart + x0)..<(rowStart + x1)]).max() ?? 0)
                    }
                    chunkTop[cy * 32 + cx] = Float(top) / 65535
                }
            }
        }
    }

    /// Metres of lift for the highest ground at this zoom (the shader's `globeLiftScale`).
    private static func liftScale(zoom: Double) -> Double {
        let f = min(max((zoom - 6.5) / 2, 0), 1)
        return 330_000 * exp2(-max(zoom - 3, 0) * 0.6) * (1 - f * f * (3 - 2 * f))
    }

    /// The chunks to draw finely (in view and facing the camera) and coarsely (all the rest, as a
    /// cheap backdrop), from the same placement `zuriGlobeVertex` uses: each chunk is judged by nine
    /// points across it, pushed out by its highest ground.
    private func selectChunks(camera: ZuriCamera, matrices m: ZuriCamera.Matrices, worldMetres: Double,
                              lift: Double) -> (fine: [UInt32], coarse: [UInt32]) {
        let R = Double(ZuriMercator.earthRadius)
        let t = min(max(camera.flatness, 0), 1)
        let lat0 = camera.latitude * .pi / 180, lon0 = camera.longitude * .pi / 180
        let sinLat0 = sin(lat0), cosLat0 = cos(lat0)
        let unit = ZuriMercator.unit(latitude: camera.latitude, longitude: camera.longitude)
        let columns = 65, rows = 33
        var points = [SIMD3<Double>](repeating: .zero, count: columns * rows)
        var facing = [Double](repeating: 0, count: columns * rows)
        var shift = [Double](repeating: 0, count: columns)
        var sinLon = [Double](repeating: 0, count: columns), cosLon = [Double](repeating: 0, count: columns)
        for i in 0..<columns {
            var dx = Double(i) / 64 - Double(unit.x)
            dx -= dx.rounded()
            shift[i] = dx
            let dl = (Double(i) * 5.625 - 180) * .pi / 180 - lon0
            sinLon[i] = sin(dl); cosLon[i] = cos(dl)
        }
        let up = SIMD3<Double>(0, 0, 1)
        for j in 0..<rows {
            let lat = (89.5 - 179.0 * Double(j) / 32) * .pi / 180
            let dy = 0.5 - log(tan(.pi / 4 + lat / 2)) / (2 * .pi) - Double(unit.y)
            let sinLat = sin(lat), cosLat = cos(lat)
            for i in 0..<columns {
                let s = SIMD3<Double>(cosLat * sinLon[i], sinLat * cosLat0 - cosLat * sinLat0 * cosLon[i],
                                      sinLat * sinLat0 + cosLat * cosLat0 * cosLon[i])
                let sphere = s * R - SIMD3<Double>(0, 0, R)
                let plane = SIMD3<Double>(shift[i] * worldMetres, -dy * worldMetres, 0)
                let p = sphere + (plane - sphere) * t
                let lean = s + (up - s) * t
                let leanLength = simd_length(lean)
                let n = leanLength > 1e-6 ? lean / leanLength : up
                let toEye = m.eye - p
                points[j * columns + i] = p
                facing[j * columns + i] = simd_dot(n, toEye) / max(simd_length(toEye), 1e-3)
            }
        }
        // Left, right, bottom, top and the eye's own plane, as unit planes in local metres.
        let vp = m.viewProjection
        func clipRow(_ r: Int) -> SIMD4<Double> { SIMD4(vp.columns.0[r], vp.columns.1[r], vp.columns.2[r], vp.columns.3[r]) }
        let r0 = clipRow(0), r1 = clipRow(1), r3 = clipRow(3)
        let planes = [r3 + r0, r3 - r0, r3 + r1, r3 - r1, r3].map { $0 / max(simd_length(SIMD3($0.x, $0.y, $0.z)), 1e-12) }
        var fine: [UInt32] = [], coarse: [UInt32] = []
        fine.reserveCapacity(512); coarse.reserveCapacity(512)
        for cy in 0..<16 {
            for cx in 0..<32 {
                // On the unrolling map a chunk across the far meridian would stretch over the whole
                // world: it is never in view there, so it is left out.
                if t > 0 && shift[2 * cx + 2] < shift[2 * cx] { continue }
                var back = true
                var reach = [Double](repeating: -.infinity, count: planes.count)
                for j in (2 * cy)...(2 * cy + 2) {
                    for i in (2 * cx)...(2 * cx + 2) {
                        let index = j * columns + i
                        if !(facing[index] < -0.06) { back = false }
                        let p = SIMD4<Double>(points[index], 1)
                        for k in 0..<planes.count { reach[k] = max(reach[k], simd_dot(planes[k], p)) }
                    }
                }
                // The surface bulges up to 16 km between the points; its ground stands up to the lift.
                let margin = 20_000 + Double(chunkTop[cy * 32 + cx]) * lift
                let outside = reach.contains { $0 < -margin }
                let id = UInt32(cx | (cy << 5))
                if back || outside { coarse.append(id) } else { fine.append(id) }
            }
        }
        return (fine, coarse)
    }

    /// The two guide labels as one buffer: a soft ground disc, extruded stroke-font lettering and a 3D
    /// arrow pointing down at the place. 32 bytes per vertex: position.xyz + face code (1 front, 0.75
    /// sides and back, 0.35 arrow, -1 ground disc), normal.xyz + 0. Units: cap height 1, baseline at
    /// z 1.6, the arrow tip at the ground (z 0), x centred.
    private func buildLabelMesh(device: MTLDevice) {
        var all: [SIMD4<Float>] = []
        labelRanges = []
        for text in ["TANZANIA", ZuriMapEngineHooks.serviceArea.label.uppercased()] {
            let start = all.count / 2
            all += Self.labelGeometry(text)
            labelRanges.append((start: start, count: all.count / 2 - start))
        }
        if !all.isEmpty {
            labelVertices = device.makeBuffer(bytes: all, length: all.count * MemoryLayout<SIMD4<Float>>.stride)
        }
    }

    /// A geometric stroke font (Figtree-like proportions): width and strokes (x0, z0, x1, z1) per glyph.
    private static let labelGlyphs: [Character: (width: Float, strokes: [SIMD4<Float>])] = [
        "T": (0.80, [SIMD4(0, 1, 0.8, 1), SIMD4(0.4, 1, 0.4, 0)]),
        "A": (0.82, [SIMD4(0, 0, 0.41, 1), SIMD4(0.41, 1, 0.82, 0), SIMD4(0.17, 0.38, 0.65, 0.38)]),
        "N": (0.75, [SIMD4(0, 0, 0, 1), SIMD4(0, 1, 0.75, 0), SIMD4(0.75, 0, 0.75, 1)]),
        "Z": (0.70, [SIMD4(0, 1, 0.7, 1), SIMD4(0.7, 1, 0, 0), SIMD4(0, 0, 0.7, 0)]),
        "I": (0.00, [SIMD4(0, 0, 0, 1)]),
        "D": (0.72, [SIMD4(0, 0, 0, 1), SIMD4(0, 1, 0.44, 1), SIMD4(0.44, 1, 0.72, 0.74), SIMD4(0.72, 0.74, 0.72, 0.26),
                     SIMD4(0.72, 0.26, 0.44, 0), SIMD4(0.44, 0, 0, 0)]),
        "R": (0.70, [SIMD4(0, 0, 0, 1), SIMD4(0, 1, 0.5, 1), SIMD4(0.5, 1, 0.7, 0.86), SIMD4(0.7, 0.86, 0.7, 0.64),
                     SIMD4(0.7, 0.64, 0.5, 0.5), SIMD4(0.5, 0.5, 0, 0.5), SIMD4(0.36, 0.5, 0.7, 0)]),
        "E": (0.60, [SIMD4(0, 0, 0, 1), SIMD4(0, 1, 0.6, 1), SIMD4(0, 0.5, 0.5, 0.5), SIMD4(0, 0, 0.6, 0)]),
        "S": (0.70, [SIMD4(0.7, 1, 0.16, 1), SIMD4(0.16, 1, 0, 0.85), SIMD4(0, 0.85, 0, 0.66), SIMD4(0, 0.66, 0.16, 0.5),
                     SIMD4(0.16, 0.5, 0.54, 0.5), SIMD4(0.54, 0.5, 0.7, 0.34), SIMD4(0.7, 0.34, 0.7, 0.15),
                     SIMD4(0.7, 0.15, 0.54, 0), SIMD4(0.54, 0, 0, 0)]),
        "L": (0.60, [SIMD4(0, 1, 0, 0), SIMD4(0, 0, 0.6, 0)]),
        "M": (0.92, [SIMD4(0, 0, 0, 1), SIMD4(0, 1, 0.46, 0.42), SIMD4(0.46, 0.42, 0.92, 1), SIMD4(0.92, 1, 0.92, 0)]),
        "O": (0.80, [SIMD4(0.2, 0, 0.6, 0), SIMD4(0.6, 0, 0.8, 0.25), SIMD4(0.8, 0.25, 0.8, 0.75), SIMD4(0.8, 0.75, 0.6, 1),
                     SIMD4(0.6, 1, 0.2, 1), SIMD4(0.2, 1, 0, 0.75), SIMD4(0, 0.75, 0, 0.25), SIMD4(0, 0.25, 0.2, 0)]),
        "U": (0.72, [SIMD4(0, 1, 0, 0.22), SIMD4(0, 0.22, 0.2, 0), SIMD4(0.2, 0, 0.52, 0), SIMD4(0.52, 0, 0.72, 0.22),
                     SIMD4(0.72, 0.22, 0.72, 1)]),
        "K": (0.68, [SIMD4(0, 0, 0, 1), SIMD4(0.68, 1, 0, 0.42), SIMD4(0.22, 0.58, 0.68, 0)]),
        "B": (0.68, [SIMD4(0, 0, 0, 1), SIMD4(0, 1, 0.48, 1), SIMD4(0.48, 1, 0.64, 0.86), SIMD4(0.64, 0.86, 0.64, 0.66),
                     SIMD4(0.64, 0.66, 0.48, 0.52), SIMD4(0, 0.52, 0.5, 0.52), SIMD4(0.5, 0.52, 0.68, 0.36),
                     SIMD4(0.68, 0.36, 0.68, 0.16), SIMD4(0.68, 0.16, 0.5, 0), SIMD4(0.5, 0, 0, 0)])
    ]

    private static func labelGeometry(_ text: String) -> [SIMD4<Float>] {
        var out: [SIMD4<Float>] = []
        func tri(_ a: SIMD3<Float>, _ b: SIMD3<Float>, _ c: SIMD3<Float>, _ n: SIMD3<Float>, _ code: Float) {
            for p in [a, b, c] { out.append(SIMD4(p, code)); out.append(SIMD4(n, 0)) }
        }
        func quad(_ a: SIMD3<Float>, _ b: SIMD3<Float>, _ c: SIMD3<Float>, _ d: SIMD3<Float>, _ n: SIMD3<Float>, _ code: Float) {
            tri(a, b, c, n, code); tri(a, c, d, n, code)
        }
        // A stroke in the (x, z) plane extruded to a box of half width hw and half depth `depth`.
        func box(_ a: SIMD2<Float>, _ b: SIMD2<Float>, hw: Float, depth: Float, front: Float, side: Float) {
            var d = b - a
            let len = simd_length(d)
            d = len > 1e-5 ? d / len : SIMD2(0, 1)
            let p = SIMD2<Float>(-d.y, d.x)
            let a2 = a - d * hw, b2 = b + d * hw
            func P(_ q: SIMD2<Float>, _ y: Float) -> SIMD3<Float> { SIMD3(q.x, y, q.y) }
            let c0 = a2 - p * hw, c1 = b2 - p * hw, c2 = b2 + p * hw, c3 = a2 + p * hw
            let f = -depth, k = depth
            quad(P(c0, f), P(c1, f), P(c2, f), P(c3, f), SIMD3(0, -1, 0), front)
            quad(P(c3, k), P(c2, k), P(c1, k), P(c0, k), SIMD3(0, 1, 0), side)
            for (u0, u1, nn) in [(c0, c1, -p), (c1, c2, d), (c2, c3, p), (c3, c0, -d)] {
                quad(P(u0, f), P(u1, f), P(u1, k), P(u0, k), SIMD3(nn.x, 0, nn.y), side)
            }
        }
        // The soft ground disc first, so the lettering always draws over it.
        quad(SIMD3(-1, -1, 0), SIMD3(1, -1, 0), SIMD3(1, 1, 0), SIMD3(-1, 1, 0), SIMD3(0, 0, 1), -1)

        let hw: Float = 0.08, spacing: Float = 0.22, space: Float = 0.45
        var layout: [(Character, Float)] = []
        var x: Float = 0
        for ch in text {
            if let g = labelGlyphs[ch] {
                layout.append((ch, x + hw))
                x += g.width + hw * 2 + spacing
            } else {
                x += space
            }
        }
        let total = max(x - spacing, 0)
        let baseline: Float = 1.6
        for (ch, x0) in layout {
            guard let g = labelGlyphs[ch] else { continue }
            for s in g.strokes {
                let ox = x0 - total / 2
                box(SIMD2(s.x + ox, s.y + baseline), SIMD2(s.z + ox, s.w + baseline), hw: hw, depth: 0.12, front: 1, side: 0.75)
            }
        }
        // The arrow: a shaft and a four-sided point whose tip touches the place.
        box(SIMD2(0, 0.55), SIMD2(0, 1.35), hw: 0.09, depth: 0.09, front: 0.35, side: 0.35)
        let apex = SIMD3<Float>(0, 0, 0)
        let h: Float = 0.32, top: Float = 0.6
        let corners = [SIMD3<Float>(-h, -h, top), SIMD3(h, -h, top), SIMD3(h, h, top), SIMD3(-h, h, top)]
        for k in 0..<4 {
            let a = corners[k], b = corners[(k + 1) % 4]
            var n = simd_normalize(simd_cross(b - apex, a - apex))
            if simd_dot(n, (a + b) / 2 - SIMD3(0, 0, top / 2)) < 0 { n = -n }
            tri(apex, a, b, n, 0.35)
        }
        quad(corners[0], corners[1], corners[2], corners[3], SIMD3(0, 0, 1), 0.35)
        return out
    }

    /// One guide label: where, how visible and how big (points on screen), for drawing and taps.
    /// kind 0 is the extruded "TANZANIA" over the country, kind 1 the service area's name over the city.
    public nonisolated struct Guide {
        public let latitude: Double, longitude: Double
        public let alpha: Float
        public let points: Float
        public let kind: Float   // 0 Tanzania, 1 service area (Dar es Salaam)
        public init(latitude: Double, longitude: Double, alpha: Float, points: Float, kind: Float) { self.latitude = latitude; self.longitude = longitude; self.alpha = alpha; self.points = points; self.kind = kind }
    }

    public static let tanzaniaCentre = (latitude: -6.37, longitude: 34.89)
    public static let darCentre = (latitude: -6.815, longitude: 39.285)

    public static func guides(zoom: Double) -> [Guide] { guides(zoom: zoom, centre: nil) }

    /// "TANZANIA" from orbit, handing over to the city's name on the way down; the city's name fades
    /// once the camera is zoomed in inside the service area.
    public static func guides(zoom: Double, centre: CLLocationCoordinate2D?) -> [Guide] {
        let z = Float(zoom)
        func ss(_ a: Float, _ b: Float, _ x: Float) -> Float { let t = min(max((x - a) / (b - a), 0), 1); return t * t * (3 - 2 * t) }
        let tz = 1 - ss(5.2, 6.3, z)
        let area = ZuriMapEngineHooks.serviceArea
        var dar = ss(5.2, 6.0, z) * (1 - ss(9.8, 10.8, z))
        if let c = centre, area.contains(latitude: c.latitude, longitude: c.longitude) { dar *= 1 - ss(8.6, 9.6, z) }
        return [
            Guide(latitude: tanzaniaCentre.latitude, longitude: tanzaniaCentre.longitude, alpha: tz, points: 30, kind: 0),
            Guide(latitude: area.latitude, longitude: area.longitude, alpha: dar, points: 24, kind: 1)
        ]
    }

    /// Three sculpted cumulus meshes (smooth unions of blobs with a flat base), built from a level-2
    /// icosphere whose vertices are pushed out to the cloud's surface. 32 bytes per vertex:
    /// position.xyz + ambient occlusion, normal.xyz + 0; u16 indices, one range per variant.
    private func buildPuffMesh(device: MTLDevice) {
        let variants: [[SIMD4<Float>]] = [
            [SIMD4(0, 0, 0.35, 0.55), SIMD4(-0.55, 0.05, 0.2, 0.42), SIMD4(0.55, -0.05, 0.22, 0.45),
             SIMD4(0.2, 0.25, 0.52, 0.35), SIMD4(-0.25, -0.2, 0.45, 0.32)],
            [SIMD4(-0.8, 0, 0.18, 0.35), SIMD4(-0.3, 0.05, 0.3, 0.48), SIMD4(0.25, -0.05, 0.38, 0.52),
             SIMD4(0.75, 0.05, 0.22, 0.38), SIMD4(0.1, 0.2, 0.62, 0.3), SIMD4(-0.2, -0.2, 0.15, 0.35)],
            [SIMD4(0, 0, 0.3, 0.5), SIMD4(0, 0.05, 0.75, 0.4), SIMD4(0.1, -0.05, 1.08, 0.28),
             SIMD4(-0.45, 0, 0.2, 0.36), SIMD4(0.45, 0.05, 0.2, 0.38)]
        ]
        let shape = DioramaIcosphere.level2
        var vertices: [SIMD4<Float>] = []
        var indices: [UInt16] = []
        cloudVariants = []
        for blobs in variants {
            func smin(_ a: Float, _ b: Float, _ k: Float) -> Float { let h = max(k - abs(a - b), 0) / k; return min(a, b) - h * h * k * 0.25 }
            func smax(_ a: Float, _ b: Float, _ k: Float) -> Float { -smin(-a, -b, k) }
            func sdf(_ p: SIMD3<Float>) -> Float {
                var d: Float = 1e9
                for b in blobs { d = smin(d, simd_length(p - SIMD3(b.x, b.y, b.z)) - b.w, 0.28) }
                return smax(d, -p.z, 0.12)   // flat base at z 0
            }
            let origin = SIMD3<Float>(0, 0, 0.32)
            let first = vertices.count / 2
            for v in shape.vertices {
                let dir = simd_normalize(SIMD3<Float>(Float(v.x), Float(v.y), Float(v.z)))
                var lo: Float = 0, hi: Float = 0.05
                while sdf(origin + dir * hi) < 0 && hi < 3 { lo = hi; hi += 0.05 }
                for _ in 0..<14 { let mid = (lo + hi) / 2; if sdf(origin + dir * mid) < 0 { lo = mid } else { hi = mid } }
                let p = origin + dir * ((lo + hi) / 2)
                let e: Float = 0.01
                let g = SIMD3<Float>(sdf(p + SIMD3(e, 0, 0)) - sdf(p - SIMD3(e, 0, 0)),
                                     sdf(p + SIMD3(0, e, 0)) - sdf(p - SIMD3(0, e, 0)),
                                     sdf(p + SIMD3(0, 0, e)) - sdf(p - SIMD3(0, 0, e)))
                let n = simd_length(g) > 1e-6 ? simd_normalize(g) : dir
                // Crevices between the blobs: how far the field stays below the surface along the normal.
                let probe: Float = 0.22
                let ao = min(max(sdf(p + n * probe) / probe, 0), 1)
                vertices.append(SIMD4(p, ao))
                vertices.append(SIMD4(n, 0))
            }
            let start = indices.count
            for f in shape.faces {
                indices += [UInt16(Int(f.x) + first), UInt16(Int(f.y) + first), UInt16(Int(f.z) + first)]
            }
            cloudVariants.append((indexOffset: start * 2, indexCount: indices.count - start, instanceOffset: 0, instanceCount: 0))
        }
        puffVertices = device.makeBuffer(bytes: vertices, length: vertices.count * MemoryLayout<SIMD4<Float>>.stride)
        puffIndices = device.makeBuffer(bytes: indices, length: indices.count * 2)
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
        Kit.limb(&baobab, from: DV3(0, 0, -0.05), to: DV3(0, 0, 4.6), r0: 1.15, r1: 0.8, light: false)
        for a in stride(from: 0.3, to: Double.pi * 2, by: Double.pi * 2 / 4) {
            Kit.limb(&baobab, from: DV3(0, 0, 4.3), to: DV3(cos(a) * 1.6, sin(a) * 1.6, 5.6), r0: 0.36, r1: 0.18, light: false)
        }
        Kit.canopy(&baobab, [Kit.Blob(DV3(0, 0, 5.8), 1.5, squash: 0.55), Kit.Blob(DV3(1.3, 0.4, 5.6), 1.0, squash: 0.6),
                             Kit.Blob(DV3(-1.1, -0.6, 5.6), 1.0, squash: 0.6)], Kit.olive, light: false)
        let built: [DioramaMesh] = [
            Kit.puffTree(seed: 3, trunkHeight: 3.0, radius: 3.0, squash: 0.36, ring: 6, spread: 0.72, Kit.olive, light: false),
            Kit.palm(seed: 5, lean: 0.8, light: false),
            baobab,
            Kit.tieredTree(seed: 7, trunkHeight: 1.2, tiers: 4, radius: 1.9, taper: 0.7, step: 1.5, Kit.deep, light: false),
            Kit.puffTree(seed: 9, trunkHeight: 2.6, radius: 2.6, Kit.green, light: false)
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

    /// Sculpted clouds spread round the world, kept clear of the view over Tanzania and Dar.
    private func buildPuffs(device: MTLDevice) {
        var rng = SplitMix(seed: 11)
        let R = Float(ZuriMercator.earthRadius)
        var byVariant: [[ZuriGlobePuff]] = Array(repeating: [], count: max(cloudVariants.count, 1))
        var placed = 0, attempts = 0
        while placed < 28 && attempts < 400 {
            attempts += 1
            let lat = (rng.next() * 2 - 1) * 60, lon = rng.next() * 360 - 180
            if abs(lat + 6.8) < 12 && abs(lon - 39.3) < 15 { continue }
            // Above the highest raised ground (the roof of the world stands about 0.05 R tall).
            let altitude = R * (0.062 + 0.015 * rng.next())
            let size = R * (0.05 + 0.03 * rng.next())
            let variant = min(Int(rng.next() * Float(byVariant.count)), byVariant.count - 1)
            let yaw = rng.next() * 2 * .pi
            let stretch = 1.0 + 0.35 * rng.next()
            byVariant[variant].append(ZuriGlobePuff(anchor: SIMD4(lat, lon, altitude, size), offset: SIMD4(yaw, Float(variant), stretch, 1)))
            placed += 1
        }
        var list: [ZuriGlobePuff] = []
        for (k, group) in byVariant.enumerated() where k < cloudVariants.count {
            cloudVariants[k].instanceOffset = list.count * MemoryLayout<ZuriGlobePuff>.stride
            cloudVariants[k].instanceCount = group.count
            list += group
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

    /// Bakes the service area outline into a 256² signed distance field (km, negative inside) over its
    /// bounding box plus a margin, so the shader draws a crisp outline with one texture read.
    static func makeAreaField(device: MTLDevice, area: ZuriServiceArea) -> (texture: MTLTexture, box: SIMD4<Float>)? {
        let ring = area.polygon
        guard ring.count >= 3 else { return nil }
        var south = ring[0].x, north = ring[0].x, west = ring[0].y, east = ring[0].y
        for p in ring { south = min(south, p.x); north = max(north, p.x); west = min(west, p.y); east = max(east, p.y) }
        let pad = max(north - south, east - west) * 0.15 + 0.02
        south -= pad; north += pad; west -= pad; east += pad
        let size = 256
        let kmLat = 111.32, kmLon = 111.32 * cos((south + north) * 0.5 * .pi / 180)
        let pts = ring.map { SIMD2((($0.y - west) * kmLon), (($0.x - south) * kmLat)) }
        let widthKm = (east - west) * kmLon, heightKm = (north - south) * kmLat
        var values = [Float16](repeating: 0, count: size * size)
        for row in 0..<size {
            // Row 0 is the north edge (texture v grows southwards).
            let y = (1 - (Double(row) + 0.5) / Double(size)) * heightKm
            for column in 0..<size {
                let x = (Double(column) + 0.5) / Double(size) * widthKm
                var best = Double.greatestFiniteMagnitude
                var inside = false
                var j = pts.count - 1
                for i in 0..<pts.count {
                    let a = pts[i], b = pts[j]
                    let e = b - a, w = SIMD2(x, y) - a
                    let t = max(0, min(1, (w.x * e.x + w.y * e.y) / max(e.x * e.x + e.y * e.y, 1e-12)))
                    let d = w - e * t
                    best = min(best, d.x * d.x + d.y * d.y)
                    if (a.y > y) != (b.y > y), x < e.x * (y - a.y) / e.y + a.x { inside.toggle() }
                    j = i
                }
                let km = best.squareRoot()
                values[row * size + column] = Float16(inside ? -km : km)
            }
        }
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r16Float, width: size, height: size, mipmapped: false)
        d.usage = .shaderRead
        guard let texture = device.makeTexture(descriptor: d) else { return nil }
        values.withUnsafeBytes {
            texture.replace(region: MTLRegionMake2D(0, 0, size, size), mipmapLevel: 0, withBytes: $0.baseAddress!, bytesPerRow: size * 2)
        }
        return (texture, SIMD4(Float(south), Float(west), Float(north), Float(east)))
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
        guard let skyPipeline, let globePipeline, let chunkIndices, let land else { return }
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
        // From orbit the sun comes in from the upper left about a third of the way up the sky: low
        // enough that every range throws a long shadow and shows a lit and a shaded flank, high enough
        // that the valleys between them still catch light. As the globe unrolls it eases back to the
        // map's studio light so the flat map and the city keep their look.
        let studio = simd_normalize(-0.55 * right + 0.62 * screenUp + 0.56 * eye)
        let raking = simd_normalize(-0.70 * right + 0.46 * screenUp + 0.55 * eye)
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
        let area = ZuriMapEngineHooks.serviceArea
        // The globe mesh this frame: the chunks in view at a detail that keeps a cell a few points
        // wide (and the triangle count bounded), the rest coarse; the height mip follows the cell size
        // and eases between levels so the relief sharpens smoothly as the camera comes down.
        let lift = Self.liftScale(zoom: camera.zoom)
        let chunks = selectChunks(camera: camera, matrices: m, worldMetres: worldMetres, lift: lift)
        let globeZoom: Double = camera.zoom
        var cells: Int = 128
        if lift <= 0 || globeZoom < 3.2 { cells = 32 } else if globeZoom < 4.2 { cells = 64 }
        while cells > 32 && chunks.fine.count * cells * cells * 2 > 1_300_000 { cells /= 2 }
        var eased: Double = 0
        if globeZoom < 3.2 { eased = 2 }
        else if globeZoom < 3.7 { eased = 2 - (globeZoom - 3.2) * 2 }
        else if globeZoom < 4.2 { eased = 1 }
        else if globeZoom < 4.7 { eased = 1 - (globeZoom - 4.2) * 2 }
        let coarsest: Double = cells == 32 ? 2 : cells == 64 ? 1 : 0
        let mip = Float(Swift.max(eased, coarsest))
        if areaFieldSource != area {
            areaFieldSource = area
            if let built = Self.makeAreaField(device: encoder.device, area: area) {
                areaField = built.texture; areaFieldBox = built.box
            } else { areaField = nil }
        }
        u.serviceArea = SIMD4(Float(area.latitude), Float(area.longitude), areaField != nil ? 1 : 0, mip)
        u.areaBox = areaFieldBox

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
        bindLift(encoder, land: land)
        encoder.setFragmentTexture(land, index: 0)
        encoder.setFragmentTexture(tanzania ?? land, index: 1)
        encoder.setFragmentTexture(darCoast ?? land, index: 2)
        encoder.setFragmentTexture(biome ?? land, index: 3)
        encoder.setFragmentTexture(detail ?? land, index: 4)
        encoder.setFragmentTexture(darGlow, index: 5)
        encoder.setFragmentTexture(dem, index: 6)
        encoder.setFragmentTexture(areaField ?? land, index: 7)
        var look = style
        if !hasDEM { look.dem.w = 0 }
        encoder.setFragmentBytes(&look, length: MemoryLayout<ZuriStyle>.stride, index: 2)
        encoder.setFragmentSamplerState(sampler, index: 0)
        if !diagnostics.contains(.globe) {
            // While the ground is raised it is real 3D: mountains hide what lies behind them. The depth
            // is then emptied again, so the Dar patch, the props and the city draw over it as before.
            let raised = lift > 0 && depthResetPipeline != nil && depthReset != nil
            if raised { encoder.setDepthStencilState(puffDepth) }
            var drawn = 0
            func drawChunks(_ ids: [UInt32], cells: Int, mip: Float) {
                guard !ids.isEmpty, let grid = chunkLevels.first(where: { $0.cells == cells }) else { return }
                var tier = SIMD4<Float>(Float(cells), mip, 0, 0)
                encoder.setVertexBytes(ids, length: ids.count * MemoryLayout<UInt32>.stride, index: 0)
                encoder.setVertexBytes(&tier, length: MemoryLayout<SIMD4<Float>>.stride, index: 2)
                encoder.drawIndexedPrimitives(type: .triangle, indexCount: grid.count, indexType: .uint16, indexBuffer: chunkIndices,
                                              indexBufferOffset: grid.offset, instanceCount: ids.count)
                drawn += ids.count * grid.count / 3
            }
            drawChunks(chunks.fine, cells: cells, mip: mip)
            // The coarse chunks are the ones judged out of view: a safety backdrop for the sphere's
            // edge from orbit. Once the map is flat and close they are all off screen, so the ~260k
            // triangles they cost every frame buy nothing (they made the city views run hot).
            if camera.zoom < 8 || camera.flatness < 0.5 {
                drawChunks(chunks.coarse, cells: 8, mip: Swift.max(mip, 4))
            }
            globeTriangles = drawn
            if raised, let depthResetPipeline {
                encoder.setRenderPipelineState(depthResetPipeline)
                encoder.setDepthStencilState(depthReset)
                encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
                encoder.setDepthStencilState(noDepth)
            }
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
        let showTrees = props && propsFade > 0.01 && treePipeline != nil && treeVertices != nil && treeIndices != nil
            && treeInstances != nil && treeCount > 0
        let showClouds = props && propsFade > 0.01 && puffPipeline != nil && puffVertices != nil && puffIndices != nil
            && puffs != nil && puffCount > 0
        func drawTrees() {
            guard let treeIndices else { return }
            encoder.setVertexBuffer(treeVertices, offset: 0, index: 0)
            encoder.setVertexBuffer(treeInstances, offset: 0, index: 2)
            for kind in treeKinds where kind.instanceCount > 0 && kind.indexCount > 0 {
                encoder.setVertexBufferOffset(kind.vertexOffset, index: 0)
                encoder.setVertexBufferOffset(kind.instanceOffset, index: 2)
                encoder.drawIndexedPrimitives(type: .triangle, indexCount: kind.indexCount, indexType: .uint16, indexBuffer: treeIndices,
                                              indexBufferOffset: kind.indexOffset, instanceCount: kind.instanceCount)
            }
        }
        func drawClouds() {
            guard let puffIndices else { return }
            encoder.setVertexBuffer(puffVertices, offset: 0, index: 0)
            encoder.setVertexBuffer(puffs, offset: 0, index: 2)
            for variant in cloudVariants where variant.instanceCount > 0 && variant.indexCount > 0 {
                encoder.setVertexBufferOffset(variant.instanceOffset, index: 2)
                encoder.drawIndexedPrimitives(type: .triangle, indexCount: variant.indexCount, indexType: .uint16, indexBuffer: puffIndices,
                                              indexBufferOffset: variant.indexOffset, instanceCount: variant.instanceCount)
            }
        }
        if showTrees || showClouds {
            // The patch rebinds vertex textures 0/1; the props stand on the raised globe again.
            bindLift(encoder, land: land)
            // Shadows first (trees flat on the ground along the light, clouds cast far below them) into
            // the alpha mask, then one darkening pass, then the props themselves.
            if let shadowClearPipeline, let shadowResolvePipeline {
                encoder.setDepthStencilState(noDepth)
                encoder.setRenderPipelineState(shadowClearPipeline)
                encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
                if showTrees, let treeShadowPipeline {
                    encoder.setRenderPipelineState(treeShadowPipeline)
                    encoder.setDepthStencilState(shadowDepth)
                    drawTrees()
                }
                if showClouds, let cloudShadowPipeline {
                    encoder.setRenderPipelineState(cloudShadowPipeline)
                    encoder.setDepthStencilState(beamDepth)
                    drawClouds()
                }
                encoder.setDepthStencilState(noDepth)
                encoder.setRenderPipelineState(shadowResolvePipeline)
                encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
            }
            if showTrees, let treePipeline {
                encoder.setRenderPipelineState(treePipeline)
                encoder.setDepthStencilState(puffDepth)
                drawTrees()
            }
            if showClouds, let puffPipeline {
                encoder.setRenderPipelineState(puffPipeline)
                encoder.setDepthStencilState(puffDepth)
                drawClouds()
            }
        }
        if props {
            drawGuides(encoder, camera: camera, matrices: m, size: size, land: land, screenUp: screenUp)
        }
        gemOnScreen = false
        encoder.popDebugGroup()
    }

    /// The ground-lift inputs (`globeLift`) for vertex functions: land at 0, the world's elevation at
    /// 1, the sampler.
    private func bindLift(_ encoder: MTLRenderCommandEncoder, land: MTLTexture) {
        encoder.setVertexTexture(land, index: 0)
        encoder.setVertexTexture(globeHeight ?? land, index: 1)
        encoder.setVertexSamplerState(sampler, index: 0)
    }

    private struct LabelInstance {
        var anchor: SIMD4<Float>   // latitude, longitude, 0, size (metres)
        var colour: SIMD4<Float>   // arrow rgb, alpha
        var axis: SIMD4<Float>     // screen up in local space, kind
    }

    /// Champagne gold (#C5AA76) for the Tanzania arrow, pressed gold (#AD905A) for the city's.
    private static let labelArrowColours: [SIMD3<Float>] = [SIMD3(0.773, 0.667, 0.463), SIMD3(0.678, 0.565, 0.353)]

    /// Label size and the height of the text's middle in metres at the current scale (shared with tapping).
    public static func guideMetrics(_ g: Guide, metresPerPoint: Double) -> (size: Double, hover: Double) {
        let size = Double(g.points) * 0.5 * metresPerPoint
        return (size, size * 2.0)
    }

    private func drawGuides(_ encoder: MTLRenderCommandEncoder, camera: ZuriCamera, matrices: ZuriCamera.Matrices,
                            size: CGSize, land: MTLTexture, screenUp: SIMD3<Float>) {
        guard let labelPipeline, let labelVertices, labelRanges.count == 2 else { return }
        let centre = CLLocationCoordinate2D(latitude: camera.latitude, longitude: camera.longitude)
        var drawn: [(LabelInstance, Int)] = []
        for g in Self.guides(zoom: camera.zoom, centre: centre) where g.alpha > 0.01 {
            let kind = Int(g.kind.rounded())
            guard kind >= 0, kind < labelRanges.count else { continue }
            let metrics = Self.guideMetrics(g, metresPerPoint: matrices.metresPerPoint)
            let colour = Self.labelArrowColours[min(kind, Self.labelArrowColours.count - 1)]
            drawn.append((LabelInstance(anchor: SIMD4(Float(g.latitude), Float(g.longitude), 0, Float(metrics.size)),
                                        colour: SIMD4(colour, g.alpha), axis: SIMD4(screenUp, Float(kind))), kind))
        }
        guard !drawn.isEmpty else { return }
        encoder.setRenderPipelineState(labelPipeline)
        encoder.setDepthStencilState(puffDepth)
        bindLift(encoder, land: land)
        encoder.setVertexBuffer(labelVertices, offset: 0, index: 0)
        for (instance, kind) in drawn {
            var item = instance
            let range = labelRanges[kind]
            encoder.setVertexBytes(&item, length: MemoryLayout<LabelInstance>.stride, index: 2)
            encoder.drawPrimitives(type: .triangle, vertexStart: range.start, vertexCount: range.count)
        }
    }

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
