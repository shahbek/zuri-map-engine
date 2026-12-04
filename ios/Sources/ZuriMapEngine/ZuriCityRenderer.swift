import CoreLocation
import Foundation
import Metal
import simd

/// Uniforms for the overview city shaders. Layout matches `CityUniforms` in the MSL below.
public nonisolated struct ZuriCityUniforms {
    /// Local metres around `ZuriCityRenderer.origin` (x east, y north, z up) to clip.
    public var transform: simd_float4x4 = matrix_identity_float4x4
    /// xyz eye in local metres, w camera distance (metres).
    public var eye: SIMD4<Float> = .zero
    /// x metres per point at the centre, y zoom, z night (0/1), w unused.
    public var params: SIMD4<Float> = .zero
    /// x ground cover alpha, y major roads, z tertiary roads, w residential roads (width scales 0..1).
    public var fades: SIMD4<Float> = .zero
    /// x footpaths and living streets, y big buildings rise, z small buildings rise, w attached tile count.
    public var fades2: SIMD4<Float> = .zero
    /// Attached baked tiles (min x, min y, max x, max y in local metres): the overview steps aside there.
    public var rects: (SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>) = (.zero, .zero, .zero, .zero)
    /// Sun direction (toward the sun), w the building cut-off: no overview building stands further
    /// than this from the eye (metres), and they sink flat over the last 30%.
    public var sun: SIMD4<Float> = .zero
    /// Local metres to the ground-height texture (`ZuriGroundHeights.mapping`).
    public var ground: SIMD4<Float> = .zero
    /// Per attached tile: xy its centre (local metres), z its focus mask (16 bits as a float: the
    /// chunks where the tile draws its building shells), w unused.
    public var centres: (SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>) = (.zero, .zero, .zero, .zero)
    /// Per attached tile: its arrival / departure reveal (`DioramaBakedReveal.uniform`: radius,
    /// feather, active). The city steps aside exactly where the tile has fully arrived.
    public var reveals: (SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>) = (.zero, .zero, .zero, .zero)
    /// Local metres to the Dar coast field's uv (sx, ox, sy, oy), for the sea's depth.
    public var coast: SIMD4<Float> = .zero
    /// Local metres to the elevation model's uv (`ZuriGroundHeights.demMapping`).
    public var terrain: SIMD4<Float> = .zero
    /// x geometric height scale (`ZuriGroundHeights.scale`), y the baked grid's pad texels.
    public var relief: SIMD4<Float> = .zero
    /// Landmarks drawing their own model now (x0, y0, x1, y1 local metres; count in relief.w): no box there.
    public var marks: (SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>,
                SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>) =
        (.zero, .zero, .zero, .zero, .zero, .zero, .zero, .zero, .zero, .zero, .zero, .zero, .zero, .zero, .zero, .zero)
    /// Cinematic atmosphere (`ZuriLightingMood.atmosphere`); h1.w 0 keeps today's haze.
    public var h0: SIMD4<Float> = .zero
    public var h1: SIMD4<Float> = .zero
    public var h2: SIMD4<Float> = .zero
    public init() {}
}

/// One attached baked tile as the overview city sees it.
public nonisolated struct ZuriCityTile {
    public let tile: DioramaTileID
    /// Chunks where the tile draws its building shells (bit = row * 4 + column, rows from the south).
    public let focus: UInt16
    /// The tile's reveal this frame (`DioramaBakedReveal.uniform`).
    public let reveal: SIMD4<Float>
    public init(tile: DioramaTileID, focus: UInt16, reveal: SIMD4<Float>) { self.tile = tile; self.focus = focus; self.reveal = reveal }
}

/// The whole of Dar es Salaam between the globe and the baked 3D tiles: ground cover (water, beaches,
/// parks, forest, the airport...), every road with casing, and every building of the 3D-city area as
/// soft clay boxes and hip-roof houses that rise in as you zoom. Read from the compact description
/// `dar_city.zcd2` (`tools/zuri-city/make_city.py` + `pack_zcd2.py`), built on a background thread at launch.
///
/// Only what the camera sees is drawn: everything is grouped in 1.5 km cells culled against the view,
/// small streets and buildings only near the camera. Inside an attached baked tile the overview steps
/// aside, so the detailed tile takes over seamlessly with no reveal.
@MainActor
public final class ZuriCityRenderer {
    public nonisolated static let origin = CLLocationCoordinate2D(latitude: -6.835, longitude: 39.30)
    public nonisolated static let cell: Float = 1500

    /// A run of geometry in one cell at one detail level.
    public nonisolated struct Range {
        public var level: Int
        public var start: Int
        public var count: Int
        public var low: SIMD3<Float>
        public var high: SIMD3<Float>
        public init(level: Int, start: Int, count: Int, low: SIMD3<Float>, high: SIMD3<Float>) { self.level = level; self.start = start; self.count = count; self.low = low; self.high = high }
    }

    /// A named road kept on the CPU for street names.
    public nonisolated struct NamedRoad: Sendable {
        public var roadClass: Int
        public var name: Int
        public var points: [SIMD2<Float>]
        public init(roadClass: Int, name: Int, points: [SIMD2<Float>]) { self.roadClass = roadClass; self.name = name; self.points = points }
    }

    /// Everything built from the file, handed to the main thread once.
    public nonisolated final class Geometry: @unchecked Sendable {
        public var areaVertices: MTLBuffer?
        public var areaIndices: MTLBuffer?
        public var areaIndexCount = 0
        public var roadVertices: MTLBuffer?
        public var roadIndices: MTLBuffer?
        public var roadRanges: [Range] = []
        public var boxMesh: (vertices: MTLBuffer, indices: MTLBuffer, count: Int)?
        public var hipMesh: (vertices: MTLBuffer, indices: MTLBuffer, count: Int)?
        public var houses: MTLBuffer?
        public var boxRanges: [Range] = []
        public var hipRanges: [Range] = []
        public var blockVertices: MTLBuffer?
        public var blockIndices: MTLBuffer?
        public var blockRanges: [Range] = []
        public var names: [String] = []
        public var namedRoads: [NamedRoad] = []
        public var triangles = 0

        /// Moves every buffer into GPU-only memory (they are never written again), one blit.
        public func moveToPrivate(device: MTLDevice) {
            let list: [MTLBuffer?] = [areaVertices, areaIndices, roadVertices, roadIndices, houses, blockVertices, blockIndices,
                                      boxMesh?.vertices, boxMesh?.indices, hipMesh?.vertices, hipMesh?.indices]
            let moved = ZuriGPU.privateCopies(list, device: device)
            guard moved.count == list.count else { return }
            areaVertices = moved[0]; areaIndices = moved[1]; roadVertices = moved[2]; roadIndices = moved[3]
            houses = moved[4]; blockVertices = moved[5]; blockIndices = moved[6]
            if let box = boxMesh, let v = moved[7], let i = moved[8] { boxMesh = (v, i, box.count) }
            if let hip = hipMesh, let v = moved[9], let i = moved[10] { hipMesh = (v, i, hip.count) }
        }
        public init() {}
    }

    private var areaPipeline: MTLRenderPipelineState?
    private var roadPipeline: MTLRenderPipelineState?
    private var housePipeline: MTLRenderPipelineState?
    private var blockPipeline: MTLRenderPipelineState?
    private var flatState: MTLDepthStencilState?
    private var solidState: MTLDepthStencilState?
    /// The baked area's ground heights: everything in the overview stands on them.
    private var groundTexture: MTLTexture?
    /// The Dar elevation model (same grid as the coast field), for the relief on the ground cover.
    private var dem: MTLTexture?
    private var hasDEM = false
    public private(set) var geometry: Geometry?
    public private(set) var lastTriangles = 0
    /// Draw calls of the last frame, for the frame log.
    public private(set) var lastDrawCalls = 0
    /// Called on the main thread once the city is built.
    public var onReady: (() -> Void)?
    /// The plain-white map style: buildings and sand turn white; roads, greens and water keep colour.
    public var plainWhite = false
    /// Dull Apple Maps 3D lighting while keeping regular building and land colours.
    public var mutedLighting = false

    public init?(device: MTLDevice, color: MTLPixelFormat, depth: MTLPixelFormat) {
        let library: MTLLibrary
        do { library = try ZuriShaderCache.library(device, source: Self.source) } catch {
            print("[ZuriEngine] city shaders failed: \(error.localizedDescription)"); return nil
        }
        func pipeline(_ vertex: String, _ fragment: String, blend: Bool) -> MTLRenderPipelineState? {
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
            d.depthAttachmentPixelFormat = depth
            d.rasterSampleCount = ZuriGPU.samples
            do { return try ZuriPipelineArchive.shared.makePipeline(device: device, descriptor: d) } catch {
                print("[ZuriEngine] city pipeline \(vertex) failed: \(error.localizedDescription)"); return nil
            }
        }
        areaPipeline = pipeline("zuriAreaVertex", "zuriAreaFragment", blend: true)
        roadPipeline = pipeline("zuriRoadVertex", "zuriRoadFragment", blend: true)
        housePipeline = pipeline("zuriHouseVertex", "zuriBuildingFragment", blend: false)
        blockPipeline = pipeline("zuriBlockVertex", "zuriBuildingFragment", blend: false)
        let flat = MTLDepthStencilDescriptor()
        flat.depthCompareFunction = .always
        flat.isDepthWriteEnabled = false
        flatState = device.makeDepthStencilState(descriptor: flat)
        let solid = MTLDepthStencilDescriptor()
        solid.depthCompareFunction = .less
        solid.isDepthWriteEnabled = true
        solidState = device.makeDepthStencilState(descriptor: solid)
        groundTexture = ZuriGroundHeights.shared.makeTexture(device: device)
        let relief = ZuriTerrain.dem(device: device)
        hasDEM = relief != nil
        dem = relief ?? ZuriTerrain.flat(device: device)

        // The city is built once per launch and shared by every map on screen (home, booking, trip
        // history...), so a second map costs no build time and no extra memory.
        if let shared = Self.sharedGeometry {
            geometry = shared
            return
        }
        Self.waiting.append { [weak self] built in
            guard let self else { return }
            self.geometry = built
            self.onReady?()
        }
        guard !Self.building else { return }
        Self.building = true
        nonisolated(unsafe) let dev = device
        Task.detached(priority: .userInitiated) {
            let started = CFAbsoluteTimeGetCurrent()
            let built = Self.build(device: dev)
            built?.moveToPrivate(device: dev)
            let seconds = CFAbsoluteTimeGetCurrent() - started
            await MainActor.run {
                Self.building = false
                guard let built else { Self.waiting.removeAll(); return }
                Self.sharedGeometry = built
                print("[ZuriEngine] city built in \(String(format: "%.2f", seconds)) s: \(built.triangles) triangles, \(built.namedRoads.count) named roads")
                let waiting = Self.waiting
                Self.waiting.removeAll()
                for done in waiting { done(built) }
            }
        }
    }

    private static var sharedGeometry: Geometry?
    private static var waiting: [(Geometry) -> Void] = []
    private static var building = false
    /// Reused per-frame scratch list of merged visible draw runs (avoids per-pass heap allocations).
    private var drawRuns: [(start: Int, count: Int)] = []

    // MARK: Drawing

    /// Draws the city for this frame. `tiles` are the attached baked tiles (the overview steps aside there).
    public func draw(_ encoder: MTLRenderCommandEncoder, camera: ZuriCamera, size: CGSize, night: Bool,
              tiles: [ZuriCityTile], coast: (texture: MTLTexture, mapping: SIMD4<Float>)?, style: ZuriStyle,
              frame precomputedFrame: DioramaFrame? = nil, matrices precomputedMatrices: ZuriCamera.Matrices? = nil) {
        lastTriangles = 0
        lastDrawCalls = 0
        guard let g = geometry, camera.zoom >= 8.5 else { return }
        let frame = precomputedFrame ?? camera.frame(size: size)
        let transform = frame.transform(origin: Self.origin)
        let eye = frame.eye(transform: transform, origin: Self.origin).position
        let m = precomputedMatrices ?? camera.matrices(size: size)
        let zoom = camera.zoom
        func ramp(_ a: Double, _ b: Double) -> Float { Float(min(max((zoom - a) / (b - a), 0), 1)) }

        var u = ZuriCityUniforms()
        u.transform = DioramaFrame.float(transform)
        u.eye = SIMD4(eye, Float(m.distance))
        let muted = plainWhite || mutedLighting
        u.params = SIMD4(Float(m.metresPerPoint), Float(zoom), night ? 1 : 0, plainWhite ? 2 : (muted ? 1 : 0))
        u.fades = SIMD4(ramp(8.6, 10.2), ramp(8.8, 10.0), ramp(10.6, 11.6), ramp(12.0, 13.0))
        u.fades2 = SIMD4(ramp(13.8, 14.6), ramp(12.6, 13.6), ramp(13.6, 14.5), 0)
        let projection = DioramaProjection(origin: Self.origin)
        var rects = (SIMD4<Float>.zero, SIMD4<Float>.zero, SIMD4<Float>.zero, SIMD4<Float>.zero)
        var centres = rects, reveals = rects
        var count = 0
        for entry in tiles.prefix(4) {
            let tile = entry.tile
            let a = projection.local(longitude: tile.west, latitude: tile.south)
            let b = projection.local(longitude: tile.east, latitude: tile.north)
            let c = projection.local(longitude: tile.centre.longitude, latitude: tile.centre.latitude)
            let rect = SIMD4(Float(a.x), Float(a.y), Float(b.x), Float(b.y))
            let centre = SIMD4(Float(c.x), Float(c.y), Float(entry.focus), 0)
            switch count {
            case 0: rects.0 = rect; centres.0 = centre; reveals.0 = entry.reveal
            case 1: rects.1 = rect; centres.1 = centre; reveals.1 = entry.reveal
            case 2: rects.2 = rect; centres.2 = centre; reveals.2 = entry.reveal
            default: rects.3 = rect; centres.3 = centre; reveals.3 = entry.reveal
            }
            count += 1
        }
        u.fades2.w = Float(count)
        u.rects = rects; u.centres = centres; u.reveals = reveals
        u.coast = coast?.mapping ?? .zero
        // Hard building horizon: wide views showed boxes 10 km out. A few camera distances, never past 4 km.
        let buildingCap = min(4000, max(1800, Float(m.distance) * 2.2))
        let plain = muted && !night
        let sunDir = plain ? ZuriLightingMood.plainWhiteLight.sun : ZuriLightingMood.active(night: night).light.sun
        u.sun = SIMD4(simd_normalize(sunDir), buildingCap)
        if plain {
            u.h0 = .zero; u.h1 = .zero; u.h2 = .zero
        } else {
            let atmosphere = ZuriLightingMood.atmosphere(night: night)
            u.h0 = atmosphere.0; u.h1 = atmosphere.1; u.h2 = atmosphere.2
        }
        u.ground = ZuriGroundHeights.shared.mapping
        u.terrain = ZuriGroundHeights.shared.demMapping
        u.relief = SIMD4(ZuriGroundHeights.scale, Float(ZuriGroundHeights.shared.pad), ZuriWaterShader.clock, 0)
        // With no elevation model, only the baked area's heights remain (uv outside the window reads 0).
        if !hasDEM { u.terrain = SIMD4(0, -1, 0, -1) }
        let focusLocal = projection.local(longitude: camera.longitude, latitude: camera.latitude)
        let marks = DioramaLandmarkFootprints.shown(in: projection, near: SIMD2<Float>(Float(focusLocal.x), Float(focusLocal.y)))
        u.relief.w = Float(marks.count)
        withUnsafeMutableBytes(of: &u.marks) { raw in
            for (i, r) in marks.prefix(16).enumerated() { raw.storeBytes(of: r, toByteOffset: i * 16, as: SIMD4<Float>.self) }
        }
        let lift = 28 + ZuriGroundHeights.shared.maxMetres * max(u.relief.x, 1)

        let clip = u.transform
        let distance = Float(m.distance)
        // Extract the 5 frustum half-spaces (left, right, bottom, top, behind) once from clip rows.
        let r0 = SIMD4<Float>(clip.columns.0.x, clip.columns.1.x, clip.columns.2.x, clip.columns.3.x)
        let r1 = SIMD4<Float>(clip.columns.0.y, clip.columns.1.y, clip.columns.2.y, clip.columns.3.y)
        let r3 = SIMD4<Float>(clip.columns.0.w, clip.columns.1.w, clip.columns.2.w, clip.columns.3.w)
        let pLeft = r3 + r0, pRight = r3 - r0, pBottom = r3 + r1, pTop = r3 - r1, pBehind = r3
        @inline(__always)
        func outsidePlane(_ plane: SIMD4<Float>, low: SIMD3<Float>, high: SIMD3<Float>, strict: Bool = false) -> Bool {
            let px = plane.x >= 0 ? high.x : low.x
            let py = plane.y >= 0 ? high.y : low.y
            let pz = plane.z >= 0 ? high.z : low.z
            let d = plane.x * px + plane.y * py + plane.z * pz + plane.w
            return strict ? d <= 0 : d < 0
        }
        func visible(_ r: Range, within reach: Float) -> Bool {
            // Near enough for this detail level?
            // Bounds are lifted by the highest ground (the overview stands on the terrain).
            let high = r.high + SIMD3<Float>(0, 0, lift)
            let nearest = simd_clamp(eye, r.low, high)
            if simd_length_squared(nearest - eye) > reach * reach { return false }
            if outsidePlane(pBehind, low: r.low, high: high, strict: true) { return false }
            if outsidePlane(pLeft, low: r.low, high: high) { return false }
            if outsidePlane(pRight, low: r.low, high: high) { return false }
            if outsidePlane(pBottom, low: r.low, high: high) { return false }
            if outsidePlane(pTop, low: r.low, high: high) { return false }
            return true
        }
        /// Visible runs merged into contiguous draws, reusing `drawRuns` across passes.
        func fillRuns(_ ranges: [Range], reach: (Int) -> Float?) {
            drawRuns.removeAll(keepingCapacity: true)
            for r in ranges {
                guard let limit = reach(r.level), visible(r, within: limit) else { continue }
                if let last = drawRuns.last, last.start + last.count == r.start {
                    drawRuns[drawRuns.count - 1].count += r.count
                } else {
                    drawRuns.append((r.start, r.count))
                }
            }
        }
        let haze = distance * 20

        encoder.pushDebugGroup("Zuri city")
        encoder.setCullMode(.none)
        encoder.setVertexBytes(&u, length: MemoryLayout<ZuriCityUniforms>.stride, index: 1)
        encoder.setFragmentBytes(&u, length: MemoryLayout<ZuriCityUniforms>.stride, index: 0)
        encoder.setVertexTexture(groundTexture, index: 0)
        encoder.setVertexTexture(dem, index: 1)
        encoder.setFragmentTexture(coast?.texture ?? groundTexture, index: 0)
        // The relief uses the coast field's grid, so the coast mapping also places the DEM.
        encoder.setFragmentTexture(dem, index: 1)
        var look = style
        if !hasDEM || coast == nil { look.dem.w = 0 }
        encoder.setFragmentBytes(&look, length: MemoryLayout<ZuriStyle>.stride, index: 2)

        // Ground cover.
        if u.fades.x > 0.01, let areaPipeline, let v = g.areaVertices, let i = g.areaIndices, g.areaIndexCount > 0 {
            encoder.setRenderPipelineState(areaPipeline)
            encoder.setDepthStencilState(flatState)
            encoder.setVertexBuffer(v, offset: 0, index: 0)
            encoder.drawIndexedPrimitives(type: .triangle, indexCount: g.areaIndexCount, indexType: .uint32, indexBuffer: i, indexBufferOffset: 0)
            lastTriangles += g.areaIndexCount / 3; lastDrawCalls += 1
        }

        // Roads: the fills only (no pale casing: it read as a white stroke round every road).
        if u.fades.y > 0.01, let roadPipeline, let v = g.roadVertices, let i = g.roadIndices {
            let r2 = distance * 14, r3 = distance * 6
            fillRuns(g.roadRanges) { level in
                switch level {
                case 0: return u.fades.y > 0.01 ? haze : nil
                case 1: return u.fades.z > 0.01 ? haze : nil
                case 2: return u.fades.w > 0.01 ? r2 : nil
                default: return u.fades2.x > 0.01 ? r3 : nil
                }
            }
            encoder.setRenderPipelineState(roadPipeline)
            encoder.setDepthStencilState(flatState)
            encoder.setVertexBuffer(v, offset: 0, index: 0)
            for pass in 1..<2 {
                var p = SIMD4<Float>(Float(pass), 0, 0, 0)
                encoder.setVertexBytes(&p, length: MemoryLayout<SIMD4<Float>>.stride, index: 2)
                encoder.setFragmentBytes(&p, length: MemoryLayout<SIMD4<Float>>.stride, index: 1)
                for d in drawRuns {
                    encoder.drawIndexedPrimitives(type: .triangle, indexCount: d.count, indexType: .uint32, indexBuffer: i,
                                                  indexBufferOffset: d.start * 4)
                    lastTriangles += d.count / 3; lastDrawCalls += 1
                }
            }
        }

        // Buildings.
        if u.fades2.y > 0.01 {
            // Big buildings to 12 camera distances (past that even a 40 m block is a pixel or two).
            // and never past the building horizon (u.sun.w), where the shader has sunk them flat.
            let bigReach = min(haze, distance * 12, u.sun.w)
            let smallReach = min(distance * 7, u.sun.w * 0.6)
            let pick: (Int) -> Float? = { level in
                level == 0 ? (u.fades2.y > 0.01 ? bigReach : nil) : (u.fades2.z > 0.01 ? smallReach : nil)
            }
            encoder.setDepthStencilState(solidState)
            if let housePipeline, let houses = g.houses {
                encoder.setRenderPipelineState(housePipeline)
                encoder.setVertexBuffer(houses, offset: 0, index: 2)
                for (mesh, ranges) in [(g.boxMesh, g.boxRanges), (g.hipMesh, g.hipRanges)] {
                    guard let mesh else { continue }
                    encoder.setVertexBuffer(mesh.vertices, offset: 0, index: 0)
                    fillRuns(ranges, reach: pick)
                    for d in drawRuns {
                        encoder.drawIndexedPrimitives(type: .triangle, indexCount: mesh.count, indexType: .uint16, indexBuffer: mesh.indices,
                                                      indexBufferOffset: 0, instanceCount: d.count, baseVertex: 0, baseInstance: d.start)
                        lastTriangles += mesh.count / 3 * d.count; lastDrawCalls += 1
                    }
                }
            }
            if let blockPipeline, let v = g.blockVertices, let i = g.blockIndices {
                encoder.setRenderPipelineState(blockPipeline)
                encoder.setVertexBuffer(v, offset: 0, index: 0)
                fillRuns(g.blockRanges, reach: pick)
                for d in drawRuns {
                    encoder.drawIndexedPrimitives(type: .triangle, indexCount: d.count, indexType: .uint32, indexBuffer: i, indexBufferOffset: d.start * 4)
                    lastTriangles += d.count / 3; lastDrawCalls += 1
                }
            }
        }
        encoder.popDebugGroup()
    }

    // MARK: Building the city (background thread)

    public nonisolated struct AreaVertex {
        public var position: SIMD2<Float>
        public var kind: UInt32
        public init(position: SIMD2<Float>, kind: UInt32) { self.position = position; self.kind = kind }
    }
    public nonisolated struct RoadVertex {
        public var position: SIMD2<Float>
        public var miter: SIMD2<Float16>
        public var info: SIMD4<UInt8>
        public init(position: SIMD2<Float>, miter: SIMD2<Float16>, info: SIMD4<UInt8>) { self.position = position; self.miter = miter; self.info = info }
    }
    public nonisolated struct HouseInstance {
        public var centre: SIMD2<Float>
        public var half: SIMD2<Float>
        public var axis: SIMD2<Float>
        public var height: Float
        public var info: UInt32
        public init(centre: SIMD2<Float>, half: SIMD2<Float>, axis: SIMD2<Float>, height: Float, info: UInt32) { self.centre = centre; self.half = half; self.axis = axis; self.height = height; self.info = info }
    }
    public nonisolated struct BlockVertex {
        public var position: SIMD4<Float>
        public var anchor: SIMD2<Float>
        public var pad: SIMD2<Float> = .zero
        public init(position: SIMD4<Float>, anchor: SIMD2<Float>, pad: SIMD2<Float> = .zero) { self.position = position; self.anchor = anchor; self.pad = pad }
    }

    private nonisolated struct Reader {
        let bytes: [UInt8]
        var at = 0
        mutating func u8() -> Int { defer { at += 1 }; return Int(bytes[at]) }
        mutating func u16() -> Int { defer { at += 2 }; return Int(bytes[at]) | Int(bytes[at + 1]) << 8 }
        mutating func i16() -> Int { let v = u16(); return v >= 32768 ? v - 65536 : v }
        mutating func u32() -> Int { defer { at += 4 }; return Int(bytes[at]) | Int(bytes[at + 1]) << 8 | Int(bytes[at + 2]) << 16 | Int(bytes[at + 3]) << 24 }
        mutating func f64() -> Double {
            var raw: UInt64 = 0
            for k in 0..<8 { raw |= UInt64(bytes[at + k]) << (8 * UInt64(k)) }
            at += 8
            return Double(bitPattern: raw)
        }
        mutating func string(_ n: Int) -> String { defer { at += n }; return String(decoding: bytes[at..<at + n], as: UTF8.self) }
    }

    nonisolated private static func cellKey(_ p: SIMD2<Float>) -> Int {
        let cx = Int(floor(p.x / cell)) + 32, cy = Int(floor(p.y / cell)) + 32
        return min(max(cy, 0), 63) * 64 + min(max(cx, 0), 63)
    }

    /// Groups items by (level, cell) into contiguous runs; `emit` appends one item and returns its bounds.
    nonisolated private static func grouped<T>(_ items: [T], level: (T) -> Int, key: (T) -> SIMD2<Float>,
                                               emit: (T) -> (count: Int, low: SIMD3<Float>, high: SIMD3<Float>)) -> [Range] {
        var buckets: [Int: [Int]] = [:]
        for (index, item) in items.enumerated() { buckets[level(item) * 10_000 + cellKey(key(item)), default: []].append(index) }
        var ranges: [Range] = []
        var cursor = 0
        for bucket in buckets.keys.sorted() {
            var low = SIMD3<Float>(repeating: .greatestFiniteMagnitude), high = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
            let start = cursor
            for index in buckets[bucket]! {
                let r = emit(items[index])
                cursor += r.count
                low = simd_min(low, r.low); high = simd_max(high, r.high)
            }
            ranges.append(Range(level: bucket / 10_000, start: start, count: cursor - start, low: low, high: high))
        }
        return ranges
    }

    nonisolated private static func build(device: MTLDevice) -> Geometry? {
        func resource(_ ext: String) -> Data? {
            guard let url = Bundle.main.url(forResource: "dar_city", withExtension: ext)
                    ?? Bundle.main.url(forResource: "dar_city", withExtension: ext, subdirectory: "ZuriCity") else { return nil }
            return try? Data(contentsOf: url, options: .alwaysMapped)
        }
        // Shipped: ZCD2 (2.4 MB, xz columns). ZCD1 (5 MB, raw deflate) is still read if present.
        let bodyBytes: [UInt8]
        if let file = resource("zcd2"), let body = ZuriCityZCD2.zcd1Body(from: file) {
            bodyBytes = body
        } else if let file = resource("zcd"), file.count > 8, file.prefix(4) == Data("ZCD1".utf8),
                  let raw = try? (file.subdata(in: 8..<file.count) as NSData).decompressed(using: .zlib) as Data {
            bodyBytes = [UInt8](raw)
        } else {
            print("[ZuriEngine] dar_city.zcd2 missing or unreadable"); return nil
        }
        var r = Reader(bytes: bodyBytes)
        let g = Geometry()
        _ = r.f64(); _ = r.f64()
        let nameCount = r.u32()
        g.names.reserveCapacity(nameCount)
        for _ in 0..<nameCount { let n = r.u8(); g.names.append(r.string(n)) }

        // Ground cover: classes come in drawing order.
        var areaVertices: [AreaVertex] = [], areaIndices: [UInt32] = []
        // Land cover is split into triangles of at most about 120 m so it follows the raised ground
        // (the elevation model's texels are 86 m); water lies at sea level and stays as it is.
        let areaEdge: Float = 120
        for _ in 0..<r.u32() {
            let kind = r.u8(), vertexCount = r.u32(), indexCount = r.u32()
            let base = UInt32(areaVertices.count)
            var points: [SIMD2<Float>] = []
            points.reserveCapacity(vertexCount)
            for _ in 0..<vertexCount {
                let p = SIMD2(Float(r.i16()), Float(r.i16()))
                points.append(p)
                areaVertices.append(AreaVertex(position: p, kind: UInt32(kind)))
            }
            let water = kind == 0 || kind >= 16
            var t = 0
            while t + 2 < indexCount {
                let ia = r.u32(), ib = r.u32(), ic = r.u32()
                t += 3
                guard ia < points.count, ib < points.count, ic < points.count else { continue }
                let a = points[ia], b = points[ib], c = points[ic]
                let longest = max(simd_distance(a, b), simd_distance(b, c), simd_distance(c, a))
                let n = water ? 1 : min(Int((longest / areaEdge).rounded(.up)), 24)
                if n <= 1 {
                    areaIndices.append(base + UInt32(ia))
                    areaIndices.append(base + UInt32(ib))
                    areaIndices.append(base + UInt32(ic))
                    continue
                }
                // Barycentric grid: row i has n - i + 1 points from the a-b edge toward c.
                let start = UInt32(areaVertices.count)
                var rowStart: [UInt32] = []
                rowStart.reserveCapacity(n + 1)
                for i in 0...n {
                    rowStart.append(UInt32(areaVertices.count) - start)
                    for j in 0...(n - i) {
                        let u = Float(j) / Float(n), v = Float(i) / Float(n)
                        areaVertices.append(AreaVertex(position: a + (b - a) * u + (c - a) * v, kind: UInt32(kind)))
                    }
                }
                for i in 0..<n {
                    for j in 0..<(n - i) {
                        let p0 = start + rowStart[i] + UInt32(j), p1 = p0 + 1
                        let q0 = start + rowStart[i + 1] + UInt32(j)
                        areaIndices.append(p0); areaIndices.append(p1); areaIndices.append(q0)
                        if j < n - i - 1 { areaIndices.append(p1); areaIndices.append(q0 + 1); areaIndices.append(q0) }
                    }
                }
            }
            while t < indexCount { _ = r.u32(); t += 1 }
        }
        g.areaVertices = device.makeBuffer(bytes: areaVertices, length: max(areaVertices.count, 1) * MemoryLayout<AreaVertex>.stride)
        g.areaIndices = device.makeBuffer(bytes: areaIndices, length: max(areaIndices.count, 1) * 4)
        g.areaIndexCount = areaIndices.count
        g.triangles += areaIndices.count / 3

        // Roads.
        struct Road { var cls: Int; var flags: Int; var name: Int; var points: [SIMD2<Float>] }
        var roads: [Road] = []
        for _ in 0..<r.u32() {
            let cls = r.u8(), flags = r.u8(), name = r.u16(), n = r.u16()
            var pts: [SIMD2<Float>] = []
            pts.reserveCapacity(n)
            for _ in 0..<n {
                let p = SIMD2(Float(r.i16()), Float(r.i16()))
                if let last = pts.last, simd_distance(last, p) < 0.5 { continue }
                pts.append(p)
            }
            if pts.count >= 2 { roads.append(Road(cls: cls, flags: flags, name: name, points: pts)) }
        }
        // The standard-gauge railway (flag 8): `dar_sgr_line.json`, drawn as a pale strip like a major
        // road wherever no detailed area (which carries the real viaduct) is loaded. Never routed on or named.
        struct RailFile: Decodable { let lines: [[[Double]]] }
        if let url = Bundle.main.url(forResource: "dar_sgr_line", withExtension: "json"),
           let data = try? Data(contentsOf: url), let file = try? JSONDecoder().decode(RailFile.self, from: data) {
            let projection = DioramaProjection(origin: origin)
            for line in file.lines {
                var pts: [SIMD2<Float>] = []
                for c in line where c.count == 2 {
                    let l = projection.local(longitude: c[1], latitude: c[0])
                    let p = SIMD2(Float(l.x), Float(l.y))
                    if let last = pts.last {
                        let d = simd_distance(last, p)
                        if d < 0.5 { continue }
                        // Long straights are split so the strip follows the ground.
                        let n = Int(d / 60)
                        if n > 0 { for k in 1...n { pts.append(last + (p - last) * (Float(k) / Float(n + 1))) } }
                    }
                    pts.append(p)
                }
                if pts.count >= 2 { roads.append(Road(cls: 2, flags: 8, name: 0xFFFF, points: pts)) }
            }
        }
        var roadVertices: [RoadVertex] = [], roadIndices: [UInt32] = []
        roadVertices.reserveCapacity(1_400_000); roadIndices.reserveCapacity(4_000_000)
        func roadLevel(_ cls: Int) -> Int { cls <= 3 ? 0 : cls == 4 ? 1 : cls == 5 ? 2 : 3 }
        g.roadRanges = grouped(roads, level: { roadLevel($0.cls) }, key: { $0.points[$0.points.count / 2] }) { road in
            let pts = road.points
            let base = UInt32(roadVertices.count)
            var low = SIMD3<Float>(pts[0], 0), high = SIMD3<Float>(pts[0], 0)
            for k in 0..<pts.count {
                let p = pts[k]
                low = simd_min(low, SIMD3(p, 0)); high = simd_max(high, SIMD3(p, 0))
                let a = k > 0 ? simd_normalize(p - pts[k - 1]) : nil
                let b = k < pts.count - 1 ? simd_normalize(pts[k + 1] - p) : nil
                var miter: SIMD2<Float>
                if let a, let b {
                    let na = SIMD2(-a.y, a.x), nb = SIMD2(-b.y, b.x)
                    let sum = na + nb
                    if simd_length(sum) < 1e-3 { miter = na } else {
                        let m = simd_normalize(sum)
                        miter = m / max(simd_dot(m, na), 0.5)
                    }
                } else {
                    let d = a ?? b!
                    miter = SIMD2(-d.y, d.x)
                }
                let info = SIMD4<UInt8>(UInt8(road.cls), UInt8(road.flags), 0, 0)
                roadVertices.append(RoadVertex(position: p, miter: SIMD2<Float16>(Float16(miter.x), Float16(miter.y)), info: info))
                roadVertices.append(RoadVertex(position: p, miter: SIMD2<Float16>(Float16(-miter.x), Float16(-miter.y)), info: info))
            }
            for k in 0..<(pts.count - 1) {
                let i = base + UInt32(k * 2)
                roadIndices.append(i); roadIndices.append(i + 1); roadIndices.append(i + 2)
                roadIndices.append(i + 1); roadIndices.append(i + 3); roadIndices.append(i + 2)
            }
            let pad: Float = 30
            return ((pts.count - 1) * 6, low - SIMD3(pad, pad, 0), high + SIMD3(pad, pad, 0))
        }
        g.roadVertices = device.makeBuffer(bytes: roadVertices, length: max(roadVertices.count, 1) * MemoryLayout<RoadVertex>.stride)
        g.roadIndices = device.makeBuffer(bytes: roadIndices, length: max(roadIndices.count, 1) * 4)
        g.triangles += roadIndices.count / 3
        ZuriRoadSnap.install(roads.filter { $0.cls <= 5 && $0.flags & 2 == 0 && $0.flags & 8 == 0 }.map { NamedRoad(roadClass: $0.cls, name: $0.name, points: $0.points) })
        g.namedRoads = roads.filter { $0.name != 0xFFFF && $0.cls <= 5 }.map { NamedRoad(roadClass: $0.cls, name: $0.name, points: $0.points) }

        // Rectangular buildings: instanced boxes and hip-roof houses.
        struct House { var instance: HouseInstance; var hip: Bool; var level: Int }
        var houses: [House] = []
        for _ in 0..<r.u32() {
            let cx = Float(r.i16()) * 0.5, cy = Float(r.i16()) * 0.5
            let hl = Float(r.u16()) * 0.05, hw = Float(r.u16()) * 0.05
            let angle = Float(r.u16()) / 65535 * .pi
            let height = Float(r.u16()) * 0.1
            let hip = r.u8() == 1, hue = r.u8()
            let level = (hl * hw * 4 > 500 || height > 12) ? 0 : 1
            let info = UInt32(hue) | (hip ? 1 << 8 : 0)
            houses.append(House(instance: HouseInstance(centre: SIMD2(cx, cy), half: SIMD2(hl, hw), axis: SIMD2(cos(angle), sin(angle)),
                                                        height: height, info: info), hip: hip, level: level))
        }
        // Every footprint also goes to the collision index (walkers never enter a building).
        var footprints: [[SIMD2<Float>]] = []
        footprints.reserveCapacity(houses.count)
        for h in houses {
            let i = h.instance, ax = i.axis, ay = SIMD2<Float>(-ax.y, ax.x)
            let l = ax * i.half.x, w = ay * i.half.y
            footprints.append([i.centre - l - w, i.centre + l - w, i.centre + l + w, i.centre - l + w])
        }
        var instances: [HouseInstance] = []
        instances.reserveCapacity(houses.count)
        func emitHouse(_ h: House) -> (count: Int, low: SIMD3<Float>, high: SIMD3<Float>) {
            instances.append(h.instance)
            let reach = simd_length(h.instance.half)
            return (1, SIMD3(h.instance.centre - reach, 0), SIMD3(h.instance.centre + reach, h.instance.height))
        }
        let boxes = houses.filter { !$0.hip }, hips = houses.filter(\.hip)
        g.boxRanges = grouped(boxes, level: \.level, key: \.instance.centre, emit: emitHouse)
        let hipOffset = instances.count
        g.hipRanges = grouped(hips, level: \.level, key: \.instance.centre, emit: emitHouse).map { var x = $0; x.start += hipOffset; return x }
        g.houses = device.makeBuffer(bytes: instances, length: max(instances.count, 1) * MemoryLayout<HouseInstance>.stride)
        g.boxMesh = makeMesh(device: device, hip: false)
        g.hipMesh = makeMesh(device: device, hip: true)
        g.triangles += boxes.count * 10 + hips.count * 14

        // Every other building: footprint prisms with their roof triangulation.
        struct Block { var points: [SIMD2<Float>]; var triangles: [Int]; var height: Float; var hue: Int; var level: Int; var centre: SIMD2<Float> }
        var blocks: [Block] = []
        for _ in 0..<r.u32() {
            let height = Float(r.u16()) * 0.1, hue = r.u8(), n = r.u8(), t = r.u16()
            var pts: [SIMD2<Float>] = []
            for _ in 0..<n { pts.append(SIMD2(Float(r.i16()) * 0.5, Float(r.i16()) * 0.5)) }
            var tris: [Int] = []
            for _ in 0..<(t * 3) { tris.append(r.u8()) }
            guard n >= 3 else { continue }
            let low = pts.reduce(pts[0]) { simd_min($0, $1) }, high = pts.reduce(pts[0]) { simd_max($0, $1) }
            let span = high - low
            let level = (span.x * span.y > 900 || height > 12) ? 0 : 1
            blocks.append(Block(points: pts, triangles: tris, height: height, hue: hue, level: level, centre: (low + high) / 2))
        }
        for b in blocks { footprints.append(b.points) }
        ZuriCollision.install(footprints)
        var blockVertices: [BlockVertex] = [], blockIndices: [UInt32] = []
        g.blockRanges = grouped(blocks, level: \.level, key: \.centre) { b in
            let base = UInt32(blockVertices.count)
            let n = b.points.count
            let tag = Float(b.hue)
            for p in b.points { blockVertices.append(BlockVertex(position: SIMD4(p.x, p.y, 0, tag), anchor: b.centre)) }
            for p in b.points { blockVertices.append(BlockVertex(position: SIMD4(p.x, p.y, b.height, tag), anchor: b.centre)) }
            let before = blockIndices.count
            for k in 0..<n {
                let a = base + UInt32(k), c = base + UInt32((k + 1) % n)
                let at = a + UInt32(n), ct = c + UInt32(n)
                blockIndices.append(a); blockIndices.append(c); blockIndices.append(ct)
                blockIndices.append(a); blockIndices.append(ct); blockIndices.append(at)
            }
            for k in b.triangles { blockIndices.append(base + UInt32(n) + UInt32(k)) }
            let low = b.points.reduce(b.points[0]) { simd_min($0, $1) }, high = b.points.reduce(b.points[0]) { simd_max($0, $1) }
            return (blockIndices.count - before, SIMD3(low, 0), SIMD3(high, b.height))
        }
        g.blockVertices = device.makeBuffer(bytes: blockVertices, length: max(blockVertices.count, 1) * MemoryLayout<BlockVertex>.stride)
        g.blockIndices = device.makeBuffer(bytes: blockIndices, length: max(blockIndices.count, 1) * 4)
        g.triangles += blockIndices.count / 3
        return g
    }

    /// Unit house: x, y in -1...1 (length, width), z kind (0 ground, 1 eave, 2 ridge).
    nonisolated private static func makeMesh(device: MTLDevice, hip: Bool) -> (vertices: MTLBuffer, indices: MTLBuffer, count: Int)? {
        var v: [SIMD4<Float>] = []
        let corners: [SIMD2<Float>] = [SIMD2(-1, -1), SIMD2(1, -1), SIMD2(1, 1), SIMD2(-1, 1)]
        for c in corners { v.append(SIMD4(c.x, c.y, 0, 0)) }
        for c in corners { v.append(SIMD4(c.x, c.y, 1, 0)) }
        var i: [UInt16] = []
        for k in 0..<4 {
            let a = UInt16(k), b = UInt16((k + 1) % 4)
            i.append(contentsOf: [a, b, b + 4, a, b + 4, a + 4])
        }
        if hip {
            v.append(SIMD4(-1, 0, 2, 0)); v.append(SIMD4(1, 0, 2, 0))
            // Long sides (trapezoids), then the two hipped ends.
            i.append(contentsOf: [4, 5, 9, 4, 9, 8, 6, 7, 8, 6, 8, 9, 5, 6, 9, 7, 4, 8])
        } else {
            i.append(contentsOf: [4, 5, 6, 4, 6, 7])
        }
        guard let vb = device.makeBuffer(bytes: v, length: v.count * MemoryLayout<SIMD4<Float>>.stride),
              let ib = device.makeBuffer(bytes: i, length: i.count * 2) else { return nil }
        return (vb, ib, i.count)
    }

    // MARK: Shaders

    public static let source = """
    #include <metal_stdlib>
    using namespace metal;

    struct CityUniforms {
        float4x4 transform;
        float4 eye;
        float4 params;
        float4 fades;
        float4 fades2;
        float4 rects[4];
        float4 sun;
        float4 ground;
        float4 centres[4];
        float4 reveals[4];
        float4 coast;
        float4 terrain;
        float4 relief;
        float4 marks[16];
        float4 h0;
        float4 h1;
        float4 h2;
    };

    \(ZuriLightingMood.msl)

    constant float3 SHADOW_TINT = float3(0.494, 0.490, 0.702);
    constant float3 DAY_HORIZON = float3(0.663, 0.796, 0.922) * 1.12;
    constant float3 NIGHT_HORIZON = float3(0.105, 0.180, 0.380);
    constant float3 NIGHT_TINT = float3(0.19, 0.22, 0.33);
    constant float3 WARM = float3(1.0, 0.74, 0.40);

    float hash(float2 p) { return fract(sin(dot(p, float2(127.1, 311.7))) * 43758.5453); }

    \(ZuriWaterShader.msl)

    \(ZuriStyle.msl)

    \(ZuriGroundHeights.msl)

    // The engine's one ground height at a local point (the baked tiles' terrain inside their area,
    // the elevation model elsewhere, times this frame's exaggeration): the overview stands on the
    // same ground as the tiles and the globe's Dar patch, so nothing steps where they meet.
    float groundAt(float2 p, constant CityUniforms &u, texture2d<float> g, texture2d<float> dem) {
        return zuriGroundMetres(p, u.ground, u.terrain, u.relief.xy, g, dem);
    }

    // The baked tiles' arrival reveal (`bakedReveal` in the tile shader, same shape and noise), so the
    // city gives way exactly where a tile has fully arrived and comes back as it leaves.
    float cityHash(float2 p) {
        float h = sin(p.x * 127.1 + p.y * 311.7) * 43758.5453;
        return h - floor(h);
    }
    float cityNoise(float2 p) {
        float2 i = floor(p), f = p - i;
        float2 w = f * f * (3.0 - 2.0 * f);
        float a = cityHash(i), b = cityHash(i + float2(1, 0));
        float c = cityHash(i + float2(0, 1)), d = cityHash(i + float2(1, 1));
        return mix(mix(a, b, w.x), mix(c, d, w.x), w.y);
    }
    float cityReveal(float2 q, float4 r) {
        if (r.z < 0.5) return 1.0;
        float d = length(q);
        float2 dir = d > 1e-3 ? q / d : float2(1.0, 0.0);
        float a = atan2(dir.y, dir.x);
        float uneven = sin(a * 3.0 + 1.3) * 0.45 + sin(a * 5.0 - 0.7) * 0.25
                     + (cityNoise(dir * 1.7 + float2(7.3, 2.1)) - 0.5) * 0.8;
        float edge = r.x + r.y * 0.3 * uneven;
        float t = saturate((d - (edge - r.y)) / (2.0 * r.y));
        return 1.0 - t * t * (3.0 - 2.0 * t);
    }

    // How fully a baked tile covers `p` (0 = not at all, 1 = fully arrived). For a building, only the
    // tile's focus chunks count: elsewhere the tile draws no shells and the city's boxes stand in.
    float tileCover(float2 p, bool building, constant CityUniforms &u) {
        int n = int(u.fades2.w + 0.5);
        for (int k = 0; k < 4; k++) {
            if (k >= n) break;
            float4 r = u.rects[k];
            if (p.x > r.x && p.y > r.y && p.x < r.z && p.y < r.w) {
                if (building) {
                    int2 cell = clamp(int2(floor((p - r.xy) / (r.zw - r.xy) * 4.0)), int2(0), int2(3));
                    uint mask = uint(u.centres[k].z + 0.5);
                    if ((mask & (1u << uint(cell.y * 4 + cell.x))) == 0u) return 0.0;
                }
                return cityReveal(p - u.centres[k].xy, u.reveals[k]);
            }
        }
        return 0.0;
    }

    // Under a landmark that is drawing its own model right now (count in relief.w).
    bool underLandmark(float2 p, constant CityUniforms &u) {
        int n = int(u.relief.w + 0.5);
        for (int k = 0; k < 16; k++) {
            if (k >= n) break;
            float4 r = u.marks[k];
            if (p.x > r.x && p.y > r.y && p.x < r.z && p.y < r.w) return true;
        }
        return false;
    }

    float3 hazed(float3 c, float3 p, constant CityUniforms &u) {
        if (u.h1.w > 0.5) return zuriCineHaze(c, p - u.eye.xyz, u.eye.w, u.h0, u.h1, u.h2);
        float d = length(p - u.eye.xyz);
        float h = smoothstep(u.eye.w * 2.5, u.eye.w * 20.0, d);
        return mix(c, u.params.z > 0.5 ? NIGHT_HORIZON : DAY_HORIZON, h);
    }

    // ---------- Ground cover ----------

    struct AreaV { float2 position; uint kind; };
    struct AreaOut { float4 position [[position]]; float3 world; uint kind [[flat]]; };

    vertex AreaOut zuriAreaVertex(uint vid [[vertex_id]], const device AreaV *v [[buffer(0)]], constant CityUniforms &u [[buffer(1)]],
                                  texture2d<float> ground [[texture(0)]], texture2d<float> dem [[texture(1)]]) {
        AreaOut o;
        o.world = float3(v[vid].position, groundAt(v[vid].position, u, ground, dem));
        o.position = u.transform * float4(o.world, 1.0);
        o.kind = v[vid].kind;
        return o;
    }

    // The stylized map reads as a few calm classes, not OpenStreetMap's dozen land colours: one green
    // for every open green (farmland, grass, park, cemetery, golf, pitch), one deep green for forest,
    // scrub and wetland, one sand, and everything paved or built (industrial, grounds, airfield) is not
    // drawn at all (class 0), so the city's one ground under it shows through without an edge.
    uint areaClass(uint k) {
        switch (k) {
            case 1: case 5: case 6: case 7: case 8: case 12: return 1u;   // green
            case 4: case 9: case 10: return 2u;                           // deep green
            case 11: return 3u;                                           // sand
            default: return 0u;                                           // built / paved
        }
    }

    float3 areaColour(uint cls) {
        switch (cls) {
            case 1: return float3(0.553, 0.706, 0.235);   // green #8DB43C (the baked tiles' grass)
            case 2: return float3(0.396, 0.541, 0.216);   // deep green #658A37 (forest / scrub average)
            case 3: return float3(0.918, 0.859, 0.706);   // sand #EADBB4
            default: return float3(0.804, 0.733, 0.596);  // unused (built classes are not drawn)
        }
    }

    fragment float4 zuriAreaFragment(AreaOut in [[stage_in]], constant CityUniforms &u [[buffer(0)]],
                                     texture2d<float> coastMap [[texture(0)]], texture2d<float> dem [[texture(1)]],
                                     constant ZuriStyle &style [[buffer(2)]]) {
        float2 p = in.world.xy;
        float mpp = zwPixelMetres(p);
        // The same Fenn relief light as the globe ground under it, sampled before any branch or
        // discard so its mip level comes from clean derivatives.
        constexpr sampler rs(filter::linear, mip_filter::linear, address::clamp_to_edge);
        float2 duv = saturate(float2(p.x * u.coast.x + u.coast.y, p.y * u.coast.z + u.coast.w));
        ZuriRelief R = zuriRelief(dem, rs, duv, mpp, 10000.0, 0.0, style);
        if (tileCover(in.world.xy, false, u) >= 0.99) discard_fragment();
        bool night = u.params.z > 0.5;
        float3 c;
        if (in.kind == 0u || in.kind >= 16u) {
            // Water: the engine's one still sea (the baked tiles' skill ocean), its depth read from the
            // Dar coast field, the same as the globe's and the tiles' edges.
            constexpr sampler cs(filter::linear, address::clamp_to_edge);
            float2 cuv = float2(p.x * u.coast.x + u.coast.y, p.y * u.coast.z + u.coast.w);
            float depth = max(0.5 - coastMap.sample(cs, cuv, level(0.0)).r, 0.0) * 4176.0;
            if (u.coast.x == 0.0) depth = 12.0;
            c = zuriOcean(depth, p, normalize(u.eye.xyz - in.world), mpp, night, u.sun.xyz, u.relief.z);
        } else {
            uint cls = areaClass(in.kind);
            if (cls == 0u) discard_fragment();
            c = areaColour(cls);
            if (u.params.w > 1.5 && cls == 3u) c = float3(0.80);
            // Flat tints: only a faint, large mottle on the greens once a block of it fills real screen
            // space up close (none zoomed out, where it read as noise).
            float m1 = (zwNoise(p / 60.0) - 0.5) * smoothstep(6.0, 16.0, 60.0 / mpp);
            c *= 1.0 + m1 * (cls == 1u || cls == 2u ? 0.08 : 0.0);
            if (night) c *= NIGHT_TINT * 1.25;
            c *= R.light;
        }
        return float4(hazed(c, in.world, u), u.fades.x);
    }

    // ---------- Roads ----------

    struct RoadV { float2 position; half2 miter; uchar4 info; };
    struct RoadOut { float4 position [[position]]; float3 world; float side; uint cls [[flat]]; uint flags [[flat]]; };

    constant float ROAD_METRES[7] = { 14.0, 13.0, 11.0, 9.0, 7.5, 6.0, 4.5 };   // the baker's ROAD_W, so the handoff doesn't jump
    constant float ROAD_POINTS[7] = { 3.4, 3.0, 2.6, 2.2, 1.8, 1.2, 0.9 };

    vertex RoadOut zuriRoadVertex(uint vid [[vertex_id]], const device RoadV *v [[buffer(0)]], constant CityUniforms &u [[buffer(1)]],
                                  constant float4 &pass [[buffer(2)]], texture2d<float> ground [[texture(0)]],
                                  texture2d<float> dem [[texture(1)]]) {
        RoadV r = v[vid];
        uint cls = min(uint(r.info.x), 6u);
        float scale = cls <= 3 ? u.fades.y : (cls == 4 ? u.fades.z : (cls == 5 ? u.fades.w : u.fades2.x));
        float3 p = float3(r.position, 0.0);
        // Pixel-steady minimum width: metres per point grows with distance from the eye.
        float mpp = u.params.x * max(length(p - u.eye.xyz) / max(u.eye.w, 1.0), 0.3);
        float halfWidth = 0.5 * max(ROAD_METRES[cls], ROAD_POINTS[cls] * mpp) * scale;
        if (pass.x < 0.5) halfWidth += (0.9 * mpp + 0.12 * halfWidth) * scale;
        float2 m = float2(r.miter);
        RoadOut o;
        o.world = p + float3(m * halfWidth, 0.0);
        o.world.z = groundAt(o.world.xy, u, ground, dem) + 0.15;
        o.position = u.transform * float4(o.world, 1.0);
        o.side = (vid & 1u) == 0u ? 1.0 : -1.0;
        o.cls = cls;
        o.flags = uint(r.info.y);
        return o;
    }

    fragment float4 zuriRoadFragment(RoadOut in [[stage_in]], constant CityUniforms &u [[buffer(0)]], constant float4 &pass [[buffer(1)]]) {
        if (tileCover(in.world.xy, false, u) >= 0.99) discard_fragment();
        bool night = u.params.z > 0.5;
        bool unpaved = (in.flags & 1u) != 0u;
        float3 c;
        if (pass.x < 0.5) {
            c = night ? float3(0.50, 0.40, 0.33) : float3(0.894, 0.875, 0.839);   // warm edge / #E4DFD6 casing
            if (night) c = mix(c, WARM * 0.7, in.cls <= 3 ? 0.5 : 0.15);
        } else {
            float t = float(in.cls) / 6.0;
            c = night ? float3(0.227, 0.247, 0.361) : float3(0.643, 0.624, 0.659);   // the areas' one asphalt
            (void)t;
            if (unpaved) c = night ? float3(0.26, 0.25, 0.30) : float3(0.847, 0.765, 0.627);
            // The railway: a pale concrete deck with a darker track bed down the middle.
            if ((in.flags & 8u) != 0u) {
                float bed = 1.0 - smoothstep(0.45, 0.6, abs(in.side));
                c = night ? mix(float3(0.33, 0.34, 0.42), float3(0.20, 0.21, 0.28), bed)
                          : mix(float3(0.855, 0.839, 0.804), float3(0.541, 0.529, 0.502), bed);
            }
            // Major roads glow softly at night along their centre.
            if (night && in.cls <= 3 && (in.flags & 8u) == 0u) c += WARM * 0.12 * (1.0 - abs(in.side));
        }
        return float4(hazed(c, in.world, u), 1.0);
    }

    // ---------- Buildings ----------

    struct HouseI { float2 centre; float2 extent; float2 axis; float height; uint info; };
    // `local` is the position relative to the building's own centre: the face normal and the window
    // grid come from its screen derivatives, which are exact on small numbers but noisy on world
    // coordinates thousands of metres from the origin (that noise drew speckles on big walls).
    struct BuildingOut { float4 position [[position]]; float3 world; float3 local; float rel; uint hue [[flat]]; uint hip [[flat]]; };

    constant float3 WALLS[5] = { float3(0.498, 0.639, 0.839), float3(0.902, 0.769, 0.561), float3(0.945, 0.902, 0.847),
                                 float3(0.851, 0.663, 0.627), float3(0.725, 0.780, 0.659) };
    constant float3 HIP_ROOFS[3] = { float3(0.941, 0.561, 0.471), float3(0.557, 0.643, 0.839), float3(0.659, 0.635, 0.706) };
    constant float3 FLAT_ROOF = float3(0.812, 0.784, 0.800);

    BuildingOut hidden() { BuildingOut o; o.position = float4(0.0, 0.0, 2.0, 1.0); o.world = float3(0.0); o.local = float3(0.0); o.rel = 0.0; o.hue = 0; o.hip = 0; return o; }

    vertex BuildingOut zuriHouseVertex(uint vid [[vertex_id]], uint iid [[instance_id]], const device float4 *mesh [[buffer(0)]],
                                       constant CityUniforms &u [[buffer(1)]], const device HouseI *houses [[buffer(2)]],
                                       texture2d<float> ground [[texture(0)]], texture2d<float> dem [[texture(1)]]) {
        HouseI h = houses[iid];
        // Pixel-size LOD: a house smaller than about two pixels on screen is dropped whole (the
        // ground and the neighbours carry the colour); sub-pixel triangles cost the most per pixel.
        float span = max(max(h.extent.x, h.extent.y) * 2.0, h.height);
        float eyeDist = length(u.eye.xyz - float3(h.centre, 0.0));
        float metresPerPoint = u.params.x * eyeDist / max(u.eye.w, 1.0);
        if (span < metresPerPoint * 0.7) return hidden();
        if (tileCover(h.centre, true, u) >= 0.99 || underLandmark(h.centre, u)) return hidden();
        float big = (h.extent.x * h.extent.y * 4.0 > 500.0 || h.height > 12.0) ? 1.0 : 0.0;
        float rise = big > 0.5 ? u.fades2.y : u.fades2.z;
        // Building horizon: sink flat over the last 30% of the cut-off distance, gone past it.
        float cap = big > 0.5 ? u.sun.w : u.sun.w * 0.6;
        if (eyeDist > cap) return hidden();
        rise *= 1.0 - smoothstep(cap * 0.7, cap, eyeDist);
        float4 m = mesh[vid];
        bool hip = (h.info & 256u) != 0u;
        float roof = hip ? min(h.extent.y * 0.9, 2.6) : 0.0;
        float2 q;
        float z;
        if (m.z > 1.5) { q = float2(m.x * max(h.extent.x - h.extent.y, 0.0), 0.0); z = h.height; }
        else { q = m.xy * h.extent; z = m.z > 0.5 ? h.height - roof : 0.0; }
        float2 axis = h.axis;
        float2 p = h.centre + float2(q.x * axis.x - q.y * axis.y, q.x * axis.y + q.y * axis.x);
        BuildingOut o;
        o.rel = max(z * rise, 0.05 * rise);
        // Rigid on its own spot of ground (sampled once at the centre).
        o.world = float3(p, groundAt(h.centre, u, ground, dem) + o.rel);
        o.local = float3(p - h.centre, o.rel);
        o.position = u.transform * float4(o.world, 1.0);
        o.hue = h.info & 255u;
        o.hip = hip ? 1u : 0u;
        return o;
    }

    struct BlockV { float4 position; float2 anchor; float2 pad; };

    vertex BuildingOut zuriBlockVertex(uint vid [[vertex_id]], const device BlockV *v [[buffer(0)]], constant CityUniforms &u [[buffer(1)]],
                                       texture2d<float> ground [[texture(0)]], texture2d<float> dem [[texture(1)]]) {
        BlockV b = v[vid];
        if (tileCover(b.anchor, true, u) >= 0.99 || underLandmark(b.anchor, u)) return hidden();
        float eyeDist = length(u.eye.xyz - float3(b.anchor, 0.0));
        if (eyeDist > u.sun.w) return hidden();
        BuildingOut o;
        o.rel = b.position.z * u.fades2.y * (1.0 - smoothstep(u.sun.w * 0.7, u.sun.w, eyeDist));
        o.world = float3(b.position.xy, groundAt(b.anchor, u, ground, dem) + o.rel);
        o.local = float3(b.position.xy - b.anchor, o.rel);
        o.position = u.transform * float4(o.world, 1.0);
        o.hue = uint(b.position.w);
        o.hip = 0u;
        return o;
    }

    fragment float4 zuriBuildingFragment(BuildingOut in [[stage_in]], constant CityUniforms &u [[buffer(0)]]) {
        bool night = u.params.z > 0.5;
        float3 n = normalize(cross(dfdx(in.local), dfdy(in.local)));
        if (dot(n, u.eye.xyz - in.world) < 0.0) n = -n;
        bool roof = n.z > 0.45;
        float3 albedo = roof ? (in.hip == 1u ? HIP_ROOFS[in.hue % 3u] : FLAT_ROOF) : WALLS[in.hue % 5u];
        bool plain = u.params.w > 0.5 && !night;
        if (u.params.w > 1.5) albedo = float3(0.84);
        // Clay light: wrapped sun, purple-blue shadows, a little ground occlusion at the foot of walls.
        // Plain white mode uses dull, soft neutral Apple Maps 3D shading instead.
        float wrap = saturate((dot(n, u.sun.xyz) + 0.45) / 1.45);
        float3 shadowTint = plain ? float3(0.86, 0.87, 0.89) : SHADOW_TINT;
        float3 tint = mix(shadowTint, float3(1.0), smoothstep(0.0, 0.85, wrap));
        float3 c = albedo * tint * (plain ? (0.90 + 0.14 * wrap) : (0.86 + 0.22 * wrap));
        if (!roof) {
            float3 footTint = plain ? float3(0.91, 0.91, 0.92) : float3(0.80, 0.79, 0.90);
            c *= mix(footTint, float3(1.0), smoothstep(0.0, 3.0, in.rel));
        }
        if (night) {
            // Uniform branch: derivatives inside stay valid across the 2x2 quad, and daytime skips the window grid.
            float2 axis = normalize(float2(-n.y, n.x) + float2(1e-5, 0.0));
            float2 g = float2(dot(in.local.xy, axis) / 3.4, in.rel / 3.2);
            float2 w = min(fwidth(g), float2(1.0));
            c = albedo * NIGHT_TINT * (0.8 + 0.4 * wrap);
            if (!roof && in.rel > 1.2) {
                // Square lit windows, anti-aliased: the box edges are blurred by one pixel's worth
                // of the grid, and where a window is smaller than a few pixels (or the face normal
                // changes inside a pixel quad at an edge) the grid fades to its average glow, so
                // distant walls never glitter.
                float2 cell = floor(g);
                float2 f = g - cell;
                float2 inside = smoothstep(float2(0.25, 0.3) - w, float2(0.25, 0.3) + w, f)
                              * (1.0 - smoothstep(float2(0.75, 0.8) - w, float2(0.75, 0.8) + w, f));
                float lit = step(0.58, hash(cell + float2(float(in.hue), 0.0)));
                float detail = 1.0 - smoothstep(0.12, 0.35, max(w.x, w.y));
                float glow = mix(0.25 * 0.42, inside.x * inside.y * lit, detail);
                c += WARM * glow * 0.85;
            }
        }
        return float4(hazed(c, in.world, u), 1.0);
    }
    """
}
