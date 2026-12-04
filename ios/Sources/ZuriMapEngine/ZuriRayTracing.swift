import CoreLocation
import Foundation
import Metal
import simd

/// Ray-traced tier (A17 Pro and later, hardware ray tracing): sun shadows and ambient occlusion
/// traced against the real geometry of the areas on screen, instead of only the shadow map and the
/// screen-space samples. Older GPUs keep the raster path unchanged.
///
/// - One primitive acceleration structure per shown area, built straight from the area's own GPU
///   vertex and index buffers (positions are packed `short3` centimetres: the structure reads them as
///   normalised shorts and scales them back with a geometry transform), so nothing is copied or baked.
/// - One instance structure of the ready areas, placed in the lighting anchor's local metres.
/// - Builds run in their own command buffer, one area per frame, and are used from the next frame
///   once finished, so a new area never stalls a frame waiting for its build.
/// - A compute pass per frame traces, at the G-buffer resolution, one sun ray (inside the sun's
///   disk, so penumbrae soften as frames accumulate) and two ambient occlusion rays per pixel. The
///   resolve takes the darker of these and its raster estimate (trees and street pieces stay in the
///   shadow map and screen-space AO) and accumulates over frames as before.
public nonisolated final class ZuriRayTracing: @unchecked Sendable {
    public struct Tile {
        public let key: String
        public let vertices: MTLBuffer
        public let indices: MTLBuffer
        /// Byte offset of the building shells in the index buffer (the ground comes first).
        public let indexOffset: Int
        public let triangles: Int
        public let positionUnit: Float
        public let origin: CLLocationCoordinate2D
        public init(key: String, vertices: MTLBuffer, indices: MTLBuffer, indexOffset: Int, triangles: Int, positionUnit: Float, origin: CLLocationCoordinate2D) { self.key = key; self.vertices = vertices; self.indices = indices; self.indexOffset = indexOffset; self.triangles = triangles; self.positionUnit = positionUnit; self.origin = origin }
    }

    public static func isSupported(_ device: MTLDevice) -> Bool {
        device.supportsRaytracing && device.supportsFamily(.apple9)
    }

    /// This phone's GPU can run the ray-traced tier.
    public static let supported: Bool = MTLCreateSystemDefaultDevice().map(isSupported) ?? false

    /// Called (main actor) when a build finished, so the map draws again with it.
    public var onReady: (@MainActor @Sendable () -> Void)?

    private struct AnchorKey: Equatable {
        let lat: Int64
        let lon: Int64
        init(_ c: CLLocationCoordinate2D) {
            lat = Int64((c.latitude * 1_000_000).rounded())
            lon = Int64((c.longitude * 1_000_000).rounded())
        }
    }

    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private let pipeline: MTLComputePipelineState
    private let lock = NSLock()
    /// Finished area structures, by area key.
    private var ready: [String: MTLAccelerationStructure] = [:]
    private var building: Set<String> = []
    /// The instance structure in use, the area keys in it and the anchor it was placed around.
    private var scene: (structure: MTLAccelerationStructure, keys: [String], anchor: AnchorKey)?
    private var sceneBuilding: AnchorKey?
    private var output: MTLTexture?
    private let computePassDescriptor = MTLComputePassDescriptor()

    public init?(device: MTLDevice) {
        guard Self.isSupported(device), let queue = ZuriGPU.sharedQueue(for: device) else { return nil }
        do {
            let library = try ZuriShaderCache.library(device, source: Self.source)
            guard let function = library.makeFunction(name: "zuriRayLight") else { return nil }
            pipeline = try device.makeComputePipelineState(function: function)
        } catch {
            print("[RayTracing] disabled: \(error.localizedDescription)")
            return nil
        }
        self.device = device
        self.queue = queue
    }

    /// Releases every structure (map hidden, memory warning).
    public func purge() {
        lock.lock(); ready = [:]; scene = nil; lock.unlock()
    }

    /// Keeps the structures of `tiles` (builds one missing area per call) and, when everything for
    /// this anchor is ready, traces the frame. Returns the ray-traced light texture (r sun visibility,
    /// g ambient occlusion) at the G-buffer size, or nil while nothing is ready for this view.
    public func encode(_ commandBuffer: MTLCommandBuffer, tiles: [Tile], anchor: CLLocationCoordinate2D, eye: SIMD3<Float>,
                sun: SIMD3<Float>, frameIndex: Int, moving: Bool, gPos: MTLTexture, gNormal: MTLTexture) -> MTLTexture? {
        // An area being swapped can briefly appear twice: keep its first copy.
        var wanted = Set<String>(minimumCapacity: tiles.count)
        var uniqueTiles: [Tile] = []
        uniqueTiles.reserveCapacity(tiles.count)
        for tile in tiles where wanted.insert(tile.key).inserted {
            uniqueTiles.append(tile)
        }
        let anchorKey = AnchorKey(anchor)
        lock.lock()
        // Areas that left the view free their memory at once.
        for key in ready.keys where !wanted.contains(key) { ready[key] = nil }
        let missing = uniqueTiles.first { ready[$0.key] == nil && !building.contains($0.key) }
        var readyKeys: [String] = []
        readyKeys.reserveCapacity(uniqueTiles.count)
        for tile in uniqueTiles where ready[tile.key] != nil { readyKeys.append(tile.key) }
        let current = scene
        let sceneBusy = sceneBuilding != nil
        lock.unlock()

        if let missing { buildArea(missing) }
        // A new instance structure when the ready set or the anchor changed.
        if !readyKeys.isEmpty, !sceneBusy, current?.keys != readyKeys || current?.anchor != anchorKey {
            let readySet = Set(readyKeys)
            buildScene(tiles: uniqueTiles.filter { readySet.contains($0.key) }, anchor: anchor, anchorKey: anchorKey)
        }
        guard let current, current.anchor == anchorKey else { return nil }

        let width = gPos.width, height = gPos.height
        if output?.width != width || output?.height != height {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rg16Float, width: width, height: height, mipmapped: false)
            d.usage = [.shaderRead, .shaderWrite]
            d.storageMode = .private
            output = device.makeTexture(descriptor: d)
        }
        let cpd = computePassDescriptor
        ZuriPassTimer.time(cpd, "raytrace")
        guard let output, let encoder = commandBuffer.makeComputeCommandEncoder(descriptor: cpd) else { return nil }
        encoder.label = "Zuri ray-traced light"
        var u = Uniforms(eye: SIMD4(eye, 0), sun: SIMD4(simd_normalize(sun), 0),
                         params: SIMD4(Float(frameIndex % 64), 0.0047 * 3, moving ? 0 : 2, 0))
        encoder.setComputePipelineState(pipeline)
        encoder.setBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 0)
        encoder.setAccelerationStructure(current.structure, bufferIndex: 1)
        lock.lock()
        let areas = current.keys.compactMap { ready[$0] }
        lock.unlock()
        // Areas are referenced through the instance structure: they must be made resident by hand.
        for area in areas { encoder.useResource(area, usage: .read) }
        encoder.setTexture(gPos, index: 0)
        encoder.setTexture(gNormal, index: 1)
        encoder.setTexture(output, index: 2)
        let w = pipeline.threadExecutionWidth
        let h = max(1, pipeline.maxTotalThreadsPerThreadgroup / w)
        encoder.dispatchThreads(MTLSize(width: width, height: height, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: w, height: h, depth: 1))
        encoder.endEncoding()
        return areas.count == current.keys.count ? output : nil
    }

    // MARK: Builds

    private func buildArea(_ tile: Tile) {
        guard tile.triangles > 0 else { return }
        let geometry = MTLAccelerationStructureTriangleGeometryDescriptor()
        geometry.vertexBuffer = tile.vertices
        geometry.vertexStride = DioramaBakedTile.vertexStride
        geometry.vertexFormat = .short3Normalized
        geometry.indexBuffer = tile.indices
        geometry.indexBufferOffset = tile.indexOffset
        geometry.indexType = .uint32
        geometry.triangleCount = tile.triangles
        geometry.opaque = true
        // Normalised shorts (s / 32767) back to metres.
        let scale = 32767 * tile.positionUnit
        var transform = MTLPackedFloat4x3(columns: (
            MTLPackedFloat3Make(scale, 0, 0), MTLPackedFloat3Make(0, scale, 0),
            MTLPackedFloat3Make(0, 0, scale), MTLPackedFloat3Make(0, 0, 0)))
        guard let transformBuffer = device.makeBuffer(bytes: &transform, length: MemoryLayout<MTLPackedFloat4x3>.stride,
                                                      options: .storageModeShared) else { return }
        geometry.transformationMatrixBuffer = transformBuffer
        let descriptor = MTLPrimitiveAccelerationStructureDescriptor()
        descriptor.geometryDescriptors = [geometry]
        if #available(iOS 26, *) { descriptor.usage = .minimizeMemory }
        let key = tile.key
        lock.lock(); building.insert(key); lock.unlock()
        build(descriptor, label: "area \(key)") { [weak self] structure in
            guard let self else { return }
            self.lock.lock()
            self.building.remove(key)
            if let structure { self.ready[key] = structure }
            self.lock.unlock()
            if let structure { print("[RayTracing] area \(key): \(tile.triangles) triangles, \(structure.size / 1024) KB") }
        }
    }

    private func buildScene(tiles: [Tile], anchor: CLLocationCoordinate2D, anchorKey: AnchorKey) {
        lock.lock()
        let structures = tiles.compactMap { ready[$0.key] }
        lock.unlock()
        guard structures.count == tiles.count, !structures.isEmpty else { return }
        let projection = DioramaProjection(origin: anchor)
        var instances: [MTLAccelerationStructureInstanceDescriptor] = []
        for (index, tile) in tiles.enumerated() {
            let l = projection.local(longitude: tile.origin.longitude, latitude: tile.origin.latitude)
            var d = MTLAccelerationStructureInstanceDescriptor()
            d.transformationMatrix = MTLPackedFloat4x3(columns: (
                MTLPackedFloat3Make(1, 0, 0), MTLPackedFloat3Make(0, 1, 0), MTLPackedFloat3Make(0, 0, 1),
                MTLPackedFloat3Make(Float(l.x), Float(l.y), 0)))
            d.options = .opaque
            d.mask = 0xFF
            d.intersectionFunctionTableOffset = 0
            d.accelerationStructureIndex = UInt32(index)
            instances.append(d)
        }
        guard let buffer = device.makeBuffer(bytes: instances,
                                             length: instances.count * MemoryLayout<MTLAccelerationStructureInstanceDescriptor>.stride,
                                             options: .storageModeShared) else { return }
        let descriptor = MTLInstanceAccelerationStructureDescriptor()
        descriptor.instancedAccelerationStructures = structures
        descriptor.instanceCount = instances.count
        descriptor.instanceDescriptorBuffer = buffer
        descriptor.instanceDescriptorType = .default
        let keys = tiles.map(\.key)
        lock.lock(); sceneBuilding = anchorKey; lock.unlock()
        build(descriptor, label: "scene") { [weak self] structure in
            guard let self else { return }
            self.lock.lock()
            self.sceneBuilding = nil
            if let structure { self.scene = (structure, keys, anchorKey) }
            self.lock.unlock()
        }
    }

    private func build(_ descriptor: MTLAccelerationStructureDescriptor, label: String,
                       done: @escaping (MTLAccelerationStructure?) -> Void) {
        let sizes = device.accelerationStructureSizes(descriptor: descriptor)
        guard let structure = device.makeAccelerationStructure(size: sizes.accelerationStructureSize),
              let scratch = device.makeBuffer(length: max(sizes.buildScratchBufferSize, 16), options: .storageModePrivate),
              let commandBuffer = queue.makeCommandBuffer(),
              let encoder = commandBuffer.makeAccelerationStructureCommandEncoder() else { done(nil); return }
        structure.label = "Zuri RT \(label)"
        commandBuffer.label = "Zuri RT build \(label)"
        encoder.build(accelerationStructure: structure, descriptor: descriptor, scratchBuffer: scratch, scratchBufferOffset: 0)
        encoder.endEncoding()
        commandBuffer.addCompletedHandler { [weak self] cb in
            _ = scratch
            let ok = cb.status == .completed
            if !ok { print("[RayTracing] \(label) build failed: \(cb.error?.localizedDescription ?? "unknown")") }
            done(ok ? structure : nil)
            Task { @MainActor [weak self] in self?.onReady?() }
        }
        commandBuffer.commit()
    }

    // MARK: Trace kernel

    private struct Uniforms {
        var eye: SIMD4<Float>
        var sun: SIMD4<Float>
        var params: SIMD4<Float>
    }

    private static let source = """
    #include <metal_stdlib>
    #include <metal_raytracing>
    using namespace metal;
    using namespace raytracing;

    struct RTU { float4 eye; float4 sun; float4 params; };   // params: x frame, y sun disk radius (tan), z AO rays

    static float rtIGN(float2 p) { return fract(52.9829189 * fract(dot(p, float2(0.06711056, 0.00583715)))); }

    kernel void zuriRayLight(uint2 gid [[thread_position_in_grid]],
                             constant RTU &u [[buffer(0)]],
                             instance_acceleration_structure scene [[buffer(1)]],
                             texture2d<float> gPos [[texture(0)]],
                             texture2d<float> gNormal [[texture(1)]],
                             texture2d<float, access::write> outT [[texture(2)]]) {
        if (gid.x >= outT.get_width() || gid.y >= outT.get_height()) return;
        float4 P = gPos.read(gid);
        if (P.w <= 0.0) { outT.write(float4(1.0, 1.0, 0.0, 0.0), gid); return; }
        float3 N = normalize(gNormal.read(gid).xyz * 2.0 - 1.0);
        // Eye-relative G-buffer position -> anchor metres, nudged off the surface.
        // The drawn shell is bevelled and jittered, the traced one is raw: lift well clear of it so
        // walls do not shadow themselves in stripes.
        float3 o = u.eye.xyz + P.xyz + N * max(0.25, P.w * 0.002);
        intersector<instancing, triangle_data> shadowRays;
        shadowRays.assume_geometry_type(geometry_type::triangle);
        shadowRays.force_opacity(forced_opacity::opaque);
        shadowRays.accept_any_intersection(true);
        float n0 = rtIGN(float2(gid) + u.params.x * 5.588238);
        float n1 = fract(n0 * 7.31 + 0.5698402910);

        // Sun: one ray inside the sun's disk (soft penumbrae as frames accumulate).
        float3 S = u.sun.xyz;
        float3 T = abs(S.z) < 0.95 ? normalize(cross(float3(0.0, 0.0, 1.0), S)) : float3(1.0, 0.0, 0.0);
        float3 B = cross(S, T);
        float r = sqrt(n0) * u.params.y, phi = 6.2831853 * n1;
        float cphi; float sphi = sincos(phi, cphi);
        float3 sd = normalize(S + (T * cphi + B * sphi) * r);
        float vis = 1.0;
        if (dot(N, sd) > 0.0 && S.z > 0.0) {
            ray rs(o, sd, 0.3, 3000.0);
            vis = shadowRays.intersect(rs, scene, 0xFF).type == intersection_type::none ? 1.0 : 0.0;
        }

        // Contact ambient occlusion: cosine-weighted rays a few metres long (corners, eaves, wall
        // feet), softened so it deepens the screen-space AO instead of blackening whole streets.
        // None while the camera moves.
        int rays = int(u.params.z);
        float ao = 1.0;
        if (rays > 0) {
            float3 Tn = abs(N.z) < 0.95 ? normalize(cross(float3(0.0, 0.0, 1.0), N)) : float3(1.0, 0.0, 0.0);
            float3 Bn = cross(N, Tn);
            float R = clamp(P.w * 0.004, 1.2, 3.0);
            intersector<instancing, triangle_data> aoRays;   // nearest hit (distance matters)
            aoRays.assume_geometry_type(geometry_type::triangle);
            aoRays.force_opacity(forced_opacity::opaque);
            float occluded = 0.0;
            for (int i = 0; i < rays; i++) {
                float2 h = fract(float2(n0, n1) + float2(0.7548776662, 0.5698402910) * float(i + 1));
                float rr = sqrt(h.x), ph = 6.2831853 * h.y;
                float cph; float sph = sincos(ph, cph);
                float3 d = Tn * (rr * cph) + Bn * (rr * sph) + N * sqrt(max(1.0 - h.x, 0.0));
                ray ra(o, d, 0.15, R);
                intersection_result<instancing, triangle_data> hit = aoRays.intersect(ra, scene, 0xFF);
                // Nearer hits occlude more.
                if (hit.type != intersection_type::none) occluded += 1.0 - hit.distance / R;
            }
            ao = 1.0 - 0.55 * occluded / float(rays);
        }
        outT.write(float4(vis, ao, 0.0, 0.0), gid);
    }
    """
}
