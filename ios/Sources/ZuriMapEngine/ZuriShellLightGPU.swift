import Foundation
import Metal
import Accelerate

/// The wall sun and sky of `ZuriShellLight` on the graphics chip. The CPU port took 3-5 s per area in
/// the unoptimised test build; here the height field, the owner field and every sun/sky march run
/// as Metal compute (compiled at runtime, so always optimised), and the CPU only welds the shells
/// into buildings with pointer loops and a system sort.
///
/// Same rules as the CPU version (0.5 m cells, the stretched ground-shadow sun with a widening
/// penumbra, 8 sky directions out to 30 m, cells of the point's own building ignored). It is not
/// byte-identical (ties between equally tall writers may pick another owner), which nothing checks.
public nonisolated final class ZuriShellLightGPU: @unchecked Sendable {
    public static let shared: ZuriShellLightGPU? = ZuriShellLightGPU()

    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private let rasterTriangles: MTLComputePipelineState
    private let rasterTrees: MTLComputePipelineState
    private let shellLight: MTLComputePipelineState
    private let instanceLight: MTLComputePipelineState

    private init?() {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            DioramaProfiler.shared.note("[Recipe] wall sun GPU unavailable: no Metal device; using the CPU")
            return nil
        }
        do {
            let library = try device.makeLibrary(source: Self.source, options: nil)
            func pipeline(_ name: String) throws -> MTLComputePipelineState {
                guard let function = library.makeFunction(name: name) else {
                    throw NSError(domain: "ZuriShellLightGPU", code: 1, userInfo: [NSLocalizedDescriptionKey: "missing \(name)"])
                }
                return try device.makeComputePipelineState(function: function)
            }
            rasterTriangles = try pipeline("zslRasterTriangles")
            rasterTrees = try pipeline("zslRasterTrees")
            shellLight = try pipeline("zslShellLight")
            instanceLight = try pipeline("zslInstanceLight")
        } catch {
            DioramaProfiler.shared.note("[Recipe] wall sun GPU failed to compile (\(error.localizedDescription)); using the CPU")
            return nil
        }
        self.device = device
        self.queue = queue
    }

    /// Must match `ZSLParams` in the shader: twelve 4-byte fields in this order.
    private struct Params {
        var originX: Float, originY: Float
        var n: UInt32, shellCount: UInt32, triangleCount: UInt32, treeCount: UInt32, instanceCount: UInt32
        var shellBase: UInt32, stepCount: UInt32
        var runLength: Float, runX: Float, runY: Float
    }

    /// Bakes sun and sky into the shell vertices `[shellBase, vertexCount)` and every instance.
    /// False when the GPU work could not run (the caller falls back to the CPU bake).
    public func bake(vertices: UnsafeMutableRawBufferPointer, indices: UnsafeRawBufferPointer,
              shellBase: Int, vertexCount: Int, groundIndexCount: Int, indexCount: Int,
              instances: inout Data, modules: [DioramaBakedTile.ModuleRange], halfX: Float, halfY: Float) -> Bool {
        let stride = DioramaBakedTile.vertexStride
        let count = vertexCount - shellBase
        guard count > 0 else { return true }
        guard let vertexBase = vertices.baseAddress, let indexBase = indices.baseAddress,
              vertices.count >= vertexCount * stride, indices.count >= indexCount * 4 else { return false }
        let triangleCount = (indexCount - groundIndexCount) / 3

        // Buildings: union-find over shared triangles and identical positions, all through raw pointers.
        let own = UnsafeMutablePointer<Int32>.allocate(capacity: count)
        defer { own.deallocate() }
        Self.weld(vertices: vertexBase + shellBase * stride, count: count,
                  indices: (indexBase + groundIndexCount * 4).assumingMemoryBound(to: UInt32.self),
                  triangleCount: triangleCount, shellBase: shellBase, into: own)

        // Trees and instance sample points, per module rather than per instance.
        let instanceStride = DioramaBakedTile.instanceStride
        let instanceCount = instances.count / instanceStride
        var trees = [SIMD4<Float>]()
        var treeIDs = [Int32]()
        var points = [SIMD4<Float>](repeating: .zero, count: max(instanceCount, 1))
        var facings = [SIMD4<Float>](repeating: SIMD4(0, 0, 1, 0), count: max(instanceCount, 1))
        instances.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            guard let base = raw.baseAddress else { return }
            let f = base.assumingMemoryBound(to: Float.self)
            let h = base.assumingMemoryBound(to: UInt16.self)
            points.withUnsafeMutableBufferPointer { pb in
            facings.withUnsafeMutableBufferPointer { fb in
                let pp = pb.baseAddress!, fp = fb.baseAddress!
                for m in modules {
                    let name = String(m.name.split(separator: "@").first ?? Substring(m.name))
                    let tree = ZuriShellLight.canopy[name]
                    let facade = name.hasPrefix("window") || name.hasPrefix("door") || name.hasPrefix("shop_shutter")
                        || name.hasPrefix("gate") || name.hasPrefix("sat_dish")
                    let lift: Float = (name.hasPrefix("tree") || name.hasPrefix("palm")) ? 3.0 : 0.8
                    var k = m.first
                    let end = min(m.first + m.count, instanceCount)
                    while k < end {
                        let x = f[k * 6], y = f[k * 6 + 1], z = f[k * 6 + 2], yaw = f[k * 6 + 3]
                        let scale = Float(Float16(bitPattern: h[k * 12 + 8]))
                        let me = Float(-(10 + k))
                        if facade {
                            let fx = sin(yaw), fy = -cos(yaw)
                            pp[k] = SIMD4(x + fx * 0.1, y + fy * 0.1, z + 0.7 * scale, me)
                            fp[k] = SIMD4(fx, fy, 0, 0)
                        } else {
                            pp[k] = SIMD4(x, y, z + lift * scale, me)
                        }
                        if let tree {
                            trees.append(SIMD4(x, y, tree.radius * 0.75 * scale, z + tree.height * 0.85 * scale))
                            treeIDs.append(Int32(-(10 + k)))
                        }
                        k += 1
                    }
                }
                // Instances outside every module still get a sample point (as the CPU bake did).
                var k = 0
                while k < instanceCount {
                    if pp[k].w == 0 { pp[k] = SIMD4(f[k * 6], f[k * 6 + 1], f[k * 6 + 2] + 0.8 * Float(Float16(bitPattern: h[k * 12 + 8])), Float(-(10 + k))) }
                    k += 1
                }
            }
            }
        }

        // GPU buffers.
        let margin: Float = 4
        let extent = max(halfX, halfY) + margin
        let n = Int((2 * extent / ZuriShellLight.cell).rounded(.up))
        let fieldBytes = n * n * 4
        let treeList: [SIMD4<Float>] = trees.isEmpty ? [SIMD4<Float>.zero] : trees
        let treeIDList: [Int32] = treeIDs.isEmpty ? [Int32(0)] : treeIDs
        guard let vertexBuffer = device.makeBuffer(bytes: vertexBase + shellBase * stride, length: count * stride, options: .storageModeShared),
              let indexBuffer = device.makeBuffer(bytes: indexBase + groundIndexCount * 4, length: max(triangleCount * 12, 16), options: .storageModeShared),
              let ownBuffer = device.makeBuffer(bytes: own, length: count * 4, options: .storageModeShared),
              let heightBuffer = device.makeBuffer(length: fieldBytes, options: .storageModePrivate),
              let ownerBuffer = device.makeBuffer(length: fieldBytes, options: .storageModePrivate),
              let topBuffer = device.makeBuffer(length: 16, options: .storageModePrivate),
              let treeBuffer = device.makeBuffer(bytes: treeList, length: treeList.count * 16, options: .storageModeShared),
              let treeIDBuffer = device.makeBuffer(bytes: treeIDList, length: treeIDList.count * 4, options: .storageModeShared),
              let pointBuffer = device.makeBuffer(bytes: points, length: points.count * 16, options: .storageModeShared),
              let facingBuffer = device.makeBuffer(bytes: facings, length: facings.count * 16, options: .storageModeShared),
              let outBuffer = device.makeBuffer(length: max(instanceCount, 1) * 2, options: .storageModeShared),
              let commands = queue.makeCommandBuffer(), let blit = commands.makeBlitCommandEncoder() else { return false }

        blit.fill(buffer: heightBuffer, range: 0..<fieldBytes, value: 0)      // 0 bits = empty (-2000 m)
        blit.fill(buffer: ownerBuffer, range: 0..<fieldBytes, value: 0xFF)    // -1 = nobody
        blit.fill(buffer: topBuffer, range: 0..<16, value: 0)
        blit.endEncoding()

        let steps = ZuriShellLight.steps
        let run = ZuriShellLight.runDirection
        var params = Params(originX: -extent, originY: -extent, n: UInt32(n), shellCount: UInt32(count),
                            triangleCount: UInt32(triangleCount), treeCount: UInt32(trees.count), instanceCount: UInt32(instanceCount),
                            shellBase: UInt32(shellBase), stepCount: UInt32(steps.count),
                            runLength: ZuriShellLight.runLength, runX: run.x, runY: run.y)
        guard let encoder = commands.makeComputeCommandEncoder() else { return false }   // serial: each dispatch sees the last
        for pass in [UInt32(0), UInt32(1)] {
            var p = pass
            if triangleCount > 0 {
                encoder.setComputePipelineState(rasterTriangles)
                encoder.setBuffer(vertexBuffer, offset: 0, index: 0)
                encoder.setBuffer(indexBuffer, offset: 0, index: 1)
                encoder.setBuffer(ownBuffer, offset: 0, index: 2)
                encoder.setBuffer(heightBuffer, offset: 0, index: 3)
                encoder.setBuffer(ownerBuffer, offset: 0, index: 4)
                encoder.setBytes(&params, length: MemoryLayout<Params>.stride, index: 5)
                encoder.setBytes(&p, length: 4, index: 6)
                encoder.setBuffer(topBuffer, offset: 0, index: 7)
                dispatch(encoder, rasterTriangles, triangleCount)
            }
            if !trees.isEmpty {
                encoder.setComputePipelineState(rasterTrees)
                encoder.setBuffer(treeBuffer, offset: 0, index: 0)
                encoder.setBuffer(treeIDBuffer, offset: 0, index: 1)
                encoder.setBuffer(heightBuffer, offset: 0, index: 3)
                encoder.setBuffer(ownerBuffer, offset: 0, index: 4)
                encoder.setBytes(&params, length: MemoryLayout<Params>.stride, index: 5)
                encoder.setBytes(&p, length: 4, index: 6)
                encoder.setBuffer(topBuffer, offset: 0, index: 7)
                dispatch(encoder, rasterTrees, trees.count)
            }
        }
        steps.withUnsafeBytes { (s: UnsafeRawBufferPointer) in
            encoder.setComputePipelineState(shellLight)
            encoder.setBuffer(vertexBuffer, offset: 0, index: 0)
            encoder.setBuffer(ownBuffer, offset: 0, index: 1)
            encoder.setBuffer(heightBuffer, offset: 0, index: 2)
            encoder.setBuffer(ownerBuffer, offset: 0, index: 3)
            encoder.setBytes(&params, length: MemoryLayout<Params>.stride, index: 4)
            encoder.setBytes(s.baseAddress!, length: s.count, index: 5)
            encoder.setBuffer(topBuffer, offset: 0, index: 6)
            dispatch(encoder, shellLight, count)
            if instanceCount > 0 {
                encoder.setComputePipelineState(instanceLight)
                encoder.setBuffer(pointBuffer, offset: 0, index: 0)
                encoder.setBuffer(facingBuffer, offset: 0, index: 1)
                encoder.setBuffer(heightBuffer, offset: 0, index: 2)
                encoder.setBuffer(ownerBuffer, offset: 0, index: 3)
                encoder.setBytes(&params, length: MemoryLayout<Params>.stride, index: 4)
                encoder.setBytes(s.baseAddress!, length: s.count, index: 5)
                encoder.setBuffer(topBuffer, offset: 0, index: 6)
                encoder.setBuffer(outBuffer, offset: 0, index: 7)
                dispatch(encoder, instanceLight, instanceCount)
            }
        }
        encoder.endEncoding()
        commands.commit()
        commands.waitUntilCompleted()
        guard commands.status == .completed else {
            DioramaProfiler.shared.note("[Recipe] wall sun GPU command failed: \(commands.error?.localizedDescription ?? "unknown")")
            return false
        }

        // Results back: the whole shell block (bytes 14 and 15 were written in place), then the instances.
        memcpy(vertexBase + shellBase * stride, vertexBuffer.contents(), count * stride)
        let out = outBuffer.contents().assumingMemoryBound(to: UInt8.self)
        instances.withUnsafeMutableBytes { (raw: UnsafeMutableRawBufferPointer) in
            guard let b = raw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
            var k = 0
            while k < instanceCount {
                let o = k * instanceStride
                // Codes 61/62 = building part / tilted wall assembly (pad holds its lean), not light.
                if b[o + 22] >> 2 < 61 || b[o + 22] >> 2 == 63 {
                    let sky = out[k * 2 + 1]
                    b[o + 23] = out[k * 2]
                    b[o + 22] = (b[o + 22] & 0b11) | ((sky >= 61 ? 63 : sky) << 2)
                }
                k += 1
            }
        }
        return true
    }

    private func dispatch(_ encoder: MTLComputeCommandEncoder, _ pipeline: MTLComputePipelineState, _ count: Int) {
        let width = min(pipeline.maxTotalThreadsPerThreadgroup, 256)
        encoder.dispatchThreads(MTLSize(width: count, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
    }

    /// Union-find of the shell vertices into buildings: identical positions (found by sorting their
    /// 48-bit position keys with vDSP) and triangle corners. Writes each vertex's root into `own`.
    private static func weld(vertices: UnsafeMutableRawPointer, count: Int, indices: UnsafePointer<UInt32>,
                             triangleCount: Int, shellBase: Int, into own: UnsafeMutablePointer<Int32>) {
        let parent = own
        var k = 0
        while k < count { parent[k] = Int32(k); k += 1 }

        @inline(__always) func find(_ start: Int32) -> Int32 {
            var a = start
            while parent[Int(a)] != a {
                let up = parent[Int(parent[Int(a)])]
                parent[Int(a)] = up
                a = up
            }
            return a
        }
        @inline(__always) func union(_ a: Int32, _ b: Int32) {
            let ra = find(a), rb = find(b)
            if ra < rb { parent[Int(rb)] = ra } else if rb < ra { parent[Int(ra)] = rb }
        }

        // Identical positions: sort the keys, then join neighbours with equal keys.
        let words = vertices.assumingMemoryBound(to: UInt16.self)   // 8 per vertex
        let keys = UnsafeMutablePointer<Double>.allocate(capacity: count)
        let order = UnsafeMutablePointer<vDSP_Length>.allocate(capacity: count)
        defer { keys.deallocate(); order.deallocate() }
        k = 0
        while k < count {
            let w = k * 8
            let key = UInt64(words[w]) | UInt64(words[w + 1]) << 16 | UInt64(words[w + 2]) << 32
            keys[k] = Double(key)   // 48 bits: exact in a Double
            order[k] = vDSP_Length(k)
            k += 1
        }
        vDSP_vsortiD(keys, order, nil, vDSP_Length(count), 1)
        k = 1
        while k < count {
            let a = Int(order[k - 1]), b = Int(order[k])
            if keys[a] == keys[b] { union(Int32(a), Int32(b)) }
            k += 1
        }

        // Triangle corners.
        var t = 0
        let base = Int64(shellBase), limit = Int64(count)
        while t < triangleCount {
            let a = Int64(indices[t * 3]) - base, b = Int64(indices[t * 3 + 1]) - base, c = Int64(indices[t * 3 + 2]) - base
            if a >= 0, b >= 0, c >= 0, a < limit, b < limit, c < limit {
                union(Int32(a), Int32(b)); union(Int32(a), Int32(c))
            }
            t += 1
        }
        k = 0
        while k < count { own[k] = find(Int32(k)); k += 1 }
    }

    private static let source = """
    #include <metal_stdlib>
    using namespace metal;

    struct ZSLParams {
        float originX; float originY;
        uint n; uint shellCount; uint triangleCount; uint treeCount; uint instanceCount;
        uint shellBase; uint stepCount;
        float runLength; float runX; float runY;
    };

    // The 16-byte map vertex: position in cm, octahedral normal, six other bytes, baked sun, baked sky.
    struct ZSLVertex {
        packed_short3 p;
        char2 nrm;
        uchar rest[6];
        uchar sun;
        uchar sky;
    };

    inline float3 zslPosition(ZSLVertex v) { return float3(short3(v.p)) * ((v.rest[5] & 128) ? 0.02 : 0.01); }

    constant float ZSL_SKY_D[8] = { 0.6, 1.2, 2.4, 4.5, 8.0, 14.0, 22.0, 30.0 };
    constant float2 ZSL_SKY_DIR[8] = {
        float2(1.0, 0.0), float2(0.70710678, 0.70710678), float2(0.0, 1.0), float2(-0.70710678, 0.70710678),
        float2(-1.0, 0.0), float2(-0.70710678, -0.70710678), float2(0.0, -1.0), float2(0.70710678, -0.70710678)
    };

    // Heights are stored as the bits of (z + 2000), positive, so unsigned max orders them like floats.
    inline void zslWrite(device atomic_uint* hb, device int* ob, uint n, int ix, int iy, float z, int id, uint pass) {
        if (ix < 0 || iy < 0 || ix >= int(n) || iy >= int(n)) { return; }
        uint k = uint(iy) * n + uint(ix);
        uint bits = as_type<uint>(max(z + 2000.0, 0.0));
        if (pass == 0) {
            atomic_fetch_max_explicit(&hb[k], bits, memory_order_relaxed);
        } else if (atomic_load_explicit(&hb[k], memory_order_relaxed) == bits) {
            ob[k] = id;
        }
    }

    inline void zslTop(device atomic_uint* top, float z, uint pass) {
        if (pass == 0) { atomic_fetch_max_explicit(top, as_type<uint>(max(z + 2000.0, 0.0)), memory_order_relaxed); }
    }

    kernel void zslRasterTriangles(device const ZSLVertex* v [[buffer(0)]],
                                   device const uint* idx [[buffer(1)]],
                                   device const int* own [[buffer(2)]],
                                   device atomic_uint* hb [[buffer(3)]],
                                   device int* ob [[buffer(4)]],
                                   constant ZSLParams& P [[buffer(5)]],
                                   constant uint& pass [[buffer(6)]],
                                   device atomic_uint* top [[buffer(7)]],
                                   uint t [[thread_position_in_grid]]) {
        if (t >= P.triangleCount) { return; }
        int a = int(idx[t * 3]) - int(P.shellBase);
        int b = int(idx[t * 3 + 1]) - int(P.shellBase);
        int c = int(idx[t * 3 + 2]) - int(P.shellBase);
        int cnt = int(P.shellCount);
        if (a < 0 || b < 0 || c < 0 || a >= cnt || b >= cnt || c >= cnt) { return; }
        if (a == 0 && b == 0 && c == 0) { return; }
        float3 p0 = zslPosition(v[a]);
        float3 p1 = zslPosition(v[b]);
        float3 p2 = zslPosition(v[c]);
        int id = own[a];
        int n = int(P.n);
        float area = (p1.x - p0.x) * (p2.y - p0.y) - (p2.x - p0.x) * (p1.y - p0.y);
        if (abs(area) > 0.02) {
            int x0 = int(floor((min3(p0.x, p1.x, p2.x) - P.originX) * 2.0));
            int x1 = int(floor((max3(p0.x, p1.x, p2.x) - P.originX) * 2.0));
            int y0 = int(floor((min3(p0.y, p1.y, p2.y) - P.originY) * 2.0));
            int y1 = int(floor((max3(p0.y, p1.y, p2.y) - P.originY) * 2.0));
            if (x1 < 0 || y1 < 0 || x0 >= n || y0 >= n) { return; }
            float zLo = min3(p0.z, p1.z, p2.z);
            float zHi = max3(p0.z, p1.z, p2.z);
            zslTop(top, zHi, pass);
            float ia = 1.0 / area;
            int ya = max(y0, 0), yb = min(y1, n - 1), xa = max(x0, 0), xb = min(x1, n - 1);
            for (int iy = ya; iy <= yb; iy++) {
                float cy = P.originY + (float(iy) + 0.5) * 0.5;
                for (int ix = xa; ix <= xb; ix++) {
                    float cx = P.originX + (float(ix) + 0.5) * 0.5;
                    float w0 = ((p1.x - cx) * (p2.y - cy) - (p2.x - cx) * (p1.y - cy)) * ia;
                    float w1 = ((p2.x - cx) * (p0.y - cy) - (p0.x - cx) * (p2.y - cy)) * ia;
                    float w2 = 1.0 - w0 - w1;
                    if (w0 < -0.01 || w1 < -0.01 || w2 < -0.01) { continue; }
                    float z = clamp(w0 * p0.z + w1 * p1.z + w2 * p2.z, zLo, zHi);
                    zslWrite(hb, ob, P.n, ix, iy, z, id, pass);
                }
            }
        } else {
            // Walls stand on their footprint edge: draw the three edges.
            float3 corners[3] = { p0, p1, p2 };
            for (int e = 0; e < 3; e++) {
                float3 ea = corners[e];
                float3 eb = corners[(e + 1) % 3];
                float zTop = max(ea.z, eb.z);
                zslTop(top, zTop, pass);
                float len = length(float2(eb.x - ea.x, eb.y - ea.y));
                int steps = max(int(len / 0.25), 1);
                steps = min(steps, 4096);
                for (int s = 0; s <= steps; s++) {
                    float f = float(s) / float(steps);
                    float3 p = ea + (eb - ea) * f;
                    zslWrite(hb, ob, P.n, int(floor((p.x - P.originX) * 2.0)), int(floor((p.y - P.originY) * 2.0)), zTop, id, pass);
                }
            }
        }
    }

    kernel void zslRasterTrees(device const float4* trees [[buffer(0)]],
                               device const int* ids [[buffer(1)]],
                               device atomic_uint* hb [[buffer(3)]],
                               device int* ob [[buffer(4)]],
                               constant ZSLParams& P [[buffer(5)]],
                               constant uint& pass [[buffer(6)]],
                               device atomic_uint* top [[buffer(7)]],
                               uint k [[thread_position_in_grid]]) {
        if (k >= P.treeCount) { return; }
        float4 tr = trees[k];
        float r = tr.z;
        int n = int(P.n);
        int x0 = int(floor((tr.x - r - P.originX) * 2.0)), x1 = int(floor((tr.x + r - P.originX) * 2.0));
        int y0 = int(floor((tr.y - r - P.originY) * 2.0)), y1 = int(floor((tr.y + r - P.originY) * 2.0));
        if (x1 < 0 || y1 < 0 || x0 >= n || y0 >= n) { return; }
        zslTop(top, tr.w, pass);
        int id = ids[k];
        for (int iy = max(y0, 0); iy <= min(y1, n - 1); iy++) {
            float dy = P.originY + (float(iy) + 0.5) * 0.5 - tr.y;
            for (int ix = max(x0, 0); ix <= min(x1, n - 1); ix++) {
                float dx = P.originX + (float(ix) + 0.5) * 0.5 - tr.x;
                if (dx * dx + dy * dy <= r * r) { zslWrite(hb, ob, P.n, ix, iy, tr.w, id, pass); }
            }
        }
    }

    inline uint zslIndex(constant ZSLParams& P, float x, float y) {
        int n = int(P.n);
        int ix = clamp(int((x - P.originX) * 2.0), 0, n - 1);
        int iy = clamp(int((y - P.originY) * 2.0), 0, n - 1);
        return uint(iy) * P.n + uint(ix);
    }

    inline float2 zslVisibility(float3 p, float3 nrm, int me, device const uint* hb, device const int* ob,
                                constant ZSLParams& P, constant float* steps, float top) {
        float x0 = p.x + nrm.x * 0.35;
        float y0 = p.y + nrm.y * 0.35;
        float z0 = p.z + max(nrm.z, 0.0) * 0.35 + 0.05;
        float limit = top + 2.0;
        float occlusion = 0.0;
        for (uint i = 0; i < P.stepCount; i++) {
            float s = steps[i];
            float z = z0 + s / P.runLength;
            if (z > limit || occlusion >= 0.999) { break; }
            uint k = zslIndex(P, x0 + P.runX * s, y0 + P.runY * s);
            if (ob[k] == me) { continue; }
            float h = as_type<float>(hb[k]) - 2000.0;
            float penumbra = 0.25 + 0.05 * s;
            float o = (h - z) / penumbra * 0.5 + 0.5;
            if (o > occlusion) { occlusion = min(o, 1.0); }
        }
        float nxy = sqrt(nrm.x * nrm.x + nrm.y * nrm.y);
        float inv = 1.0 / max(nxy, 1e-6);
        float ndx = nrm.x * inv, ndy = nrm.y * inv;
        float num = 0.0, den = 0.0;
        for (int d = 0; d < 8; d++) {
            float2 dir = ZSL_SKY_DIR[d];
            float tangent = 0.0;
            for (int j = 0; j < 8; j++) {
                float s = ZSL_SKY_D[j];
                uint k = zslIndex(P, x0 + dir.x * s, y0 + dir.y * s);
                if (ob[k] == me) { continue; }
                float h = as_type<float>(hb[k]) - 2000.0;
                float t = (h - z0) / s;
                if (t > tangent) { tangent = t; }
            }
            float open = 1.0 - tangent / sqrt(1.0 + tangent * tangent);
            float w = max(ndx * dir.x + ndy * dir.y, 0.0) * nxy + (1.0 - nxy);
            num += w * open;
            den += w;
        }
        float sky = num / max(den, 1e-6);
        sky += (1.0 - sky) * clamp(nrm.z, 0.0, 1.0) * 0.6;
        return float2(1.0 - occlusion, clamp(sky, 0.0, 1.0));
    }

    inline float3 zslOct(float2 o) {
        float3 v = float3(o.x, o.y, 1.0 - abs(o.x) - abs(o.y));
        if (v.z < 0.0) {
            float sx = v.x >= 0.0 ? 1.0 : -1.0;
            float sy = v.y >= 0.0 ? 1.0 : -1.0;
            float ox = (1.0 - abs(v.y)) * sx;
            float oy = (1.0 - abs(v.x)) * sy;
            v.x = ox; v.y = oy;
        }
        float l = length(v);
        return l > 0.0 ? v / l : float3(0.0, 0.0, 1.0);
    }

    kernel void zslShellLight(device ZSLVertex* v [[buffer(0)]],
                              device const int* own [[buffer(1)]],
                              device const uint* hb [[buffer(2)]],
                              device const int* ob [[buffer(3)]],
                              constant ZSLParams& P [[buffer(4)]],
                              constant float* steps [[buffer(5)]],
                              device const uint* topBits [[buffer(6)]],
                              uint k [[thread_position_in_grid]]) {
        if (k >= P.shellCount) { return; }
        float top = topBits[0] == 0 ? 0.0 : as_type<float>(topBits[0]) - 2000.0;
        float3 p = zslPosition(v[k]);
        float3 nrm = zslOct(float2(char2(v[k].nrm)) / 127.0);
        float2 r = zslVisibility(p, nrm, own[k], hb, ob, P, steps, top);
        v[k].sun = uchar(round(r.x * 255.0));
        v[k].sky = uchar(round(r.y * 255.0));
    }

    kernel void zslInstanceLight(device const float4* points [[buffer(0)]],
                                 device const float4* facings [[buffer(1)]],
                                 device const uint* hb [[buffer(2)]],
                                 device const int* ob [[buffer(3)]],
                                 constant ZSLParams& P [[buffer(4)]],
                                 constant float* steps [[buffer(5)]],
                                 device const uint* topBits [[buffer(6)]],
                                 device uchar2* out [[buffer(7)]],
                                 uint k [[thread_position_in_grid]]) {
        if (k >= P.instanceCount) { return; }
        float top = topBits[0] == 0 ? 0.0 : as_type<float>(topBits[0]) - 2000.0;
        float4 at = points[k];
        float2 r = zslVisibility(at.xyz, facings[k].xyz, int(at.w), hb, ob, P, steps, top);
        out[k] = uchar2(uchar(round(r.x * 255.0)), uchar(round(r.y * 63.0)));
    }
    """
}
