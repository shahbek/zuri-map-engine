import Metal
import simd

/// GPU-driven culling for a baked tile's instanced parts (windows, doors, trees, props, road paint).
///
/// One threadgroup per module slot tests every instance of that module against the view (frustum,
/// pixel size, focus chunk), compacts the visible ones in order into a per-tile buffer, and encodes
/// that module's indexed draw straight into an indirect command buffer. The CPU then issues one
/// `executeCommandsInBuffer` per pipeline (road paint, everything else) instead of one draw per
/// module and chunk. Order-stable compaction (prefix sums), so coplanar parts never swap and flicker.
///
/// Compiled in its own small library: if a GPU or driver refuses it, tiles fall back to CPU culling.
public nonisolated enum DioramaGPUCull {
    /// One module slot. Layout matches `CullSlot` below (48 bytes).
    public struct Slot {
        /// x bounding radius (metres, unit scale, conservative), y pixel-test radius, z flags
        /// (1 road paint, 2 window pane), w unused.
        public var bounds: SIMD4<Float>
        public var first: UInt32
        public var count: UInt32
        public var indexCount: UInt32
        public var indexStart: UInt32
        public var vertexStart: UInt32
        public var pad0: UInt32 = 0
        public var pad1: UInt32 = 0
        public var pad2: UInt32 = 0
        public init(bounds: SIMD4<Float>, first: UInt32, count: UInt32, indexCount: UInt32, indexStart: UInt32, vertexStart: UInt32, pad0: UInt32 = 0, pad1: UInt32 = 0, pad2: UInt32 = 0) { self.bounds = bounds; self.first = first; self.count = count; self.indexCount = indexCount; self.indexStart = indexStart; self.vertexStart = vertexStart; self.pad0 = pad0; self.pad1 = pad1; self.pad2 = pad2 }
    }

    /// Per-pass parameters. Layout matches `CullParams` below.
    public struct Params {
        public var planes: (SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>)
        /// xyz eye (tile metres), w focal length in pixels.
        public var eye: SIMD4<Float>
        /// x focus mask, y unused.
        public var mask: SIMD4<UInt32>
        /// x minimum pixels in focus, y outside the focus.
        public var pixels: SIMD4<Float>
        public init(planes: (SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>), eye: SIMD4<Float>, mask: SIMD4<UInt32>, pixels: SIMD4<Float>) { self.planes = planes; self.eye = eye; self.mask = mask; self.pixels = pixels }
    }

    public static let threads = 256

    public struct Kit {
        public let pipeline: MTLComputePipelineState
        public let function: MTLFunction
        public init(pipeline: MTLComputePipelineState, function: MTLFunction) { self.pipeline = pipeline; self.function = function }
    }

    nonisolated(unsafe) private static var kits: [UInt64: Kit] = [:]
    nonisolated(unsafe) private static var failed: Set<UInt64> = []
    private static let lock = NSLock()

    /// The cull kernel for this device, or nil where indirect command buffers or the kernel are unavailable.
    /// Off by default until it has been seen working on a phone (Developer settings > GPU culling).
    /// The CPU path draws the same picture.
    public static var enabled: Bool { !brokenThisLaunch && UserDefaults.standard.bool(forKey: "ZuriGPUCulling") }
    nonisolated(unsafe) private static var brokenThisLaunch = false
    public static func disableForLaunch() { brokenThisLaunch = true }

    public static func kit(_ device: MTLDevice) -> Kit? {
        guard enabled else { return nil }
        lock.lock(); defer { lock.unlock() }
        let id = device.registryID
        if let kit = kits[id] { return kit }
        if failed.contains(id) { return nil }
        guard device.supportsFamily(.apple4) || device.supportsFamily(.mac2) else { failed.insert(id); return nil }
        do {
            let library = try ZuriShaderCache.library(device, source: source)
            guard let function = library.makeFunction(name: "bakedCull") else { failed.insert(id); return nil }
            let pipeline = try device.makeComputePipelineState(function: function)
            guard pipeline.maxTotalThreadsPerThreadgroup >= threads else { failed.insert(id); return nil }
            let kit = Kit(pipeline: pipeline, function: function)
            kits[id] = kit
            return kit
        } catch {
            print("[GPUCull] unavailable, CPU culling: \(error.localizedDescription)")
            failed.insert(id)
            return nil
        }
    }

    /// Normalised clip planes (left, right, bottom, top, near, far) of a view-projection matrix.
    public static func planes(_ m: simd_float4x4) -> (SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>) {
        func row(_ i: Int) -> SIMD4<Float> { SIMD4(m.columns.0[i], m.columns.1[i], m.columns.2[i], m.columns.3[i]) }
        let r0 = row(0), r1 = row(1), r2 = row(2), r3 = row(3)
        func n(_ p: SIMD4<Float>) -> SIMD4<Float> {
            let l = simd_length(SIMD3(p.x, p.y, p.z))
            return l > 1e-12 ? p / l : SIMD4(0, 0, 0, 1)
        }
        // Metal clip depth is 0...w: near is z >= 0. The far plane is left open (w > 0 only).
        return (n(r3 + r0), n(r3 - r0), n(r3 + r1), n(r3 - r1), n(r2), n(r3))
    }

    public static let source = """
    #include <metal_stdlib>
    using namespace metal;

    struct BakedInstance {
        packed_float3 p;
        float yaw;
        packed_half3 s;
        uchar flags;
        uchar pad;
    };

    struct CullSlot {
        float4 bounds;
        uint first;
        uint count;
        uint indexCount;
        uint indexStart;
        uint vertexStart;
        uint pad0;
        uint pad1;
        uint pad2;
    };

    struct CullParams {
        float4 planes[6];
        float4 eye;
        uint4 mask;
        float4 pixels;
    };

    struct CullICB {
        command_buffer commands [[id(0)]];
    };

    kernel void bakedCull(const device BakedInstance *src [[buffer(0)]],
                          const device uint *slotOf [[buffer(1)]],
                          const device CullSlot *slots [[buffer(2)]],
                          device BakedInstance *dst [[buffer(3)]],
                          constant CullParams &p [[buffer(4)]],
                          device CullICB &icb [[buffer(5)]],
                          const device ushort *indices [[buffer(6)]],
                          uint slot [[threadgroup_position_in_grid]],
                          uint t [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint group [[simdgroup_index_in_threadgroup]],
                          uint groups [[simdgroups_per_threadgroup]]) {
        threadgroup uint sums[32];
        threadgroup uint base;
        CullSlot s = slots[slot];
        bool paneOrPaint = (uint(s.bounds.z) & 2u) != 0u;
        if (t == 0) base = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint start = 0; start < s.count; start += 256u) {
            uint i = start + t;
            bool keep = false;
            BakedInstance inst;
            if (i < s.count) {
                uint k = s.first + i;
                inst = src[k];
                uint info = slotOf[k];
                uint cell = (info >> 16) & 15u;
                bool raised = ((info >> 20) & 1u) != 0u;
                bool focused = ((p.mask.x >> cell) & 1u) != 0u;
                if (focused || !(raised || paneOrPaint)) {
                    float3 sc = abs(float3(inst.s));
                    float k3 = sc.x * max(1.0, max(sc.y, sc.z));
                    float3 c = float3(inst.p);
                    float bound = s.bounds.x * max(k3, 0.01);
                    keep = true;
                    for (uint q = 0; q < 6u; q++) {
                        if (dot(p.planes[q].xyz, c) + p.planes[q].w < -bound) { keep = false; break; }
                    }
                    if (keep) {
                        float d = max(length(c - p.eye.xyz) - bound, 1.0);
                        float px = focused ? p.pixels.x : p.pixels.y;
                        keep = s.bounds.y * max(k3, 0.01) * p.eye.w >= px * d;
                    }
                }
            }
            uint v = keep ? 1u : 0u;
            uint prefix = simd_prefix_exclusive_sum(v);
            uint total = simd_sum(v);
            if (lane == 0) sums[group] = total;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint before = 0, all = 0;
            for (uint g = 0; g < groups; g++) { uint n = sums[g]; if (g < group) before += n; all += n; }
            if (keep) dst[s.first + base + before + prefix] = inst;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t == 0) base += all;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (t == 0) {
            render_command cmd(icb.commands, slot);
            if (base == 0u || s.indexCount == 0u) {
                cmd.reset();
            } else {
                cmd.draw_indexed_primitives(primitive_type::triangle, s.indexCount, indices + s.indexStart,
                                            base, s.vertexStart, s.first);
            }
        }
    }
    """
}
