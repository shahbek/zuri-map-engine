import Accelerate
import CoreGraphics
import Foundation

/// The ground shadow of a recipe area, drawn on the phone exactly as the offline baker draws it
/// (format 2 `SHADOW` section, see `tools/zuri-recipe/shadow_check.py`).
///
/// The baker fills building shadows (footprint swept away from the sun), contact shading and tree
/// shadows with Pillow, softens them with `GaussianBlur`, then samples the result into the light
/// map's red channel. The recipe ships Pillow's own integer drawing commands, and this file is a
/// line-by-line translation of `tools/zuri-recipe/shadowref.c` (Pillow 12.3's polygon and ellipse
/// fill and its three-pass box blur, verified byte for byte against Pillow), so the bytes match the
/// reference bake. Float arithmetic follows the C exactly: `Float` where Pillow uses `float`,
/// `Double` where it uses `double`, no fused multiply-add, numpy's round-half-to-even at the end.
///
/// Work is split over cores: the three images rasterise side by side, and every box-blur pass runs
/// its rows in parallel (rows are independent within a pass).
public nonisolated enum ZuriShadowBake {
    /// Integer rings (Pillow pixel coordinates), flattened: `counts[k]` points per ring.
    public struct Rings {
        public var counts: [Int] = []
        public var xs: [Int] = []
        public var ys: [Int] = []
        public init(counts: [Int] = [], xs: [Int] = [], ys: [Int] = []) { self.counts = counts; self.xs = xs; self.ys = ys }
    }

    public struct Commands {
        public var x0 = 0.0, y0 = 0.0, cell = 0.6, halfX = 0.0, halfY = 0.0
        public var size = 0
        public var radiusShadow: Float = 0, radiusContact: Float = 0
        public var shadowRings = Rings(), contactRings = Rings()
        /// Ellipse boxes, 4 ints each (x0, y0, x1, y1).
        public var treeShadows: [Int] = [], treeContacts: [Int] = []
        public var bridgeQuads = Rings()
        public init() {}
    }

    // MARK: Fast bake (system libraries)

    /// The same shadow drawn with Core Graphics (aliased fills), vImage (three box passes, Pillow's
    /// Gaussian approximation) and vDSP (the max combine), then resampled into the light map by Core
    /// Graphics. Visually the same as `bake` (edges may differ by a pixel before the blur, values by a
    /// level or two) but it runs in optimised system code, so it is fast even in an unoptimised Debug
    /// build, where the exact Swift port took 6-8 s per area on the phone. `bake` stays for the
    /// parity check.
    public static func bakeFast(_ c: Commands, lightSize: Int, into light: UnsafeMutableRawBufferPointer) -> Bool {
        let n = c.size
        guard n > 0, n < 8192, lightSize > 0, light.count >= lightSize * lightSize * 4, let lightBase = light.baseAddress else { return false }
        let count = n * n
        let hasBridge = !c.bridgeQuads.counts.isEmpty
        let images = UnsafeMutablePointer<UInt8>.allocate(capacity: count * 3)
        defer { images.deallocate() }
        images.initialize(repeating: 0, count: count * 3)
        let okFlags = UnsafeMutablePointer<Bool>.allocate(capacity: 3)
        defer { okFlags.deallocate() }
        okFlags.initialize(repeating: true, count: 3)
        DispatchQueue.concurrentPerform(iterations: 3) { job in
            let px = images + job * count
            switch job {
            case 0:
                okFlags[0] = rasterise(px, n: n, rings: c.shadowRings, ringInk: 255, ellipses: c.treeShadows, ellipseInk: 200)
                    && boxBlur(px, n: n, radius: c.radiusShadow)
            case 1:
                okFlags[1] = rasterise(px, n: n, rings: c.contactRings, ringInk: 255, ellipses: c.treeContacts, ellipseInk: 160)
                    && boxBlur(px, n: n, radius: c.radiusContact)
            default:
                guard hasBridge else { return }
                okFlags[2] = rasterise(px, n: n, rings: c.bridgeQuads, ringInk: 235, ellipses: [], ellipseInk: 0)
                    && boxBlur(px, n: n, radius: c.radiusShadow)
            }
        }
        guard okFlags[0], okFlags[1], okFlags[2] else { return false }

        // max(S, 0.38 A, B) in floats, back to bytes (rounded) in the shadow image.
        let len = vDSP_Length(count)
        let s = UnsafeMutablePointer<Float>.allocate(capacity: count), a = UnsafeMutablePointer<Float>.allocate(capacity: count)
        defer { s.deallocate(); a.deallocate() }
        vDSP_vfltu8(images, 1, s, 1, len)
        vDSP_vfltu8(images + count, 1, a, 1, len)
        var k: Float = 0.38
        vDSP_vsmul(a, 1, &k, a, 1, len)
        vDSP_vmax(s, 1, a, 1, s, 1, len)
        if hasBridge {
            vDSP_vfltu8(images + 2 * count, 1, a, 1, len)
            vDSP_vmax(s, 1, a, 1, s, 1, len)
        }
        vDSP_vfixru8(s, 1, images, 1, len)

        // Resample the raster (cell metres per pixel, top-left corner at x0, y0) into the light map
        // (lightSize texels over the area's half extents), bilinear, as `bake.sample` does.
        let size = lightSize
        let gray = CGColorSpaceCreateDeviceGray()
        guard let provider = CGDataProvider(dataInfo: nil, data: images, size: count, releaseData: { _, _, _ in }),
              let raster = CGImage(width: n, height: n, bitsPerComponent: 8, bitsPerPixel: 8, bytesPerRow: n, space: gray,
                                   bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue), provider: provider,
                                   decode: nil, shouldInterpolate: true, intent: .defaultIntent) else { return false }
        let plane = UnsafeMutablePointer<UInt8>.allocate(capacity: size * size)
        defer { plane.deallocate() }
        plane.initialize(repeating: 0, count: size * size)
        guard let ctx = CGContext(data: plane, width: size, height: size, bitsPerComponent: 8, bytesPerRow: size, space: gray,
                                  bitmapInfo: CGImageAlphaInfo.none.rawValue) else { return false }
        ctx.interpolationQuality = .medium
        let halfX = Double(c.halfX), halfY = Double(c.halfY), cell = Double(c.cell)
        let x0 = Double(c.x0), y0 = Double(c.y0), side = Double(size), cells = Double(n) * cell
        let stepX: Double = 2 * halfX / side
        let stepY: Double = 2 * halfY / side
        let width: Double = cells / stepX
        let height: Double = cells / stepY
        let left: Double = (x0 + halfX) / stepX
        let top: Double = (halfY - y0) / stepY
        let bottom: Double = side - top - height
        // Bitmap row 0 is the top of the context; the image's first row lands at the rect's top.
        ctx.draw(raster, in: CGRect(x: left, y: bottom, width: width, height: height))

        // Into the R channel (first byte of every texel) of the RGBA light map.
        var planar = vImage_Buffer(data: plane, height: vImagePixelCount(size), width: vImagePixelCount(size), rowBytes: size)
        var original = vImage_Buffer(data: lightBase, height: vImagePixelCount(size), width: vImagePixelCount(size), rowBytes: size * 4)
        var target = original
        return vImageOverwriteChannels_ARGB8888(&planar, &original, &target, 0x8, vImage_Flags(kvImageNoFlags)) == kvImageNoError
    }

    /// Aliased fills in Pillow's pixel frame (row 0 at the top, integer coordinates on pixel centres).
    private static func rasterise(_ px: UnsafeMutablePointer<UInt8>, n: Int, rings: Rings, ringInk: UInt8,
                                  ellipses: [Int], ellipseInk: UInt8) -> Bool {
        guard let ctx = CGContext(data: px, width: n, height: n, bitsPerComponent: 8, bytesPerRow: n,
                                  space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGImageAlphaInfo.none.rawValue) else { return false }
        ctx.setShouldAntialias(false)
        ctx.setAllowsAntialiasing(false)
        ctx.translateBy(x: 0, y: CGFloat(n))
        ctx.scaleBy(x: 1, y: -1)
        ctx.setFillColor(gray: CGFloat(ringInk) / 255, alpha: 1)
        var p = 0
        let xs = rings.xs, ys = rings.ys
        for ringCount in rings.counts {
            guard ringCount > 0, p + ringCount <= xs.count, p + ringCount <= ys.count else { break }
            ctx.beginPath()
            ctx.move(to: CGPoint(x: Double(xs[p]) + 0.5, y: Double(ys[p]) + 0.5))
            for k in (p + 1)..<(p + ringCount) { ctx.addLine(to: CGPoint(x: Double(xs[k]) + 0.5, y: Double(ys[k]) + 0.5)) }
            ctx.closePath()
            ctx.fillPath()
            p += ringCount
        }
        if ellipses.count >= 4 {
            // Ellipses all wind the same way, so one path fills their union.
            ctx.setFillColor(gray: CGFloat(ellipseInk) / 255, alpha: 1)
            ctx.beginPath()
            var k = 0
            while k + 3 < ellipses.count {
                let ex0 = ellipses[k], ey0 = ellipses[k + 1], ex1 = ellipses[k + 2], ey1 = ellipses[k + 3]
                if ex1 >= ex0, ey1 >= ey0 {
                    ctx.addEllipse(in: CGRect(x: ex0, y: ey0, width: ex1 - ex0 + 1, height: ey1 - ey0 + 1))
                }
                k += 4
            }
            ctx.fillPath()
        }
        return true
    }

    /// Pillow's GaussianBlur as three box passes (each horizontal and vertical), edges extended.
    private static func boxBlur(_ px: UnsafeMutablePointer<UInt8>, n: Int, radius: Float) -> Bool {
        let r = Int(boxRadius(radius).rounded())
        guard r > 0 else { return true }
        let kernel = UInt32(2 * r + 1)
        let temp = UnsafeMutablePointer<UInt8>.allocate(capacity: n * n)
        defer { temp.deallocate() }
        var a = vImage_Buffer(data: px, height: vImagePixelCount(n), width: vImagePixelCount(n), rowBytes: n)
        var b = vImage_Buffer(data: temp, height: vImagePixelCount(n), width: vImagePixelCount(n), rowBytes: n)
        let flags = vImage_Flags(kvImageEdgeExtend)
        guard vImageBoxConvolve_Planar8(&a, &b, nil, 0, 0, kernel, kernel, 0, flags) == kvImageNoError,
              vImageBoxConvolve_Planar8(&b, &a, nil, 0, 0, kernel, kernel, 0, flags) == kvImageNoError,
              vImageBoxConvolve_Planar8(&a, &b, nil, 0, 0, kernel, kernel, 0, flags) == kvImageNoError else { return false }
        px.update(from: temp, count: n * n)
        return true
    }

    // MARK: Exact bake (parity reference)

    /// Fills `lightSize`² texels of the light map's R channel (stride 4 bytes, offset 0).
    public static func bake(_ c: Commands, lightSize: Int, into light: UnsafeMutableRawBufferPointer) -> Bool {
        let n = c.size
        guard n > 0, n < 8192, lightSize > 0, light.count >= lightSize * lightSize * 4 else { return false }
        var shadow = [UInt8](repeating: 0, count: n * n)
        var contact = [UInt8](repeating: 0, count: n * n)
        var bridge = [UInt8](repeating: 0, count: c.bridgeQuads.counts.isEmpty ? 0 : n * n)
        let hasBridge = !bridge.isEmpty
        shadow.withUnsafeMutableBufferPointer { s in
            contact.withUnsafeMutableBufferPointer { a in
                bridge.withUnsafeMutableBufferPointer { b in
                    let sp = s, ap = a, bp = b
                    DispatchQueue.concurrentPerform(iterations: 3) { job in
                        switch job {
                        case 0:
                            var canvas = Canvas(px: sp, w: n, h: n)
                            canvas.fillRings(c.shadowRings, ink: 255)
                            canvas.fillEllipses(c.treeShadows, ink: 200)
                            boxGaussian(sp, w: n, h: n, radius: c.radiusShadow)
                        case 1:
                            var canvas = Canvas(px: ap, w: n, h: n)
                            canvas.fillRings(c.contactRings, ink: 255)
                            canvas.fillEllipses(c.treeContacts, ink: 160)
                            boxGaussian(ap, w: n, h: n, radius: c.radiusContact)
                        default:
                            guard hasBridge else { return }
                            var canvas = Canvas(px: bp, w: n, h: n)
                            canvas.fillRings(c.bridgeQuads, ink: 235)
                            boxGaussian(bp, w: n, h: n, radius: c.radiusShadow)
                        }
                    }
                }
            }
        }
        // sh = f16(max(S/255, A/255*0.38)), then f16(max(sh, B/255)); values are exact in Float.
        var lutS = [Double](repeating: 0, count: 256), lutA = [Double](repeating: 0, count: 256)
        for v in 0..<256 {
            lutS[v] = Double(v) / 255.0
            lutA[v] = Double(v) / 255.0 * 0.38
        }
        let shadowImage = shadow, contactImage = contact, bridgeImage = bridge
        let tableS = lutS, tableA = lutA
        var sh = [Float](repeating: 0, count: n * n)
        sh.withUnsafeMutableBufferPointer { out in
            let o = out
            DispatchQueue.concurrentPerform(iterations: 16) { part in
                let lo = part * n * n / 16, hi = (part + 1) * n * n / 16
                for k in lo..<hi {
                    var v = halfRounded(max(tableS[Int(shadowImage[k])], tableA[Int(contactImage[k])]))
                    if hasBridge { v = halfRounded(max(v, tableS[Int(bridgeImage[k])])) }
                    o[k] = Float(v)
                }
            }
        }
        // bake.sample: bilinear in Double from texel centres, then round(clip(v, 0, 1) * 255).
        let s = lightSize
        let stepX = 2 * c.halfX / Double(s), stepY = 2 * c.halfY / Double(s)
        let x0 = c.x0, y0 = c.y0, cell = c.cell, last = n - 1
        sh.withUnsafeBufferPointer { r in
            let raster = r
            DispatchQueue.concurrentPerform(iterations: s) { row in
                let y = c.halfY - (Double(row) + 0.5) * stepY
                let fy = (y0 - y) / cell - 0.5
                let iyf = fy.rounded(.down)
                let ty = fy - iyf
                let iy = Int(iyf)
                let iy0 = min(max(iy, 0), last), iy1 = min(max(iy + 1, 0), last)
                for col in 0..<s {
                    let x = -c.halfX + (Double(col) + 0.5) * stepX
                    let fx = (x - x0) / cell - 0.5
                    let ixf = fx.rounded(.down)
                    let tx = fx - ixf
                    let ix = Int(ixf)
                    let ix0 = min(max(ix, 0), last), ix1 = min(max(ix + 1, 0), last)
                    let a = Double(raster[iy0 * n + ix0]) * (1 - tx) + Double(raster[iy0 * n + ix1]) * tx
                    let b = Double(raster[iy1 * n + ix0]) * (1 - tx) + Double(raster[iy1 * n + ix1]) * tx
                    let v = min(max(a * (1 - ty) + b * ty, 0), 1)
                    light.storeBytes(of: UInt8((v * 255).rounded(.toNearestOrEven)), toByteOffset: (row * s + col) * 4, as: UInt8.self)
                }
            }
        }
        return true
    }

    /// Nearest IEEE half-precision value (ties to even) of a non-negative Double, as numpy's
    /// float64 -> float16 cast; used only on [0, 1].
    public static func halfRounded(_ v: Double) -> Double {
        guard v > 0 else { return 0 }
        let exponent = max(v.exponent, -14)
        let spacing = Double(sign: .plus, exponent: exponent - 10, significand: 1)
        return (v / spacing).rounded(.toNearestOrEven) * spacing
    }

    // MARK: Pillow polygon and ellipse fill (ImagingDrawPolygon / ellipseNew, 8-bit)

    private struct Edge {
        var d: Int32 = 0
        var x0: Int32 = 0, y0: Int32 = 0
        var xmin: Int32 = 0, ymin: Int32 = 0, xmax: Int32 = 0, ymax: Int32 = 0
        var dx: Float = 0
    }

    private struct Canvas {
        let px: UnsafeMutableBufferPointer<UInt8>
        let w: Int, h: Int
        var ink: UInt8 = 255
        var edges: [Edge] = []
        var table: [Int] = []
        var xx: [Float] = []
        var pts: [Int32] = []

        init(px: UnsafeMutableBufferPointer<UInt8>, w: Int, h: Int) {
            self.px = px; self.w = w; self.h = h
        }

        func hline(_ x0In: Int32, _ y0: Int32, _ x1In: Int32) {
            var x0 = Int(x0In), x1 = Int(x1In)
            let y = Int(y0)
            if y < 0 || y >= h { return }
            if x0 < 0 { x0 = 0 } else if x0 >= w { return }
            if x1 < 0 { return } else if x1 >= w { x1 = w - 1 }
            if x0 > x1 { return }
            let base = y * w
            for x in x0...x1 { px[base + x] = ink }
        }

        mutating func fillRings(_ rings: Rings, ink: UInt8) {
            self.ink = ink
            var p = 0
            for count in rings.counts {
                guard count > 0, p + count <= rings.xs.count, p + count <= rings.ys.count else { return }
                pts.removeAll(keepingCapacity: true)
                for k in p..<(p + count) {
                    pts.append(Int32(truncatingIfNeeded: rings.xs[k]))
                    pts.append(Int32(truncatingIfNeeded: rings.ys[k]))
                }
                drawPolygon(count)
                p += count
            }
        }

        mutating func fillEllipses(_ boxes: [Int], ink: UInt8) {
            self.ink = ink
            var k = 0
            while k + 3 < boxes.count {
                drawEllipse(Int32(truncatingIfNeeded: boxes[k]), Int32(truncatingIfNeeded: boxes[k + 1]),
                            Int32(truncatingIfNeeded: boxes[k + 2]), Int32(truncatingIfNeeded: boxes[k + 3]))
                k += 4
            }
        }

        private static func makeEdge(_ x0: Int32, _ y0: Int32, _ x1: Int32, _ y1: Int32) -> Edge {
            var e = Edge()
            if x0 <= x1 { e.xmin = x0; e.xmax = x1 } else { e.xmin = x1; e.xmax = x0 }
            if y0 <= y1 { e.ymin = y0; e.ymax = y1 } else { e.ymin = y1; e.ymax = y0 }
            if y0 == y1 {
                e.d = 0; e.dx = 0
            } else {
                e.dx = Float(x1 - x0) / Float(y1 - y0)
                e.d = y0 == e.ymin ? 1 : -1
            }
            e.x0 = x0; e.y0 = y0
            return e
        }

        /// draw_polygon (after Pillow's (int) truncation, already applied offline).
        private mutating func drawPolygon(_ count: Int) {
            guard count > 0 else { return }
            edges.removeAll(keepingCapacity: true)
            var i = 0
            while i < count - 1 {
                let x0 = pts[i * 2], y0 = pts[i * 2 + 1], x1 = pts[i * 2 + 2], y1 = pts[i * 2 + 3]
                if y0 == y1 && i != 0 && y0 == pts[i * 2 - 1] {
                    let n = edges.count - 1
                    if x1 > x0 && x0 > pts[i * 2 - 2] {
                        edges[n].xmax = x1; i += 1; continue
                    } else if x1 < x0 && x0 < pts[i * 2 - 2] {
                        edges[n].xmin = x1; i += 1; continue
                    }
                }
                edges.append(Self.makeEdge(x0, y0, x1, y1))
                i += 1
            }
            if pts[i * 2] != pts[0] || pts[i * 2 + 1] != pts[1] {
                edges.append(Self.makeEdge(pts[i * 2], pts[i * 2 + 1], pts[0], pts[1]))
            }
            polygonGeneric()
        }

        private mutating func polygonGeneric() {
            let n = edges.count
            if n <= 0 { return }
            table.removeAll(keepingCapacity: true)
            var ymin = Int32(h - 1), ymax: Int32 = 0
            for i in 0..<n {
                let e = edges[i]
                if ymin > e.ymin { ymin = e.ymin }
                if ymax < e.ymax { ymax = e.ymax }
                if e.ymin == e.ymax {
                    hline(e.xmin, e.ymin, e.xmax)
                    continue
                }
                table.append(i)
            }
            if ymin < 0 { ymin = 0 }
            if ymax > Int32(h) { ymax = Int32(h) }
            let edgeCount = table.count
            if xx.count < edgeCount * 2 + 1 { xx = [Float](repeating: 0, count: edgeCount * 2 + 1) }
            var y = ymin
            while y <= ymax {
                var j = 0
                for i in 0..<edgeCount {
                    let cur = edges[table[i]]
                    guard y >= cur.ymin && y <= cur.ymax else { continue }
                    xx[j] = Float(y - cur.y0) * cur.dx + Float(cur.x0)
                    j += 1
                    if y == cur.ymax && y < ymax {
                        xx[j] = xx[j - 1]
                        j += 1
                    } else if (y == cur.ymin || y == cur.ymax) && cur.dx != 0 {
                        for k in 0..<i {
                            let other = edges[table[k]]
                            if (y != other.ymin && y != other.ymax) || other.dx == 0 { continue }
                            let otherX = Float(y - other.y0) * other.dx + Float(other.x0)
                            if xx[j - 1].rounded() == otherX.rounded() {
                                let offset: Int32 = y == cur.ymax ? -1 : 1
                                let adjacent = Float(y + offset - cur.y0) * cur.dx + Float(cur.x0)
                                if y + offset >= other.ymin && y + offset <= other.ymax {
                                    let adjacentOther = Float(y + offset - other.y0) * other.dx + Float(other.x0)
                                    if xx[j - 1] > adjacent + 1 && xx[j - 1] > adjacentOther + 1 {
                                        xx[j - 1] = Float(fmax(Double(adjacent), Double(adjacentOther))).rounded() + 1
                                    } else if xx[j - 1] < adjacent - 1 && xx[j - 1] < adjacentOther - 1 {
                                        xx[j - 1] = Float(fmin(Double(adjacent), Double(adjacentOther))).rounded() - 1
                                    }
                                    break
                                }
                            }
                        }
                    }
                }
                if j > 1 { xx[0..<j].sort() }
                var i = 1
                while i < j {
                    hline(Self.roundUp(xx[i - 1]), y, Self.roundDown(xx[i]))
                    i += 2
                }
                y += 1
            }
        }

        /// ROUND_UP(f): `floor(f + 0.5F)` in float for f >= 0, else `-floor(fabs(f) + 0.5F)` in double.
        private static func roundUp(_ f: Float) -> Int32 {
            if f >= 0 { return Int32(Double(f + 0.5).rounded(.down)) }
            return Int32(-((Double(abs(f)) + 0.5).rounded(.down)))
        }

        /// ROUND_DOWN(f): `ceil(f - 0.5F)` in float for f >= 0, else `-ceil(fabs(f) - 0.5F)` in double.
        private static func roundDown(_ f: Float) -> Int32 {
            if f >= 0 { return Int32(Double(f - 0.5).rounded(.up)) }
            return Int32(-((Double(abs(f)) - 0.5).rounded(.up)))
        }

        // ---- ellipse: quarter-ellipse walk of ellipseNew, fill width a + b

        private struct Quarter {
            var a: Int32 = 0, b: Int32 = 0, cx: Int32 = 0, cy: Int32 = 0, ex: Int32 = 0, ey: Int32 = 0
            var a2: Int64 = 0, b2: Int64 = 0, a2b2: Int64 = 0
            var finished = true

            init(_ a: Int32, _ b: Int32) {
                if a < 0 || b < 0 { finished = true; return }
                self.a = a; self.b = b; cx = a; cy = b % 2; ex = a % 2; ey = b
                a2 = Int64(a) * Int64(a); b2 = Int64(b) * Int64(b); a2b2 = a2 * b2
                finished = false
            }

            func delta(_ x: Int64, _ y: Int64) -> Int64 { abs(a2 * y * y + b2 * x * x - a2b2) }

            mutating func next(_ x: inout Int32, _ y: inout Int32) -> Bool {
                if finished { return false }
                x = cx; y = cy
                if cx == ex && cy == ey {
                    finished = true
                } else {
                    var nx = cx, ny = cy + 2
                    var nd = delta(Int64(nx), Int64(ny))
                    if nx > 1 {
                        var d = delta(Int64(cx - 2), Int64(cy + 2))
                        if nd > d { nx = cx - 2; ny = cy + 2; nd = d }
                        d = delta(Int64(cx - 2), Int64(cy))
                        if nd > d { nx = cx - 2; ny = cy }
                    }
                    cx = nx; cy = ny
                }
                return true
            }
        }

        private func drawEllipse(_ x0: Int32, _ y0: Int32, _ x1: Int32, _ y1: Int32) {
            let a = x1 - x0, b = y1 - y0
            if a < 0 || b < 0 { return }
            let w = a + b
            let leftmost = a % 2
            var outer = Quarter(a, b)
            var py: Int32 = 0, pl: Int32 = 0, pr: Int32 = 0
            var finished: Bool
            var inner = Quarter(-1, -1)
            if w < 1 || !outer.next(&pr, &py) {
                finished = true
            } else {
                finished = false
                inner = Quarter(a - 2 * (w - 1), b - 2 * (w - 1))
                pl = leftmost
            }
            // ellipse_next emits up to four spans per step from a small stack (last pushed first).
            var cl = [Int32](repeating: 0, count: 4), cyb = [Int32](repeating: 0, count: 4), cr = [Int32](repeating: 0, count: 4)
            while !finished {
                let y = py, r = pr
                var l = pl
                var cx: Int32 = 0, cy: Int32 = 0
                var more = outer.next(&cx, &cy)
                while more && cy <= y { more = outer.next(&cx, &cy) }
                if !more { finished = true } else { pr = cx; py = cy }
                more = inner.next(&cx, &cy)
                while more && cy <= y { l = cx; more = inner.next(&cx, &cy) }
                pl = more ? cx : leftmost
                var count = 0
                if (l > 0 || l < r) && y > 0 { cl[count] = l == 0 ? 2 : l; cyb[count] = y; cr[count] = r; count += 1 }
                if y > 0 { cl[count] = -r; cyb[count] = y; cr[count] = -l; count += 1 }
                if l > 0 || l < r { cl[count] = l == 0 ? 2 : l; cyb[count] = -y; cr[count] = r; count += 1 }
                cl[count] = -r; cyb[count] = -y; cr[count] = -l; count += 1
                while count > 0 {
                    count -= 1
                    hline(x0 + (cl[count] + a) / 2, y0 + (cyb[count] + b) / 2, x0 + (cr[count] + a) / 2)
                }
            }
        }
    }

    // MARK: Pillow GaussianBlur (extended box, three passes per axis), 8-bit, in place

    public static func boxRadius(_ radius: Float) -> Float {
        let passes: Float = 3
        let sigma2 = radius * radius / passes
        let L = Float((12.0 * Double(sigma2) + 1.0).squareRoot())
        let l = Float(((Double(L) - 1.0) / 2.0).rounded(.down))
        var a = (2 * l + 1) * (l * (l + 1) - 3 * sigma2)
        a /= 6 * (sigma2 - (l + 1) * (l + 1))
        return l + a
    }

    public static func boxGaussian(_ img: UnsafeMutableBufferPointer<UInt8>, w: Int, h: Int, radius: Float) {
        let r = boxRadius(radius)
        if r == 0 { return }
        for _ in 0..<3 { horizontalPass(img, w: w, h: h, floatRadius: r) }
        var t = [UInt8](repeating: 0, count: w * h)
        t.withUnsafeMutableBufferPointer { tp in
            transpose(tp, from: img, w: w, h: h)
            for _ in 0..<3 { horizontalPass(tp, w: h, h: w, floatRadius: r) }
            transpose(img, from: tp, w: h, h: w)
        }
    }

    private static func transpose(_ dst: UnsafeMutableBufferPointer<UInt8>, from src: UnsafeMutableBufferPointer<UInt8>, w: Int, h: Int) {
        let d = dst, s = src
        DispatchQueue.concurrentPerform(iterations: 8) { part in
            for y in (part * h / 8)..<((part + 1) * h / 8) {
                for x in 0..<w { d[x * h + y] = s[y * w + x] }
            }
        }
    }

    private static func horizontalPass(_ img: UnsafeMutableBufferPointer<UInt8>, w: Int, h: Int, floatRadius: Float) {
        let radius = Int(floatRadius)
        let ww = UInt32(Float(UInt32(1 << 24)) / (floatRadius * 2 + 1))
        let fw = (UInt32(1 << 24) &- UInt32(radius * 2 + 1) &* ww) / 2
        let edgeA = min(radius + 1, w)
        let edgeB = max(w - radius - 1, 0)
        let parts = 8
        let image = img
        DispatchQueue.concurrentPerform(iterations: parts) { part in
            var line = [UInt8](repeating: 0, count: w)
            line.withUnsafeMutableBufferPointer { out in
                for y in (part * h / parts)..<((part + 1) * h / parts) {
                    let row = UnsafeBufferPointer(rebasing: image[(y * w)..<(y * w + w)])
                    lineBlur(out, row, lastx: w - 1, radius: radius, edgeA: edgeA, edgeB: edgeB, ww: ww, fw: fw)
                    for x in 0..<w { image[y * w + x] = out[x] }
                }
            }
        }
    }

    private static func lineBlur(_ out: UnsafeMutableBufferPointer<UInt8>, _ input: UnsafeBufferPointer<UInt8>, lastx: Int,
                                 radius: Int, edgeA: Int, edgeB: Int, ww: UInt32, fw: UInt32) {
        @inline(__always) func v(_ i: Int) -> UInt32 { UInt32(input[i]) }
        var acc: UInt32 = v(0) &* UInt32(radius + 1)
        var bulk: UInt32 = 0
        if edgeA - 1 > 0 { for x in 0..<(edgeA - 1) { acc = acc &+ v(x) } }
        acc = acc &+ v(lastx) &* UInt32(truncatingIfNeeded: radius - edgeA + 1)
        @inline(__always) func move(_ sub: Int, _ add: Int) { acc = acc &+ v(add) &- v(sub) }
        @inline(__always) func far(_ left: Int, _ right: Int) { bulk = acc &* ww &+ (v(left) &+ v(right)) &* fw }
        @inline(__always) func save(_ x: Int) { out[x] = UInt8(truncatingIfNeeded: (bulk &+ (1 << 23)) >> 24) }
        if edgeA <= edgeB {
            var x = 0
            while x < edgeA { move(0, x + radius); far(0, x + radius + 1); save(x); x += 1 }
            while x < edgeB { move(x - radius - 1, x + radius); far(x - radius - 1, x + radius + 1); save(x); x += 1 }
            while x <= lastx { move(x - radius - 1, lastx); far(x - radius - 1, lastx); save(x); x += 1 }
        } else {
            var x = 0
            while x < edgeB { move(0, x + radius); far(0, x + radius + 1); save(x); x += 1 }
            while x < edgeA { move(0, lastx); far(0, lastx); save(x); x += 1 }
            while x <= lastx { move(x - radius - 1, lastx); far(x - radius - 1, lastx); save(x); x += 1 }
        }
    }
}
