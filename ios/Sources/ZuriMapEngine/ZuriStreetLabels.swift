import CoreGraphics
import CoreLocation
import CoreText
import Foundation
import Metal
import QuartzCore
import simd
import UIKit

/// One painted glyph on the ground. Layout matches `LabelGlyph` in the MSL below.
public nonisolated struct ZuriLabelGlyph {
    /// Glyph centre in the city's local metres.
    public var centre: SIMD2<Float>
    /// Reading direction on the ground (unit).
    public var direction: SIMD2<Float>
    /// Width and height on the ground, metres.
    public var size: SIMD2<Float>
    /// x ground height (metres), y emphasis (0 street, 1 major road, 2 city), z time laid out, w unused.
    public var info: SIMD4<Float>
    /// Atlas rectangle: u0, v0, u1, v1.
    public var uv: SIMD4<Float>
    public init(centre: SIMD2<Float>, direction: SIMD2<Float>, size: SIMD2<Float>, info: SIMD4<Float>, uv: SIMD4<Float>) { self.centre = centre; self.direction = direction; self.size = size; self.info = info; self.uv = uv }
}

/// Street names painted on the ground along their roads, Fenn / Zenly style: major roads first, smaller
/// streets as you zoom in, never overlapping, always reading left to right. Laid out in screen space
/// when the camera settles (and now and then while it moves), then drawn on the ground in 3D, so they
/// stay glued to their road between layouts. Also paints "Dar es Salaam" across the city from afar.
@MainActor
public final class ZuriStreetLabels {
    private var pipeline: MTLRenderPipelineState?
    private var depthState: MTLDepthStencilState?
    private var atlas: MTLTexture?
    private var sampler: MTLSamplerState?
    private var glyphBuffer: MTLBuffer?
    private var glyphCount = 0
    private let device: MTLDevice

    /// Atlas: glyph index by character, advance (points at `fontSize`) and uv.
    private var glyphs: [Character: (advance: Float, uv: SIMD4<Float>)] = [:]
    private static let atlasSize = 1024
    private static let cellSize = 48
    /// Points the atlas was rasterised at (at 2x pixels).
    private static let fontSize: CGFloat = 13
    private static let cityName = "Dar es Salaam"
    private static let cityCentre = CLLocationCoordinate2D(latitude: -6.800, longitude: 39.265)

    private var names: [String] = []
    private var roads: [ZuriCityRenderer.NamedRoad] = []
    private var bounds: [(low: SIMD2<Float>, high: SIMD2<Float>)] = []
    /// Cumulative ground length (metres) at every point of every road.
    private var groundLengths: [[Float]] = []
    /// Labels from the last layout: road -> ground distance along the road of each label's centre. A label that
    /// still fits keeps its exact spot, so names never slide or hop while you pan and zoom.
    private var anchors: [Int: [Float]] = [:]
    /// Labels placed in the last layout, keyed by road and anchor, with the time they first appeared.
    private var born: [Int: Float] = [:]
    private var lastLayout: (zoom: Double, time: CFTimeInterval, centre: CLLocationCoordinate2D)?
    private let epoch = CACurrentMediaTime()
    /// Seconds a freshly placed name takes to fade in.
    public static let fadeIn: Double = 0.35
    /// Called on the main thread once the glyph atlas and road bounds finish building in the background.
    public var onReady: (() -> Void)?
    private var atlasGeneration = 0

    public init?(device: MTLDevice, color: MTLPixelFormat, depth: MTLPixelFormat) {
        self.device = device
        let library: MTLLibrary
        do { library = try ZuriShaderCache.library(device, source: Self.source) } catch {
            print("[ZuriEngine] label shaders failed: \(error.localizedDescription)"); return nil
        }
        let d = MTLRenderPipelineDescriptor()
        d.vertexFunction = library.makeFunction(name: "zuriLabelVertex")
        d.fragmentFunction = library.makeFunction(name: "zuriLabelFragment")
        d.colorAttachments[0].pixelFormat = color
        d.colorAttachments[0].isBlendingEnabled = true
        d.colorAttachments[0].sourceRGBBlendFactor = .one
        d.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
        d.colorAttachments[0].sourceAlphaBlendFactor = .one
        d.colorAttachments[0].destinationAlphaBlendFactor = .oneMinusSourceAlpha
        d.depthAttachmentPixelFormat = depth
        d.rasterSampleCount = ZuriGPU.samples
        pipeline = try? ZuriPipelineArchive.shared.makePipeline(device: device, descriptor: d)
        let ds = MTLDepthStencilDescriptor()
        ds.depthCompareFunction = .lessEqual
        ds.isDepthWriteEnabled = false
        depthState = device.makeDepthStencilState(descriptor: ds)
        let s = MTLSamplerDescriptor()
        s.minFilter = .linear; s.magFilter = .linear; s.mipFilter = .linear
        sampler = device.makeSamplerState(descriptor: s)
    }

    /// Hands over the city's named roads; builds the glyph atlas and road tables off the main thread.
    public func setRoads(names: [String], roads: [ZuriCityRenderer.NamedRoad]) {
        self.names = names
        self.roads = roads
        anchors = [:]
        lastLayout = nil
        atlasGeneration &+= 1
        let gen = atlasGeneration
        let base = UIFont.systemFont(ofSize: Self.fontSize * 2, weight: .semibold)
        let font = base.fontDescriptor.withDesign(.rounded).map { UIFont(descriptor: $0, size: Self.fontSize * 2) } ?? base
        let white = UIColor.white
        let input = AtlasInput(
            device: device, names: names, roads: roads,
            cityName: Self.cityName, size: Self.atlasSize, cell: Self.cellSize,
            font: font, white: white
        )

        Task { @MainActor [weak self] in
            let built = await Task.detached(priority: .userInitiated) {
                ZuriStreetLabels.buildRoadDataAndAtlas(
                    device: input.device, names: input.names, roads: input.roads,
                    cityName: input.cityName, size: input.size, cell: input.cell,
                    font: input.font, white: input.white
                )
            }.value
            guard let self, self.atlasGeneration == gen else { return }
            self.bounds = built.bounds
            self.groundLengths = built.groundLengths
            self.atlas = built.atlas
            self.glyphs = built.glyphs
            self.lastLayout = nil
            self.onReady?()
        }
    }

    public var isReady: Bool { atlas != nil && !roads.isEmpty && bounds.count == roads.count }

    // MARK: Atlas

    private nonisolated struct AtlasInput: @unchecked Sendable {
        let device: MTLDevice
        let names: [String]
        let roads: [ZuriCityRenderer.NamedRoad]
        let cityName: String
        let size: Int
        let cell: Int
        let font: UIFont
        let white: UIColor
    }

    private nonisolated struct BuiltAtlas: @unchecked Sendable {
        let bounds: [(low: SIMD2<Float>, high: SIMD2<Float>)]
        let groundLengths: [[Float]]
        let atlas: MTLTexture?
        let glyphs: [Character: (advance: Float, uv: SIMD4<Float>)]
    }

    private nonisolated static func buildRoadDataAndAtlas(
        device: MTLDevice, names: [String], roads: [ZuriCityRenderer.NamedRoad],
        cityName: String, size: Int, cell: Int, font: UIFont, white: UIColor
    ) -> BuiltAtlas {
        let bounds: [(low: SIMD2<Float>, high: SIMD2<Float>)] = roads.map { road in
            (road.points.reduce(road.points[0]) { simd_min($0, $1) }, road.points.reduce(road.points[0]) { simd_max($0, $1) })
        }
        let groundLengths: [[Float]] = roads.map { road in
            var total: Float = 0
            var list: [Float] = [0]
            list.reserveCapacity(road.points.count)
            for k in 1..<max(road.points.count, 1) { total += simd_distance(road.points[k - 1], road.points[k]); list.append(total) }
            return list
        }
        var characters = Set(cityName)
        for name in names { characters.formUnion(name) }

        let columns = size / cell
        let ordered = Array(characters.filter { !$0.isNewline }.sorted().prefix(columns * columns - 1))
        var fill = [UInt8](repeating: 0, count: size * size)
        var halo = [UInt8](repeating: 0, count: size * size)
        let gray = CGColorSpaceCreateDeviceGray()
        func render(into buffer: inout [UInt8], stroke: CGFloat) {
            buffer.withUnsafeMutableBytes { raw in
                guard let context = CGContext(data: raw.baseAddress, width: size, height: size, bitsPerComponent: 8, bytesPerRow: size,
                                              space: gray, bitmapInfo: CGImageAlphaInfo.none.rawValue) else { return }
                context.setFillColor(gray: 0, alpha: 1)
                context.fill(CGRect(x: 0, y: 0, width: size, height: size))
                context.setShouldAntialias(true)
                for (index, ch) in ordered.enumerated() {
                    var attributes: [NSAttributedString.Key: Any] = [.font: font, .foregroundColor: white]
                    if stroke > 0 { attributes[.strokeWidth] = -stroke; attributes[.strokeColor] = white }
                    let line = CTLineCreateWithAttributedString(NSAttributedString(string: String(ch), attributes: attributes))
                    let width = CTLineGetTypographicBounds(line, nil, nil, nil)
                    let col = index % columns, row = index / columns
                    // CoreGraphics origin is bottom-left; rows are counted from the top of the texture.
                    let x = CGFloat(col * cell) + (CGFloat(cell) - CGFloat(width)) / 2
                    let y = CGFloat(size - (row + 1) * cell) + CGFloat(cell) * 0.5 - font.capHeight / 2
                    context.textPosition = CGPoint(x: x, y: y)
                    CTLineDraw(line, context)
                }
            }
        }
        render(into: &fill, stroke: 0)
        // A slim halo: about 1 pt outside the letters (stroke width is a percentage of the font size).
        render(into: &halo, stroke: 15)
        var rg = [UInt8](repeating: 0, count: size * size * 2)
        for i in 0..<(size * size) {
            rg[i * 2] = fill[i]
            rg[i * 2 + 1] = max(halo[i], fill[i])
        }
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rg8Unorm, width: size, height: size, mipmapped: true)
        descriptor.usage = .shaderRead
        let texture = device.makeTexture(descriptor: descriptor)
        if let texture {
            texture.replace(region: MTLRegionMake2D(0, 0, size, size), mipmapLevel: 0, withBytes: rg, bytesPerRow: size * 2)
            if let queue = ZuriGPU.sharedQueue(for: device),
               let buffer = queue.makeCommandBuffer(), let blit = buffer.makeBlitCommandEncoder() {
                blit.generateMipmaps(for: texture)
                blit.endEncoding()
                buffer.commit()
            }
        }
        var glyphs: [Character: (advance: Float, uv: SIMD4<Float>)] = [:]
        glyphs.reserveCapacity(ordered.count)
        let unit = Float(cell) / Float(size)
        for (index, ch) in ordered.enumerated() {
            let line = CTLineCreateWithAttributedString(NSAttributedString(string: String(ch), attributes: [.font: font]))
            let advance = Float(CTLineGetTypographicBounds(line, nil, nil, nil)) / 2
            let col = Float(index % columns), row = Float(index / columns)
            glyphs[ch] = (advance, SIMD4(col * unit, row * unit, (col + 1) * unit, (row + 1) * unit))
        }
        return BuiltAtlas(bounds: bounds, groundLengths: groundLengths, atlas: texture, glyphs: glyphs)
    }

    // MARK: Layout

    /// Re-lays the names out if the camera has moved enough since the last layout.
    public func layoutIfNeeded(camera: ZuriCamera, size: CGSize, settled: Bool) -> Bool {
        guard isReady, size.width > 1 else { return false }
        let now = CACurrentMediaTime()
        if let last = lastLayout {
            let moved = abs(last.zoom - camera.zoom) > 0.02 || abs(last.centre.latitude - camera.latitude) > 1e-7
                || abs(last.centre.longitude - camera.longitude) > 1e-7
            guard moved else { return false }
            // Names are glued to the ground, so mid-gesture they only need a fresh layout when the zoom
            // has changed noticeably (or now and then while panning); each layout costs main-thread time.
            let interval = abs(last.zoom - camera.zoom) > 0.3 ? 0.45 : 1.2
            if !settled && now - last.time < interval { return false }
        }
        lastLayout = (camera.zoom, now, camera.centre)
        let started = CACurrentMediaTime()
        layout(camera: camera, size: size)
        let ms = (CACurrentMediaTime() - started) * 1000
        if ms > 6 { print("[ZuriEngine] street names laid out in \(String(format: "%.1f", ms)) ms (\(glyphCount) letters)") }
        return true
    }

    private func layout(camera: ZuriCamera, size: CGSize) {
        let zoom = camera.zoom
        var placed: [ZuriLabelGlyph] = []
        var nextBorn: [Int: Float] = [:]
        let clock = Float(CACurrentMediaTime() - epoch)
        let frame = camera.frame(size: size)
        let transform = frame.transform(origin: ZuriCityRenderer.origin)
        let width = Double(size.width), height = Double(size.height)
        func screen(_ p: SIMD2<Float>, _ z: Double = 0) -> SIMD2<Double>? {
            let c = transform * SIMD4<Double>(Double(p.x), Double(p.y), z, 1)
            guard c.w > 1e-6 else { return nil }
            return SIMD2((c.x / c.w + 1) / 2 * width, (1 - c.y / c.w) / 2 * height)
        }

        // The city's name, painted across Dar from afar.
        if zoom >= 6.3, zoom < 11.2 {
            let projection = DioramaProjection(origin: ZuriCityRenderer.origin)
            let centre = projection.local(longitude: Self.cityCentre.longitude, latitude: Self.cityCentre.latitude)
            let c = SIMD2<Float>(Float(centre.x), Float(centre.y))
            let mpp = Float(ZuriMercator.metresPerPoint(latitude: camera.latitude, zoom: zoom))
            let b = Float(camera.bearing * .pi / 180)
            let right = SIMD2<Float>(cos(b), -sin(b))
            let scale: Float = 1.7
            let total = Self.cityName.reduce(Float(0)) { $0 + (glyphs[$1]?.advance ?? 4) } * scale
            var cursor = -total / 2
            for ch in Self.cityName {
                let advance = (glyphs[ch]?.advance ?? 4) * scale
                if let g = glyphs[ch] {
                    let centreOffset = (cursor + advance / 2) * mpp
                    let cellPoints = Float(Self.cellSize) / 2 * scale
                    placed.append(ZuriLabelGlyph(centre: c + right * centreOffset, direction: right, size: SIMD2(cellPoints * mpp, cellPoints * mpp),
                                                 info: SIMD4(0, 2, born[-1] ?? clock, 0), uv: g.uv))
                }
                cursor += advance
            }
            nextBorn[-1] = born[-1] ?? clock
        }

        let maxClass = zoom >= 15.6 ? 5 : zoom >= 14.4 ? 4 : zoom >= 13.2 ? 2 : -1
        guard maxClass >= 0 else { commit(placed, born: nextBorn); return }

        // The ground in view, from a grid of screen points (plus a margin).
        var low = SIMD2<Float>(repeating: .greatestFiniteMagnitude), high = SIMD2<Float>(repeating: -.greatestFiniteMagnitude)
        let projection = DioramaProjection(origin: ZuriCityRenderer.origin)
        for row in 0...4 {
            for column in 0...4 {
                let p = CGPoint(x: width * Double(column) / 4, y: height * (0.08 + 0.92 * Double(row) / 4))
                guard let c = camera.coordinate(for: p, size: size) else { continue }
                let l = projection.local(longitude: c.longitude, latitude: c.latitude)
                let v = SIMD2<Float>(Float(l.x), Float(l.y))
                low = simd_min(low, v); high = simd_max(high, v)
            }
        }
        guard low.x < high.x else { commit(placed, born: nextBorn); return }
        let reach = Float(ZuriMercator.metresPerPoint(latitude: camera.latitude, zoom: zoom) * 60)
        low -= reach; high += reach

        // On-screen runs of each road: consecutive visible points with screen and ground distances along them.
        struct Run {
            var road: Int; var cls: Int
            var screen: [SIMD2<Double>] = []; var ground: [SIMD2<Float>] = []
            var along: [Float] = []; var cum: [Double] = []
            var length: Double { cum.last ?? 0 }
        }
        var runs: [Run] = []
        let inset = 12.0
        for (index, road) in roads.enumerated() where road.roadClass <= maxClass {
            let box = bounds[index]
            guard box.high.x >= low.x, box.low.x <= high.x, box.high.y >= low.y, box.low.y <= high.y else { continue }
            let lengths = groundLengths[index]
            var run = Run(road: index, cls: road.roadClass)
            func close() { if run.screen.count >= 2, run.length > 40 { runs.append(run) }; run = Run(road: index, cls: road.roadClass) }
            for (k, p) in road.points.enumerated() {
                if let s = screen(p), s.x > inset, s.y > inset, s.x < width - inset, s.y < height - inset {
                    run.cum.append((run.screen.last.map { simd_distance($0, s) } ?? 0) + (run.cum.last ?? 0))
                    run.screen.append(s); run.ground.append(p); run.along.append(lengths[k])
                } else { close() }
            }
            close()
        }
        // Major roads first; within a class, names already on screen keep priority, then the longest runs.
        runs.sort { a, b in
            let pa = anchors[a.road] != nil, pb = anchors[b.road] != nil
            if a.cls != b.cls { return a.cls < b.cls }
            if pa != pb { return pa }
            return a.length > b.length
        }

        // Collision grid in screen points; each glyph reserves its box plus a little air.
        let cellSize = 4.0
        let columns = Int(width / cellSize) + 1, rows = Int(height / cellSize) + 1
        var occupied = [Bool](repeating: false, count: columns * rows)
        var labelledAt: [Int: [SIMD2<Double>]] = [:]
        var nextAnchors: [Int: [Float]] = [:]
        var count = 0
        // New labels sit on a fixed ground grid along each road (spacing set per half zoom level), so a small pan
        // never moves them.
        let gridZoom = (zoom * 2).rounded(.down) / 2
        let spacing = Float(ZuriMercator.metresPerPoint(latitude: camera.latitude, zoom: gridZoom) * 380)
        typealias Sample = (screen: SIMD2<Double>, ground: SIMD2<Float>, groundDirection: SIMD2<Float>, metresPerPoint: Float, angle: Double)
        for run in runs {
            if count >= 60 { break }
            let road = roads[run.road]
            let text = Array(names[road.name])
            let emphasis: Float = run.cls <= 2 ? 1 : 0
            let pointScale = run.cls <= 2 ? 1.0 : 0.88
            let advances = text.map { Double(glyphs[$0]?.advance ?? 4) * pointScale * 1.02 }
            let textWidth = advances.reduce(0, +)
            guard run.length > textWidth + 24 else { continue }

            func sample(_ at: Double, flip: Bool) -> Sample {
                var k = 1
                while k < run.cum.count - 1 && run.cum[k] < at { k += 1 }
                let segment = max(run.cum[k] - run.cum[k - 1], 1e-6)
                let t = min(max((at - run.cum[k - 1]) / segment, 0), 1)
                let sp = run.screen[k - 1] + (run.screen[k] - run.screen[k - 1]) * t
                let ga = run.ground[k - 1], gb = run.ground[k]
                var gd = simd_normalize(gb - ga)
                var sd = run.screen[k] - run.screen[k - 1]
                if flip { gd = -gd; sd = -sd }
                return (sp, ga + (gb - ga) * Float(t), gd, simd_distance(ga, gb) / Float(segment), atan2(sd.y, sd.x))
            }
            // Ground distance along the road -> screen distance along the run.
            func screenAt(_ a: Float) -> Double? {
                guard let first = run.along.first, let last = run.along.last, a >= first, a <= last else { return nil }
                var k = 1
                while k < run.along.count - 1 && run.along[k] < a { k += 1 }
                let span = max(run.along[k] - run.along[k - 1], 1e-4)
                let t = Double((a - run.along[k - 1]) / span)
                return run.cum[k - 1] + (run.cum[k] - run.cum[k - 1]) * min(max(t, 0), 1)
            }
            let margin = textWidth / 2 + 12
            var options: [Float] = (anchors[run.road] ?? []).filter { a in screenAt(a).map { $0 >= margin && $0 <= run.length - margin } ?? false }
            if let first = run.along.first, let last = run.along.last, spacing > 0 {
                let middle = Double(run.length / 2)
                var grid: [(Float, Double)] = []
                var a = (first / spacing).rounded(.up) * spacing
                while a <= last {
                    if let s = screenAt(a), s >= margin, s <= run.length - margin { grid.append((a, abs(s - middle))) }
                    a += spacing
                    if grid.count > 24 { break }
                }
                // No grid point fits on a short visible stretch: fall back to its centre, snapped to 5 m.
                if grid.isEmpty, run.length > textWidth + 24, let s0 = run.along.first, let s1 = run.along.last {
                    grid.append((((s0 + s1) / 2 / 5).rounded() * 5, 0))
                }
                options += grid.sorted { $0.1 < $1.1 }.map(\.0)
            }
            var placedOnRun = 0
            for anchor in options {
                if placedOnRun >= 2 || count >= 60 { break }
                guard let c = screenAt(anchor) else { continue }
                let centre = sample(c, flip: false)
                if let previous = labelledAt[road.name], previous.contains(where: { simd_distance($0, centre.screen) < 280 }) { continue }
                // Reads left to right: if the road heads left at the label, lay the text out backwards.
                let ahead = sample(min(c + 4, run.length), flip: false).screen, behind = sample(max(c - 4, 0), flip: false).screen
                let flip = ahead.x < behind.x
                var samples: [Sample] = []
                var cursor = -textWidth / 2
                var smooth = true
                var totalTurn = 0.0
                for advance in advances {
                    let offset = cursor + advance / 2
                    let s = sample(flip ? c - offset : c + offset, flip: flip)
                    if let previous = samples.last {
                        var turn = abs(s.angle - previous.angle)
                        if turn > .pi { turn = 2 * .pi - turn }
                        totalTurn += turn
                        if turn > 0.22 || totalTurn > 0.7 { smooth = false; break }
                    }
                    samples.append(s)
                    cursor += advance
                }
                guard smooth, samples.count == text.count else { continue }
                var cells: [Int] = []
                var free = true
                let half = SIMD2<Double>(6.5, 7.0) * pointScale
                for (k, s) in samples.enumerated() {
                    let w = max(advances[k] / 2 + 1.5, half.x)
                    let x0 = max(Int((s.screen.x - w) / cellSize), 0), x1 = min(Int((s.screen.x + w) / cellSize), columns - 1)
                    let y0 = max(Int((s.screen.y - half.y) / cellSize), 0), y1 = min(Int((s.screen.y + half.y) / cellSize), rows - 1)
                    guard x0 <= x1, y0 <= y1 else { free = false; break }
                    for y in y0...y1 { for x in x0...x1 { let i = y * columns + x; if occupied[i] { free = false; break }; cells.append(i) } }
                    if !free { break }
                }
                guard free else { continue }
                for i in cells { occupied[i] = true }
                labelledAt[road.name, default: []].append(centre.screen)
                nextAnchors[run.road, default: []].append(anchor)
                let key = run.road &* 4099 &+ Int(anchor)
                let appeared = born[key] ?? clock
                nextBorn[key] = appeared
                for (k, ch) in text.enumerated() {
                    guard let g = glyphs[ch] else { continue }
                    let s = samples[k]
                    let side = Float(Self.cellSize) / 2 * Float(pointScale) * s.metresPerPoint
                    // Each letter stands on the same ground as the overview roads and the baked tiles.
                    let groundHeight = ZuriGroundHeights.shared.height(local: s.ground)
                    placed.append(ZuriLabelGlyph(centre: s.ground, direction: s.groundDirection, size: SIMD2(side, side),
                                                 info: SIMD4(groundHeight, emphasis, appeared, 0), uv: g.uv))
                }
                count += 1
                placedOnRun += 1
            }
        }
        anchors = nextAnchors
        commit(placed, born: nextBorn)
    }

    private func commit(_ placed: [ZuriLabelGlyph], born nextBorn: [Int: Float]) {
        born = nextBorn
        glyphCount = placed.count
        guard !placed.isEmpty else { return }
        let length = placed.count * MemoryLayout<ZuriLabelGlyph>.stride
        if let buffer = glyphBuffer, buffer.length >= length {
            buffer.contents().copyMemory(from: placed, byteCount: length)
        } else {
            glyphBuffer = device.makeBuffer(bytes: placed, length: max(length, 64 * 1024))
        }
    }

    // MARK: Drawing

    public func draw(_ encoder: MTLRenderCommandEncoder, camera: ZuriCamera, size: CGSize, night: Bool) {
        guard glyphCount > 0, let pipeline, let atlas, let glyphBuffer, camera.zoom >= 6.0 else { return }
        let frame = camera.frame(size: size)
        let transform = frame.transform(origin: ZuriCityRenderer.origin)
        let eye = frame.eye(transform: transform, origin: ZuriCityRenderer.origin).position
        let m = camera.matrices(size: size)
        var u = ZuriCityUniforms()
        u.transform = DioramaFrame.float(transform)
        u.eye = SIMD4(eye, Float(m.distance))
        let cityFade = Float(min(max((camera.zoom - 6.3) / 0.6, 0), 1) * min(max((11.2 - camera.zoom) / 0.8, 0), 1))
        u.params = SIMD4(Float(m.metresPerPoint), Float(camera.zoom), night ? 1 : 0, Float(CACurrentMediaTime() - epoch))
        u.fades = SIMD4(cityFade, Float(Self.fadeIn), 0, 0)
        encoder.pushDebugGroup("Zuri street names")
        encoder.setRenderPipelineState(pipeline)
        encoder.setDepthStencilState(depthState)
        encoder.setCullMode(.none)
        encoder.setDepthBias(-2, slopeScale: -2, clamp: 0)
        encoder.setVertexBytes(&u, length: MemoryLayout<ZuriCityUniforms>.stride, index: 1)
        encoder.setVertexBuffer(glyphBuffer, offset: 0, index: 2)
        encoder.setFragmentTexture(atlas, index: 0)
        encoder.setFragmentSamplerState(sampler, index: 0)
        // Two passes: every halo first, then every letter, so one glyph's halo never paints over its neighbour.
        for pass in 0..<2 {
            u.fades.z = Float(pass)
            encoder.setFragmentBytes(&u, length: MemoryLayout<ZuriCityUniforms>.stride, index: 0)
            encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4, instanceCount: glyphCount)
        }
        encoder.setDepthBias(0, slopeScale: 0, clamp: 0)
        encoder.popDebugGroup()
    }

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
    };

    struct LabelGlyph { float2 centre; float2 direction; float2 size; float4 info; float4 uv; };
    struct LabelOut { float4 position [[position]]; float2 uv; float emphasis [[flat]]; float alpha [[flat]]; };

    vertex LabelOut zuriLabelVertex(uint vid [[vertex_id]], uint iid [[instance_id]], constant CityUniforms &u [[buffer(1)]],
                                    const device LabelGlyph *glyphs [[buffer(2)]]) {
        LabelGlyph g = glyphs[iid];
        float2 corner = float2(float(vid & 1u), float((vid >> 1) & 1u));   // 0..1
        float2 d = normalize(g.direction);
        float2 up = float2(-d.y, d.x);
        float2 offset = d * (corner.x - 0.5) * g.size.x + up * (0.5 - corner.y) * g.size.y;
        float lift = g.info.y > 1.5 ? 40.0 : 0.6;
        float3 world = float3(g.centre + offset, g.info.x + lift);
        LabelOut o;
        o.position = u.transform * float4(world, 1.0);
        o.uv = float2(mix(g.uv.x, g.uv.z, corner.x), mix(g.uv.y, g.uv.w, corner.y));
        o.emphasis = g.info.y;
        float age = saturate((u.params.w - g.info.z) / max(u.fades.y, 0.01));
        float dist = length(world - u.eye.xyz);
        float far = 1.0 - smoothstep(u.eye.w * 3.5, u.eye.w * 7.0, dist);
        o.alpha = age * (g.info.y > 1.5 ? u.fades.x : far);
        return o;
    }

    fragment float4 zuriLabelFragment(LabelOut in [[stage_in]], constant CityUniforms &u [[buffer(0)]],
                                      texture2d<float> atlas [[texture(0)]], sampler s [[sampler(0)]]) {
        float2 t = atlas.sample(s, in.uv).rg;
        bool night = u.params.z > 0.5;
        float3 ink, halo;
        if (in.emphasis > 1.5) {
            ink = night ? float3(1.0, 0.86, 0.66) : float3(0.36, 0.33, 0.44);
            halo = night ? float3(0.06, 0.09, 0.20) : float3(0.98, 0.96, 0.93);
        } else if (in.emphasis > 0.5) {
            ink = night ? float3(0.98, 0.93, 0.86) : float3(0.33, 0.31, 0.38);
            halo = night ? float3(0.09, 0.11, 0.22) : float3(0.99, 0.97, 0.94);
        } else {
            ink = night ? float3(0.86, 0.85, 0.92) : float3(0.42, 0.40, 0.47);
            halo = night ? float3(0.10, 0.12, 0.22) : float3(0.97, 0.95, 0.92);
        }
        // Crisp letters: the edge is sharpened to about one screen pixel at any size.
        float fw = max(fwidth(t.r), 1e-3);
        float fill = smoothstep(0.5 - fw, 0.5 + fw, t.r);
        float hw = max(fwidth(t.g), 1e-3);
        float edge = smoothstep(0.32 - hw, 0.32 + hw, t.g) * 0.9;
        if (u.fades.z < 0.5) {
            float a = edge * in.alpha;
            return float4(halo * a, a);
        }
        float a = fill * in.alpha;
        return float4(ink * a, a);
    }
    """
}
