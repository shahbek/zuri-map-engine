import Foundation

/// Reads the shipped overview city `dar_city.zcd2` (columnar, Morton-sorted, delta + varint, xz;
/// written by `tools/zuri-city/pack_zcd2.py`) and rebuilds the ZCD1 body that `ZuriCityRenderer`
/// parses. The rebuild is mirrored byte for byte by `rebuild_zcd1_body` in the packer, which checks it
/// against the source on every pack. Roads, houses and blocks come back in spatial order rather than
/// the writer's order; the renderer regroups them into cells, so order carries no meaning.
///
/// File: "ZCD2" | u32 version (2) | u32 rawBytes | u32 reserved | xz body
/// Body: u32 nColumns, per column: u8 nameLen, name, u8 type, u32 count, u32 byteLen, bytes
/// Types: 0 raw, 1 u8, 2 uvarint (LEB128), 3 zigzag varint, 4 i16 LE
public nonisolated enum ZuriCityZCD2 {
    private struct Column { let type: UInt8; let count: Int; let start: Int; let length: Int }

    public static func zcd1Body(from file: Data) -> [UInt8]? {
        guard file.count > 16, file.prefix(4) == Data("ZCD2".utf8) else { return nil }
        let header = [UInt8](file.prefix(16))
        let rawBytes = Int(header[8]) | Int(header[9]) << 8 | Int(header[10]) << 16 | Int(header[11]) << 24
        guard let decoded = try? (file.subdata(in: 16..<file.count) as NSData).decompressed(using: .lzma) as Data,
              decoded.count == rawBytes else { return nil }
        let body = [UInt8](decoded)

        func u32(_ p: Int) -> Int { Int(body[p]) | Int(body[p + 1]) << 8 | Int(body[p + 2]) << 16 | Int(body[p + 3]) << 24 }
        var columns: [String: Column] = [:]
        var p = 4
        for _ in 0..<u32(0) {
            guard p < body.count else { return nil }
            let nameLength = Int(body[p]); p += 1
            let name = String(decoding: body[p..<p + nameLength], as: UTF8.self); p += nameLength
            let type = body[p]; p += 1
            let count = u32(p), length = u32(p + 4); p += 8
            guard p + length <= body.count else { return nil }
            columns[name] = Column(type: type, count: count, start: p, length: length)
            p += length
        }

        func raw(_ name: String) -> ArraySlice<UInt8>? {
            guard let c = columns[name] else { return nil }
            return body[c.start..<c.start + c.length]
        }
        func ints(_ name: String) -> [Int]? {
            guard let c = columns[name] else { return nil }
            var out = [Int](repeating: 0, count: c.count)
            var q = c.start
            switch c.type {
            case 1:
                for i in 0..<c.count { out[i] = Int(body[q + i]) }
            case 4:
                for i in 0..<c.count { out[i] = Int(Int16(bitPattern: UInt16(body[q + 2 * i]) | UInt16(body[q + 2 * i + 1]) << 8)) }
            case 2, 3:
                let end = c.start + c.length
                for i in 0..<c.count {
                    var v: UInt64 = 0, shift: UInt64 = 0
                    while true {
                        guard q < end else { return nil }
                        let byte = body[q]; q += 1
                        v |= UInt64(byte & 0x7F) << shift
                        if byte < 0x80 { break }
                        shift += 7
                    }
                    out[i] = c.type == 2 ? Int(truncatingIfNeeded: v) : Int(truncatingIfNeeded: Int64(v >> 1) ^ -Int64(v & 1))
                }
            default:
                return nil
            }
            return out
        }

        var out: [UInt8] = []
        out.reserveCapacity(7_000_000)
        func put8(_ v: Int) { out.append(UInt8(truncatingIfNeeded: v)) }
        func put16(_ v: Int) { out.append(UInt8(truncatingIfNeeded: v)); out.append(UInt8(truncatingIfNeeded: v >> 8)) }
        func put32(_ v: Int) { put16(v); put16(v >> 16) }

        guard let origin = raw("origin"), let names = raw("names"), let nameColumn = columns["names"],
              let kinds = ints("area.kind"), let nvs = ints("area.nv"), let nis = ints("area.ni"),
              let adx = ints("area.dx"), let ady = ints("area.dy"), let adi = ints("area.didx"),
              let rcls = ints("road.cls"), let rflags = ints("road.flags"), let rname = ints("road.name"), let rn = ints("road.n"),
              let rx0 = ints("road.x0"), let ry0 = ints("road.y0"), let rdx = ints("road.dx"), let rdy = ints("road.dy"),
              let hx = ints("house.x"), let hy = ints("house.y"), let hsx = ints("house.sx"), let hsy = ints("house.sy"),
              let hangle = ints("house.angle"), let hh = ints("house.h"), let hhue = ints("house.hue"),
              let bh = ints("block.h"), let bstyle = ints("block.style"), let bnv = ints("block.nv"), let bnt = ints("block.nt"),
              let bx0 = ints("block.x0"), let by0 = ints("block.y0"), let bdx = ints("block.dx"), let bdy = ints("block.dy"),
              let btris = raw("block.tris") else { return nil }

        out.append(contentsOf: origin)
        put32(nameColumn.count)
        out.append(contentsOf: names)

        // Areas: drawing order kept, vertex and index deltas restart per area.
        put32(kinds.count)
        var vi = 0, ii = 0
        for a in 0..<kinds.count {
            put8(kinds[a]); put32(nvs[a]); put32(nis[a])
            var x = 0, y = 0
            for j in 0..<nvs[a] { x += adx[vi + j]; y += ady[vi + j]; put16(x); put16(y) }
            vi += nvs[a]
            var t = 0
            for j in 0..<nis[a] { t += adi[ii + j]; put32(t) }
            ii += nis[a]
        }

        // Roads: first point delta-coded road to road, then points along the road.
        put32(rcls.count)
        var px = 0, py = 0, pi = 0
        for j in 0..<rcls.count {
            px += rx0[j]; py += ry0[j]
            put8(rcls[j]); put8(rflags[j]); put16(rname[j] - 1); put16(rn[j])
            var x = px, y = py
            put16(x); put16(y)
            for q in 0..<max(rn[j] - 1, 0) { x += rdx[pi + q]; y += rdy[pi + q]; put16(x); put16(y) }
            pi += max(rn[j] - 1, 0)
        }

        // Houses: 7 x 16-bit fields.
        put32(hx.count)
        var cx = 0, cy = 0
        for j in 0..<hx.count {
            cx += hx[j]; cy += hy[j]
            put16(cx); put16(cy); put16(hsx[j]); put16(hsy[j]); put16(hangle[j]); put16(hh[j]); put16(hhue[j])
        }

        // Blocks: footprint + roof triangles.
        put32(bh.count)
        px = 0; py = 0
        var bvi = 0, ti = btris.startIndex
        for j in 0..<bh.count {
            px += bx0[j]; py += by0[j]
            put16(bh[j]); put8(bstyle[j]); put8(bnv[j]); put16(bnt[j])
            var x = px, y = py
            put16(x); put16(y)
            for q in 0..<max(bnv[j] - 1, 0) { x += bdx[bvi + q]; y += bdy[bvi + q]; put16(x); put16(y) }
            bvi += max(bnv[j] - 1, 0)
            let n = bnt[j] * 3
            guard ti + n <= btris.endIndex else { return nil }
            out.append(contentsOf: btris[ti..<ti + n]); ti += n
        }
        return out
    }
}
