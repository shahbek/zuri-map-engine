import Foundation

/// Surface pattern, decal, shadow, and band-limited terrain/asphalt PBR MSL helpers
/// interpolated into `DioramaBakedShader.source`.
public nonisolated enum DioramaBakedMaterials {
    public static let msl = """
    static void bakedPattern(float pat, float3 p, thread float3 &N, float3 F, float4 bev, thread float3 &a, float mpp = 0.05, bool darWall = false) {
        bool richWall = pat >= 74.0 && pat <= 79.0;
        if (pat < 0.5 || pat == 12.0 || pat == 25.0 || pat == 26.0 || (pat >= 33.0 && pat <= 34.0) || (pat >= 37.0 && !richWall && pat != 41.0 && pat != 42.0 && pat != 43.0 && pat != 44.0 && pat != 45.0 && pat != 63.0 && !(darWall && (pat == 55.0 || pat == 56.0)))) return;
        float3 T = abs(F.z) > 0.999 ? float3(1, 0, 0) : normalize(cross(float3(0, 0, 1), F));
        float u = bev.y > 0.0 ? bev.x : dot(p, T);
        float v = bev.y > 0.0 ? bev.w : p.z;
        float3 S = cross(F, T);
        float s = dot(p, S);
        int id = int(pat + 0.5);
        switch (id) {
        case 1: case 14: {
            // Rusticated plinth / dressed stone blocks: two-hash mineral tint, two-scale stone wear,
            // pale sandy lime mortar and 4-edge chamfered block cushioning.
            float bh = id == 1 ? 0.8 : 0.9, bw = id == 1 ? 1.7 : 2.0;
            float row = floor(v / bh), x = u / bw + 0.5 * fmod(row, 2.0);
            float fade = 1.0 - smoothstep(0.08, 0.28, max(fwidth(v / bh), fwidth(x)));
            float mask = id == 1 ? (1.0 - smoothstep(3.5, 3.7, v)) : 1.0;
            float2 cell = float2(floor(x), row);
            float2 f = float2(fract(x), fract(v / bh)) - 0.5;
            float edge = min((0.5 - abs(f.x)) * bw, (0.5 - abs(f.y)) * bh);
            float mortar = (1.0 - smoothstep(0.022, 0.068, edge)) * fade * mask;
            float h1 = bakedHash(cell), h2 = bakedHash(cell + float2(17.0, 3.0));
            float3 stone = mix(float3(1.07, 1.01, 0.92), float3(0.90, 0.92, 0.96), h1) * (0.93 + 0.14 * h2);
            float wear = bakedWear(float2(u, v), 1.9, 0.34, 0.09, 0.06, 9.0);
            a *= mix(float3(1.0), stone * wear, fade * mask);
            a = mix(a, a * float3(0.72, 0.69, 0.63) + float3(0.05, 0.048, 0.04), mortar * 0.68);
            N = bakedCushion(N, T, S, f, 0.38 * fade * mask, 0.30, 0.50);
            break; }
        case 2: {
            float g = atan2(N.x, N.y);
            float wear = bakedWear(float2(g * 2.5, v), 1.8, 0.35, 0.07, 0.05, 4.0);
            a *= (0.90 + 0.10 * cos(g * 20.0)) * wear;
            N = normalize(N + T * (0.32 * sin(g * 20.0))); break; }
        case 3: case 4: {
            float bay = floor(u / 2.6), tier = floor(v / 4.4);
            float2 q = float2(fmod(fmod(u, 2.6) + 2.6, 2.6) - 1.3, fmod(fmod(v, 4.4) + 4.4, 4.4) - 0.6);
            float inside = bakedArch(q, 1.5, 2.2, id == 3);
            float rim = bakedArch(q, 1.75, 2.2, id == 3) * (1.0 - inside);
            float h1 = bakedHash(float2(bay, tier)), h2 = bakedHash(float2(bay + 17.0, tier + 3.0));
            float3 tone = mix(float3(1.04, 1.01, 0.96), float3(0.94, 0.95, 0.98), h1) * (0.96 + 0.08 * h2);
            float wear = bakedWear(float2(u, v), 1.6, 0.32, 0.07, 0.05, 6.0);
            a *= tone * wear;
            a = inside > 0.0 ? a * float3(0.79, 0.80, 0.84) : (rim > 0.0 ? a * float3(1.07, 1.05, 1.01) : a);
            if (rim > 0.0) {
                float2 rd = normalize(q - float2(0.0, 1.1) + float2(1e-4));
                N = normalize(N + (T * rd.x + S * rd.y) * 0.22);
            }
            break; }
        case 5: {
            // Swahili geometric ceramic mosaic tile: glazed two-hash hue shift, pale lime grout,
            // inlaid star motif and pillowed ceramic tile bevel.
            float2 q = float2(u, v) / 1.4;
            float tf = 1.0 - smoothstep(0.10, 0.34, max(fwidth(q.x), fwidth(q.y)));
            float2 cell = floor(q), f = fract(q) - 0.5;
            float d = min(abs(max(abs(f.x), abs(f.y)) - 0.28), abs((abs(f.x) + abs(f.y)) * 0.7071 - 0.28));
            float star = (1.0 - smoothstep(0.015, 0.04, d)) * tf;
            float edge = 0.5 - max(abs(f.x), abs(f.y));
            float grout = (1.0 - smoothstep(0.015, 0.042, edge)) * tf;
            float h1 = bakedHash(cell), h2 = bakedHash(cell + float2(17.0, 3.0));
            float3 glaze = mix(float3(1.09, 1.02, 0.92), float3(0.88, 0.94, 1.06), h1) * (0.94 + 0.12 * h2);
            float wear = bakedWear(float2(u, v), 2.5, 0.40, 0.07, 0.04, 6.0);
            float3 inlay = a * float3(0.74, 0.82, 0.88) + float3(0.07, 0.10, 0.12);
            a = mix(a * mix(float3(1.0), glaze * wear, tf), inlay, star * 0.78);
            a = mix(a, float3(0.55, 0.52, 0.46), grout * 0.72);
            N = bakedCushion(N, T, S, f, 0.30 * tf, 0.30, 0.50);
            float2 rdir = f / (length(f) + 1e-4);
            N = normalize(N + (T * rdir.x + S * rdir.y) * (0.16 * star));
            break; }
        case 63: {
            // Broad overlapping hand-floated lime coats with warm/cool pigment drift and soft float relief.
            float mf = 1.0 - smoothstep(0.06, 0.22, length(fwidth(float2(u, v))));
            float swirl = bakedSoft(float2(u * 0.78 + v * 0.23, v * 1.7));
            float3 coat = mix(float3(1.04, 1.005, 0.955), float3(0.95, 0.96, 0.985), swirl);
            float wear = bakedWear(float2(u, v), 2.6, 0.34, 0.06, 0.04, 5.0);
            a *= mix(float3(1.0), coat * wear, mf);
            float h0 = bakedSoft(float2(u * 1.6 + v * 0.45, v * 2.4));
            float hx = bakedSoft(float2((u + 0.08) * 1.6 + v * 0.45, v * 2.4));
            float hy = bakedSoft(float2(u * 1.6 + (v + 0.08) * 0.45, (v + 0.08) * 2.4));
            N = normalize(N + T * ((h0 - hx) * 0.38 * mf) + S * ((h0 - hy) * 0.38 * mf));
            break; }
        case 56: {
            // 1930s rendered wall: limewash gone thin, rain streaks from each sill line,
            // and patches of the grey render showing through. Pigment only.
            float row = floor(v / 3.2);
            float streak = smoothstep(0.62, 0.9, bakedNoise(float2(u * 1.4, row * 6.0))) * (1.0 - fract(v / 3.2));
            float worn = smoothstep(0.4, 0.78, bakedFbm(float2(u, v) * 0.22));
            float lime = smoothstep(0.72, 0.9, bakedNoise(float2(u * 0.7, v * 0.9)));
            float l = dot(a, float3(0.2126, 0.7152, 0.0722));
            a = mix(a, a * float3(0.9, 0.88, 0.82), worn * 0.45);
            a = mix(a, float3(l * 0.72, l * 0.7, l * 0.66), lime * 0.35);
            a *= 1.0 - 0.16 * streak;
            a *= 0.96 + 0.06 * bakedNoise(float2(u, v) * 2.0);
            break; }
        case 55: {
            // Board-formed concrete: staggered timber shuttering boards with per-board warm/cool
            // batch tint, wood-grain transfer, mineral blotches, cushioned board seams and recessed ties.
            float board = 0.4;
            float row = floor(v / board);
            float fy = fract(v / board);
            float bx = u / 2.2 + 0.35 * fmod(row, 2.0);
            float col = floor(bx);
            float fx = fract(bx) - 0.5;
            float fade = 1.0 - smoothstep(0.08, 0.28, max(fwidth(v / board), fwidth(bx)));
            float seam = 1.0 - smoothstep(0.01, 0.03, min(fy, 1.0 - fy));
            float butt = 1.0 - smoothstep(0.008, 0.024, (0.5 - abs(fx)) * 2.2);
            float joint = max(seam, butt * 0.75) * fade;
            float h1 = bakedHash(float2(col, row)), h2 = bakedHash(float2(col + 17.0, row + 3.0));
            float3 castTone = mix(float3(1.06, 1.03, 0.97), float3(0.92, 0.94, 0.97), h1) * (0.93 + 0.14 * h2);
            float grain = 0.95 + 0.09 * bakedSoft(float2(u * 2.2, v * 11.0 + row * 1.7));
            float blot = 1.0 - 0.07 * smoothstep(0.52, 0.80, bakedSoft(float2(u, v) * 0.45 + 9.0));
            float2 cell = fract(float2(u / 1.5, v / (board * 5.0))) - 0.5;
            float tie = (1.0 - smoothstep(0.035, 0.06, length(cell))) * fade;
            a *= mix(float3(1.0), castTone * (grain * blot), fade);
            a = mix(a, a * float3(0.66, 0.65, 0.62), joint * 0.62);
            a = mix(a, a * 0.55, tie * 0.40);
            N = bakedCushion(N, T, S, float2(fx * 0.45, fy - 0.5), 0.28 * fade, 0.28, 0.50);
            N = normalize(N - (T * cell.x + S * cell.y) * (tie * 2.2));
            break; }
        case 9: {
            // Bare earth: gentle soft relief and low-contrast patches (no square value-noise cells).
            float h0 = bakedSoftFbm(p.xy * 0.12), hx = bakedSoftFbm((p.xy + float2(0.5, 0)) * 0.12), hy = bakedSoftFbm((p.xy + float2(0, 0.5)) * 0.12);
            N = normalize(N + float3((h0 - hx) * 1.6, (h0 - hy) * 1.6, 0.0));
            a *= (0.95 + 0.1 * bakedSoftFbm(p.xy * 0.22)) * (0.97 + 0.06 * bakedSoft(p.xy * 2.3)); break; }
        case 10: {
            // 2026-12-10: Handled in the unified band-limited PBR asphalt pass below (zuriAsphaltEval)
            // so roads have smooth mineral aggregate and micro-normals with zero square-pixel noise.
            break; }
        case 11: a *= fmod(floor(p.x / 5.0) + floor(p.y / 5.0) + 1000.0, 2.0) > 0.5 ? 1.05 : 0.95; break;
        case 13: {
            // Kiln-fired running-bond brick: warm-russet to plum-brown per-brick hash, weathered
            // mineral patina, recessed pale lime mortar and 4-edge pillowed bevel on N.
            float row = floor(v / 0.5), x = u / 1.0 + 0.5 * fmod(row, 2.0);
            float fade = 1.0 - smoothstep(0.08, 0.28, max(fwidth(v / 0.5), fwidth(x)));
            float2 cell = float2(floor(x), row);
            float2 f = float2(fract(x), fract(v / 0.5)) - 0.5;
            float edge = min((0.5 - abs(f.x)) * 1.0, (0.5 - abs(f.y)) * 0.5);
            float mortar = (1.0 - smoothstep(0.014, 0.042, edge)) * fade;
            float h1 = bakedHash(cell), h2 = bakedHash(cell + float2(17.0, 3.0));
            float3 kiln = mix(float3(1.12, 0.95, 0.85), float3(0.82, 0.76, 0.80), h1) * (0.91 + 0.18 * h2);
            float wear = bakedWear(float2(u, v), 2.8, 0.40, 0.09, 0.06, 5.0);
            a *= mix(float3(1.0), kiln * wear, fade);
            a = mix(a, float3(0.50, 0.47, 0.42), mortar * 0.72);
            N = bakedCushion(N, T, S, f, 0.36 * fade, 0.28, 0.50);
            break; }
        case 15: {
            float ff = 1.0 - smoothstep(0.06, 0.22, length(fwidth(p.xy)));
            float leaf = bakedSoft(float2(p.x * 5.5, p.z * 5.5 + p.y * 2.5));
            float dapple = bakedSoft(float2(p.x * 1.4, p.y * 1.4 + p.z * 0.8));
            float3 tint = mix(float3(0.90, 0.96, 0.94), float3(1.09, 1.04, 0.91), leaf * 0.65 + dapple * 0.35);
            a *= mix(float3(1.0), tint, ff);
            N = normalize(N + (T * (leaf - 0.5) + S * (dapple - 0.5)) * (0.16 * ff));
            break; }
        case 16: {
            float az = atan2(N.x, N.y);
            float strip = az * 5.2;
            float h1 = bakedHash(float2(floor(strip), floor(p.z * 0.7)));
            float ridge = bakedSoft(float2(strip * 1.6, p.z * 0.9));
            float3 bark = mix(float3(1.08, 0.98, 0.88), float3(0.84, 0.87, 0.89), h1 * 0.55 + ridge * 0.45);
            float fissure = 1.0 - smoothstep(0.0, 0.22, abs(fract(strip + (ridge - 0.5) * 0.35) - 0.5));
            a *= bark * (0.86 + 0.16 * ridge);
            a = mix(a, a * float3(0.55, 0.50, 0.46), fissure * 0.45);
            N = normalize(N + T * ((ridge - 0.5) * 0.32));
            break; }
        case 17: {
            // Pitted coral limestone (2026-11-15, rev 2): triplanar, three fixed world planes blended
            // by the normal. The earlier along-the-face frame was built from the normal's horizontal
            // part, which flips from pixel to pixel on near-flat lips and drew barcode stripes. Lower
            // pit and grain frequencies, faded harder with distance.
            float3 w = pow(abs(N), float3(4.0));
            w /= (w.x + w.y + w.z + 1e-5);
            float3 lx = bakedRockLayer(p.yz);              // always evaluated: fwidth needs uniform flow
            float3 ly = bakedRockLayer(p.xz + 11.7);
            float3 lz = bakedRockLayer(p.xy + 23.1);
            a *= lx.x * w.x + ly.x * w.y + lz.x * w.z;
            float3 bump = w.x * float3(0, lx.y, lx.z) + w.y * float3(ly.y, 0, ly.z) + w.z * float3(lz.y, lz.z, 0);
            N = normalize(N + bump); break; }
        case 18: {
            // Staggered timber planks with per-plank heartwood/teak variation, stretched grain and bevelled seams.
            float bh = 0.4;
            float row = floor(v / bh), fy = fract(v / bh);
            float bx = u / 2.8 + 0.41 * fmod(row, 3.0);
            float fade = 1.0 - smoothstep(0.08, 0.28, max(fwidth(v / bh), fwidth(bx)));
            float col = floor(bx), fx = fract(bx) - 0.5;
            float lap = 1.0 - smoothstep(0.0, 0.12, min(fy, 1.0 - fy));
            float butt = 1.0 - smoothstep(0.008, 0.024, (0.5 - abs(fx)) * 2.8);
            float seam = max(lap, butt * 0.75) * fade;
            float h1 = bakedHash(float2(col, row)), h2 = bakedHash(float2(col + 17.0, row + 3.0));
            float3 wood = mix(float3(1.11, 0.99, 0.87), float3(0.85, 0.81, 0.79), h1) * (0.91 + 0.18 * h2);
            float grain = 0.94 + 0.10 * bakedSoft(float2(u * 0.9, v * 10.0 + row * 3.1))
                        - 0.06 * smoothstep(0.54, 0.82, bakedSoft(float2(u, v) * 0.38 + 4.0));
            a *= mix(float3(1.0), wood * grain, fade);
            a = mix(a, a * float3(0.48, 0.42, 0.36), seam * 0.62);
            N = normalize(N + S * (0.26 * (fy - 0.5) * fade) + T * (0.18 * fx * (1.0 - smoothstep(0.42, 0.50, abs(fx))) * fade));
            break; }
        case 19: {
            float g = atan2(N.x, N.y) / 6.2832 * 20.0;
            float gore = floor(g), f = fract(g) - 0.5;
            float k = 1.0 - smoothstep(0.0, 0.065, abs(f));
            float h1 = bakedHash(float2(gore, 3.0));
            float3 tint = mix(float3(1.04, 1.01, 0.96), float3(0.94, 0.96, 1.00), h1);
            float wear = bakedWear(float2(g * 0.6, p.z), 1.4, 0.35, 0.07, 0.05, 3.0);
            a *= tint * wear;
            a = mix(a, a * float3(0.68, 0.66, 0.64), k * 0.55);
            float cush = 1.0 - smoothstep(0.32, 0.50, abs(f));
            N = normalize(N + T * (0.26 * f * (1.0 - cush)));
            break; }
        case 21: {
            // Hand-trowelled Swahili stucco: warm/cool mineral drift, two-scale wear and subtle trowel relief.
            float mf = 1.0 - smoothstep(0.06, 0.24, length(fwidth(float2(u, v))));
            float swirl = bakedSoft(float2(u * 0.72 + v * 0.24, v * 1.45 - u * 0.18));
            float3 tint = mix(float3(1.045, 1.005, 0.95), float3(0.945, 0.955, 0.98), swirl);
            float wear = bakedWear(float2(u, v), 3.2, 0.32, 0.07, 0.05, 5.1);
            a *= mix(float3(1.0), tint * wear, mf);
            float h0 = bakedSoft(float2(u * 1.8 + v * 0.55, v * 2.6));
            float hx = bakedSoft(float2((u + 0.08) * 1.8 + v * 0.55, v * 2.6));
            float hy = bakedSoft(float2(u * 1.8 + (v + 0.08) * 0.55, (v + 0.08) * 2.6));
            N = normalize(N + T * ((h0 - hx) * 0.42 * mf) + S * ((h0 - hy) * 0.42 * mf));
            break; }
        case 23: {
            // Cement breeze blocks: warm-grey to cool-ash batch shift, damp wear, sandy grey mortar & chamfered edge.
            float row = floor(v / 0.45), x = u / 0.9 + 0.5 * fmod(row, 2.0);
            float bf = 1.0 - smoothstep(0.06, 0.22, max(fwidth(v / 0.45), fwidth(x)));
            float2 cell = float2(floor(x), row);
            float2 f = float2(fract(x), fract(v / 0.45)) - 0.5;
            float edge = min((0.5 - abs(f.x)) * 0.9, (0.5 - abs(f.y)) * 0.45);
            float mortar = (1.0 - smoothstep(0.015, 0.044, edge)) * bf + 0.06 * (1.0 - bf);
            float h1 = bakedHash(cell), h2 = bakedHash(cell + float2(17.0, 3.0));
            float3 blk = mix(float3(1.05, 1.03, 0.98), float3(0.92, 0.94, 0.98), h1) * (0.91 + 0.18 * h2);
            float wear = bakedWear(float2(u, v), 3.0, 0.42, 0.10, 0.07, 6.0);
            a *= mix(float3(0.99), blk * wear, bf);
            a = mix(a, a * float3(0.74, 0.72, 0.69) + float3(0.05, 0.05, 0.045), mortar * 0.72);
            N = bakedCushion(N, T, S, f, 0.30 * bf, 0.31, 0.50);
            break; }
        case 24: {
            // Mullions only: the floor slab bands are real geometry at the tower's own floor height
            // (a 4 m shader transom beside them read as doubled lines).
            float mm = bakedMullion(u / 1.5);
            a *= 0.9 + 0.25 * saturate(v / 120.0);
            a = mix(a, a * 0.6 + 0.35, mm); break; }
        case 27: {
            // Graded Tanzanian laterite dirt road: broad damp/packed earth patches, subtle dusty
            // shoulder variation, and crisp anti-aliased laterite pebble grain without distant shimmer.
            float macro = bakedFbm2(p.xy * 0.11);
            float track = bakedSoft(p.xy * 0.42 + float2(macro * 1.4, -macro * 0.9));
            float gf = 1.0 - smoothstep(0.08, 0.28, length(fwidth(p.xy)));
            float grit = (bakedNoise(p.xy * 4.5) - 0.5) * 0.11 * gf;
            float3 packed = a * float3(0.92, 0.87, 0.82);
            float3 dusty  = a * float3(1.08, 1.05, 0.99);
            a = mix(packed, dusty, smoothstep(0.28, 0.76, macro * 0.65 + track * 0.35));
            a *= 1.0 + grit;
            N = normalize(N + float3((bakedNoise(p.xy * 3.1) - 0.5), (bakedNoise(p.xy * 3.1 + 7.3) - 0.5), 0.0) * (0.09 * gf));
            break; }
        case 28: {
            // Sidewalk & courtyard pavers (Slipway terracotta sister): warm-buff to cool-stone
            // two-hash slab tint, two-scale foot-traffic wear, recessed sandy grout & pillowed bevel.
            float row = floor(p.y / 0.8), x = p.x / 1.2 + 0.5 * fmod(row, 2.0);
            float pf = 1.0 - smoothstep(0.08, 0.28, max(fwidth(p.y / 0.8), fwidth(x)));
            float2 cell = float2(floor(x), row);
            float2 f = float2(fract(x), fract(p.y / 0.8)) - 0.5;
            float edge = min((0.5 - abs(f.x)) * 1.2, (0.5 - abs(f.y)) * 0.8);
            float grout = (1.0 - smoothstep(0.016, 0.044, edge)) * pf;
            float h1 = bakedHash(cell), h2 = bakedHash(cell + float2(17.0, 3.0));
            float3 slab = mix(float3(1.07, 1.02, 0.94), float3(0.92, 0.94, 0.98), h1) * (0.93 + 0.14 * h2);
            float wear = bakedWear(p.xy, 2.4, 0.38, 0.09, 0.06, 7.0);
            a *= mix(float3(1.0), slab * wear, pf);
            a = mix(a, a * float3(0.62, 0.59, 0.53) + float3(0.07, 0.065, 0.055), grout * 0.72);
            N = bakedCushion(N, float3(1, 0, 0), float3(0, 1, 0), f, 0.34 * pf, 0.30, 0.50);
            break; }
        case 29: {
            // Wind-rippled coral sand: warm crest / cool trough tint shift, fine shell grain & smooth ripple normal.
            float sf = 1.0 - smoothstep(0.08, 0.30, length(fwidth(p.xy)));
            float warp = bakedSoft(p.xy * 0.45) * 3.2;
            float ph = p.x * 3.6 + p.y * 1.6 + warp;
            float crest = smoothstep(-0.5, 0.7, sin(ph));
            float3 tint = mix(float3(0.95, 0.93, 0.91), float3(1.05, 1.02, 0.97), crest);
            float grain = bakedWear(p.xy, 6.5, 0.35, 0.08, 0.04, 5.0);
            a *= mix(float3(1.0), tint * grain, sf);
            float drip = cos(ph) * sf;
            N = normalize(N + float3(0.08 * drip, 0.036 * drip, 0.0));
            break; }
        case 30: {
            // Golf play, told apart by the mapped colour (green brightest, then tee, then fairway):
            // fairways in broad soft mowing bands with a faint cross-cut, tees in a tight checker,
            // greens finely striped and smooth; a fine sward grain under all of it. Soft bands (sin),
            // so the stripes never shimmer when far.
            float2 d1 = float2(0.7071, 0.7071), d2 = float2(0.7071, -0.7071);
            float grain = 0.97 + 0.06 * bakedNoise(p.xy * 3.1);
            if (a.g > 0.64) {
                float st = sin(dot(p.xy, d1) * 3.14159265 / 2.4);
                a *= (1.04 + 0.05 * smoothstep(-0.35, 0.35, st)) * (0.99 + 0.02 * bakedNoise(p.xy * 6.0));
            } else if (a.g > 0.57) {
                float c1 = sin(dot(p.xy, d1) * 3.14159265 / 1.6), c2 = sin(dot(p.xy, d2) * 3.14159265 / 1.6);
                a *= (0.98 + 0.06 * smoothstep(-0.3, 0.3, c1 * c2)) * grain;
            } else {
                float st = sin(dot(p.xy, d1) * 3.14159265 / 9.0);
                float xcut = sin(dot(p.xy, d2) * 3.14159265 / 9.0);
                a *= (0.93 + 0.12 * smoothstep(-0.25, 0.25, st)) * (0.985 + 0.03 * smoothstep(-0.25, 0.25, xcut)) * grain;
            }
            break; }
        case 31: {
            float bf = 1.0 - smoothstep(0.08, 0.30, length(fwidth(p.xy)));
            float ph = p.x * 6.0 + p.y * 2.0;
            float crest = smoothstep(-0.5, 0.6, sin(ph));
            float3 tint = mix(float3(0.96, 0.94, 0.92), float3(1.04, 1.02, 0.98), crest);
            a *= mix(float3(1.0), tint * (0.97 + 0.06 * bakedSoft(p.xy * 5.0)), bf);
            N = normalize(N + float3(0.07 * cos(ph) * bf, 0.024 * cos(ph) * bf, 0.0));
            break; }
        case 35: {
            // Stadium seating tiers: smooth anti-aliased riser/tread seam, subtle sun-baked seat block variation.
            float row = v / 0.9;
            float sf = 1.0 - smoothstep(0.10, 0.34, fwidth(row));
            float fy = fract(row) - 0.5;
            float riser = (1.0 - smoothstep(0.04, 0.14, abs(fy + 0.35))) * sf;
            float h1 = bakedHash(float2(floor(u / 0.55), floor(row)));
            float3 seat = mix(float3(1.05, 1.01, 0.95), float3(0.93, 0.95, 0.99), h1);
            a *= mix(float3(0.96), seat * (1.0 - 0.18 * riser), sf);
            N = normalize(N + S * (0.20 * (fy - 0.15) * sf));
            break; }
        case 41: {
            // Terracotta tiles (the Slipway's courtyard paving): 42 cm square clay tiles in a running
            // grid, each its own fired shade (warm orange to dusky rose), pale lime grout, soft wear and
            // a slight cushion on every tile so low sun picks out the grid.
            float2 q = p.xy / 0.8;   // diorama scale (life 0.42 m)
            float tf = 1.0 - smoothstep(0.12, 0.38, max(fwidth(q.x), fwidth(q.y)));
            float2 cell = floor(q), f = fract(q) - 0.5;
            float edge = 0.5 - max(abs(f.x), abs(f.y));
            float grout = (1.0 - smoothstep(0.018, 0.045, edge)) * tf;
            float h = bakedHash(cell), h2 = bakedHash(cell + float2(17.0, 3.0));
            float3 fired = mix(float3(1.10, 0.96, 0.86), float3(0.84, 0.74, 0.76), h);
            fired *= 0.93 + 0.14 * h2;
            float wear = 0.94 + 0.1 * bakedSoft(p.xy * 2.7) - 0.06 * smoothstep(0.55, 0.8, bakedSoft(p.xy * 0.35 + 9.0));
            a *= mix(float3(0.96, 0.86, 0.82), fired * wear, tf);
            a = mix(a, float3(0.52, 0.47, 0.40), grout * 0.75);
            N = bakedCushion(N, float3(1, 0, 0), float3(0, 1, 0), f, 0.35 * tf, 0.30, 0.50);
            break; }
        case 43: {
            // Weathered render at diorama scale (Kariakoo): sun-faded blotches metres across, rain
            // streaks running down from every floor band and sill (every 3 m), and a grimy plinth
            // band at street level. Pigment variation only: no light or shadow is painted in.
            float blot = bakedFbm(float2(u, v) * 0.18 + float2(p.x, p.y) * 0.01);
            float fadeOut = smoothstep(0.35, 0.75, blot);
            float streak = bakedNoise(float2(u * 1.6, floor(v / 3.0) * 7.3)) * (1.0 - fract(v / 3.0));
            float streaks = smoothstep(0.55, 0.85, streak);
            float plinth = 1.0 - smoothstep(0.6, 1.4, v);
            float l = dot(a, float3(0.2126, 0.7152, 0.0722));
            a = mix(a, float3(l) * 1.02 + 0.05, fadeOut * 0.5);                     // bleached, chalky
            // old age: grime gathers in broad patches, damp darkens under sills, flaking shows grey
            // patches of bare block. Exaggerated so a 60 year old wall reads from street-zoom height.
            float grime = smoothstep(0.45, 0.8, bakedFbm(float2(u, v) * 0.32 + 11.0));
            float flake = smoothstep(0.78, 0.9, bakedNoise(float2(u * 0.9, v * 1.3) + 5.0));
            a = mix(a, a * float3(0.78, 0.76, 0.72), grime * 0.55);
            a = mix(a, float3(0.52, 0.51, 0.49), flake * 0.6);
            a *= 1.0 - 0.26 * streaks - 0.3 * plinth * (0.7 + 0.3 * bakedNoise(float2(u * 2.0, v * 3.0)));
            a *= 0.93 + 0.1 * bakedNoise(float2(u, v) * 2.2);
            break; }
        case 44: {
            // Cut coral-limestone ashlar: two-hash warm ivory / cool stone tint, fossiliferous veining,
            // hairline pale lime mortar and crisp 4-edge chamfered ashlar bevel.
            float2 uv = float2(u, v);
            float row = floor(uv.y / 0.75);
            float x = uv.x / 1.5 + 0.37 * fmod(row, 3.0);
            float fade = 1.0 - smoothstep(0.06, 0.24, max(fwidth(uv.y / 0.75), fwidth(x)));
            float2 cell = float2(floor(x), row);
            float2 f = float2(fract(x), fract(uv.y / 0.75)) - 0.5;
            float edge = min((0.5 - abs(f.x)) * 1.5, (0.5 - abs(f.y)) * 0.75);
            float mortar = (1.0 - smoothstep(0.008, 0.032, edge)) * fade;
            float h1 = bakedHash(cell), h2 = bakedHash(cell + float2(17.0, 3.0));
            float3 ashlar = mix(float3(1.05, 1.01, 0.94), float3(0.93, 0.94, 0.97), h1) * (0.95 + 0.10 * h2);
            float vein = 0.96 + 0.08 * bakedSoft(uv * 1.8 + float2(cell.x * 2.1, cell.y * 1.3))
                       - 0.05 * smoothstep(0.55, 0.82, bakedSoft(uv * 0.35 + 4.0));
            a *= mix(float3(1.0), ashlar * vein, fade);
            a = mix(a, a * float3(0.76, 0.74, 0.68) + float3(0.06, 0.058, 0.05), mortar * 0.62);
            N = bakedCushion(N, T, S, f, 0.28 * fade, 0.34, 0.50);
            break; }
        case 45: {
            // Architectural louvre blades: per-blade subtle tone, smooth anti-aliased shadow gap & sloped blade normal.
            float2 uv = float2(u, v);
            float y = uv.y / 0.32;
            float fade = 1.0 - smoothstep(0.14, 0.42, fwidth(y));
            float ph = y * 6.2831853;
            float gap = smoothstep(-0.45, -0.15, cos(ph));
            float h1 = bakedHash(float2(floor(uv.x / 1.8), floor(y)));
            float3 blade = mix(float3(1.04, 1.02, 0.98), float3(0.94, 0.96, 1.00), h1);
            a *= mix(float3(0.93), blade * (0.82 + 0.20 * gap), fade);
            N = normalize(N + S * (0.38 * sin(ph) * fade));
            break; }
        case 42: {
            // Weathered copper (mosque domes, minaret caps, kiosk eaves): verdigris turquoise-green
            // mottled with blue-grey oxide, paler where rain sits on the crown, and long vertical drip
            // streaks keyed on the surface's azimuth (atan2 of the normal) so every dome streaks
            // round its own centre. The vertex colour's luminance only carries
            // the geometry's own occlusion (seams, gore ribs, drum shadow). The baker writes the mean
            // patina colour pre-compensated for the building chroma boost (luminance 0.28 after it),
            // so zoomed out, where patterns are skipped, the dome keeps the same average colour.
            float shade = clamp(dot(a, float3(0.2126, 0.7152, 0.0722)) / 0.28, 0.45, 1.15);
            float az = atan2(N.x, N.y);
            float3 verdigris = float3(0.105, 0.36, 0.29), pale = float3(0.25, 0.52, 0.43);
            float3 slate = float3(0.15, 0.22, 0.26), dark = float3(0.07, 0.14, 0.13);
            float mottle = bakedFbm(p.xy * 0.45 + float2(p.z * 0.35, -p.z * 0.2));
            float3 c = mix(slate, verdigris, smoothstep(0.32, 0.68, mottle + 0.22 * N.z));
            c = mix(c, pale, smoothstep(0.55, 0.95, N.z) * (0.35 + 0.4 * bakedNoise(p.xy * 0.9)));
            float drip = bakedNoise(float2(az * 15.0, p.z * 0.28)) * (0.6 + 0.4 * bakedNoise(float2(az * 41.0, p.z * 1.7)));
            float streak = smoothstep(0.5, 0.78, drip) * (1.0 - smoothstep(0.75, 0.98, N.z));
            c = mix(c, pale * 1.05, streak * 0.55);
            c = mix(c, dark, smoothstep(0.62, 0.85, bakedNoise(float2(az * 9.0 + 3.0, p.z * 0.45))) * 0.3 * (1.0 - N.z));
            a = c * shade;
            break; }
        case 36: {
            // Architectural composite/ceramic cladding panels: restrained anodised batch variation,
            // rain-wash patina, recessed charcoal shadow-gap gaskets and bevelled panel-edge return.
            float2 q = float2(u / 1.5, v / 0.75);
            float gf = 1.0 - smoothstep(0.06, 0.22, max(fwidth(q.x), fwidth(q.y)));
            float2 cell = floor(q), f = fract(q) - 0.5;
            float edge = min((0.5 - abs(f.x)) * 1.5, (0.5 - abs(f.y)) * 0.75);
            float gasket = (1.0 - smoothstep(0.012, 0.036, edge)) * gf + 0.05 * (1.0 - gf);
            float h1 = bakedHash(cell), h2 = bakedHash(cell + float2(17.0, 3.0));
            float3 panel = mix(float3(1.03, 1.01, 0.98), float3(0.96, 0.98, 1.02), h1) * (0.97 + 0.06 * h2);
            float wash = 0.98 + 0.04 * bakedSoft(float2(u * 0.9, v * 0.35));
            a *= mix(float3(1.0), panel * wash, gf);
            a = mix(a, a * float3(0.36, 0.37, 0.39), gasket * 0.75);
            N = bakedCushion(N, T, S, f, 0.24 * gf, 0.36, 0.50);
            break; }
        case 74: {
            // Architectural vertical fluted concrete: per-pour bay/lift tint, mineral patina,
            // crisp chamfered horizontal pour-joints and deeper concave-flute normal curvature.
            float fu = u / 0.34;
            float ff = 1.0 - smoothstep(0.14, 0.45, fwidth(fu));
            float flute = cos(fu * 6.2831853);
            float lift = 1.0 - smoothstep(0.015, 0.05, abs(v / 2.2 - round(v / 2.2)) * 2.2);
            float lf = 1.0 - smoothstep(0.04, 0.20, fwidth(v / 2.2));
            float2 cell = float2(floor(u / 1.7), floor(v / 2.2));
            float h1 = bakedHash(cell), h2 = bakedHash(cell + float2(17.0, 3.0));
            float3 pour = mix(float3(1.05, 1.02, 0.97), float3(0.93, 0.95, 0.98), h1) * (0.95 + 0.10 * h2);
            float wear = bakedWear(float2(u, v), 2.4, 0.42, 0.08, 0.06, 7.0);
            float fy = fract(v / 2.2) - 0.5;
            a *= mix(float3(1.0), pour * wear, lf) * (0.95 + 0.075 * flute * ff);
            a = mix(a, a * float3(0.70, 0.68, 0.64), lift * lf * 0.65);
            N = normalize(N + T * (0.34 * sin(fu * 6.2831853) * ff)
                            + S * (0.24 * fy * (1.0 - smoothstep(0.42, 0.50, abs(fy))) * lf));
            break; }
        case 75: {
            // Swahili coastal coral-ragstone masonry: warm honey-ochre to chalky bone-grey two-hash stone
            // tint, porous coral weathering, generous hand-trowelled pale lime mortar and rounded stone cushion.
            float bh = 0.52, bw = 1.05;
            float row = floor(v / bh);
            float shift = 0.43 * fmod(row, 3.0) + 0.15 * bakedHash(float2(row, 1.7));
            float x = u / bw + shift;
            float fade = 1.0 - smoothstep(0.08, 0.28, max(fwidth(v / bh), fwidth(x)));
            float2 cell = float2(floor(x), row);
            float2 f = float2(fract(x), fract(v / bh)) - 0.5;
            float wob = (bakedSoft(float2(u, v) * 3.1) - 0.5) * 0.014;
            float edge = min((0.5 - abs(f.x)) * bw, (0.5 - abs(f.y)) * bh) + wob;
            float mortar = (1.0 - smoothstep(0.020, 0.056, edge)) * fade;
            float h1 = bakedHash(cell), h2 = bakedHash(cell + float2(17.0, 3.0));
            float3 coral = mix(float3(1.10, 1.00, 0.87), float3(0.87, 0.89, 0.91), h1) * (0.91 + 0.18 * h2);
            float pores = bakedWear(float2(u, v), 3.2, 0.45, 0.11, 0.07, 8.0);
            a *= mix(float3(1.0), coral * pores, fade);
            a = mix(a, float3(0.62, 0.59, 0.52), mortar * 0.70);
            N = bakedCushion(N, T, S, f, 0.38 * fade, 0.26, 0.50);
            break; }
        case 76: {
            // Ventilated tropical concrete breeze-block screen: per-block cast tone, dusty weathering,
            // pale lime mortar joints, pillowed block rims and bevelled diamond aperture walls.
            float2 q = float2(u, v) / 0.44;
            float bf = 1.0 - smoothstep(0.10, 0.34, max(fwidth(q.x), fwidth(q.y)));
            float2 cell = floor(q), f = fract(q) - 0.5;
            float d = abs(f.x) + abs(f.y);
            float hole = (1.0 - smoothstep(0.22, 0.31, d)) * bf;
            float edge = 0.5 - max(abs(f.x), abs(f.y));
            float mortar = (1.0 - smoothstep(0.018, 0.048, edge)) * bf;
            float h1 = bakedHash(cell), h2 = bakedHash(cell + float2(17.0, 3.0));
            float3 castTone = mix(float3(1.06, 1.02, 0.96), float3(0.92, 0.94, 0.97), h1) * (0.94 + 0.12 * h2);
            float wear = bakedWear(float2(u, v), 2.8, 0.45, 0.08, 0.06, 5.0);
            float bevelIn = smoothstep(0.18, 0.32, d) * (1.0 - smoothstep(0.32, 0.40, d)) * bf;
            a *= mix(float3(0.95), castTone * wear, bf);
            a = mix(a, a * float3(0.40, 0.39, 0.37), hole * 0.85);
            a = mix(a, float3(0.56, 0.53, 0.47), mortar * 0.65);
            N = bakedCushion(N, T, S, f, 0.30 * bf, 0.34, 0.50);
            N = normalize(N - (T * sign(f.x) + S * sign(f.y)) * (0.34 * bevelIn));
            break; }
        case 77: {
            // Lapped horizontal coastal hardwood siding: staggered individual planks, per-plank heartwood/teak
            // two-hash hue shift, stretched grain, weathered patina and contoured bevelled shadow laps.
            float bh = 0.28;
            float row = floor(v / bh), fy = fract(v / bh);
            float bx = u / 2.4 + 0.41 * fmod(row, 3.0);
            float bf = 1.0 - smoothstep(0.12, 0.38, max(fwidth(v / bh), fwidth(bx)));
            float col = floor(bx), fx = fract(bx) - 0.5;
            float lap = 1.0 - smoothstep(0.0, 0.16, fy);
            float butt = 1.0 - smoothstep(0.008, 0.022, (0.5 - abs(fx)) * 2.4);
            float seam = max(lap, butt * 0.75) * bf;
            float h1 = bakedHash(float2(col, row)), h2 = bakedHash(float2(col + 17.0, row + 3.0));
            float3 wood = mix(float3(1.12, 0.99, 0.86), float3(0.84, 0.80, 0.78), h1) * (0.91 + 0.18 * h2);
            float grain = 0.94 + 0.10 * bakedSoft(float2(u * 1.1, v * 14.0 + row * 3.1))
                        - 0.06 * smoothstep(0.54, 0.82, bakedSoft(float2(u, v) * 0.4 + 4.0));
            a *= mix(float3(1.0), wood * grain, bf);
            a = mix(a, a * float3(0.48, 0.42, 0.36), seam * 0.65);
            N = normalize(N + S * ((0.28 * (fy - 0.5) - 0.22 * lap) * bf)
                            + T * (0.18 * fx * (1.0 - smoothstep(0.42, 0.50, abs(fx))) * bf));
            break; }
        case 78: {
            // Glazed architectural ceramic facade tiles: kiln-fired two-hash glaze shift, fine glaze wear,
            // crisp pale grout and glossy 4-edge pillowed bevel catching specular glints.
            float2 q = float2(u / 0.48, v / 0.24);
            float tf = 1.0 - smoothstep(0.12, 0.35, max(fwidth(q.x), fwidth(q.y)));
            float2 cell = floor(q), f = fract(q) - 0.5;
            float edge = 0.5 - max(abs(f.x), abs(f.y));
            float grout = (1.0 - smoothstep(0.018, 0.048, edge)) * tf;
            float h1 = bakedHash(cell), h2 = bakedHash(cell + float2(17.0, 3.0));
            float3 glaze = mix(float3(1.10, 1.03, 0.94), float3(0.88, 0.95, 1.06), h1) * (0.93 + 0.14 * h2);
            float wear = bakedWear(float2(u, v), 3.4, 0.50, 0.07, 0.04, 3.0);
            a *= mix(float3(1.0), glaze * wear, tf);
            a = mix(a, float3(0.56, 0.55, 0.52), grout * 0.60);
            N = bakedCushion(N, T, S, f, 0.36 * tf, 0.28, 0.50);
            break; }
        case 79: {
            // Banded architectural limewash stucco: per-course subtle warm/cool limewash batch shift,
            // two-scale hand-trowelled wear, recessed groove tint and smooth chamfered V-groove bevel.
            float bh = 0.95;
            float gf = 1.0 - smoothstep(0.06, 0.24, fwidth(v / bh));
            float row = floor(v / bh), fy = fract(v / bh) - 0.5;
            float groove = (1.0 - smoothstep(0.014, 0.042, abs(v / bh - round(v / bh)) * bh)) * gf;
            float h1 = bakedHash(float2(0.0, row)), h2 = bakedHash(float2(17.0, row + 3.0));
            float3 band = mix(float3(1.05, 1.01, 0.95), float3(0.94, 0.95, 0.98), h1) * (0.96 + 0.08 * h2);
            float coat = 0.95 + 0.09 * bakedSoft(float2(u * 0.8 + v * 0.22, v * 1.5))
                       - 0.05 * smoothstep(0.55, 0.82, bakedSoft(float2(u, v) * 0.35 + 8.0));
            a *= mix(float3(1.0), band * coat, gf);
            a = mix(a, a * float3(0.66, 0.63, 0.58), groove * 0.68);
            float cush = 1.0 - smoothstep(0.36, 0.50, abs(fy));
            N = normalize(N + S * (0.34 * fy * (1.0 - cush) * gf));
            break; }
        default: break;
        }
    }

    // Surface albedo (linear) shared by the forward pass and the G-buffer: vertex colour with the
    // building chroma boost (deeper, more saturated pigments so colour pops; the skill's palette reads
    // pastel once lit). No light or occlusion is ever baked into it.
    static float3 bakedAlbedo(float3 colour, float building) {
        float3 albedo = bakedLinear(colour);
        if (building > 0.5) {
            float l = dot(albedo, float3(0.2126, 0.7152, 0.0722));
            albedo = max(mix(float3(l), albedo, 2.0), float3(0.0));
            albedo *= mix(1.0, 0.8, smoothstep(0.3, 0.8, l));
            albedo = min(pow(albedo, float3(1.05)), float3(0.92));
        }
        return albedo;
    }

    // Plain-white map style (eye.w 1): building shells, building parts (instances with bits 2-7 61/62,
    // `building` 1) and the land turn plain white. Roads, paint, water, glass, lamps, vegetation,
    // free objects (`building` 0.75), vehicles and landmarks (tile.w 2) keep their colour.
    constant float3 BAKED_PLAIN_WHITE = float3(0.80);
    static bool bakedPlainWhite(BakedOut in, float pattern, float3 albedo, constant BakedUniforms &u) {
        if (u.eye.w < 1.5 || u.tile.w > 1.5 || in.shell < -0.5) return false;
        switch (int(pattern + 0.5)) {
        case 10: case 27: case 12: case 25: case 26: case 24: case 82: case 81: case 33: case 38: case 34: case 37:
        case 11: case 15: case 16: case 30: case 31: case 39: case 40: case 57: case 58: case 59: case 60: case 61: case 62: return false;
        default: break;
        }
        if (in.shell > 0.5 || in.building > 0.9) return true;
        if (in.building > 0.5) return false;
        return !(albedo.g > albedo.r * 1.08 && albedo.g > albedo.b * 1.08);   // grass and parks stay green
    }

    // Applies the decal mask to land: asphalt / dirt albedo and paint; returns the effective pattern.
    constant float3 BAKED_DIRT_ALBEDO = float3(0.411631, 0.258842, 0.128134);
    // Realistic darker charcoal gravel/tarmac base (linear) so roads never look pale lavender-grey
    // and transition cleanly into curbs without a bright rim.
    constant float3 BAKED_ASPHALT_ALBEDO = float3(0.142, 0.145, 0.152);
    // Cubic B-spline sample of the road mask from four bilinear taps. The mask is ~0.4 m per texel, so
    // a plain bilinear 0.5 contour follows the texel staircase; the B-spline turns it into a smooth curve.
    static inline float4 bakedDecalCubic(texture2d<float> t, sampler s, float2 uv) {
        float2 sz = float2(t.get_width(), t.get_height());
        float2 st = uv * sz - 0.5;
        float2 i = floor(st), f = st - i;
        float2 f2 = f * f, f3 = f2 * f;
        float2 w0 = (1.0 - 3.0 * f + 3.0 * f2 - f3) / 6.0;
        float2 w1 = (4.0 - 6.0 * f2 + 3.0 * f3) / 6.0;
        float2 w2 = (1.0 + 3.0 * f + 3.0 * f2 - 3.0 * f3) / 6.0;
        float2 w3 = f3 / 6.0;
        float2 g0 = w0 + w1, g1 = w2 + w3;
        float2 h0 = (i - 0.5 + w1 / g0) / sz;
        float2 h1 = (i + 1.5 + w3 / g1) / sz;
        return g0.y * (g0.x * t.sample(s, float2(h0.x, h0.y), level(0.0)) + g1.x * t.sample(s, float2(h1.x, h0.y), level(0.0)))
             + g1.y * (g0.x * t.sample(s, float2(h0.x, h1.y), level(0.0)) + g1.x * t.sample(s, float2(h1.x, h1.y), level(0.0)));
    }

    static float bakedApplyDecal(float4 d, float pattern, thread float3 &albedo, float aa = 0.15) {
        // Asphalt always wins: wherever the asphalt mask covers, the surface is asphalt, and dirt only
        // shows where there is no asphalt (no dirt haze fading over the tarmac). `aa` is the half-width
        // of the edge ramp in mask units, about one screen pixel, so edges are smooth at every zoom.
        float road = smoothstep(0.5 - aa, 0.5 + aa, d.r), dirt = smoothstep(0.25, 0.75, d.g) * (1.0 - road);
        float p = pattern;
        float cover = max(road, dirt);
        float3 surf = mix(BAKED_DIRT_ALBEDO, BAKED_ASPHALT_ALBEDO, road);
        albedo = mix(albedo, surf, cover);
        if (cover > 0.5) p = road > 0.5 ? 10.0 : 27.0;
        return p;
    }

    static bool bakedDecalLand(BakedOut in, float rawNormalZ, constant BakedUniforms &u) {
        float p = in.pattern;
        // Every flat ground surface (land, asphalt, dirt) shades from the same mask, so overlapping
        // layers look identical and any depth fight between them is invisible.
        return u.tile.w < 1.5 && fract(u.tile.w) > 0.1 && in.shell < 0.5 && in.building < 0.5
            && (in.ground > 0.5 || p == 10.0 || p == 27.0 || p == 9.0)
            && rawNormalZ > 0.7 && p != 12.0 && p != 25.0 && p != 26.0 && p < 59.5;
    }


    // Sun shadow map lookup: normal-offset position, 4 rotated Poisson taps with hardware 2x2 PCF.
    constant float2 BAKED_POISSON[4] = { float2(-0.613, 0.354), float2(0.471, 0.617), float2(0.592, -0.452), float2(-0.381, -0.711) };
    static float bakedSunShadow(depth2d<float> map, float4x4 m, float3 p, float3 n, float normalBias, float depthBias, float rot) {
        constexpr sampler cmp(coord::normalized, filter::linear, address::clamp_to_edge, compare_func::less_equal);
        float4 c = m * float4(p + n * normalBias, 1.0);
        float3 s = c.xyz / c.w;
        float2 uv = float2(s.x * 0.5 + 0.5, 0.5 - s.y * 0.5);
        if (uv.x <= 0.0 || uv.y <= 0.0 || uv.x >= 1.0 || uv.y >= 1.0 || s.z >= 1.0) return 1.0;
        float texelStep = 1.5 / float(map.get_width());
        float vis = 0.0;
        if (rot == 0.0) {
            for (int i = 0; i < 4; i++) {
                vis += map.sample_compare(cmp, uv + BAKED_POISSON[i] * texelStep, s.z - depthBias);
            }
        } else {
            float cs = cos(rot), sn = sin(rot);
            for (int i = 0; i < 4; i++) {
                float2 d = BAKED_POISSON[i];
                float2 o = float2(cs * d.x - sn * d.y, sn * d.x + cs * d.y) * texelStep;
                vis += map.sample_compare(cmp, uv + o, s.z - depthBias);
            }
        }
        // Fade out towards the map's edge so the shadow region never shows a border.
        float2 e = min(uv, 1.0 - uv);
        float edge = smoothstep(0.0, 0.06, min(e.x, e.y));
        return mix(1.0, vis * 0.25, edge);
    }

    // Material response by pattern (roughness, metalness) for the PBR shading.
    // Runtime grime over any building (geometry and bakes untouched): soot-dark rain streaks from
    // every floor line and the roof edge, damp and splash dirt rising from the base, mottled
    // blotches with a faint algae tint. Roof finishes do not receive wall grime. Strength varies (hashed on
    // a ~14 m cell) so a block reads as many owners and ages. Returns the extra roughness.
    constant float kGrime = 1.0;   // grime strength (0 off)
    static float bakedGrime(float3 p, float3 N, float4 bev, float pat, int roofID, thread float3 &a) {
        if (pat == 24.0 || pat == 82.0 || pat == 81.0 || pat == 33.0 || pat == 34.0 || pat == 38.0 || pat == 42.0 || pat == 57.0 || pat == 58.0 || pat == 59.0) return 0.0;
        if (N.z > 0.55 || pat == 19.0 || (roofID!=0 && (!bakedSheetID(roofID) || abs(N.z)>0.12))) return 0.0;
        float2 cell = floor(p.xy / 14.0);
        // Age is skewed young: most owners keep their walls clean, a few let them go. Only bare
        // concrete, block and already-worn render take the full dirt; tile, metal, cut stone and
        // ornament barely hold any.
        float age = fract(sin(dot(cell, float2(127.1, 311.7))) * 43758.5453);
        age = 0.07 + 0.93 * age * age * age;
        float hold = 0.6;
        if (pat == 23.0 || pat == 43.0 || pat == 46.0 || pat == 47.0 || pat == 48.0 || pat == 55.0 || pat == 56.0 || pat == 75.0 || pat == 76.0) hold = 1.0;
        else if (pat == 32.0 || pat == 36.0 || pat == 45.0 || pat == 49.0 || pat == 52.0 || pat == 54.0 || pat == 78.0) hold = 0.25;
        float k = age * hold;
        k *= (pat == 48.0 || pat == 55.0 || pat == 56.0) ? 0.22 : 0.62; // worn finishes already carry their own marks
        float h = bev.y > 0.0 ? bev.w : p.z;
        float3 T = abs(N.z) > 0.999 ? float3(1, 0, 0) : normalize(cross(float3(0, 0, 1), N));
        float u = dot(p, T);
        float fl = fract(h / 3.2);
        float run = bakedNoise(float2(u * 2.3, floor(h / 3.2) * 5.1)) * bakedNoise(float2(u * 7.0, h * 0.35));
        float streak = smoothstep(0.18, 0.55, run) * (1.0 - fl * 0.8);
        float longRun = smoothstep(0.55, 0.85, bakedNoise(float2(u * 1.1, 3.7))) * (0.55 + 0.45 * bakedNoise(float2(u * 5.0, h * 0.12)));
        float damp = (1.0 - smoothstep(0.0, 1.4 + 1.2 * bakedNoise(float2(u * 0.8, 1.3)), h));
        float blot = smoothstep(0.5, 0.85, bakedFbm2(float2(u, h) * 0.35 + cell));
        float dirt = clamp(0.32 * streak + 0.22 * longRun + 0.38 * damp + 0.2 * blot, 0.0, 0.75) * k;
        float3 soot = a * float3(0.42, 0.40, 0.36);
        float3 algae = a * float3(0.62, 0.68, 0.52);
        a = mix(a, soot, dirt);
        a = mix(a, algae, damp * blot * 0.5 * k);
        a *= 1.0 - (0.04 * k) * (1.0 - bakedNoise(float2(u, h) * 3.1));
        return 0.25 * dirt;
    }

    static float2 bakedMaterial(float pattern) {
        int id = int(pattern + 0.5);
        switch (id) {
        case 33: case 38: case 57: case 58: return float2(0.08, 0.0);   // glass
        case 59: return float2(0.5, 0.7);             // woven steel mesh
        case 32: case 52: return float2(0.65, 0.22);
        case 6: case 64: case 65: return float2(0.72, 0.12);            // corrugated sheet: dull, not chrome
        case 55: return float2(0.94, 0.0);            // board-formed concrete, matte
        case 56: return float2(0.9, 0.0);             // weathered render, matte
        case 42: return float2(0.55, 0.15);           // weathered copper
        case 66: case 67: return float2(0.63, 0.0);
        case 8: case 36: return float2(0.42, 0.0);    // glazed / clay roof tiles
        case 78: return float2(0.36, 0.0);            // architectural glazed ceramic tile
        case 74: return float2(0.88, 0.0);            // fluted concrete
        case 75: return float2(0.92, 0.0);            // coral ragstone
        case 76: return float2(0.86, 0.0);            // concrete breeze screen
        case 77: return float2(0.74, 0.0);            // hardwood siding
        case 79: return float2(0.82, 0.0);            // banded limewash stucco
        case 41: return float2(0.6, 0.0);             // terracotta paving
        case 10: case 27: return float2(0.9, 0.0);    // asphalt, dirt
        default: return float2(0.8, 0.0);
        }
    }

    // Curtain-wall frame mask (pattern 24): 1 on the aluminium mullions and floor transoms, 0 on the glass.
    static float bakedCurtainFrame(float3 p, float3 N, float4 bev) {
        float3 T = abs(N.z) > 0.999 ? float3(1, 0, 0) : normalize(cross(float3(0, 0, 1), N));
        return bakedMullion(dot(p, T) / 1.5);
    }

    // NSSF House glass (pattern 82): the curtain wall with mullions 4.5 m apart and a transom every
    // two floors (6.4 m), so the facade reads as windows rather than tight pinstripes.
    static float bakedWideCurtainFrame(float3 p, float3 N) {
        float3 T = abs(N.z) > 0.999 ? float3(1, 0, 0) : normalize(cross(float3(0, 0, 1), N));
        return max(bakedMullion(dot(p, T) / 4.5), bakedMullion((p.z - 6.5) / 6.4));
    }

    // Box-filtered hairline (s in spacings, `bar` = half width in spacings): exact pixel coverage, so a
    // joint thinner than a pixel fades instead of thickening or sparkling.
    static float bakedHairline(float s, float bar) {
        float w = max(fwidth(s), 1e-4);
        float d = abs(s - round(s));
        float cov = saturate((min(d + 0.5 * w, bar) - max(d - 0.5 * w, -bar)) / w);
        return mix(cov, bar * 2.0, smoothstep(0.25, 0.6, w));
    }

    // Faceted structural-glazing joints (pattern 57): tall narrow panes, 1.2 m apart with a 4 cm dark
    // silicone joint running down each facet's own slope, and fainter stack joints every 3.6 m.
    static float bakedTransCurtainFrame(float3 p, float3 N) {
        float3 T = abs(N.z) > 0.999 ? float3(1, 0, 0) : normalize(cross(float3(0, 0, 1), N));
        float3 S = normalize(cross(N, T));
        return max(bakedHairline(dot(p, T) / 1.2, 0.017), bakedHairline(dot(p, S) / 3.6, 0.0055) * 0.7);
    }

    // Woven metal mesh screen (pattern 59): wire coverage of a 22 cm diorama-scale weave.
    static float bakedMeshWeave(float3 p, float3 N) {
        float3 T = abs(N.z) > 0.999 ? float3(1, 0, 0) : normalize(cross(float3(0, 0, 1), N));
        float3 S = normalize(cross(N, T));
        float a = bakedHairline(dot(p, T) / 0.22, 0.15), b = bakedHairline(dot(p, S) / 0.22, 0.15);
        return 1.0 - (1.0 - a) * (1.0 - b);
    }

    static float bakedIGN(float2 p) { return fract(52.9829189 * fract(dot(p, float2(0.06711056, 0.00583715)))); }

    // Faces turned almost edge-on to the sun (the far slopes of hip roofs at golden hour) read their
    // own surface in the shadow map, and the rotated taps turned that self-shadow into per-pixel
    // speckle. The normal offset grows as the face turns away, and visibility follows a soft
    // terminator on the true face normal, so such a face is evenly shaded instead of noisy.
    static float bakedSlopeBias(float ndl) { return 1.0 + 3.0 * (1.0 - saturate(ndl)); }
    static float bakedTerminator(float ndl) { return smoothstep(0.02, 0.2, ndl); }

    struct BakedGBuffer {
        float4 position [[color(0)]];
        float4 normal [[color(1)]];
        float4 albedo [[color(2)]];
    };

    // Half-resolution G-buffer: eye-relative position (w = distance), normal, linear albedo.
    fragment BakedGBuffer bakedGBufferFragment(BakedOut in [[stage_in]], constant BakedUniforms &u [[buffer(0)]],
                                               texture2d<float> decal [[texture(7)]]) {
        float2 tileXY = in.world.xy + u.frame.xy;
        if (u.reveal.z > 0.5 && bakedReveal(tileXY - u.fogColour.xy, u.reveal) < 0.5) discard_fragment();
        if (in.shell < -0.5 && fract(u.tile.w) > 0.1) {
            constexpr sampler cs(filter::linear, address::clamp_to_edge);
            float2 cuv = float2(in.world.x / u.tile.x * 0.5 + 0.5, 0.5 - in.world.y / u.tile.y * 0.5);
            if (decal.sample(cs, cuv, level(0.0)).r < 0.5) discard_fragment();   // paint stays on the asphalt
        }
        float3 rel = in.world - u.eye.xyz;
        float3 rawN = normalize(in.normal);
        float3 n = dot(rawN, -rel) < 0.0 ? -rawN : rawN;
        float p = in.pattern;
        bool water = p == 26.0 || p == 12.0 || p == 25.0;
        // Water writes its warped surface normal so the screen-space reflections ripple with it.
        float2 waveP = tileXY + (u.shadowColour.y > 0.5 ? u.shadowColour.zw : float2(0.0));
        float waveMpp = zwPixelMetres(waveP) * 2.0;   // half-resolution target; outside branches
        if (water) n = zwWaveNormal(waveP, waveMpp, u.tile.z);
        float3 albedo = water ? float3(0.03, 0.06, 0.07) : bakedAlbedo(in.colour, in.building);
        if (bakedPlainWhite(in, p, albedo, u)) albedo = BAKED_PLAIN_WHITE;
        float2 duv = float2(in.world.x / u.tile.x * 0.5 + 0.5, 0.5 - in.world.y / u.tile.y * 0.5);
        float roadCover = p == 10.0 ? 1.0 : 0.0;
        if (bakedDecalLand(in, rawN.z, u)) {
            constexpr sampler ds(filter::linear, mip_filter::linear, address::clamp_to_edge);
            float4 dk = decal.sample(ds, duv, level(0.0));
            bakedApplyDecal(dk, p, albedo);
            roadCover = max(roadCover, dk.r);
        }
        // Road paint thinner than a pixel: blend toward asphalt by its true pixel coverage (0.22 m
        // stripe), and fade it out completely below about 0.3 px, so markings never shimmer.
        if (in.building > 0.5 && in.ground > 0.5 && n.z > 0.9 && !water && p != 10.0 && p != 61.0 && min(in.colour.r, in.colour.g) > 0.7) {
            float paintMpp = max(length(fwidth(in.world.xy)) * 0.7071, 1e-4);
            float cover = saturate(0.22 / paintMpp);
            cover *= smoothstep(0.2, 0.4, cover);
            albedo = mix(BAKED_ASPHALT_ALBEDO, albedo, cover);
        }
        float relLen = length(rel);
        float emit = 1.0;
        // Night emitters (lit windows, lamp heads) close up: their glow lights nearby walls and ground
        // through the one-bounce resolve (alpha 0 marks an emitter, rgb its radiance).
        if (u.sun.w > 0.5 && relLen < 600.0 && (p == 38.0 || p == 34.0)) {
            albedo = p == 34.0 ? float3(1.0, 0.42, 0.12) * 2.4 : float3(1.0, 0.36, 0.08) * 1.2;
            emit = 0.0;
        }
        BakedGBuffer o;
        o.position = float4(rel, relLen);
        bool wet = u.sun.w > 0.5 && !water && n.z > 0.7 && roadCover > 0.6;   // asphalt only: grass and dirt never mirror
        // Glass panes (alpha 0.25) mirror the buildings around them in the screen-space reflections;
        // curtain-wall mullions and night-lit windows do not.
        bool pane = abs(n.z) < 0.5 && emit > 0.5 && (p == 33.0 || (p == 38.0 && u.sun.w < 0.5)
                    || (p == 24.0 && bakedCurtainFrame(in.world, n, in.bev) < 0.5)
                    || (p == 82.0 && bakedWideCurtainFrame(in.world, n) < 0.5) || p == 81.0);
        o.normal = float4(n * 0.5 + 0.5, water ? 0.5 : (wet ? 0.75 : (pane ? 0.25 : 1.0)));
        o.albedo = float4(albedo, emit);
        return o;
    }

    struct BakedFullOut { float4 position [[position]]; };

    vertex BakedFullOut bakedFullscreenVertex(uint vid [[vertex_id]]) {
        float2 p = float2(vid == 1 ? 3.0 : -1.0, vid == 2 ? 3.0 : -1.0);
        BakedFullOut o; o.position = float4(p, 0.0, 1.0); return o;
    }

    struct BakedResolveUniforms {
        float4x4 viewProj;      // eye-relative -> clip (this frame)
        float4x4 prevViewProj;  // eye-relative (this frame's eye) -> last frame's clip
        float4x4 shadowMatrix;  // eye-relative -> sun shadow clip
        float4 sun;             // xyz towards the sun (moon), w 1 at night
        float4 sunColour;       // rgb, w 1 when the shadow map is valid
        float4 sky;             // rgb, w frame index
        float4 prevEye;         // xyz last frame's eye relative to this frame's eye, w 1 when history is valid
        float4 params;          // xy target size, z normal bias (m), w depth bias
        float4 rt;              // x 1 when the ray-traced light texture is valid (A17 Pro and later), z AO / bounce samples
    };

    struct BakedResolved {
        float4 b [[color(0)]];   // r sun visibility, g ambient occlusion, a distance
        float4 a [[color(1)]];   // rgb one-bounce indirect light
    };

    // Lighting resolve at half resolution: sun visibility from the shadow map, ambient occlusion and
    // one bounce of indirect light from 8 world-space hemisphere samples found in the G-buffer, all
    // accumulated over frames (reprojected, rejected where the surface changed).
    fragment BakedResolved bakedResolveFragment(BakedFullOut in [[stage_in]],
                                                constant BakedResolveUniforms &r [[buffer(0)]],
                                                texture2d<float> gPos [[texture(0)]],
                                                texture2d<float> gNormal [[texture(1)]],
                                                texture2d<float> gAlbedo [[texture(2)]],
                                                depth2d<float> shadowMap [[texture(3)]],
                                                texture2d<float> lamps [[texture(4)]],
                                                texture2d<float> histB [[texture(5)]],
                                                texture2d<float> histA [[texture(6)]],
                                                texture2d<float> rtLight [[texture(7)]]) {
        uint2 px = uint2(in.position.xy);
        float4 P = gPos.read(px);
        BakedResolved o;
        if (P.w <= 0.0) { o.b = float4(1.0, 1.0, 0.0, 0.0); o.a = float4(0.0); return o; }
        float3 N = normalize(gNormal.read(px).xyz * 2.0 - 1.0);
        float noise = bakedIGN(in.position.xy + r.sky.w * 5.588238);
        bool shadowed = r.sunColour.w > 0.5;
        float ndlSun = dot(N, r.sun.xyz);
        float vis = shadowed ? bakedSunShadow(shadowMap, r.shadowMatrix, P.xyz, N, r.params.z * bakedSlopeBias(ndlSun), r.params.w, 0.0) : 1.0;

        float3 T = abs(N.z) < 0.95 ? normalize(cross(float3(0, 0, 1), N)) : float3(1, 0, 0);
        float3 B = cross(N, T);
        float R = clamp(P.w * 0.01, 2.5, 8.0);
        float R2 = R * R;
        bool night = r.sun.w > 0.5;
        float occluded = 0.0;
        float3 gi = float3(0.0);
        float2 size = r.params.xy;
        // 8 samples when still, 4 while the camera moves (the accumulation restarts in motion anyway).
        int samples = r.rt.z > 0.5 ? int(r.rt.z) : 8;
        for (int i = 0; i < samples; i++) {
            float2 h = fract(float2(noise, fract(noise * 7.31)) + float2(0.7548776662, 0.5698402910) * float(i + 1));
            float rr = sqrt(h.x), phi = 6.2831853 * h.y;
            float3 d = T * (rr * cos(phi)) + B * (rr * sin(phi)) + N * sqrt(max(1.0 - h.x, 0.0));
            float t = R * mix(0.15, 1.0, fract(noise * 13.13 + float(i) * 0.618034));
            float3 q = P.xyz + N * 0.08 + d * t;
            float4 c = r.viewProj * float4(q, 1.0);
            if (c.w <= 1e-4) continue;
            float2 uv = float2(c.x / c.w * 0.5 + 0.5, 0.5 - c.y / c.w * 0.5);
            if (uv.x < 0.0 || uv.y < 0.0 || uv.x >= 1.0 || uv.y >= 1.0) continue;
            uint2 sp = uint2(uv * size);
            float4 S = gPos.read(sp);
            if (S.w <= 0.0) continue;
            float behind = length(q) - S.w;
            if (behind < 0.04 || behind > R * 1.5) continue;
            // A grazing camera ray can hit this very same roof plane. Only a sample
            // above the receiver's tangent plane can occlude its outward hemisphere.
            float3 toS = S.xyz - P.xyz;
            float horizon = dot(toS, N);
            if (horizon <= 0.055) continue;
            occluded += smoothstep(0.055, 0.26, horizon);
            // The surface in front of the sample is a small emitter: its albedo times the light on it.
            float3 Ns = normalize(gNormal.read(sp).xyz * 2.0 - 1.0);
            float l2 = max(dot(toS, toS), 1e-4);
            float3 w = toS * rsqrt(l2);
            float sender = saturate(dot(Ns, -w)) * saturate(dot(N, w));
            if (sender <= 1e-4) continue;
            float4 As = gAlbedo.read(sp);
            if (As.a < 0.5) {
                // Emitter (night window or lamp head): its own radiance, not reflected light.
                gi += As.rgb * sender * min(R2 / (l2 + 0.5), 1.5) * 0.7;
                continue;
            }
            float ndlS = saturate(dot(Ns, r.sun.xyz));
            float sunS = (shadowed && ndlS > 0.0) ? bakedSunShadow(shadowMap, r.shadowMatrix, S.xyz, Ns, r.params.z, r.params.w, 0.0) : 1.0;
            float3 lampS = night ? lamps.read(sp).rgb : float3(0.0);
            float3 Es = r.sunColour.rgb * ndlS * sunS + lampS + r.sky.rgb * 0.5;
            gi += As.rgb * Es * sender * min(R2 / (l2 + 0.5), 2.0);
        }
        float ao = 1.0 - occluded / float(samples);
        gi /= float(samples);
        if (r.rt.x > 0.5) {
            // Ray-traced tier: traced sun ray and AO against the real area geometry. The darker of the
            // two keeps what only the raster path sees (trees, street pieces, landmarks).
            float2 t = rtLight.read(px).rg;
            vis = min(vis, t.r);
            ao = min(ao, t.g);
        }
        if (shadowed) vis = min(vis, bakedTerminator(ndlSun));
        float4 nowB = float4(vis, ao, 0.0, P.w);
        float4 nowA = float4(gi, 1.0);
        float alpha = 1.0;
        if (r.prevEye.w > 0.5) {
            float4 pc = r.prevViewProj * float4(P.xyz, 1.0);
            if (pc.w > 1e-4) {
                float2 puv = float2(pc.x / pc.w * 0.5 + 0.5, 0.5 - pc.y / pc.w * 0.5);
                if (puv.x > 0.0 && puv.y > 0.0 && puv.x < 1.0 && puv.y < 1.0) {
                    constexpr sampler nearestS(filter::nearest, address::clamp_to_edge);
                    float4 hb = histB.sample(nearestS, puv);
                    float prevDist = length(P.xyz - r.prevEye.xyz);
                    if (abs(hb.a - prevDist) < 0.04 * prevDist + 0.3) {
                        alpha = 0.2;
                        nowB.rg = mix(hb.rg, nowB.rg, alpha);
                        nowA.rgb = mix(histA.sample(nearestS, puv).rgb, nowA.rgb, alpha);
                    }
                }
            }
        }
        o.b = nowB; o.a = nowA;
        return o;
    }

    // Deferred night lamps: one camera-facing quad per lamp covering its light sphere, additive into
    // a half-resolution light buffer; windowed inverse-square falloff (UE4) with N.L.
    struct BakedLampOut {
        float4 position [[position]];
        float3 centre;
        float radius [[flat]];
        float3 colour [[flat]];
    };

    vertex BakedLampOut bakedLampVertex(uint vid [[vertex_id]], uint iid [[instance_id]],
                                        const device float4 *lights [[buffer(0)]],
                                        constant BakedUniforms &u [[buffer(1)]]) {
        float4 p = lights[iid * 2], c = lights[iid * 2 + 1];
        float2 corner = float2((vid & 1) != 0 ? 1.0 : -1.0, (vid & 2) != 0 ? 1.0 : -1.0);
        float3 toEye = u.eye.xyz - p.xyz;
        float dist = max(length(toEye), 1e-3);
        float3 v = toEye / dist;
        float3 axisU = cross(v, float3(0, 0, 1));
        axisU = length(axisU) < 1e-4 ? float3(1, 0, 0) : normalize(axisU);
        float3 axisV = cross(axisU, v);
        float3 world = p.xyz + v * min(p.w, dist * 0.5) + (axisU * corner.x + axisV * corner.y) * p.w * 1.5;
        BakedLampOut o;
        // Small (window) lights fade out by 450 m and their quads collapse beyond it (fill-rate).
        float fade = p.w < 10.0 ? 1.0 - smoothstep(300.0, 450.0, dist) : 1.0;
        o.position = fade > 0.0 ? u.matrix * float4(world, 1.0) : float4(0.0, 0.0, 2.0, 1.0);
        o.centre = p.xyz - u.eye.xyz;
        o.radius = p.w;
        o.colour = c.rgb * fade;
        return o;
    }

    fragment float4 bakedLampFragment(BakedLampOut in [[stage_in]],
                                      texture2d<float> gPos [[texture(0)]],
                                      texture2d<float> gNormal [[texture(1)]]) {
        uint2 px = uint2(in.position.xy);
        float4 P = gPos.read(px);
        if (P.w <= 0.0) discard_fragment();
        float3 L = in.centre - P.xyz;
        float d2 = dot(L, L);
        float r2 = in.radius * in.radius;
        if (d2 >= r2) discard_fragment();
        float3 N = normalize(gNormal.read(px).xyz * 2.0 - 1.0);
        float x2 = d2 / r2;
        float window = saturate(1.0 - x2 * x2);
        float falloff = window * window / (d2 + 1.0);
        return float4(in.colour * falloff * saturate(dot(N, L * rsqrt(max(d2, 1e-6)))), 0.0);
    }

    // Band-limited 5-scale fractured limestone / basalt rock (high-precision micro-detail,
    // crisp rock facets, horizontal bedding joints, and crevice pockets for trapped dirt)
    static inline float3 zuriRockEval(float2 uv, float wMeso, float wDet, float wFine, float wMicro) {
        float2 u1 = uv * 0.24;
        float n1 = bakedSoft(u1);
        float r1 = 1.0 - abs(n1 * 2.0 - 1.0);

        float r2 = 0.55;
        if (wMeso > 0.005) {
            float2 u2 = float2(0.8 * u1.x - 0.6 * u1.y, 0.6 * u1.x + 0.8 * u1.y) * 2.35 + float2(17.3, -11.7);
            float n2 = bakedSoft(u2);
            r2 = 1.0 - abs(n2 * 2.0 - 1.0);
        }

        float r3 = 0.52;
        if (wDet > 0.005) {
            float n3 = bakedSoftHP(uv, 2.0, float2(-31.1, 23.4));
            r3 = 1.0 - abs(n3 * 2.0 - 1.0);
        }

        float n4 = 0.5;
        if (wFine > 0.005) {
            n4 = bakedSoftHP(uv, 6.0, float2(7.1, -5.9));
        }

        float n5 = 0.5;
        if (wMicro > 0.005) {
            n5 = bakedSoftHP(uv, 15.0, float2(-9.3, 14.2));
        }

        // Subtle weathered limestone bedding ledges along the vertical coordinate (uv.y)
        float strata = 0.5 + 0.5 * sin(uv.y * 2.8 + n1 * 3.2 + r2 * 1.4);
        float h = r1 * 0.36
                + mix(0.55, r2, wMeso) * 0.28
                + mix(0.52, r3, wDet)  * 0.16
                + strata * 0.10
                + mix(0.50, n4, wFine) * 0.06
                + mix(0.50, n5, wMicro) * 0.04;

        float minR = min(r1, mix(1.0, r2, wMeso));
        float crack = pow(saturate((0.24 - minR) / 0.24), 1.45);
        return float3(h, crack, n5);
    }

    // Band-limited 5-scale sculpted pillowy 3D turf (exact verify_area.py _turf_height — rotated
    // octaves, crisp mossy cushions, ZERO grass strands)
    static inline float3 zuriTurfEval(float2 uv, float wMeso, float wDet, float wFine, float wMicro) {
        float2 u1 = uv * 0.30;
        float g1 = bakedSoft(u1 + float2(4.1, 9.7));
        float g2 = 0.55;
        if (wMeso > 0.005) {
            float2 u2 = float2(0.8 * u1.x - 0.6 * u1.y, 0.6 * u1.x + 0.8 * u1.y) * 2.3 + float2(-13.2, 21.5);
            g2 = bakedSoft(u2);
        }
        float g3 = 0.50;
        if (wDet > 0.005) {
            float2 u3 = float2(0.36 * u1.x - 0.93 * u1.y, 0.93 * u1.x + 0.36 * u1.y) * 5.6 + float2(27.4, -19.1);
            g3 = bakedSoft(u3);
        }
        float g4 = 0.50;
        if (wFine > 0.005) {
            g4 = bakedSoftHP(uv, 4.0, float2(-6.3, 8.9));
        }
        float g5 = 0.50;
        if (wMicro > 0.005) {
            g5 = bakedSoftHP(uv, 9.0, float2(11.2, -8.4));
        }
        float h = sqrt(saturate(g1)) * 0.44
                + mix(0.70, sqrt(saturate(g2)), wMeso) * 0.32
                + mix(0.50, g3, wDet) * 0.16
                + mix(0.50, g4, wFine) * 0.055
                + mix(0.50, g5, wMicro) * 0.025;
        float tone = g1 * 0.55 + mix(0.55, g2, wMeso) * 0.30 + mix(0.50, g3, wDet) * 0.15;
        return float3(h, tone, g5);
    }

    // Band-limited 5-scale compacted bare earth / laterite soil & coastal coral beach sand.
    // Uses high-precision integer-frequency noise for fine/micro octaves so close-up sand and dirt
    // stay silky-smooth with zero float32 stair-step flecks.
    static inline float3 zuriSoilSandEval(float2 uv, float isSand, float wMeso, float wDet, float wFine, float wMicro) {
        float m1 = bakedSoft(uv * 0.18 + float2(-5.3, 12.4));
        float2 p2 = float2(0.8 * uv.x - 0.6 * uv.y, 0.6 * uv.x + 0.8 * uv.y) * 0.68 + float2(9.1, -14.8);
        float m2 = bakedSoft(p2);

        float m3 = 0.5;
        if (wDet > 0.005) {
            if (isSand > 0.5) {
                // Soft wind-blown coastal sand ripples (~0.6 m wavelength), gently meandering
                float2 uvLocal = uv - floor(uv * (1.0 / 64.0)) * 64.0;
                float phase = (uvLocal.x * 0.72 + uvLocal.y * 0.69) * 9.5 + m1 * 4.2 + m2 * 1.8;
                float ripple = 0.5 + 0.5 * sin(phase);
                m3 = mix(ripple, bakedSoftHP(uv, 2.0, float2(3.2, -7.1)), 0.42);
            } else {
                float n3 = bakedSoftHP(uv, 2.0, float2(11.3, -8.7));
                m3 = 1.0 - abs(n3 * 2.0 - 1.0) * 0.48;
            }
        }

        float pebble = 0.0, m4 = 0.5;
        if (wFine > 0.005) {
            m4 = bakedSoftHP(uv, 5.0, float2(-17.3, 6.4));
            float pv = bakedSoftHP(uv, 8.0, float2(23.1, -15.9));
            pebble = smoothstep(0.76, 0.94, pv) * mix(0.85, 0.25, isSand);
        }

        float g5 = 0.5;
        if (wMicro > 0.005) {
            g5 = bakedSoftHP(uv, 14.0, float2(5.1, -18.4));
        }

        // Keep fine/micro height amplitude gentle so close-up sand reads as fine grains, not pits
        float fineW = mix(0.12, 0.06, isSand);
        float microW = mix(0.04, 0.02, isSand);
        float h = m1 * 0.30
                + mix(0.5, m2, wMeso) * 0.26
                + mix(0.5, m3, wDet)  * 0.24
                + mix(0.5, m4 + pebble * 0.28, wFine) * fineW
                + mix(0.5, g5, wMicro) * microW;
        return float3(h, pebble * wFine, g5);
    }

    // Band-limited multi-scale weathered Dar asphalt (same PBR rigor as terrain & mountains):
    // macro age/sun-bleach drift, subtle worn tire-track sheen, fine crushed-basalt mineral
    // aggregate with smooth micro-normals, and subtle hairline tar-sealed cracks up close.
    static inline float4 zuriAsphaltEval(float2 uv, float wMeso, float wDet, float wFine, float wMicro) {
        float a1 = bakedSoft(uv * 0.045 + float2(11.3, -4.7));
        float a2 = mix(0.5, bakedSoft(uv * 0.22 + float2(-7.1, 15.2)), wMeso);
        float a3 = mix(0.5, bakedSoftHP(uv, 2.0, float2(4.3, -9.8)), wDet);
        float agg = mix(0.5, bakedSoftHP(uv, 7.0, float2(-13.7, 8.2)), wFine);
        float micro = mix(0.5, bakedSoftHP(uv, 16.0, float2(19.4, -11.6)), wMicro);
        float mineral = smoothstep(0.78, 0.95, bakedSoftHP(uv, 12.0, float2(-5.2, 17.9))) * wFine;
        // Hairline sealed crack on older weathered stretches
        float cf = bakedSoft(uv * 0.34 + float2(57.0, 23.0));
        float crack = (1.0 - smoothstep(0.003, 0.011, abs(cf - 0.5))) * smoothstep(0.56, 0.72, a1) * wDet;
        float h = a2 * 0.38 + a3 * 0.32 + agg * 0.20 + micro * 0.10 - crack * 0.12;
        // x: height, y: macro age, z: mineral glint, w: crack
        return float4(h, a1 * 0.65 + a2 * 0.35, mineral, crack);
    }

    """
}
