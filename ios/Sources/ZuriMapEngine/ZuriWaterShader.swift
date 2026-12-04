import Foundation
import simd

/// The sea shared by the globe, the overview city and the baked tiles: the skill tiles' own ocean
/// (depth ramp from the coast, reef patches, fresnel sky, sun glint and shore foam), held still. It is
/// a pure function of the position in the Dar city frame (metres around `ZuriCityRenderer.origin`),
/// the distance from the shore and the view, so the three layers draw one continuous sea with no
/// clock and no ripples: a still map really is still, and the GPU only draws when something moves.
public nonisolated enum ZuriWaterShader {
    /// Metres per Mercator world unit at the city origin's latitude (2πR·cos(-6.835°)).
    /// Seconds on the water's clock. It only advances while the map shows sea or rivers close up (see
    /// `ZuriMapView`), so a still map away from water stays still and costs nothing.
    public nonisolated(unsafe) static var clock: Float = 0

    public static let darWorldMetres: Float = 39_790_203.3
    /// The city origin in Mercator world units (x east, y south, 0...1).
    public static let darMercator = SIMD2<Double>(0.6091666666666667, 0.519031303499069)
    /// Metres of shore distance per unit of the Dar coast distance field (0.5 = the coastline).
    public static let darCoastMetres: Float = 4176

    /// City-frame metres to the Dar coast texture: (x scale, x offset, y scale, y offset).
    /// `window` is the texture's (south, west, north, east) in degrees.
    public static func coastMapping(window: SIMD4<Float>) -> SIMD4<Float> {
        let projection = DioramaProjection(origin: ZuriCityRenderer.origin)
        let a = projection.local(longitude: Double(window.y), latitude: Double(window.z))   // uv (0, 0)
        let b = projection.local(longitude: Double(window.w), latitude: Double(window.x))   // uv (1, 1)
        let sx = 1 / (b.x - a.x), sy = 1 / (b.y - a.y)
        return SIMD4(Float(sx), Float(-a.x * sx), Float(sy), Float(-a.y * sy))
    }

    public static let msl = """
    // ---------- Zuri water (shared: globe, overview city, baked tiles) ----------
    static inline float zwHash(int2 c) {
        uint h = uint(c.x) * 0x8da6b343u + uint(c.y) * 0xd8163841u;
        h ^= h >> 15; h *= 0x2c1b3c6du; h ^= h >> 12; h *= 0x297a2d39u; h ^= h >> 15;
        return float(h & 0xffffffu) * (1.0 / 16777215.0);
    }
    // Smooth value noise on an integer lattice: exact at any cell number (no sin-hash blocks).
    static inline float zwNoise(float2 p) {
        float2 i = floor(p);
        float2 f = p - i;
        float2 w = f * f * (3.0 - 2.0 * f);
        int2 c = int2(i);
        return mix(mix(zwHash(c), zwHash(c + int2(1, 0)), w.x), mix(zwHash(c + int2(0, 1)), zwHash(c + int2(1, 1)), w.x), w.y);
    }
    static inline float zwFbm(float2 p) {
        return zwNoise(p) * 0.5 + zwNoise(p * 2.03) * 0.25 + zwNoise(p * 4.12) * 0.125;
    }
    // Value noise with its analytic gradient: (value, d/dx, d/dy).
    static inline float3 zwNoiseD(float2 p) {
        float2 i = floor(p);
        float2 f = p - i;
        float2 w = f * f * (3.0 - 2.0 * f);
        float2 dw = 6.0 * f * (1.0 - f);
        int2 c = int2(i);
        float a = zwHash(c), b = zwHash(c + int2(1, 0)), cc = zwHash(c + int2(0, 1)), dd = zwHash(c + int2(1, 1));
        float k1 = b - a, k2 = cc - a, k3 = a - b - cc + dd;
        return float3(a + k1 * w.x + k2 * w.y + k3 * w.x * w.y,
                      dw.x * (k1 + k3 * w.y), dw.y * (k2 + k3 * w.x));
    }
    // Moving water surface normal at time `t` (seconds): six directional swell trains with deep-water
    // dispersion (each crest travels at its real speed for its wavelength) plus drifting, domain-warped
    // gradient-noise chop. Every component fades out before its wavelength nears a few pixels, so
    // nothing aliases into sparkle; far away the sea settles into a calm, evenly lit mirror.
    // Precomputed swell train parameters: (dir.x, dir.y, k, w) and (len, amp) for the 6 deep-water trains.
    constant float4 zwWaveDirKW[6] = {
        float4(0.957237, 0.289305, 0.184800, 1.346434),
        float4(0.649780, 0.760122, 0.298064, 1.709973),
        float4(0.845390, 0.534149, 0.480748, 2.171667),
        float4(0.450473, 0.892790, 0.775400, 2.758020),
        float4(0.999724, 0.023499, 1.250645, 3.502689),
        float4(0.578832, 0.815447, 2.017170, 4.448420)
    };
    constant float2 zwWaveLenAmp[6] = {
        float2(34.000000, 0.110),
        float2(21.080000, 0.102),
        float2(13.069600, 0.094),
        float2( 8.103152, 0.086),
        float2( 5.023954, 0.078),
        float2( 3.114852, 0.070)
    };
    static inline float3 zwWaveNormal(float2 p, float mpp, float t) {
        float2 g = float2(0.0);
        for (int i = 0; i < 6; i++) {
            float len = zwWaveLenAmp[i].x;
            float fade = 1.0 - smoothstep(len * 0.12, len * 0.35, mpp);
            if (fade <= 0.0) break;
            float4 dk = zwWaveDirKW[i];
            float ph = dk.z * dot(dk.xy, p) - dk.w * t + float(i) * 1.7;
            g += dk.xy * (zwWaveLenAmp[i].y * cos(ph) * fade);
        }
        float2 drift = float2(1.1, 0.7) * t;
        float2 warp = float2(zwNoise(p * 0.013), zwNoise(p * 0.013 + float2(17.3, -9.1))) * 18.0;
        float2 q = p + warp + drift;
        float freq = 0.07, amp = 1.0;
        float2x2 rot = float2x2(float2(0.8, 0.6), float2(-0.6, 0.8));
        float2 gn = float2(0.0);
        // Three chop octaves (was five): the finer two only showed within a few metres of the camera
        // and cost as much as the rest of the sea.
        for (int o = 0; o < 3; o++) {
            float fade = 1.0 - smoothstep(0.08, 0.25, freq * mpp);
            if (fade <= 0.0) break;
            float3 nd = zwNoiseD(q * freq + float2(float(o) * 7.1, float(o) * -3.7));
            gn += nd.yz * freq * amp * fade;
            q = rot * q - drift * 0.35;
            freq *= 2.07; amp *= 0.5;
        }
        g += gn * 1.3;
        return normalize(float3(-g, 1.0));
    }
    // Open-sea surface ported from afl_ext's "Very fast procedural ocean" (Shadertoy MdXyzX), 2026-11-08:
    // 26 stacked exp(sin) waves (sharp crests, broad troughs) with his exact spectrum: each wave 1.18x
    // the frequency, 0.8x the weight and 1.07x the speed of the one before, each dragging the surface
    // along (0.38) for the next so crests bunch like real sea, plus his distance phase shift, and the
    // height is the weighted average of all waves. Units are 12 m, so the longest wave is 75 m and the
    // shortest about 1.2 m. The slope is the exact derivative, drag included (a 2x2 Jacobian carried
    // through the waves), so it matches his finite-difference normal without three evaluations.
    // Why the old sea looked like small waves crashing into each other: its waves grew 1.36x in
    // frequency but only lost 0.8x in weight, so each finer chop had MORE slope than the swell under
    // it (1.09x per wave) and 12 sparse waves interfered into cells. Here the slope falls 0.944x per
    // wave over a dense spectrum, so the swell leads and the chop rides on it.
    // One change for the map's top-down view: afl's directions (sin of a 1232.4 step) repeat on a
    // 7-point star, which from above reads as a lattice of round cells (fine from his low camera).
    // The same waves are spread over +-50 degrees of the wind by golden-ratio steps instead
    // (`tools/ocean-preview/ocean_preview.py` renders both and prints this table).
    // Each wave fades by its own footprint along its direction: seen low, waves whose crests run toward
    // the camera keep their detail and only the foreshortened ones go. What fades is returned in
    // `lost` (slope variance) so it becomes roughness, never a flat mirror.
    constant float2 zwOceanDir[26] = {
        float2(0.9867, 0.1628), float2(0.7206, 0.6933), float2(0.9398, 0.3417), float2(0.4829, 0.8757),
        float2(0.8208, 0.5712), float2(0.9960, 0.0890), float2(0.5886, 0.8084), float2(0.9282, 0.3720),
        float2(0.2199, 0.9755), float2(0.7335, 0.6797), float2(0.9963, 0.0855), float2(0.3954, 0.9185),
        float2(0.8787, 0.4773), float2(0.9857, -0.1682), float2(0.6140, 0.7893), float2(0.9706, 0.2406),
        float2(0.2466, 0.9691), float2(0.7931, 0.6091), float2(0.9999, -0.0117), float2(0.4828, 0.8758),
        float2(0.9209, 0.3897), float2(0.0917, 0.9958), float2(0.6878, 0.7259), float2(0.9894, 0.1452),
        float2(0.3395, 0.9406), float2(0.8485, 0.5293)
    };
    // Suffix sum of lost slope variance (amp*amp*0.09) for waves i..25, so zwSwell breaks as soon as
    // k * footMin > 0.9 instead of iterating through all remaining sub-pixel waves.
    constant float zwOceanLostTail[26] = {
        0.0250364, 0.0221675, 0.0196110, 0.0173327, 0.0153025, 0.0134933, 0.0118811, 0.0104444,
        0.0091640, 0.0080231, 0.0070064, 0.0061003, 0.0052929, 0.0045734, 0.0039322, 0.0033608,
        0.0028517, 0.0023979, 0.0019936, 0.0016332, 0.0013121, 0.0010260, 0.0007710, 0.0005438,
        0.0003413, 0.0001608
    };
    static inline float2 zwSwell(float2 p, float3 view, float mpp, float t, thread float &height, thread float &lost) {
        // Footprint across the view is foreshortened by the view's elevation (view.z).
        float2 vh = normalize(view.xy + 1e-5);
        float cz = max(view.z, 0.04);
        float cz2 = cz * cz;
        const float L = 12.0;                    // metres per afl unit
        const float gain = 0.89 / 4.9849;        // rms slope ~0.17; 1 / sum of all 26 weights
        float2 q = p * (1.0 / L);
        float shift = length(q) * 0.1;           // afl's wavePhaseShift
        float footMin = mpp * cz / L;            // smallest footprint over all directions, in units
        float2x2 J = float2x2(1.0);              // d(dragged position) / d(position)
        float k = 1.0, w = 1.0, om = 0.9042;     // om = sqrt(9.81 / L): deep-water speed of the 75 m wave
        float sumV = 0.0, sumW = 0.0;
        float2 g = float2(0.0);
        lost = 0.0;
        for (int i = 0; i < 26; i++) {
            if (k * footMin > 0.9) {
                // Every direction of this and all finer waves is below the pixel: add precomputed tail and exit.
                lost += zwOceanLostTail[i];
                break;
            }
            float amp = w * k * gain;
            float2 dir = zwOceanDir[i];
            float a = dot(dir, vh);
            float foot = mpp * sqrt(a * a + cz2 * (1.0 - a * a)) / L;
            float fade = 1.0 - smoothstep(0.35, 0.9, k * foot);
            lost += (1.0 - fade) * amp * amp * 0.09;   // rms of exp(sin-1)cos is ~0.3
            if (fade > 0.0) {
                float x = k * dot(dir, q) + om * t + shift;
                float c;
                float s = sincos(x, c);
                float wave = exp(s - 1.0);
                float dx = wave * c;
                float2 v = dir * J;                    // J^T dir
                g += v * (dx * amp * fade);
                sumV += wave * w * fade; sumW += w * fade;
                float drag = 0.38 * w * fade;
                J = J - float2x2(dir * v.x, dir * v.y) * (drag * k * wave * (c * c - s));
                q -= dir * (dx * drag);
            }
            k *= 1.18; w *= 0.8; om *= 1.07;
        }
        height = sumW > 0.0 ? sumV / sumW : 0.46;
        return g;
    }
    // How much of the surface detail survives at this pixel size (0 far, 1 close): used to widen the
    // sun highlight so lost detail turns into roughness instead of shimmer.
    static inline float zwDetail(float mpp) { return 1.0 - smoothstep(0.5, 6.0, mpp); }
    static inline float3 zwLinear(float3 c) { return pow(max(c, float3(0.0)), float3(2.2)); }
    // Metres covered by one pixel at `p` (the larger screen axis), for pattern level of detail.
    // Call it outside branches: derivatives need every lane.
    static inline float zwPixelMetres(float2 p) {
        return max(max(length(dfdx(p)), length(dfdy(p))), 1e-3);
    }

    // The skill tiles' fixed sun and sky (`DioramaBakedUniforms.lighting`), for layers without them.
    // Water's Schlick fresnel (F0 = 0.02), damped where pixel-scale roughness scatters the mirror.
    static inline float zwFresnel(float nv, float mpp) {
        float x = 1.0 - nv; float x2 = x * x;
        float f = 0.02 + 0.98 * (x2 * x2 * x);
        return f * mix(0.6, 0.85, saturate(1.0 - mpp * 0.15));
    }

    // Sky seen in the water: bright haze at the horizon, deeper blue overhead (never brighter than
    // the sky itself, so the horizon side doesn't wash out to white).
    static inline float3 zwSky(float3 sky, float up, bool night) {
        float3 horizon = night ? sky * 1.2 + float3(0.015, 0.02, 0.03) : sky * 1.25 + float3(0.05, 0.055, 0.06);
        float3 zenith = night ? sky * 0.7 : sky * float3(0.62, 0.75, 0.95);
        // The bright haze hugs the horizon and gives way quickly overhead, as a real sky does: wave
        // faces tilted toward the viewer reflect deeper blue, their backs the pale horizon.
        return mix(horizon, zenith, 1.0 - exp(-up * 5.0));
    }
    // The painted sky as the water sees it along the reflected ray `r`: the gradient above plus the
    // map sky's warm band toward a low sun, its cooler side opposite and the glow around the sun (or
    // moon), so the sea at golden hour mirrors the sky over it. No clouds (too costly per pixel).
    static inline float3 zwSkyR(float3 sky, float3 r, float3 sun, float3 sunColour, bool night) {
        float up = saturate(r.z);
        float3 c = zwSky(sky, up, night);
        float mu = saturate(dot(r, sun));
        if (!night) {
            float low = 1.0 - smoothstep(0.15, 0.7, sun.z);
            float toward = dot(normalize(r.xy + 1e-5), normalize(sun.xy + 1e-5)) * 0.5 + 0.5;
            float band = exp(-up * 7.0) * low;
            c = mix(c, c * float3(1.20, 0.96, 0.82) + sunColour * 0.10, band * toward * toward * sqrt(toward));
            c = mix(c, c * float3(0.92, 0.94, 1.06), band * (1.0 - toward) * 0.5);
            float m2 = mu * mu;
            c += sunColour * (m2 * m2 * m2 * 0.16);
        } else {
            float m4 = mu * mu; m4 *= m4;
            float m8 = m4 * m4; float m32 = m8 * m8; m32 *= m32;
            c += float3(0.30, 0.38, 0.60) * m32 * m8 * 0.06;
        }
        return c;
    }

    struct ZuriSeaLight { float3 sun; float3 colour; float3 sky; };
    static inline ZuriSeaLight zuriSeaLight(bool night) {
        ZuriSeaLight l;
        if (night) {
            l.sun = normalize(float3(-0.707, -0.636, 0.42));
            l.colour = float3(0.62, 0.72, 1.0) * 0.42;
            l.sky = float3(0.11, 0.17, 0.46) * 0.34;
        } else {
            l.sun = normalize(float3(-0.5, -0.45, 0.75));
            l.colour = float3(1.0, 0.82, 0.60) * 1.26;
            l.sky = float3(0.52, 0.64, 0.86) * 0.52;
        }
        return l;
    }

    // The skill ocean in linear light, held still. `d` metres from the shore (depth ramp), `coast`
    // signed shore distance for the foam line, `p` city-frame metres, `view` unit vector to the eye,
    // `mpp` metres per pixel (reef, wave and foam detail fade out before they could alias).
    static inline float3 zuriOceanLinear(float d, float coast, float2 p, float3 view, float mpp, bool night,
                                         float3 sun, float3 sunColour, float3 sky, float shadow, float3 pools, float t) {
        d = max(d, 0.0);
        float3 mid = float3(0.014289, 0.368216, 0.572395), deep = float3(0.007173, 0.121767, 0.339510);
        // The surface first (one swell pass gives slope, crest height and the detail lost to
        // distance); inshore the open swell eases off so the surf zone's breaking crests lead.
        float h0 = 0.4, lost = 0.0;
        float2 sg = zwSwell(p, view, mpp, t, h0, lost) * mix(0.4, 1.0, smoothstep(0.0, 6.0, d));
        float3 wn = normalize(float3(-sg, 1.0));
        float nv = saturate(dot(wn, view));
        // Real water depth instead of a colour ramp: a 1:20 sandy shelf to about 3 m at 60 m out, then
        // the reef slope. Light goes down to the seabed and back up through the refracted surface, so
        // the path is longer when seen low: shallow water is clear over sand from above and turns
        // turquoise, then deep blue, across the view. Red dies first, as in real tropical water. At the
        // waterline the depth is zero and the sea is simply wet sand, so no pale band runs the coast.
        float depth = d * 0.05 + max(d - 60.0, 0.0) * 0.12;
        float cosT = sqrt(1.0 - (1.0 - nv * nv) * 0.565);
        float path = depth * (1.0 + 1.0 / max(cosT, 0.2));
        float3 trans = exp(-float3(0.45, 0.10, 0.07) * path);
        // The seabed, seen through the moving surface (refraction wobbles it with the waves): pale coral
        // sand with darker reef and weed patches, sunlight caustics in the shallows by day.
        float2 bedP = p + wn.xy * depth * 0.7;
        float3 bed = float3(0.528396, 0.489576, 0.360917);   // wet sand, matching the beach's
        float coralVis = 1.0 - smoothstep(2.0, 8.0, mpp);
        float band = smoothstep(1.5, 5.0, d) * (1.0 - smoothstep(30.0, 70.0, d)) * coralVis;
        if (band > 0.0) {
            float coral = smoothstep(0.5, 0.58, zwFbm(bedP * 0.06 + float2(3.0, -1.0))) * band;
            bed = mix(bed, float3(0.105649, 0.133209, 0.070740), coral * 0.75);
        }
        float caustVis = (1.0 - smoothstep(1.5, 5.0, mpp)) * exp(-depth * 0.35) * (night ? 0.0 : 1.0) * (1.0 - 0.8 * shadow);
        if (caustVis > 0.02) {
            float caust = 1.0 - abs(zwNoise(bedP * 0.55 + zwNoise(bedP * 0.21 + t * 0.05) * 2.0 + t * 0.12) * 2.0 - 1.0);
            float c2 = caust * caust; c2 *= c2 * c2;
            bed *= 1.0 + c2 * 0.7 * caustVis;
        }
        // Light scattered back by the water itself: brighter turquoise over the shelf, ocean blue deep.
        float3 body = mix(mid * 0.8, deep, smoothstep(4.0, 30.0, depth));
        float3 base = bed * trans + body * (1.0 - trans);
        // Surf zone (the first ~16 m off the beach), only close up: the foam of the waves reaching the
        // shore: a lacy swash line on the beach edge, two broken lines of breaking crests further out,
        // each trailing thinning foam shoreward. The line positions wander along the shore, so it never
        // reads as offset rings.
        float surfVis = 1.0 - smoothstep(1.5, 5.0, mpp);
        float foam = 0.0;
        if (coast < 16.0 && surfVis > 0.0) {
            float c = max(coast, 0.0);
            float cw = c + (zwNoise(p * 0.045) - 0.5) * 3.5;
            float lace = smoothstep(0.38, 0.72, zwNoise(p * 0.9 + zwNoise(p * 0.23) * 3.0 + float2(t * 0.15, 0.0)) * 0.65 + zwNoise(p * 2.1 + 5.3) * 0.35);
            // Waves rolling in: two sets of breaking crests per 8 s cycle travel from ~15 m out to the
            // beach, each a bright crest with a steep lit face, a shaded trough ahead of it and thinning
            // foam behind; the swash edge runs up and drains back in time with them. Along the shore the
            // timing wanders, so the sets arrive as broken, staggered lines.
            float along = zwNoise(p * 0.015) * 0.7 + zwNoise(p * 0.06) * 0.15;
            float broken = smoothstep(0.25, 0.55, zwNoise(p * 0.08 + float2(11.0, -4.0)));
            float rolls = 0.0, face = 0.0;
            for (int k = 0; k < 2; k++) {
                float ph = fract(t / 8.0 + along + float(k) * 0.5);
                float crest = 15.0 * (1.0 - ph);
                float life = smoothstep(0.0, 0.15, ph) * (1.0 - smoothstep(0.85, 1.0, ph));
                float dx = cw - crest;
                rolls = max(rolls, exp(-dx * dx / (0.6 + ph * 1.2)) * life * broken * (0.5 + 0.5 * lace));
                rolls = max(rolls, (dx > 0.0 ? saturate(1.0 - dx / (3.0 + 4.0 * ph)) : 0.0) * life * broken * lace * 0.45);
                face += (smoothstep(-2.5, 0.0, dx) - smoothstep(0.0, 0.6, dx)) * life * (1.0 - ph * 0.5);
                face -= smoothstep(-5.0, -2.5, dx) * (1.0 - smoothstep(-2.5, -0.5, dx)) * life * 0.5;
            }
            // The edge foam lives and dies with the swash on the sand (same phase as the land shader:
            // quick uprush, slow drain): thick and wide as a wave runs up, gone once it has drained.
            // No foam is left standing at the waterline, so the shore edge never reads as a fixed line.
            float wph = fract(t / 8.0 + along);
            float up = wph < 0.28 ? smoothstep(0.0, 0.28, wph) : 1.0 - smoothstep(0.28, 1.0, wph);
            float swash = (1.0 - smoothstep(0.0, 0.5 + 2.0 * up + 0.6 * zwNoise(p * 0.2), c)) * up * 0.6;
            base *= 1.0 + face * 0.18 * surfVis;
            foam = max(swash * (0.6 + 0.4 * lace), rolls) * surfVis;
        }
        if (night) { base *= 0.13; body *= 0.13; }
        float crest = smoothstep(0.42, 0.78, h0) * (1.0 - smoothstep(0.6, 3.0, mpp));
        // Wave detail too small to draw still tilts the surface on average: it lowers the mirror a
        // little and widens the sun's path, so the far sea stays textured instead of glassy.
        float lostSlope = sqrt(lost);
        float nvE = saturate(nv + lostSlope * 0.3);
        // Physical Schlick fresnel, uncapped: the sea keeps its own colour from above and becomes a
        // near mirror of the sky toward the horizon.
        float fnvE = 1.0 - nvE; float fnvE2 = fnvE * fnvE;
        float fresnel = 0.02 + 0.98 * (fnvE2 * fnvE2 * fnvE);
        float3 r = reflect(-view, wn);
        // A ray reflected downward sees the back of another wave, not the bright horizon: deep water
        // with a dim sky in it. This is what gives a sea seen away from the sun its dark wave backs.
        float below = smoothstep(0.0, -0.15, r.z);
        r.z = max(r.z, 0.02);
        // The app's painted sky in the reflection (gradient, warm golden band, sun glow).
        float3 skyR = zwSkyR(sky, r, sun, sunColour, night);
        skyR = mix(skyR, skyR * 0.4 + body * 0.6, below * 0.85);
        // Sun glint on the half vector with a GGX lobe (peak 1): its long tail stretches into a
        // glitter path toward the viewer at low angles instead of a round blob. A crisp core plus a
        // wider sheen, widened by the lost wave detail and the pixel footprint, never sub-pixel
        // sparks that the temporal upscaler would turn into flicker.
        float rough = clamp(0.09 + lostSlope * 0.9 + mpp * 0.01, 0.09, 0.45);
        float nh = saturate(dot(wn, normalize(view + sun)));
        float aCore = rough * rough * 0.25, aSheen = rough * rough;
        float dc = aCore / (nh * nh * (aCore - 1.0) + 1.0), ds = aSheen / (nh * nh * (aSheen - 1.0) + 1.0);
        float glint = min(dc * dc * (night ? 0.8 : 1.6) + ds * ds * (night ? 0.08 : 0.22), night ? 0.6 : 1.4)
                    * smoothstep(-0.02, 0.05, sun.z);
        sky = skyR;
        // Light seen through the surface tilts with the waves too (subtle body shading).
        // Troughs read deeper and crests catch the light: more drama without any motion.
        base *= 0.9 + 0.15 * saturate(dot(wn, sun));
        // Seascape body light: wrapped diffuse (bright where the wave faces turn to the sun) and
        // subsurface green-blue in the crests, both in the water's own colour.
        float3 waterC = night ? float3(0.02, 0.035, 0.04) : float3(0.48, 0.72, 0.62);
        float wrap = pow(saturate(dot(wn, sun) * 0.4 + 0.6), 80.0);
        base += waterC * wrap * 0.12 * (1.0 - 0.6 * shadow);
        // Looking toward the sun, light shines through the thin crests (afl_ext's subsurface term):
        // a green-turquoise glow on the wave tops, strongest seen low into the light.
        float back = saturate(dot(normalize(-view.xy + 1e-5), normalize(sun.xy + 1e-5)));
        back = back * back * (1.0 - saturate(view.z)) * (night ? 0.0 : 1.0);
        base += waterC * crest * (0.18 + 0.45 * back) * smoothstep(2.0, 10.0, d);
        // Energy-conserving mix: what the surface reflects it no longer lets through, so the sea keeps
        // its own colour from above and becomes a sky mirror only towards the horizon, from any side.
        float3 colour = base * (1.0 - fresnel) + sky * fresnel + sunColour * glint * (0.35 + 0.65 * min(fresnel / 0.6, 1.0));
        // Foam is lit like a rough white surface: sun and sky by day, a faint moonlit grey at night.
        float3 foamC = night ? float3(0.05) : min(sunColour * max(sun.z, 0.0) * 0.55 + sky * 0.9, float3(1.0));
        colour = mix(colour, foamC, saturate(foam) * 0.85);
        if (!night) colour *= 1.0 - 0.45 * shadow;
        else colour = colour * 0.35 + pools * 0.9;
        return colour;
    }

    // The skill tiles' tone curve and display encoding (the engine draws to a non-sRGB target).
    static inline float3 zuriDisplay(float3 colour, bool night) {
        if (night) {
            colour = 1.0 - exp(-colour * 1.3);
        } else {
            float luma = dot(colour, float3(0.2126, 0.7152, 0.0722));
            colour = max(mix(float3(luma), colour, 1.18), float3(0.0));
            float3 over = max(colour - 0.72, float3(0.0));
            colour = min(colour, float3(0.72)) + 0.28 * (1.0 - exp(-over / 0.28));
        }
        return pow(saturate(colour), float3(1.0 / 2.2));
    }

    // The sea for layers without baked light (overview city, globe): display colour.
    static inline float3 zuriOcean(float d, float2 p, float3 view, float mpp, bool night, float3 sunDir, float t) {
        ZuriSeaLight l = zuriSeaLight(night);
        if (length(sunDir) > 1e-3) l.sun = normalize(sunDir);
        return zuriDisplay(zuriOceanLinear(d, 99.0, p, view, mpp, night, l.sun, l.colour, l.sky, 0.0, float3(0.0), t), night);
    }

    // Rivers, ponds, creeks and pools: the same moving surface, calmer, with depth-absorbed body
    // colour, fresnel sky and a filtered sun highlight. `base` is the water's own colour (linear).
    static inline float3 zuriInlandLinear(float3 base, float2 p, float3 view, float mpp, bool night, float3 sun,
                                          float3 sunColour, float3 sky, float shadow, float3 pools, float t, float calm) {
        float3 wn = zwWaveNormal(p * 1.8, mpp * 1.8, t * 0.6);
        wn = normalize(float3(wn.xy * calm * mix(0.35, 1.0, sqrt(saturate(view.z))), 1.0));
        float nv = saturate(dot(wn, view));
        float fresnel = zwFresnel(nv, mpp);
        float3 r = reflect(-view, wn);
        r.z = max(r.z, 0.02);
        float3 skyR = zwSkyR(sky, r, sun, sunColour, night);
        float rough = clamp(0.10 + mpp * 0.05, 0.10, 0.42);
        float rs = saturate(dot(r, sun));
        float glint = min(pow(rs, 2.0 / (rough * rough)) * 1.2 + pow(rs, 0.5 / (rough * rough)) * 0.15, 1.0);
        base *= 0.9 + 0.15 * saturate(dot(wn, sun));
        float3 colour = base * (1.0 - fresnel) + skyR * fresnel + sunColour * glint * (1.0 - shadow) * (0.35 + 0.65 * fresnel / 0.6);
        if (!night) colour *= 1.0 - 0.45 * shadow;
        else colour = colour * 0.35 + pools * 0.9;
        return colour;
    }
    """
}
