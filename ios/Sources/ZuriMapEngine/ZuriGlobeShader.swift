import Foundation

nonisolated extension ZuriGlobeRenderer {
    public static let source = """
    #include <metal_stdlib>
    using namespace metal;

    struct GlobeUniforms {
        float4x4 viewProjection;
        float4x4 inverseViewProjection;
        float4x4 earthToLocal;
        float4 eye;
        float4 camera;
        float4 mercator;
        float4 tanzania;
        float4 dar;
        float4 screen;
        float4 light;
        float4 mercatorLow;
        float4 ground;
        float4 terrain;
        float4 relief;
        float4 h0;
        float4 h1;
        float4 h2;
        float4 h3;
        float4 serviceArea;
        float4 areaBox;
        float4 flags;
    };

    \(ZuriLightingMood.msl)

    constant float R = 6378137.0;

    \(ZuriGroundHeights.msl)
    constant float PI_F = 3.14159265358979;

    // Palette (sRGB), from the city's style: pale sky-blue sea, dusty Dar ground, purple-blue shadows.
    constant float3 DAY_DEEP = float3(0.510, 0.769, 0.910);
    constant float3 DAY_SEA = float3(0.620, 0.835, 0.937);
    constant float3 DAY_SHALLOW = float3(0.761, 0.918, 0.957);
    constant float3 CITY_GROUND = float3(0.804, 0.733, 0.596);   // #CDBB98, the baked tiles' residential ground
    constant float3 DAY_OUTLINE = float3(0.851, 0.596, 0.329);
    constant float3 DAY_SPACE_TOP = float3(0.659, 0.792, 0.925);
    constant float3 DAY_SPACE = float3(0.812, 0.890, 0.961);    // #CFE3F5 haze top
    constant float3 DAY_HALO = float3(0.957, 0.984, 1.0);
    constant float3 DAY_HORIZON = float3(0.663, 0.796, 0.922);  // #A9CBEB fog
    constant float3 SHADOW_TINT = float3(0.494, 0.490, 0.702);   // #7E7DB3
    // The globe from orbit: dark space with only the globe lit, a thin blue rim of atmosphere, a dark
    // ocean that lightens over the shelf, and a natural dim far side (no purple dusk).
    constant float3 GLOBE_SPACE_TOP = float3(0.004, 0.006, 0.016);   // #010204 near black
    constant float3 GLOBE_SPACE = float3(0.012, 0.020, 0.047);       // #03050C
    constant float3 GLOBE_HALO = float3(0.380, 0.600, 1.0);          // #6199FF
    constant float3 GLOBE_SHADE = float3(0.150, 0.165, 0.230);       // the dim far side of the land
    constant float3 GLOBE_DEEP = float3(0.031, 0.106, 0.212);        // #081B36 open ocean
    constant float3 GLOBE_SEA = float3(0.051, 0.165, 0.302);         // #0D2A4D offshore
    constant float3 GLOBE_SHELF = float3(0.110, 0.322, 0.420);       // #1C526B continental shelf
    constant float3 GLOBE_NIGHT_DEEP = float3(0.012, 0.031, 0.082);
    constant float3 GLOBE_NIGHT_SEA = float3(0.020, 0.051, 0.125);
    constant float3 ROCK = float3(0.612, 0.553, 0.529);              // warm stone #9C8D87
    constant float3 ROCK_HIGH = float3(0.545, 0.522, 0.580);         // cool high rock #8B8594
    constant float3 NIGHT_DEEP = float3(0.055, 0.137, 0.322);
    constant float3 NIGHT_SEA = float3(0.082, 0.200, 0.420);
    constant float3 NIGHT_SHALLOW = float3(0.133, 0.302, 0.553);
    constant float3 NIGHT_LAND_TINT = float3(0.17, 0.20, 0.30);
    constant float3 NIGHT_OUTLINE = float3(0.957, 0.659, 0.353);
    constant float3 NIGHT_SPACE = float3(0.008, 0.012, 0.035);
    constant float3 NIGHT_HALO = float3(0.310, 0.545, 1.0);
    constant float3 NIGHT_HORIZON = float3(0.105, 0.180, 0.380);
    constant float3 CITY_LIGHT = float3(1.0, 0.74, 0.40);

    float hash(float2 p) { return fract(sin(dot(p, float2(127.1, 311.7))) * 43758.5453); }
    float noise(float2 p) {
        float2 i = floor(p), f = fract(p);
        float2 w = f * f * (3.0 - 2.0 * f);
        return mix(mix(hash(i), hash(i + float2(1, 0)), w.x), mix(hash(i + float2(0, 1)), hash(i + float2(1, 1)), w.x), w.y);
    }
    // Value noise on a lattice that wraps every 289 cells, so it stays well behaved at the huge cell
    // numbers of a street-level Mercator position (and has no seam where it wraps).
    float wrappedNoise(float2 p) {
        float2 i = floor(p), f = fract(p);
        float2 w = f * f * (3.0 - 2.0 * f);
        float2 a = fmod(i, 289.0), b = fmod(i + 1.0, 289.0);
        return mix(mix(hash(a), hash(float2(b.x, a.y)), w.x), mix(hash(float2(a.x, b.y)), hash(b), w.x), w.y);
    }

    \(ZuriWaterShader.msl)

    \(ZuriStyle.msl)

    // Physical light from orbit: a warm, softened sun (golden near the terminator) and a deep cool sky
    // by day, moonlight by night. Lower than full white so the globe reads dramatic, not blown out.
    constant float3 SUN_DAY = float3(0.98, 0.86, 0.70);
    constant float3 SUN_LOW = float3(1.00, 0.56, 0.30);
    constant float3 SKY_DAY = float3(0.15, 0.20, 0.32);
    constant float3 SUN_MOON = float3(0.30, 0.38, 0.62);
    constant float3 SKY_MOON = float3(0.05, 0.07, 0.13);

    // The sun's colour at a point by its height above the local horizon (n.l): warm gold at the
    // terminator, a soft warm white high up.
    float3 globeSun(float ndl, bool night) { return night ? SUN_MOON : mix(SUN_LOW, SUN_DAY, smoothstep(0.0, 0.5, ndl)); }
    // A filmic shoulder so lit land never clips to white.
    float3 globeTone(float3 c) { return 1.0 - exp(-c * 1.3); }

    float2 globeWorldUV(float latDeg, float lonDeg) { return float2((lonDeg + 180.0) / 360.0, (90.0 - latDeg) / 180.0); }

    // The globe's land is real geometry: every mesh vertex is pushed out of the sphere by the world's
    // real elevation (`globe_height.zr16`, baked by tools/zuri-globe/make_globe_height.py with its
    // ridges sharpened), hugely exaggerated so every range stands up from orbit, and lit by the true
    // normal, valley shade and cast shadows of that surface. Nothing on land is painted on.
    constant float GLOBE_LIFT_REF = 330000.0;   // metres at the top of the world, seen from orbit
    constant float GLOBE_TEXEL_M = 9784.0;      // one height texel north to south, metres

    // Metres of lift for the highest ground at this zoom: full from orbit, tapering smoothly down
    // to true real-world height (8600 m = TOP_METRES) so Tanzania's mountains (Kilimanjaro, Meru,
    // Ngorongoro, Usambara) stay in crisp 3D relief even when zoomed all the way in.
    float globeLiftScale(float zoom) {
        return max(GLOBE_LIFT_REF * exp2(-max(zoom - 3.0, 0.0) * 0.6), 8600.0);
    }

    // Samples the global DEM outside Tanzania and blends smoothly into the high-resolution
    // country-wide Tanzania DEM (`tanzania_height.zr16`, ~650 m/texel) inside `u.tanzania`.
    // Blended in progressively as you zoom past continent view (`zoom 5.5..8.0`) so East Africa
    // stays 100% seamless with the global DEM from orbit (zero rectangular dent or border step).
    float sampleGlobeOrTzHeight(float2 wuv, constant GlobeUniforms &u,
                                texture2d<float> heights, texture2d<float> tzHeights,
                                sampler ls, float mip) {
        float hGlob = heights.sample(ls, wuv, level(mip)).r;
        if (u.flags.x < 0.5) return hGlob;
        float tzZoomW = smoothstep(5.5, 8.0, u.camera.w);
        if (tzZoomW <= 0.0) return hGlob;
        float lat = 90.0 - wuv.y * 180.0;
        float lon = wuv.x * 360.0 - 180.0;
        float4 tw = u.tanzania; // x=south, y=west, z=north, w=east
        float insideLat = min(lat - tw.x, tw.z - lat);
        float insideLon = min(lon - tw.y, tw.w - lon);
        float inside = min(insideLat, insideLon);
        if (inside > 0.0) {
            float2 tuv = float2((lon - tw.y) / (tw.w - tw.y), (tw.z - lat) / (tw.z - tw.x));
            float tzMip = max(mip - 2.0, 0.0);
            float hTz = tzHeights.sample(ls, saturate(tuv), level(tzMip)).r;
            float w = smoothstep(0.0, 0.6, inside) * tzZoomW;
            return mix(hGlob, hTz, w);
        }
        return hGlob;
    }

    // The lift eases down to the Dar patch's own ground while that patch is drawn.
    float globeDarFade(float2 world, constant GlobeUniforms &u) {
        if (u.relief.z < 0.5) return 1.0;
        float lat = 90.0 - world.y * 180.0, lon = world.x * 360.0 - 180.0;
        float outside = max(max(u.dar.x - lat, lat - u.dar.z), max(u.dar.y - lon, lon - u.dar.w));
        return smoothstep(0.0, 1.2, outside);
    }

    // The shape of the land, 0..1 (1 = the roof of the world), exactly 0 in the sea. Read at the
    // detail the globe mesh is drawn with this frame (`serviceArea.w`), so props stand on its surface.
    float globeTerrain(float2 world, constant GlobeUniforms &u, texture2d<float> heights, sampler s) {
        return heights.sample(s, world, level(u.serviceArea.w)).r * globeDarFade(world, u);
    }

    // How far the globe's ground stands out of the sphere (metres).
    // Every prop standing on the globe uses this, so trees and labels sit on the ground.
    float globeLift(float2 world, constant GlobeUniforms &u, texture2d<float> heights, sampler s) {
        float k = globeLiftScale(u.camera.w);
        if (k <= 0.0) return 0.0;
        return globeTerrain(world, u, heights, s) * k;
    }

    struct SkyOut { float4 position [[position]]; float2 ndc; };

    vertex SkyOut zuriSkyVertex(uint vid [[vertex_id]], constant GlobeUniforms &u [[buffer(1)]]) {
        float2 p = float2((vid << 1) & 2, vid & 2) * 2.0 - 1.0;
        SkyOut o; o.position = float4(p, 0.0, 1.0); o.ndc = p; return o;
    }

    // Latitude (degrees) of a point given in the centre's local frame (sphere centre at (0,0,-R)).
    float localLatitude(float3 q, float lat0) {
        float3 s = normalize(q + float3(0.0, 0.0, R));
        return asin(clamp(s.y * cos(lat0) + s.z * sin(lat0), -1.0, 1.0)) * 180.0 / PI_F;
    }

    // Weather and sun for the flat map's sky (`ZuriSkyParams`).
    struct SkyParams { float4 sun; float4 sunColour; float4 clouds; float4 flash; float4 misc; };

    // Cloud field: five octaves of wrapped value noise (each octave exactly twice the last, so the
    // whole field repeats on the lattice's 289-cell period and the drift can wrap without a seam).
    // `detail` (1..5) fades the fine octaves out with distance so far cloud never sparkles.
    float skyCloudNoise(float2 p, float detail) {
        float n = 0.0, a = 0.5, sum = 0.0;
        for (int i = 0; i < 5; i++) {
            float k = saturate(detail - float(i));
            if (k <= 0.0) break;
            n += (wrappedNoise(p) - 0.5) * a * k; sum += a; p *= 2.0; a *= 0.5;
        }
        return 0.5 + n / max(sum, 1e-3) * 1.6;
    }

    // 3D value noise for cloud billows (no wrap needed: only fine detail, it may repeat).
    float cloudHash3(float3 p) { return fract(sin(dot(p, float3(127.1, 311.7, 74.7))) * 43758.5453); }
    float cloudNoise3(float3 p) {
        float3 i = floor(p), f = fract(p);
        f = f * f * (3.0 - 2.0 * f);
        float a = mix(mix(cloudHash3(i), cloudHash3(i + float3(1, 0, 0)), f.x),
                      mix(cloudHash3(i + float3(0, 1, 0)), cloudHash3(i + float3(1, 1, 0)), f.x), f.y);
        float b = mix(mix(cloudHash3(i + float3(0, 0, 1)), cloudHash3(i + float3(1, 0, 1)), f.x),
                      mix(cloudHash3(i + float3(0, 1, 1)), cloudHash3(i + float3(1, 1, 1)), f.x), f.y);
        return mix(a, b, f.z);
    }
    // Density of the cumulus slab at a point: `xy` metres (wind applied), `h` 0 at the base, 1 at the top.
    float cloudDensity(float2 xy, float h, float threshold, float dist, float dark) {
        if (h <= 0.0 || h >= 1.0) return 0.0;
        // Where clouds stand: cells of about 1.4 km of the wrapped field (same period as the drift wrap).
        float cov = skyCloudNoise(xy / 1400.0, 3.0);
        // Flat base, domed tops: the threshold rises with height, more steeply near the top.
        float need = threshold + 0.10 * h + 0.32 * h * h;
        float d = cov - need;
        if (d < -0.12) return 0.0;
        // Billows: 3D noise eats the edges; fine octave only while near enough to see it.
        float3 p = float3(xy, h * 1800.0) / 420.0;
        float e = cloudNoise3(p) * 0.65;
        float fine = 1.0 - smoothstep(6000.0, 16000.0, dist);
        e += cloudNoise3(p * 2.7 + 5.3) * 0.35 * fine;
        d -= (e - 0.35) * 0.20 * (0.6 + h);
        // Soft underside in the first metres of the base.
        d *= smoothstep(0.0, 0.06, h);
        return saturate(d * mix(7.0, 5.0, dark));
    }

    // The flat map's sky along `dir` (local, z up): a soft gradient that meets the ground haze exactly
    // at the horizon, the sun (or moon and stars), and one layer of painterly cumulus that drifts with
    // the wind, greys and lowers in rain, and lights up with lightning.
    float3 flatSkyColour(float3 dir, float3 eye, float2 pix, constant SkyParams &w, bool night, constant GlobeUniforms &gu) {
        // Cinematic Miniature: the horizon is the haze colour of this bearing (pale gold toward the sun,
        // soft blue-violet opposite; teal toward the moon and a warm city glow away at night).
        bool cine = gu.h1.w > 0.5;
        float3 horizon = cine ? zuriCineHorizon(dir.xy, gu.h0, gu.h1, gu.h2) : (night ? NIGHT_HORIZON : DAY_HORIZON * 1.12);
        float cover = w.clouds.x, dark = w.clouds.y;
        float3 S = normalize(w.sun.xyz);
        float low = w.sunColour.w;
        float el = dir.z;
        float rise = smoothstep(-0.02, 0.62, el);
        float3 zenith = cine ? gu.h3.rgb : (night ? float3(0.010, 0.018, 0.055) : float3(0.30, 0.50, 0.84));
        zenith = mix(zenith, night ? float3(0.035, 0.040, 0.055) : float3(0.40, 0.44, 0.50), dark * 0.85);
        float3 sky = mix(horizon, zenith, pow(rise, 0.8));
        // Above the horizon (never at it, so the ground haze stays seamless): a warm band toward a low
        // sun, a cooler one opposite, and the glow around the sun or moon.
        float above = smoothstep(0.0, 0.035, el);
        float mu = dot(dir, S);
        float2 hd = normalize(dir.xy + 1e-5), hs = normalize(S.xy + 1e-5);
        float toward = dot(hd, hs) * 0.5 + 0.5;
        float clearSky = 1.0 - dark * 0.8;
        if (!night) {
            float band = exp(-max(el, 0.0) * 7.0) * low * clearSky;
            sky = mix(sky, sky * float3(1.20, 0.96, 0.82) + w.sunColour.rgb * 0.10, above * band * pow(toward, 2.5));
            sky = mix(sky, sky * float3(0.92, 0.94, 1.06), above * band * (1.0 - toward) * 0.5);
            sky += w.sunColour.rgb * (pow(max(mu, 0.0), 6.0) * 0.16 + pow(max(mu, 0.0), 90.0) * 0.45) * above * clearSky;
        } else {
            sky += float3(0.30, 0.38, 0.60) * pow(max(mu, 0.0), 40.0) * 0.18 * above * clearSky;
            // The city's sodium glow lifts the lowest sky.
            sky += CITY_LIGHT * 0.06 * exp(-max(el, 0.0) * 9.0) * above;
            // Stars, fixed to the sky (cells on the direction, round points about 2 px wide).
            float3 g = dir * 300.0;
            float3 cell = floor(g);
            float hs3 = fract(sin(dot(cell, float3(12.9898, 78.233, 37.719))) * 43758.5453);
            float3 off = float3(fract(hs3 * 13.1), fract(hs3 * 71.7), fract(hs3 * 29.3)) * 0.5 + 0.25;
            float d = length(fract(g) - off);
            float star = step(0.9965, hs3) * smoothstep(0.30, 0.0, d) * (0.55 + 0.45 * fract(hs3 * 977.0));
            float twinkle = 0.75 + 0.25 * sin(w.misc.x * 3.0 + hs3 * 400.0);
            sky += float3(0.92, 0.95, 1.0) * star * twinkle * smoothstep(0.03, 0.25, el) * (1.0 - dark);
        }
        // Sun disc or moon, softened at the rim.
        float disc = smoothstep(0.99955, 0.99975, mu);
        float3 discColour = night ? float3(0.86, 0.90, 1.0) * (0.85 + 0.15 * noise(dir.xy * 900.0))
                                  : mix(float3(1.0, 0.97, 0.90), w.sunColour.rgb, 0.45) * 1.6;
        float sunVisible = above;

        // Clouds: a layer at 1.8 km (1.1 km in storms) above the ground, seen from below.
        float3 colour = sky;
        // High cirrus at 7.5 km first (behind everything): thin wind-combed streaks.
        if (el > 0.01 && eye.z < 7000.0) {
            float t = (7500.0 - eye.z) / el;
            float2 p = (eye.xy + dir.xy * t + w.clouds.zw * 1.7) / 5200.0;
            float2 st = float2(p.x * 0.45 + p.y * 0.2, p.y * 2.4 - p.x * 0.3);
            float c = skyCloudNoise(st, clamp(4.0 - log2(max(t, 1.0) / 9000.0), 1.0, 4.0));
            float cir = smoothstep(0.55, 0.85, c) * smoothstep(0.01, 0.12, el) * (0.55 - 0.4 * dark);
            float3 cc = night ? float3(0.10, 0.12, 0.18) : mix(float3(1.0, 0.97, 0.93), w.sunColour.rgb, 0.4 * low);
            colour = mix(colour, cc, cir * 0.6);
        }
        // Volumetric cumulus: a real slab of cloud (base 1.5 km, 1.1 km in storms) marched through
        // along the view ray. A wide coverage field decides where clouds stand, the height profile
        // rounds every cloud into a flat-bottomed, domed tower, and 3D noise erodes the edges into
        // billows. Each step is lit by a short shadow probe toward the sun (Beer-Lambert plus the
        // "powder" darkening of dense cores), so tops glow, bases shade and towers cast onto each other.
        float shape = 0.0;
        float base = mix(1500.0, 1050.0, dark);
        float topH = base + mix(1300.0, 2400.0, dark);
        if (el > 0.003 && eye.z < base && cover > 0.02) {
            float t0 = (base - eye.z) / el;
            float t1 = min((topH - eye.z) / el, t0 + 9000.0);
            if (t0 < 70000.0) {
                float threshold = mix(0.62, 0.36, cover);
                float3 sunL = night ? normalize(float3(-0.35, 0.45, 0.82)) : S;
                float3 litC = night ? float3(0.20, 0.23, 0.32) : mix(float3(1.0, 0.985, 0.96), w.sunColour.rgb, 0.45 * low) * 1.05;
                litC = mix(litC, night ? float3(0.08, 0.085, 0.10) : float3(0.62, 0.64, 0.68), dark);
                float3 ambTop = night ? float3(0.06, 0.07, 0.11) : mix(zenith, float3(0.80, 0.84, 0.90), 0.55);
                float3 ambBase = night ? float3(0.03, 0.035, 0.06) : float3(0.46, 0.52, 0.62);
                ambBase = mix(ambBase, night ? float3(0.02, 0.022, 0.03) : float3(0.24, 0.26, 0.31), dark);
                float phase = 0.55 + 0.9 * pow(max(dot(dir, sunL), 0.0), 6.0);
                const int STEPS = 12;
                float dt = (t1 - t0) / float(STEPS);
                float jitter = fract(sin(dot(pix + dir.xy * 997.0, float2(12.9898, 78.233))) * 43758.5453);
                float trans = 1.0;
                float3 acc = float3(0.0);
                float2 wind = w.clouds.zw;
                for (int k = 0; k < STEPS; k++) {
                    float t = t0 + (float(k) + jitter) * dt;
                    float3 q = eye + dir * t;
                    float2 xy = q.xy + wind;
                    float h = (q.z - base) / (topH - base);
                    float d = cloudDensity(xy, h, threshold, t, dark);
                    if (d <= 0.0) continue;
                    // Shadow probe toward the light: two samples up the slope of the sun.
                    float3 s1 = q + sunL * 220.0, s2 = q + sunL * 650.0;
                    float o1 = cloudDensity(s1.xy + wind, (s1.z - base) / (topH - base), threshold, t * 2.0, dark);
                    float o2 = cloudDensity(s2.xy + wind, (s2.z - base) / (topH - base), threshold, t * 3.0, dark);
                    float sunT = exp(-(o1 * 1.6 + o2 * 1.2) * 2.2);
                    float powder = 1.0 - exp(-d * 4.0);
                    float3 amb = mix(ambBase, ambTop, saturate(h * 1.2));
                    float3 c = amb * (0.65 + 0.35 * h) + litC * sunT * phase * mix(0.6, 1.0, powder) * 1.1;
                    if (night) c += CITY_LIGHT * 0.10 * (1.0 - h) * (0.4 + 0.6 * dark);
                    float a = 1.0 - exp(-d * dt * 0.0045);
                    acc += trans * a * c;
                    trans *= 1.0 - a;
                    if (trans < 0.02) break;
                }
                shape = 1.0 - trans;
                // Lightning lights the deck from inside, brightest toward the strike.
                if (w.flash.x > 0.0) {
                    float2 boltDir = float2(sin(w.flash.y), cos(w.flash.y));
                    float nearBolt = pow(saturate(dot(hd, boltDir)), 12.0);
                    acc += float3(0.70, 0.76, 1.0) * w.flash.x * (0.25 + 1.1 * nearBolt) * shape;
                }
                // Far clouds melt into the horizon haze (aerial perspective).
                float haze = 1.0 - exp(-t0 / 26000.0);
                float3 cloud = shape > 1e-4 ? acc / shape : sky;
                cloud = mix(cloud, horizon, haze * 0.85);
                shape *= smoothstep(0.003, 0.03, el);
                colour = mix(sky, cloud, shape);
            }
        }
        colour = mix(colour, discColour, disc * sunVisible * (1.0 - shape) * (1.0 - dark));
        // Storm sky flashes as a whole too.
        colour += float3(0.55, 0.60, 0.80) * w.flash.x * 0.18 * dark * above;
        // The bolt: a jagged white line from the cloud base down to the horizon.
        if (w.flash.w > 0.01) {
            float az = atan2(dir.x, dir.y);
            float da = az - w.flash.y;
            da -= 6.2831853 * floor(da / 6.2831853 + 0.5);
            float top = 0.16;
            float y = saturate(el / top);
            float seed = w.flash.z;
            float x = (noise(float2(y * 6.0, seed)) - 0.5) * 0.050 + (noise(float2(y * 23.0, seed + 5.0)) - 0.5) * 0.016
                    + (noise(float2(y * 70.0, seed + 9.0)) - 0.5) * 0.005;
            // A fork leaving the main channel halfway down.
            float fx = x + (0.5 - y) * 0.06 * step(y, 0.5) + (noise(float2(y * 40.0, seed + 2.0)) - 0.5) * 0.01;
            float pxAngle = 0.6435 / max(pix.x, 1.0);   // radians per pixel at the map's lens
            float d1 = abs(da - x), d2 = abs(da - fx) + step(0.5, y);
            float core = 1.0 - smoothstep(pxAngle * 0.8, pxAngle * 2.2, d1);
            core = max(core, (1.0 - smoothstep(pxAngle * 0.5, pxAngle * 1.6, d2)) * smoothstep(0.0, 0.25, y) * 0.8);
            float glow = exp(-d1 / (pxAngle * 14.0)) * 0.45;
            float span = step(0.0, el) * (1.0 - smoothstep(top * 0.92, top, el));
            colour += float3(0.85, 0.90, 1.0) * (core + glow) * span * w.flash.w * 1.6;
        }
        return colour;
    }

    fragment float4 zuriSkyFragment(SkyOut in [[stage_in]], constant GlobeUniforms &u [[buffer(0)]],
                                    constant SkyParams &w [[buffer(1)]]) {
        bool night = u.mercator.w > 0.5;
        float4 a = u.inverseViewProjection * float4(in.ndc, 0.0, 1.0);
        float4 b = u.inverseViewProjection * float4(in.ndc, 1.0, 1.0);
        float3 origin = a.xyz / a.w;
        float3 dir = normalize(b.xyz / b.w - origin);
        float flat = u.camera.z;
        // Uniform fast path: flat city zooms skip the globe rim, starfield and polar aurora.
        if (flat >= 0.999) {
            return float4(flatSkyColour(dir, u.eye.xyz, float2(u.screen.y, u.camera.w), w, night, u), 1.0);
        }
        // Space: near black by day and night (only the globe is lit), with faint stars.
        float3 space = night ? NIGHT_SPACE : mix(GLOBE_SPACE, GLOBE_SPACE_TOP, smoothstep(-0.9, 0.9, in.ndc.y));
        float3 halo = night ? NIGHT_HALO : GLOBE_HALO;
        float3 oc = u.eye.xyz - float3(0.0, 0.0, -R);
        float closest = length(cross(oc, dir));
        float along = dot(-oc, dir);
        float h = max(closest - R, 0.0) / R;            // height of the ray's closest pass above the surface
        float front = along > 0.0 ? 1.0 : 0.0;
        // Atmosphere: a bright rim hugging the limb, fading out in a wide soft glow.
        float rim = night ? front * (exp(-h * 45.0) * 0.80 + exp(-h * 11.0) * 0.22)
                          : front * (exp(-h * 70.0) * 0.85 + exp(-h * 16.0) * 0.14);
        float3 globeSky = night ? space + halo * rim * 0.45 : mix(space, halo, saturate(rim));
        {
            float2 cell = floor(in.position.xy / 2.5);
            float star = step(0.9955, hash(cell));
            float big = step(0.9993, hash(cell + 19.0));
            float twinkle = 0.45 + 0.55 * hash(cell + 3.0);
            globeSky += (star * 0.5 + big * 0.6) * twinkle * (night ? 1.0 : 0.45) * (1.0 - saturate(rim * 1.5))
                      * (1.0 - flat) * float3(0.92, 0.95, 1.0);
        }
        if (night) {
            // Aurora: soft green-to-violet curtains above the polar limb.
            float3 nearest = u.eye.xyz + dir * along;
            float lat = localLatitude(nearest, u.camera.x * PI_F / 180.0);
            float polar = smoothstep(52.0, 70.0, abs(lat));
            float band = smoothstep(0.004, 0.03, h) * (1.0 - smoothstep(0.05, 0.16, h));
            float2 sp = in.position.xy / max(u.screen.y, 1.0);
            float curtain = noise(float2(sp.x * 22.0, 0.5)) * 0.6 + noise(float2(sp.x * 55.0 + 3.0, 1.0)) * 0.4;
            float3 aurora = mix(float3(0.25, 1.0, 0.65), float3(0.62, 0.35, 1.0), smoothstep(0.03, 0.12, h));
            globeSky += aurora * polar * band * curtain * front * 0.55;
        }
        // Flat map: sky fades from a pale horizon haze into the sky colour above.
        float3 flatSky = flat > 0.001 ? flatSkyColour(dir, u.eye.xyz, float2(u.screen.y, u.camera.w), w, night, u) : float3(0.0);
        return float4(mix(globeSky, flatSky, flat), 1.0);
    }

    struct GlobeOut {
        float4 position [[position]];
        float2 mercator;
        float3 normal;
        float3 local;
        float2 delta;
        float patch;
        // The real surface's slope at full lift (x toward east, y toward north; the normal leans this
        // way), and z = how far the ground lies below its surroundings (+ valley, - ridge or peak).
        float3 slope;
        // x = the land's height (0..1), y = the terrain's own cast shadow (1 in sun, 0 in shadow).
        float2 shade;
    };

    // After the raised globe: the depth buffer back to empty, so everything drawn later (the Dar
    // patch, props, the city) meets the globe as a painted backdrop, exactly as before.
    vertex SkyOut zuriDepthResetVertex(uint vid [[vertex_id]]) {
        float2 p = float2((vid << 1) & 2, vid & 2) * 2.0 - 1.0;
        SkyOut o; o.position = float4(p, 1.0, 1.0); o.ndc = p; return o;
    }

    // The globe is 32 x 16 square chunks of 11.25 degrees, each drawn as an n x n grid made up here from
    // the vertex number alone (no vertex buffer): `tier.x` = n for this draw, `tier.y` = the height
    // mip whose texels match its cells. The renderer draws the chunks in view finely and the rest
    // coarsely (see ZuriGlobeRenderer.selectChunks); shared edges get identical positions.
    vertex GlobeOut zuriGlobeVertex(uint vid [[vertex_id]], uint iid [[instance_id]],
                                    const device uint *chunks [[buffer(0)]],
                                    constant GlobeUniforms &u [[buffer(1)]],
                                    constant float4 &tier [[buffer(2)]],
                                    texture2d<float> land [[texture(0)]], texture2d<float> heights [[texture(1)]],
                                    texture2d<float> tzHeights [[texture(2)]],
                                    sampler ls [[sampler(0)]]) {
        uint cells = uint(tier.x);
        uint chunk = chunks[iid];
        uint column = (chunk & 31u) * cells + vid % (cells + 1u);
        uint row = ((chunk >> 5) & 15u) * cells + vid / (cells + 1u);
        float across = 32.0 * float(cells), down = 16.0 * float(cells);
        float latDeg = 90.0 - 180.0 * float(row) / down;
        float lat = latDeg * PI_F / 180.0;
        float latMerc = clamp(latDeg, -85.05112878, 85.05112878) * PI_F / 180.0;
        float2 m = float2(float(column) / across, 0.5 - log(tan(PI_F / 4.0 + latMerc / 2.0)) / (2.0 * PI_F));
        float lon = (m.x * 360.0 - 180.0) * PI_F / 180.0;
        float lat0 = u.camera.x * PI_F / 180.0, lon0 = u.camera.y * PI_F / 180.0;
        float dl = lon - lon0;
        float3 s = float3(cos(lat) * sin(dl),
                          sin(lat) * cos(lat0) - cos(lat) * sin(lat0) * cos(dl),
                          sin(lat) * sin(lat0) + cos(lat) * cos(lat0) * cos(dl));
        float3 sphere = s * R - float3(0.0, 0.0, R);
        // Two-step difference (high part, then the low remainder) keeps the flat map steady to the millimetre.
        float dx = (m.x - u.mercator.x) - u.mercatorLow.x;
        dx -= round(dx);
        float dy = (m.y - u.mercator.y) - u.mercatorLow.y;
        float3 plane = float3(dx * u.mercator.z, -dy * u.mercator.z, 0.0);
        float t = u.camera.z;
        float3 n = normalize(mix(s, float3(0.0, 0.0, 1.0), t));
        float2 wuv = float2(m.x, (90.0 - latDeg) / 180.0);
        float liftK = globeLiftScale(u.camera.w);
        float lift = 0.0;
        float3 slope = float3(0.0);
        float2 shade = float2(0.0, 1.0);
        if (liftK > 0.0) {
            float mip = tier.y;
            float h0 = sampleGlobeOrTzHeight(wuv, u, heights, tzHeights, ls, mip);
            // The surroundings' mean height (about six cells wide): higher than here in a valley.
            // Sampled through the same DEM blend as h0 so cross-DEM baseline differences never create a dent.
            float hWide = sampleGlobeOrTzHeight(wuv, u, heights, tzHeights, ls, mip + 2.6);
            // Open sea (nothing here, nothing near): flat, lit, no more reads.
            if (h0 + hWide > 0.0) {
                float fade = globeDarFade(wuv, u);
                // The true normal of the lifted surface: heights one cell east, west, north and south.
                float2 cell = float2(1.0 / across, 1.0 / down);
                float hE = sampleGlobeOrTzHeight(wuv + float2(cell.x, 0.0), u, heights, tzHeights, ls, mip);
                float hW = sampleGlobeOrTzHeight(wuv - float2(cell.x, 0.0), u, heights, tzHeights, ls, mip);
                float hN = sampleGlobeOrTzHeight(wuv - float2(0.0, cell.y), u, heights, tzHeights, ls, mip);
                float hS = sampleGlobeOrTzHeight(wuv + float2(0.0, cell.y), u, heights, tzHeights, ls, mip);
                float eastM = 2.0 * PI_F * R * max(cos(lat), 0.02);   // metres per unit of world u
                float northM = PI_F * R;                              // metres per unit of world v
                slope = float3(-(hE - hW) * GLOBE_LIFT_REF / (2.0 * cell.x * eastM),
                               -(hN - hS) * GLOBE_LIFT_REF / (2.0 * cell.y * northM),
                               (hWide - h0) * GLOBE_LIFT_REF / 40000.0) * fade;
                lift = h0 * fade * liftK;
                shade.x = h0 * fade;

                // The terrain's own cast shadow: eight growing steps toward the light over the lifted
                // heights (each read at the mip that matches its step, so far ridges cast soft, wide
                // shadows), the sphere falling away below the ray, with a penumbra that widens with
                // distance. Reaches as far as the highest peak's shadow can at this light.
                float3 L = normalize(u.light.xyz);
                float3 axis = float3(0.0, cos(lat0), sin(lat0));
                float3 east = cross(axis, n);
                float el = length(east);
                east = el > 1e-4 ? east / el : float3(1.0, 0.0, 0.0);
                float3 north = cross(n, east);
                float2 Lh = float2(dot(L, east), dot(L, north));
                float flatLen = max(length(Lh), 1e-3);
                float tanEl = dot(L, n) / flatLen;
                float2 stepUV = float2(Lh.x / (flatLen * eastM), -Lh.y / (flatLen * northM));
                float d = max(1.25 * cell.y * northM, 12000.0);
                float grow = clamp(pow(1.1 * liftK / max(tanEl, 0.2) / d, 1.0 / 7.0), 1.25, 1.65);
                float lit = 1.0;
                for (int i = 0; i < 8; i++) {
                    float hs = heights.sample(ls, wuv + stepUV * d, level(max(mip, log2(d * 0.35 / GLOBE_TEXEL_M)))).r;
                    float beamTop = lift + d * tanEl + d * d / (2.0 * R) * (1.0 - t);
                    lit = min(lit, smoothstep(-0.10 * d, 0.16 * d, beamTop - hs * fade * liftK));
                    d *= grow;
                }
                shade.y = lit;
            }
        }
        float3 p = mix(sphere, plane, t) + n * lift;
        GlobeOut o;
        o.position = u.viewProjection * float4(p, 1.0);
        o.mercator = m;
        o.normal = n;
        o.local = p;
        o.delta = float2(dx, dy);
        o.patch = 0.0;
        o.slope = slope;
        o.shade = shade;
        return o;
    }

    // Camera-local high-resolution Tanzania terrain patch: reuses the 128x128 chunk index buffer
    // to draw a fine mesh around the camera when zoomed into Tanzania outside Dar (`zoom >= 6.5`),
    // eliminating coarse 9.7 km triangle stair-stepping on Kilimanjaro, Meru, Ngorongoro & Usambara.
    // `patchBox` = (southDeg, westDeg, northDeg, eastDeg).
    vertex GlobeOut zuriTzPatchVertex(uint vid [[vertex_id]],
                                      constant GlobeUniforms &u [[buffer(1)]],
                                      constant float4 &patchBox [[buffer(2)]],
                                      texture2d<float> land [[texture(0)]], texture2d<float> heights [[texture(1)]],
                                      texture2d<float> tzHeights [[texture(2)]],
                                      sampler ls [[sampler(0)]]) {
        const uint cells = 128u;
        float fx = float(vid % (cells + 1u)) / float(cells);
        float fy = float(vid / (cells + 1u)) / float(cells);
        float lonDeg = mix(patchBox.y, patchBox.w, fx);
        float latDeg = mix(patchBox.z, patchBox.x, fy);
        float lat = latDeg * PI_F / 180.0;
        float latMerc = clamp(latDeg, -85.05112878, 85.05112878) * PI_F / 180.0;
        float2 m = float2((lonDeg + 180.0) / 360.0, 0.5 - log(tan(PI_F / 4.0 + latMerc / 2.0)) / (2.0 * PI_F));
        float lon = lonDeg * PI_F / 180.0;
        float lat0 = u.camera.x * PI_F / 180.0, lon0 = u.camera.y * PI_F / 180.0;
        float dl = lon - lon0;
        float3 s = float3(cos(lat) * sin(dl),
                          sin(lat) * cos(lat0) - cos(lat) * sin(lat0) * cos(dl),
                          sin(lat) * sin(lat0) + cos(lat) * cos(lat0) * cos(dl));
        float3 sphere = s * R - float3(0.0, 0.0, R);
        float dx = (m.x - u.mercator.x) - u.mercatorLow.x;
        dx -= round(dx);
        float dy = (m.y - u.mercator.y) - u.mercatorLow.y;
        float3 plane = float3(dx * u.mercator.z, -dy * u.mercator.z, 0.0);
        float t = u.camera.z;
        float3 n = normalize(mix(s, float3(0.0, 0.0, 1.0), t));
        float2 wuv = float2(m.x, (90.0 - latDeg) / 180.0);
        float liftK = globeLiftScale(u.camera.w);
        float fade = globeDarFade(wuv, u);
        float h0 = sampleGlobeOrTzHeight(wuv, u, heights, tzHeights, ls, 0.0);
        float hWide = sampleGlobeOrTzHeight(wuv, u, heights, tzHeights, ls, 2.2);
        float stepLon = max((patchBox.w - patchBox.y) / float(cells), 0.004) / 360.0;
        float stepLat = max((patchBox.z - patchBox.x) / float(cells), 0.004) / 180.0;
        float hE = sampleGlobeOrTzHeight(wuv + float2(stepLon, 0.0), u, heights, tzHeights, ls, 0.0);
        float hW = sampleGlobeOrTzHeight(wuv - float2(stepLon, 0.0), u, heights, tzHeights, ls, 0.0);
        float hN = sampleGlobeOrTzHeight(wuv - float2(0.0, stepLat), u, heights, tzHeights, ls, 0.0);
        float hS = sampleGlobeOrTzHeight(wuv + float2(0.0, stepLat), u, heights, tzHeights, ls, 0.0);
        float eastM = 2.0 * PI_F * R * max(cos(lat), 0.02);
        float northM = PI_F * R;
        float3 slope = float3(-(hE - hW) * GLOBE_LIFT_REF / (2.0 * stepLon * eastM),
                              -(hN - hS) * GLOBE_LIFT_REF / (2.0 * stepLat * northM),
                              (hWide - h0) * GLOBE_LIFT_REF / 40000.0) * fade;
        float lift = h0 * fade * liftK;
        float3 p = mix(sphere, plane, t) + n * lift;
        // Encode border fade in `patch` (2.0 = interior, 1.5 = outer rim) so the fragment shader blends
        // the patch edge seamlessly into the coarse globe with zero seam.
        float border = smoothstep(0.0, 0.12, min(min(fx, 1.0 - fx), min(fy, 1.0 - fy)));
        GlobeOut o;
        o.position = u.viewProjection * float4(p, 1.0);
        o.mercator = m;
        o.normal = n;
        o.local = p;
        o.delta = float2(dx, dy);
        o.patch = 1.5 + 0.5 * border;
        // 8-step cast-shadow march across the sculpted Tanzania DEM so Kilimanjaro, Meru, Ngorongoro
        // and Usambara cast real directional mountain shadows at z >= 6.5.
        float tzShadow = 1.0;
        if (u.flags.x > 0.5 && h0 > 0.002) {
            float3 L = normalize(u.light.xyz);
            float2 Lh = L.xy;
            float flatLen = max(length(Lh), 1e-3);
            float tanEl = max(L.z, 0.12) / flatLen;
            float4 tw = u.tanzania;
            float2 tuv0 = float2((lonDeg - tw.y) / (tw.w - tw.y), (tw.z - latDeg) / (tw.z - tw.x));
            float cosLat = max(cos(lat), 0.1);
            float d = 1400.0;
            float tzLift = max(liftK, 8600.0) * 1.25;
            for (int i = 0; i < 8; i++) {
                float2 duv = float2((Lh.x / flatLen) * d / ((tw.w - tw.y) * 111320.0 * cosLat),
                                    -(Lh.y / flatLen) * d / ((tw.z - tw.x) * 111132.0));
                float hs = tzHeights.sample(ls, saturate(tuv0 + duv), level(d > 4500.0 ? 2.0 : 0.0)).r;
                float beam = h0 * tzLift + d * tanEl;
                tzShadow = min(tzShadow, smoothstep(-0.10 * d, 0.22 * d, beam - hs * tzLift));
                d *= 1.55;
            }
        }
        o.slope = slope;
        o.shade = float2(h0 * fade, tzShadow);
        return o;
    }

    // The Dar patch: the same placement as the globe grid, lifted along the up direction by the
    // engine's one ground height (exaggerated when zoomed out, real metres at city zooms).
    vertex GlobeOut zuriGlobePatchVertex(uint vid [[vertex_id]], const device float4 *grid [[buffer(0)]],
                                         constant GlobeUniforms &u [[buffer(1)]],
                                         texture2d<float> zhm [[texture(0)]], texture2d<float> dem [[texture(1)]]) {
        float4 g = grid[vid];
        float2 m = g.xy;
        float lon = (m.x * 360.0 - 180.0) * PI_F / 180.0;
        float lat = atan(sinh(PI_F * (1.0 - 2.0 * m.y)));
        float lat0 = u.camera.x * PI_F / 180.0, lon0 = u.camera.y * PI_F / 180.0;
        float dl = lon - lon0;
        float3 s = float3(cos(lat) * sin(dl),
                          sin(lat) * cos(lat0) - cos(lat) * sin(lat0) * cos(dl),
                          sin(lat) * sin(lat0) + cos(lat) * cos(lat0) * cos(dl));
        float3 sphere = s * R - float3(0.0, 0.0, R);
        float dx = (m.x - u.mercator.x) - u.mercatorLow.x;
        dx -= round(dx);
        float dy = (m.y - u.mercator.y) - u.mercatorLow.y;
        float3 plane = float3(dx * u.mercator.z, -dy * u.mercator.z, 0.0);
        float t = u.camera.z;
        float3 n = normalize(mix(s, float3(0.0, 0.0, 1.0), t));
        float h = zuriGroundMetres(g.zw, u.ground, u.terrain, u.relief.xy, zhm, dem);
        // Taper the patch height smoothly to zero across its outer 4% border so it sits flush with
        // the surrounding flat globe plane with no rectangular step or edge crack.
        float lonDeg = m.x * 360.0 - 180.0;
        float latDeg = lat * 180.0 / PI_F;
        float2 patchUV = float2((lonDeg - u.dar.y) / max(u.dar.w - u.dar.y, 1e-4),
                                (u.dar.z - latDeg) / max(u.dar.z - u.dar.x, 1e-4));
        float edgeFade = smoothstep(0.0, 0.04, min(min(patchUV.x, 1.0 - patchUV.x), min(patchUV.y, 1.0 - patchUV.y)));
        h *= edgeFade;
        float3 p = mix(sphere, plane, t) + n * h;
        GlobeOut o;
        o.position = u.viewProjection * float4(p, 1.0);
        o.mercator = m;
        o.normal = n;
        o.local = p;
        o.delta = float2(dx, dy);
        o.patch = 1.0;
        o.slope = float3(0.0);
        o.shade = float2(0.0, 1.0);
        return o;
    }

    float edge(float sdf) {
        float w = max(fwidth(sdf), 1e-4);
        return smoothstep(0.5 - w, 0.5 + w, sdf);
    }

    // The world normal map's east / north slope, stored as 0.5 + 0.5 * sign(n) * sqrt(|n|).
    float2 globeNormal(float2 c) { float2 v = c * 2.0 - 1.0; return sign(v) * v * v; }

    // Value-noise clay patches for the ground (warped, two layers), in octave cells.
    // Smooth magnification: a 4-tap bicubic B-spline read of the base level (each tap a bilinear read
    // at a weighted offset). Used where a texel spans more than about a pixel, so magnified globe data
    // stays soft and round instead of showing the bilinear grid; mixed back to the normal mip-mapped
    // read as the texture minifies.
    float4 sampleCubic4(texture2d<float> tex, sampler s, float2 uv) {
        float2 size = float2(tex.get_width(), tex.get_height());
        float2 st = uv * size - 0.5;
        float2 i = floor(st);
        float2 f = st - i;
        float2 f2 = f * f, f3 = f2 * f;
        float2 w0 = (1.0 - 3.0 * f + 3.0 * f2 - f3) / 6.0;
        float2 w1 = (4.0 - 6.0 * f2 + 3.0 * f3) / 6.0;
        float2 w2 = (1.0 + 3.0 * f + 3.0 * f2 - 3.0 * f3) / 6.0;
        float2 w3 = f3 / 6.0;
        float2 g0 = w0 + w1, g1 = w2 + w3;
        float2 h0 = (w1 / g0) - 0.5 + i, h1 = (w3 / g1) + 1.5 + i;
        float4 t00 = tex.sample(s, h0 / size, level(0.0));
        float4 t10 = tex.sample(s, float2(h1.x, h0.y) / size, level(0.0));
        float4 t01 = tex.sample(s, float2(h0.x, h1.y) / size, level(0.0));
        float4 t11 = tex.sample(s, h1 / size, level(0.0));
        return g0.y * (g0.x * t00 + g1.x * t10) + g1.y * (g0.x * t01 + g1.x * t11);
    }
    float4 sampleSmooth(texture2d<float> tex, sampler s, float2 uv) {
        float2 size = float2(tex.get_width(), tex.get_height());
        float footprint = length(fwidth(uv * size));
        float4 base = tex.sample(s, uv);
        float w = smoothstep(1.1, 0.55, footprint);
        if (w <= 0.0) return base;
        return mix(base, sampleCubic4(tex, s, uv), w);
    }

    // Triplanar mountain rock fractures + crevice mask for zoomed-in globe terrain (zero side-wall stretch)
    static inline float2 zuriGlobeTriRock(float2 uv) {
        float n1 = zwNoise(uv);
        float n2 = zwNoise(uv * 2.4 + float2(17.3, -11.7));
        float n3 = zwNoise(uv * 5.8 + float2(-31.1, 23.4));
        float r1 = 1.0 - abs(n1 * 2.0 - 1.0);
        float r2 = 1.0 - abs(n2 * 2.0 - 1.0);
        float r3 = 1.0 - abs(n3 * 2.0 - 1.0);
        float h = r1 * 0.46 + r2 * 0.34 + r3 * 0.20;
        float crack = pow(saturate((0.18 - min(r1, r2)) / 0.18), 1.6);
        return float2(h, crack);
    }

    fragment float4 zuriGlobeFragment(GlobeOut in [[stage_in]], constant GlobeUniforms &u [[buffer(0)]],
                                      texture2d<float> land [[texture(0)]], texture2d<float> tanzania [[texture(1)]],
                                      texture2d<float> darCoast [[texture(2)]], texture2d<float> biome [[texture(3)]],
                                      texture2d<float> detail [[texture(4)]], texture2d<float> darGlow [[texture(5)]],
                                      texture2d<float> dem [[texture(6)]], texture2d<float> areaField [[texture(7)]],
                                      texture2d<float> tzHeights [[texture(8)]],
                                      texture2d<float> tzDetail [[texture(9)]],
                                      texture2d<float> tzBiome [[texture(10)]],
                                      texture2d<float> tzMaterial [[texture(11)]],
                                      constant ZuriStyle &style [[buffer(2)]],
                                      sampler s [[sampler(0)]]) {
        // Facing and distance come from the interpolated position (exact). Interpolated per vertex across
        // the grid's 160 km cells they were wrong up close: the ground under the camera read as far away
        // and was hazed to a flat blue.
        float3 N = normalize(in.normal);
        float3 toEye = u.eye.xyz - in.local;
        float dist = length(toEye);
        float facing = dot(N, toEye / max(dist, 1e-3));
        if (facing < -0.02) discard_fragment();
        bool night = u.mercator.w > 0.5;
        float flat = u.camera.z;
        float zoom = u.camera.w;
        float lon = in.mercator.x * 360.0 - 180.0;
        float lat = atan(sinh(PI_F * (1.0 - 2.0 * in.mercator.y))) * 180.0 / PI_F;
        // While the raised Dar patch is drawn, the coarse grid (and Tanzania local patch) leaves its
        // slightly inset interior to it so the tapered patch perimeter overlaps cleanly with zero seam.
        float patchInset = 0.002;
        bool isDarPatch = (in.patch > 0.5 && in.patch < 1.25);
        if (!isDarPatch && u.relief.z > 0.5
            && lat > u.dar.x + patchInset && lat < u.dar.z - patchInset
            && lon > u.dar.y + patchInset && lon < u.dar.w - patchInset) discard_fragment();
        float2 world = float2((lon + 180.0) / 360.0, (90.0 - lat) / 180.0);
        // World position in metres of the Dar city frame, exact near the camera (the vertex's Mercator
        // offset from the centre plus the centre's offset from Dar, both small numbers). Every
        // procedural pattern is anchored to it, so nothing swims or turns blocky at street level.
        float2 md = in.delta + u.mercatorLow.zw;
        float2 P = float2(md.x, -md.y) * u.light.w;
        float mpp = zwPixelMetres(P);

        float landSDF = sampleSmooth(land, s, world).r;
        // Signed distance to the shore in metres (+ land, - sea). The global field reaches +-98 km at
        // ~10 km/px; around Dar the OpenStreetMap coastline (16-bit, +-2088 m) takes over. The Dar field
        // saturates 2 km offshore, so beyond that its distance hands back to the global one (never less
        // than 2 km), and the window fades in over its outer 18 km, so both fields agree at the edge and
        // no rectangle shows in the sea (Zanzibar sits across the window's north edge).
        float shoreM = (landSDF - 0.5) * 196000.0;
        float4 dw = u.dar;
        float2 darUV = float2((lon - dw.y) / (dw.w - dw.y), (dw.z - lat) / (dw.z - dw.x));
        float2 insetKm = min(darUV, 1.0 - darUV) * float2((dw.w - dw.y) * 110.4, (dw.z - dw.x) * 110.6);
        float darWeight = smoothstep(0.0, 18.0, min(insetKm.x, insetKm.y));
        // Sampled outside any branch so its mip level comes from clean derivatives.
        float darLight = darGlow.sample(s, saturate(darUV)).r * smoothstep(0.0, 4.0, min(insetKm.x, insetKm.y));
        if (darWeight > 0.0) {
            float darSDF = darCoast.sample(s, saturate(darUV)).r;
            float darM = (darSDF - 0.5) * 4176.0;
            float far = abs(shoreM) * smoothstep(1200.0, 2000.0, abs(darM));
            float darShore = sign(darM) * max(abs(darM), far);
            shoreM = mix(shoreM, darShore, darWeight);
            landSDF = mix(landSDF, darSDF, darWeight);
        }
        // The shoreline itself: the field's 0.5 contour, anti-aliased by its own screen derivative.
        float isLand = edge(landSDF);
        // Sea shading reads the metric distance in global-field units, the same curve inside and
        // outside the Dar window.
        float seaSDF = 0.5 + shoreM / 196000.0;

        float countryFade = 1.0 - smoothstep(8.5, 10.5, zoom);
        float4 tw = u.tanzania;
        float2 tzUV = float2((lon - tw.y) / (tw.w - tw.y), (tw.z - lat) / (tw.z - tw.x));
        // Past zoom 10.5 the outline is gone, so its texture is not read at all.
        float inTZWindow = countryFade > 0.0 && all(tzUV > 0.0) && all(tzUV < 1.0) ? 1.0 : 0.0;
        float tzSDF = sampleSmooth(tanzania, s, tzUV).r;
        tzSDF = inTZWindow > 0.5 ? tzSDF : 0.0;
        // A prominent border: a warm gold core about 2.2-3.6 px wide inside a soft dark halo out to
        // about 9 px, both measured in screen pixels from the field's own derivative.
        float tzWidth = max(fwidth(tzSDF), 1e-5);
        float tzPx = abs(tzSDF - 0.5) / tzWidth;
        float corePx = mix(1.1, 1.8, smoothstep(2.0, 6.0, zoom));
        float outline = (1.0 - smoothstep(corePx - 0.6, corePx + 0.6, tzPx)) * isLand * inTZWindow;
        float outlineHalo = (1.0 - smoothstep(corePx, 9.0, tzPx)) * isLand * inTZWindow;
        float tzInside = smoothstep(0.5 - tzWidth, 0.5 + tzWidth, tzSDF) * isLand * inTZWindow;
        // Only the land borders carry the outline. Along the coast the country edge is the shoreline,
        // and in this style the coast is drawn by the water / land colour change alone (no stroke).
        float shorePx = max(mpp, 1.0);
        float coastKeep = smoothstep(max(3.0 * shorePx, 2500.0), max(8.0 * shorePx, 7000.0), shoreM);
        outline *= coastKeep;
        outlineHalo *= coastKeep;

        // The service area: the launch zone's real outline (a signed distance field in km, negative
        // inside) with a faint inner tint, shown from the regional view down to the city and gone once
        // the streets take over. Over water the line and tint stay off, so the coast closes the zone.
        float areaKm = 1000.0;
        float4 ab = u.areaBox;
        if (u.serviceArea.z > 0.5 && lat > ab.x && lat < ab.z && lon > ab.y && lon < ab.w) {
            float2 auv = float2((lon - ab.y) / (ab.w - ab.y), (ab.z - lat) / (ab.z - ab.x));
            areaKm = areaField.sample(s, auv).r;
        }
        float areaOnLand = smoothstep(0.0, 2.0 * shorePx, shoreM);
        float areaFade = smoothstep(5.8, 7.0, zoom) * (1.0 - smoothstep(12.0, 13.2, zoom)) * (u.serviceArea.z > 0.5 ? 1.0 : 0.0);
        float areaW = max(fwidth(areaKm), 1e-4);
        float areaD = abs(areaKm) / areaW;
        float areaRing = (1.0 - smoothstep(1.0, 2.2, areaD)) * areaFade * areaOnLand;
        float areaHalo = (1.0 - smoothstep(1.6, 6.0, areaD)) * areaFade * areaOnLand;
        float areaTint = (1.0 - smoothstep(-areaW, areaW, areaKm)) * areaFade * areaOnLand;
        float areaOutside = smoothstep(0.0, max(areaW * 2.0, 1.5), areaKm) * areaFade * areaOnLand;

        // Surface frame (east, north) for tilting the normal by procedural relief.
        float lat0 = u.camera.x * PI_F / 180.0;
        float3 axis = float3(0.0, cos(lat0), sin(lat0));
        float3 east = cross(axis, N);
        float el = length(east);
        east = el > 1e-4 ? east / el : float3(1.0, 0.0, 0.0);
        float3 north = cross(N, east);

        // Biomes: wide, smooth blends in saturated game-map colours (rainforest, grass, savanna, dry
        // grass, sand, erg) whose borders wander with world-anchored noise.
        // Gate `cityBlend` by `darWeight` so ONLY Dar es Salaam transitions to flat `CITY_GROUND`!
        // Outside Dar (Kilimanjaro, Meru, Ngorongoro, Usambara, Serengeti, Zanzibar), full biomes,
        // per-pixel Tanzania DEM mountain relief, rock, snow, and multi-scale micro-detail stay active
        // all the way to zoom 21.5.
        float cityBlend = smoothstep(7.5, 11.5, zoom) * darWeight;
        float wild = 1.0 - cityBlend;
        float3 bm = float3(0.5, 0.0, 0.0);
        float3 dt = float3(0.5, 0.0, 0.5);
        float3 Ng = float3(0.0, 0.0, 1.0);
        float forest = 0.0;
        float3 albedo = CITY_GROUND;
        float high = in.shade.x;
        float hollow = in.slope.z;
        float tzDemW = 0.0;
        // Tanzania painted from real data (WorldCover + ecoregions + DEM zones): weight and material.
        float tzPaint = 0.0;
        float3 tzMat = float3(0.0);
        if (cityBlend < 1.0) {
        bm = sampleSmooth(biome, s, world).rgb;       // r dryness, g snow, b relief height
        forest = saturate(1.0 - bm.r * 1.5) * (1.0 - bm.g);
        float2 gq = world * float2(2048.0, 1024.0);   // ~20 km cells
        float wander = (zwNoise(gq * 0.5) - 0.5) * 0.10 + (zwNoise(gq * 1.7 + 7.0) - 0.5) * 0.05;
        float dry = bm.r + wander;
        // Design contract: no desert/sand tan on Tanzanian plains — keep Tanzania's dry plains
        // lush savanna / olive-green grass rather than desert gold.
        float tzPlainMask = smoothstep(0.0, 0.4, min(min(lat - u.tanzania.x, u.tanzania.z - lat),
                                                     min(lon - u.tanzania.y, u.tanzania.w - lon)));
        dry = mix(dry, min(dry, 0.58), tzPlainMask);
        float bw = max(fwidth(dry) * 2.0, 0.10);
        albedo = float3(0.14, 0.43, 0.17);                                        // deep emerald rainforest
        albedo = mix(albedo, float3(0.27, 0.58, 0.20), smoothstep(0.28 - bw, 0.28 + bw, dry)); // lush tropical green
        albedo = mix(albedo, float3(0.50, 0.66, 0.24), smoothstep(0.45 - bw, 0.45 + bw, dry)); // vibrant savanna
        albedo = mix(albedo, float3(0.76, 0.68, 0.34), smoothstep(0.60 - bw, 0.60 + bw, dry)); // warm dry grass
        albedo = mix(albedo, float3(0.89, 0.69, 0.38), smoothstep(0.75 - bw, 0.75 + bw, dry)); // golden sand
        albedo = mix(albedo, float3(0.91, 0.62, 0.30), smoothstep(0.89 - bw, 0.89 + bw, dry)); // deep erg sand

        // Inside the Tanzania window the baked biome paint replaces the dryness bands at every zoom (it
        // fades in over the window's outer 0.8 degrees so the neighbours meet the globe bands softly).
        if (u.flags.z > 0.5) {
            float2 buv = float2((lon - u.tanzania.y) / (u.tanzania.w - u.tanzania.y),
                                (u.tanzania.z - lat) / (u.tanzania.z - u.tanzania.x));
            float edgeDeg = min(min(lat - u.tanzania.x, u.tanzania.z - lat), min(lon - u.tanzania.y, u.tanzania.w - lon));
            float3 paint = sampleSmooth(tzBiome, s, saturate(buv)).rgb;
            tzMat = sampleSmooth(tzMaterial, s, saturate(buv)).rgb;
            tzPaint = smoothstep(0.0, 0.8, edgeDeg);
            albedo = mix(albedo, paint, tzPaint);
            forest = mix(forest, tzMat.r, tzPaint);
            tzMat *= tzPaint;
        }

        // The land's normal is the real one, from the extruded mesh (see zuriGlobeVertex): its slope at
        // full lift, scaled to the lift this zoom actually has. Inside Tanzania at zoom >= 5.5, upgrade
        // to exact per-pixel bicubic sampling of `tanzania_height.zr16` (~650 m/texel) so Kilimanjaro,
        // Meru, Ngorongoro and Usambara ridges, valleys and craters stay razor-sharp at every zoom.
        dt = sampleSmooth(detail, s, world).rgb;      // g city lights (r, b: the old normal map, unused)
        float liftT = globeLiftScale(zoom) / GLOBE_LIFT_REF;
        float2 slopeXY = in.slope.xy;
        float tzZoomFrag = smoothstep(5.5, 7.8, zoom) * (1.0 - darWeight);
        float insideTzFrag = min(min(lat - u.tanzania.x, u.tanzania.z - lat),
                                 min(lon - u.tanzania.y, u.tanzania.w - lon));
        tzDemW = smoothstep(0.0, 0.5, insideTzFrag) * tzZoomFrag * step(0.5, u.flags.x);
        float tzFlow = 0.0;
        float tzCanopy = 0.0;
        float tzRockAO = 1.0;
        if (tzDemW > 0.001) {
            float2 tuv = float2((lon - u.tanzania.y) / (u.tanzania.w - u.tanzania.y),
                                (u.tanzania.z - lat) / (u.tanzania.z - u.tanzania.x));
            float2 tzSize = float2(tzHeights.get_width(), tzHeights.get_height());
            float2 tzTexel = 1.0 / max(tzSize, float2(1.0));
            float hC = sampleSmooth(tzHeights, s, saturate(tuv)).r;
            float hE = sampleSmooth(tzHeights, s, saturate(tuv + float2(tzTexel.x, 0.0))).r;
            float hW = sampleSmooth(tzHeights, s, saturate(tuv - float2(tzTexel.x, 0.0))).r;
            float hN = sampleSmooth(tzHeights, s, saturate(tuv - float2(0.0, tzTexel.y))).r;
            float hS = sampleSmooth(tzHeights, s, saturate(tuv + float2(0.0, tzTexel.y))).r;
            float hBroad = tzHeights.sample(s, saturate(tuv), level(3.0)).r;
            float tzEastM = (u.tanzania.w - u.tanzania.y) * 111320.0 * max(cos(lat * PI_F / 180.0), 0.1) * tzTexel.x;
            float tzNorthM = (u.tanzania.z - u.tanzania.x) * 111132.0 * tzTexel.y;
            float2 tzSlope = float2(-(hE - hW) * GLOBE_LIFT_REF / (2.0 * tzEastM),
                                    -(hN - hS) * GLOBE_LIFT_REF / (2.0 * tzNorthM));
            float tzHollow = clamp((hBroad - hC) * GLOBE_LIFT_REF / 35000.0, -0.35, 0.35);
            slopeXY = mix(slopeXY, tzSlope, tzDemW);
            high = mix(high, hC, tzDemW);
            hollow = mix(hollow, tzHollow, tzDemW);
            if (u.flags.y > 0.5) {
                float3 det = sampleSmooth(tzDetail, s, saturate(tuv)).rgb;
                tzFlow = det.r * tzDemW;
                tzCanopy = det.g * tzDemW;
                tzRockAO = mix(1.0, det.b, tzDemW);
                // Grounded earthy Tanzania grassland, flow-carved forested gullies & montane treeline
                // Older procedural tinting, only where the biome paint is missing.
                float noPaint = 1.0 - tzPaint;
                albedo = mix(albedo, float3(0.38, 0.48, 0.23), noPaint * tzDemW * 0.42 * (1.0 - smoothstep(0.16, 0.30, high)));
                float flowBelt = smoothstep(0.28, 0.68, tzFlow) * (1.0 - smoothstep(0.36, 0.48, high));
                albedo = mix(albedo, float3(0.11, 0.25, 0.13), noPaint * flowBelt * 0.70);
                albedo = mix(albedo, float3(0.12, 0.27, 0.14), noPaint * smoothstep(0.22, 0.78, tzCanopy) * 0.76);
                float moorBelt = smoothstep(0.31, 0.40, high) * (1.0 - smoothstep(0.45, 0.54, high)) * tzDemW;
                albedo = mix(albedo, float3(0.36, 0.37, 0.25), noPaint * moorBelt * 0.65);
            }
        }
        // Keep physical mountain normals expressive at close and mid zooms so northern Tanzania's
        // volcanic peaks (Kilimanjaro, Meru, Ngorongoro, Usambara) read as sculpted ridges rather than
        // smooth domes, with subtle radial gully relief from `tzFlow`.
        float normalGain = max(liftT, 0.28 * tzDemW);
        float ridgeCrisp = (tzFlow - 0.35) * 0.24 * tzDemW * smoothstep(0.18, 0.45, high);
        Ng = normalize(float3(slopeXY * normalGain * (1.0 + ridgeCrisp), 1.0));
        float steep = length(slopeXY) * mix(1.0, 0.14, tzDemW);
        float desert = smoothstep(0.72, 0.88, bm.r) * (1.0 - bm.g) * (1.0 - tzPlainMask);
        float rockNoise = zwNoise(gq * 2.0 + 5.0) - 0.5;
        float rock = max(smoothstep(0.85, 2.35, steep + high * 0.65 + rockNoise * 0.12),
                         desert * smoothstep(0.10, 0.26, high) * 0.8) * wild * (1.0 - tzPaint);
        // Volcanic highland rock on Kilimanjaro / Meru / Ngorongoro slopes (darker basaltic ridges, lighter high scree)
        float3 stone = mix(ROCK, ROCK_HIGH, smoothstep(0.28, 0.62, high));
        float3 hamada = mix(float3(0.66, 0.44, 0.31), float3(0.52, 0.40, 0.34), smoothstep(0.12, 0.40, high));
        float3 baseRock = mix(stone, hamada, desert);

        // True 3D triplanar rock fractures + scalloped turf-over-rock overhang at mountain zoom,
        // plus multi-scale world-metre (P) volcanic rock & alpine turf micro-detail up to zoom 21.5
        // so close-up views of Kilimanjaro & Tanzania never look blurry or flat.
        // Not inside Tanzania: there the biome paint carries the colour and a calm, material-driven
        // detail (below) replaces the grainy triplanar rock.
        float triFade = smoothstep(5.5, 8.2, zoom) * wild * (1.0 - tzPaint);
        if (triFade > 0.01) {
            float3 aw = pow(abs(Ng), float3(4.0));
            aw /= max(aw.x + aw.y + aw.z, 1e-5);
            // Macro mountain strata (~1.5 km cells) + meso (~180 m) + fine (~22 m) + close (~3.5 m),
            // each band-limited by mpp so nothing aliases far away and nothing blurs up close.
            float wMacro = 1.0 - smoothstep(0.25, 0.85, length(fwidth(gq * 6.0)));
            float wMeso  = 1.0 - smoothstep(35.0, 140.0, mpp);
            float wFine  = 1.0 - smoothstep(4.5, 18.0, mpp);
            float wClose = 1.0 - smoothstep(0.6, 2.8, mpp);

            float3 sp = float3(gq * 1.4, high * 22.0);
            float2 rp = float2(0.5, 0.0);
            if (wMacro > 0.01) {
                float2 rMac = zuriGlobeTriRock(sp.yz) * aw.x + zuriGlobeTriRock(sp.xz) * aw.y + zuriGlobeTriRock(sp.xy) * aw.z;
                rp = mix(rp, rMac, wMacro);
            }
            // World-metre multi-scale rock strata & crevices (anchored to exact local metres P)
            float2 rLocal = float2(0.5, 0.0);
            float localW = 0.0;
            if (wMeso > 0.01) {
                float2 rm = zuriGlobeTriRock(P * 0.0055 + float2(3.7, -8.1));
                rLocal = mix(rLocal, rm, 0.55 * wMeso);
                localW = max(localW, wMeso);
            }
            if (wFine > 0.01) {
                float2 rf = zuriGlobeTriRock(P * 0.042 + float2(-14.2, 11.9));
                rLocal = mix(rLocal, float2(rLocal.x * 0.55 + rf.x * 0.45, max(rLocal.y, rf.y * 0.85)), wFine);
                localW = max(localW, wFine);
            }
            if (wClose > 0.01) {
                float2 rc = zuriGlobeTriRock(P * 0.26 + float2(27.5, -19.3));
                rLocal = mix(rLocal, float2(rLocal.x * 0.65 + rc.x * 0.35, max(rLocal.y, rc.y * 0.65)), wClose);
                localW = max(localW, wClose);
            }
            float hR = mix(rp.x, rLocal.x, localW * 0.72);
            float cR = max(rp.y * wMacro, rLocal.y * localW);
            float hRS = mix(zuriGlobeTriRock(sp.xy - 0.14).x,
                            zuriGlobeTriRock(P * 0.0055 + float2(3.56, -8.24)).x, localW * 0.72);
            float rNdotL = clamp(0.92 + (hR - hRS) * 3.2, 0.42, 1.42);
            float rAO = clamp(0.60 + 0.40 * hR - 0.42 * cR, 0.26, 1.0) * (0.55 + 0.45 * tzRockAO);
            float3 rockDetailed = baseRock * (0.70 + 0.52 * hR) * rNdotL * rAO;

            // Multi-scale turf / montane foliage variation (crisp up to zoom 21.5)
            float hT = 0.5;
            if (wMacro > 0.01) {
                float tm = sqrt(saturate(zwNoise(sp.yz * 0.92 + 4.1))) * aw.x
                         + sqrt(saturate(zwNoise(sp.xz * 0.92 + 4.1))) * aw.y
                         + sqrt(saturate(zwNoise(sp.xy * 0.92 + 4.1))) * aw.z;
                hT = mix(hT, tm, wMacro);
            }
            if (wMeso > 0.01) {
                float t1 = zwNoise(P * 0.006 + float2(9.1, 2.7));
                hT = mix(hT, hT * 0.55 + t1 * 0.45, wMeso * 0.8);
            }
            if (wFine > 0.01) {
                float t2 = zwNoise(P * 0.055 + float2(-6.3, 18.4));
                hT = mix(hT, hT * 0.62 + t2 * 0.38, wFine * 0.75);
            }
            if (wClose > 0.01) {
                float t3 = zwNoise(P * 0.32 + float2(21.7, -9.5));
                hT = mix(hT, hT * 0.70 + t3 * 0.30, wClose * 0.7);
            }
            // Perturb normal slightly with local micro-relief so sunlight catches ridges & scree up close
            if (localW > 0.01) {
                float freq = wFine > 0.3 ? 0.042 : 0.006;
                float eM = max(mpp * 1.4, 0.5);
                float hn0 = zwNoise(P * freq + float2(-6.3, 18.4));
                float hnx = zwNoise((P + float2(eM, 0.0)) * freq + float2(-6.3, 18.4));
                float hny = zwNoise((P + float2(0.0, eM)) * freq + float2(-6.3, 18.4));
                float2 microSlope = float2(hn0 - hnx, hn0 - hny) * (0.32 + 0.36 * rock) * localW;
                Ng = normalize(Ng + float3(microSlope, 0.0));
            }
            float edgeF = (1.0 - rock) + (hT - hR) * 0.28;
            float mTurf = smoothstep(0.44, 0.50, edgeF);
            float lipM = saturate(mTurf * (1.0 - mTurf) * 4.0);
            float underS = smoothstep(0.24, 0.44, edgeF) * (1.0 - mTurf);
            float3 surface = mix(rockDetailed * (1.0 - 0.46 * underS), albedo * (0.86 + 0.28 * hT), mTurf);
            surface = mix(surface, float3(0.11, 0.09, 0.06), lipM * 0.65);
            albedo = mix(mix(albedo, baseRock, rock * 0.9), surface, triFade);
        } else {
            albedo = mix(albedo, baseRock, rock * 0.9);
        }
        // Tanzania close-up detail: soft, band-limited and driven by what the ground is. Woodland gets
        // gentle crown mottling, farmland a patchwork of fields, rock and scree a slow tonal drift. Each
        // layer fades out before its cells reach a pixel, so nothing sparkles or speckles.
        if (tzPaint > 0.001) {
            float wBroad = 1.0 - smoothstep(60.0, 220.0, mpp);
            float wMeso = 1.0 - smoothstep(14.0, 50.0, mpp);
            float wFine = 1.0 - smoothstep(1.6, 6.0, mpp);
            float3 a = albedo;
            if (wBroad > 0.01) {
                float n1 = zwNoise(P * 0.0011 + float2(3.1, -7.4));
                float n2 = zwNoise(P * 0.0042 + float2(-2.6, 5.9));
                a *= 1.0 + ((n1 - 0.5) * 0.07 + (n2 - 0.5) * 0.04) * wBroad;
            }
            if (wMeso > 0.01) {
                // Fields: rotated ~140 x 95 m plots, each a slightly different crop tone.
                float2 fq = float2(dot(P, float2(0.80, 0.60)) / 140.0, dot(P, float2(-0.60, 0.80)) / 95.0);
                float hf = zwHash(int2(floor(fq)));
                float3 fieldTint = mix(float3(1.07, 1.01, 0.86), float3(0.88, 1.05, 0.93), hf);
                fieldTint = mix(fieldTint, float3(1.0), smoothstep(0.35, 0.0, abs(hf - 0.5)) * 0.6);
                a = mix(a, a * fieldTint, saturate(tzMat.b * 1.4) * wMeso);
                // Mineral ground: a slow drift between warm and cool greys.
                float m = zwNoise(P * 0.012 + float2(11.3, 4.2));
                a *= 1.0 + (m - 0.5) * 0.10 * tzMat.g * wMeso;
            }
            if (wFine > 0.01) {
                // Tree crowns: soft dark dabs ~9 m across, only where there is canopy.
                float c1 = zwNoise(P * 0.11 + float2(-4.7, 9.3));
                float crown = smoothstep(0.52, 0.80, c1) * saturate(tzMat.r * 1.3);
                a *= 1.0 - crown * 0.20 * wFine;
            }
            albedo = mix(albedo, a, tzPaint * wild);
        }
        // Snow line: about 0.61 of the world's height in the tropics (Kibo = 5895/8600 = 0.685 -> snow;
        // Mount Meru = 4562/8600 = 0.530 -> bare rock/forest, keeping Kibo as Tanzania's only snow peak).
        float snowLine = 0.61 - 0.46 * smoothstep(18.0, 60.0, abs(lat)) + 0.12 * smoothstep(0.45, 0.80, bm.r);
        float snowBreakup = (zwNoise(P * 0.004 + float2(5.2, -3.8)) - 0.5) * 0.035 * tzDemW;
        float snowCap = smoothstep(snowLine, snowLine + 0.06, high - hollow * 0.14 + rockNoise * 0.02 + snowBreakup) * wild;
        // Crisp Kibo glacier cap inside Tanzania (high > 0.605; Meru peaks at 0.530 so stays snow-free).
        float kiboSnow = smoothstep(0.605, 0.645, high - hollow * 0.10 + snowBreakup) * tzDemW * wild;
        float sw = max(fwidth(bm.g) * 1.5, 0.06);
        float snow = max(max(smoothstep(0.5 - sw, 0.5 + sw, bm.g) * (1.0 - tzPlainMask), snowCap) * (1.0 - tzPaint), kiboSnow);
        albedo = mix(albedo, float3(0.95, 0.97, 1.00), snow);
        // Subtle natural variation so wide biomes are never one flat colour: three broad octaves of
        // smooth noise (about 25, 8 and 3 km) at a few percent, with a faint green / ochre drift; the
        // finest fades out long before it could read as grain.
        {
            float n1 = zwNoise(gq * 0.8 + 1.3), n2 = zwNoise(gq * 2.4 + 4.1), n3 = zwNoise(gq * 7.0 + 2.2);
            float fineFade = 1.0 - smoothstep(0.2, 0.7, length(fwidth(gq * 7.0)));
            float vary = (n1 - 0.5) * 0.07 + (n2 - 0.5) * 0.035 + (n3 - 0.5) * 0.015 * fineFade;
            albedo *= 1.0 + vary * wild;
            albedo = mix(albedo, albedo * float3(1.05, 0.98, 0.90), saturate((n2 - 0.5) * 2.0) * 0.25 * wild * (1.0 - snow));
        }
        }
        float2 tilt = float2(0.0);

        // Close to Dar the land settles smoothly into the city's calm ground so the 3D tiles sit in
        // it seamlessly without synthetic camo patches or fake embossed rims.
        float3 ground = mix(CITY_GROUND, float3(0.66, 0.71, 0.45), forest * 0.30 * (1.0 - smoothstep(7.5, 9.5, zoom)));
        // Plain-white style: built and dry ground white, forest keeps its green.
        if (u.relief.w > 0.5) ground = mix(float3(0.80), ground, saturate(forest * 0.30 * (1.0 - smoothstep(7.5, 9.5, zoom))));
        albedo = mix(albedo, ground, cityBlend);

        // Fenn relief from the Dar elevation model: hue-shifted hill light, valley occlusion, ridge
        // light, terracotta on steep ground and scrub green up high (none of it where the city is
        // built up). Only inside the Dar window, only on land; flat ground keeps its colour exactly.
        float reliefW = darWeight * isLand * (style.dem.w > 0.0 ? 1.0 : 0.0);
        ZuriRelief R = { float3(1.0), 0.0, 0.0 };
        if (style.dem.w > 0.0 && darWeight > 0.0) {
            float2 dvuv = saturate(darUV);
            R = zuriRelief(dem, s, float2(dvuv.x, dvuv.y), mpp, shoreM, smoothstep(0.12, 0.45, darLight), style);
        }
        albedo = mix(albedo, style.greenHigh.rgb, R.high * 0.45 * reliefW);
        albedo = mix(albedo, style.bareSteep.rgb, R.bare * 0.6 * reliefW);
        // The land's shade is the real surface's: its own cast shadow and how deep it sits among its
        // surroundings (both from zuriGlobeVertex, or per-pixel Tanzania DEM when zoomed in).
        float gShadow = in.shade.y;
        float sunk = hollow * max(globeLiftScale(zoom) / GLOBE_LIFT_REF, 0.16 * tzDemW);
        float orbitW = 1.0 - flat;
        float3 globeRelief = ((zoom < 8.5 || tzDemW > 0.01) && isLand > 0.0) ? zuriRealRelief(Ng, clamp(sunk, -1.0, 1.0), gShadow, style) : float3(1.0);

        // Land: clay lighting like the buildings. Wrapped key light on the tilted normal, purple-blue
        // shadow tint and a soft sky fill from above (the flat map keeps exactly this, so the ground
        // meets the baked areas without a seam).
        float3 L = normalize(u.light.xyz);
        float3 Nl = normalize(N - (east * tilt.x + north * tilt.y) * isLand);
        float wrapLand = saturate((dot(Nl, L) + 0.45) / 1.45);
        float wrap = saturate((dot(N, L) + 0.45) / 1.45);
        float lit = wrapLand;
        float3 lightTint = mix(SHADOW_TINT, float3(1.0), smoothstep(0.0, 0.85, lit));
        float hemi = 0.96 + 0.06 * saturate(dot(Nl, N));
        float3 landColour = night ? albedo * NIGHT_LAND_TINT * (0.75 + 0.5 * lit) : albedo * lightTint * (0.86 + 0.22 * lit) * hemi;
        // Realistic relief on the flat map: kept alive at ALL zooms outside Dar via `tzDemW` so
        // Tanzania's mountains and craters stay crisply sculpted up to zoom 21.5.
        float orbit = orbitW;
        float globeReliefW = isLand * max(1.0 - smoothstep(6.5, 8.5, zoom), tzDemW) * (1.0 - reliefW);
        landColour *= mix(float3(1.0), globeRelief, globeReliefW);
        // From orbit the light is physical, with nothing painted: sunlight (moonlight at night) on the
        // relief normal, cut by the relief's own cast shadows and by the planet itself (the terminator
        // is simply where the sphere turns away from the light), plus the cool sky, which fades through
        // twilight. Every dark area on the globe is a real shadow.
        float ndl = dot(N, L);
        float3 Nw = normalize(east * Ng.x + north * Ng.y + N * Ng.z);
        // A soft, wide terminator; the sun turns golden as it nears it; relief shadows keep some
        // bounced light so they read deep but never black or harsh.
        float planetDay = smoothstep(-0.10, 0.28, ndl);
        float twilight = smoothstep(-0.30, 0.35, ndl);
        float3 sunC = globeSun(ndl, night);
        float3 skyC = night ? SKY_MOON : SKY_DAY;
        float lambert = saturate((dot(Nw, L) + 0.06) / 1.06);
        float sunK = lambert * mix(0.30, 1.0, gShadow) * planetDay;
        // Valleys see less of the sky and ridges more.
        float skyK = (0.5 + 0.5 * Ng.z) * clamp(1.0 - sunk * 0.9, 0.45, 1.25) * twilight;
        float3 physLand = albedo * (sunC * sunK + skyC * skyK + 0.02) * (night ? 0.7 : 1.0);
        physLand = night ? physLand : globeTone(physLand);
        landColour = mix(landColour, physLand, orbit);
        landColour *= mix(float3(1.0), R.light, reliefW);

        // Ocean: from orbit a dark, deep ocean that lightens over the continental shelf; zooming in it
        // eases (zoom 5.5 to 9.5) into the map's pale sea, and close in settles into exactly the overview
        // city's water colour, so all water is one sea at city zooms.
        float depthT = smoothstep(0.15, 0.42, seaSDF);
        float shelf = smoothstep(0.40, 0.5, seaSDF) * (1.0 - isLand);
        float citySea = smoothstep(8.2, 10.2, zoom);
        float3 mapSea = night ? mix(NIGHT_DEEP, NIGHT_SEA, depthT) : mix(DAY_DEEP, DAY_SEA, depthT);
        mapSea = mix(mapSea, night ? NIGHT_SHALLOW : DAY_SHALLOW, shelf * 0.35 * (1.0 - citySea));
        float3 orbitSea = night ? mix(GLOBE_NIGHT_DEEP, GLOBE_NIGHT_SEA, depthT) : mix(GLOBE_DEEP, GLOBE_SEA, depthT);
        orbitSea = mix(orbitSea, night ? NIGHT_DEEP : GLOBE_SHELF, shelf * 0.55);
        // By day the globe's ocean is the city's water style at planetary scale: water absorbs red
        // first (Beer-Lambert along the depth read from the coast field), so coral-sand shallows turn
        // turquoise, then azure, then the deep regional blue: warm turquoise-azure in the tropics,
        // cerulean at mid latitudes, slate toward the poles, with slow gyres so no sea is one flat tone.
        float swellN = 0.0;
        float3 swellNormal = N;
        if (!night) {
            float alat = abs(lat);
            float3 tropical = float3(0.016, 0.300, 0.520);
            float3 temperate = float3(0.030, 0.205, 0.420);
            float3 polar = float3(0.120, 0.215, 0.300);
            float3 deepC = mix(tropical, temperate, smoothstep(18.0, 38.0, alat));
            deepC = mix(deepC, polar, smoothstep(45.0, 68.0, alat));
            float2 gq = world * float2(96.0, 48.0);
            float gyre = zwFbm(gq + float2(zwNoise(gq * 0.5 + 3.0), zwNoise(gq * 0.5 + 9.0)) * 1.5);
            deepC *= 0.86 + 0.28 * gyre;
            deepC = mix(deepC, deepC * float3(0.80, 1.06, 1.04), smoothstep(0.55, 0.8, gyre) * 0.5 * (1.0 - smoothstep(25.0, 45.0, alat)));
            float path = max(-shoreM, 0.0) / 2500.0;
            float3 absorb = exp(-float3(0.45, 0.10, 0.07) * path);
            float3 sand = float3(0.880, 0.830, 0.680);
            float3 mid = float3(0.014, 0.368, 0.572);
            float3 shallowC = mix(mid, sand, absorb.r * 0.75);
            float3 dayOcean = mix(deepC, shallowC, saturate(absorb.g * 1.15));
            // Turquoise lagoons along warm coasts (#3CC4C0 toward #17707A).
            float lagoon = exp(-path * 1.4) * (1.0 - smoothstep(25.0, 40.0, alat));
            dayOcean = mix(dayOcean, mix(float3(0.090, 0.439, 0.478), float3(0.235, 0.769, 0.753), exp(-path * 3.0)), lagoon * 0.55);
            orbitSea = mix(orbitSea, dayOcean, 0.85);
            mapSea = mix(mapSea, dayOcean, 0.55 * (1.0 - citySea));
            // Long ocean swell on the world grid (precise everywhere), faded before it can alias.
            float2 sq = world * float2(16384.0, 8192.0);
            float3 s1 = zwNoiseD(sq);
            float3 s2 = zwNoiseD(sq * 2.7 + 5.0);
            // Faded while a swell cell is still large on screen (over ~8 px), so it never reads as a grid.
            float a1 = 1.0 - smoothstep(0.06, 0.125, length(fwidth(sq)));
            float a2 = 1.0 - smoothstep(0.06, 0.125, length(fwidth(sq * 2.7)));
            float2 slope = s1.yz * 0.06 * a1 + s2.yz * 0.03 * a2;
            swellN = a1;
            swellNormal = normalize(N - (east * slope.x + north * slope.y));
        }
        float3 sea = mix(orbitSea, mapSea, smoothstep(5.5, 9.5, zoom));
        float3 seaColour = night ? sea * (0.7 + 0.45 * wrap) : sea * mix(float3(0.80, 0.84, 0.97), float3(1.0), wrap);
        // The same physical light on the ocean from orbit (normalised so the lit sea keeps its colour).
        float3 physSea = sea * (sunC * saturate(ndl) * planetDay + skyC * twilight + 0.025) * (night ? 1.6 : 1.05);
        seaColour = mix(seaColour, physSea, orbit);
        // Close in the sea becomes the shared still skill ocean (the baked tiles' water), with its
        // depth read from the coast field, so globe, city and tiles are one sea.
        if (citySea > 0.0) {
            float depth = max(-shoreM, 0.0);
            float3 ocean = zuriOcean(depth, P, toEye / max(dist, 1e-3), mpp, night, style.sun.xyz, 0.0);
            seaColour = mix(seaColour, ocean, citySea);
        }

        // A soft glint where the key light reflects off the sea (fades as the map flattens).
        if (flat < 0.999 && isLand < 0.999) {
            float3 V = toEye / max(dist, 1e-3);
            float3 Ns = night ? N : swellNormal;
            float3 H = normalize(L + V);
            float nh = saturate(dot(Ns, H));
            float nv = saturate(dot(Ns, V));
            // Dual-lobe GGX: a tight sun glint and a broad sheen across the swell.
            float aT = 0.08, aB = 0.30;
            float dT = aT * aT / (PI_F * pow(nh * nh * (aT * aT - 1.0) + 1.0, 2.0));
            float dB = aB * aB / (PI_F * pow(nh * nh * (aB * aB - 1.0) + 1.0, 2.0));
            float fres = 0.02 + 0.98 * pow(1.0 - nv, 5.0);
            float lit = saturate(dot(Ns, L)) * planetDay;
            float spec = (min(dT, 40.0) * 0.010 + dB * 0.035) * lit * (0.6 + 0.4 * fres) * (1.0 - isLand) * (1.0 - flat);
            seaColour += (night ? float3(0.45, 0.55, 0.85) * 0.8 : mix(float3(1.0, 0.96, 0.90), sunC, orbit * 0.6)) * spec;
            // The sky's bounce off the water toward the limb.
            if (!night) seaColour = mix(seaColour, SKY_DAY * 0.9 + 0.05, fres * 0.35 * twilight * (1.0 - isLand) * (1.0 - flat));
        }

        float3 colour = mix(seaColour, landColour, isLand);
        // Tanzania: a slight lift inside, a dark soft halo, then the warm gold core.
        float3 inkC = float3(0.133);
        float3 goldC = night ? float3(0.918, 0.847, 0.682) : float3(0.773, 0.667, 0.463);
        colour = mix(colour, colour * 1.06 + 0.015, tzInside * countryFade * 0.6);
        colour = mix(colour, inkC, outlineHalo * countryFade * (night ? 0.35 : 0.22));
        colour = mix(colour, goldC, outline * countryFade * 0.95);
        // The service area ring on land, with subtle exterior softening so Dar stands out cleanly.
        float outsideLuma = dot(colour, float3(0.299, 0.587, 0.114));
        float3 outsideSoft = mix(colour, float3(outsideLuma) * (night ? 0.84 : 0.96), 0.38);
        colour = mix(colour, outsideSoft, areaOutside * 0.65);
        colour = mix(colour, colour * 1.04 + float3(0.016, 0.013, 0.006), areaTint * 0.45);
        colour = mix(colour, inkC, areaHalo * (night ? 0.30 : 0.18));
        colour = mix(colour, goldC, areaRing * 0.95);

        if (night) {
            // City lights of the world: the light map, smooth (no per-cell sparkle, which drew a grid of
            // squares), strongest from far away; inside the Dar window Dar's own glow replaces it.
            float lightsFade = 1.0 - smoothstep(7.0, 10.0, zoom);
            colour += CITY_LIGHT * dt.g * dt.g * 1.1 * lightsFade * (1.0 - darWeight);
            // Dar es Salaam: light spilling from its real buildings and streets (a sum of 300 m, 1.2 km
            // and 4 km blurs of the city's footprints), soft at every zoom and gone once the city's own
            // lights take over. A faint wide halo keeps Dar findable from orbit.
            float dLat = (lat - (-6.80)) * 111.0;
            float dLon = (lon - 39.28) * 111.0 * cos(6.8 * PI_F / 180.0);
            float km = length(float2(dLat, dLon));
            float halo = exp(-km * km / (2.0 * 45.0 * 45.0)) * 0.30 * (1.0 - smoothstep(5.0, 8.0, zoom));
            float spill = darLight * mix(0.95, 0.6, smoothstep(6.0, 10.0, zoom));
            colour += CITY_LIGHT * (halo + spill) * (1.0 - smoothstep(9.5, 12.5, zoom)) * mix(0.35, 1.0, isLand);
        }

        // Atmosphere on the globe: the limb brightens into the halo (fresnel).
        if (flat < 0.999) {
            float limb = saturate(facing);
            float3 halo = night ? NIGHT_HALO : GLOBE_HALO;
            float fres = pow(1.0 - limb, night ? 3.5 : 4.0) * (1.0 - flat);
            colour = mix(colour, halo, fres * (night ? 0.40 : 0.42) * mix(1.0, twilight, orbit));
        }
        // A hair of screen dither from orbit so the smooth dark gradients never band.
        colour += (hash(in.position.xy) - 0.5) * 0.008 * orbit;

        // Flat map: distant ground melts into the horizon haze.
        if (u.h1.w > 0.5) {
            colour = mix(colour, zuriCineHaze(colour, -toEye, u.eye.w, u.h0, u.h1, u.h2), flat);
        } else {
            float haze = smoothstep(u.eye.w * 2.5, u.eye.w * 20.0, dist) * flat;
            colour = mix(colour, night ? NIGHT_HORIZON : DAY_HORIZON * 1.12, haze);
        }
        float alpha = smoothstep(-0.02, 0.02, facing);
        if (in.patch > 1.25) alpha *= saturate((in.patch - 1.5) * 2.0);
        return float4(colour, alpha);
    }

    // Globe clouds: sculpted cumulus meshes (smooth unions of blobs with flat bases), drifting east.
    struct Puff { float4 anchor; float4 offset; };
    struct CloudVertex { float4 position; float4 normal; };
    struct CloudFrame { float3 lu; float3 le; float3 ln; float size; float stretch; float yaw; float visible; };

    CloudFrame cloudFrame(Puff p, constant GlobeUniforms &u) {
        float lat = p.anchor.x * PI_F / 180.0;
        float lon = p.anchor.y * PI_F / 180.0 + u.screen.z * 0.004;
        float3 up = float3(cos(lat) * cos(lon), cos(lat) * sin(lon), sin(lat));
        float3 east = float3(-sin(lon), cos(lon), 0.0);
        float3 north = cross(up, east);
        float3x3 toLocal = float3x3(u.earthToLocal[0].xyz, u.earthToLocal[1].xyz, u.earthToLocal[2].xyz);
        CloudFrame f;
        f.lu = toLocal * up; f.le = toLocal * east; f.ln = toLocal * north;
        f.size = p.anchor.w * smoothstep(0.0, 1.0, u.screen.w);
        f.stretch = p.offset.z;
        f.yaw = p.offset.x;
        float3 toEye = u.eye.xyz - float3(0.0, 0.0, -R);
        f.visible = dot(f.lu, normalize(toEye)) - R / length(toEye) + (p.anchor.z + p.anchor.w) / R * 0.8;
        return f;
    }

    // The mesh point (x along the cloud, y across, z up) turned by the cloud's yaw and stretched along it.
    float3 cloudOffset(float3 v, CloudFrame f) {
        float c = cos(f.yaw), s = sin(f.yaw);
        float2 h = float2(v.x * f.stretch, v.y);
        h = float2(h.x * c - h.y * s, h.x * s + h.y * c);
        return f.le * h.x + f.ln * h.y + f.lu * v.z;
    }
    float3 cloudNormal(float3 n, CloudFrame f) {
        float c = cos(f.yaw), s = sin(f.yaw);
        float2 h = float2(n.x / f.stretch, n.y);
        h = float2(h.x * c - h.y * s, h.x * s + h.y * c);
        return normalize(f.le * h.x + f.ln * h.y + f.lu * n.z);
    }

    struct PuffOut {
        float4 position [[position]];
        float3 normal;
        float3 local;
        float3 up;
        float ao;
        float height;
        float visible;
        float day;
    };

    vertex PuffOut zuriPuffVertex(uint vid [[vertex_id]], uint iid [[instance_id]],
                                  const device CloudVertex *mesh [[buffer(0)]], constant GlobeUniforms &u [[buffer(1)]],
                                  const device Puff *puffs [[buffer(2)]]) {
        Puff p = puffs[iid];
        CloudFrame f = cloudFrame(p, u);
        CloudVertex mv = mesh[vid];
        float3 world = f.lu * (R + p.anchor.z) + cloudOffset(mv.position.xyz, f) * f.size;
        float3 local = world - float3(0.0, 0.0, R);
        PuffOut o;
        o.position = u.viewProjection * float4(local, 1.0);
        o.normal = cloudNormal(mv.normal.xyz, f);
        o.local = local;
        o.up = f.lu;
        o.ao = mv.position.w;
        o.height = saturate(mv.position.z / 1.2);
        o.visible = f.visible;
        o.day = dot(f.lu, normalize(u.light.xyz));
        return o;
    }

    // Ivory crests, cool sky-blue crevices and soft translucent silhouettes, dimmed past the terminator.
    fragment float4 zuriPuffFragment(PuffOut in [[stage_in]], constant GlobeUniforms &u [[buffer(0)]]) {
        if (in.visible < 0.0) discard_fragment();
        bool night = u.mercator.w > 0.5;
        float3 L = normalize(u.light.xyz);
        float3 N = normalize(in.normal);
        float3 V = normalize(u.eye.xyz - in.local);
        float wrap = saturate((dot(N, L) + 0.18) / 1.18);
        float day = smoothstep(-0.12, 0.30, in.day);
        float3 crest = night ? float3(0.76, 0.74, 0.88) : float3(1.0, 0.985, 0.95);
        float3 crevice = night ? float3(0.24, 0.27, 0.44) : float3(0.48, 0.60, 0.80);
        float3 belly = night ? float3(0.32, 0.32, 0.48) : float3(0.56, 0.66, 0.82);
        float cav = smoothstep(0.12, 0.88, in.ao);
        float3 colour = mix(crevice, crest, cav * (0.22 + 0.78 * wrap));
        colour = mix(belly * (0.78 + 0.22 * wrap), colour, smoothstep(0.02, 0.45, in.height + wrap * 0.22));
        // Soft sun-lit forward scattering on the crests and silver-blue rim.
        float sheen = pow(saturate(dot(reflect(-L, N), V)), 6.0) * 0.14 * cav;
        float ndv = saturate(abs(dot(N, V)));
        float rim = pow(1.0 - ndv, 2.5);
        colour += float3(1.0, 0.97, 0.92) * sheen + (night ? NIGHT_HALO * 0.28 : float3(0.84, 0.90, 0.98) * 0.28) * rim;
        colour *= mix(night ? 0.52 : 0.30, 1.0, day);
        float edgeSoft = smoothstep(0.05, 0.42, ndv);
        float alpha = u.screen.w * smoothstep(0.0, 0.01, in.visible) * edgeSoft * 0.92;
        return float4(colour, alpha);
    }

    // Procedural puff trees (city recipes) standing on the globe, in their own baked colours with clay light.
    struct TreeVertex { packed_float3 position; packed_char4 normal; packed_uchar4 colour; };
    struct TreeOut {
        float4 position [[position]];
        float3 normal;
        float3 colour;
        float3 up;
        float height;
        float visible;
        float day;        // the planet's facing to the light at this tree (sun elevation, -1..1)
    };

    // One tree's frame on the (raised) globe: the earth-centred ground point and its local axes.
    struct TreeFrame { float3 ground; float3 up; float3 east; float3 north; float size; float visible; };

    TreeFrame treeFrame(float4 t, constant GlobeUniforms &u, texture2d<float> heights, sampler ls) {
        float lat = t.x * PI_F / 180.0, lon = t.y * PI_F / 180.0;
        float3 up = float3(cos(lat) * cos(lon), cos(lat) * sin(lon), sin(lat));
        float3 east = float3(-sin(lon), cos(lon), 0.0);
        float3 north = cross(up, east);
        float3x3 toLocal = float3x3(u.earthToLocal[0].xyz, u.earthToLocal[1].xyz, u.earthToLocal[2].xyz);
        float3 lu = toLocal * up, le = toLocal * east, ln = toLocal * north;
        float c = cos(t.w), sn = sin(t.w);
        TreeFrame f;
        f.up = lu;
        f.east = le * c + ln * sn;
        f.north = -le * sn + ln * c;
        float lift = globeLift(globeWorldUV(t.x, t.y), u, heights, ls);
        f.ground = lu * (R + lift);
        // Trees grow out of the ground as the globe comes into view and sink back as it unrolls.
        f.size = t.z * smoothstep(0.0, 1.0, u.screen.w);
        float3 toEye = u.eye.xyz - float3(0.0, 0.0, -R);
        f.visible = dot(lu, normalize(toEye)) - R / length(toEye) + (t.z + lift) / R * 0.5;
        return f;
    }

    vertex TreeOut zuriTreeVertex(uint vid [[vertex_id]], uint iid [[instance_id]],
                                  const device TreeVertex *mesh [[buffer(0)]], constant GlobeUniforms &u [[buffer(1)]],
                                  const device float4 *trees [[buffer(2)]],
                                  texture2d<float> land [[texture(0)]], texture2d<float> heights [[texture(1)]],
                                  sampler ls [[sampler(0)]]) {
        TreeFrame f = treeFrame(trees[iid], u, heights, ls);
        TreeVertex v = mesh[vid];
        float3 p = float3(v.position);
        float3 world = f.ground + (f.east * p.x + f.north * p.y + f.up * p.z) * f.size;
        TreeOut o;
        o.position = u.viewProjection * float4(world - float3(0.0, 0.0, R), 1.0);
        float3 n = float3(v.normal.xyz) / 127.0;
        o.normal = normalize(f.east * n.x + f.north * n.y + f.up * n.z);
        o.colour = float3(v.colour.rgb) / 255.0;
        o.up = f.up;
        o.height = p.z;
        o.visible = f.visible;
        o.day = dot(f.up, normalize(u.light.xyz));
        return o;
    }

    // Trees receive the globe's physical light: sun (moon) Lambert, cut where the planet turns from the
    // light, plus the sky from above that fades through twilight. No painted tint.
    fragment float4 zuriTreeFragment(TreeOut in [[stage_in]], constant GlobeUniforms &u [[buffer(0)]]) {
        if (in.visible < 0.0) discard_fragment();
        bool night = u.mercator.w > 0.5;
        float3 L = normalize(u.light.xyz);
        float3 N = normalize(in.normal);
        float day = smoothstep(-0.10, 0.28, in.day);
        float twilight = smoothstep(-0.30, 0.35, in.day);
        float3 sunC = globeSun(in.day, night);
        float3 skyC = night ? SKY_MOON : SKY_DAY;
        float sunK = saturate(dot(N, L)) * day;
        float skyK = (0.55 + 0.45 * dot(N, normalize(in.up))) * twilight;
        float3 colour = in.colour * (sunC * sunK + skyC * skyK * 1.3 + 0.03) * (0.9 + 0.12 * saturate(in.height));
        float3 V = normalize(u.eye.xyz);
        float rim = pow(1.0 - saturate(abs(dot(N, V))), 3.0);
        colour += (night ? NIGHT_HALO * 0.10 : float3(0.06)) * rim * twilight;
        colour = night ? colour * 0.8 : globeTone(colour);
        return float4(colour, smoothstep(0.0, 0.01, in.visible));
    }

    // Tree shadows: each tree mesh flattened onto its ground along the light (a planar cast shadow),
    // drawn before the trees as a soft blue darkening that fades as the sun sets at that spot.
    struct ShadowOut { float4 position [[position]]; float alpha; float visible; float2 blob; };

    vertex ShadowOut zuriTreeShadowVertex(uint vid [[vertex_id]], uint iid [[instance_id]],
                                          const device TreeVertex *mesh [[buffer(0)]], constant GlobeUniforms &u [[buffer(1)]],
                                          const device float4 *trees [[buffer(2)]],
                                          texture2d<float> land [[texture(0)]], texture2d<float> heights [[texture(1)]],
                                          sampler ls [[sampler(0)]]) {
        TreeFrame f = treeFrame(trees[iid], u, heights, ls);
        float3 p = float3(mesh[vid].position);
        float3 offset = (f.east * p.x + f.north * p.y + f.up * p.z) * f.size;
        float3 L = normalize(u.light.xyz);
        float lz = dot(L, f.up);
        float height = max(dot(offset, f.up), 0.0);
        float3 flatOffset = offset - L * (height / max(lz, 0.2));
        flatOffset -= f.up * dot(flatOffset, f.up);
        // A hair below the ground so the trunk's foot always wins the depth test.
        float3 world = f.ground + flatOffset - f.up * f.size * 0.02;
        ShadowOut o;
        o.position = u.viewProjection * float4(world - float3(0.0, 0.0, R), 1.0);
        bool night = u.mercator.w > 0.5;
        o.alpha = 0.30 * smoothstep(0.05, 0.30, lz) * u.screen.w * (night ? 0.4 : 1.0);
        o.visible = f.visible;
        // Where this point lies in the shadow's own footprint (along the light, across it), 0 at the
        // trunk, 1 at the far soft edge: the shadow fades out toward its tip and sides (a penumbra).
        float3 Lg = L - f.up * lz;
        float lg = length(Lg);
        float3 dirL = lg > 1e-4 ? -Lg / lg : f.east;
        float3 side = cross(f.up, dirL);
        float q = f.size;
        float reach = 0.55 + 1.0 / max(lz, 0.2);
        o.blob = float2(dot(flatOffset, dirL) / (q * reach), dot(flatOffset, side) / (q * 0.75));
        return o;
    }

    // Cloud shadows: each cloud flattened onto the ground along the light, a soft wide patch that
    // fades toward its edges and as the sun sets beneath it.
    vertex ShadowOut zuriCloudShadowVertex(uint vid [[vertex_id]], uint iid [[instance_id]],
                                           const device CloudVertex *mesh [[buffer(0)]], constant GlobeUniforms &u [[buffer(1)]],
                                           const device Puff *puffs [[buffer(2)]]) {
        Puff p = puffs[iid];
        CloudFrame f = cloudFrame(p, u);
        CloudVertex mv = mesh[vid];
        float3 offset = f.lu * p.anchor.z + cloudOffset(mv.position.xyz, f) * f.size;
        float3 L = normalize(u.light.xyz);
        float lz = dot(L, f.lu);
        float height = max(dot(offset, f.lu), 0.0);
        float3 flatOffset = offset - L * (height / max(lz, 0.25));
        flatOffset -= f.lu * dot(flatOffset, f.lu);
        float3 world = f.lu * R + flatOffset;
        ShadowOut o;
        o.position = u.viewProjection * float4(world - float3(0.0, 0.0, R), 1.0);
        bool night = u.mercator.w > 0.5;
        o.alpha = 0.22 * smoothstep(0.08, 0.35, lz) * u.screen.w * (night ? 0.0 : 1.0);
        o.visible = f.visible;
        o.blob = float2(length(mv.position.xy * float2(1.0 / 1.3, 1.0 / 0.8)), 0.0);
        return o;
    }

    // Writes only the shadow strength into the alpha mask (max blend: overlapping shadows never stack).
    fragment float4 zuriShadowFragment(ShadowOut in [[stage_in]]) {
        if (in.visible < 0.0 || in.alpha <= 0.002) discard_fragment();
        float r = length(float2(max(in.blob.x, 0.0) * 1.0 + min(in.blob.x, 0.0) * 2.5, in.blob.y));
        float a = in.alpha * (1.0 - smoothstep(0.25, 1.0, r));
        return float4(0.0, 0.0, 0.0, a);
    }
    fragment float4 zuriShadowClearFragment(SkyOut in [[stage_in]]) { return float4(0.0); }
    // Darkens by the mask toward a cool shadow colour, and puts the alpha back to opaque.
    fragment float4 zuriShadowResolveFragment(SkyOut in [[stage_in]], constant GlobeUniforms &u [[buffer(0)]]) {
        bool night = u.mercator.w > 0.5;
        return float4(night ? float3(0.01, 0.015, 0.04) : float3(0.03, 0.05, 0.11), 1.0);
    }
    """
}
