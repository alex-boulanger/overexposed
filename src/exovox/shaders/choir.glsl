#version 410 core
// EXOVOX choir: raymarched organic bodies fused by smooth union.
// lead human (+ three choir bodies), songbird, seal, bass ring. Every deformation is driven by the sound:
// loudness, the lead's simulated articulators, the creatures' simulation state, the composition's arc.
// All motion is periodic in uPhase: seamless loop.

uniform vec2 uRes;
uniform float uPhase;      // 0..1 over the loop
uniform vec4 uAmp;         // loudness: lead, songbird, seal, bass (0..1)
uniform vec3 uChoir;       // loudness: choir low, mid, high
uniform vec4 uMouth;       // lead articulators: jaw, lip aperture, lip protrusion, tongue height (0..1)
uniform vec4 uCreature;    // seal pulsing, songbird two-voice spread, songbird drive, alligator chaos (0..1)
uniform float uArc;        // composition arc 0..1 (peak ~65% of the loop)
uniform vec3 uSeed;        // per-seed offset into noise space
uniform vec3 uCol[4];      // lead/choir, songbird, seal, bass (linear RGB)
out vec4 fragColor;

const float TAU = 6.28318530718;

float hash(vec3 p) {
    p = fract(p * 0.3183099 + 0.1);
    p *= 17.0;
    return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
}

float noise(vec3 x) {
    vec3 i = floor(x), f = fract(x);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(mix(hash(i), hash(i + vec3(1, 0, 0)), f.x),
                   mix(hash(i + vec3(0, 1, 0)), hash(i + vec3(1, 1, 0)), f.x), f.y),
               mix(mix(hash(i + vec3(0, 0, 1)), hash(i + vec3(1, 0, 1)), f.x),
                   mix(hash(i + vec3(0, 1, 1)), hash(i + vec3(1, 1, 1)), f.x), f.y), f.z) * 2.0 - 1.0;
}

// loop-safe fbm: the noise domain travels on a circle as the phase goes 0 → 1
float fbm(vec3 p, float speed) {
    float a = TAU * uPhase * speed;
    vec3 o = uSeed + vec3(cos(a), sin(a), 0.0) * 1.7;
    float s = 0.0, w = 0.5;
    for (int i = 0; i < 4; i++) {
        s += w * noise(p + o);
        p = p * 2.03 + vec3(1.7, 9.2, 3.1);
        w *= 0.5;
    }
    return s;
}

float smin(float a, float b, float k) {
    float h = max(k - abs(a - b), 0.0) / k;
    return min(a, b) - h * h * k * 0.25;
}

float smax(float a, float b, float k) { return -smin(-a, -b, k); }

mat2 rot(float a) { float c = cos(a), s = sin(a); return mat2(c, -s, s, c); }

vec3 cHuman() { return vec3(0.0, 0.1 + 0.15 * sin(TAU * uPhase), 0.0); }
vec3 cBird()  { float a = TAU * uPhase * 2.0; return vec3(1.0 * cos(a), 0.85 + 0.25 * sin(a), 0.65 * sin(a)); }
vec3 cSeal()  { float a = TAU * (uPhase + 0.5); return vec3(1.0 * cos(a), -0.75, 1.0 * sin(a)); }

// lead: a body whose "mouth" is the simulated one. jaw stretches it and opens the cavity,
// lips set the opening and push a rim forward, the tongue lifts the crown.
float dLead(vec3 p) {
    p -= cHuman();
    p.xz *= rot(TAU * uPhase);  // the mouth turns once per loop
    float jaw = uMouth.x, lipAp = uMouth.y, lipProt = uMouth.z, tongue = uMouth.w;
    vec3 q = p / vec3(1.0, 1.0 + 0.35 * jaw * uAmp.x, 1.0);
    float r = 0.6 + 0.15 * uAmp.x;
    float d = length(q) - r;
    d -= 0.12 * tongue * uAmp.x * smoothstep(0.0, 0.6, p.y);                // crown lifts with the tongue
    vec3 m = p - vec3(r * 0.95, -0.05, 0.0);                                  // mouth on the +x side
    d -= 0.10 * lipProt * uAmp.x * exp(-12.0 * dot(m.yz, m.yz));              // lips protrude
    float cavity = length(m / vec3(0.6, 0.08 + 0.3 * lipAp * uAmp.x, 0.25 + 0.1 * jaw)) - 0.35;
    d = smax(d, -cavity, 0.08);                                              // the opening
    return d + (0.08 + 0.25 * uAmp.x) * fbm(p * 1.6, 1.0);
}

// choir: three companions circling the lead at three heights, swelling as they sing
float dChoir(vec3 p, int i, float amp) {
    float a = TAU * (uPhase + float(i) / 3.0);
    vec3 c = cHuman() + vec3(0.85 * cos(a), -0.35 + 0.35 * float(i), 0.85 * sin(a));
    p -= c;
    return length(p) - (0.05 + 0.24 * amp) + (0.02 + 0.08 * amp) * fbm(p * 3.0 + float(i) * 7.0, 2.0);
}

// songbird: two lobes, one per syrinx voice; they part as the interval between the voices grows
float dBird(vec3 p) {
    p -= cBird();
    p.xz *= rot(TAU * uPhase * 3.0);
    float split = 0.05 + 0.22 * uCreature.y;
    float r = 0.2 + 0.1 * uAmp.y;
    float lobes = smin(length(p - vec3(split, 0, 0)) - r, length(p + vec3(split, 0, 0)) - r * 0.85, 0.2);
    float spikes = sin(p.x * 18.0) * sin(p.y * 18.0) * sin(p.z * 18.0);
    return lobes + (0.02 + 0.1 * uAmp.y * (0.4 + uCreature.z)) * spikes + 0.05 * fbm(p * 4.0, 3.0);
}

// seal: elongated, undulating; rings of ripples with its pulsing
float dSeal(vec3 p) {
    p -= cSeal();
    p.xy *= rot(0.4 * sin(TAU * uPhase));
    p.y += 0.15 * sin(p.x * 3.0 + TAU * uPhase * 2.0) * (0.4 + uAmp.z);
    vec3 q = p / vec3(1.5 + 0.4 * uAmp.z, 0.65, 0.75);
    float d = (length(q) - 0.36 - 0.1 * uAmp.z) * 0.7;
    d += 0.05 * uCreature.x * uAmp.z * sin(p.x * 28.0 + TAU * uPhase * 8.0);  // pulse rings
    return d + (0.04 + 0.14 * uAmp.z) * fbm(p * 2.2, 2.0);
}

// bass: a heavy ring under everything; thickens with loudness, turns rough with the alligator's chaos
float dBass(vec3 p) {
    p.y += 1.45 - 0.08 * uAmp.w;
    p.xz *= rot(-TAU * uPhase);
    float ang = atan(p.z, p.x);
    p.y += (0.05 + 0.2 * uAmp.w) * sin(3.0 * ang + TAU * uPhase * 2.0);
    vec2 q = vec2(length(p.xz) - 1.3, p.y);
    float r = 0.15 + 0.15 * uAmp.w;
    float rough = 0.03 + 0.08 * uAmp.w + 0.2 * uCreature.w * uAmp.w;
    return length(q / vec2(1.0, 0.75)) * 0.75 - r + rough * fbm(p * (1.8 + 3.0 * uCreature.w), 1.0);
}

float map(vec3 p, out vec4 w) {
    float h = dLead(p);
    h = smin(h, dChoir(p, 0, uChoir.x), 0.3);
    h = smin(h, dChoir(p, 1, uChoir.y), 0.3);
    h = smin(h, dChoir(p, 2, uChoir.z), 0.3);
    float b = dBird(p), s = dSeal(p), g = dBass(p);
    w = exp(-8.0 * vec4(max(h, 0.0), max(b, 0.0), max(s, 0.0), max(g, 0.0)));
    w /= (w.x + w.y + w.z + w.w + 1e-4);
    return smin(smin(smin(h, b, 0.45), s, 0.5), g, 0.5);
}

vec3 normalAt(vec3 p) {
    vec4 w;
    const vec2 e = vec2(1.0, -1.0) * 0.0015;
    return normalize(e.xyy * map(p + e.xyy, w) + e.yyx * map(p + e.yyx, w) +
                     e.yxy * map(p + e.yxy, w) + e.xxx * map(p + e.xxx, w));
}

void main() {
    vec2 uv = (gl_FragCoord.xy - 0.5 * uRes) / uRes.y;
    float a = TAU * uPhase;
    float dist = 4.7 - 0.6 * uArc;  // the camera leans in towards the peak
    vec3 ro = vec3(dist * cos(a), 0.3 + 0.3 * sin(2.0 * a), dist * sin(a));
    vec3 fw = normalize(vec3(0.0, -0.2, 0.0) - ro), rt = normalize(cross(fw, vec3(0, 1, 0))), up = cross(rt, fw);
    vec3 rd = normalize(fw * 1.25 + uv.x * rt + uv.y * up);

    vec4 amp = uAmp;
    amp.x = max(amp.x, max(uChoir.x, max(uChoir.y, uChoir.z)));  // choir light shares the lead's colour
    float energy = dot(amp, vec4(0.4, 0.2, 0.2, 0.2));
    vec3 avg = (uCol[0] + uCol[1] + uCol[2] + uCol[3]) / 4.0;
    vec3 bg = mix(vec3(0.01, 0.01, 0.015), (0.06 + 0.1 * uArc) * avg, smoothstep(-0.8, 0.9, uv.y));
    bg *= 0.7 + 0.6 * energy;
    bg += 0.06 * uAmp.w * uCol[3] * smoothstep(0.2, -0.9, uv.y);  // the bass warms the floor
    vec3 col = bg;

    float t = 0.0;
    vec4 w;
    float glow = 0.0;
    for (int i = 0; i < 110; i++) {
        vec3 p = ro + rd * t;
        float d = map(p, w);
        glow += exp(-12.0 * max(d, 0.0)) * 0.012;
        if (d < 0.0012 * t) {
            vec3 n = normalAt(p);
            vec3 base = w.x * uCol[0] + w.y * uCol[1] + w.z * uCol[2] + w.w * uCol[3];
            vec3 l = normalize(vec3(0.6, 0.9, 0.4));
            float dif = max(dot(n, l), 0.0);
            float fres = pow(1.0 - max(dot(n, -rd), 0.0), 3.0);
            float sss = pow(clamp(1.0 + dot(rd, n), 0.0, 1.0), 2.0);
            float spec = pow(max(dot(reflect(rd, n), l), 0.0), 40.0);
            float lit = dot(w, amp);  // the singing body glows from inside
            col = base * (0.08 + 0.75 * dif) + base * sss * (0.25 + 1.2 * lit) + fres * 0.35 * base + spec * 0.4;
            break;
        }
        t += d * 0.6;
        if (t > 11.0) break;
    }
    col += glow * (0.35 + energy + 0.3 * uArc) * avg;
    col = col / (1.0 + col);                     // tone map
    col = pow(col, vec3(1.0 / 2.2));             // gamma
    col *= 1.0 - 0.35 * dot(uv * vec2(1.4, 0.8), uv * vec2(1.4, 0.8));  // vignette
    fragColor = vec4(col.bgr, 1.0);              // BGR for the ffmpeg pipe
}
