import { useEffect, useRef, useState } from 'react';

export type OrbState = 'idle' | 'indexing' | 'thinking';

interface LunaOrbProps {
  state?: OrbState;
  size?: number;
  ambient?: boolean;
  interactionPulse?: number;
  className?: string;
}

interface RippleWave {
  nx: number;
  ny: number;
  nz: number;
  bornAt: number;
  strength: number;
}

interface TrailStamp {
  x: number;
  y: number;
  vx: number;
  vy: number;
  bornAt: number;
  boost: number;
}

const MAX_RIPPLES = 6;
const MAX_TRAIL = 12;

// Build a balanced latitude/longitude dot lattice (~5,800 crisp GPU point-sprites)
// plus ~420 delicate orbiting stardust particles in a tilted halo around the orb.
function buildSphereVertexData(latBands: number, lonSegments: number): {
  data: Float32Array;
  count: number;
} {
  const values: number[] = [];
  // Core undulating dotted sphere (aMeta.x = 0.0 -> core)
  for (let i = 1; i < latBands; i++) {
    const theta = (i / latBands) * Math.PI;
    const sinT = Math.sin(theta);
    const cosT = Math.cos(theta);
    const ringCount = Math.max(18, Math.round(lonSegments * (0.22 + 0.78 * sinT)));
    for (let j = 0; j < ringCount; j++) {
      const phi = (j / ringCount) * Math.PI * 2;
      const ux = sinT * Math.cos(phi);
      const uy = cosT;
      const uz = sinT * Math.sin(phi);
      // Pack: ux, uy, uz, theta, phi, layer(0=core, 1=halo)
      values.push(ux, uy, uz, theta, phi, 0.0);
    }
  }

  // Delicate tilted orbital stardust halo drifting around the sphere (layer = 1.0)
  const haloCount = 420;
  for (let k = 0; k < haloCount; k++) {
    const frac = k / haloCount;
    const angle = frac * Math.PI * 2 * 3.0;
    // Deterministic pseudo-random radial & vertical spread
    const seed1 = Math.sin(k * 12.9898) * 43758.5453;
    const rand1 = seed1 - Math.floor(seed1);
    const seed2 = Math.sin(k * 78.233) * 24634.6345;
    const rand2 = seed2 - Math.floor(seed2);
    const orbitR = 1.24 + rand1 * 0.42;
    const tiltY = (rand2 - 0.5) * 0.42;
    const ux = Math.cos(angle) * orbitR;
    const uz = Math.sin(angle) * orbitR;
    const uy = tiltY + Math.sin(angle * 2.0) * 0.14;
    values.push(ux, uy, uz, rand1 * Math.PI, angle, 1.0);
  }

  return {
    data: new Float32Array(values),
    count: values.length / 6,
  };
}

const SPHERE_MESH = buildSphereVertexData(66, 118);

// WebGL2 GLSL ES 3.00 Vertex Shader:
// - Genuine 3D Simplex Noise -> divergence-free 3D Curl-Noise fluid currents
// - Multi-lobe sculptural harmonic waves
// - Decaying 12-stamp fluid pointer wake & vortex advection
// - 3D spherical shockwave ripples
// - Delicate orbital stardust ring
// - 3-pass rendering: Back Hemisphere (0), Front Hemisphere (1), Additive Neon Bloom (2)
const VERTEX_SHADER_SRC = `#version 300 es
precision highp float;
precision highp int;

layout(location = 0) in vec3 aUnitPos;
layout(location = 1) in vec3 aMeta; // x = theta/rand, y = phi/angle, z = layer (0 core, 1 halo)

uniform float uTime;
uniform float uRotY;
uniform float uRotX;
uniform float uWaveAmp;
uniform float uFlowEnergy;
uniform float uPointScale;
uniform float uAmbient;
uniform float uPass; // 0.0 = back, 1.0 = front, 2.0 = additive neon bloom
uniform vec4 uTouch; // xy = smoothed touch pos, z = eased hover/touch weight (0..1), w = press intensity (0..1)

uniform vec4 uRipples[${MAX_RIPPLES}];     // xyz = unit dir, w = age (< 0 inactive)
uniform float uRippleStr[${MAX_RIPPLES}];

uniform vec4 uTrailPos[${MAX_TRAIL}];      // xy = normalized (-1..1), z = age (<0 inactive), w = boost
uniform vec2 uTrailVel[${MAX_TRAIL}];      // xy = normalized velocity vector

out float vColorT;
out float vAlpha;
out float vBloom;
out float vSoftness;

// --- Ashima / Gustavson 3D Simplex Noise ---
vec4 permute(vec4 x) {
  return mod(((x * 34.0) + 1.0) * x, 289.0);
}
vec4 taylorInvSqrt(vec4 r) {
  return 1.79284291400159 - 0.85373472095314 * r;
}

float snoise(vec3 v) {
  const vec2 C = vec2(1.0 / 6.0, 1.0 / 3.0);
  const vec4 D = vec4(0.0, 0.5, 1.0, 2.0);

  vec3 i = floor(v + dot(v, C.yyy));
  vec3 x0 = v - i + dot(i, C.xxx);

  vec3 g = step(x0.yzx, x0.xyz);
  vec3 l = 1.0 - g;
  vec3 i1 = min(g.xyz, l.zxy);
  vec3 i2 = max(g.xyz, l.zxy);

  vec3 x1 = x0 - i1 + C.xxx;
  vec3 x2 = x0 - i2 + C.yyy;
  vec3 x3 = x0 - D.yyy;

  i = mod(i, 289.0);
  vec4 p = permute(
    permute(
      permute(i.z + vec4(0.0, i1.z, i2.z, 1.0)) +
      i.y + vec4(0.0, i1.y, i2.y, 1.0)
    ) +
    i.x + vec4(0.0, i1.x, i2.x, 1.0)
  );

  float n_ = 1.0 / 7.0;
  vec3 ns = n_ * D.wyz - D.xzx;

  vec4 j = p - 49.0 * floor(p * ns.z * ns.z);
  vec4 x_ = floor(j * ns.z);
  vec4 y_ = floor(j - 7.0 * x_);

  vec4 x = x_ * ns.x + ns.yyyy;
  vec4 y = y_ * ns.x + ns.yyyy;
  vec4 h = 1.0 - abs(x) - abs(y);

  vec4 b0 = vec4(x.xy, y.xy);
  vec4 b1 = vec4(x.zw, y.zw);

  vec4 s0 = floor(b0) * 2.0 + 1.0;
  vec4 s1 = floor(b1) * 2.0 + 1.0;
  vec4 sh = -step(h, vec4(0.0));

  vec4 a0 = b0.xzyw + s0.xzyw * sh.xxyy;
  vec4 a1 = b1.xzyw + s1.xzyw * sh.zzww;

  vec3 p0 = vec3(a0.xy, h.x);
  vec3 p1 = vec3(a0.zw, h.y);
  vec3 p2 = vec3(a1.xy, h.z);
  vec3 p3 = vec3(a1.zw, h.w);

  vec4 norm = taylorInvSqrt(vec4(dot(p0, p0), dot(p1, p1), dot(p2, p2), dot(p3, p3)));
  p0 *= norm.x;
  p1 *= norm.y;
  p2 *= norm.z;
  p3 *= norm.w;

  vec4 m = max(0.6 - vec4(dot(x0, x0), dot(x1, x1), dot(x2, x2), dot(x3, x3)), 0.0);
  m = m * m;
  return 42.0 * dot(m * m, vec4(dot(p0, x0), dot(p1, x1), dot(p2, x2), dot(p3, x3)));
}

// True divergence-free 3D Curl Noise via finite differences on a 3-channel vector potential
vec3 curlNoise(vec3 p) {
  const float e = 0.095;
  vec3 dx = vec3(e, 0.0, 0.0);
  vec3 dy = vec3(0.0, e, 0.0);
  vec3 dz = vec3(0.0, 0.0, e);

  const vec3 oY = vec3(31.416, -47.853, 12.679);
  const vec3 oZ = vec3(-19.231, 63.112, -28.445);

  float p_y0 = snoise(p + oZ - dy);
  float p_y1 = snoise(p + oZ + dy);
  float p_z0 = snoise(p + oY - dz);
  float p_z1 = snoise(p + oY + dz);

  float q_z0 = snoise(p - dz);
  float q_z1 = snoise(p + dz);
  float q_x0 = snoise(p + oZ - dx);
  float q_x1 = snoise(p + oZ + dx);

  float r_x0 = snoise(p + oY - dx);
  float r_x1 = snoise(p + oY + dx);
  float r_y0 = snoise(p - dy);
  float r_y1 = snoise(p + dy);

  float cx = (p_y1 - p_y0) - (p_z1 - p_z0);
  float cy = (q_z1 - q_z0) - (q_x1 - q_x0);
  float cz = (r_x1 - r_x0) - (r_y1 - r_y0);

  return vec3(cx, cy, cz) / (2.0 * e);
}

void main() {
  vec3 u = aUnitPos;
  float theta = aMeta.x;
  float phi = aMeta.y;
  float isHalo = aMeta.z;

  float disp = 0.0;
  float rippleGlow = 0.0;
  vec3 curlVec = vec3(0.0);
  vec3 pos = vec3(0.0);

  if (isHalo > 0.5) {
    // Slow orbital stardust current tilted gently around the sphere
    float orbitAngle = uTime * (0.14 + theta * 0.06) + uFlowEnergy * 0.4;
    float co = cos(orbitAngle);
    float so = sin(orbitAngle);
    vec3 orb = vec3(u.x * co - u.z * so, u.y, u.x * so + u.z * co);
    // Tilt ring diagonally for sculptural depth
    float tilt = 0.42;
    float ct = cos(tilt);
    float st = sin(tilt);
    vec3 tilted = vec3(orb.x, orb.y * ct - orb.z * st, orb.y * st + orb.z * ct);
    curlVec = curlNoise(tilted * 1.15 + vec3(uTime * 0.14, -uTime * 0.11, 0.0));
    pos = tilted + curlVec * (0.045 + uFlowEnergy * 0.11);
  } else {
    // Sculptural multi-lobe harmonic shell matching the 3rd reference image
    float w1 = sin(u.x * 3.1 + u.y * 2.2 + uTime * 0.95);
    float w2 = cos(u.y * 3.6 - u.z * 2.8 - uTime * 0.8);
    float w3 = sin(u.z * 4.2 + u.x * 2.6 + uTime * 1.2) * 0.55;
    float w4 = cos(theta * 3.0 + phi * 2.0 - uTime * 0.65) * 0.42;
    disp = (w1 + w2 + w3 + w4) * 0.27 * uWaveAmp;

    // True 3D curl-noise fluid advection currents
    vec3 flowSample = u * 1.45 + vec3(uTime * 0.19, -uTime * 0.15, uTime * 0.13);
    curlVec = curlNoise(flowSample);
    float curlStrength = 0.022 + uFlowEnergy * 0.058;

    // 3D spherical ripple shockwaves from clicks / typing / document uploads
    for (int i = 0; i < ${MAX_RIPPLES}; i++) {
      float age = uRipples[i].w;
      if (age >= 0.0 && age < 3.4) {
        float d = clamp(dot(u, uRipples[i].xyz), -1.0, 1.0);
        float ang = acos(d);
        float waveFront = age * 1.85;
        float delta = ang - waveFront;
        float env = exp(-delta * delta * 4.4) * exp(-age * 0.95);
        float str = uRippleStr[i];
        disp += sin(delta * 6.2) * env * 0.13 * str;
        rippleGlow += env * str;
      }
    }

    pos = u * (1.0 + disp) + curlVec * curlStrength;
  }

  // Rotate around Y then X
  float cy = cos(uRotY);
  float sy = sin(uRotY);
  float cx = cos(uRotX);
  float sx = sin(uRotX);

  vec3 r1 = vec3(pos.x * cy - pos.z * sy, pos.y, pos.x * sy + pos.z * cy);
  vec3 rotPos = vec3(r1.x, r1.y * cx - r1.z * sx, r1.y * sx + r1.z * cx);

  // Gentle, silky live-touch cushion + soft decaying wake when user touches/brushes the orb
  float wakeHeat = 0.0;
  if (uAmbient < 0.5) {
    vec3 wakeDisp = vec3(0.0);

    // Continuous gentle displacement under resting or moving finger/cursor
    if (uTouch.z > 0.005) {
      vec2 tDiff = rotPos.xy - uTouch.xy;
      float tDist = length(tDiff);
      float tRadius = 0.78;
      if (tDist < tRadius) {
        float tf = 1.0 - tDist / tRadius;
        float smoothF = tf * tf * (3.0 - 2.0 * tf) * uTouch.z;
        vec2 tDir = tDiff / (tDist + 0.08);
        vec2 tTang = vec2(-tDir.y, tDir.x);
        float pressGain = 1.0 + uTouch.w * 0.55;
        vec3 gentleCurl = curlNoise(rotPos * 1.7 + vec3(uTime * 0.42, -uTime * 0.36, 0.0));

        // Dots softly part, breathe outward, and drift gently along calm silk currents
        wakeDisp.xy += (tDir * 0.11 + tTang * 0.065) * smoothF * pressGain;
        wakeDisp += gentleCurl * (0.055 * smoothF * pressGain);
        wakeDisp.z += 0.085 * smoothF * pressGain * (rotPos.z >= 0.0 ? 1.0 : -0.35);
        wakeHeat += smoothF * (0.42 + uTouch.w * 0.25);
      }
    }

    for (int i = 0; i < ${MAX_TRAIL}; i++) {
      vec4 tp = uTrailPos[i];
      float age = tp.z;
      if (age >= 0.0 && age < 1.55) {
        float life = exp(-age * 2.15);
        vec2 diff = rotPos.xy - tp.xy;
        float dist = length(diff);
        float radius = 0.64;
        if (dist < radius) {
          float f = 1.0 - dist / radius;
          float falloff = f * f * life * tp.w;
          vec2 dir = diff / (dist + 0.05);
          vec2 tang = vec2(-dir.y, dir.x);
          vec2 vel = uTrailVel[i];
          float speed = length(vel);

          // Soft laminar drift along touch stroke + gentle micro-curl
          vec3 localCurl = curlNoise(rotPos * 1.9 + vec3(uTime * 0.52, -uTime * 0.44, 0.0));
          wakeDisp.xy += (vel * 0.44 + tang * (0.075 + speed * 0.16) + dir * 0.03) * falloff;
          wakeDisp += localCurl * (0.055 * falloff);
          wakeDisp.z += (0.07 + speed * 0.11) * falloff * (rotPos.z >= 0.0 ? 1.0 : -0.3);

          wakeHeat += falloff * (0.38 + speed * 0.65);
        }
      }
    }
    rotPos += wakeDisp;
  }

  // Generous perspective framing so outer ripples & bloom never clip the canvas edge
  float camDist = 3.75;
  float persp = camDist / (camDist - rotPos.z);
  vec2 screenXY = rotPos.xy * persp * 0.44;

  float depthNorm = clamp((rotPos.z / 1.35 + 1.0) * 0.5, 0.0, 1.0);
  float crestBoost = clamp((disp / max(0.05, uWaveAmp) + 0.48) * 0.84, 0.0, 1.0);
  float curlCrest = clamp(length(curlVec) * 0.36, 0.0, 0.36);
  float rimHighlight = clamp((length(rotPos.xy) - 0.66) * 1.45, 0.0, 1.0) * 0.24;
  float hotEnergy = clamp(wakeHeat * 0.78 + rippleGlow * 0.75 + curlCrest * uFlowEnergy * 0.7, 0.0, 1.1);

  float colorT = clamp(
    isHalo > 0.5
      ? (0.58 + depthNorm * 0.36 + hotEnergy * 0.25)
      : (depthNorm * 0.48 + crestBoost * 0.38 + rimHighlight + hotEnergy * 0.42),
    0.0,
    1.0
  );

  // Selective optical bloom strictly on the hottest sculptural crests & active wakes
  float bloomVal =
    smoothstep(0.72, 0.99, colorT) * smoothstep(0.32, 0.95, depthNorm) +
    clamp(hotEnergy * 0.52, 0.0, 0.72);
  bloomVal = clamp(bloomVal, 0.0, 1.15);

  // Pass routing: 0 = back hemisphere, 1 = front hemisphere, 2 = additive bloom on hot crests
  bool skip = false;
  if (uPass < 0.5 && rotPos.z >= 0.0) skip = true;
  if (uPass > 0.5 && uPass < 1.5 && rotPos.z < 0.0) skip = true;
  if (uPass > 1.5 && (bloomVal < 0.22 || rotPos.z < -0.15)) skip = true;

  if (skip) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    gl_PointSize = 0.0;
    vColorT = 0.0;
    vAlpha = 0.0;
    vBloom = 0.0;
    vSoftness = 0.0;
    return;
  }

  gl_Position = vec4(screenXY, -rotPos.z * 0.25, 1.0);

  // Fine pinprick dot scale so dark negative space breathes cleanly between every dot
  float baseSize = isHalo > 0.5
    ? (0.85 + depthNorm * 1.1 + hotEnergy * 0.45) * uPointScale
    : (1.15 + depthNorm * 1.65 + crestBoost * 0.5 + hotEnergy * 0.65) * uPointScale;
  // Smooth back-rim fade into the obsidian canvas so there is zero floating-ball edge
  float depthFade = smoothstep(0.06, 0.92, depthNorm);
  float baseAlpha = isHalo > 0.5
    ? (0.12 + depthNorm * 0.42 + hotEnergy * 0.25)
    : depthFade * (0.18 + pow(depthNorm, 1.35) * 0.76 + crestBoost * 0.16 + hotEnergy * 0.22);
  if (uAmbient > 0.5) {
    baseAlpha *= 0.26;
  }

  if (uPass > 1.5) {
    // Whisper-soft optical neon aura on hot ridges (prevents whiteout while preserving crisp dots)
    gl_PointSize = baseSize * (2.6 + bloomVal * 1.5);
    vAlpha = clamp(bloomVal * (uAmbient > 0.5 ? 0.022 : 0.062), 0.0, 0.095);
    vBloom = 1.0;
    vSoftness = 1.0;
  } else {
    gl_PointSize = baseSize;
    vAlpha = clamp(baseAlpha, 0.0, 0.95);
    vBloom = clamp(bloomVal, 0.0, 1.0);
    // Back-hemisphere dots get gentler depth-of-field blur; front crests stay crisp
    vSoftness = mix(0.68, 0.26, depthNorm);
  }

  vColorT = colorT;
}
`;

const FRAGMENT_SHADER_SRC = `#version 300 es
precision highp float;
precision highp int;

in float vColorT;
in float vAlpha;
in float vBloom;
in float vSoftness;

uniform float uPass;

out vec4 fragColor;

// 5-stop neon-violet / orchid / luminous-pink palette matching reference bars
vec3 samplePalette(float t) {
  const vec3 c0 = vec3(0.051, 0.020, 0.141); // #0D0524 deep obsidian-violet
  const vec3 c1 = vec3(0.169, 0.059, 0.420); // #2B0F6B rich royal violet
  const vec3 c2 = vec3(0.369, 0.137, 0.922); // #5E23EB electric indigo
  const vec3 c3 = vec3(0.784, 0.294, 1.000); // #C84BFF radiant orchid
  const vec3 c4 = vec3(1.000, 0.608, 1.000); // #FF9BFF incandescent pink-lilac

  float s = clamp(t, 0.0, 1.0) * 4.0;
  if (s < 1.0) return mix(c0, c1, s);
  if (s < 2.0) return mix(c1, c2, s - 1.0);
  if (s < 3.0) return mix(c2, c3, s - 2.0);
  return mix(c3, c4, s - 3.0);
}

void main() {
  vec2 p = gl_PointCoord * 2.0 - 1.0;
  float r2 = dot(p, p);
  if (r2 > 1.0) discard;

  vec3 col = samplePalette(vColorT);

  if (uPass > 1.5) {
    // Additive incandescent neon bloom Gaussian halo
    float glow = exp(-r2 * 6.8) * (1.0 - r2);
    vec3 hotCol = mix(col, vec3(1.0, 0.76, 1.0), 0.38);
    float a = glow * vAlpha;
    fragColor = vec4(hotCol * a, a * 0.3);
    return;
  }

  float r = sqrt(r2);
  float edge = 1.0 - smoothstep(1.0 - vSoftness, 1.0, r);

  // Delicate incandescent white-pink sheen on the very brightest front crests
  float coreSpark = exp(-r2 * 5.0) * smoothstep(0.76, 1.0, vColorT) * 0.35;
  vec3 finalCol = mix(col, vec3(1.0, 0.88, 1.0), coreSpark);

  float alpha = edge * vAlpha;
  // Premultiplied alpha output for artifact-free compositing
  fragColor = vec4(finalCol * alpha, alpha);
}
`;

function compileShader(
  gl: WebGL2RenderingContext,
  type: number,
  source: string
): WebGLShader | null {
  const shader = gl.createShader(type);
  if (!shader) return null;
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    console.error('LunaOrb shader compile error:', gl.getShaderInfoLog(shader));
    gl.deleteShader(shader);
    return null;
  }
  return shader;
}

function createProgram(
  gl: WebGL2RenderingContext,
  vsSrc: string,
  fsSrc: string
): WebGLProgram | null {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
  if (!vs || !fs) return null;
  const prog = gl.createProgram();
  if (!prog) return null;
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    console.error('LunaOrb program link error:', gl.getProgramInfoLog(prog));
    gl.deleteProgram(prog);
    return null;
  }
  return prog;
}

export default function LunaOrb({
  state = 'idle',
  size = 330,
  ambient = false,
  interactionPulse = 0,
  className = '',
}: LunaOrbProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const stateRef = useRef<OrbState>(state);
  const [isDragging, setIsDragging] = useState(false);

  const interactionRef = useRef({
    hovering: false,
    dragging: false,
    prevNormX: 0,
    prevNormY: 0,
    targetTouchX: 0,
    targetTouchY: 0,
    smoothTouchX: 0,
    smoothTouchY: 0,
    touchWeight: 0,
    touchPress: 0,
    flowEnergy: 0,
    rotOffsetY: 0,
    rotOffsetX: 0,
    spinVelY: 0,
    spinVelX: 0,
    parallaxX: 0,
    parallaxY: 0,
    targetParallaxX: 0,
    targetParallaxY: 0,
    ripples: [] as RippleWave[],
    trails: [] as TrailStamp[],
    lastStampAt: 0,
    time: 1.2,
  });

  useEffect(() => {
    stateRef.current = state;
  }, [state]);

  // Trigger a flowing 3D ripple & curl-current surge when typing or uploading
  useEffect(() => {
    if (interactionPulse <= 0) return;
    const inter = interactionRef.current;
    inter.flowEnergy = Math.min(1, inter.flowEnergy + 0.4);
    const angle = interactionPulse * 1.73;
    inter.ripples.push({
      nx: Math.cos(angle) * 0.68,
      ny: Math.sin(angle * 0.85) * 0.52,
      nz: 0.62,
      bornAt: inter.time,
      strength: 0.62,
    });
    if (inter.ripples.length > MAX_RIPPLES) inter.ripples.shift();
  }, [interactionPulse]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(size * dpr);
    canvas.height = Math.round(size * dpr);

    const gl = canvas.getContext('webgl2', {
      alpha: true,
      antialias: true,
      premultipliedAlpha: true,
      powerPreference: 'high-performance',
    });

    const handleMouseMove = (e: MouseEvent) => {
      const nx = (e.clientX / window.innerWidth - 0.5) * 2;
      const ny = (e.clientY / window.innerHeight - 0.5) * 2;
      interactionRef.current.targetParallaxX = nx * 0.28;
      interactionRef.current.targetParallaxY = -ny * 0.22;
    };

    if (!ambient && !reducedMotion) {
      window.addEventListener('mousemove', handleMouseMove, { passive: true });
    }

    if (!gl) {
      // Minimal graceful fallback if WebGL2 is unavailable
      const ctx = canvas.getContext('2d');
      if (ctx) {
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        const grad = ctx.createRadialGradient(
          size / 2,
          size / 2,
          size * 0.05,
          size / 2,
          size / 2,
          size * 0.42
        );
        grad.addColorStop(0, 'rgba(255, 155, 255, 0.8)');
        grad.addColorStop(0.5, 'rgba(200, 75, 255, 0.45)');
        grad.addColorStop(1, 'rgba(94, 35, 235, 0)');
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(size / 2, size / 2, size * 0.42, 0, Math.PI * 2);
        ctx.fill();
      }
      return () => {
        window.removeEventListener('mousemove', handleMouseMove);
      };
    }

    const program = createProgram(gl, VERTEX_SHADER_SRC, FRAGMENT_SHADER_SRC);
    if (!program) {
      console.warn('LunaOrb: WebGL2 program failed to initialize.');
      return () => {
        window.removeEventListener('mousemove', handleMouseMove);
      };
    }

    const vao = gl.createVertexArray();
    const vbo = gl.createBuffer();
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, SPHERE_MESH.data, gl.STATIC_DRAW);

    const stride = 6 * Float32Array.BYTES_PER_ELEMENT;
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, stride, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(
      1,
      3,
      gl.FLOAT,
      false,
      stride,
      3 * Float32Array.BYTES_PER_ELEMENT
    );
    gl.bindVertexArray(null);

    // Cache uniform locations
    const loc = {
      uTime: gl.getUniformLocation(program, 'uTime'),
      uRotY: gl.getUniformLocation(program, 'uRotY'),
      uRotX: gl.getUniformLocation(program, 'uRotX'),
      uWaveAmp: gl.getUniformLocation(program, 'uWaveAmp'),
      uFlowEnergy: gl.getUniformLocation(program, 'uFlowEnergy'),
      uPointScale: gl.getUniformLocation(program, 'uPointScale'),
      uAmbient: gl.getUniformLocation(program, 'uAmbient'),
      uPass: gl.getUniformLocation(program, 'uPass'),
      uTouch: gl.getUniformLocation(program, 'uTouch'),
      uRipples: gl.getUniformLocation(program, 'uRipples'),
      uRippleStr: gl.getUniformLocation(program, 'uRippleStr'),
      uTrailPos: gl.getUniformLocation(program, 'uTrailPos'),
      uTrailVel: gl.getUniformLocation(program, 'uTrailVel'),
    };

    // Reusable typed uniform arrays (zero per-frame allocations)
    const rippleVec = new Float32Array(MAX_RIPPLES * 4);
    const rippleStr = new Float32Array(MAX_RIPPLES);
    const trailPosVec = new Float32Array(MAX_TRAIL * 4);
    const trailVelVec = new Float32Array(MAX_TRAIL * 2);

    let rafId = 0;
    let lastTs = performance.now();
    let contextLost = false;

    const handleContextLost = (e: Event) => {
      e.preventDefault();
      contextLost = true;
    };
    canvas.addEventListener('webglcontextlost', handleContextLost);

    const renderFrame = (ts: number) => {
      if (contextLost) return;

      const dt = Math.min(0.05, (ts - lastTs) / 1000);
      lastTs = ts;

      const inter = interactionRef.current;
      const currentState = stateRef.current;

      const baseSpeed =
        currentState === 'thinking'
          ? 1.5
          : currentState === 'indexing'
            ? 1.2
            : 0.48;

      const targetEnergy = inter.dragging
        ? 0.72
        : inter.hovering
          ? 0.42
          : currentState !== 'idle'
            ? 0.55
            : 0.0;

      inter.flowEnergy +=
        (targetEnergy - inter.flowEnergy) *
        (inter.hovering || inter.dragging ? 0.075 : 0.032);

      // Smoothly ease live touch position & presence so dots glide gently with zero snap
      const targetWeight = inter.hovering || inter.dragging ? 1.0 : 0.0;
      const targetPress = inter.dragging ? 1.0 : 0.0;
      inter.touchWeight += (targetWeight - inter.touchWeight) * (targetWeight > 0.5 ? 0.1 : 0.045);
      inter.touchPress += (targetPress - inter.touchPress) * (targetPress > 0.5 ? 0.12 : 0.05);
      inter.smoothTouchX += (inter.targetTouchX - inter.smoothTouchX) * 0.14;
      inter.smoothTouchY += (inter.targetTouchY - inter.smoothTouchY) * 0.14;

      const speed = baseSpeed + inter.flowEnergy * 0.36;
      if (!reducedMotion) {
        inter.time += dt * speed;
      }
      const time = inter.time;

      // Smooth inertial spin & pointer parallax
      inter.rotOffsetY += inter.spinVelY;
      inter.rotOffsetX += inter.spinVelX;
      inter.spinVelY *= 0.945;
      inter.spinVelX *= 0.945;
      inter.parallaxX += (inter.targetParallaxX - inter.parallaxX) * 0.055;
      inter.parallaxY += (inter.targetParallaxY - inter.parallaxY) * 0.055;

      // Prune expired ripples & cursor trail stamps
      if (inter.ripples.length > 0) {
        inter.ripples = inter.ripples.filter((r) => time - r.bornAt < 3.4);
      }
      if (inter.trails.length > 0) {
        inter.trails = inter.trails.filter((t) => time - t.bornAt < 1.55);
      }

      // Pack ripple uniforms
      for (let i = 0; i < MAX_RIPPLES; i++) {
        const rp = inter.ripples[i];
        if (rp) {
          rippleVec[i * 4] = rp.nx;
          rippleVec[i * 4 + 1] = rp.ny;
          rippleVec[i * 4 + 2] = rp.nz;
          rippleVec[i * 4 + 3] = time - rp.bornAt;
          rippleStr[i] = rp.strength;
        } else {
          rippleVec[i * 4 + 3] = -1.0;
          rippleStr[i] = 0.0;
        }
      }

      // Pack pointer wake trail uniforms
      for (let i = 0; i < MAX_TRAIL; i++) {
        const tr = inter.trails[i];
        if (tr) {
          trailPosVec[i * 4] = tr.x;
          trailPosVec[i * 4 + 1] = tr.y;
          trailPosVec[i * 4 + 2] = time - tr.bornAt;
          trailPosVec[i * 4 + 3] = tr.boost;
          trailVelVec[i * 2] = tr.vx;
          trailVelVec[i * 2 + 1] = tr.vy;
        } else {
          trailPosVec[i * 4 + 2] = -1.0;
          trailPosVec[i * 4 + 3] = 0.0;
          trailVelVec[i * 2] = 0.0;
          trailVelVec[i * 2 + 1] = 0.0;
        }
      }

      const rotY = time * 0.32 + inter.parallaxX + inter.rotOffsetY;
      const rotX = 0.24 + Math.sin(time * 0.25) * 0.14 + inter.parallaxY + inter.rotOffsetX;
      const waveAmp =
        (currentState === 'thinking'
          ? 0.25
          : currentState === 'indexing'
            ? 0.22
            : 0.19) +
        inter.flowEnergy * 0.075;

      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);

      gl.useProgram(program);
      gl.bindVertexArray(vao);

      gl.uniform1f(loc.uTime, time);
      gl.uniform1f(loc.uRotY, rotY);
      gl.uniform1f(loc.uRotX, rotX);
      gl.uniform1f(loc.uWaveAmp, waveAmp);
      gl.uniform1f(loc.uFlowEnergy, inter.flowEnergy);
      gl.uniform1f(loc.uPointScale, (size / 420) * dpr);
      gl.uniform1f(loc.uAmbient, ambient ? 1.0 : 0.0);
      gl.uniform4f(
        loc.uTouch,
        inter.smoothTouchX,
        inter.smoothTouchY,
        inter.touchWeight,
        inter.touchPress
      );
      gl.uniform4fv(loc.uRipples, rippleVec);
      gl.uniform1fv(loc.uRippleStr, rippleStr);
      gl.uniform4fv(loc.uTrailPos, trailPosVec);
      gl.uniform2fv(loc.uTrailVel, trailVelVec);

      gl.enable(gl.BLEND);
      gl.disable(gl.DEPTH_TEST);

      // Pass 0: Back hemisphere (volumetric depth-softened deep violet shell)
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.uniform1f(loc.uPass, 0.0);
      gl.drawArrays(gl.POINTS, 0, SPHERE_MESH.count);

      // Pass 1: Front hemisphere (crisp sculpted dotted ribbons)
      gl.uniform1f(loc.uPass, 1.0);
      gl.drawArrays(gl.POINTS, 0, SPHERE_MESH.count);

      // Pass 2: Incandescent additive neon bloom on hot crests & heated cursor trails
      gl.blendFunc(gl.ONE, gl.ONE);
      gl.uniform1f(loc.uPass, 2.0);
      gl.drawArrays(gl.POINTS, 0, SPHERE_MESH.count);

      gl.bindVertexArray(null);

      if (!reducedMotion) {
        rafId = requestAnimationFrame(renderFrame);
      }
    };

    // Paint immediately on mount so the first frame never waits on rAF scheduling
    renderFrame(performance.now());

    return () => {
      cancelAnimationFrame(rafId);
      window.removeEventListener('mousemove', handleMouseMove);
      canvas.removeEventListener('webglcontextlost', handleContextLost);
      gl.deleteBuffer(vbo);
      gl.deleteVertexArray(vao);
      gl.deleteProgram(program);
    };
  }, [size, ambient]);

  const pushPointerTrail = (e: React.PointerEvent<HTMLDivElement>, isInitial = false) => {
    const rect = e.currentTarget.getBoundingClientRect();
    // Convert pointer accurately to projected orb space matching 0.44 scale
    const normX = ((e.clientX - rect.left) / rect.width - 0.5) * 3.6;
    const normY = -(((e.clientY - rect.top) / rect.height - 0.5) * 3.6);

    const inter = interactionRef.current;
    const dx = isInitial ? 0 : normX - inter.prevNormX;
    const dy = isInitial ? 0 : normY - inter.prevNormY;
    inter.prevNormX = normX;
    inter.prevNormY = normY;
    inter.targetTouchX = normX;
    inter.targetTouchY = normY;
    if (isInitial) {
      inter.smoothTouchX = normX;
      inter.smoothTouchY = normY;
    }

    if (inter.dragging && !isInitial) {
      inter.spinVelY = Math.max(-0.075, Math.min(0.075, dx * 0.24));
      inter.spinVelX = Math.max(-0.075, Math.min(0.075, -dy * 0.24));
    }

    const now = performance.now();
    if (isInitial || now - inter.lastStampAt > 18) {
      inter.lastStampAt = now;
      inter.trails.push({
        x: normX,
        y: normY,
        vx: Math.max(-0.38, Math.min(0.38, dx * 1.25)),
        vy: Math.max(-0.38, Math.min(0.38, dy * 1.25)),
        bornAt: inter.time,
        boost: inter.dragging ? 1.15 : 0.8,
      });
      if (inter.trails.length > MAX_TRAIL) {
        inter.trails.shift();
      }
    }
  };

  const handlePointerEnter = (e: React.PointerEvent<HTMLDivElement>) => {
    if (ambient) return;
    interactionRef.current.hovering = true;
    pushPointerTrail(e, true);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (ambient) return;
    interactionRef.current.hovering = true;
    pushPointerTrail(e, false);
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (ambient) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    const inter = interactionRef.current;
    inter.dragging = true;
    inter.hovering = true;
    setIsDragging(true);
    pushPointerTrail(e, true);

    const rect = e.currentTarget.getBoundingClientRect();
    const nx = Math.max(-1, Math.min(1, ((e.clientX - rect.left) / rect.width - 0.5) * 3.4));
    const ny = Math.max(-1, Math.min(1, -(((e.clientY - rect.top) / rect.height - 0.5) * 3.4)));
    const nz = Math.sqrt(Math.max(0.08, 1 - Math.min(0.92, nx * nx + ny * ny)));
    inter.ripples.push({
      nx,
      ny,
      nz,
      bornAt: inter.time,
      strength: 0.58,
    });
    if (inter.ripples.length > MAX_RIPPLES) inter.ripples.shift();
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (ambient) return;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
    interactionRef.current.dragging = false;
    setIsDragging(false);
  };

  const handlePointerLeave = () => {
    if (ambient) return;
    interactionRef.current.hovering = false;
    interactionRef.current.dragging = false;
    setIsDragging(false);
  };

  return (
    <div
      onPointerEnter={handlePointerEnter}
      onPointerMove={handlePointerMove}
      onPointerDown={handlePointerDown}
      onPointerUp={handlePointerUp}
      onPointerCancel={handlePointerLeave}
      onPointerLeave={handlePointerLeave}
      role={ambient ? undefined : 'img'}
      aria-label={
        ambient
          ? undefined
          : 'Interactive WebGL2 3D curl-noise particle orb with neon bloom — sweep, click, or drag to flow'
      }
      aria-hidden={ambient ? true : undefined}
      className={`relative flex items-center justify-center select-none touch-none ${
        ambient
          ? 'pointer-events-none'
          : isDragging
            ? 'cursor-grabbing'
            : 'cursor-pointer'
      } ${className}`}
      style={{
        width: size,
        height: size,
        maskImage: 'radial-gradient(circle, black 62%, transparent 95%)',
        WebkitMaskImage: 'radial-gradient(circle, black 62%, transparent 95%)',
      }}
    >
      <canvas
        ref={canvasRef}
        style={{ width: size, height: size }}
        className="block pointer-events-none"
      />
    </div>
  );
}
