import type { Curve, Point } from "./curves";
import { PALETTES, type Look } from "@/theme/palettes";

export const SCENE_TOP = 2.35;
export const STROKE_AREA = 46;
const GROUND = 0.94;
const PRIME = 7919;
const FEWEST_STEPS = 2;

export function random(from: number): () => number {
  let seed = from;
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const cell = (x: number, y: number) => { const n = Math.sin(x * 127.1 + y * 311.7) * 43758.5453; return n - Math.floor(n); };
export function noise(x: number, y: number): number {
  const [i, j] = [Math.floor(x), Math.floor(y)];
  const [u, v] = [x - i, y - j];
  const [s, t] = [u * u * (3 - 2 * u), v * v * (3 - 2 * v)];
  return (cell(i, j) * (1 - s) + cell(i + 1, j) * s) * (1 - t) + (cell(i, j + 1) * (1 - s) + cell(i + 1, j + 1) * s) * t;
}
export const cloud = (x: number, y: number) => noise(x, y) * 0.6 + noise(x * 2.1, y * 2.1) * 0.28 + noise(x * 4.3, y * 4.3) * 0.12;

/** The height of a line at each pixel. Past its last point the line stays level. */
function heights(line: Point[], total: number, width: number, height: number, top: number): (x: number) => number {
  const found = new Float32Array(Math.ceil(width) + 1);
  let next = 0;
  for (let x = 0; x < found.length; x += 1) {
    const step = 1 + (x / width) * (total - 1);
    while (next < line.length - 1 && line[next]![0] < step) next += 1;
    const [b, a] = [line[next]!, line[Math.max(0, next - 1)]!];
    const share = b[0] > a[0] ? Math.min(1, Math.max(0, (step - a[0]) / (b[0] - a[0]))) : 1;
    found[x] = height * GROUND * (1 - (a[1] + share * (b[1] - a[1])) / top);
  }
  return (x) => found[Math.min(found.length - 1, Math.max(0, Math.round(x)))]!;
}

export const canPaint = (curve: Curve, total: number) => curve.studied.length >= FEWEST_STEPS && total >= FEWEST_STEPS;

type Scene = { curve: Curve; total: number; seed: number; sun: number | null; width: number; height: number; look: Look; scale: number; ratio: number };

/** A landscape made of one training. The front hill is the error on studied examples, the far hill is the error on unseen ones,
    and the sun stands over the step that is kept. Each stroke has its own seed, so a longer training keeps the strokes already there. */
export function paint({ curve, total, seed, sun, width, height, look, scale, ratio }: Scene): HTMLCanvasElement {
  const ink = PALETTES[look];
  const canvas = document.createElement("canvas");
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  const c = canvas.getContext("2d")!;
  c.scale(ratio, ratio);
  c.lineCap = "round";
  const top = Math.max(SCENE_TOP, ...curve.studied.map(([, loss]) => loss * 1.02));
  const near = heights(curve.studied, total, width, height, top);
  const far = heights(curve.checks.length > 0 ? curve.checks : curve.studied, total, width, height, top);
  const horizon = (x: number) => Math.min(near(x), far(x));
  const slope = (line: (x: number) => number, x: number) => Math.atan2(line(x + 6) - line(x - 6), 12);
  let rand = random(seed * PRIME);
  const from = (list: string[]) => list[Math.floor(rand() * list.length)]!;

  const stroke = (x: number, y: number, angle: number, length: number, thick: number, colour: string) => {
    const [dx, dy, nx, ny] = [(Math.cos(angle) * length) / 2, (Math.sin(angle) * length) / 2, -Math.sin(angle), Math.cos(angle)];
    const line = (off: number, wide: number, style: string, alpha: number) => {
      c.globalAlpha = alpha;
      c.strokeStyle = style;
      c.lineWidth = wide;
      c.beginPath();
      c.moveTo(x - dx + nx * off, y - dy + ny * off);
      c.quadraticCurveTo(x + nx * (off + thick * 0.35), y + ny * (off + thick * 0.35), x + dx + nx * off, y + dy + ny * off);
      c.stroke();
    };
    line(thick * 0.42, thick * 0.35, ink.shade, 0.13);
    line(0, thick, colour, 0.94);
    line(-thick * 0.3, thick * 0.16, ink.shine, 0.1 + rand() * 0.22);
    if (rand() > 0.5) line(thick * 0.12, thick * 0.12, ink.crack, 0.14);
  };
  const cover = (layer: number, above: (x: number) => number, below: (x: number) => number, draw: (x: number, y: number, deep: number) => void, density = 1) => {
    const strokes = (width * height * density) / (STROKE_AREA * scale * scale);
    for (let index = 0; index < strokes; index += 1) {
      rand = random((seed * PRIME + layer * 1_000_003 + index * 2_654_435) | 0);
      const [x, y] = [rand() * width, rand() * height];
      const [a, b] = [above(x), below(x)];
      if (y >= a && y <= b) draw(x, y, (y - a) / Math.max(1, b - a));
    }
    rand = random(seed * PRIME + layer);
  };
  const hill = (line: (x: number) => number, colour: string) => {
    c.globalAlpha = 1;
    c.fillStyle = colour;
    c.beginPath();
    c.moveTo(0, height);
    for (let x = 0; x <= width; x += 2) c.lineTo(x, line(x));
    c.lineTo(width, height);
    c.fill();
  };

  c.fillStyle = ink.sky[2]!;
  c.fillRect(0, 0, width, height);
  cover(1, () => 0, (x) => horizon(x) + 10, (x, y) => {
    const light = cloud(x / (190 * scale), y / (80 * scale)) + (y / height - 0.38) * 0.42;
    const tone = Math.max(0, Math.min(5, Math.floor((light - 0.22) * 9.5 + (rand() - 0.5) * 1.5)));
    stroke(x, y, (noise(x / 210, y / 120) - 0.5) * 1.1 - 0.12, (12 + rand() * 18) * scale, (4 + rand() * 4) * scale, ink.sky[tone]!);
  });
  if (sun !== null) {
    const r = Math.max(3.5, height * 0.05);
    const x = Math.min(width - r * 2, Math.max(r * 2, ((sun - 1) / (total - 1)) * width));
    const y = far(x) - r * 2.1;
    for (let ring = 4; ring > 0; ring -= 1)
      for (let index = 0; index < 26 * ring; index += 1) {
        const [a, d] = [rand() * 6.283, r * (1 + ring * 0.42 * rand())];
        stroke(x + Math.cos(a) * d, y + Math.sin(a) * d, a + 1.57, 11 * scale, 3.4 * scale, ring < 3 ? ink.sun[1]! : ink.sky[5]!);
      }
    c.globalAlpha = 1;
    c.fillStyle = ink.sun[0]!;
    c.beginPath();
    c.arc(x, y, r, 0, 7);
    c.fill();
    for (let index = 0; index < 40; index += 1) {
      const [a, d] = [rand() * 6.283, Math.sqrt(rand()) * r * 0.85];
      stroke(x + Math.cos(a) * d, y + Math.sin(a) * d, 0.3, 8 * scale, 3 * scale, ink.sun[index % 5 ? 0 : 1]!);
    }
  }
  hill(far, ink.far[0]!);
  cover(2, (x) => far(x) + 3 * scale, (x) => Math.min(height, near(x) + 8), (x, y, deep) =>
    stroke(x, y, slope(far, x) + (rand() - 0.5) * 0.5, (10 + rand() * 14) * scale, (3 + rand() * 3.5) * scale, deep < 0.12 && rand() > 0.4 ? ink.sky[5]! : from(ink.far)), 1.2);
  hill(near, ink.near[0]!);
  cover(3, (x) => near(x) + 3 * scale, () => height, (x, y) => {
    const deep = (y - near(x)) / (90 * scale);
    const lit = cloud(x / (110 * scale) + 40, y / (46 * scale)) > 0.56 && rand() > 0.3;
    const colour = deep < 0.07 && rand() > 0.35 ? from(ink.light) : lit ? (rand() > 0.72 ? from(ink.light) : ink.near[4]!) : ink.near[Math.floor(rand() * 4)]!;
    stroke(x, y, slope(near, x) * Math.max(0, 1 - deep * 0.35) + (rand() - 0.5) * 0.6, (9 + rand() * 15) * scale, (3 + rand() * 4) * scale, colour);
  }, 1.3);
  c.globalAlpha = 1;
  return canvas;
}

/** Shows the painting up to a share of its width. The edge is cut like the ends of brush strokes, always the same for one run. */
export function reveal(target: HTMLCanvasElement, full: HTMLCanvasElement, part: number, seed: number, ratio: number) {
  const [width, height] = [full.width / ratio, full.height / ratio];
  const rand = random(seed);
  target.width = full.width;
  target.height = full.height;
  const c = target.getContext("2d")!;
  c.scale(ratio, ratio);
  if (part < 1) {
    c.beginPath();
    c.moveTo(0, 0);
    for (let y = 0; y < height; ) {
      const [x, tall] = [width * part - rand() * 20, 4 + rand() * 6];
      c.lineTo(x, y);
      c.quadraticCurveTo(x + 7, y + tall / 2, x, y + tall);
      y += tall;
    }
    c.lineTo(0, height);
    c.closePath();
    c.clip();
  }
  c.drawImage(full, 0, 0, width, height);
}
