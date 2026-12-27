import { cloud, noise, random, STROKE_AREA } from "./paint";
import { PALETTES, type Look } from "@/theme/palettes";

const SUN_SEED = 11;

function sheet(width: number, height: number): [HTMLCanvasElement, CanvasRenderingContext2D] {
  const canvas = document.createElement("canvas");
  const ratio = window.devicePixelRatio || 1;
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  const c = canvas.getContext("2d")!;
  c.scale(ratio, ratio);
  c.lineCap = "round";
  return [canvas, c];
}

function brush(c: CanvasRenderingContext2D, look: Look, rand: () => number) {
  const ink = PALETTES[look];
  return (x: number, y: number, angle: number, length: number, thick: number, colour: string) => {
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
}

/** A quiet place to sit. It stands for nothing, so it never has the shape of a chart. */
export function meadow(width: number, height: number, look: Look, seed: number): HTMLCanvasElement {
  const ink = PALETTES[look];
  const rand = random(seed);
  const [canvas, c] = sheet(width, height);
  const stroke = brush(c, look, rand);
  const from = (list: string[]) => list[Math.floor(rand() * list.length)]!;
  const strokes = (share: number) => (width * height * share) / STROKE_AREA;
  const far = (x: number) => height * (0.44 + 0.05 * Math.sin(x / 210 + 1) + 0.03 * Math.sin(x / 90));
  const near = (x: number) => height * (0.62 + 0.035 * Math.sin(x / 300 + 2.4));
  c.fillStyle = ink.sky[2]!;
  c.fillRect(0, 0, width, height);
  for (let index = 0; index < strokes(0.6); index += 1) {
    const [x, y] = [rand() * width, rand() * height * 0.6];
    const light = cloud(x / 190, y / 80) * 0.72 + (y / height - 0.3) * 0.62;
    const tone = Math.max(0, Math.min(4, Math.floor((light - 0.26) * 9 + (rand() - 0.5) * 1.5)));
    stroke(x, y, (noise(x / 210, y / 120) - 0.5) * 1.1 - 0.12, 12 + rand() * 18, 4 + rand() * 4, ink.sky[tone]!);
  }
  const land = (line: (x: number) => number, fill: string, count: number, colour: (x: number, y: number) => string, edge: () => string) => {
    c.globalAlpha = 1;
    c.fillStyle = fill;
    c.beginPath();
    c.moveTo(0, height);
    for (let x = 0; x <= width; x += 3) c.lineTo(x, line(x));
    c.lineTo(width, height);
    c.fill();
    for (let index = 0; index < count; index += 1) {
      const x = rand() * width;
      const y = line(x) + 3 + rand() * (height - line(x));
      const top = y - line(x) < 8;
      stroke(x, y, Math.atan2(line(x + 6) - line(x - 6), 12) + (rand() - 0.5) * 0.5, 9 + rand() * 15, 3 + rand() * 4, top && rand() > 0.4 ? edge() : colour(x, y));
    }
  };
  land(far, ink.far[0]!, strokes(0.6), () => from(ink.far), () => ink.sky[4]!);
  land(near, ink.near[0]!, strokes(0.8), (x, y) => (cloud(x / 110 + 40, y / 46) > 0.58 ? ink.near[4]! : ink.near[Math.floor(rand() * 4)]!), () => from(ink.light));
  c.globalAlpha = 1;
  return canvas;
}

export function sun(size: number, look: Look): HTMLCanvasElement {
  const ink = PALETTES[look];
  const rand = random(SUN_SEED);
  const [canvas, c] = sheet(size, size);
  const stroke = brush(c, look, rand);
  const [r, middle] = [size * 0.17, size / 2];
  for (let ring = 3; ring > 0; ring -= 1)
    for (let index = 0; index < 24 * ring; index += 1) {
      const [a, d] = [rand() * 6.283, r * (0.9 + ring * 0.42 * rand())];
      stroke(middle + Math.cos(a) * d, middle + Math.sin(a) * d, a + 1.57, 9, 3.2, ring < 3 ? ink.sun[1]! : ink.sky[5]!);
    }
  c.globalAlpha = 1;
  c.fillStyle = ink.sun[0]!;
  c.beginPath();
  c.arc(middle, middle, r, 0, 7);
  c.fill();
  for (let index = 0; index < 34; index += 1) {
    const [a, d] = [rand() * 6.283, Math.sqrt(rand()) * r * 0.85];
    stroke(middle + Math.cos(a) * d, middle + Math.sin(a) * d, 0.3, 7, 2.6, ink.sun[index % 5 ? 0 : 1]!);
  }
  return canvas;
}
