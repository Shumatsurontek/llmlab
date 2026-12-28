import { cloud, noise, random, STROKE_AREA } from "./paint";
import { PALETTES, type Look } from "@/theme/palettes";

export const HILL_ROOM = 0.74;
export const HILL_GROUND = 0.9;
const HILL_WIDE = 0.86;
const HILL_MOST = 190;
const RIDGE_UNDER = 14;
const SUN_SEED = 11;
const EACH_SEED = 31;
const LEAST_HILL = 7;
const DASH = 5;
/** `blue` says which hills are blue, the others being green. Without it they take turns, from the tallest.
 * `whole` is given when each value is a part of something: its bare shape stands behind the painted hill, and gives the scale. */
export type Landscape = { values: number[]; whole?: number[]; blue?: boolean[]; width: number; height: number; look: Look; scale: number; seed: number; ratio: number };

/** Where the top of a hill is, in pixels from the top. Its height above the ground is the real share. */
export const peakOf = (value: number, most: number, height: number) => height * HILL_GROUND - (value / most) * height * HILL_ROOM;
/** The hill under a point, from 0. */
export const hillAt = (x: number, width: number, hills: number) => Math.min(hills - 1, Math.max(0, Math.floor((x / width) * hills)));

/** Too many hills to tell apart are drawn as one ridge. */
export const isRidge = (hills: number, width: number, scale: number) => width / hills < RIDGE_UNDER * scale;

function sheet(width: number, height: number, ratio: number) {
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  const c = canvas.getContext("2d")!;
  c.scale(ratio, ratio);
  c.lineCap = "round";
  return { canvas, c };
}

function brush(c: CanvasRenderingContext2D, rand: () => number, look: Look) {
  const { shade, shine, crack } = PALETTES[look];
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
    line(thick * 0.42, thick * 0.35, shade, 0.13);
    line(0, thick, colour, 0.94);
    line(-thick * 0.3, thick * 0.16, shine, 0.1 + rand() * 0.22);
    if (rand() > 0.5) line(thick * 0.12, thick * 0.12, crack, 0.14);
  };
}

/** One hill for each count, as tall as the count, with the smaller ones in front. */
export function paintHills({ values, whole, blue, width, height, look, scale, seed, ratio }: Landscape): HTMLCanvasElement {
  const ink = PALETTES[look];
  let rand = random(seed);
  const { canvas, c } = sheet(width, height, ratio);
  let stroke = brush(c, rand, look);
  const most = Math.max(1, ...(whole ?? values));
  const slot = width / values.length;
  const base = height * HILL_GROUND;
  const from = (list: string[]) => list[Math.floor(rand() * list.length)]!;
  const amount = (area: number) => area / (STROKE_AREA * scale * scale);
  c.fillStyle = ink.sky[2]!;
  c.fillRect(0, 0, width, height);
  for (let index = 0; index < amount(width * height); index += 1) {
    const [x, y] = [rand() * width, rand() * base];
    const light = cloud(x / (190 * scale), y / (80 * scale)) + (y / height - 0.38) * 0.42;
    const tone = Math.max(0, Math.min(5, Math.floor((light - 0.22) * 9.5 + (rand() - 0.5) * 1.5)));
    stroke(x, y, (noise(x / 210, y / 120) - 0.5) * 1.1 - 0.12, (12 + rand() * 18) * scale, (4 + rand() * 4) * scale, ink.sky[tone]!);
  }
  const ridge = !whole && isRidge(values.length, width, scale);
  const along = (x: number) => {
    const at = Math.min(values.length - 1, Math.max(0, x / slot - 0.5));
    const [here, next] = [values[Math.floor(at)]!, values[Math.min(values.length - 1, Math.floor(at) + 1)]!];
    return peakOf(here + (next - here) * (at % 1), most, height);
  };
  const order = ridge ? [values.indexOf(Math.max(...values))] : values.map((_, place) => place).filter((place) => values[place]! > 0).sort((a, b) => values[b]! - values[a]!);
  const lift = (value: number) => Math.max(whole ? LEAST_HILL : 0, base - peakOf(value, most, height));
  whole?.forEach((value, place) => {
    if (value === values[place]) return;
    const [middle, half, high] = [(place + 0.5) * slot, Math.min(slot * HILL_WIDE, HILL_MOST * scale), lift(value)];
    c.globalAlpha = 1;
    c.beginPath();
    for (let x = Math.max(0, middle - half); x <= Math.min(width, middle + half); x += 1) c.lineTo(x, base - high * Math.cos((Math.min(1, Math.abs(x - middle) / half) * Math.PI) / 2) ** 1.7);
    c.fillStyle = ink.bare.fill;
    c.fill();
    c.strokeStyle = ink.bare.line;
    c.lineWidth = 1.5;
    c.setLineDash([DASH, DASH]);
    c.stroke();
    c.setLineDash([]);
  });
  order.forEach((place, rank) => {
    if (whole) { rand = random(seed + EACH_SEED * (place + 1)); stroke = brush(c, rand, look); }
    const [middle, half, high] = [(place + 0.5) * slot, Math.min(slot * HILL_WIDE, HILL_MOST * scale), lift(values[place]!)];
    const top = ridge ? along : (x: number) => { const t = Math.abs(x - middle) / half; return t >= 1 ? base : base - high * Math.cos((t * Math.PI) / 2) ** 1.7; };
    const far = !ridge && (blue ? blue[place]! : rank % 2 === 0);
    const [left, right] = ridge ? [0, width] : [Math.max(0, middle - half), Math.min(width, middle + half)];
    c.globalAlpha = 1;
    c.fillStyle = (far ? ink.far : ink.near)[0]!;
    c.beginPath();
    c.moveTo(left, base + 1);
    for (let x = left; x <= right; x += 1) c.lineTo(x, top(x));
    c.lineTo(right, base + 1);
    c.fill();
    for (let index = 0; index < amount((right - left) * high) * 1.5; index += 1) {
      const x = left + rand() * (right - left);
      const [edge, y] = [top(x), base - rand() * high];
      if (y < edge + 2 * scale) continue;
      const deep = (y - edge) / Math.max(1, base - edge);
      const slope = Math.atan2(top(x + 3) - top(x - 3), 6);
      const near = () => (cloud(x / (60 * scale), y / (30 * scale)) > ((ridge ? cloud(x / 160, 3) > 0.5 : x < middle) ? 0.5 : 0.62) ? ink.near[4]! : ink.near[Math.floor(rand() * 4)]!);
      const colour = deep < 0.16 && rand() > 0.35 ? (far ? ink.sky[5]! : from(ink.light)) : far ? from(ink.far) : near();
      stroke(x, y, slope * (1 - deep * 0.5) + (rand() - 0.5) * 0.4, (7 + rand() * 11) * scale, (2.6 + rand() * 3) * scale, colour);
    }
  });
  if (whole) { rand = random(seed + 1); stroke = brush(c, rand, look); }
  c.globalAlpha = 1;
  c.fillStyle = ink.near[3]!;
  c.fillRect(0, base, width, height - base);
  for (let index = 0; index < amount(width * (height - base)) * 2; index += 1) stroke(rand() * width, base + 2 * scale + rand() * (height - base), (rand() - 0.5) * 0.3, (10 + rand() * 16) * scale, (3 + rand() * 3) * scale, rand() > 0.86 ? from(ink.light) : ink.near[Math.floor(rand() * 4)]!);
  c.globalAlpha = 1;
  return canvas;
}

export function paintSun(size: number, look: Look, ratio: number): HTMLCanvasElement {
  const ink = PALETTES[look];
  const rand = random(SUN_SEED);
  const { canvas, c } = sheet(size, size, ratio);
  const stroke = brush(c, rand, look);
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

const SHELF = "studio-paintings";
const MOST_SAVED = 80;
const addressOf = (scene: Landscape) => `/painting/${encodeURIComponent(JSON.stringify([3, scene]))}`;

/** The painting saved by an earlier visit, or nothing. Browsers without this shelf paint again. */
export async function saved(scene: Landscape): Promise<ImageBitmap | null> {
  if (!("caches" in window)) return null;
  const held = await (await caches.open(SHELF)).match(addressOf(scene));
  return held ? createImageBitmap(await held.blob()) : null;
}

export async function save(scene: Landscape, canvas: HTMLCanvasElement): Promise<number> {
  if (!("caches" in window)) return 0;
  const blob = await new Promise<Blob | null>((done) => canvas.toBlob(done, "image/webp", 0.86));
  if (!blob) return 0;
  const shelf = await caches.open(SHELF);
  await shelf.put(addressOf(scene), new Response(blob));
  const old = (await shelf.keys()).slice(0, -MOST_SAVED);
  await Promise.all(old.map((request) => shelf.delete(request)));
  return blob.size;
}
