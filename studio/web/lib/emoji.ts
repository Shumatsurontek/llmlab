/** Emoji with at least three quarters of their pixels under 3:1 on the dark surface. Only these get an outline. */
const DARK = new Set("🫫 🫹 🫺 👣 🫆 🐾 🫌 🫝 🛙 🌑 🪋 🪌 🪍 ♀️ ♂️ ➖ ➗ ⚕️ ⚫ ◼️ ◾ ➕ 🐈‍⬛ ™️ 💲 ✔️ 🔛 ♟️ 🔜 🐕‍🦺 ⬛ 🔝 🐦‍⬛ 🔙 ➿ ♠️ ✖️ 🔚 💱 ▪️ 〰️ 🏴 ®️ 🗨️ ➰ ©️ 🥿 🐃 🥷 ♣️ 🪹 🎵 🕶️ 🚲 🎶 🕋 🖤 🔌 💤 🎓 🕷️ 🧉 🟰 🐜 🫈 🎥 🦅 🎩 🧳 🪾 🫍 📼 🎮 🌒 🛹 🏴‍☠️ 🌘 🥀 🦇 💂‍♀️ 💂".split(" "));
const letters = new Intl.Segmenter("en", { granularity: "grapheme" });
const WORDS = /[\p{L}\p{N}]/u;
const KEYCAPS = /[0-9]️⃣/g;

export type Piece = { text: string; dark: boolean };

/** The text in as few pieces as possible, with each dark emoji alone. */
export function pieces(text: string): Piece[] {
  const found: Piece[] = [];
  for (const { segment } of letters.segment(text)) {
    const dark = DARK.has(segment);
    const last = found.at(-1);
    if (last && !dark && !last.dark) last.text += segment;
    else found.push({ text: segment, dark });
  }
  return found;
}

export const hasWords = (text: string) => WORDS.test(text.replace(KEYCAPS, ""));
