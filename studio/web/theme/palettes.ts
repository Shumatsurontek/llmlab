/** The colours of the painted landscapes. Every other colour is in tokens.css. */
export type Look = "light" | "dark";
type Palette = { sky: string[]; sun: string[]; far: string[]; near: string[]; light: string[]; shade: string; shine: string; crack: string; bare: { fill: string; line: string } };

export const PALETTES: Record<Look, Palette> = {
  light: {
    sky: ["#6f9fc4", "#8db4cc", "#b9c7bd", "#ecd08c", "#f1be5c", "#f6dca3"], sun: ["#fff3cf", "#ffe49a"],
    far: ["#7fa39a", "#93b3a2", "#6b9188", "#a9bf9d"], near: ["#24523a", "#2f6545", "#3e7a4c", "#1c412f", "#6b9348"],
    light: ["#d9b04a", "#a9b64f", "#efcf74"], shade: "#1d2417", shine: "#fffbe8", crack: "#2a2c18",
    bare: { fill: "rgb(251 246 230 / 0.5)", line: "#22352b" },
  },
  dark: {
    sky: ["#1f3f5c", "#2b5272", "#47697c", "#a87b45", "#dd9a3c", "#edbd6a"], sun: ["#ffeec2", "#ffd987"],
    far: ["#3b6166", "#48726f", "#30535a", "#5b8274"], near: ["#17382a", "#1f4a34", "#2b5c3d", "#11291f", "#48703a"],
    light: ["#c08f33", "#7f8f3d", "#dfb252"], shade: "#1d2417", shine: "#fffbe8", crack: "#2a2c18",
    bare: { fill: "rgb(13 26 20 / 0.42)", line: "#f3ecd6" },
  },
};
