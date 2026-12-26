export const THEMES = { dark: "Dark", light: "Light", system: "Same as the Mac" } as const;
export type Theme = keyof typeof THEMES;
const KEY = "studio-theme";

/** Runs before the first paint, so that a light studio never flashes dark. */
export const THEME_SCRIPT = `try{document.documentElement.dataset.theme=localStorage.getItem("${KEY}")||"dark"}catch{document.documentElement.dataset.theme="dark"}`;

export const currentTheme = (): Theme => {
  const found = document.documentElement.dataset.theme ?? "";
  return found in THEMES ? (found as Theme) : "dark";
};
export function setTheme(theme: Theme) {
  document.documentElement.dataset.theme = theme;
  localStorage.setItem(KEY, theme);
}
