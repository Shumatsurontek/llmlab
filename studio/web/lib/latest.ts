/** Only the last thing asked for is shown, and nothing asked for before `forget`. */
export function latest() {
  let asked = 0;
  return {
    forget() { asked += 1; },
    async only<T>(answer: () => Promise<T>, show: (value: T) => void): Promise<void> {
      const mine = (asked += 1);
      const current = () => mine === asked;
      try {
        const value = await answer();
        if (current()) show(value);
      } catch (problem) {
        if (current()) throw problem;
      }
    },
  };
}
