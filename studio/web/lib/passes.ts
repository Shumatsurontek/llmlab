/** One pass is a poor training: rather than that, the page says what would do. */
export const LEAST_PASSES = 2;
/** The passes found for one run: the same model, examples and machine. `gaveUp` says that even the fewest don't fit. */
export type Cut = { run: string; epochs: number; gaveUp: boolean };

export const fewerPasses = (run: string, passes: number, usual: number): Cut => (passes > LEAST_PASSES ? { run, epochs: passes - 1, gaveUp: false } : { run, epochs: usual, gaveUp: true });

/** What was found for one run says nothing about another: a new model or machine starts from the usual passes. */
export const passesFor = (run: string, cut: Cut | null, usual: number) => (cut?.run === run ? cut.epochs : usual);
export const canCut = (run: string, cut: Cut | null) => !(cut?.run === run && cut.gaveUp);
