/** Decided when the page is built, so that a copy is never taken for the studio, even while it loads. */
export const PREVIEW_BUILD = process.env.NEXT_PUBLIC_STUDIO_PREVIEW === "1";
export const TITLE = PREVIEW_BUILD ? "Preview, Studio" : "Studio";
