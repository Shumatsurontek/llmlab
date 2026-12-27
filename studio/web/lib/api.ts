export class ApiError extends Error {
  /** How many whole lines a cut file has. They can be used when the person says so. */
  whole?: number;
  /** The names of the file's columns don't say what each one is for: the person chooses. */
  columns?: boolean;
}
class StudioOff extends ApiError {}
export const STUDIO_OFF = "studio-off";

async function call<T>(method: string, path: string, body?: unknown): Promise<T> {
  let response: Response;
  const file = body instanceof File;
  try {
    response = await fetch(`/api${path}`, {
      method,
      headers: body === undefined ? undefined : { "content-type": file ? "application/octet-stream" : "application/json" },
      body: body === undefined ? undefined : file ? body : JSON.stringify(body),
    });
  } catch {
    window.dispatchEvent(new Event(STUDIO_OFF));
    throw new StudioOff("The studio is not running");
  }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw Object.assign(new ApiError(data.error ?? `The studio answered with an error (${response.status})`), { whole: data.whole, columns: data.columns });
  return data as T;
}

export const get = <T>(path: string) => call<T>("GET", path);
export const post = <T = { ok: true }>(path: string, body: unknown = {}) => call<T>("POST", path, body);
/** A last word that still leaves when the page closes. Nobody is there to read its answer. */
export const postLast = (path: string, body: unknown) => void fetch(`/api${path}`, { method: "POST", keepalive: true, headers: { "content-type": "application/json" }, body: JSON.stringify(body) }).catch(() => {});
export const remove = <T>(path: string, body: unknown = {}) => call<T>("DELETE", path, body);
export const patch = <T>(path: string, body: unknown) => call<T>("PATCH", path, body);

/** Empty when the studio is off: every page already says it once, at the top. */
export function messageOf(error: unknown): string {
  if (error instanceof StudioOff) return "";
  return error instanceof Error ? error.message : String(error);
}
