export class ApiError extends Error {}
class StudioOff extends ApiError {}
export const STUDIO_OFF = "studio-off";

async function call<T>(method: string, path: string, body?: unknown): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`/api${path}`, {
      method,
      headers: body === undefined ? undefined : { "content-type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch {
    window.dispatchEvent(new Event(STUDIO_OFF));
    throw new StudioOff("The studio is not running");
  }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new ApiError(data.error ?? `The studio answered with an error (${response.status})`);
  return data as T;
}

export const get = <T>(path: string) => call<T>("GET", path);
export const post = <T = { ok: true }>(path: string, body: unknown = {}) => call<T>("POST", path, body);
export const remove = <T>(path: string) => call<T>("DELETE", path, {});
export const patch = <T>(path: string, body: unknown) => call<T>("PATCH", path, body);

/** Empty when the studio is off: every page already says it once, at the top. */
export function messageOf(error: unknown): string {
  if (error instanceof StudioOff) return "";
  return error instanceof Error ? error.message : String(error);
}
