// The phone's cameras, as the browser names them (in the phone's language), reduced to the lenses worth choosing from.

export interface Lens {
  deviceId: string;
  slug: string; // stable name for the bridge: every lens has its own calibration
  label: string;
}

const FRONT = /front|vorder|frontal|user/i;
const ULTRA = /ultra/i;
const TELE = /tele/i;
// iOS also offers combinations that change the lens by themselves, depending on the distance: useless for measuring
const COMBINED = /dual|triple|doppel|dreifach|double|doble|desk|schreibtisch/i;

function kind(label: string): [string, string] | null {
  if (FRONT.test(label)) return ["front", "Front"];
  if (COMBINED.test(label)) return null;
  if (ULTRA.test(label)) return ["ultra-wide", "Ultra wide"];
  if (TELE.test(label)) return ["tele", "Tele"];
  return ["wide", "Wide"];
}

const slugOf = (s: string) =>
  s
    .normalize("NFKD")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 40);

const ORDER = ["ultra-wide", "wide", "tele", "front"];

export function lensesOf(devices: Pick<MediaDeviceInfo, "kind" | "deviceId" | "label">[]): Lens[] {
  const cams = devices.filter((d) => d.kind === "videoinput" && d.deviceId);
  const out: Lens[] = [];
  for (const d of cams) {
    const k = kind(d.label);
    if (!k) continue;
    // a second camera of the same kind (Android phones list several) keeps the browser's name
    const twin = out.some((l) => l.slug === k[0]);
    const slug = twin ? slugOf(d.label) || `camera-${out.length + 1}` : k[0];
    if (out.some((l) => l.slug === slug)) continue;
    out.push({ deviceId: d.deviceId, slug, label: twin ? d.label || `Camera ${out.length + 1}` : k[1] });
  }
  if (!out.length) return cams.slice(0, 1).map((d) => ({ deviceId: d.deviceId, slug: "camera", label: "Camera" }));
  const rank = (l: Lens) => (ORDER.includes(l.slug) ? ORDER.indexOf(l.slug) : ORDER.length);
  return out.sort((a, b) => rank(a) - rank(b));
}

/** The lens to start with: the one chosen last, else the one that sees the most. */
export const pickLens = (lenses: Lens[], last: string | null): Lens | undefined =>
  lenses.find((l) => l.slug === last) ?? lenses[0];
