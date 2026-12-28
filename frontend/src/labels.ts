export const capital = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);

/** What a camera role is called on the screen. With a single arm there is no left and right. */
export function roleLabel(role: string, single = false): string {
  if (role === "pov") return "Main";
  if (role.startsWith("pov_")) return `Overview ${role.slice(4)}`;
  const what = role.startsWith("wrist_") ? "MAMI" : "arm";
  return capital(single ? what : `${role.slice(role.indexOf("_") + 1)} ${what}`);
}
