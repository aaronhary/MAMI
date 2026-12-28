import { useStore } from "../store";

/** Halftone dots and a CRT pass (scanlines, stepped noise, vignette) over the 3D scene only. */
export function Effects() {
  const on = useStore((s) => s.settings.effects);
  if (!on) return null;
  return (
    <>
      <div className="layer z-halftone halftone" aria-hidden />
      <div className="layer z-crt crt" aria-hidden>
        <div className="noise" />
      </div>
    </>
  );
}
