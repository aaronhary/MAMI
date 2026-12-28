import { useRef, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";

const W = 250;

/** A small "i" whose text appears on hover, focus or tap. Drawn on top of everything, so no panel can clip it. */
export function Tip({ children }: { children: ReactNode }) {
  const ref = useRef<HTMLButtonElement>(null);
  const [at, setAt] = useState<{ x: number; y: number; below: boolean } | null>(null);
  const show = () => {
    const r = ref.current!.getBoundingClientRect();
    const below = r.top < 130;
    const x = Math.min(Math.max(r.left + r.width / 2, W / 2 + 10), window.innerWidth - W / 2 - 10);
    setAt({ x, y: below ? r.bottom + 8 : r.top - 8, below });
  };
  const hide = () => setAt(null);
  return (
    <button ref={ref} type="button" className="info" aria-label={typeof children === "string" ? children : "info"} onMouseEnter={show} onMouseLeave={hide} onFocus={show} onBlur={hide} onClick={show}>
      i
      {at &&
        createPortal(
          <span className="tipbox" role="tooltip" style={{ left: at.x, top: at.y, width: W, transform: `translate(-50%, ${at.below ? "0" : "-100%"})` }}>
            {children}
          </span>,
          document.body,
        )}
    </button>
  );
}
