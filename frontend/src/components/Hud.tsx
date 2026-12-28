import type { CSSProperties, ReactNode } from "react";

export function Plate(props: {
  caption?: string;
  primary?: boolean;
  halt?: boolean;
  right?: boolean;
  className?: string;
  style?: CSSProperties;
  children?: ReactNode;
  title?: string;
}) {
  const { caption, primary, halt, right, className = "", style, children, title } = props;
  return (
    <div className={`plate ${className}`} style={style} title={title}>
      {caption && (
        <span className={`cartouche${primary ? " primary" : ""}${halt ? " halt" : ""}${right ? " right" : ""}`}>{caption}</span>
      )}
      {children}
    </div>
  );
}

export type PipKind = "ok" | "warn" | "bad" | "on" | "off";

export function Pip({ kind, title }: { kind: PipKind; title?: string }) {
  return <span className={`pip ${kind}`} title={title} />;
}

export function Segmented<T extends string>(props: {
  value: T;
  options: { value: T; label: string; disabled?: boolean; title?: string }[];
  onChange: (v: T) => void;
  className?: string;
}) {
  return (
    <div className={`seg ${props.className ?? ""}`} role="radiogroup">
      {props.options.map((o) => (
        <button
          key={o.value}
          className={`hbtn${props.value === o.value ? " on" : ""}`}
          role="radio"
          aria-checked={props.value === o.value}
          disabled={o.disabled}
          title={o.title}
          onClick={() => props.onChange(o.value)}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}
