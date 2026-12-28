import { FitAddon } from "@xterm/addon-fit";
import { Terminal as XTerm } from "@xterm/xterm";
import "@xterm/xterm/css/xterm.css";
import { useEffect, useRef, type KeyboardEvent } from "react";
import { bridge } from "../lib/bridge";
import type { CommandInfo, LogLine } from "../lib/proto";
import { useStore } from "../store";
import { openReplay } from "./Replay";

// truecolor helpers (orange is the only accent; errors use the halt colour)
const C = {
  orange: "\x1b[38;2;255;122;47m",
  cream: "\x1b[38;2;250;248;242m",
  dim: "\x1b[38;2;196;196;202m",
  faint: "\x1b[38;2;168;168;176m",
  halt: "\x1b[38;2;255;82;47m",
  reset: "\x1b[0m",
};
const HISTORY_KEY = "mami-lab.history";

function commandWords(cmds: CommandInfo[]): string[][] {
  return cmds.map((c) => c.name.split("."));
}

/** Colour the command words of an echoed line orange, the arguments cream. */
function highlight(line: string, cmds: CommandInfo[]): string {
  const words = line.split(" ");
  let best = 0;
  for (const cw of commandWords(cmds)) {
    if (cw.length > best && cw.every((w, i) => words[i] === w)) best = cw.length;
  }
  if (!best && words[0]) best = 1;
  return `${C.orange}${words.slice(0, best).join(" ")}${C.reset}${words.length > best ? " " + C.cream + words.slice(best).join(" ") + C.reset : ""}`;
}

/**
 * Word-wrap one message line to `width` columns. Continuation lines hang under the second column of a
 * two-column line (help: usage, then two or more spaces, then the description), else under the line's
 * own indent, so nothing breaks mid-word as xterm's hard wrap would.
 */
export function wrapLine(m: string, width: number): string[] {
  if (width < 24 || m.length <= width) return [m];
  const two = /^(\s*\S.*?\s{2,})\S/.exec(m);
  let hang = two ? two[1].length : (/^\s*/.exec(m)?.[0].length ?? 0);
  if (width - hang < 18) hang = 2;
  const pad = " ".repeat(hang);
  const out: string[] = [];
  let line = m;
  while (line.length > width) {
    let cut = line.lastIndexOf(" ", width);
    if (cut <= (out.length ? hang : 0) + 4) cut = width; // one long word: hard break
    out.push(line.slice(0, cut).trimEnd());
    line = pad + line.slice(cut).trimStart();
  }
  out.push(line);
  return out;
}

function fmtLog(l: LogLine, cmds: CommandInfo[], me: string | undefined, cols: number): string {
  if (l.echo) {
    const who = l.client && !l.local && l.client !== me ? ` ${C.faint}(${l.client})${C.reset}` : "";
    return `${C.orange}›${C.reset} ${highlight(l.echo, cmds)}${who}`;
  }
  const col = l.level === "error" ? C.halt : l.level === "warn" ? C.orange : l.src === "ui" ? C.dim : C.cream;
  const tag = l.src.padEnd(6).slice(0, 8);
  const indent = " ".repeat(tag.length + 1);
  const src = `${C.faint}${tag}${C.reset}`;
  return l.msg
    .split("\n")
    .flatMap((m) => wrapLine(m, cols - indent.length - 1))
    .map((m, i) => (i === 0 ? `${src} ${col}${m}${C.reset}` : `${indent}${col}${m}${C.reset}`))
    .join("\r\n");
}

function longestCommonPrefix(xs: string[]): string {
  if (!xs.length) return "";
  let p = xs[0];
  for (const x of xs) while (!x.startsWith(p)) p = p.slice(0, -1);
  return p;
}

/** Local completion from the hello command list: command words, then choices of the next argument. */
function completeLocal(input: string, cmds: CommandInfo[]): string[] {
  const endsWithSpace = /\s$/.test(input);
  const words = input.trim().length ? input.trim().split(/\s+/) : [];
  const cur = endsWithSpace ? "" : (words.pop() ?? "");
  const done = words;
  const out = new Set<string>();
  for (const c of cmds) {
    const cw = c.name.split(".");
    // still inside the command words
    if (done.length < cw.length) {
      if (done.every((w, i) => cw[i] === w) && cw[done.length].startsWith(cur)) out.add(cw[done.length]);
      continue;
    }
    if (!cw.every((w, i) => done[i] === w)) continue;
    const argIdx = done.length - cw.length;
    const arg = c.args[argIdx];
    if (!arg) continue;
    const choices = arg.choices ?? (arg.type === "bool" ? ["on", "off"] : []);
    for (const ch of choices) if (ch.startsWith(cur)) out.add(ch);
  }
  return [...out].sort();
}

interface TermApi {
  print: (text: string) => void;
  clear: () => void;
}

function loadHistory(): string[] {
  try {
    return JSON.parse(localStorage.getItem(HISTORY_KEY) ?? "[]");
  } catch {
    return [];
  }
}

/** Log output on top (xterm, read only), the command line below it as its own clearly marked field. */
export function Terminal() {
  const host = useRef<HTMLDivElement>(null);
  const field = useRef<HTMLInputElement>(null);
  const api = useRef<TermApi | null>(null);
  const history = useRef<string[]>([]);
  const hIdx = useRef(0);
  const busy = useRef(false);

  useEffect(() => {
    history.current = loadHistory();
    hIdx.current = history.current.length;
  }, []);

  useEffect(() => {
    if (!host.current) return;
    const term = new XTerm({
      allowTransparency: true,
      disableStdin: true,
      cursorInactiveStyle: "none",
      fontFamily: 'ui-monospace, SFMono-Regular, Menlo, Consolas, monospace',
      fontSize: 12.5,
      lineHeight: 1.25,
      scrollback: 2000,
      convertEol: false,
      theme: {
        background: "#00000000",
        foreground: "#faf8f2",
        cursor: "#00000000",
        selectionBackground: "rgba(255,122,47,0.35)",
      },
    });
    const fit = new FitAddon();
    term.loadAddon(fit);
    term.open(host.current);
    const doFit = () => {
      try {
        fit.fit();
      } catch {
        /* hidden */
      }
    };
    doFit();
    const ro = new ResizeObserver(doFit);
    ro.observe(host.current);

    const print = (text: string) => {
      term.write(`${text}\r\n`);
      term.scrollToBottom();
    };
    // start at the bottom: the newest line sits right above the input field
    const blank = () => term.write("\r\n".repeat(Math.max(0, term.rows - 1)));
    const hello = () => print(`${C.dim}MAMI LAB TERMINAL · type ${C.orange}help${C.dim} for all commands${C.reset}`);
    api.current = {
      print,
      clear: () => {
        term.write("\x1b[2J\x1b[3J\x1b[H");
        blank();
      },
    };

    // replay what is already in the store, then follow new lines
    let seen = 0;
    const flush = () => {
      const { logs, logSeq, hello: h } = useStore.getState();
      const fresh = Math.min(logSeq - seen, logs.length);
      if (fresh <= 0) return;
      seen = logSeq;
      print(
        logs
          .slice(logs.length - fresh)
          .map((l) => fmtLog(l, h?.commands ?? [], h?.client_id, term.cols))
          .join("\r\n"),
      );
      host.current?.classList.remove("flash");
      void host.current?.offsetWidth;
      host.current?.classList.add("flash");
    };
    term.write("\x1b[?25l"); // no cursor in the output: the input field has the caret
    blank();
    hello();
    flush();
    const unsub = useStore.subscribe((s, prev) => {
      if (s.logSeq !== prev.logSeq) flush();
    });

    // the output is for reading and copying: typing always goes to the input field
    term.attachCustomKeyEventHandler((e) => {
      if (e.type === "keydown" && !e.ctrlKey && !e.metaKey && !e.altKey && e.key.length === 1) field.current?.focus();
      return true;
    });

    return () => {
      unsub();
      ro.disconnect();
      term.dispose();
      api.current = null;
    };
  }, []);

  const submit = async (el: HTMLInputElement) => {
    const line = el.value.trim();
    if (!line || busy.current) return;
    el.value = "";
    const h = history.current;
    if (h[h.length - 1] !== line) h.push(line);
    history.current = h.slice(-200);
    hIdx.current = history.current.length;
    try {
      localStorage.setItem(HISTORY_KEY, JSON.stringify(history.current));
    } catch {
      /* ignore */
    }
    if (line === "clear") {
      api.current?.clear();
      return;
    }
    if (line === "engage") {
      if (!useStore.getState().engageHeld) void bridge.toggleEngage(); // same as the ENGAGE button
      return;
    }
    busy.current = true;
    try {
      // the bridge logs the echo and any text result to everyone; `replay <id>` opens the timeline here
      const res = await bridge.exec(line);
      if (res?.replay) void openReplay(res.replay);
    } catch (e: any) {
      api.current?.print(`${C.faint}› ${line}${C.reset}`);
      api.current?.print(`${C.halt}${e.code ?? "error"}: ${e.message}${C.reset}`);
    } finally {
      busy.current = false;
    }
  };

  const complete = (el: HTMLInputElement) => {
    const cur = el.selectionStart ?? el.value.length;
    const before = el.value.slice(0, cur);
    const after = el.value.slice(cur);
    const items = completeLocal(before, useStore.getState().hello?.commands ?? []);
    if (!items.length) return;
    const word = before.match(/\S*$/)?.[0] ?? "";
    const full = items.length === 1 ? items[0] + " " : longestCommonPrefix(items);
    if (full.length > word.length) {
      const head = before.slice(0, before.length - word.length) + full;
      el.value = head + after;
      el.setSelectionRange(head.length, head.length);
    }
    if (items.length > 1) api.current?.print(`${C.dim}${items.join("  ")}${C.reset}`);
  };

  const onKey = (e: KeyboardEvent<HTMLInputElement>) => {
    const el = e.currentTarget;
    if (e.key === "Enter") {
      e.preventDefault();
      void submit(el);
    } else if (e.key === "Tab" && !e.shiftKey) {
      e.preventDefault();
      complete(el);
    } else if (e.key === "ArrowUp" || e.key === "ArrowDown") {
      e.preventDefault();
      const h = history.current;
      hIdx.current = Math.max(0, Math.min(h.length, hIdx.current + (e.key === "ArrowUp" ? -1 : 1)));
      el.value = h[hIdx.current] ?? "";
      el.setSelectionRange(el.value.length, el.value.length);
    } else if (e.ctrlKey && e.key === "l") {
      e.preventDefault();
      api.current?.clear();
    } else if (e.ctrlKey && e.key === "c" && el.selectionStart === el.selectionEnd) {
      el.value = "";
    }
  };

  return (
    <div className="terminal-wrap">
      <div
        className="terminal-host"
        ref={host}
        onClick={() => {
          if (!window.getSelection()?.toString() && !host.current?.querySelector(".xterm-selection div")) field.current?.focus();
        }}
      />
      <label className="term-input">
        <span className="chev">›</span>
        <input
          ref={field}
          onKeyDown={onKey}
          placeholder="Type a command…"
          aria-label="MAMI Lab terminal"
          data-terminal="1"
          spellCheck={false}
          autoComplete="off"
          autoCapitalize="off"
        />
        <span className="keys">TAB completes · ↑↓ history</span>
      </label>
    </div>
  );
}
