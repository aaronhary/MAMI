"""One command registry for the UI and the terminal.

A command has words ("arm torque"), typed positional arguments, help, and whether it needs the control token.
UI buttons send {cmd: "arm.torque", args: {...}}; the terminal sends a text line. Both run the same handler,
and the bridge echoes the canonical text form so every UI action appears in the terminal.
"""

from __future__ import annotations

import shlex
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


class CommandError(Exception):
    def __init__(self, code: str, msg: str):
        super().__init__(msg)
        self.code = code
        self.msg = msg


@dataclass
class Arg:
    name: str
    type: str = "str"  # str | int | float | bool | choice | rest
    choices: tuple[str, ...] = ()
    optional: bool = False
    default: Any = None
    help: str = ""

    def parse(self, raw: Any) -> Any:
        if self.type == "int":
            try:
                return int(raw)
            except (TypeError, ValueError):
                raise CommandError("bad_arg", f"{self.name}: expected an integer, got {raw!r}") from None
        if self.type == "float":
            try:
                return float(raw)
            except (TypeError, ValueError):
                raise CommandError("bad_arg", f"{self.name}: expected a number, got {raw!r}") from None
        if self.type == "bool":
            if isinstance(raw, bool):
                return raw
            s = str(raw).lower()
            if s in ("on", "true", "1", "yes"):
                return True
            if s in ("off", "false", "0", "no"):
                return False
            raise CommandError("bad_arg", f"{self.name}: expected on|off, got {raw!r}")
        if self.type == "choice":
            s = str(raw)
            if s not in self.choices:
                raise CommandError("bad_arg", f"{self.name}: expected {'|'.join(self.choices)}, got {raw!r}")
            return s
        return str(raw)

    def usage(self) -> str:
        if self.type == "choice" and len(self.choices) <= 4:
            core = "|".join(self.choices)
        else:  # long choice lists (e.g. `set` keys) read better as a name; Tab completion lists them
            core = "on|off" if self.type == "bool" else f"<{self.name}>"
        if self.type == "rest":
            core = f'"<{self.name}>"'
        return f"[{core}]" if self.optional else core

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "type": self.type,
            "choices": list(self.choices),
            "optional": self.optional,
            "help": self.help,
        }


@dataclass
class Command:
    name: str  # dotted: "arm.torque"
    args: list[Arg]
    help: str
    handler: Callable[..., Any]
    needs_token: bool = False
    hidden: bool = False

    @property
    def words(self) -> list[str]:
        return self.name.split(".")

    def usage(self) -> str:
        return " ".join(self.words + [a.usage() for a in self.args])

    def bind(self, args: dict[str, Any]) -> dict[str, Any]:
        out = {}
        for a in self.args:
            if a.name in args and args[a.name] is not None and args[a.name] != "":
                out[a.name] = a.parse(args[a.name])
            elif a.optional:
                out[a.name] = a.default
            else:
                raise CommandError("missing_arg", f"usage: {self.usage()}")
        extra = set(args) - {a.name for a in self.args}
        if extra:
            raise CommandError("bad_arg", f"unknown arguments {sorted(extra)}; usage: {self.usage()}")
        return out

    def to_text(self, args: dict[str, Any]) -> str:
        parts = list(self.words)
        for a in self.args:
            v = args.get(a.name)
            if v is None or (a.optional and v == a.default):
                continue
            if a.type == "bool":
                parts.append("on" if v else "off")
            else:
                s = str(v)
                parts.append(shlex.quote(s) if (" " in s or not s) else s)
        return " ".join(parts)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "usage": self.usage(),
            "help": self.help,
            "args": [a.to_dict() for a in self.args],
            "needs_token": self.needs_token,
        }


@dataclass
class Registry:
    commands: dict[str, Command] = field(default_factory=dict)

    def add(
        self, name: str, args: list[Arg] | None = None, help: str = "", needs_token: bool = False, hidden: bool = False
    ):
        def deco(fn):
            self.commands[name] = Command(name, args or [], help, fn, needs_token, hidden)
            return fn

        return deco

    def get(self, name: str) -> Command:
        if name not in self.commands:
            raise CommandError("unknown_cmd", f"unknown command {name!r}; try `help`")
        return self.commands[name]

    def parse(self, line: str) -> tuple[Command, dict[str, Any]]:
        try:
            toks = shlex.split(line.strip())
        except ValueError as e:
            raise CommandError("parse", str(e)) from None
        if not toks:
            raise CommandError("parse", "empty command")
        best = None
        for n in range(min(3, len(toks)), 0, -1):
            name = ".".join(toks[:n])
            if name in self.commands:
                best = (self.commands[name], toks[n:])
                break
        if best is None:
            near = [c.usage() for c in self.commands.values() if c.words[0] == toks[0] and not c.hidden]
            hint = ("; did you mean: " + ", ".join(near[:6])) if near else "; try `help`"
            raise CommandError("unknown_cmd", f"unknown command {' '.join(toks[:2])!r}{hint}")
        cmd, rest = best
        vals: dict[str, Any] = {}
        for i, a in enumerate(cmd.args):
            if a.type == "rest":
                if i < len(rest):
                    vals[a.name] = " ".join(rest[i:])
                rest = rest[:i]
                break
            if i < len(rest):
                vals[a.name] = rest[i]
        if len(rest) > len(cmd.args) and not any(a.type == "rest" for a in cmd.args):
            raise CommandError("bad_arg", f"too many arguments; usage: {cmd.usage()}")
        return cmd, cmd.bind(vals)

    def complete(self, prefix: str) -> list[str]:
        p = prefix.lstrip()
        out = []
        for c in self.commands.values():
            if c.hidden:
                continue
            text = " ".join(c.words)
            if text.startswith(p) or p.startswith(text + " "):
                out.append(c.usage())
        return sorted(set(out))

    def describe(self) -> list[dict]:
        return [c.to_dict() for c in self.commands.values() if not c.hidden]

    def help_text(self, topic: str | None = None) -> str:
        cmds = [c for c in self.commands.values() if not c.hidden and (topic is None or c.words[0] == topic)]
        if not cmds:
            raise CommandError("unknown_cmd", f"no commands under {topic!r}")
        # fits a narrow terminal (~70 columns): long usages put their help on the next line
        w = min(30, max(len(c.usage()) for c in cmds))
        lines = []
        for c in sorted(cmds, key=lambda c: c.name):
            u = c.usage()
            lines.append(f"{u:<{w}}  {c.help}" if len(u) <= w else f"{u}\n{'':<{w}}  {c.help}")
        return "\n".join(lines)
