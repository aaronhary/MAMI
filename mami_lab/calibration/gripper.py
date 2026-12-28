"""The gripper's own motor finds its closed and its open position: buttons move it, slowly or fast, as long as they are
held, and the place where it is gets marked as closed or open.

The servo never gets a goal more than a few degrees ahead of where it is, at a limited force: whatever fails (the app,
the network, the cable), it stops there. Every press has to be repeated within HOLD_S, or it counts as let go. At an
end stop it stops pushing. Positions are counted in encoder steps through any number of the encoder's turns; the servo
is homed anew before it reaches the encoder's end, so the gripper may start anywhere.
"""

from __future__ import annotations

import time

from mami_lab.robots.arm import ENCODER_STEPS, ArmError

SLOW_DEG_S, FAST_DEG_S = 10.0, 90.0
HOLD_S = 0.3
AHEAD_DEG = (8.0, 20.0)  # slow, fast: the goal is no further ahead
STUCK_S = 0.4  # pushing without progress for that long: an end stop, or something in between
EDGE = 300  # steps from the encoder's end: homed anew
MIN_DEG, MAX_DEG = 30.0, 345.0  # what counts as a gripper's travel

STEP = ENCODER_STEPS / 360


class GripperJog:
    """`press` and `mark` from any thread; `tick` on the control thread, which owns the serial port."""

    def __init__(self, arm):
        self.arm = arm
        self.x: float | None = None  # where the servo is, steps
        self.lo = self.hi = 0.0  # how far it has been
        self.base = 0  # x - what the encoder reads
        self.on = False  # the motor holds or moves
        self.used = False  # moved by its motor at all: then both ends have to be marked
        self.closes = 1  # the encoder's direction that closes: up on the MAMI's parallel gripper; `swap` turns it round
        self.ends: dict[str, float] = {}  # closed / open -> x
        self.stopped: int = 0  # stands at an end stop in this direction (-1 closing, 1 opening)
        self._want: tuple[int, bool, float] = (0, False, 0.0)  # direction, fast, until
        self._moving = 0
        self._goal = 0.0
        self._best, self._best_t = 0.0, 0.0

    # ---- from the UI
    def press(self, direction: int, fast: bool) -> None:
        self._want = (max(-1, min(1, int(direction))), bool(fast), time.monotonic() + HOLD_S)

    def mark(self, end: str) -> None:
        if end not in ("closed", "open"):
            raise ArmError("closed or open")
        if self.x is None:
            raise ArmError("the gripper's position is not known yet")
        if self._moving:
            raise ArmError("let the gripper stop first")
        self.ends[end] = self.x

    def swap(self) -> None:
        """The buttons turn the motor the other way round."""
        self._want = (0, False, 0.0)
        self.closes = -self.closes
        self.stopped = 0

    # ---- on the control thread
    def tick(self, raw: int, now: float, dt: float, stop: bool = False) -> None:
        """raw: what the encoder reads. stop: an e-stop is on."""
        self._see(raw)
        d, fast, until = self._want
        if stop or now > until:
            d = 0
        if stop:
            if self.on:
                self.arm.grip_off()
                self.on = False
            self._moving = 0
            return
        if d == 0 or d == self.stopped:
            if self._moving:
                self._moving = 0
                self._send(self.x)
            if d == 0:
                self.stopped = 0
            return
        if not self.on:
            self.arm.grip_on()
            self.on = self.used = True
        way = d * -self.closes  # opening goes the other way than closing
        if self._moving != d:
            self._moving, self._goal, self._best, self._best_t = d, self.x, self.x, now
        ahead = AHEAD_DEG[fast] * STEP
        if (self.x - self._best) * way > 3 or abs(self._goal - self.x) < 0.9 * ahead:  # moves, or not pushing yet
            self._best, self._best_t = max(self._best * way, self.x * way) * way, now
        elif now - self._best_t > STUCK_S:
            self.stopped, self._moving = d, 0
            self._send(self.x)
            return
        self._goal += way * (FAST_DEG_S if fast else SLOW_DEG_S) * STEP * min(dt, 0.1)
        self._goal = max(self.x - ahead, min(self.x + ahead, self._goal))
        self._send(self._goal)

    def _see(self, raw: int) -> None:
        if self.x is None:
            self.x = self.lo = self.hi = float(raw)
            return
        d = raw + self.base - self.x
        turns = round(d / ENCODER_STEPS)  # it went past the encoder's end
        self.base -= turns * ENCODER_STEPS
        self.x = float(raw + self.base)
        self.lo, self.hi = min(self.lo, self.x), max(self.hi, self.x)

    def _send(self, x: float) -> None:
        if not EDGE <= x - self.base <= ENCODER_STEPS - EDGE:
            before, after = self.arm.grip_home()
            self._see(before)
            self.base += before - after
            self.arm.grip_on()
        self.arm.grip_goal(round(max(0, min(ENCODER_STEPS - 1, x - self.base))))

    # ---- the result
    def span(self) -> tuple[float, float] | None:
        """(closed, open), or None while they are not known: marked, or, moved by hand alone, how far it went."""
        if self.used or self.ends:
            return (self.ends["closed"], self.ends["open"]) if len(self.ends) == 2 else None
        if self.x is None:
            return None
        return (self.hi, self.lo) if self.closes > 0 else (self.lo, self.hi)

    def why_not(self) -> str | None:
        s = self.span()
        if s is None:
            missing = [e for e in ("closed", "open") if e not in self.ends]
            return f"gripper: {' and '.join(missing)} not set"
        deg = abs(s[1] - s[0]) / STEP
        if deg < MIN_DEG:
            return f"gripper: closed and open are only {deg:.0f} degrees apart"
        if deg > MAX_DEG:
            return f"gripper: closed and open are {deg:.0f} degrees apart, a servo has less than a turn"
        return None

    def calibration(self) -> dict:
        """For the servo, its travel in the middle of the encoder: homing offset, range, turned round, and what the
        encoder has to read then."""
        closed, opened = self.span()
        lo, hi = round(min(closed, opened)), round(max(closed, opened))
        mid = (lo + hi) // 2
        home = self.arm.grip_homing - self.base + mid - (ENCODER_STEPS // 2 - 1)  # the encoder reads: turned - homing
        home = (home + ENCODER_STEPS // 2) % ENCODER_STEPS - ENCODER_STEPS // 2
        shift = ENCODER_STEPS // 2 - 1 - mid
        if home == -ENCODER_STEPS // 2:  # the servo stores up to 2047
            home, shift = home + 1, shift - 1
        return {
            "homing": home,
            "min": lo + shift,
            "max": hi + shift,
            "inverted": closed > opened,
            "now": round(self.x) + shift,
        }

    def status(self) -> dict:
        s = self.span()
        return {
            "now": self.x,
            "lo": self.lo,
            "hi": self.hi,
            "closed": self.ends.get("closed"),
            "open": self.ends.get("open"),
            "moving": self._moving,
            "stopped": self.stopped,
            "swapped": self.closes > 0,
            "travel_deg": None if s is None else round(abs(s[1] - s[0]) / STEP),
            "done": self.why_not() is None,
        }
