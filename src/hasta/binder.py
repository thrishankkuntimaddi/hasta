"""Which action an event sets off.

A gesture can do different things when shown (`fist`), held still (`fist:hold`) or swiped
(`open:swipe-left`). When a gesture has a hold or swipe binding as well as a plain one, the
plain one waits until you let go, and only fires if nothing else did: a quick show is a tap.
"""

from __future__ import annotations

from hasta.actions import Action, parse
from hasta.recognizer import Event


class Binder:
    def __init__(self, bindings: dict[str, str], hold_seconds: float = 0.8) -> None:
        self.hold_seconds = hold_seconds
        self.actions: dict[str, Action] = {t: parse(a) for t, a in bindings.items()}
        self._used: set[str] = set()  # gestures whose hold or swipe already fired

    def pointer_gestures(self) -> set[str]:
        return {t for t, a in self.actions.items() if a.kind == "pointer" and ":" not in t}

    def _has_more(self, gesture: str) -> bool:
        return any(t.startswith(gesture + ":") for t in self.actions)

    def handle(self, event: Event) -> Action | None:
        g = event.gesture
        if event.kind == "start":
            self._used.discard(g)
            action = self.actions.get(g)
            if action and action.kind != "pointer" and not self._has_more(g):
                return action
            return None
        if event.kind in ("hold", "swipe"):
            action = self.actions.get(event.trigger)
            if action:
                self._used.add(g)
            return action
        if event.kind == "end":
            action = self.actions.get(g)
            tapped = g not in self._used and event.held < self.hold_seconds
            self._used.discard(g)
            if action and action.kind != "pointer" and self._has_more(g) and tapped:
                return action
        return None
