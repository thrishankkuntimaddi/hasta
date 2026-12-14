"""The small camera window: you, mirrored, your hand traced, and Hasta in the corner."""

from __future__ import annotations

import time

import numpy as np

from hasta.companion import Lantern
from hasta.hand import CONNECTIONS, Hand

TITLE = "Hasta"
INK = (245, 240, 235)
DIM = (150, 150, 150)
ACCENT = (60, 170, 255)


class Window:
    def __init__(self, show: bool = True) -> None:
        import cv2

        self.cv2 = cv2
        self.show = show
        self.lantern = Lantern()
        self.caption = ""
        self._caption_until = 0.0
        self.status = ""
        self.gesture = ""
        self._flash = ""
        self._flash_until = 0.0
        if show:
            cv2.namedWindow(TITLE, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(TITLE, 640, 480)

    def say(self, text: str, seconds: float = 4.0) -> None:
        self.caption = text
        self._caption_until = time.monotonic() + seconds

    def flash(self, text: str) -> None:
        """A short label for what a gesture just did."""
        self._flash = text
        self._flash_until = time.monotonic() + 1.2

    def _text(self, img: np.ndarray, text: str, org: tuple[int, int], scale: float = 0.55,
              colour: tuple[int, int, int] = INK, thick: int = 1) -> None:  # fmt: skip
        cv2 = self.cv2
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)

    def _centered(self, img: np.ndarray, text: str, y: int, scale: float, colour=INK, thick: int = 2) -> None:  # noqa: ANN001
        (tw, _), _ = self.cv2.getTextSize(text, self.cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        self._text(img, text, ((img.shape[1] - tw) // 2, y), scale, colour, thick)

    def draw_hand(self, img: np.ndarray, hand: Hand, colour: tuple[int, int, int] = ACCENT) -> None:
        cv2 = self.cv2
        h, w = img.shape[:2]
        pts = [(int(p[0] * w), int(p[1] * h)) for p in hand.image]
        for a, b in CONNECTIONS:
            cv2.line(img, pts[a], pts[b], colour, 2, cv2.LINE_AA)
        for p in pts:
            cv2.circle(img, p, 3, INK, -1, cv2.LINE_AA)

    def frame(self, img: np.ndarray, hands: list[Hand], talk: float = 0.0,
              hud: list[str] | None = None, big: str = "", progress: float | None = None) -> int:  # fmt: skip
        """Draws one frame and returns the key pressed (or -1). Without a window, does nothing."""
        if not self.show:
            return -1
        cv2 = self.cv2
        now = time.monotonic()
        h, w = img.shape[:2]
        # Darken a little so the drawing reads on any background.
        img = cv2.convertScaleAbs(img, alpha=0.8, beta=0)
        for hand in hands:
            self.draw_hand(img, hand)
        look = None
        if hands:
            look = hands[0].image[9, :2] * np.array([w, h])
        self.lantern.draw(img, (58, 70), now, look, talk)

        cv2.rectangle(img, (0, h - 34), (w, h), (20, 20, 24), -1)
        self._text(img, self.status, (12, h - 12), 0.5, DIM)
        if self.gesture:
            (tw, _), _ = cv2.getTextSize(self.gesture, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            self._text(img, self.gesture, (w - tw - 12, h - 12), 0.55, ACCENT)
        if now < self._flash_until:
            self._centered(img, self._flash, h // 2 + 120, 0.9, ACCENT)
        if self.caption and now < self._caption_until:
            self._text(img, self.caption[:70], (120, 50), 0.55)
            if len(self.caption) > 70:
                self._text(img, self.caption[70:140], (120, 74), 0.55)
        for i, line in enumerate(hud or []):
            self._text(img, line, (120, 110 + i * 26), 0.6)
        if big:
            self._centered(img, big, h // 2 + 20, 2.4, ACCENT, 4)
        if progress is not None:
            cv2.rectangle(img, (40, h - 56), (w - 40, h - 46), (60, 60, 60), -1)
            cv2.rectangle(img, (40, h - 56), (40 + int((w - 80) * progress), h - 46), ACCENT, -1)
        cv2.imshow(TITLE, img)
        key = cv2.waitKey(1) & 0xFF
        # Closing the window counts as quitting.
        if cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
            return ord("q")
        return key

    def close(self) -> None:
        if self.show:
            self.cv2.destroyAllWindows()
            self.cv2.waitKey(1)
