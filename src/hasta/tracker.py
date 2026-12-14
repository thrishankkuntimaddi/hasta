"""The webcam, and MediaPipe finding hands in it. Nothing leaves the computer."""

from __future__ import annotations

import time

import numpy as np

from hasta.hand import Hand


class Camera:
    """The webcam, mirrored (your right hand on the right, like a mirror)."""

    def __init__(self, index: int = 0, width: int = 640, height: int = 480) -> None:
        import cv2

        self._cv2 = cv2
        self._cap = cv2.VideoCapture(index)
        if not self._cap.isOpened():
            raise RuntimeError(
                f"Couldn't open camera {index}. Is another app using it, or does this terminal "
                "need camera permission? (hasta doctor explains how.)"
            )
        # 640x480 is plenty for hand landmarks and keeps everything light.
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._cap.set(cv2.CAP_PROP_FPS, 30)

    def read(self) -> np.ndarray | None:
        ok, frame = self._cap.read()
        return self._cv2.flip(frame, 1) if ok else None

    def close(self) -> None:
        self._cap.release()


class HandTracker:
    def __init__(self, model_path: str, hands: int = 1) -> None:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=hands,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.5,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_ms = 0

    def detect(self, bgr: np.ndarray) -> list[Hand]:
        """Hands in a mirrored BGR frame (as the camera gives it)."""
        h, w = bgr.shape[:2]
        rgb = np.ascontiguousarray(bgr[:, :, ::-1])
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        # Timestamps must always increase.
        ms = max(int(time.monotonic() * 1000), self._last_ms + 1)
        self._last_ms = ms
        result = self._landmarker.detect_for_video(image, ms)
        hands = []
        for landmarks, sides in zip(result.hand_landmarks, result.handedness):
            image_pts = np.array([[p.x, p.y, p.z] for p in landmarks], dtype=float)
            pts = image_pts.copy()
            pts[:, 0] *= w / h  # true proportions: x in the same units as y
            pts[:, 2] *= w / h
            # The frame is mirrored, which is what MediaPipe's left/right labels assume.
            side = sides[0].category_name if sides else "Right"
            hands.append(Hand(pts, image_pts, side, sides[0].score if sides else 1.0))
        return hands

    def close(self) -> None:
        self._landmarker.close()


def pick(hands: list[Hand], last: np.ndarray | None) -> Hand | None:
    """The hand in charge: the one nearest where the last one was, so a second hand coming
    into view can't take over the pointer; otherwise your right hand."""
    if not hands:
        return None
    if last is not None and len(hands) > 1:
        return min(hands, key=lambda h: float(np.linalg.norm(h.wrist - last)))
    right = [h for h in hands if h.side == "Right"]
    return (right or hands)[0]
