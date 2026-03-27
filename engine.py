import cv2
import mediapipe as mp
import numpy as np
import math
import subprocess
import time
import logging
from dataclasses import dataclass, field
from typing import Optional

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# Tunable constants — all in one place
# ──────────────────────────────────────────────
CAMERA_INDEX       = 0
TARGET_FPS         = 30          # cap processing rate
DETECTION_CONF     = 0.7
TRACKING_CONF      = 0.6

VOL_DIST_MIN       = 30          # px  → 0 %
VOL_DIST_MAX       = 200         # px  → 100 %
VOL_CHANGE_THRESH  = 2           # % change needed to issue amixer call
VOL_CMD_INTERVAL   = 0.08        # s   minimum between amixer calls

PAUSE_DEBOUNCE     = 1.0         # s   between fist triggers

# HUD geometry
BAR_X, BAR_Y1, BAR_Y2 = 50, 150, 400
BAR_W              = 35          # bar width

# Landmark indices (MediaPipe canonical)
TIP   = [4, 8, 12, 16, 20]
PIP   = [3, 6, 10, 14, 18]      # IP for thumb, PIP for others


# ──────────────────────────────────────────────
# Pure helpers (no state, easily unit-tested)
# ──────────────────────────────────────────────

def fingers_up(lm_xy: np.ndarray, hand_label: str) -> list[int]:
    """
    Returns [thumb, index, middle, ring, pinky] as 0/1.
    lm_xy: (21, 2) float array of [x, y] in pixel coords.
    Thumb direction is flipped for left hand.
    """
    result = []
    # Thumb: compare tip vs IP joint on correct axis
    if hand_label == "Right":
        result.append(int(lm_xy[4, 0] > lm_xy[3, 0]))
    else:
        result.append(int(lm_xy[4, 0] < lm_xy[3, 0]))
    # Four fingers: tip higher (smaller y) than PIP
    for tip, pip in zip(TIP[1:], PIP[1:]):
        result.append(int(lm_xy[tip, 1] < lm_xy[pip, 1]))
    return result


def pinch_distance(lm_xy: np.ndarray, a: int, b: int) -> float:
    """Euclidean distance between two landmarks."""
    return float(np.linalg.norm(lm_xy[a] - lm_xy[b]))


def run_command(cmd: list[str]) -> bool:
    """Non-blocking fire-and-forget. Returns True on success."""
    try:
        subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except FileNotFoundError:
        log.warning("Command not found: %s", cmd[0])
        return False


def set_volume(percent: int) -> None:
    run_command(["amixer", "set", "Master", f"{percent}%"])


def toggle_play_pause() -> None:
    """Try playerctl first, fall back to xdotool."""
    if not run_command(["playerctl", "play-pause"]):
        run_command(["xdotool", "key", "space"])


# ──────────────────────────────────────────────
# Application state — isolated in a dataclass
# ──────────────────────────────────────────────

@dataclass
class EngineState:
    vol_pct: int            = 50
    last_sent_vol: int      = 50
    last_vol_cmd_t: float   = 0.0
    last_pause_t: float     = 0.0
    mode: str               = "IDLE"
    mode_color: tuple       = field(default=(0, 0, 255))


# ──────────────────────────────────────────────
# Main engine
# ──────────────────────────────────────────────

class HandEngine:
    def __init__(self) -> None:
        mp_hands = mp.solutions.hands
        self.hands = mp_hands.Hands(
            max_num_hands=1,
            min_detection_confidence=DETECTION_CONF,
            min_tracking_confidence=TRACKING_CONF,
        )
        self.draw_utils = mp.solutions.drawing_utils
        self.connections = mp_hands.HAND_CONNECTIONS
        self.state = EngineState()
        self._frame_interval = 1.0 / TARGET_FPS

    # ── per-frame gesture logic ───────────────

    def _process_hand(
        self,
        lm_xy: np.ndarray,
        hand_label: str,
        now: float,
    ) -> None:
        st = self.state
        fingers = fingers_up(lm_xy, hand_label)

        # ── VOLUME: V sign (index+middle extended, ring+pinky down) ──────
        if fingers == [0, 1, 1, 0, 0]:
            st.mode = "VOLUME"
            st.mode_color = (0, 255, 0)

            dist = pinch_distance(lm_xy, 4, 8)
            st.vol_pct = int(np.interp(dist, [VOL_DIST_MIN, VOL_DIST_MAX], [0, 100]))

            delta = abs(st.vol_pct - st.last_sent_vol)
            time_ok = (now - st.last_vol_cmd_t) >= VOL_CMD_INTERVAL
            if delta >= VOL_CHANGE_THRESH and time_ok:
                set_volume(st.vol_pct)
                st.last_sent_vol = st.vol_pct
                st.last_vol_cmd_t = now

        # ── PAUSE/PLAY: open palm (all fingers extended) ──────────
        elif fingers == [1, 1, 1, 1, 1]:
            st.mode = "PAUSE/PLAY"
            st.mode_color = (255, 0, 255)
            if (now - st.last_pause_t) >= PAUSE_DEBOUNCE:
                toggle_play_pause()
                st.last_pause_t = now
                log.info("Toggled pause/play")

        else:
            st.mode = "IDLE"
            st.mode_color = (0, 0, 255)

    # ── HUD drawing (pure rendering, no logic) ─

    def _draw_hud(self, img: np.ndarray) -> None:
        h, w = img.shape[:2]
        st = self.state

        # Mode badge
        cv2.rectangle(img, (w - 260, 20), (w - 20, 70), (50, 50, 50), cv2.FILLED)
        cv2.putText(img, f"MODE: {st.mode}", (w - 245, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, st.mode_color, 2)

        # Volume bar background
        cv2.rectangle(img, (BAR_X, BAR_Y1), (BAR_X + BAR_W, BAR_Y2),
                      (200, 200, 200), 3)
        # Fill proportional to volume
        fill_y = int(np.interp(st.vol_pct, [0, 100], [BAR_Y2, BAR_Y1]))
        cv2.rectangle(img, (BAR_X, fill_y), (BAR_X + BAR_W, BAR_Y2),
                      (255, 80, 20), cv2.FILLED)
        cv2.putText(img, f"{st.vol_pct}%", (BAR_X - 5, BAR_Y2 + 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 80, 20), 2)

    # ── main loop ────────────────────────────

    def run(self) -> None:
        cap = cv2.VideoCapture(CAMERA_INDEX)
        if not cap.isOpened():
            log.error("Cannot open camera %d", CAMERA_INDEX)
            return

        log.info("Engine ON — V-Sign=Volume | Open-Palm=Pause/Play | q=quit")
        next_frame = time.monotonic()

        while True:
            # Soft FPS cap — skip processing if ahead of schedule
            now = time.monotonic()
            if now < next_frame:
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                continue
            next_frame = now + self._frame_interval

            ok, img = cap.read()
            if not ok:
                log.warning("Frame read failed — retrying")
                continue

            img = cv2.flip(img, 1)
            h, w = img.shape[:2]

            # Convert once; reuse
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            results = self.hands.process(rgb)

            # Reset mode each frame (will be set by gesture logic if active)
            self.state.mode = "IDLE"
            self.state.mode_color = (0, 0, 255)

            if results.multi_hand_landmarks and results.multi_handedness:
                for hand_lms, handedness in zip(
                    results.multi_hand_landmarks, results.multi_handedness
                ):
                    self.draw_utils.draw_landmarks(img, hand_lms, self.connections)

                    # Build (21, 2) pixel array — one allocation, no Python loop
                    lm_xy = np.array(
                        [[lm.x * w, lm.y * h] for lm in hand_lms.landmark],
                        dtype=np.float32,
                    )
                    hand_label = handedness.classification[0].label  # "Left"/"Right"
                    self._process_hand(lm_xy, hand_label, now)

                    # Draw pinch line in volume mode
                    if self.state.mode == "VOLUME":
                        p1 = tuple(lm_xy[4].astype(int))
                        p2 = tuple(lm_xy[8].astype(int))
                        cv2.line(img, p1, p2, self.state.mode_color, 3)

            self._draw_hud(img)
            cv2.imshow("Vision Engine", img)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()
        log.info("Engine OFF")


if __name__ == "__main__":
    HandEngine().run()