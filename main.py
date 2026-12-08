# ==============================================================================
# WAVE - MULTIMODAL CAMERA-FIRST PRESENTATION CONTROLLER
# ==============================================================================
import cv2
import mediapipe as mp
import numpy as np
import torch
import json
import csv
import time
import math
import os
import sys
import re
import queue
import uuid
import html as html_mod
import webbrowser
import ctypes
import threading
import tkinter as tk
from dataclasses import dataclass, field, asdict
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog
from PIL import Image, ImageTk, ImageDraw, ImageFont, ImageGrab
from collections import deque
from pynput.keyboard import Key, Controller as KeyController
from pynput.mouse import Controller as MouseController
from calibration_panel import CalibrationPanel
from error_handler import ErrorHandler
from personalization import PersonalizationEngine



cv2.setUseOptimized(True)
torch.set_num_threads(2)

try:
    import pyautogui
    pyautogui.FAILSAFE = False
    pyautogui.PAUSE = 0.0
    HAS_PYAUTOGUI = True
except ImportError:
    HAS_PYAUTOGUI = False

try:
    import speech_recognition as sr
    HAS_SPEECH_RECOG = True
except ImportError:
    HAS_SPEECH_RECOG = False

try:
    from faster_whisper import WhisperModel
    HAS_WHISPER_AI = True
except ImportError:
    HAS_WHISPER_AI = False


def get_bundle_dir() -> Path:
    """Returns bundled resource folder (PyInstaller _MEIPASS or script directory)."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parent


def get_runtime_dir() -> Path:
    """Returns writable directory next to executable/script for configs, logs, and sessions."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


BUNDLE_DIR = get_bundle_dir()
RUNTIME_DIR = get_runtime_dir()

CONFIG_FILE = str(RUNTIME_DIR / "config.json")
MODEL_FILE = str(BUNDLE_DIR / "models" / "gesture_mlp.pth")
LIVE_LOG_FILE = str(RUNTIME_DIR / "results" / "live_60s_fps_latency_log.csv")
VOICE_NOTES_FILE = str(RUNTIME_DIR / "results" / "presentation_voice_notes.txt")
SHARED_HANDOUT_HTML = str(RUNTIME_DIR / "results" / "WAVE_Shared_Lecture_Notes.html")
SHARED_HANDOUT_MD = str(RUNTIME_DIR / "results" / "WAVE_Shared_Lecture_Notes.md")
SNAPSHOT_DIR = str(RUNTIME_DIR / "results" / "slide_snapshots")
SESSIONS_DIR = str(RUNTIME_DIR / "results" / "sessions")


# ==============================================================================
# 0. HIGH-SPEED THREADED WEBCAM STREAM (CAMERA CAPTURE SECTION)
# ==============================================================================
class ThreadedCameraStream:
    def __init__(self, src=0, width=640, height=480, start_enabled=True):
        self.src = src
        self.width = width
        self.height = height
        self.cap = None
        self.is_cam_enabled = bool(start_enabled)

        self.ret = False
        self.frame = None
        self.frame_id = 0
        self.measured_cam_fps = 0.0
        self._last_cam_time = time.perf_counter()
        self._open_lock = threading.Lock()

        self.personalization_engine = PersonalizationEngine()
        self.failure_log = {"too_fast": 0, "low_confidence": 0, "no_hand": 0}

        self.lock = threading.Lock()
        self.running = True

        if self.is_cam_enabled:
            self._open_hardware_camera()

        self.thread = threading.Thread(target=self._reader_loop, daemon=True)
        self.thread.start()

    def _open_hardware_camera(self):
        if not self._open_lock.acquire(blocking=False):
            return
        try:
            if self.cap is not None:
                try:
                    self.cap.release()
                except Exception:
                    pass

            cap = cv2.VideoCapture(self.src)
            if not cap.isOpened() and os.name == "nt":
                cap = cv2.VideoCapture(self.src, cv2.CAP_DSHOW)

            mjpg = cv2.VideoWriter_fourcc(*"MJPG")
            cap.set(cv2.CAP_PROP_FOURCC, mjpg)
            cap.set(cv2.CAP_PROP_FPS, 60)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            ret, first_frame = cap.read()
            with self.lock:
                self.cap = cap
                self.ret = bool(ret and first_frame is not None)
                self.frame = cv2.flip(first_frame, 1) if self.ret else None
                self.measured_cam_fps = 30.0 if self.ret else 0.0
                self._last_cam_time = time.perf_counter()
        except Exception:
            pass
        finally:
            self._open_lock.release()

    def set_camera_enabled(self, enabled):
        enabled = bool(enabled)
        if enabled == self.is_cam_enabled:
            return
        self.is_cam_enabled = enabled
        if not enabled:
            with self.lock:
                self.ret = False
                self.frame = None
                self.measured_cam_fps = 0.0
                if self.cap is not None:
                    try:
                        self.cap.release()
                    except Exception:
                        pass
                    self.cap = None
        else:
            threading.Thread(target=self._open_hardware_camera, daemon=True).start()

    def _reader_loop(self):
        consecutive_failures = 0
        while self.running:
            if not self.is_cam_enabled or self.cap is None or not self.cap.isOpened():
                time.sleep(0.02)
                continue
            try:
                ret, raw = self.cap.read()
            except Exception:
                ret, raw = False, None

            if ret and raw is not None and self.is_cam_enabled:
                consecutive_failures = 0
                now = time.perf_counter()
                dt = max(now - self._last_cam_time, 1e-4)
                self._last_cam_time = now
                inst_fps = min(1.0 / dt, 60.0)
                flipped = cv2.flip(raw, 1)
                with self.lock:
                    self.ret = True
                    self.frame = flipped
                    self.frame_id += 1
                    self.measured_cam_fps = 0.82 * self.measured_cam_fps + 0.18 * inst_fps
            else:
                consecutive_failures += 1
                if consecutive_failures > 60 and self.is_cam_enabled:
                    consecutive_failures = 0
                    self._open_hardware_camera()
                else:
                    time.sleep(0.004)

    def read(self):
        with self.lock:
            if not self.is_cam_enabled or self.frame is None:
                return False, None, self.frame_id, 0.0
            return self.ret, self.frame, self.frame_id, self.measured_cam_fps

    def release(self):
        self.running = False
        self.is_cam_enabled = False
        with self.lock:
            if self.cap is not None:
                try:
                    self.cap.release()
                except Exception:
                    pass
                self.cap = None


# ==============================================================================
# 0B. DEDICATED ASYNC MEDIAPIPE HAND TRACKER (LANDMARK EXTRACTION SECTION)
# ==============================================================================
class AsyncMediaPipeTracker:
    def __init__(self, cam_stream, config_getter):
        self.cam_stream = cam_stream
        self.config_getter = config_getter
        self.mp_hands = mp.solutions.hands
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        self.lock = threading.Lock()
        self.latest_landmarks = None
        self.latest_hand_score = 0.0
        self.latest_infer_ms = 5.5
        self.latest_second_hand_ignored = False
        self.last_cam_id = -1

        self._primary_anchor = None  # (wrist_x, wrist_y, palm_scale, last_seen_ts)
        self._max_anchor_jump = 0.34
        self._anchor_ttl_sec = 0.65

        cfg = self.config_getter()
        self._active_complexity = int(cfg.get("model_complexity", 0))
        self._active_conf = float(np.clip(cfg.get("min_detection_confidence", 0.60), 0.40, 0.95))
        self.hands = self._create_hands(self._active_complexity, self._active_conf)

        self.running = True
        self.thread = threading.Thread(target=self._worker_loop, daemon=True)
        self.thread.start()

    def _create_hands(self, complexity, min_det):
        return self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            model_complexity=int(complexity),
            min_detection_confidence=float(min_det),
            min_tracking_confidence=0.50
        )

    def _apply_clahe(self, bgr):
        ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = cv2.split(ycrcb)
        y_eq = self.clahe.apply(y)
        return cv2.cvtColor(cv2.merge((y_eq, cr, cb)), cv2.COLOR_YCrCb2BGR)

    @staticmethod
    def _extract_hand_anchor(hand_lms):
        wrist = hand_lms.landmark[0]
        middle_mcp = hand_lms.landmark[9]
        palm_scale = max(math.hypot(middle_mcp.x - wrist.x, middle_mcp.y - wrist.y), 1e-4)
        return float(wrist.x), float(wrist.y), float(palm_scale)

    def reset_primary_hand_lock(self):
        with self.lock:
            self._primary_anchor = None
            self.latest_second_hand_ignored = False

    def _select_primary_hand(self, multi_hand_landmarks, multi_handedness, now_ts):
        candidates = []
        for idx, hand_lms in enumerate(multi_hand_landmarks):
            score = (
                float(multi_handedness[idx].classification[0].score)
                if multi_handedness and idx < len(multi_handedness) and multi_handedness[idx].classification
                else 0.90
            )
            if score >= 0.72:
                wx, wy, pscale = self._extract_hand_anchor(hand_lms)
                candidates.append((hand_lms, score, wx, wy, pscale))

        if not candidates:
            if self._primary_anchor is not None and (now_ts - self._primary_anchor[3]) > self._anchor_ttl_sec:
                self._primary_anchor = None
            return None, 0.0, False

        second_ignored = len(candidates) > 1

        if self._primary_anchor is not None and (now_ts - self._primary_anchor[3]) <= self._anchor_ttl_sec:
            ax, ay, ascale, _ = self._primary_anchor

            def _match_cost(item):
                _, _, wx, wy, pscale = item
                pos_dist = math.hypot(wx - ax, wy - ay)
                scale_diff = abs(pscale - ascale) / max(ascale, 1e-4)
                return pos_dist + 0.12 * min(scale_diff, 1.5)

            best = min(candidates, key=_match_cost)
            _, b_score, b_wx, b_wy, b_pscale = best
            if math.hypot(b_wx - ax, b_wy - ay) <= self._max_anchor_jump:
                self._primary_anchor = (b_wx, b_wy, b_pscale, now_ts)
                return best[0], b_score, second_ignored

        best = max(candidates, key=lambda c: c[4])
        self._primary_anchor = (best[2], best[3], best[4], now_ts)
        return best[0], best[1], second_ignored

    def _worker_loop(self):
        freq = cv2.getTickFrequency()
        while self.running:
            ret, frame, fid, _ = self.cam_stream.read()
            if not ret or frame is None or fid == self.last_cam_id:
                time.sleep(0.002)
                continue

            self.last_cam_id = fid
            cfg = self.config_getter()
            comp = int(cfg.get("model_complexity", 0))
            conf = float(np.clip(cfg.get("min_detection_confidence", 0.60), 0.40, 0.95))

            if comp != self._active_complexity or abs(conf - self._active_conf) >= 0.04:
                try:
                    self.hands.close()
                except Exception:
                    pass
                self._active_complexity = comp
                self._active_conf = conf
                self.hands = self._create_hands(comp, conf)

            t0 = cv2.getTickCount()
            # 384x288 resolution processes in ~4.5ms on CPU and reduces motion blur artifacts!
            small = cv2.resize(frame, (384, 288), interpolation=cv2.INTER_LINEAR)
            small = self._adjust_lighting(
                small,
                sensitivity=cfg.get("lighting_sensitivity", 0.50),
                auto_light=cfg.get("enable_auto_lighting_optional", False)
            )
            target_sz = (640, 480) if comp >= 1 else (512, 384)
            small = cv2.resize(frame, target_sz, interpolation=cv2.INTER_LINEAR)
            if cfg.get("low_light_clahe", False):
                small = self._apply_clahe(small)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False

            try:
                results = self.hands.process(rgb)
            except Exception:
                results = None

            infer_ms = ((cv2.getTickCount() - t0) / freq) * 1000.0
            now_ts = time.perf_counter()

            with self.lock:
                self.latest_infer_ms = 0.80 * self.latest_infer_ms + 0.20 * infer_ms
                if results and results.multi_hand_landmarks:
                    chosen_lms, chosen_score, second_ignored = self._select_primary_hand(
                        results.multi_hand_landmarks,
                        getattr(results, "multi_handedness", None),
                        now_ts,
                    )
                    self.latest_landmarks = chosen_lms
                    self.latest_hand_score = chosen_score
                    self.latest_second_hand_ignored = second_ignored
                else:
                    if self._primary_anchor is not None and (now_ts - self._primary_anchor[3]) > self._anchor_ttl_sec:
                        self._primary_anchor = None
                    self.latest_landmarks = None
                    self.latest_hand_score = 0.0
                    self.latest_second_hand_ignored = False

    def get_latest(self):
        with self.lock:
            return self.latest_landmarks, self.latest_hand_score, self.latest_infer_ms

    def get_tracking_state(self):
        with self.lock:
            return (
                self.latest_landmarks,
                self.latest_hand_score,
                self.latest_infer_ms,
                self.latest_second_hand_ignored,
            )

    def close(self):
        self.running = False
        try:
            self.hands.close()
        except Exception:
            pass

    @staticmethod
    def apply_lighting_calibration(bgr, sensitivity=0.50, auto_light=False):
        img = bgr
        if auto_light:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            mean_lum = max(float(np.mean(gray)), 1.0)
            gamma = float(np.clip(math.log(128.0 / 255.0) / math.log(mean_lum / 255.0), 0.55, 1.85))
            inv_gamma = 1.0 / gamma
            table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)], dtype=np.uint8)
            img = cv2.LUT(img, table)

        delta = (float(sensitivity) - 0.50) * 140.0
        if abs(delta) >= 2.0:
            img = cv2.convertScaleAbs(img, alpha=1.0, beta=delta)
        return img

    @staticmethod
    def _adjust_lighting(bgr, sensitivity=0.50, auto_light=False):
        img = bgr
        if auto_light:
            # Target mean luminance ~128 using adaptive gamma correction
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            mean_lum = max(float(np.mean(gray)), 1.0)
            gamma = float(np.clip(math.log(128.0 / 255.0) / math.log(mean_lum / 255.0), 0.55, 1.85))
            inv_gamma = 1.0 / gamma
            table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)], dtype=np.uint8)
            img = cv2.LUT(img, table)

        # sensitivity: 0.50 = neutral, <0.50 dims bright rooms, >0.50 brightens dark rooms
        delta = (float(sensitivity) - 0.50) * 140.0
        if abs(delta) >= 2.0:
            img = cv2.convertScaleAbs(img, alpha=1.0, beta=delta)
        return img

# ==============================================================================
# 0C. PRESENTATION WINDOW, SLIDE, PICTURE CAPTURE & FIFO BOOKMARK QUEUE
# ==============================================================================
class SlideContextTracker:
    PRESENTATION_KEYWORDS = (
        "canva", "powerpoint", "google slides", "- slides", "keynote",
        "pitch", "prezi", "zoho show", "onlyoffice", "figma",
        ".pptx", ".ppt", ".pdf", ".odp", "impress", "wps"
    )
    IGNORE_KEYWORDS = (
        "youtube", "spotify", "netflix", "discord", "whatsapp",
        "visual studio code", "wave -", "gemini", "chatgpt", "claude"
    )

    def __init__(self):
        self.current_slide = 1
        self.deck_title = "WAVE Presentation"
        self.slide_title = "Slide 1"
        self.bookmark_queue: deque[int] = deque()

    def enqueue_bookmark_slide(self, slide_num: int | None = None) -> int:
        target = max(1, int(slide_num if slide_num is not None else self.current_slide))
        if target not in self.bookmark_queue:
            self.bookmark_queue.append(target)
        return target

    def remove_bookmark_slide(self, slide_num: int | None = None) -> int | None:
        target = max(1, int(slide_num if slide_num is not None else self.current_slide))
        if target in self.bookmark_queue:
            self.bookmark_queue.remove(target)
            return target
        return None

    def pop_next_bookmark_slide(self) -> int | None:
        if not self.bookmark_queue:
            return None
        return self.bookmark_queue.popleft()

    def peek_next_bookmark_slide(self) -> int | None:
        return self.bookmark_queue[0] if self.bookmark_queue else None

    def advance_slide(self, delta=1):
        self.current_slide = max(1, self.current_slide + int(delta))
        self.slide_title = f"Slide {self.current_slide}"

    def set_slide(self, slide_num):
        self.current_slide = max(1, int(slide_num))
        self.slide_title = f"Slide {self.current_slide}"

    @classmethod
    def find_open_presentation_window(cls):
        if os.name != "nt":
            return None, ""
        found = []
        try:
            EnumWindows = ctypes.windll.user32.EnumWindows
            EnumWindowsProc = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
            GetWindowTextW = ctypes.windll.user32.GetWindowTextW
            GetWindowTextLengthW = ctypes.windll.user32.GetWindowTextLengthW
            IsWindowVisible = ctypes.windll.user32.IsWindowVisible

            def _cb(hwnd, lParam):
                if IsWindowVisible(hwnd):
                    length = GetWindowTextLengthW(hwnd)
                    if length > 0:
                        buf = ctypes.create_unicode_buffer(length + 1)
                        GetWindowTextW(hwnd, buf, length + 1)
                        found.append((hwnd, buf.value))
                return True

            EnumWindows(EnumWindowsProc(_cb), 0)
        except Exception:
            pass

        for hwnd, t in found:
            low = t.lower()
            if any(ig in low for ig in cls.IGNORE_KEYWORDS):
                continue
            if any(pk in low for pk in cls.PRESENTATION_KEYWORDS):
                return hwnd, t
        return None, ""

    @classmethod
    def get_presentation_window_rect(cls):
        if os.name != "nt":
            return None
        try:
            hwnd, _ = cls.find_open_presentation_window()
            if not hwnd:
                return None

            class RECT(ctypes.Structure):
                _fields_ = [
                    ("left", ctypes.c_long),
                    ("top", ctypes.c_long),
                    ("right", ctypes.c_long),
                    ("bottom", ctypes.c_long),
                ]

            rect = RECT()
            if ctypes.windll.user32.GetWindowRect(hwnd, ctypes.byref(rect)):
                w = rect.right - rect.left
                h = rect.bottom - rect.top
                if w >= 120 and h >= 90:
                    return [int(rect.left), int(rect.top), int(rect.right), int(rect.bottom)]
        except Exception:
            pass
        return None

    @classmethod
    def capture_current_slide_picture(cls, slide_num: int, label: str = "SLIDE") -> str | None:
        try:
            os.makedirs(SNAPSHOT_DIR, exist_ok=True)
            stamp_file = time.strftime("%Y%m%d_%H%M%S")
            safe_lbl = re.sub(r"[^A-Za-z0-9_-]+", "_", (label or "SLIDE").upper())
            filepath = os.path.join(SNAPSHOT_DIR, f"slide_{int(slide_num)}_{safe_lbl}_{stamp_file}.png")
            rect = cls.get_presentation_window_rect()
            if rect:
                grabbed = ImageGrab.grab(bbox=tuple(rect))
            else:
                grabbed = ImageGrab.grab()
            grabbed.save(filepath, "PNG")
            return filepath
        except Exception as e:
            print(f"[WARN] Slide picture capture skipped: {e}")
            return None

    def get_live_slide_info(self, active_window_title=""):
        _, pres_win = self.find_open_presentation_window()
        if not pres_win and active_window_title:
            low = active_window_title.lower()
            if not any(ig in low for ig in self.IGNORE_KEYWORDS):
                if any(pk in low for pk in self.PRESENTATION_KEYWORDS):
                    pres_win = active_window_title

        if pres_win:
            cleaned = re.sub(
                r"\s*[-–|]\s*(Google Chrome|Microsoft Edge|Mozilla Firefox|Brave|Canva|Google Slides|PowerPoint|WPS Office|Adobe Acrobat).*$",
                "", pres_win, flags=re.IGNORECASE
            ).strip()
            if cleaned:
                self.deck_title = cleaned

        return self.current_slide, self.deck_title, self.slide_title

# ==============================================================================
# 0D. TRACEABLE SLIDE SESSION LOG, STARRED SLIDES & Q&A PARKING LOT SECTION
# ==============================================================================
@dataclass
class SpokenSlideSegment:
    segment_id: str
    slide_number: int
    timestamp: str
    raw_text: str
    clean_text: str
    seq: int = 0


@dataclass
class ParkedQAItem:
    qa_id: str
    slide_number: int
    timestamp: str
    question_text: str
    seq: int = 0


@dataclass
class SlideTraceEntry:
    slide_number: int
    starred: bool = False
    starred_at: str = ""
    starred_seq: int = 0
    segments: list[SpokenSlideSegment] = field(default_factory=list)
    snapshots: list[dict] = field(default_factory=list)
    qa_items: list[ParkedQAItem] = field(default_factory=list)


class TraceableSlideKnowledgeBase:
    """Thread-safe, local-first store tracing spoken lines per slide,
    starred slides, slide-linked Q&A parking lot items, and slide/ink images."""

    FILLER_PATTERN = re.compile(
        r"\b(um+|uh+|er+|ah+|like|you know|basically|sort of|kind of|so yeah|okay so)\b",
        flags=re.IGNORECASE,
    )

    def __init__(self, session_root: str = SESSIONS_DIR, deck_title: str = "WAVE Presentation"):
        self.lock = threading.Lock()
        self.session_id = f"{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        self.deck_title = deck_title
        self.session_dir = Path(session_root) / self.session_id
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.json_path = self.session_dir / "traceable_slide_notes.json"
        self.slides: dict[int, SlideTraceEntry] = {}
        self._event_seq = 0

    def _next_seq_unlocked(self) -> int:
        self._event_seq += 1
        return self._event_seq

    def set_deck_title(self, title: str):
        clean = (title or "").strip()
        if not clean:
            return
        with self.lock:
            self.deck_title = clean
            self._persist_unlocked()

    @classmethod
    def clean_speech_text(cls, raw_text: str) -> str:
        if not raw_text:
            return ""
        txt = cls.FILLER_PATTERN.sub(" ", str(raw_text))
        txt = re.sub(r"\s+([,.!?])", r"\1", txt)
        txt = re.sub(r"\s+", " ", txt).strip(" ,")
        if not txt:
            return ""
        txt = txt[0].upper() + txt[1:]
        if txt[-1] not in ".!?":
            txt += "."
        return txt

    def _get_or_create_slide_unlocked(self, slide_number: int) -> SlideTraceEntry:
        s_num = max(1, int(slide_number))
        if s_num not in self.slides:
            self.slides[s_num] = SlideTraceEntry(slide_number=s_num)
        return self.slides[s_num]

    def record_spoken_segment(self, slide_number: int, raw_text: str, timestamp: str | None = None) -> SpokenSlideSegment | None:
        cleaned = self.clean_speech_text(raw_text)
        if not cleaned:
            return None
        with self.lock:
            entry = self._get_or_create_slide_unlocked(slide_number)
            seg = SpokenSlideSegment(
                segment_id=f"seg_{uuid.uuid4().hex[:8]}",
                slide_number=entry.slide_number,
                timestamp=timestamp or time.strftime("%H:%M:%S"),
                raw_text=str(raw_text).strip(),
                clean_text=cleaned,
                seq=self._next_seq_unlocked(),
            )
            entry.segments.append(seg)
            self._persist_unlocked()
            return seg

    def record_parked_qa(self, slide_number: int, question_text: str, timestamp: str | None = None) -> ParkedQAItem | None:
        cleaned = self.clean_speech_text(question_text)
        if not cleaned:
            return None
        with self.lock:
            entry = self._get_or_create_slide_unlocked(slide_number)
            qa = ParkedQAItem(
                qa_id=f"qa_{uuid.uuid4().hex[:8]}",
                slide_number=entry.slide_number,
                timestamp=timestamp or time.strftime("%H:%M:%S"),
                question_text=cleaned,
                seq=self._next_seq_unlocked(),
            )
            entry.qa_items.append(qa)
            self._persist_unlocked()
            return qa

    def record_slide_snapshot(self, slide_number: int, snapshot_path: str, caption: str = "", bbox: list[int] | None = None, timestamp: str | None = None):
        if not snapshot_path:
            return
        ts_val = timestamp or time.strftime("%H:%M:%S")
        with self.lock:
            entry = self._get_or_create_slide_unlocked(slide_number)
            snap_rec = {
                "id": f"snap_{uuid.uuid4().hex[:8]}",
                "slide_number": entry.slide_number,
                "timestamp": ts_val,
                "caption": caption.strip() or f"Slide image ({Path(snapshot_path).name})",
                "path": str(Path(snapshot_path).resolve()),
                "bbox": bbox,
                "seq": self._next_seq_unlocked(),
            }
            entry.snapshots.append(snap_rec)
            self._persist_unlocked()

    def toggle_slide_star(self, slide_number: int) -> SlideTraceEntry:
        with self.lock:
            entry = self._get_or_create_slide_unlocked(slide_number)
            entry.starred = not entry.starred
            if entry.starred:
                entry.starred_at = time.strftime("%H:%M:%S")
                entry.starred_seq = self._next_seq_unlocked()
            else:
                entry.starred_at = ""
                entry.starred_seq = 0
            self._persist_unlocked()
            return SlideTraceEntry(
                slide_number=entry.slide_number,
                starred=entry.starred,
                starred_at=entry.starred_at,
                starred_seq=entry.starred_seq,
                segments=list(entry.segments),
                snapshots=list(entry.snapshots),
                qa_items=list(entry.qa_items),
            )

    def get_slide_entry(self, slide_number: int) -> SlideTraceEntry:
        with self.lock:
            s_num = max(1, int(slide_number))
            entry = self.slides.get(s_num)
            if entry is None:
                return SlideTraceEntry(slide_number=s_num)
            return SlideTraceEntry(
                slide_number=entry.slide_number,
                starred=entry.starred,
                starred_at=entry.starred_at,
                starred_seq=entry.starred_seq,
                segments=list(entry.segments),
                snapshots=list(entry.snapshots),
                qa_items=list(entry.qa_items),
            )

    def get_all_slides_sorted(self) -> list[SlideTraceEntry]:
        with self.lock:
            return [
                SlideTraceEntry(
                    slide_number=v.slide_number,
                    starred=v.starred,
                    starred_at=v.starred_at,
                    starred_seq=v.starred_seq,
                    segments=list(v.segments),
                    snapshots=list(v.snapshots),
                    qa_items=list(v.qa_items),
                )
                for _, v in sorted(self.slides.items())
            ]

    def get_starred_slides(self) -> list[SlideTraceEntry]:
        return [s for s in self.get_all_slides_sorted() if s.starred]

    def get_all_parked_qa(self) -> list[ParkedQAItem]:
        with self.lock:
            items: list[ParkedQAItem] = []
            for _, v in sorted(self.slides.items()):
                items.extend(v.qa_items)
            items.sort(key=lambda q: (q.timestamp, q.seq, q.qa_id))
            return items

    @staticmethod
    def get_chronological_items_for_slide(rec: SlideTraceEntry) -> list[dict]:
        """Merges spoken segments, parked Q&A items, star events, and slide/ink images in strict chronological order."""
        events: list[dict] = []
        if rec.starred and rec.starred_at:
            events.append({
                "kind": "star",
                "slide_number": rec.slide_number,
                "timestamp": rec.starred_at,
                "order": rec.starred_seq or 0,
                "text": f"Marked Slide #{rec.slide_number} as important.",
            })
        for idx, seg in enumerate(rec.segments):
            events.append({
                "kind": "speech",
                "slide_number": rec.slide_number,
                "timestamp": seg.timestamp or "00:00:00",
                "order": seg.seq if seg.seq else idx,
                "text": seg.clean_text,
            })
        base_q = len(rec.segments)
        for idx, q in enumerate(rec.qa_items):
            events.append({
                "kind": "qa",
                "slide_number": rec.slide_number,
                "timestamp": q.timestamp or "00:00:00",
                "order": q.seq if q.seq else (base_q + idx),
                "text": q.question_text,
            })
        base_s = base_q + len(rec.qa_items)
        for idx, sp in enumerate(rec.snapshots):
            events.append({
                "kind": "snapshot",
                "slide_number": rec.slide_number,
                "timestamp": sp.get("timestamp") or "00:00:00",
                "order": sp.get("seq") or (base_s + idx),
                "caption": sp.get("caption", ""),
                "path": sp.get("path", ""),
            })
        events.sort(key=lambda e: (e["timestamp"], e["order"]))
        return events

    def get_session_timeline_chronological(self, starred_only: bool = False) -> list[dict]:
        """Returns every event across all slides strictly in chronological order (oldest at top -> newest at bottom)."""
        all_events: list[dict] = []
        for rec in self.get_all_slides_sorted():
            if starred_only and not rec.starred:
                continue
            all_events.extend(self.get_chronological_items_for_slide(rec))
        all_events.sort(key=lambda e: (e["timestamp"], e["order"], e["slide_number"]))
        return all_events

    def has_any_content(self) -> bool:
        with self.lock:
            for v in self.slides.values():
                if v.segments or v.snapshots or v.qa_items or v.starred:
                    return True
            return False

    def clear_all_slides(self):
        with self.lock:
            self.slides.clear()
            self._event_seq = 0
            self._persist_unlocked()

    def _persist_unlocked(self):
        try:
            temp_path = self.json_path.with_suffix(".tmp")
            payload = {
                "session_id": self.session_id,
                "deck_title": self.deck_title,
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "slides": {
                    str(k): {
                        "slide_number": v.slide_number,
                        "starred": v.starred,
                        "starred_at": v.starred_at,
                        "starred_seq": v.starred_seq,
                        "segments": [asdict(s) for s in v.segments],
                        "snapshots": v.snapshots,
                        "qa_items": [asdict(q) for q in v.qa_items],
                    }
                    for k, v in sorted(self.slides.items())
                },
            }
            temp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(temp_path, self.json_path)
        except Exception as e:
            print(f"[WARN] Session save skipped: {e}")

    def build_traceable_review_markdown(self, starred_only: bool = False) -> str:
        with self.lock:
            deck = self.deck_title
            sess = self.session_id
            entries = [v for _, v in sorted(self.slides.items())]
            parked_all = sorted([q for v in entries for q in v.qa_items], key=lambda q: (q.timestamp, q.seq))

        lines = [
            f"# {deck} — Presentation Session Log",
            f"**Session:** `{sess}`",
            "",
        ]

        if parked_all:
            lines.append("## 📌 Q&A Parking Lot (Chronological)")
            for q in parked_all:
                lines.append(f"- `[{q.timestamp}]` **Slide {q.slide_number}**: {q.question_text}")
            lines.append("")

        for rec in entries:
            if starred_only and not rec.starred:
                continue

            if rec.starred:
                star_meta = f" at `{rec.starred_at}`" if rec.starred_at else ""
                lines.append(f"## Slide {rec.slide_number} — ⭐ Starred (Important){star_meta}")
                if rec.segments:
                    lines.append("### ⭐ What You Talked About on This Starred Slide")
                    for s in rec.segments:
                        lines.append(f"- `[{s.timestamp}]` **{s.clean_text}**")
            else:
                lines.append(f"## Slide {rec.slide_number}")

            timeline = self.get_chronological_items_for_slide(rec)
            if timeline:
                for ev in timeline:
                    if ev["kind"] == "star":
                        lines.append(f"- `[{ev['timestamp']}]` **⭐ STARRED:** {ev['text']}")
                    elif ev["kind"] == "speech":
                        lines.append(f"- `[{ev['timestamp']}]` {ev['text']}")
                    elif ev["kind"] == "qa":
                        lines.append(f"- `[{ev['timestamp']}]` **📌 PARKED Q&A:** {ev['text']}")
                    elif ev["kind"] == "snapshot":
                        lines.append(
                            f"- `[{ev['timestamp']}]` **📸 Image:** {ev['caption']} (`{Path(ev['path']).name}`)"
                        )
            else:
                lines.append("- No items recorded on this slide.")
            lines.append("")

        return "\n".join(lines).strip()


# ==============================================================================
# 1. HOVER TOOLTIP WIDGET FOR 'ⓘ' INFO BADGES
# ==============================================================================
class HoverTooltip:
    def __init__(self, widget, title, body_text):
        self.widget = widget
        self.title = title
        self.body_text = body_text
        self.tip_win = None
        self.widget.bind("<Enter>", self._show)
        self.widget.bind("<Leave>", self._hide)

    def _show(self, event=None):
        if self.tip_win is not None:
            return
        x = self.widget.winfo_rootx() + 26
        y = self.widget.winfo_rooty() - 6

        self.tip_win = tw = tk.Toplevel(self.widget)
        tw.wm_overrideredirect(True)
        tw.wm_geometry(f"+{x}+{y}")
        tw.attributes("-topmost", True)

        outer = tk.Frame(tw, bg="#0F172A", highlightthickness=1, highlightbackground="#334155", padx=12, pady=10)
        outer.pack()

        tk.Label(
            outer, text=self.title, font=("Segoe UI", 9, "bold"),
            fg="#60A5FA", bg="#0F172A", anchor="w", justify="left"
        ).pack(anchor="w", pady=(0, 4))

        tk.Label(
            outer, text=self.body_text, font=("Segoe UI", 8),
            fg="#F8FAFC", bg="#0F172A", anchor="w", justify="left", wraplength=380
        ).pack(anchor="w")

    def _hide(self, event=None):
        if self.tip_win is not None:
            try:
                self.tip_win.destroy()
            except Exception:
                pass
            self.tip_win = None


# ==============================================================================
# 1B. SPEECH COMMANDS: TOGGLE 'FOCUS', ZOOM %, BOOKMARK/RETURN & Q&A PARK
# ==============================================================================
class PredictiveContextSpeechEngine:
    PHRASE_REPLACEMENTS = [
        (r"\bmedia\s*pipe\b", "MediaPipe"),
        (r"\bopen\s*c\s*v\b", "OpenCV"),
        (r"\bopen\s*see\s*vee\b", "OpenCV"),
        (r"\bpie\s*torch\b", "PyTorch"),
        (r"\bpy\s*torch\b", "PyTorch"),
        (r"\br\s*o\s*i\b", "ROI"),
        (r"\bm\s*l\s*p\b", "MLP"),
        (r"\bf\s*p\s*s\b", "FPS"),
        (r"\bc\s*l\s*a\s*h\s*e\b", "CLAHE"),
        (r"\bbookmarks?\s+slide\b", "bookmark slide"),
        (r"\breturn\s+(?:the\s+)?(?:slide|slice|slight)\b", "return slide"),
        (r"\bsafe\s+question\b", "save question"),
        (r"\bassume\s+(?:in|out|to)?\s*(\d{2,3})\b", r"zoom \1"),
        (r"\b(?:zoom|assume)\s+(?:in|out|to)?\s*(?:one|a)\s*hundred\b", "zoom 100"),
        (r"\b(?:zoom|assume)\s+(?:in|out|to)?\s*two\s*hundred\b", "zoom 200"),
        (r"\b(?:zoom|assume)\s+(?:in|out|to)?\s*three\s*hundred\b", "zoom 300"),
        (r"\b(?:zoom|assume)\s+(?:in|out|to)?\s*four\s*hundred\b", "zoom 400"),
        (r"\b(?:stars?\s*light|starla|star\s+the|start\s+the|starts?\s+slide|start\s+this\s+slide|start\s+here)\b", "star slide"),
        (r"\b(?:unstart|on\s+star|and\s+star)\b", "unstar"),
        (r"\bbuddhist\s+(?:slide|slice|slight)\b", "go to slide"),
    ]

    WORD_NUMBERS = {
        "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
        "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
        "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
        "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
        "thirty": 30, "forty": 40, "fifty": 50
    }

    SENTENCE_CLAUSE_MARKERS = re.compile(
        r"\b(?:because|since|so that|in order to|we need to|we should|i want to|i need to|let us|let's|where|which|that|when|if|although|though|for example|such as|means|represents|shows|explains|in this|on this)\b",
        flags=re.IGNORECASE,
    )

    @classmethod
    def normalize_raw_transcript(cls, raw_text: str) -> str:
        text = str(raw_text or "").strip()
        for pattern, replacement in cls.PHRASE_REPLACEMENTS:
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
        return re.sub(r"\s+", " ", text).strip()

    @classmethod
    def _is_likely_spoken_sentence(cls, raw_text: str, cleaned_cmd: str) -> bool:
        """Returns True when the utterance looks like natural presentation speech rather than a command."""
        raw_low = re.sub(r"[^\w\s]", " ", cls.normalize_raw_transcript(str(raw_text or "")).lower()).strip()
        raw_low = re.sub(r"\s+", " ", raw_low)
        if not raw_low:
            return False
        if cls.SENTENCE_CLAUSE_MARKERS.search(raw_low):
            return True
        raw_words = raw_low.split()
        cmd_words = cleaned_cmd.split() if cleaned_cmd else []
        # Allow up to 2 polite/filler words around a command; longer utterances are treated as normal speech
        if len(raw_words) > len(cmd_words) + 2:
            return True
        return False

    @classmethod
    def _clean_command_utterance(cls, text: str) -> str:
        """Normalizes and strips optional polite prefixes/suffixes so standalone commands match
        while regular presentation sentences containing command words stay as spoken transcripts."""
        raw_str = str(text or "").strip()
        low = re.sub(r"[^\w\s]", " ", cls.normalize_raw_transcript(raw_str).lower()).strip()
        low = re.sub(r"\s+", " ", low)
        low = re.sub(r"^(?:please|can you|could you|hey wave|wave|okay|ok)\s+", "", low).strip()
        low = re.sub(r"\s+(?:please|now)$", "", low).strip()
        if cls._is_likely_spoken_sentence(raw_str, low):
            return ""
        return low

    @classmethod
    def extract_sync_current_slide_command(cls, text: str) -> int | None:
        """Syncs WAVE's current_slide WITHOUT sending keystrokes.
        Say 'I am on slide 4' or 'sync slide 4' to fix the tracker if you manually clicked."""
        low = cls._clean_command_utterance(text)
        if not low:
            return None

        m = re.fullmatch(r"(?:this is|we are on|i am on|im on|currently on|now on|set|sync)\s+(?:slide|slice|slight)\s+(\w+)", low)
        if m:
            tok = m.group(1)
            if tok.isdigit():
                return int(tok)
            if tok in cls.WORD_NUMBERS:
                return cls.WORD_NUMBERS[tok]

        m2 = re.fullmatch(r"(?:slide|slice|slight)\s+(\w+)", low)
        if m2:
            tok = m2.group(1)
            if tok.isdigit():
                return int(tok)
            if tok in cls.WORD_NUMBERS:
                return cls.WORD_NUMBERS[tok]
        return None

    @classmethod
    def is_exact_focus_word(cls, text: str) -> bool:
        low = cls._clean_command_utterance(text)
        return low in {"focus", "toggle focus", "spotlight", "focus spotlight", "focus mode"}

    @classmethod
    def extract_show_questions_command(cls, text: str) -> bool:
        low = cls._clean_command_utterance(text)
        return low in {
            "show question", "show questions", "show saved", "show saved questions",
            "open question", "open questions", "view question", "view questions",
            "open log", "show log", "open session log", "show session log",
            "see question", "see questions"
        }

    @classmethod
    def extract_close_log_command(cls, text: str) -> bool:
        low = cls._clean_command_utterance(text)
        return low in {
            "close question", "close questions", "close saved", "close saved questions",
            "close log", "hide log", "close session", "close session log",
            "hide question", "hide questions"
        }

    @classmethod
    def extract_zoom_percent_command(cls, text: str) -> int | None:
        low = cls._clean_command_utterance(text)
        if not low:
            return None
        m = re.fullmatch(r"(?:zoom|assume)(?:\s+(?:in|out|to))?\s+(\d{2,3})(?:\s*percent)?", low)
        if m:
            return int(np.clip(int(m.group(1)), 50, 400))
        return None

    @classmethod
    def extract_zoom_mode_command(cls, text: str) -> str | None:
        low = cls._clean_command_utterance(text)
        if not low:
            return None
        if low in {"unlock zoom", "zoom unlock", "enable zoom"}:
            return "unlock"
        if low in {"lock zoom", "zoom lock", "disable zoom"}:
            return "lock"
        return None

    @classmethod
    def extract_bookmark_command(cls, text: str) -> str | None:
        low = cls._clean_command_utterance(text)
        if not low:
            return None
        if low in {"unpin", "unpin slide", "remove bookmark", "clear bookmark", "remove pin", "delete bookmark"}:
            return "remove_pin"
        if low in {"pin", "pin slide", "bookmark", "bookmark slide", "save slide spot", "add bookmark"}:
            return "pin"
        if low in {"return", "return slide", "return to bookmark", "back to bookmark", "back to pin"}:
            return "return"
        return None

    @classmethod
    def extract_slide_jump_command(cls, text):
        low = cls._clean_command_utterance(text)
        if not low:
            return None
        low_dedup = re.sub(r"\b((?:jump|go|got|skip|move|switch|show)\s+(?:to\s+)?(?:slide|slice|slight)\s+\w+)\s+\1\b", r"\1", low)
        m = re.fullmatch(r"(?:jump|go|got|skip|move|switch|show)\s+(?:to\s+)?(?:slide|slice|slight)\s+(\w+)", low_dedup)
        if m:
            tok = m.group(1)
            if tok.isdigit():
                return int(tok)
            if tok in cls.WORD_NUMBERS:
                return cls.WORD_NUMBERS[tok]
        return None

    @classmethod
    def extract_star_slide_command(cls, text):
        low = cls._clean_command_utterance(text)
        if not low:
            return None
        if low in {"unstar", "unstar slide", "unstar this", "unstar this slide", "remove star", "unmark", "clear star"}:
            return "UNSTAR"
        if low in {"star", "start", "star slide", "star this", "star this slide", "star here", "mark slide", "mark this", "highlight slide"}:
            return "STAR"
        return None

    @classmethod
    def extract_park_qa_command(cls, text):
        raw = cls.normalize_raw_transcript(text)
        if not raw:
            return None

        m = re.match(
            r"^(?:please\s+|hey\s+wave[,:\s]*|wave[,:\s]*)?(?:save|safe|park)\s+(?:a\s+|this\s+)?(?:question|q\s*and\s*a|qa|follow\s*up)\b[\s,:;\-]*\s*(.+)$",
            raw,
            flags=re.IGNORECASE,
        )
        if m and m.group(1).strip():
            return m.group(1).strip()

        m2 = re.match(
            r"^(?:please\s+|hey\s+wave[,:\s]*|wave[,:\s]*)?question\s+for\s+later\b[\s,:;\-]*\s*(.+)$",
            raw,
            flags=re.IGNORECASE,
        )
        if m2 and m2.group(1).strip():
            return m2.group(1).strip()

        return None

    @classmethod
    def polish_sentence(cls, raw_text):
        text = cls.normalize_raw_transcript(raw_text)
        if not text:
            return "", ""
        words = re.findall(r"\w+", text.lower())
        last_w = words[-1] if words else ""
        text = text[0].upper() + text[1:]
        if text[-1] not in ".!?":
            text += "."
        return text, last_w

    @classmethod
    def select_best_google_transcript(cls, google_response):
        raw_text = ""
        if isinstance(google_response, dict) and "alternative" in google_response:
            alts = google_response.get("alternative", [])
            if alts:
                raw_text = str(alts[0].get("transcript", "")).strip()
        elif isinstance(google_response, str):
            raw_text = google_response.strip()
        return cls.polish_sentence(raw_text)

# ==============================================================================
# 1C. AIR-DRAW OVERLAY + MOVABLE BORDERLESS SPOTLIGHT + UNDO + SNAPSHOTS
# ==============================================================================
class SpotlightFocusOverlay:
    """Click-through soft spotlight dim around drawn ink center, movable via mouse/drag."""

    TRANSPARENT_KEY = "#010101"
    DIM_BG = "#0F172A"

    def __init__(self, root, radius=210):
        self.root = root
        self.screen_w = root.winfo_screenwidth()
        self.screen_h = root.winfo_screenheight()
        self.radius = max(90, int(radius))
        self.enabled = False
        self._active_center: tuple[int, int] | None = None

        self.win = tk.Toplevel(root)
        self.win.overrideredirect(True)
        self.win.geometry(f"{self.screen_w}x{self.screen_h}+0+0")
        self.win.attributes("-topmost", True)
        self.win.configure(bg=self.TRANSPARENT_KEY)

        if os.name == "nt":
            try:
                self.win.attributes("-alpha", 0.34)
                self.win.attributes("-transparentcolor", self.TRANSPARENT_KEY)
            except Exception:
                pass
            self._make_click_through()

        self.canvas = tk.Canvas(
            self.win, width=self.screen_w, height=self.screen_h,
            bg=self.TRANSPARENT_KEY, highlightthickness=0, bd=0
        )
        self.canvas.pack(fill="both", expand=True)
        self.win.withdraw()

    def _make_click_through(self):
        try:
            self.win.update_idletasks()
            hwnd = ctypes.windll.user32.GetParent(self.win.winfo_id())
            if not hwnd:
                hwnd = self.win.winfo_id()
            GWL_EXSTYLE = -20
            WS_EX_LAYERED = 0x00080000
            WS_EX_TRANSPARENT = 0x00000020
            style = ctypes.windll.user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            ctypes.windll.user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style | WS_EX_LAYERED | WS_EX_TRANSPARENT)
        except Exception:
            pass

    def set_enabled(self, flag: bool, center_override: tuple[int, int] | None = None):
        self.enabled = bool(flag)
        if not self.enabled:
            self._active_center = None
            self.canvas.delete("all")
            self.win.withdraw()
        else:
            cx, cy = center_override or self._active_center or (self.screen_w // 2, self.screen_h // 2)
            self.update_spotlight(cx, cy)

    def move_to_screen_pos(self, sx: int, sy: int):
        if self.enabled:
            self.update_spotlight(sx, sy)

    def update_spotlight(self, sx: int, sy: int):
        if not self.enabled:
            return
        cx = int(np.clip(sx, 0, self.screen_w))
        cy = int(np.clip(sy, 0, self.screen_h))
        self._active_center = (cx, cy)
        r = self.radius

        if not self.win.winfo_ismapped():
            self.win.deiconify()
        self.win.lift()
        self.win.attributes("-topmost", True)

        self.canvas.delete("all")
        top_y = max(0, cy - r)
        bot_y = min(self.screen_h, cy + r)
        left_x = max(0, cx - r)
        right_x = min(self.screen_w, cx + r)

        if top_y > 0:
            self.canvas.create_rectangle(0, 0, self.screen_w, top_y, fill=self.DIM_BG, outline="")
        if bot_y < self.screen_h:
            self.canvas.create_rectangle(0, bot_y, self.screen_w, self.screen_h, fill=self.DIM_BG, outline="")
        if left_x > 0:
            self.canvas.create_rectangle(0, top_y, left_x, bot_y, fill=self.DIM_BG, outline="")
        if right_x < self.screen_w:
            self.canvas.create_rectangle(right_x, top_y, self.screen_w, bot_y, fill=self.DIM_BG, outline="")

    def hide_temporarily(self):
        if self.win.winfo_ismapped():
            self.win.withdraw()

    def restore_if_enabled(self):
        if self.enabled and self._active_center is not None:
            self.update_spotlight(self._active_center[0], self._active_center[1])


class AirCanvasOverlay:
    TRANSPARENT_KEY = "#010101"

    def __init__(self, root):
        self.root = root
        self.screen_w = root.winfo_screenwidth()
        self.screen_h = root.winfo_screenheight()

        self.win = tk.Toplevel(root)
        self.win.overrideredirect(True)
        self.win.geometry(f"{self.screen_w}x{self.screen_h}+0+0")
        self.win.attributes("-topmost", True)
        self.win.configure(bg=self.TRANSPARENT_KEY)

        if os.name == "nt":
            self.win.attributes("-transparentcolor", self.TRANSPARENT_KEY)
            self._make_click_through()

        self.canvas = tk.Canvas(
            self.win, width=self.screen_w, height=self.screen_h,
            bg=self.TRANSPARENT_KEY, highlightthickness=0, bd=0
        )
        self.canvas.pack(fill="both", expand=True)

        self.ctrl_pts = deque(maxlen=4)
        self.strokes = []
        self.current_stroke = []
        self.stroke_points = []
        self.cursor_id = None
        self.has_ink = False
        self.is_visible = False
        self.is_drawing_active = False
        self.missed_draw_frames = 0
        self.MAX_GRACE_FRAMES = 14
        self.win.withdraw()
        os.makedirs(SNAPSHOT_DIR, exist_ok=True)

    def _make_click_through(self):
        try:
            self.win.update_idletasks()
            hwnd = ctypes.windll.user32.GetParent(self.win.winfo_id())
            if not hwnd:
                hwnd = self.win.winfo_id()
            GWL_EXSTYLE = -20
            WS_EX_LAYERED = 0x00080000
            WS_EX_TRANSPARENT = 0x00000020
            style = ctypes.windll.user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            ctypes.windll.user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style | WS_EX_LAYERED | WS_EX_TRANSPARENT)
        except Exception:
            pass

    def show(self):
        if not self.is_visible:
            self.win.deiconify()
            self.win.attributes("-topmost", True)
            self.is_visible = True

    def compute_screen_pixel(self, raw_x, raw_y, video_widget=None, wave_is_active=True, roi_enabled=False, roi_bounds=None):
        if wave_is_active and video_widget is not None:
            try:
                vx = video_widget.winfo_rootx()
                vy = video_widget.winfo_rooty()
                vw = max(video_widget.winfo_width(), 1)
                vh = max(video_widget.winfo_height(), 1)
                sx = int(vx + np.clip(raw_x, 0.01, 0.99) * vw)
                sy = int(vy + np.clip(raw_y, 0.01, 0.99) * vh)
                return sx, sy
            except Exception:
                pass

        if roi_enabled and roi_bounds and len(roi_bounds) == 4:
            x0, y0, x1, y1 = roi_bounds
            pad_x = (x1 - x0) * 0.12
            pad_y = (y1 - y0) * 0.12
            ax0, ax1 = x0 + pad_x, x1 - pad_x
            ay0, ay1 = y0 + pad_y, y1 - pad_y
        else:
            ax0, ax1 = 0.20, 0.80
            ay0, ay1 = 0.16, 0.78

        mx = float(np.clip((raw_x - ax0) / max(ax1 - ax0, 0.15), 0.01, 0.99))
        my = float(np.clip((raw_y - ay0) / max(ay1 - ay0, 0.15), 0.01, 0.99))
        return int(mx * self.screen_w), int(my * self.screen_h)

    @staticmethod
    def _catmull_rom_spline(p0, p1, p2, p3, num_points=8):
        pts = []
        for i in range(num_points + 1):
            t = i / float(num_points)
            t2 = t * t
            t3 = t2 * t
            f0 = -0.5 * t3 + t2 - 0.5 * t
            f1 = 1.5 * t3 - 2.5 * t2 + 1.0
            f2 = -1.5 * t3 + 2.0 * t2 + 0.5 * t
            f3 = 0.5 * t3 - 0.5 * t2
            x = int(p0[0] * f0 + p1[0] * f1 + p2[0] * f2 + p3[0] * f3)
            y = int(p0[1] * f0 + p1[1] * f1 + p2[1] * f2 + p3[1] * f3)
            pts.extend([x, y])
        return pts

    def _finish_current_stroke(self):
        if self.current_stroke:
            self.strokes.append(self.current_stroke)
            self.current_stroke = []

    def get_ink_bbox(self, pad=24):
        if not self.stroke_points:
            return None
        xs = [p[0] for p in self.stroke_points]
        ys = [p[1] for p in self.stroke_points]
        x0 = max(0, min(xs) - pad)
        y0 = max(0, min(ys) - pad)
        x1 = min(self.screen_w, max(xs) + pad)
        y1 = min(self.screen_h, max(ys) + pad)
        if (x1 - x0) < 16 or (y1 - y0) < 16:
            return None
        return [int(x0), int(y0), int(x1), int(y1)]

    def get_ink_center(self) -> tuple[int, int] | None:
        if not self.stroke_points:
            return None
        xs = [p[0] for p in self.stroke_points]
        ys = [p[1] for p in self.stroke_points]
        return (int(sum(xs) / len(xs)), int(sum(ys) / len(ys)))

    def undo_last_stroke(self):
        if self.current_stroke:
            for item_id in self.current_stroke:
                try:
                    self.canvas.delete(item_id)
                except Exception:
                    pass
            self.current_stroke = []
            self.ctrl_pts.clear()
        elif self.strokes:
            last_stroke = self.strokes.pop()
            for item_id in last_stroke:
                try:
                    self.canvas.delete(item_id)
                except Exception:
                    pass

        self.has_ink = bool(self.strokes or self.current_stroke)
        if not self.has_ink:
            self.stroke_points.clear()
        if not self.has_ink and not self.is_drawing_active and self.cursor_id is None:
            self.win.withdraw()
            self.is_visible = False
        return not self.has_ink

    def add_screen_point(self, sx, sy, pen_down=True):
        self.show()
        self.is_drawing_active = True
        self.missed_draw_frames = 0

        r = 10
        if self.cursor_id is not None:
            self.canvas.delete(self.cursor_id)
        ring_color = "#FF2E54" if pen_down else "#38BDF8"
        self.cursor_id = self.canvas.create_oval(
            sx - r, sy - r, sx + r, sy + r, outline=ring_color, width=3
        )

        if pen_down:
            self.stroke_points.append((int(sx), int(sy)))
            if self.ctrl_pts:
                px, py = self.ctrl_pts[-1]
                dist = math.hypot(sx - px, sy - py)
                if dist < 1.0:
                    return
                self.ctrl_pts.append((sx, sy))
                if len(self.ctrl_pts) == 4:
                    spline_coords = self._catmull_rom_spline(
                        self.ctrl_pts[0], self.ctrl_pts[1], self.ctrl_pts[2], self.ctrl_pts[3],
                        num_points=max(6, min(int(dist // 18), 16))
                    )
                    seg_id = self.canvas.create_line(
                        *spline_coords,
                        fill="#FF2E54", width=5, capstyle=tk.ROUND, joinstyle=tk.ROUND, smooth=True
                    )
                else:
                    seg_id = self.canvas.create_line(
                        px, py, sx, sy,
                        fill="#FF2E54", width=5, capstyle=tk.ROUND, joinstyle=tk.ROUND, smooth=True
                    )
                self.current_stroke.append(seg_id)
                self.has_ink = True
            else:
                self.ctrl_pts.append((sx, sy))
        else:
            self._finish_current_stroke()
            self.ctrl_pts.clear()

    def capture_slide_snapshot(self, slide_num, crop_rect=None, label="NOTE"):
        self._finish_current_stroke()
        if not self.has_ink:
            return None, None
        try:
            os.makedirs(SNAPSHOT_DIR, exist_ok=True)
            stamp_file = time.strftime("%Y%m%d_%H%M%S")
            safe_lbl = re.sub(r"[^A-Za-z0-9_-]+", "_", (label or "NOTE").upper())
            filename = f"slide_{int(slide_num)}_{safe_lbl}_{stamp_file}.png"
            filepath = os.path.join(SNAPSHOT_DIR, filename)

            was_visible = self.is_visible
            prev_cursor = self.cursor_id
            if prev_cursor is not None:
                self.canvas.itemconfigure(prev_cursor, state="hidden")
            if not was_visible:
                self.win.deiconify()
                self.win.attributes("-topmost", True)
            self.win.update_idletasks()

            bbox = crop_rect if (crop_rect and len(crop_rect) == 4) else self.get_ink_bbox(pad=36)
            if bbox:
                x0, y0, x1, y1 = bbox
                x0 = max(0, min(int(x0), self.screen_w - 2))
                y0 = max(0, min(int(y0), self.screen_h - 2))
                x1 = max(x0 + 40, min(int(x1), self.screen_w))
                y1 = max(y0 + 40, min(int(y1), self.screen_h))
                used_bbox = [x0, y0, x1, y1]
                grabbed = ImageGrab.grab(bbox=(x0, y0, x1, y1))
            else:
                used_bbox = [0, 0, self.screen_w, self.screen_h]
                grabbed = ImageGrab.grab(bbox=(0, 0, self.screen_w, self.screen_h))

            grabbed.save(filepath, "PNG")

            if prev_cursor is not None:
                self.canvas.itemconfigure(prev_cursor, state="normal")
            if not was_visible:
                self.win.withdraw()

            return filepath, used_bbox
        except Exception as e:
            print(f"[WARN] Snapshot capture failed: {e}")
            return None, None

    def step_grace_or_lift(self):
        if self.is_drawing_active:
            self.missed_draw_frames += 1
            if self.missed_draw_frames > self.MAX_GRACE_FRAMES:
                self.lift_pen()
        else:
            self.lift_pen()

    def lift_pen(self):
        self._finish_current_stroke()
        self.is_drawing_active = False
        self.missed_draw_frames = 0
        self.ctrl_pts.clear()
        if self.cursor_id is not None:
            self.canvas.delete(self.cursor_id)
            self.cursor_id = None

    def clear_all(self):
        self.canvas.delete("all")
        self.strokes.clear()
        self.current_stroke.clear()
        self.stroke_points.clear()
        self.has_ink = False
        self.lift_pen()


# ==============================================================================
# 1D. RESIZABLE LIVE SESSION LOG, STARRED SLIDES, Q&A PARKING LOT & EXPORT
# ==============================================================================
class VoiceStickyNoteManager:
    MIN_W = 420
    MIN_H = 310
    DEFAULT_W = 540
    DEFAULT_H = 440
    EDGE_TOL = 7
    COMMAND_RESPONSE_DELAY_MS = 200   # 0.2s command response delay
    QA_FOLLOWUP_WAIT_SEC = 0.80        # 0.80s wait window after standalone 'save question'

    def __init__(
        self,
        root,
        slide_tracker,
        knowledge_base: TraceableSlideKnowledgeBase,
        os_dispatcher=None,
        on_state_change=None,
        on_focus_word=None,
        on_zoom_command=None,
        on_zoom_percent=None,
        on_bookmark_command=None,
        on_jump_to_slide=None,
    ):
        self.root = root
        self.slide_tracker = slide_tracker
        self.kb = knowledge_base
        self.os_dispatcher = os_dispatcher
        self.on_state_change = on_state_change
        self.on_focus_word = on_focus_word
        self.on_zoom_command = on_zoom_command
        self.on_zoom_percent = on_zoom_percent
        self.on_bookmark_command = on_bookmark_command
        self.on_jump_to_slide = on_jump_to_slide

        self.last_spoken_word = ""
        self.is_listening = False
        self.note_win = None
        self.qa_modal = None
        self.starred_modal = None
        self.status_lbl = None
        self.slide_badge_lbl = None
        self.star_btn_lbl = None
        self.toggle_rec_btn = None
        self.notes_text_widget = None
        self.pred_chips_frame = None
        self.entry_var = tk.StringVar()
        self.entry_box = None
        self.whisper_model = None
        self.active_mic_name = "Default Mic"
        self._audio_queue = queue.Queue(maxsize=12)
        self._worker_started = False
        self._on_phrase_callback = None
        self._is_compact = False
        self._saved_geometry = None
        self._pending_qa_capture = False
        self._pending_qa_deadline = 0.0
        self._pending_cmd_job = None
        self._timeline_seq = 0
        self._timeline_events: list[dict] = []

        try:
            os.makedirs(str(RUNTIME_DIR / "results"), exist_ok=True)
            os.makedirs(SNAPSHOT_DIR, exist_ok=True)
        except Exception as e:
            self._notify_error("Directory Setup Failed", f"Could not create session directories:\n{e}")

        self._build_window_hidden()

        if HAS_WHISPER_AI:
            threading.Thread(target=self._init_whisper_ai, daemon=True).start()

    def _notify_error(self, title: str, message: str, status_msg: str | None = None):
        print(f"[ERROR] {title}: {message}")
        self._set_status_safe(status_msg or f"⚠️ {title}", "#DC2626")
        try:
            messagebox.showerror(title, message, parent=self.root)
        except Exception:
            pass

    def _next_seq(self) -> int:
        self._timeline_seq += 1
        return self._timeline_seq

    def _append_timeline_event(self, kind: str, slide_num: int, timestamp: str, text: str, path: str = ""):
        self._timeline_events.append({
            "kind": kind,
            "slide_number": int(max(1, slide_num)),
            "timestamp": timestamp or time.strftime("%H:%M:%S"),
            "seq": self._next_seq(),
            "text": text,
            "path": path,
        })

    def _refresh_open_qa_modal_if_visible(self):
        if self.qa_modal is not None and self.qa_modal.winfo_exists():
            try:
                self.open_saved_questions_dialog(show_log_behind=False)
            except Exception as e:
                self._notify_error("Q&A Refresh Failed", f"Could not refresh saved questions window:\n{e}")

    def _init_whisper_ai(self):
        try:
            self.whisper_model = WhisperModel("base.en", device="cpu", compute_type="int8")
        except Exception as e:
            print(f"[WARN] Whisper AI init skipped: {e}")
            self.whisper_model = None

    def _ensure_transcription_worker(self):
        if self._worker_started:
            return
        self._worker_started = True
        threading.Thread(target=self._transcription_worker_loop, daemon=True).start()

    def _transcription_worker_loop(self):
        while True:
            item = self._audio_queue.get()
            if item is None:
                self._audio_queue.task_done()
                continue
            audio_data, s_num, deck, s_title, stamp, cb = item
            try:
                self._process_in_memory_audio(audio_data, s_num, deck, s_title, stamp, cb)
            except Exception as e:
                self._notify_error("Audio Processing Failed", f"Error processing speech segment:\n{e}")
            finally:
                self._audio_queue.task_done()

    def _set_status_safe(self, text, color="#92400E"):
        def _apply():
            if self.status_lbl is not None and self.status_lbl.winfo_exists():
                self.status_lbl.configure(text=text, fg=color)
        try:
            self.root.after(0, _apply)
        except Exception:
            pass

    def _schedule_delayed_command(self, fn):
        if self._pending_cmd_job is not None:
            try:
                self.root.after_cancel(self._pending_cmd_job)
            except Exception:
                pass
            self._pending_cmd_job = None

        def _run():
            self._pending_cmd_job = None
            fn()

        self._pending_cmd_job = self.root.after(self.COMMAND_RESPONSE_DELAY_MS, _run)

    def toggle_notes_window_visibility(self):
        if self.note_win is not None and self.note_win.winfo_exists() and self.note_win.winfo_ismapped():
            self._hide_sticky_window_only()
            return False
        self._show_window()
        return True

    def log_bookmark_event(self, text_msg: str, slide_num: int):
        stamp = time.strftime("%H:%M:%S")
        self._append_timeline_event("bookmark", slide_num, stamp, text_msg)
        if self.notes_text_widget is not None and self.notes_text_widget.winfo_exists():
            if self.notes_text_widget.get("1.0", tk.END).strip():
                self.notes_text_widget.insert(tk.END, "\n\n")
            self.notes_text_widget.insert(tk.END, f"[{stamp} • Slide {slide_num}] ", "header_tag")
            self.notes_text_widget.insert(tk.END, " 📌 PIN QUEUE ", "cmd_tag")
            self.notes_text_widget.insert(tk.END, " " + text_msg)
            self.notes_text_widget.see(tk.END)
        self._set_status_safe(f"📌 {text_msg}", "#136DEC")

    def open_saved_questions_dialog(self, show_log_behind=True):
        if show_log_behind:
            self._show_window()
        all_qa = self.kb.get_all_parked_qa()

        if self.qa_modal is not None and self.qa_modal.winfo_exists():
            try:
                self.qa_modal.destroy()
            except Exception:
                pass

        self.qa_modal = modal = tk.Toplevel(self.root)
        modal.title("📌 Saved Audience Questions (Q&A)")
        modal.geometry("560x430")
        modal.configure(bg="#FFFFFF")
        modal.lift()
        modal.focus_force()

        def _on_qa_close():
            try:
                modal.destroy()
            finally:
                if self.qa_modal is modal:
                    self.qa_modal = None

        modal.protocol("WM_DELETE_WINDOW", _on_qa_close)

        tk.Label(
            modal, text="📌 Saved Questions (Chronological Q&A List)",
            font=("Segoe UI", 13, "bold"), fg="#0F172A", bg="#FFFFFF", pady=10
        ).pack()

        if not all_qa:
            tk.Label(
                modal,
                text="No questions saved yet.\n\nSay 'Save question <your question>' or click '+ Park Q&A' to add one.",
                font=("Segoe UI", 9), fg="#64748B", bg="#FFFFFF", pady=24
            ).pack()
            return

        list_frame = tk.Frame(modal, bg="#F8FAFC", padx=14, pady=10)
        list_frame.pack(fill="both", expand=True, padx=20, pady=(0, 10))

        for idx, q in enumerate(all_qa, start=1):
            row = tk.Frame(
                list_frame, bg="#FFFFFF", highlightthickness=1, highlightbackground="#DDD6FE",
                padx=12, pady=8
            )
            row.pack(fill="x", pady=4)

            q_lbl = tk.Label(
                row,
                text=f"Q{idx}. [{q.timestamp} • Slide #{q.slide_number}]  {q.question_text}",
                font=("Segoe UI", 9, "bold"),
                fg="#1E293B", bg="#FFFFFF", anchor="w", justify="left", wraplength=490
            )
            q_lbl.pack(side="left", fill="x", expand=True)

    def open_starred_slides_deck_dialog(self):
        starred_list = self.kb.get_starred_slides()
        if not starred_list:
            messagebox.showinfo(
                "Starred Slides",
                "No slides are starred yet.\n\nHold Pinky-Up (0.65s), say 'Star slide', or click '☆ Star Slide' to mark an important slide."
            )
            return

        if self.starred_modal is not None and self.starred_modal.winfo_exists():
            try:
                self.starred_modal.destroy()
            except Exception:
                pass

        self.starred_modal = modal = tk.Toplevel(self.root)
        modal.title("⭐ Starred Important Slides")
        modal.geometry("580x460")
        modal.configure(bg="#FFFFFF")
        modal.lift()
        modal.focus_force()

        def _on_star_close():
            try:
                modal.destroy()
            finally:
                if self.starred_modal is modal:
                    self.starred_modal = None

        modal.protocol("WM_DELETE_WINDOW", _on_star_close)

        tk.Label(
            modal, text="⭐ Starred Slides — Spoken Highlights & Slide Pictures",
            font=("Segoe UI", 13, "bold"), fg="#0F172A", bg="#FFFFFF", pady=10
        ).pack()

        list_frame = tk.Frame(modal, bg="#F8FAFC", padx=14, pady=10)
        list_frame.pack(fill="both", expand=True, padx=20, pady=(0, 10))

        for rec in starred_list:
            card = tk.Frame(
                list_frame, bg="#FFFFFF", highlightthickness=1, highlightbackground="#FDE047",
                padx=12, pady=8
            )
            card.pack(fill="x", pady=5)

            top_r = tk.Frame(card, bg="#FFFFFF")
            top_r.pack(fill="x")

            tk.Label(
                top_r,
                text=f"Slide #{rec.slide_number}  •  {len(rec.segments)} spoken lines, {len(rec.snapshots)} images",
                font=("Segoe UI", 9, "bold"), fg="#0F172A", bg="#FFFFFF", anchor="w"
            ).pack(side="left", fill="x", expand=True)

            if rec.segments:
                talked_txt = " • ".join(f"[{s.timestamp}] {s.clean_text}" for s in rec.segments)
            else:
                talked_txt = "(No spoken lines recorded on this slide yet.)"

            tk.Label(
                card, text=f"Talked about: {talked_txt}",
                font=("Segoe UI", 8), fg="#475569", bg="#FFFFFF",
                anchor="w", justify="left", wraplength=500
            ).pack(fill="x", pady=(4, 0))

        bottom = tk.Frame(modal, bg="#FFFFFF", pady=8)
        bottom.pack(fill="x", padx=20)

        tk.Button(
            bottom, text="📤 Export Starred Slides Only", font=("Segoe UI", 9, "bold"),
            bg="#DC2626", fg="#FFFFFF", relief="flat", padx=14, pady=6, cursor="hand2",
            command=lambda: (_on_star_close(), self.open_share_dialog(default_starred_only=True))
        ).pack(side="left")

    def park_question_on_current_slide(self, question_text: str, slide_override=None, show_window=False):
        clean_q = (question_text or "").strip()
        if not clean_q:
            return False
        if show_window:
            self._show_window()
        win_t = self.os_dispatcher._get_active_window_title() if self.os_dispatcher else ""
        s_num, deck, _ = self.slide_tracker.get_live_slide_info(win_t)
        target_s = max(1, int(slide_override if slide_override is not None else s_num))
        self.kb.set_deck_title(deck)
        stamp = time.strftime("%H:%M:%S")
        qa_item = self.kb.record_parked_qa(target_s, clean_q, timestamp=stamp)
        if not qa_item:
            return False

        self._append_timeline_event("qa", target_s, stamp, qa_item.question_text)

        try:
            with open(VOICE_NOTES_FILE, "a", encoding="utf-8") as f:
                f.write(f"[{stamp} | Slide {target_s} | PARKED Q&A] {qa_item.question_text}\n")
        except Exception as e:
            self._notify_error("Voice Notes Write Failed", f"Could not append Q&A to voice notes file:\n{e}")

        if self.notes_text_widget is not None and self.notes_text_widget.winfo_exists():
            if self.notes_text_widget.get("1.0", tk.END).strip():
                self.notes_text_widget.insert(tk.END, "\n\n")
            self.notes_text_widget.insert(tk.END, f"[{stamp} • Slide {target_s}] ", "header_tag")
            self.notes_text_widget.insert(tk.END, " 📌 PARKED Q&A ", "qa_tag")
            self.notes_text_widget.insert(tk.END, " " + qa_item.question_text)
            self.notes_text_widget.see(tk.END)

        self._refresh_open_qa_modal_if_visible()
        self._set_status_safe(f"📌 Parked Q&A on Slide #{target_s} [{stamp}] (Say 'Show questions' anytime)", "#6D28D9")
        return True

    def prompt_park_qa_dialog(self):
        self._show_window()
        win_t = self.os_dispatcher._get_active_window_title() if self.os_dispatcher else ""
        s_num, _, _ = self.slide_tracker.get_live_slide_info(win_t)
        q_txt = simpledialog.askstring(
            "Park Audience Question",
            f"Question or follow-up to park for Slide #{s_num}:",
            parent=self.note_win
        )
        if q_txt and q_txt.strip():
            self.park_question_on_current_slide(q_txt.strip(), slide_override=s_num, show_window=True)

    def toggle_star_current_slide(self, slide_override=None, force_true=False, force_false=False, show_window=False):
        if show_window:
            self._show_window()
        win_t = self.os_dispatcher._get_active_window_title() if self.os_dispatcher else ""
        s_num, deck, _ = self.slide_tracker.get_live_slide_info(win_t)
        target_s = max(1, int(slide_override if slide_override is not None else s_num))
        self.kb.set_deck_title(deck)

        curr = self.kb.get_slide_entry(target_s)
        needs_toggle = False
        if force_true and not curr.starred:
            needs_toggle = True
        elif force_false and curr.starred:
            needs_toggle = True
        elif not force_true and not force_false:
            needs_toggle = True

        if needs_toggle:
            updated = self.kb.toggle_slide_star(target_s)
        else:
            updated = curr

        stamp = time.strftime("%H:%M:%S")
        if updated.starred and needs_toggle:
            pic_path = SlideContextTracker.capture_current_slide_picture(target_s, label="STARRED")
            if pic_path:
                self.kb.record_slide_snapshot(
                    target_s,
                    pic_path,
                    caption=f"Starred Slide #{target_s} picture",
                    timestamp=stamp,
                )

        self._refresh_star_button_ui(updated)
        self._update_slide_badge()

        if needs_toggle:
            if updated.starred:
                msg = f"Marked Slide #{target_s} as important."
                self._append_timeline_event("star", target_s, stamp, msg)
                if self.notes_text_widget is not None and self.notes_text_widget.winfo_exists():
                    if self.notes_text_widget.get("1.0", tk.END).strip():
                        self.notes_text_widget.insert(tk.END, "\n\n")
                    self.notes_text_widget.insert(tk.END, f"[{stamp} • Slide {target_s}] ", "header_tag")
                    self.notes_text_widget.insert(tk.END, " ⭐ STARRED ", "star_tag")
                    self.notes_text_widget.insert(tk.END, " " + msg)
                    self.notes_text_widget.see(tk.END)
                self._set_status_safe(f"⭐ Starred Slide #{target_s} & captured slide image", "#B91C1C")
            else:
                msg = f"Unstarred Slide #{target_s}."
                self._append_timeline_event("unstar", target_s, stamp, msg)
                if self.notes_text_widget is not None and self.notes_text_widget.winfo_exists():
                    if self.notes_text_widget.get("1.0", tk.END).strip():
                        self.notes_text_widget.insert(tk.END, "\n\n")
                    self.notes_text_widget.insert(tk.END, f"[{stamp} • Slide {target_s}] ", "header_tag")
                    self.notes_text_widget.insert(tk.END, " ☆ UNSTARRED ", "cmd_tag")
                    self.notes_text_widget.insert(tk.END, " " + msg)
                    self.notes_text_widget.see(tk.END)
                self._set_status_safe(f"Unstarred Slide #{target_s}", "#475569")

    def _refresh_star_button_ui(self, entry: SlideTraceEntry | None = None):
        if self.star_btn_lbl is None or not self.star_btn_lbl.winfo_exists():
            return
        if entry is None:
            win_t = self.os_dispatcher._get_active_window_title() if self.os_dispatcher else ""
            s_num, _, _ = self.slide_tracker.get_live_slide_info(win_t)
            entry = self.kb.get_slide_entry(s_num)
        if entry.starred:
            self.star_btn_lbl.configure(text="★ Starred", fg="#FFFFFF", bg="#DC2626")
        else:
            self.star_btn_lbl.configure(text="☆ Star Slide", fg="#713F12", bg="#FDE047")

    def _toggle_compact_mode(self, tw, body_container):
        if not self._is_compact:
            self._saved_geometry = tw.geometry()
            body_container.pack_forget()
            tw.minsize(self.MIN_W, 92)
            tw.geometry(f"{max(tw.winfo_width(), self.MIN_W)}x96+{tw.winfo_x()}+{tw.winfo_y()}")
            self._is_compact = True
        else:
            body_container.pack(fill="both", expand=True)
            tw.minsize(self.MIN_W, self.MIN_H)
            if self._saved_geometry:
                tw.geometry(self._saved_geometry)
            else:
                tw.geometry(f"{self.DEFAULT_W}x{self.DEFAULT_H}+{tw.winfo_x()}+{tw.winfo_y()}")
            self._is_compact = False

    def _get_ordered_session_stream(self, starred_only=False) -> list[dict]:
        """Returns session items strictly in chronological order (oldest at top -> newest going down)."""
        starred_slides_map = {s.slide_number: s for s in self.kb.get_starred_slides()}
        bookmarked_set = set(self.slide_tracker.bookmark_queue)

        if self._timeline_events:
            ordered = sorted(self._timeline_events, key=lambda e: (e["timestamp"], e["seq"]))
            result = []
            slide_snaps = {}
            for rec in self.kb.get_all_slides_sorted():
                slide_snaps[rec.slide_number] = list(rec.snapshots)
            used_snap_ids = set()

            for ev in ordered:
                s_num = ev["slide_number"]
                is_slide_starred = s_num in starred_slides_map
                is_slide_bookmarked = s_num in bookmarked_set
                enriched = dict(ev)
                enriched["slide_starred"] = is_slide_starred
                enriched["slide_bookmarked"] = is_slide_bookmarked
                if starred_only and not is_slide_starred:
                    continue
                result.append(enriched)
                if ev["kind"] == "star":
                    for sp in slide_snaps.get(s_num, []):
                        sid = sp.get("id") or sp.get("path")
                        if sid not in used_snap_ids and sp.get("timestamp") == ev["timestamp"]:
                            used_snap_ids.add(sid)
                            result.append({
                                "kind": "snapshot",
                                "slide_number": s_num,
                                "timestamp": sp.get("timestamp") or ev["timestamp"],
                                "seq": ev["seq"] + 0.5,
                                "text": sp.get("caption", f"Starred Slide #{s_num} picture"),
                                "path": sp.get("path", ""),
                                "slide_starred": is_slide_starred,
                                "slide_bookmarked": is_slide_bookmarked,
                            })
            return result

        fallback = []
        for ev in self.kb.get_session_timeline_chronological(starred_only=starred_only):
            s_num = ev["slide_number"]
            item = dict(ev)
            item["slide_starred"] = s_num in starred_slides_map
            item["slide_bookmarked"] = s_num in bookmarked_set
            fallback.append(item)
        fallback.sort(key=lambda e: (e["timestamp"], e.get("order", 0), e["slide_number"]))
        return fallback

    def _sync_notes_from_kb(self):
        if self.notes_text_widget is None or not self.notes_text_widget.winfo_exists():
            return
        self.notes_text_widget.delete("1.0", tk.END)
        first = True
        for ev in self._get_ordered_session_stream(starred_only=False):
            if ev["kind"] == "snapshot" and ev["text"].startswith("Starred Slide #"):
                continue
            if not first:
                self.notes_text_widget.insert(tk.END, "\n\n")
            first = False
            s_num = ev["slide_number"]
            self.notes_text_widget.insert(tk.END, f"[{ev['timestamp']} • Slide {s_num}] ", "header_tag")
            if ev["kind"] == "star":
                self.notes_text_widget.insert(tk.END, " ⭐ STARRED ", "star_tag")
                self.notes_text_widget.insert(tk.END, " " + ev["text"])
            elif ev["kind"] == "unstar":
                self.notes_text_widget.insert(tk.END, " ☆ UNSTARRED ", "cmd_tag")
                self.notes_text_widget.insert(tk.END, " " + ev["text"])
            elif ev["kind"] == "bookmark":
                self.notes_text_widget.insert(tk.END, " 📌 PIN QUEUE ", "cmd_tag")
                self.notes_text_widget.insert(tk.END, " " + ev["text"])
            elif ev["kind"] == "speech":
                self.notes_text_widget.insert(tk.END, ev["text"])
            elif ev["kind"] == "qa":
                self.notes_text_widget.insert(tk.END, " 📌 PARKED Q&A ", "qa_tag")
                self.notes_text_widget.insert(tk.END, " " + ev["text"])
            elif ev["kind"] == "snapshot":
                self.notes_text_widget.insert(tk.END, " 📸 IMAGE ", "imp_tag")
                self.notes_text_widget.insert(tk.END, " " + ev["text"])
        self.notes_text_widget.see(tk.END)

    def _build_window_hidden(self):
        if self.note_win is not None and self.note_win.winfo_exists():
            return

        sw = self.root.winfo_screenwidth()
        start_x = max(20, sw - self.DEFAULT_W - 28)
        start_y = 76

        self.note_win = tw = tk.Toplevel(self.root)
        tw.overrideredirect(True)
        tw.geometry(f"{self.DEFAULT_W}x{self.DEFAULT_H}+{start_x}+{start_y}")
        tw.minsize(self.MIN_W, self.MIN_H)
        tw.attributes("-topmost", True)
        tw.configure(bg="#FACC15", highlightthickness=2, highlightbackground="#CA8A04")

        header = tk.Frame(tw, bg="#FDE047", padx=10, pady=7)
        header.pack(fill="x")

        tk.Label(
            header, text="🎙️ LIVE SESSION LOG",
            font=("Segoe UI", 9, "bold"), fg="#713F12", bg="#FDE047"
        ).pack(side="left")

        close_btn = tk.Label(
            header, text=" ✕ ", font=("Segoe UI", 9, "bold"),
            fg="#713F12", bg="#FDE047", cursor="hand2"
        )
        close_btn.pack(side="right")
        close_btn.bind("<Button-1>", lambda e: self._hide_sticky_window_only())

        share_btn = tk.Label(
            header, text=" 📤 Review & Share ", font=("Segoe UI", 8, "bold"),
            fg="#FFFFFF", bg="#136DEC", padx=9, pady=3, cursor="hand2"
        )
        share_btn.pack(side="right", padx=(0, 6))
        share_btn.bind("<Button-1>", lambda e: self.open_share_dialog())

        self.toggle_rec_btn = tk.Label(
            header,
            text=" ⏹ Stop Mic " if self.is_listening else " 🎙️ Start Mic ",
            font=("Segoe UI", 8, "bold"),
            fg="#FFFFFF",
            bg="#DC2626" if self.is_listening else "#16A34A",
            padx=9, pady=3, cursor="hand2"
        )
        self.toggle_rec_btn.pack(side="right", padx=(0, 6))
        self.toggle_rec_btn.bind("<Button-1>", lambda e: self.toggle_continuous_listening())

        body_container = tk.Frame(tw, bg="#FEF9C3")
        body_container.pack(fill="both", expand=True)

        compact_btn = tk.Label(
            header, text=" − ", font=("Segoe UI", 9, "bold"),
            fg="#713F12", bg="#FEF08A", padx=5, pady=1, cursor="hand2"
        )
        compact_btn.pack(side="right", padx=(0, 6))
        compact_btn.bind("<Button-1>", lambda e: self._toggle_compact_mode(tw, body_container))

        slide_strip = tk.Frame(body_container, bg="#FEF08A", padx=10, pady=5)
        slide_strip.pack(fill="x")
        win_t = self.os_dispatcher._get_active_window_title() if self.os_dispatcher else ""
        s_num, deck, _ = self.slide_tracker.get_live_slide_info(win_t)
        self.slide_badge_lbl = tk.Label(
            slide_strip, text=f"📑 Slide #{s_num} — {deck[:28]}",
            font=("Segoe UI", 8, "bold"), fg="#1E3A8A", bg="#FEF08A", anchor="w"
        )
        self.slide_badge_lbl.pack(side="left", fill="x", expand=True)

        tool_strip = tk.Frame(body_container, bg="#FEF08A", padx=10, pady=4)
        tool_strip.pack(fill="x")

        self.star_btn_lbl = tk.Label(
            tool_strip, text="☆ Star Slide", font=("Segoe UI", 8, "bold"),
            fg="#713F12", bg="#FDE047", highlightthickness=1, highlightbackground="#CA8A04",
            padx=9, pady=2, cursor="hand2"
        )
        self.star_btn_lbl.pack(side="left", padx=(0, 6))
        self.star_btn_lbl.bind("<Button-1>", lambda e: self.toggle_star_current_slide(show_window=True))

        starred_deck_btn = tk.Label(
            tool_strip, text="⭐ Starred List", font=("Segoe UI", 8, "bold"),
            fg="#991B1B", bg="#FEE2E2", highlightthickness=1, highlightbackground="#FCA5A5",
            padx=9, pady=2, cursor="hand2"
        )
        starred_deck_btn.pack(side="left", padx=(0, 6))
        starred_deck_btn.bind("<Button-1>", lambda e: self.open_starred_slides_deck_dialog())

        view_qa_btn = tk.Label(
            tool_strip, text="📌 Saved Q&A", font=("Segoe UI", 8, "bold"),
            fg="#5B21B6", bg="#EDE9FE", highlightthickness=1, highlightbackground="#C4B5FD",
            padx=9, pady=2, cursor="hand2"
        )
        view_qa_btn.pack(side="right", padx=(6, 0))
        view_qa_btn.bind("<Button-1>", lambda e: self.open_saved_questions_dialog(show_log_behind=True))

        park_qa_btn = tk.Label(
            tool_strip, text="+ Park Q&A", font=("Segoe UI", 8, "bold"),
            fg="#FFFFFF", bg="#6D28D9", padx=9, pady=2, cursor="hand2"
        )
        park_qa_btn.pack(side="right")
        park_qa_btn.bind("<Button-1>", lambda e: self.prompt_park_qa_dialog())

        self.status_lbl = tk.Label(
            body_container, text="Start on Slide 1 -> navigate via WAVE. Voice: 'Bookmark/Return slide', 'Star slide', 'Focus', 'Show questions'.",
            font=("Segoe UI", 8, "bold"), fg="#92400E", bg="#FEF9C3", anchor="w", padx=10, pady=3
        )
        self.status_lbl.pack(fill="x")

        pred_bar = tk.Frame(body_container, bg="#FEF9C3", padx=8, pady=3)
        pred_bar.pack(fill="x", padx=4)

        tk.Label(
            pred_bar, text="Actions:", font=("Segoe UI", 7, "bold"),
            fg="#854D0E", bg="#FEF9C3"
        ).pack(side="left", padx=(2, 4))

        self.pred_chips_frame = tk.Frame(pred_bar, bg="#FEF9C3")
        self.pred_chips_frame.pack(side="left", fill="x", expand=True)
        self._refresh_action_chips()

        text_frame = tk.Frame(body_container, bg="#FEF9C3", padx=8, pady=4)
        text_frame.pack(fill="both", expand=True)

        scrollbar = tk.Scrollbar(text_frame, orient="vertical")
        scrollbar.pack(side="right", fill="y")

        self.notes_text_widget = tk.Text(
            text_frame, font=("Segoe UI", 9), fg="#0F172A", bg="#FFFBEB",
            wrap="word", relief="flat", padx=10, pady=8, height=8,
            yscrollcommand=scrollbar.set, highlightthickness=1, highlightbackground="#FDE68A"
        )
        self.notes_text_widget.pack(side="left", fill="both", expand=True)
        scrollbar.config(command=self.notes_text_widget.yview)

        self.notes_text_widget.tag_configure("header_tag", font=("Segoe UI", 8, "bold"), foreground="#1E40AF")
        self.notes_text_widget.tag_configure("imp_tag", font=("Segoe UI", 8, "bold"), foreground="#B91C1C", background="#FEE2E2")
        self.notes_text_widget.tag_configure("star_tag", font=("Segoe UI", 8, "bold"), foreground="#92400E", background="#FDE047")
        self.notes_text_widget.tag_configure("cmd_tag", font=("Segoe UI", 8, "bold"), foreground="#15803D", background="#DCFCE7")
        self.notes_text_widget.tag_configure("qa_tag", font=("Segoe UI", 8, "bold"), foreground="#5B21B6", background="#EDE9FE")

        bottom_bar = tk.Frame(body_container, bg="#FDE047", padx=8, pady=7)
        bottom_bar.pack(fill="x", side="bottom")

        self.entry_box = tk.Entry(
            bottom_bar, textvariable=self.entry_var,
            font=("Segoe UI", 9), bg="#FFFFFF", fg="#0F172A", relief="flat",
            highlightthickness=1, highlightbackground="#EAB308"
        )
        self.entry_box.pack(side="left", fill="x", expand=True, padx=(0, 6), ipady=4)
        self.entry_box.bind("<Return>", lambda e: self._submit_entry_box())

        clear_btn = tk.Label(
            bottom_bar, text="Clear", font=("Segoe UI", 8, "bold"),
            fg="#713F12", bg="#FEF9C3", padx=8, pady=4, cursor="hand2"
        )
        clear_btn.pack(side="right", padx=(4, 4))
        clear_btn.bind("<Button-1>", lambda e: self._clear_notes())

        save_btn = tk.Label(
            bottom_bar, text="Add", font=("Segoe UI", 8, "bold"),
            fg="#FFFFFF", bg="#CA8A04", padx=10, pady=4, cursor="hand2"
        )
        save_btn.pack(side="right")
        save_btn.bind("<Button-1>", lambda e: self._submit_entry_box())

        resize_grip = tk.Label(
            bottom_bar, text=" ⤡ ", font=("Segoe UI", 10, "bold"),
            fg="#713F12", bg="#FDE047", cursor="size_nw_se"
        )
        resize_grip.pack(side="right", padx=(2, 0))

        drag_state = {"mode": None, "x_root": 0, "y_root": 0, "x": 0, "y": 0, "w": 0, "h": 0}

        def _detect_edge_mode(event):
            w = max(tw.winfo_width(), 1)
            h = max(tw.winfo_height(), 1)
            px, py = event.x, event.y
            near_right = (w - px) <= self.EDGE_TOL
            near_left = px <= self.EDGE_TOL
            near_bottom = (h - py) <= self.EDGE_TOL
            if near_right and near_bottom:
                return "se"
            if near_left and near_bottom:
                return "sw"
            if near_right:
                return "e"
            if near_left:
                return "w"
            if near_bottom:
                return "s"
            return None

        def _on_win_motion(event):
            if drag_state["mode"]:
                return
            mode = _detect_edge_mode(event)
            cur_map = {
                "se": "size_nw_se",
                "sw": "size_ne_sw",
                "e": "sb_h_double_arrow",
                "w": "sb_h_double_arrow",
                "s": "sb_v_double_arrow",
            }
            tw.configure(cursor=cur_map.get(mode, ""))

        def _begin_drag_or_resize(event, forced_mode=None):
            mode = forced_mode or _detect_edge_mode(event)
            drag_state.update({
                "mode": mode or "move",
                "x_root": event.x_root,
                "y_root": event.y_root,
                "x": tw.winfo_x(),
                "y": tw.winfo_y(),
                "w": max(tw.winfo_width(), self.MIN_W),
                "h": max(tw.winfo_height(), 92 if self._is_compact else self.MIN_H),
            })

        def _do_drag_or_resize(event):
            mode = drag_state["mode"]
            if not mode:
                return
            dx = event.x_root - drag_state["x_root"]
            dy = event.y_root - drag_state["y_root"]
            min_h = 92 if self._is_compact else self.MIN_H

            if mode == "move":
                tw.geometry(f"+{drag_state['x'] + dx}+{drag_state['y'] + dy}")
                return

            nx, ny = drag_state["x"], drag_state["y"]
            nw, nh = drag_state["w"], drag_state["h"]

            if "e" in mode:
                nw = max(self.MIN_W, drag_state["w"] + dx)
            if "w" in mode:
                cand_w = max(self.MIN_W, drag_state["w"] - dx)
                nx = drag_state["x"] + (drag_state["w"] - cand_w)
                nw = cand_w
            if "s" in mode:
                nh = max(min_h, drag_state["h"] + dy)

            tw.geometry(f"{int(nw)}x{int(nh)}+{int(nx)}+{int(ny)}")
            if not self._is_compact:
                self._saved_geometry = f"{int(nw)}x{int(nh)}+{int(nx)}+{int(ny)}"

        def _end_drag_or_resize(event):
            drag_state["mode"] = None
            tw.configure(cursor="")

        tw.bind("<Motion>", _on_win_motion)
        tw.bind("<ButtonPress-1>", lambda e: _begin_drag_or_resize(e) if _detect_edge_mode(e) else None)
        tw.bind("<B1-Motion>", _do_drag_or_resize)
        tw.bind("<ButtonRelease-1>", _end_drag_or_resize)

        header.bind("<ButtonPress-1>", lambda e: _begin_drag_or_resize(e, "move"))
        header.bind("<B1-Motion>", _do_drag_or_resize)
        header.bind("<ButtonRelease-1>", _end_drag_or_resize)
        header.bind("<Double-Button-1>", lambda e: self._toggle_compact_mode(tw, body_container))

        resize_grip.bind("<ButtonPress-1>", lambda e: _begin_drag_or_resize(e, "se"))
        resize_grip.bind("<B1-Motion>", _do_drag_or_resize)
        resize_grip.bind("<ButtonRelease-1>", _end_drag_or_resize)

        self._refresh_star_button_ui()
        tw.withdraw()

    def _show_window(self):
        self._build_window_hidden()
        if self.note_win is not None and self.note_win.winfo_exists():
            self.note_win.deiconify()
            self.note_win.attributes("-topmost", True)
            self._sync_notes_from_kb()
            self._update_slide_badge()
            self._refresh_star_button_ui()

    def _update_slide_badge(self):
        win_t = self.os_dispatcher._get_active_window_title() if self.os_dispatcher else ""
        s_num, deck, _ = self.slide_tracker.get_live_slide_info(win_t)
        entry = self.kb.get_slide_entry(s_num)

        if self.slide_badge_lbl is not None and self.slide_badge_lbl.winfo_exists():
            star_mark = " ⭐" if entry.starred else ""
            qa_mark = f" 📌{len(entry.qa_items)}" if entry.qa_items else ""
            q_list = list(self.slide_tracker.bookmark_queue)
            bm_mark = f" [Queue: {','.join(str(x) for x in q_list)}]" if q_list else ""
            self.slide_badge_lbl.configure(text=f"📑 Slide #{s_num}{star_mark}{qa_mark}{bm_mark} — {deck[:24]}")
            self._refresh_star_button_ui(entry)

    def _clear_notes(self):
        self.kb.clear_all_slides()
        self._timeline_events.clear()
        self._timeline_seq = 0
        if self.notes_text_widget is not None and self.notes_text_widget.winfo_exists():
            self.notes_text_widget.delete("1.0", tk.END)
        self._refresh_open_qa_modal_if_visible()

    def _refresh_action_chips(self):
        if self.pred_chips_frame is None or not self.pred_chips_frame.winfo_exists():
            return
        for child in self.pred_chips_frame.winfo_children():
            child.destroy()

        actions = [
            ("📌 Pin Slide", lambda: self.on_bookmark_command("pin") if self.on_bookmark_command else None),
            ("↩ Return Next", lambda: self.on_bookmark_command("return") if self.on_bookmark_command else None),
            ("🔍 Zoom 150%", lambda: self.on_zoom_percent(150) if self.on_zoom_percent else None),
            ("🔍 Zoom 100%", lambda: self.on_zoom_percent(100) if self.on_zoom_percent else None),
        ]
        for label_txt, fn in actions:
            chip = tk.Label(
                self.pred_chips_frame, text=label_txt, font=("Segoe UI", 7, "bold"),
                fg="#1E40AF", bg="#DBEAFE", padx=6, pady=2, cursor="hand2"
            )
            chip.pack(side="left", padx=2)
            chip.bind("<Button-1>", lambda e, cb=fn: cb())

    def _hide_sticky_window_only(self):
        if self.note_win is not None and self.note_win.winfo_exists():
            self.note_win.withdraw()
        for modal_attr in ("qa_modal", "starred_modal"):
            modal_win = getattr(self, modal_attr, None)
            if modal_win is not None and modal_win.winfo_exists():
                try:
                    modal_win.destroy()
                except Exception:
                    pass
            setattr(self, modal_attr, None)

    def _submit_entry_box(self):
        txt = self.entry_var.get().strip()
        if txt:
            self.entry_var.set("")
            polished, last_w = PredictiveContextSpeechEngine.polish_sentence(txt)
            if last_w:
                self.last_spoken_word = last_w
            self.add_note_entry(polished, show_window=True)

    def add_ink_snapshot_note(self, slide_num, snapshot_path, caption=None, bbox=None):
        if not snapshot_path:
            return
        stamp = time.strftime("%H:%M:%S")
        win_t = self.os_dispatcher._get_active_window_title() if self.os_dispatcher else ""
        _, deck, _ = self.slide_tracker.get_live_slide_info(win_t)
        self.kb.set_deck_title(deck)
        slide_label = f"Slide {int(slide_num)}"
        text = caption or f"Slide ink snapshot ({os.path.basename(snapshot_path)})."
        abs_snap = os.path.abspath(snapshot_path)

        self.kb.record_slide_snapshot(
            slide_number=int(slide_num),
            snapshot_path=abs_snap,
            caption=text,
            bbox=bbox,
            timestamp=stamp,
        )
        self._append_timeline_event("snapshot", int(slide_num), stamp, text, path=abs_snap)

        try:
            with open(VOICE_NOTES_FILE, "a", encoding="utf-8") as f:
                f.write(f"[{stamp} | {slide_label} | SNAPSHOT] {text} -> {abs_snap}\n")
        except Exception as e:
            self._notify_error("Voice Notes Write Failed", f"Could not write ink snapshot entry:\n{e}")

        if self.notes_text_widget is not None and self.notes_text_widget.winfo_exists():
            if self.notes_text_widget.get("1.0", tk.END).strip():
                self.notes_text_widget.insert(tk.END, "\n\n")
            self.notes_text_widget.insert(tk.END, f"[{stamp} • {slide_label}] ", "header_tag")
            self.notes_text_widget.insert(tk.END, " ✏️ SNAPSHOT ", "imp_tag")
            self.notes_text_widget.insert(tk.END, " " + text)
            self.notes_text_widget.see(tk.END)
        self._set_status_safe(f"✓ Saved ink snapshot on {slide_label}!", "#15803D")

    def add_note_entry(self, text, slide_override=None, time_override=None, snapshot_path=None, show_window=False):
        text = (text or "").strip()
        if not text:
            return False

        now_mono = time.perf_counter()
        if self._pending_qa_capture and now_mono > self._pending_qa_deadline:
            self._pending_qa_capture = False
            self._pending_qa_deadline = 0.0

        stamp = time_override or time.strftime("%H:%M:%S")
        win_t = self.os_dispatcher._get_active_window_title() if self.os_dispatcher else ""
        s_num, deck, s_title = self.slide_tracker.get_live_slide_info(win_t)
        self.kb.set_deck_title(deck)
        target_s = max(1, int(slide_override if slide_override is not None else s_num))
        slide_label = f"Slide {target_s}" if slide_override is not None else f"Slide {s_num}: {s_title}"

        parked_q = PredictiveContextSpeechEngine.extract_park_qa_command(text)
        if parked_q:
            self._pending_qa_capture = False
            self._pending_qa_deadline = 0.0
            self._schedule_delayed_command(lambda pq=parked_q, ts=target_s, sw=show_window: (
                self.park_question_on_current_slide(pq, slide_override=ts, show_window=sw)
            ))
            return True

        has_other_cmd = (
            PredictiveContextSpeechEngine.extract_close_log_command(text)
            or PredictiveContextSpeechEngine.extract_show_questions_command(text)
            or PredictiveContextSpeechEngine.extract_sync_current_slide_command(text) is not None
            or PredictiveContextSpeechEngine.extract_slide_jump_command(text) is not None
        )
        if self._pending_qa_capture and not has_other_cmd:
            self._pending_qa_capture = False
            self._pending_qa_deadline = 0.0
            return self.park_question_on_current_slide(text, slide_override=target_s, show_window=show_window)

        sync_slide = PredictiveContextSpeechEngine.extract_sync_current_slide_command(text)
        if sync_slide is not None:
            self._pending_qa_capture = False
            self._schedule_delayed_command(lambda s=sync_slide: (
                self.slide_tracker.set_slide(s),
                self._update_slide_badge(),
                self._set_status_safe(f"📑 Synced current slide to Slide #{s}", "#136DEC"),
            ))
            return True

        if PredictiveContextSpeechEngine.extract_show_questions_command(text):
            self._pending_qa_capture = False
            self._schedule_delayed_command(lambda: self.open_saved_questions_dialog(show_log_behind=True))
            return True

        if PredictiveContextSpeechEngine.extract_close_log_command(text):
            self._pending_qa_capture = False
            self._schedule_delayed_command(lambda: (
                self._hide_sticky_window_only(),
                self._set_status_safe("Log closed by voice", "#475569"),
            ))
            return True

        if PredictiveContextSpeechEngine.is_exact_focus_word(text):
            self._schedule_delayed_command(lambda: (
                self.on_focus_word() if self.on_focus_word else None,
                self._set_status_safe("🔦 Toggled Focus Spotlight ('focus')", "#136DEC"),
            ))
            return True

        zoom_pct = PredictiveContextSpeechEngine.extract_zoom_percent_command(text)
        if zoom_pct is not None and self.on_zoom_percent:
            self._schedule_delayed_command(lambda zp=zoom_pct: (
                self.on_zoom_percent(zp),
                self._set_status_safe(f"🔍 Zoom set to {zp}% by voice", "#136DEC"),
            ))
            return True

        zoom_cmd = PredictiveContextSpeechEngine.extract_zoom_mode_command(text)
        if zoom_cmd and self.on_zoom_command:
            self._schedule_delayed_command(lambda zc=zoom_cmd: (
                self.on_zoom_command(zc == "unlock"),
                self._set_status_safe(f"🔍 Zoom {zc.upper()}ED by voice", "#136DEC"),
            ))
            return True

        bm_cmd = PredictiveContextSpeechEngine.extract_bookmark_command(text)
        if bm_cmd and self.on_bookmark_command:
            self._schedule_delayed_command(lambda bc=bm_cmd: self.on_bookmark_command(bc))
            return True

        jump_target = PredictiveContextSpeechEngine.extract_slide_jump_command(text)
        if jump_target is not None:
            def _do_jump(jt=jump_target, sw=show_window, st=stamp):
                if self.on_jump_to_slide:
                    self.on_jump_to_slide(jt)
                if sw:
                    self._show_window()
                self._update_slide_badge()
                self._set_status_safe(f"🎯 Jumped to Slide {jt}! (Mic still ON)", "#136DEC")
                self._append_timeline_event("jump", jt, st, f"Jumped to Slide {jt}")
                if self.notes_text_widget is not None and self.notes_text_widget.winfo_exists():
                    if self.notes_text_widget.get("1.0", tk.END).strip():
                        self.notes_text_widget.insert(tk.END, "\n")
                    self.notes_text_widget.insert(tk.END, f"[{st}] ", "header_tag")
                    self.notes_text_widget.insert(tk.END, f" 🎯 JUMPED TO SLIDE {jt} ", "cmd_tag")
                    self.notes_text_widget.insert(tk.END, "\n")
                    self.notes_text_widget.see(tk.END)

            self._schedule_delayed_command(_do_jump)
            return True

        low_trigger_only = re.sub(r"[^\w\s]", "", PredictiveContextSpeechEngine.normalize_raw_transcript(text).lower()).strip()
        if low_trigger_only in {
            "save question", "safe question", "save a question",
            "park question", "park this question", "question for later"
        }:
            self._pending_qa_capture = True
            self._pending_qa_deadline = time.perf_counter() + self.QA_FOLLOWUP_WAIT_SEC
            self._set_status_safe(
                f"📌 'Save question' heard — speak your question ({self.QA_FOLLOWUP_WAIT_SEC:.1f}s window)...",
                "#6D28D9",
            )
            return True

        star_cmd = PredictiveContextSpeechEngine.extract_star_slide_command(text)
        if star_cmd == "STAR":
            self._schedule_delayed_command(lambda ts=target_s, sw=show_window: (
                self.toggle_star_current_slide(slide_override=ts, force_true=True, show_window=sw)
            ))
            return True
        elif star_cmd == "UNSTAR":
            self._schedule_delayed_command(lambda ts=target_s, sw=show_window: (
                self.toggle_star_current_slide(slide_override=ts, force_false=True, show_window=sw)
            ))
            return True

        seg = self.kb.record_spoken_segment(target_s, text, timestamp=stamp)
        clean_line = seg.clean_text if seg else text
        self._append_timeline_event("speech", target_s, stamp, clean_line)
        abs_snap = os.path.abspath(snapshot_path) if snapshot_path else None

        try:
            with open(VOICE_NOTES_FILE, "a", encoding="utf-8") as f:
                snap_suffix = f" [Snapshot: {abs_snap}]" if abs_snap else ""
                f.write(f"[{stamp} | {slide_label}] {clean_line}{snap_suffix}\n")
        except Exception as e:
            self._notify_error("Voice Notes Write Failed", f"Could not append spoken note:\n{e}")

        if show_window:
            self._show_window()
        if self.notes_text_widget is not None and self.notes_text_widget.winfo_exists():
            if self.notes_text_widget.get("1.0", tk.END).strip():
                self.notes_text_widget.insert(tk.END, "\n\n")
            self.notes_text_widget.insert(tk.END, f"[{stamp} • {slide_label}] ", "header_tag")
            self.notes_text_widget.insert(tk.END, clean_line)
            if abs_snap:
                self.notes_text_widget.insert(tk.END, f" [📸 {os.path.basename(abs_snap)}]", "cmd_tag")
            self.notes_text_widget.see(tk.END)
        self._set_status_safe(f"✓ Logged on Slide #{target_s} [{stamp}]", "#15803D")
        return False

    def _build_formatted_markdown_and_html(self, starred_only=False):
        if not self.kb.has_any_content() and not self._timeline_events:
            return "", ""

        deck_name = self.kb.deck_title or "WAVE Presentation"
        date_str = time.strftime("%Y-%m-%d %H:%M")
        stream = self._get_ordered_session_stream(starred_only=starred_only)

        md_lines = [
            f"# {deck_name} — Chronological Session Log",
            f"**Session:** `{self.kb.session_id}` • **Generated:** {date_str}",
            "",
        ]
        html_blocks = []

        for ev in stream:
            kind = ev["kind"]
            s_num = ev["slide_number"]
            ts = ev["timestamp"]
            txt = ev["text"]
            is_starred = bool(ev.get("slide_starred"))
            is_bookmarked = bool(ev.get("slide_bookmarked"))

            badges_md = []
            badges_html = []
            if is_starred or kind == "star":
                badges_md.append("⭐ STARRED")
                badges_html.append('<span style="background:#FEE2E2; color:#991B1B; border:1px solid #FCA5A5; padding:2px 8px; border-radius:4px; font-size:11px; font-weight:700; margin-left:6px;">⭐ STARRED IMPORTANT</span>')
            if is_bookmarked or kind == "bookmark":
                badges_md.append("📌 PINNED")
                badges_html.append('<span style="background:#DBEAFE; color:#1E40AF; border:1px solid #93C5FD; padding:2px 8px; border-radius:4px; font-size:11px; font-weight:700; margin-left:6px;">📌 BOOKMARKED</span>')
            if kind == "qa":
                badges_md.append("📌 PARKED Q&A")
                badges_html.append('<span style="background:#EDE9FE; color:#5B21B6; border:1px solid #C4B5FD; padding:2px 8px; border-radius:4px; font-size:11px; font-weight:700; margin-left:6px;">❓ AUDIENCE Q&A</span>')

            badge_md_str = f" [{' | '.join(badges_md)}]" if badges_md else ""
            badge_html_str = "".join(badges_html)

            if kind == "qa":
                card_bg = "#F5F3FF"
                border_col = "#7C3AED"
                md_lines.append(f"- `[{ts}]` **Slide {s_num}**{badge_md_str}: **{txt}**")
            elif kind == "star":
                card_bg = "#FEF2F2"
                border_col = "#DC2626"
                md_lines.append(f"- `[{ts}]` **Slide {s_num}**{badge_md_str}: ⭐ **{txt}**")
            elif kind == "bookmark":
                card_bg = "#EFF6FF"
                border_col = "#2563EB"
                md_lines.append(f"- `[{ts}]` **Slide {s_num}**{badge_md_str}: 📌 {txt}")
            elif kind == "snapshot":
                card_bg = "#F0FDF4" if not is_starred else "#FEF2F2"
                border_col = "#DC2626" if is_starred else "#16A34A"
                p_str = ev.get("path", "")
                file_note = f" (`{Path(p_str).name}`)" if p_str else ""
                md_lines.append(f"- `[{ts}]` **Slide {s_num}**{badge_md_str}: 📸 {txt}{file_note}")
            else:
                card_bg = "#FFFBEB" if is_starred else ("#F0F9FF" if is_bookmarked else "#FFFFFF")
                border_col = "#DC2626" if is_starred else ("#2563EB" if is_bookmarked else "#CBD5E1")
                md_lines.append(f"- `[{ts}]` **Slide {s_num}**{badge_md_str}: {txt}")

            img_html = ""
            p_str = ev.get("path", "")
            if kind == "snapshot" and p_str and os.path.exists(p_str):
                img_uri = "file:///" + p_str.replace("\\", "/")
                img_html = f'<div style="margin-top:8px;"><img src="{img_uri}" alt="Slide Snapshot" style="max-width:100%; border-radius:6px; border:1px solid #CBD5E1;"></div>'

            html_blocks.append(f"""
            <div style="background:{card_bg}; border-left:5px solid {border_col}; border-top:1px solid #E2E8F0; border-right:1px solid #E2E8F0; border-bottom:1px solid #E2E8F0; border-radius:8px; padding:12px 16px; margin-bottom:12px;">
                <div style="font-size:12px; font-weight:700; color:#1E3A8A; margin-bottom:4px;">
                    <span style="font-family:Consolas,monospace; background:#E2E8F0; color:#0F172A; padding:2px 6px; border-radius:4px;">{html_mod.escape(ts)}</span>
                    <span style="margin-left:8px;">Slide #{s_num}</span>
                    {badge_html_str}
                </div>
                <div style="font-size:14px; color:#0F172A; line-height:1.45;">{html_mod.escape(txt)}</div>
                {img_html}
            </div>
            """)

        md_content = "\n".join(md_lines).strip()
        html_doc = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>{html_mod.escape(deck_name)} — Chronological Log</title></head>
<body style="font-family:'Segoe UI',Arial,sans-serif; background:#F8FAFC; padding:28px; max-width:860px; margin:auto;">
    <h1 style="color:#0F172A; margin-bottom:4px; font-size:22px;">📑 {html_mod.escape(deck_name)}</h1>
    <p style="color:#64748B; margin-top:0; font-size:13px;">Strictly Chronological Timeline (Oldest Top → Newest Bottom) • {html_mod.escape(date_str)}</p>
    <hr style="border:none; border-top:1px solid #E2E8F0; margin:18px 0;">
    {''.join(html_blocks) if html_blocks else '<p style="color:#64748B;">No items in timeline.</p>'}
</body></html>"""

        try:
            with open(SHARED_HANDOUT_MD, "w", encoding="utf-8") as f:
                f.write(md_content)
            with open(SHARED_HANDOUT_HTML, "w", encoding="utf-8") as f:
                f.write(html_doc)
        except Exception as e:
            self._notify_error("Handout File Write Failed", f"Could not write shared handout files:\n{e}")

        return md_content, html_doc

    @staticmethod
    def _load_pdf_font(size: int, bold: bool = False):
        candidates = []
        if os.name == "nt":
            win_fonts = Path(os.environ.get("WINDIR", "C:\\Windows")) / "Fonts"
            if bold:
                candidates.extend([win_fonts / "segoeuib.ttf", win_fonts / "arialbd.ttf"])
            candidates.extend([win_fonts / "segoeui.ttf", win_fonts / "arial.ttf"])
        for fp in candidates:
            if fp.exists():
                try:
                    return ImageFont.truetype(str(fp), size=size)
                except Exception:
                    pass
        return ImageFont.load_default()

    @staticmethod
    def _wrap_text_for_width(draw, text: str, font, max_w: int) -> list[str]:
        words = (text or "").split()
        if not words:
            return [""]
        lines = []
        curr = words[0]
        for w in words[1:]:
            test = f"{curr} {w}"
            bbox = draw.textbbox((0, 0), test, font=font)
            if (bbox[2] - bbox[0]) <= max_w:
                curr = test
            else:
                lines.append(curr)
                curr = w
        lines.append(curr)
        return lines

    def _export_pdf_handout(self, pdf_path: str, starred_only: bool = False):
        try:
            pages: list[Image.Image] = []
            page_w, page_h = 1240, 1754
            margin = 64
            content_w = page_w - 2 * margin

            title_font = self._load_pdf_font(26, bold=True)
            sub_font = self._load_pdf_font(16, bold=False)
            meta_font = self._load_pdf_font(16, bold=True)
            body_font = self._load_pdf_font(20, bold=False)
            body_bold_font = self._load_pdf_font(20, bold=True)

            def _new_page(is_first=False):
                img = Image.new("RGB", (page_w, page_h), "#F8FAFC")
                draw = ImageDraw.Draw(img)
                draw.rectangle([0, 0, page_w, 108], fill="#0F172A")
                draw.text((margin, 36), f"WAVE Session Log — {self.kb.deck_title}", fill="#FFFFFF", font=title_font)
                y_pos = 136
                if is_first:
                    draw.text(
                        (margin, y_pos),
                        f"Session: {self.kb.session_id}  •  Oldest (Top) to Newest (Bottom)",
                        fill="#475569",
                        font=sub_font,
                    )
                    y_pos += 40
                return img, draw, y_pos

            img, draw, y = _new_page(is_first=True)

            def _ensure_space(needed_h: int):
                nonlocal img, draw, y
                if y + needed_h > page_h - margin:
                    pages.append(img)
                    img, draw, y = _new_page(is_first=False)

            for ev in self._get_ordered_session_stream(starred_only=starred_only):
                kind = ev["kind"]
                s_num = ev["slide_number"]
                ts = ev["timestamp"]
                txt = ev["text"]
                is_starred = bool(ev.get("slide_starred"))
                is_bookmarked = bool(ev.get("slide_bookmarked"))

                tags = []
                if kind == "star" or is_starred:
                    tags.append("[STARRED IMPORTANT]")
                if kind == "bookmark" or is_bookmarked:
                    tags.append("[BOOKMARKED]")
                if kind == "qa":
                    tags.append("[AUDIENCE Q&A]")
                elif kind == "snapshot":
                    tags.append("[IMAGE]")
                elif kind == "unstar":
                    tags.append("[UNSTARRED]")

                tag_str = ("  " + " ".join(tags)) if tags else ""
                header_txt = f"[{ts} • Slide #{s_num}]{tag_str}"

                if kind == "qa":
                    box_bg = "#F5F3FF"
                    accent = "#5B21B6"
                    used_body_font = body_bold_font
                elif kind == "star" or is_starred:
                    box_bg = "#FEF2F2"
                    accent = "#B91C1C"
                    used_body_font = body_bold_font
                elif kind == "bookmark" or is_bookmarked:
                    box_bg = "#EFF6FF"
                    accent = "#1E40AF"
                    used_body_font = body_font
                elif kind == "snapshot":
                    box_bg = "#F0FDF4"
                    accent = "#15803D"
                    used_body_font = body_font
                else:
                    box_bg = "#FFFFFF"
                    accent = "#136DEC"
                    used_body_font = body_font

                wrapped_lines = self._wrap_text_for_width(draw, txt, used_body_font, content_w - 36)
                line_h = 28
                card_h = 44 + len(wrapped_lines) * line_h + 14

                _ensure_space(card_h + 14)
                draw.rectangle([margin, y, page_w - margin, y + card_h], fill=box_bg, outline="#CBD5E1", width=2)
                draw.rectangle([margin, y, margin + 8, y + card_h], fill=accent)
                draw.text((margin + 18, y + 10), header_txt, fill=accent, font=meta_font)

                ty = y + 40
                for ln in wrapped_lines:
                    draw.text((margin + 18, ty), ln, fill="#0F172A", font=used_body_font)
                    ty += line_h

                y += card_h + 14

                p_str = ev.get("path", "")
                if kind == "snapshot" and p_str and os.path.exists(p_str):
                    try:
                        snap_img = Image.open(p_str).convert("RGB")
                        max_w = content_w - 24
                        max_h = 520
                        snap_img.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)
                        _ensure_space(snap_img.height + 22)
                        img.paste(snap_img, (margin + 12, y))
                        y += snap_img.height + 20
                    except Exception as img_err:
                        print(f"[WARN] Could not paste snapshot into PDF: {img_err}")

            pages.append(img)
            out_path = Path(pdf_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            first_page, rest_pages = pages[0], pages[1:]
            first_page.save(str(out_path), "PDF", resolution=150.0, save_all=True, append_images=rest_pages)
        except Exception as e:
            self._notify_error("PDF Export Failed", f"Could not export PDF handout:\n{e}")

    def _render_formatted_preview(self, text_widget, starred_only=False):
        self._build_formatted_markdown_and_html(starred_only=starred_only)
        stream = self._get_ordered_session_stream(starred_only=starred_only)

        text_widget.configure(state="normal")
        text_widget.delete("1.0", tk.END)

        text_widget.insert(tk.END, f"{self.kb.deck_title}\n", "doc_title")
        text_widget.insert(tk.END, f"Session: {self.kb.session_id} • Oldest (Top) → Newest (Bottom)\n\n", "doc_sub")

        shown_any = False
        for ev in stream:
            shown_any = True
            kind = ev["kind"]
            s_num = ev["slide_number"]
            ts = ev["timestamp"]
            txt = ev["text"]
            is_starred = bool(ev.get("slide_starred"))
            is_bookmarked = bool(ev.get("slide_bookmarked"))

            text_widget.insert(tk.END, f"[{ts} • Slide #{s_num}] ", "time_tag")

            if kind == "star" or is_starred:
                text_widget.insert(tk.END, " ⭐ STARRED ", "star_head")
                text_widget.insert(tk.END, " ")
            if kind == "bookmark" or is_bookmarked:
                text_widget.insert(tk.END, " 📌 PINNED ", "bm_head")
                text_widget.insert(tk.END, " ")
            if kind == "qa":
                text_widget.insert(tk.END, " 📌 PARKED Q&A ", "qa_head")
                text_widget.insert(tk.END, " ")
            elif kind == "snapshot":
                text_widget.insert(tk.END, " 📸 IMAGE ", "snap_txt")
                text_widget.insert(tk.END, " ")
            elif kind == "unstar":
                text_widget.insert(tk.END, " ☆ UNSTARRED ", "muted_txt")
                text_widget.insert(tk.END, " ")

            body_tag = "qa_head" if kind == "qa" else ("star_head" if (kind == "star" or is_starred) else ("bm_head" if (kind == "bookmark" or is_bookmarked) else "log_txt"))
            text_widget.insert(tk.END, f"{txt}\n\n", body_tag)

        if not shown_any:
            text_widget.insert(tk.END, "No matching items to display for this filter.\n", "muted_txt")

        text_widget.configure(state="disabled")

    def open_share_dialog(self, default_starred_only=False):
        if not self.kb.has_any_content() and not self._timeline_events:
            messagebox.showinfo("WAVE Review & Share", "Record, star, park a question, or type slide notes first!")
            return

        starred_only_var = tk.BooleanVar(value=bool(default_starred_only))

        modal = tk.Toplevel(self.root)
        modal.title("Traceable Session Review & Share")
        modal.geometry("620x500")
        modal.configure(bg="#FFFFFF")
        modal.lift()
        modal.focus_force()

        tk.Label(
            modal, text="📤 Chronological Session Review & Export",
            font=("Segoe UI", 14, "bold"), fg="#0F172A", bg="#FFFFFF", pady=10
        ).pack()

        top_ctrl = tk.Frame(modal, bg="#F8FAFC", padx=14, pady=6)
        top_ctrl.pack(fill="x", padx=20, pady=(0, 8))

        filter_cb = tk.Checkbutton(
            top_ctrl, text="Show Starred Slides Only",
            variable=starred_only_var, bg="#F8FAFC", fg="#0F172A",
            font=("Segoe UI", 9, "bold")
        )
        filter_cb.pack(side="left")

        banner_lbl = tk.Label(
            top_ctrl, text="✓ Sorted by time",
            font=("Segoe UI", 8, "bold"), fg="#15803D", bg="#DCFCE7", padx=8, pady=3
        )
        banner_lbl.pack(side="right")

        preview_box = tk.Text(
            modal, font=("Segoe UI", 9), bg="#F8FAFC", fg="#1E293B",
            wrap="word", height=14, highlightthickness=1, highlightbackground="#CBD5E1", padx=12, pady=10
        )
        preview_box.pack(fill="both", expand=True, padx=20, pady=(0, 10))
        preview_box.tag_configure("doc_title", font=("Segoe UI", 12, "bold"), foreground="#0F172A")
        preview_box.tag_configure("doc_sub", font=("Segoe UI", 8), foreground="#64748B")
        preview_box.tag_configure("qa_head", font=("Segoe UI", 9, "bold"), foreground="#5B21B6", background="#EDE9FE")
        preview_box.tag_configure("bm_head", font=("Segoe UI", 9, "bold"), foreground="#1E40AF", background="#DBEAFE")
        preview_box.tag_configure("slide_head", font=("Segoe UI", 10, "bold"), foreground="#136DEC")
        preview_box.tag_configure("star_head", font=("Segoe UI", 9, "bold"), foreground="#B91C1C", background="#FEE2E2")
        preview_box.tag_configure("bullet_txt", font=("Segoe UI", 9, "bold"), foreground="#0F172A")
        preview_box.tag_configure("time_tag", font=("Consolas", 8, "bold"), foreground="#1E40AF")
        preview_box.tag_configure("log_txt", font=("Segoe UI", 9), foreground="#334155")
        preview_box.tag_configure("snap_txt", font=("Segoe UI", 8, "bold"), foreground="#15803D")
        preview_box.tag_configure("muted_txt", font=("Segoe UI", 8, "italic"), foreground="#94A3B8")

        def _refresh_preview(*_):
            self._render_formatted_preview(preview_box, starred_only=starred_only_var.get())

        starred_only_var.trace_add("write", _refresh_preview)
        _refresh_preview()

        btn_row = tk.Frame(modal, bg="#FFFFFF", pady=10)
        btn_row.pack(fill="x", padx=20)

        def _copy_summary():
            try:
                md_txt, _ = self._build_formatted_markdown_and_html(starred_only=starred_only_var.get())
                self.root.clipboard_clear()
                self.root.clipboard_append(md_txt)
                banner_lbl.configure(text="✓ Copied to clipboard")
            except Exception as e:
                self._notify_error("Clipboard Copy Failed", f"Could not copy summary to clipboard:\n{e}")

        def _save_html_or_md():
            try:
                md_txt, html_txt = self._build_formatted_markdown_and_html(starred_only=starred_only_var.get())
            except Exception as e:
                self._notify_error("Export Prep Failed", f"Could not prepare session export:\n{e}")
                return

            was_topmost = bool(self.note_win and self.note_win.winfo_exists() and self.note_win.attributes("-topmost"))
            if was_topmost:
                self.note_win.attributes("-topmost", False)
            modal.attributes("-topmost", False)
            try:
                save_p = filedialog.asksaveasfilename(
                    parent=modal,
                    defaultextension=".html",
                    filetypes=[
                        ("HTML Study Handout", "*.html"),
                        ("PDF Handout", "*.pdf"),
                        ("Markdown Notes", "*.md"),
                    ],
                    initialfile="WAVE_Session_Log.html"
                )
            except Exception as e:
                self._notify_error("Save Dialog Error", f"Could not open save dialog:\n{e}")
                return
            finally:
                try:
                    modal.attributes("-topmost", True)
                    if was_topmost and self.note_win and self.note_win.winfo_exists():
                        self.note_win.attributes("-topmost", True)
                except Exception:
                    pass

            if save_p:
                try:
                    low_p = save_p.lower()
                    if low_p.endswith(".pdf"):
                        self._export_pdf_handout(save_p, starred_only=starred_only_var.get())
                    elif low_p.endswith(".md"):
                        Path(save_p).parent.mkdir(parents=True, exist_ok=True)
                        with open(save_p, "w", encoding="utf-8") as wf:
                            wf.write(md_txt)
                    else:
                        Path(save_p).parent.mkdir(parents=True, exist_ok=True)
                        with open(save_p, "w", encoding="utf-8") as wf:
                            wf.write(html_txt)
                    banner_lbl.configure(text=f"✓ Saved {os.path.basename(save_p)}")
                except Exception as e:
                    self._notify_error("File Save Failed", f"Could not save '{os.path.basename(save_p)}':\n{e}")

        def _open_in_browser():
            try:
                self._build_formatted_markdown_and_html(starred_only=starred_only_var.get())
                target_file = os.path.abspath(SHARED_HANDOUT_HTML)
                if not os.path.exists(target_file):
                    raise FileNotFoundError(f"Handout file not found at:\n{target_file}")
                if os.name == "nt":
                    os.startfile(target_file)
                else:
                    webbrowser.open("file://" + target_file)
                banner_lbl.configure(text="✓ Opened in browser")
            except Exception as e:
                self._notify_error("Browser Open Failed", f"Could not open session log in browser:\n{e}")

        tk.Button(
            btn_row, text="📋 Copy Summary", font=("Segoe UI", 9, "bold"),
            bg="#136DEC", fg="#FFFFFF", relief="flat", padx=12, pady=6, cursor="hand2", command=_copy_summary
        ).pack(side="left", padx=(0, 8))

        tk.Button(
            btn_row, text="💾 Save HTML / PDF / MD", font=("Segoe UI", 9, "bold"),
            bg="#10B981", fg="#FFFFFF", relief="flat", padx=12, pady=6, cursor="hand2", command=_save_html_or_md
        ).pack(side="left", padx=(0, 8))

        tk.Button(
            btn_row, text="🌐 Open in Browser", font=("Segoe UI", 9, "bold"),
            bg="#F1F5F9", fg="#334155", relief="flat", padx=12, pady=6, cursor="hand2", command=_open_in_browser
        ).pack(side="left")

    def toggle_continuous_listening(self, on_phrase_callback=None, show_window=False):
        if self.is_listening:
            self.stop_continuous_listening()
            return False
        else:
            self.start_continuous_listening(on_phrase_callback, show_window=show_window)
            return True

    def start_continuous_listening(self, on_phrase_callback=None, show_window=False):
        if self.is_listening:
            return
        self._ensure_transcription_worker()
        self._on_phrase_callback = on_phrase_callback
        self.is_listening = True
        if show_window:
            self._show_window()
        if self.toggle_rec_btn is not None and self.toggle_rec_btn.winfo_exists():
            self.toggle_rec_btn.configure(text=" ⏹ Stop Mic ", bg="#DC2626")
        self._set_status_safe("🔴 Opening microphone...", "#DC2626")
        if self.on_state_change:
            self.on_state_change(True)

        threading.Thread(
            target=self._pure_in_memory_voice_loop,
            args=(on_phrase_callback,),
            daemon=True
        ).start()

    def stop_continuous_listening(self):
        self.is_listening = False
        self._pending_qa_capture = False
        self._pending_qa_deadline = 0.0
        if self._pending_cmd_job is not None:
            try:
                self.root.after_cancel(self._pending_cmd_job)
            except Exception:
                pass
            self._pending_cmd_job = None
        if self.note_win is not None and self.note_win.winfo_exists():
            if self.toggle_rec_btn is not None and self.toggle_rec_btn.winfo_exists():
                self.toggle_rec_btn.configure(text=" 🎙️ Start Mic ", bg="#16A34A")
            self._set_status_safe("✓ Mic Stopped — Click 'Review & Share' to export.", "#15803D")
        if self.on_state_change:
            self.on_state_change(False)

    def _resolve_default_mic(self):
        if not HAS_SPEECH_RECOG:
            return None, "SpeechRecognition not installed"

        try:
            import pyaudio
        except ImportError:
            return None, "MISSING_PYAUDIO"

        try:
            return sr.Microphone(), "Default System Mic"
        except Exception as e:
            try:
                for i, name in enumerate(sr.Microphone.list_microphone_names()):
                    try:
                        return sr.Microphone(device_index=i), f"Mic: {name[:25]}"
                    except Exception:
                        continue
            except Exception:
                pass
            return None, f"Mic Error: {str(e)[:30]}"

    def _process_in_memory_audio(self, audio_data, s_num, deck, s_title, stamp, on_phrase_callback):
        polished_text = ""
        try:
            if self.whisper_model is not None:
                raw_bytes = audio_data.get_raw_data(convert_rate=16000, convert_width=2)
                audio_np = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                rms_level = float(np.sqrt(np.mean(audio_np ** 2))) if audio_np.size > 0 else 0.0
                if rms_level >= 0.0040:
                    prompt_str = "Live presentation speech and commands: focus, zoom 100, zoom 200, bookmark slide, return slide, star slide, unstar slide, save question, show questions, open log, close log."
                    segments, _ = self.whisper_model.transcribe(
                        audio_np,
                        beam_size=3,
                        best_of=3,
                        temperature=0.0,
                        language="en",
                        vad_filter=True,
                        vad_parameters=dict(min_silence_duration_ms=400),
                        condition_on_previous_text=False,
                        initial_prompt=prompt_str,
                    )
                    joined = " ".join(seg.text.strip() for seg in segments if seg.text).strip()
                    polished_text, new_last = PredictiveContextSpeechEngine.polish_sentence(joined)
                    if new_last:
                        self.last_spoken_word = new_last
        except Exception:
            polished_text = ""

        if not polished_text and HAS_SPEECH_RECOG:
            try:
                r = sr.Recognizer()
                all_hyp = r.recognize_google(audio_data, language="en-US", show_all=True)
                polished_text, new_last = PredictiveContextSpeechEngine.select_best_google_transcript(all_hyp)
                if new_last:
                    self.last_spoken_word = new_last
            except Exception:
                pass

        if polished_text:
            def _write():
                self.add_note_entry(polished_text, slide_override=s_num, time_override=stamp, show_window=False)
                if on_phrase_callback:
                    on_phrase_callback(polished_text)
            try:
                self.root.after(0, _write)
            except Exception:
                pass

    def _pure_in_memory_voice_loop(self, on_phrase_callback):
        mic, mic_label = self._resolve_default_mic()
        if mic is None:
            if mic_label == "MISSING_PYAUDIO":
                try:
                    self.root.after(0, lambda: messagebox.showerror(
                        "Missing PyAudio Dependency",
                        "To use the Voice Assistant, install PyAudio:\n\npip install pyaudio"
                    ))
                except Exception:
                    pass
            self._set_status_safe(f"⚠️ {mic_label}", "#DC2626")
            self.is_listening = False
            try:
                self.root.after(0, self.stop_continuous_listening)
            except Exception:
                pass
            return

        r = sr.Recognizer()
        r.energy_threshold = 200
        r.dynamic_energy_threshold = True
        r.dynamic_energy_adjustment_damping = 0.15
        r.pause_threshold = 0.85
        r.non_speaking_duration = 0.40

        stream_opened = threading.Event()
        open_error = [None]

        def _enter_mic():
            try:
                with mic as source:
                    r.adjust_for_ambient_noise(source, duration=0.45)
                    stream_opened.set()
                    self._set_status_safe(f"🔴 CONTINUOUS MIC ON ({mic_label}) — Speak freely!", "#DC2626")
                    while self.is_listening:
                        win_t = self.os_dispatcher._get_active_window_title() if self.os_dispatcher else ""
                        s_num, deck, s_title = self.slide_tracker.get_live_slide_info(win_t)
                        stamp = time.strftime("%H:%M:%S")
                        try:
                            audio_data = r.listen(source, timeout=0.6, phrase_time_limit=28.0)
                            if not self.is_listening:
                                break
                            q_size = self._audio_queue.qsize()
                            self._set_status_safe(f"⚡ Logging Slide #{s_num} ({q_size + 1} queued)...", "#136DEC")
                            try:
                                self._audio_queue.put_nowait((audio_data, s_num, deck, s_title, stamp, on_phrase_callback))
                            except queue.Full:
                                try:
                                    self._audio_queue.get_nowait()
                                    self._audio_queue.task_done()
                                except Exception:
                                    pass
                                self._audio_queue.put_nowait((audio_data, s_num, deck, s_title, stamp, on_phrase_callback))
                        except sr.WaitTimeoutError:
                            if self._audio_queue.empty():
                                self._set_status_safe(f"🔴 CONTINUOUS MIC ON (Slide #{s_num}) — Speak freely!", "#DC2626")
                            continue
                        except Exception as inner_err:
                            self._set_status_safe(f"⚠️ Retry: {str(inner_err)[:35]}", "#D97706")
                            time.sleep(0.10)
                            continue
            except Exception as exc:
                open_error[0] = exc
                stream_opened.set()

        mic_thread = threading.Thread(target=_enter_mic, daemon=True)
        mic_thread.start()

        if not stream_opened.wait(timeout=4.0):
            self._set_status_safe("⚠️ Mic timed out — Check Windows privacy settings", "#DC2626")
            self.is_listening = False
            try:
                self.root.after(0, self.stop_continuous_listening)
            except Exception:
                pass
            return

        if open_error[0] is not None:
            self._set_status_safe(f"⚠️ Mic error: {str(open_error[0])[:40]}", "#DC2626")
            self.is_listening = False
            try:
                self.root.after(0, self.stop_continuous_listening)
            except Exception:
                pass
            return

        mic_thread.join()
        if self.is_listening:
            self.is_listening = False
            try:
                self.root.after(0, self.stop_continuous_listening)
            except Exception:
                pass

# ==============================================================================
# 2. SHARED CONFIG & IPC STATE MANAGER SECTION
# ==============================================================================
class IPCConfigManager:
    DEFAULT_ROI = [0.16, 0.10, 0.84, 0.90]
    DEFAULT_HOLD_DURATIONS = {
        "palm_hold_duration": 1.20,
        "draw_arm_duration": 0.25,
        "undo_hold_duration": 0.90,
        "zoom_lock_hold_duration": 0.85,
        "star_hold_duration": 0.65,
        "thumb_hold_duration": 0.85,
    }
    HOLD_BOUNDS = {
        "palm_hold_duration": (0.30, 4.00, 1.20),
        "draw_arm_duration": (0.05, 2.00, 0.25),
        "undo_hold_duration": (0.30, 3.50, 0.90),
        "zoom_lock_hold_duration": (0.30, 3.50, 0.85),
        "star_hold_duration": (0.25, 3.50, 0.65),
        "thumb_hold_duration": (0.30, 3.50, 0.85),
    }

    DEFAULT_CONFIG = {
        "camera_enabled": True,
        "recognition_enabled": True,
        "min_detection_confidence": 0.60,
        "min_tracking_confidence": 0.50,
        "frame_skip": 1,
        "model_complexity": 0,
        "low_light_clahe": False,
        "show_skeleton_overlay": True,
        "enable_roi_optional": False,
        "roi_bounds": [0.16, 0.10, 0.84, 0.90],
        "swipe_cooldown": 0.85,
        "zoom_sensitivity": 0.026,
        "enable_zoom_optional": True,
        "zoom_unlocked": False,
        "enable_air_draw": True,
        "enable_voice_notes": True,
        "enable_slideshow_launch": True,
        "spotlight_enabled": False,
        "palm_hold_duration": 1.20,
        "draw_arm_duration": 0.25,
        "undo_hold_duration": 0.90,
        "zoom_lock_hold_duration": 0.85,
        "star_hold_duration": 0.65,
        "thumb_hold_duration": 0.85,
        "active_tab": "live",
        "gesture_mappings": {
            "Right Swipe": "Right Arrow",
            "Left Swipe": "Left Arrow",
            "Open Palm": "Engine Toggle",
            "Pinch In / Out": "Ctrl + / -",
            "Index Finger Point": "Air-Draw Pen"
        },
        "gesture_states": {
            "Right Swipe": True,
            "Left Swipe": True,
            "Open Palm": True,
            "Pinch In / Out": True,
            "Index Finger Point": True
        },
        "lighting_sensitivity": 0.50,
        "enable_auto_lighting_optional": False,
        "sandbox_mode": False,
        "theme": "light",
    }

    def __init__(self, filepath=CONFIG_FILE):
        self.filepath = filepath
        self.state = self.load()
        self.last_sync_time = time.time()

    @classmethod
    def sanitize_hold_duration(cls, key, raw_val):
        min_v, max_v, fallback = cls.HOLD_BOUNDS.get(key, (0.05, 5.00, 1.00))
        try:
            num = float(raw_val)
            if not math.isfinite(num):
                return fallback
            return round(float(np.clip(num, min_v, max_v)), 2)
        except Exception:
            return fallback

    def load(self):
        self.had_load_error = False
        if not os.path.exists(self.filepath):
            self.save(self.DEFAULT_CONFIG.copy())
            return self.DEFAULT_CONFIG.copy()
        try:
            with open(self.filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                raise ValueError("Root JSON is not an object")

            merged = self.DEFAULT_CONFIG.copy()
            merged.update(data)

            merged["min_detection_confidence"] = float(np.clip(float(merged.get("min_detection_confidence", 0.60)), 0.10, 1.00))
            merged["lighting_sensitivity"] = float(np.clip(float(merged.get("lighting_sensitivity", 0.50)), 0.00, 1.00))
            merged["swipe_cooldown"] = float(np.clip(float(merged.get("swipe_cooldown", 1.25)), 0.30, 5.00))

            for h_key, h_def in self.DEFAULT_HOLD_DURATIONS.items():
                merged[h_key] = self.sanitize_hold_duration(h_key, merged.get(h_key, h_def))

            if "gesture_mappings" not in data:
                merged["gesture_mappings"] = self.DEFAULT_CONFIG["gesture_mappings"].copy()
            else:
                for k, v in self.DEFAULT_CONFIG["gesture_mappings"].items():
                    if k not in merged["gesture_mappings"]:
                        merged["gesture_mappings"][k] = v

                if merged["gesture_mappings"].get("Open Palm") == "Key B":
                    merged["gesture_mappings"]["Open Palm"] = "Engine Toggle"

            if "gesture_states" not in data:
                merged["gesture_states"] = self.DEFAULT_CONFIG["gesture_states"].copy()
            else:
                merged["gesture_states"]["Open Palm"] = merged["gesture_states"].get("Open Palm", True)

            if not isinstance(merged.get("roi_bounds"), list) or len(merged["roi_bounds"]) != 4:
                merged["roi_bounds"] = list(self.DEFAULT_ROI)
            if merged.get("active_tab") == "mapping":
                merged["active_tab"] = "settings"
            return merged
        except Exception:
            self.had_load_error = True
            return self.DEFAULT_CONFIG.copy()

    def save(self, cfg=None):
        if cfg is not None:
            self.state = cfg
        try:
            p = Path(self.filepath)
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.state, f, indent=4)
            os.replace(tmp, p)
            self.last_sync_time = time.time()
        except Exception as e:
            print(f"[WARN] IPC Config Save Error: {e}")

    def poll_if_needed(self, interval=2.0):
        if (time.time() - self.last_sync_time) > interval:
            self.state = self.load()
            self.last_sync_time = time.time()
        return self.state
    
# ==============================================================================
# 3. OS KEYBOARD & SLIDE DISPATCHER SECTION
# ==============================================================================
class OSActionDispatcher:
    def __init__(self):
        self.keyboard = KeyController()
        self.mouse = MouseController()
        self.last_emulated_time = 0.0
        self.slideshow_active = False
        self.zoom_percent = 100
        self.current_platform = "generic_web"
        self.current_window_title = ""
        self._last_platform_poll = 0.0

    @staticmethod
    def _get_active_window_title_and_hwnd():
        if os.name != "nt":
            return None, ""
        try:
            user32 = ctypes.windll.user32
            hwnd = user32.GetForegroundWindow()
            if not hwnd:
                return None, ""
            length = user32.GetWindowTextLengthW(hwnd)
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            return hwnd, buf.value
        except Exception:
            return None, ""

    @staticmethod
    def _get_active_window_title():
        _, title = OSActionDispatcher._get_active_window_title_and_hwnd()
        return title

    @classmethod
    def detect_presentation_platform(cls, win_title=""):
        t = (win_title or "").lower()

        if not t:
            return "generic_web"

        if "canva" in t:
            return "canva"

        is_browser = any(b in t for b in ("chrome", "edge", "firefox", "brave", "opera", "safari"))

        if is_browser:
            if ".pdf" in t:
                return "pdf"
            if "figma" in t:
                return "figma"

            if any(k in t for k in (".pptx", ".ppt", "powerpoint", "google slides", "slides.com")) or re.search(r"-\s*slides\b", t):
                return "google_slides"

            if "presentation" in t:
                return "canva"

            return "generic_web"

        if "canva" in t:
            return "canva"
        if any(k in t for k in ("powerpoint", ".pptx", ".ppt")):
            return "powerpoint"
        if "keynote" in t:
            return "keynote"
        if "figma" in t:
            return "figma"
        if any(k in t for k in ("pitch", "prezi", "zoho show")):
            return "web_slides"
        if any(k in t for k in ("wps", "impress", ".odp", "onlyoffice")):
            return "impress"
        if ".pdf" in t or any(k in t for k in ("adobe acrobat", "foxit", "sumatrapdf")):
            return "pdf"

        return "generic_web"

    def refresh_active_platform(self, min_interval=0.25):
        """Reads ONLY the foreground window (trusting the user's manual click)."""
        now = time.perf_counter()
        if (now - self._last_platform_poll) < min_interval and self.current_window_title:
            return self.current_platform, self.current_window_title
        self._last_platform_poll = now

        fg_title = self._get_active_window_title()
        self.current_window_title = fg_title
        self.current_platform = self.detect_presentation_platform(fg_title)

        return self.current_platform, self.current_window_title

    def _focus_presentation_window(self):
        """Returns (title, platform) to match exact tuple unpacking."""
        plat, title = self.refresh_active_platform(min_interval=0.0)
        return title, plat

    # --------------------------------------------------------------------------
    # ZOOM CONTROLS
    # --------------------------------------------------------------------------

    def _async_zoom_worker(self, steps, ticks, reset_100=False):
        try:
            self.last_emulated_time = time.time()
            self._focus_presentation_window()

            if HAS_PYAUTOGUI:
                pyautogui.keyDown('ctrl')
                try:
                    if reset_100:
                        pyautogui.press('0')
                        pyautogui.press('num0')
                    else:
                        scroll_units = 120 * steps if ticks > 0 else -120 * steps
                        pyautogui.scroll(scroll_units)
                        key_sym = '+' if ticks > 0 else '-'
                        num_sym = 'numadd' if ticks > 0 else 'numsubtract'
                        for _ in range(steps):
                            pyautogui.press(key_sym)
                            pyautogui.press(num_sym)
                            time.sleep(0.015)
                finally:
                    pyautogui.keyUp('ctrl')
            else:
                with self.keyboard.pressed(Key.ctrl):
                    if reset_100:
                        self.keyboard.press('0')
                        self.keyboard.release('0')
                    else:
                        self.mouse.scroll(0, steps if ticks > 0 else -steps)
                        key_char = '=' if ticks > 0 else '-'
                        for _ in range(steps):
                            self.keyboard.press(key_char)
                            self.keyboard.release(key_char)
                            time.sleep(0.015)

            self.last_emulated_time = time.time()
        except Exception as e:
            print(f"[ZOOM] Error: {e}")

    def execute_zoom(self, ticks):
        if ticks == 0:
            return "None"
        steps = min(abs(int(ticks)), 4)
        self.zoom_percent = int(np.clip(self.zoom_percent + (25 * int(ticks)), 50, 400))
        self.last_emulated_time = time.time()
        threading.Thread(target=self._async_zoom_worker, args=(steps, ticks, False), daemon=True).start()
        return "Ctrl + Plus (Zoom In)" if ticks > 0 else "Ctrl + Minus (Zoom Out)"

    def execute_zoom_percent(self, target_percent: int):
        target = int(np.clip(target_percent, 50, 400))
        self.last_emulated_time = time.time()
        if target == 100:
            self.zoom_percent = 100
            threading.Thread(target=self._async_zoom_worker, args=(0, 0, True), daemon=True).start()
            return "Reset Zoom to 100% (Ctrl+0)"
        diff_steps = int(round((target - self.zoom_percent) / 25.0))
        self.zoom_percent = target
        if diff_steps != 0:
            steps = min(abs(diff_steps), 16)
            direction = 1 if diff_steps > 0 else -1
            threading.Thread(target=self._async_zoom_worker, args=(steps, direction, False), daemon=True).start()
        return f"Zoom to {target}%"

    # --------------------------------------------------------------------------
    # SLIDESHOW CONTROLS - PER-PLATFORM SHORTCUTS
    # --------------------------------------------------------------------------

    def _async_toggle_slideshow_worker(self, enter_mode):
        try:
            self.last_emulated_time = time.time()
            _, platform = self._focus_presentation_window()
            time.sleep(0.1)

            if enter_mode:
                if platform == "google_slides":
                    if sys.platform == "darwin":
                        if HAS_PYAUTOGUI:
                            pyautogui.hotkey('command', 'shift', 'enter')
                        else:
                            with self.keyboard.pressed(Key.cmd), self.keyboard.pressed(Key.shift):
                                self.keyboard.press(Key.enter)
                                self.keyboard.release(Key.enter)
                    else:
                        if HAS_PYAUTOGUI:
                            pyautogui.hotkey('ctrl', 'f5')
                        else:
                            with self.keyboard.pressed(Key.ctrl):
                                self.keyboard.press(Key.f5)
                                self.keyboard.release(Key.f5)

                elif platform == "canva":
                    if sys.platform == "darwin":
                        if HAS_PYAUTOGUI:
                            pyautogui.hotkey('command', 'option', 'p')
                        else:
                            with self.keyboard.pressed(Key.cmd), self.keyboard.pressed(Key.alt):
                                self.keyboard.press('p')
                                self.keyboard.release('p')
                    else:
                        if HAS_PYAUTOGUI:
                            pyautogui.hotkey('ctrl', 'alt', 'p')
                        else:
                            with self.keyboard.pressed(Key.ctrl), self.keyboard.pressed(Key.alt):
                                self.keyboard.press('p')
                                self.keyboard.release('p')

                elif platform in ("powerpoint", "impress"):
                    self.keyboard.press(Key.f5)
                    self.keyboard.release(Key.f5)

                elif platform == "pdf":
                    if HAS_PYAUTOGUI:
                        pyautogui.hotkey('ctrl', 'l')
                    else:
                        with self.keyboard.pressed(Key.ctrl):
                            self.keyboard.press('l')
                            self.keyboard.release('l')

                elif platform == "figma":
                    if HAS_PYAUTOGUI:
                        pyautogui.hotkey('ctrl', 'alt', 'enter')
                    else:
                        with self.keyboard.pressed(Key.ctrl), self.keyboard.pressed(Key.alt):
                            self.keyboard.press(Key.enter)
                            self.keyboard.release(Key.enter)
            else:
                self.keyboard.press(Key.esc)
                self.keyboard.release(Key.esc)

            self.last_emulated_time = time.time()
        except Exception as e:
            print(f"[SLIDESHOW] Error: {e}")

    def execute_toggle_slideshow(self):
        self.slideshow_active = not self.slideshow_active
        self.last_emulated_time = time.time()
        platform, _ = self.refresh_active_platform(min_interval=0.0)

        threading.Thread(
            target=self._async_toggle_slideshow_worker,
            args=(self.slideshow_active,),
            daemon=True
        ).start()

        if self.slideshow_active:
            return f"Enter Slideshow ({platform.replace('_', ' ').title()})"
        return "Exit Slideshow (Esc)"

    # --------------------------------------------------------------------------
    # SLIDE NAVIGATION HELPERS
    # --------------------------------------------------------------------------

    def _type_digits_and_enter(self, number_val: int):
        for ch in str(max(1, int(number_val))):
            self.keyboard.press(ch)
            self.keyboard.release(ch)
        self.keyboard.press(Key.enter)
        self.keyboard.release(Key.enter)

    def _step_arrows(self, delta: int):
        arrow_key = Key.right if delta > 0 else Key.left
        steps = min(abs(int(delta)), 60)
        for _ in range(steps):
            self.keyboard.press(arrow_key)
            self.keyboard.release(arrow_key)
            time.sleep(0.025)

    # --------------------------------------------------------------------------
    # ASYNCHRONOUS SLIDE JUMP - PER-PLATFORM
    # --------------------------------------------------------------------------

    def _async_jump_slide_worker(self, target_slide, current_slide=1):
        try:
            self.last_emulated_time = time.time()
            title, platform = self._focus_presentation_window()

            target_n = max(1, int(target_slide))
            curr_n = max(1, int(current_slide))
            delta = target_n - curr_n

            if platform in ("canva", "keynote", "figma"):
                if delta != 0:
                    self._step_arrows(delta)

            elif platform == "pdf":
                if HAS_PYAUTOGUI:
                    pyautogui.hotkey('ctrl', 'shift', 'n')
                else:
                    with self.keyboard.pressed(Key.ctrl), self.keyboard.pressed(Key.shift):
                        self.keyboard.press('n')
                        self.keyboard.release('n')
                time.sleep(0.05)
                self._type_digits_and_enter(target_n)

            else:
                self._type_digits_and_enter(target_n)

            self.last_emulated_time = time.time()
        except Exception as e:
            print(f"[SLIDE NAVIGATION] Error: {e}")

    def execute_jump_to_slide(self, slide_num, current_slide=1):
        self.last_emulated_time = time.time()
        threading.Thread(
            target=self._async_jump_slide_worker,
            args=(slide_num, current_slide),
            daemon=True
        ).start()
        return f"Jump to Slide {slide_num} ({self.current_platform})"

    # --------------------------------------------------------------------------
    # KEYBOARD WORKER & GESTURE DISPATCHER
    # --------------------------------------------------------------------------

    def _async_key_worker(self, key_action):
        try:
            self.last_emulated_time = time.time()
            if key_action == "right":
                self.keyboard.press(Key.right)
                self.keyboard.release(Key.right)
            elif key_action == "left":
                self.keyboard.press(Key.left)
                self.keyboard.release(Key.left)
            elif len(key_action) == 1:
                self.keyboard.press(key_action)
                self.keyboard.release(key_action)
            elif HAS_PYAUTOGUI:
                pyautogui.press(key_action)
            self.last_emulated_time = time.time()
        except Exception as e:
            print(f"[KEYBOARD] Error: {e}")

    def execute_shortcut(self, gesture_name, mappings, states=None):
        self.refresh_active_platform()
        if states and not states.get(gesture_name, True):
            return "Disabled"

        mapped_key = mappings.get(gesture_name, "")
        if not mapped_key:
            return "None"

        low = mapped_key.lower()

        if "engine" in low or "toggle" in low or "pause" in low:
            return "Engine Toggle"
        elif "air-draw" in low or "draw" in low:
            return "Air-Draw Pen"
        elif "right" in low:
            self.last_emulated_time = time.time()
            threading.Thread(target=self._async_key_worker, args=("right",), daemon=True).start()
            return "Next Slide (Right Arrow)"
        elif "left" in low:
            self.last_emulated_time = time.time()
            threading.Thread(target=self._async_key_worker, args=("left",), daemon=True).start()
            return "Previous Slide (Left Arrow)"
        elif "ctrl" in low:
            return self.execute_zoom(1)
        elif "key " in low:
            char = low.replace("key ", "").strip()
            if len(char) == 1:
                self.last_emulated_time = time.time()
                threading.Thread(target=self._async_key_worker, args=(char,), daemon=True).start()
                return f"Key '{char.upper()}'"
        elif len(mapped_key) == 1:
            self.last_emulated_time = time.time()
            threading.Thread(target=self._async_key_worker, args=(mapped_key.lower(),), daemon=True).start()
            return f"Key '{mapped_key.upper()}'"
        else:
            self.last_emulated_time = time.time()
            threading.Thread(target=self._async_key_worker, args=(mapped_key.lower(),), daemon=True).start()

        return mapped_key

    
# ==============================================================================
# 4. SIGNAL SMOOTHING FILTER (EMA) SECTION
# ==============================================================================
class ExponentialMovingAverage:
    def __init__(self, alpha=0.42, fast_alpha=0.80, velocity_threshold=0.18):
        self.alpha = float(alpha)
        self.fast_alpha = float(fast_alpha)
        self.velocity_threshold = float(velocity_threshold)
        self.value = None
        self.prev_time = None

    def reset(self):
        self.value = None
        self.prev_time = None

    def filter(self, measurement, timestamp=None):
        if timestamp is None:
            timestamp = time.perf_counter()
        if self.value is None:
            self.value = float(measurement)
            self.prev_time = timestamp
            return self.value

        dt = max(timestamp - self.prev_time, 1e-4)
        velocity = abs(measurement - self.value) / dt

        blend = min(velocity / self.velocity_threshold, 1.0)
        effective_alpha = self.alpha + blend * (self.fast_alpha - self.alpha)

        self.value = effective_alpha * float(measurement) + (1.0 - effective_alpha) * self.value
        self.prev_time = timestamp
        return self.value


# ==============================================================================
# 5. EXPLICITLY LOCKED / UNLOCKED PINCH-TO-ZOOM CONTROLLER SECTION
# ==============================================================================
class TabletPinchZoomController:
    STATE_LOCKED = "LOCKED"
    STATE_IDLE = "IDLE"
    STATE_ARMED = "ARMED"
    STATE_ZOOM_IN = "PINCH OUT (ZOOM IN)"
    STATE_ZOOM_OUT = "PINCH IN (ZOOM OUT)"

    def __init__(self):
        self.ratio_ema = ExponentialMovingAverage(alpha=0.65, fast_alpha=0.92)
        self.state = self.STATE_LOCKED
        self.unlocked = False
        self.anchor_ratio = 0.0
        self.prev_smoothed_ratio = None
        self.zoom_accumulator = 0.0

        self.ENTER_PINCH_RATIO = 0.78
        self.RELEASE_RATIO = 1.75
        self.STEP_SENSITIVITY = 0.026
        self.DEADZONE_DELTA = 0.010
        self.DEADZONE_FRAME = 0.002

        self.last_zoom_dir = 0
        self.last_active_time = 0.0

    def set_unlocked(self, flag: bool):
        self.unlocked = bool(flag)
        self.ratio_ema.reset()
        self.prev_smoothed_ratio = None
        self.zoom_accumulator = 0.0
        self.last_zoom_dir = 0
        self.state = self.STATE_IDLE if self.unlocked else self.STATE_LOCKED

    def reset_active_session(self):
        self.ratio_ema.reset()
        self.prev_smoothed_ratio = None
        self.zoom_accumulator = 0.0
        self.last_zoom_dir = 0
        self.state = self.STATE_IDLE if self.unlocked else self.STATE_LOCKED

    @staticmethod
    def _dist(lm1, lm2):
        return math.hypot(lm1.x - lm2.x, lm1.y - lm2.y)

    @classmethod
    def get_pinch_ratio(cls, landmarks):
        wrist = landmarks.landmark[0]
        thumb_tip = landmarks.landmark[4]
        index_tip = landmarks.landmark[8]
        middle_mcp = landmarks.landmark[9]
        index_mcp = landmarks.landmark[5]
        pinky_mcp = landmarks.landmark[17]
        palm_bone = cls._dist(wrist, middle_mcp)
        palm_knuckle_span = cls._dist(index_mcp, pinky_mcp)
        hand_scale = max(0.65 * palm_bone + 0.35 * palm_knuckle_span, 1e-4)
        return cls._dist(thumb_tip, index_tip) / hand_scale

    def is_pinch_zoom_posture(self, landmarks, smoothed_ratio, norm_velocity_x=0.0):
        if not self.unlocked or abs(norm_velocity_x) > 1.45:
            return False

        wrist = landmarks.landmark[0]
        index_tip = landmarks.landmark[8]
        index_pip = landmarks.landmark[6]

        index_curled = self._dist(index_tip, wrist) < self._dist(index_pip, wrist) * 0.88
        if index_curled:
            return False

        if self.state not in (self.STATE_LOCKED, self.STATE_IDLE):
            return smoothed_ratio <= self.RELEASE_RATIO

        return smoothed_ratio <= self.ENTER_PINCH_RATIO

    def update(self, landmarks, norm_velocity_x, mp_hand_score=0.95, step_sensitivity=0.026, draw_active=False):
        if not self.unlocked:
            self.state = self.STATE_LOCKED
            return self.STATE_LOCKED, 0, 0.0, "", 0.0

        if draw_active:
            self.reset_active_session()
            return self.STATE_IDLE, 0, 0.0, "", 0.0

        self.STEP_SENSITIVITY = float(step_sensitivity)
        now = time.perf_counter()
        normalized_ratio = self.get_pinch_ratio(landmarks)
        smoothed_ratio = self.ratio_ema.filter(normalized_ratio, now)

        if not self.is_pinch_zoom_posture(landmarks, smoothed_ratio, norm_velocity_x=norm_velocity_x):
            self.reset_active_session()
            return self.STATE_IDLE, 0, smoothed_ratio, "", 0.0

        zoom_ticks = 0
        status_label = ""
        dynamic_conf = 0.0

        if self.state == self.STATE_IDLE:
            self.state = self.STATE_ARMED
            self.anchor_ratio = max(smoothed_ratio, 0.18)
            self.prev_smoothed_ratio = smoothed_ratio
            self.zoom_accumulator = 0.0
            status_label = "PINCH READY (SPREAD + / PINCH -)"
            dynamic_conf = float(np.clip(mp_hand_score * 96.0, 84.0, 98.8))

        elif self.state == self.STATE_ARMED:
            status_label = "PINCH READY (SPREAD + / PINCH -)"
            delta_from_anchor = smoothed_ratio - self.anchor_ratio
            self.prev_smoothed_ratio = smoothed_ratio
            dynamic_conf = float(np.clip(mp_hand_score * 96.0 + abs(delta_from_anchor) * 20.0, 85.0, 99.2))

            if abs(delta_from_anchor) >= self.DEADZONE_DELTA:
                self.zoom_accumulator = delta_from_anchor
                if delta_from_anchor > 0:
                    self.state = self.STATE_ZOOM_IN
                else:
                    self.state = self.STATE_ZOOM_OUT

        elif self.state in (self.STATE_ZOOM_IN, self.STATE_ZOOM_OUT):
            delta = smoothed_ratio - self.prev_smoothed_ratio
            self.prev_smoothed_ratio = smoothed_ratio

            if abs(delta) < self.DEADZONE_FRAME:
                delta = 0.0

            self.zoom_accumulator += delta

            if abs(self.zoom_accumulator) >= self.STEP_SENSITIVITY:
                zoom_ticks = int(self.zoom_accumulator / self.STEP_SENSITIVITY)
                self.zoom_accumulator -= zoom_ticks * self.STEP_SENSITIVITY
                self.last_zoom_dir = 1 if zoom_ticks > 0 else -1
                self.last_active_time = now

            displacement_strength = min(abs(smoothed_ratio - self.anchor_ratio) / 0.30, 1.0)
            dynamic_conf = float(np.clip((0.75 * mp_hand_score + 0.25 * displacement_strength) * 100.0, 85.0, 99.8))

            scale_pct = int(np.clip((smoothed_ratio / self.anchor_ratio) * 100, 40, 300))
            if self.last_zoom_dir >= 0:
                self.state = self.STATE_ZOOM_IN
                status_label = f"PINCH OUT -> ZOOM IN (+{scale_pct}%)"
            else:
                self.state = self.STATE_ZOOM_OUT
                status_label = f"PINCH IN -> ZOOM OUT ({scale_pct}%)"

        return self.state, zoom_ticks, smoothed_ratio, status_label, dynamic_conf


# ==============================================================================
# 6. HAND GESTURE RECOGNITION SECTION (SYMMETRIC LEFT/RIGHT SWIPE + ANY ANGLE)
# ==============================================================================
class VisionGestureEngine:
    def __init__(self, model_path=MODEL_FILE):
        self.model_loaded = False
        self.model_status = "Pre-trained weights not found (using geometric/kinematic rules)"
        self.classes = [
            "Left Swipe",
            "Right Swipe",
            "Open Palm",
            "Pinch In / Out",
            "Index Finger Point",
        ]
        self.model = None

        if os.path.exists(model_path):
            try:
                import train_mlp
                checkpoint = torch.load(model_path, map_location="cpu")
                loaded_classes = checkpoint.get("classes", self.classes)
                net = train_mlp.WAVE_MLP(input_dim=42, num_classes=len(loaded_classes))
                net.load_state_dict(checkpoint["model_state_dict"])
                net.eval()
                self.classes = loaded_classes
                self.model = net
                self.model_loaded = True
                self.model_status = "Loaded pre-trained gesture_mlp.pth"
            except Exception as e:
                self.model_status = f"Model load skipped ({str(e)[:45]})"

        self.trajectory = deque(maxlen=5)
        self.prediction_buffer = deque(maxlen=2)
        self.last_trigger_time = 0.0
        self.last_swipe_dir = None
        self.last_swipe_time = 0.0
        self.RECOIL_LOCK_SEC = 0.85
        self.swipe_latched = False
        self.thumb_latched = False
        self.peace_latched = False
        self.undo_latched = False
        self.star_latched = False
        self.zoom_lock_latched = False

    def reset_tracking(self):
        self.trajectory.clear()
        self.prediction_buffer.clear()

    @staticmethod
    def get_palm_scale(landmarks) -> float:
        wrist = landmarks.landmark[0]
        middle_mcp = landmarks.landmark[9]
        return max(math.hypot(middle_mcp.x - wrist.x, middle_mcp.y - wrist.y), 1e-4)

    @classmethod
    def is_far_range_hand(cls, landmarks) -> bool:
        return cls.get_palm_scale(landmarks) < 0.115

    @staticmethod
    def _is_finger_extended(landmarks, tip_idx, pip_idx, mcp_idx, far=False):
        """Angle-invariant finger extension check; requires genuine extension so a closed fist doesn't latch."""
        wrist = landmarks.landmark[0]
        tip = landmarks.landmark[tip_idx]
        pip = landmarks.landmark[pip_idx]
        mcp = landmarks.landmark[mcp_idx]

        d_tip_w = math.hypot(tip.x - wrist.x, tip.y - wrist.y)
        d_pip_w = math.hypot(pip.x - wrist.x, pip.y - wrist.y)
        d_mcp_w = math.hypot(mcp.x - wrist.x, mcp.y - wrist.y)
        d_tip_mcp = math.hypot(tip.x - mcp.x, tip.y - mcp.y)
        d_pip_mcp = math.hypot(pip.x - mcp.x, pip.y - mcp.y)

        ratio_w = 1.08 if far else 1.14
        ratio_m = 1.38 if far else 1.48
        return (
            (d_tip_w > d_pip_w * ratio_w)
            and (d_tip_w > d_mcp_w * 1.16)
            and (d_tip_mcp > d_pip_mcp * ratio_m)
        )

    @staticmethod
    def _is_finger_folded(landmarks, tip_idx, pip_idx, mcp_idx, far=False):
        """Angle-invariant finger curl check (works when hand is tilted or angled)."""
        wrist = landmarks.landmark[0]
        tip = landmarks.landmark[tip_idx]
        pip = landmarks.landmark[pip_idx]
        mcp = landmarks.landmark[mcp_idx]

        d_tip_w = math.hypot(tip.x - wrist.x, tip.y - wrist.y)
        d_pip_w = math.hypot(pip.x - wrist.x, pip.y - wrist.y)
        d_mcp_w = math.hypot(mcp.x - wrist.x, mcp.y - wrist.y)
        margin = 1.09 if far else 1.04
        return (d_tip_w < d_pip_w * margin) or (d_tip_w < d_mcp_w * 1.08)

    @staticmethod
    def is_within_safe_frame_margin(landmarks, margin=0.025):
        wrist = landmarks.landmark[0]
        return (margin <= wrist.x <= (1.0 - margin)) and (margin <= wrist.y <= (1.0 - margin))

    @staticmethod
    def is_within_presenter_roi(landmarks, roi_bounds=None):
        if not roi_bounds or len(roi_bounds) != 4:
            roi_bounds = [0.16, 0.10, 0.84, 0.90]
        x_min, y_min, x_max, y_max = roi_bounds
        wrist = landmarks.landmark[0]
        middle_mcp = landmarks.landmark[9]
        cx = 0.5 * (wrist.x + middle_mcp.x)
        cy = 0.5 * (wrist.y + middle_mcp.y)
        return (x_min <= cx <= x_max) and (y_min <= cy <= y_max)

    def is_recoil_blocked(self, candidate_gesture, is_deliberate_point, now_time):
        if candidate_gesture not in ("Left Swipe", "Right Swipe"):
            return False
        if self.last_swipe_dir is None:
            return False
        if candidate_gesture != self.last_swipe_dir:
            if (now_time - self.last_swipe_time) < self.RECOIL_LOCK_SEC:
                return True
        return False

    @classmethod
    def is_strict_open_palm(cls, landmarks, zoom_active=False):
        """Works at any wrist angle as long as all 4 fingers + thumb are open in camera frame."""
        if zoom_active:
            return False

        far = cls.is_far_range_hand(landmarks)
        f_extended = (
            cls._is_finger_extended(landmarks, 8, 6, 5, far=far) and
            cls._is_finger_extended(landmarks, 12, 10, 9, far=far) and
            cls._is_finger_extended(landmarks, 16, 14, 13, far=far) and
            cls._is_finger_extended(landmarks, 20, 18, 17, far=far)
        )
        if not f_extended:
            return False

        thumb_tip = landmarks.landmark[4]
        index_tip = landmarks.landmark[8]
        pinky_mcp = landmarks.landmark[17]
        palm_len = cls.get_palm_scale(landmarks)

        pinch_dist = math.hypot(thumb_tip.x - index_tip.x, thumb_tip.y - index_tip.y) / palm_len
        thumb_ext = math.hypot(thumb_tip.x - pinky_mcp.x, thumb_tip.y - pinky_mcp.y) / palm_len
        min_pinch = 0.38 if far else 0.45
        min_thumb = 0.70 if far else 0.80
        return (pinch_dist >= min_pinch) and (thumb_ext >= min_thumb)

    @classmethod
    def is_four_finger_zoom_lock_gesture(cls, landmarks):
        far = cls.is_far_range_hand(landmarks)
        four_up = (
            cls._is_finger_extended(landmarks, 8, 6, 5, far=far) and
            cls._is_finger_extended(landmarks, 12, 10, 9, far=far) and
            cls._is_finger_extended(landmarks, 16, 14, 13, far=far) and
            cls._is_finger_extended(landmarks, 20, 18, 17, far=far)
        )
        if not four_up:
            return False
        thumb_tip = landmarks.landmark[4]
        pinky_mcp = landmarks.landmark[17]
        palm_len = cls.get_palm_scale(landmarks)
        thumb_tucked = (math.hypot(thumb_tip.x - pinky_mcp.x, thumb_tip.y - pinky_mcp.y) / palm_len) < 0.74
        return thumb_tucked

    @classmethod
    def is_peace_voice_gesture(cls, landmarks, zoom_active=False):
        if zoom_active:
            return False
        far = cls.is_far_range_hand(landmarks)
        index_up = cls._is_finger_extended(landmarks, 8, 6, 5, far=far)
        middle_up = cls._is_finger_extended(landmarks, 12, 10, 9, far=far)
        ring_folded = cls._is_finger_folded(landmarks, 16, 14, 13, far=far)
        pinky_folded = cls._is_finger_folded(landmarks, 20, 18, 17, far=far)
        index_tip, middle_tip = landmarks.landmark[8], landmarks.landmark[12]
        v_spread = math.hypot(index_tip.x - middle_tip.x, index_tip.y - middle_tip.y) > (0.011 if far else 0.020)
        return index_up and middle_up and ring_folded and pinky_folded and v_spread

    @classmethod
    def is_static_undo_three_finger_gesture(cls, landmarks, zoom_active=False):
        if zoom_active:
            return False
        far = cls.is_far_range_hand(landmarks)
        index_up = cls._is_finger_extended(landmarks, 8, 6, 5, far=far)
        middle_up = cls._is_finger_extended(landmarks, 12, 10, 9, far=far)
        ring_up = cls._is_finger_extended(landmarks, 16, 14, 13, far=far)
        pinky_folded = cls._is_finger_folded(landmarks, 20, 18, 17, far=far)
        return index_up and middle_up and ring_up and pinky_folded

    @classmethod
    def is_static_star_pinky_gesture(cls, landmarks, zoom_active=False):
        if zoom_active:
            return False
        far = cls.is_far_range_hand(landmarks)
        pinky_up = cls._is_finger_extended(landmarks, 20, 18, 17, far=far)
        index_folded = cls._is_finger_folded(landmarks, 8, 6, 5, far=far)
        middle_folded = cls._is_finger_folded(landmarks, 12, 10, 9, far=far)
        ring_folded = cls._is_finger_folded(landmarks, 16, 14, 13, far=far)
        return pinky_up and index_folded and middle_folded and ring_folded

    @classmethod
    def is_thumbs_up_slideshow_gesture(cls, landmarks, zoom_active=False):
        if zoom_active:
            return False
        wrist = landmarks.landmark[0]
        thumb_tip, thumb_ip, thumb_mcp = landmarks.landmark[4], landmarks.landmark[3], landmarks.landmark[2]
        index_mcp = landmarks.landmark[5]

        palm_len = cls.get_palm_scale(landmarks)
        if palm_len < 0.032:
            return False
        far = palm_len < 0.115

        thumb_reach_wrist = math.hypot(thumb_tip.x - wrist.x, thumb_tip.y - wrist.y) / palm_len
        up_over_thumb_mcp = (thumb_mcp.y - thumb_tip.y) / palm_len
        up_over_thumb_ip = (thumb_ip.y - thumb_tip.y) / palm_len
        up_over_index_mcp = (index_mcp.y - thumb_tip.y) / palm_len

        min_mcp_lift = 0.42 if far else 0.56
        min_ip_lift = 0.14 if far else 0.22
        min_idx_lift = 0.25 if far else 0.36
        min_ext = 1.08 if far else 1.22

        thumb_up = (
            up_over_thumb_mcp > min_mcp_lift and
            up_over_thumb_ip > min_ip_lift and
            up_over_index_mcp > min_idx_lift and
            thumb_reach_wrist > min_ext
        )

        fingers_curled = (
            cls._is_finger_folded(landmarks, 8, 6, 5, far=far) and
            cls._is_finger_folded(landmarks, 12, 10, 9, far=far) and
            cls._is_finger_folded(landmarks, 16, 14, 13, far=far) and
            cls._is_finger_folded(landmarks, 20, 18, 17, far=far)
        )
        return thumb_up and fingers_curled

    @classmethod
    def is_index_draw_pose(cls, landmarks, zoom_active=False, already_drawing=False):
        if zoom_active:
            return False

        far = cls.is_far_range_hand(landmarks)
        index_extended = cls._is_finger_extended(landmarks, 8, 6, 5, far=far)
        if not index_extended:
            return False

        if already_drawing:
            if cls.is_strict_open_palm(landmarks, zoom_active=False):
                return False
            if cls.is_peace_voice_gesture(landmarks, zoom_active=False):
                return False
            if cls.is_static_undo_three_finger_gesture(landmarks, zoom_active=False):
                return False
            return True

        others_curled = (
            cls._is_finger_folded(landmarks, 12, 10, 9, far=far) and
            cls._is_finger_folded(landmarks, 16, 14, 13, far=far) and
            cls._is_finger_folded(landmarks, 20, 18, 17, far=far)
        )
        return others_curled

    @classmethod
    def detect_static_direction_pose(cls, landmarks, mp_hand_score=0.95):
        wrist = landmarks.landmark[0]
        index_tip = landmarks.landmark[8]
        index_mcp = landmarks.landmark[5]

        dx = index_tip.x - wrist.x
        dy = index_tip.y - wrist.y
        index_len = math.hypot(dx, dy)
        palm_len = max(math.hypot(index_mcp.x - wrist.x, index_mcp.y - wrist.y), 1e-4)

        far = cls.is_far_range_hand(landmarks)
        min_ext = 1.04 if far else 1.12
        min_norm_dx = 0.78 if far else 0.88

        extension_ratio = index_len / palm_len
        horizontal_dominance = abs(dx) / max(abs(dy), 1e-4)
        norm_dx = dx / palm_len

        if extension_ratio > min_ext and horizontal_dominance > 1.35:
            angle_clarity = min((horizontal_dominance - 1.0) / 1.5, 1.0)
            reach_clarity = min((extension_ratio - 1.0) / 0.8, 1.0)
            dyn_conf = float(np.clip((0.60 * mp_hand_score + 0.25 * angle_clarity + 0.15 * reach_clarity), 0.82, 0.996))

            if norm_dx < -min_norm_dx:
                return "Left Swipe", "DIRECTION: LEFT", dyn_conf
            elif norm_dx > min_norm_dx:
                return "Right Swipe", "DIRECTION: RIGHT", dyn_conf

        if norm_dx < -0.55:
            return None, "DIRECTION: LEFT", float(mp_hand_score * 0.75)
        elif norm_dx > 0.55:
            return None, "DIRECTION: RIGHT", float(mp_hand_score * 0.75)
        return None, "DIRECTION: CENTER", float(mp_hand_score * 0.85)

    def compute_velocity_and_swipe(self, landmarks, now_time, mp_hand_score=0.95):
        wrist = landmarks.landmark[0]
        middle_mcp = landmarks.landmark[9]
        raw_palm = math.hypot(middle_mcp.x - wrist.x, middle_mcp.y - wrist.y)
        is_far = raw_palm < 0.115
        palm_len = max(raw_palm, 0.028)

        if self.trajectory and (now_time - self.trajectory[-1][1]) > 0.50:
            self.trajectory.clear()

        self.trajectory.append((wrist.x, now_time, palm_len))
        if len(self.trajectory) < 3:
            return 0.0, None, 0.0

        x0, t0, _ = self.trajectory[0]
        x1, t1, p1 = self.trajectory[-1]
        dt = max(t1 - t0, 1e-3)
        raw_dx = x1 - x0

        norm_dx = raw_dx / p1
        norm_velocity_x = norm_dx / dt

        diffs = [self.trajectory[i][0] - self.trajectory[i - 1][0] for i in range(1, len(self.trajectory))]
        min_step = 0.008 * p1
        tol_steps = 2 if len(diffs) >= 4 else 1
        consistent_right = sum(1 for d in diffs if d > -min_step) >= max(len(diffs) - tol_steps, 1) and sum(1 for d in diffs if d > min_step) >= 2
        consistent_left = sum(1 for d in diffs if d < min_step) >= max(len(diffs) - tol_steps, 1) and sum(1 for d in diffs if d < -min_step) >= 2

        speed_factor = min(abs(norm_velocity_x) / 5.0, 1.0)
        dist_factor = min(abs(norm_dx) / 1.0, 1.0)
        dyn_conf = float(np.clip(0.55 * mp_hand_score + 0.30 * speed_factor + 0.15 * dist_factor, 0.84, 0.998))

        min_dx_thresh = 0.26 if is_far else 0.32
        min_vel_thresh = 1.45 if is_far else 1.75

        if norm_dx > min_dx_thresh and norm_velocity_x > min_vel_thresh and consistent_right:
            return norm_velocity_x, "Right Swipe", dyn_conf
        elif norm_dx < -min_dx_thresh and norm_velocity_x < -min_vel_thresh and consistent_left:
            return norm_velocity_x, "Left Swipe", dyn_conf

        return norm_velocity_x, None, 0.0


# ==============================================================================
# 7. HIGH-DPI PIL ICON & GRAPHICS FACTORY SECTION
# ==============================================================================
class GraphicsFactory:
    @staticmethod
    def create_wave_logo(size=34):
        scale = 4
        S = size * scale
        img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)

        d.rounded_rectangle([0, 0, S - 1, S - 1], radius=int(S * 0.24), fill="#136DEC")

        cx, cy = int(S * 0.50), int(S * 0.60)
        palm_r = int(S * 0.16)
        d.ellipse([cx - palm_r, cy - palm_r, cx + palm_r, cy + palm_r], fill="#FFFFFF")
        d.rounded_rectangle([cx - palm_r, cy - int(S * 0.08), cx + palm_r, cy + int(S * 0.14)], radius=10, fill="#FFFFFF")

        fw = int(S * 0.065)
        fingers = [
            (cx - int(S * 0.14), cy - int(S * 0.28), cx - int(S * 0.14), cy),
            (cx - int(S * 0.045), cy - int(S * 0.34), cx - int(S * 0.045), cy),
            (cx + int(S * 0.05), cy - int(S * 0.31), cx + int(S * 0.05), cy),
            (cx + int(S * 0.14), cy - int(S * 0.23), cx + int(S * 0.14), cy),
            (cx - int(S * 0.24), cy - int(S * 0.08), cx - int(S * 0.10), cy + int(S * 0.04))
        ]
        for x0, y0, x1, y1 in fingers:
            d.line([x0, y0, x1, y1], fill="#FFFFFF", width=fw, joint="curve")
            r = fw // 2
            d.ellipse([x0 - r, y0 - r, x0 + r, y0 + r], fill="#FFFFFF")

        arc_w = max(4, int(S * 0.045))
        d.arc([int(S * 0.12), int(S * 0.14), int(S * 0.45), int(S * 0.50)], start=195, end=260, fill="#FFFFFF", width=arc_w)
        d.arc([int(S * 0.55), int(S * 0.14), int(S * 0.88), int(S * 0.50)], start=280, end=345, fill="#FFFFFF", width=arc_w)

        return ImageTk.PhotoImage(img.resize((size, size), Image.Resampling.LANCZOS))

    @staticmethod
    def create_avatar_icon(size=32):
        scale = 4
        S = size * scale
        img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.ellipse([0, 0, S - 1, S - 1], fill="#136DEC")
        hr = int(S * 0.14)
        cx, cy = S // 2, int(S * 0.38)
        d.ellipse([cx - hr, cy - hr, cx + hr, cy + hr], outline="#FFFFFF", width=int(S * 0.06))
        sr = int(S * 0.25)
        d.arc([cx - sr, int(S * 0.54), cx + sr, int(S * 0.96)], start=190, end=350, fill="#FFFFFF", width=int(S * 0.06))
        return ImageTk.PhotoImage(img.resize((size, size), Image.Resampling.LANCZOS))

    @staticmethod
    def create_toggle_switch(w=42, h=24, is_on=True):
        scale = 4
        W, H = w * scale, h * scale
        img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        bg = "#136DEC" if is_on else "#CBD5E1"
        d.rounded_rectangle([0, 0, W - 1, H - 1], radius=H // 2, fill=bg)
        pad = int(H * 0.12)
        knob_d = H - 2 * pad
        kx = (W - pad - knob_d) if is_on else pad
        d.ellipse([kx, pad, kx + knob_d, pad + knob_d], fill="#FFFFFF")
        return ImageTk.PhotoImage(img.resize((w, h), Image.Resampling.LANCZOS))

    @staticmethod
    def create_gesture_icon(kind, size=40):
        scale = 4
        S = size * scale
        img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.rounded_rectangle([0, 0, S - 1, S - 1], radius=int(S * 0.22), fill="#E8F1FD")

        fg = "#136DEC"
        lw = int(S * 0.055)
        cx, cy = S // 2, S // 2

        if kind in ("Right Swipe", "Left Swipe"):
            d.arc([int(S * 0.24), int(S * 0.20), int(S * 0.76), int(S * 0.55)], start=200, end=340, fill=fg, width=lw)
            if kind == "Right Swipe":
                ax, ay = int(S * 0.73), int(S * 0.32)
                d.line([ax - 14, ay - 10, ax, ay], fill=fg, width=lw)
                d.line([ax - 14, ay + 10, ax, ay], fill=fg, width=lw)
            else:
                ax, ay = int(S * 0.27), int(S * 0.32)
                d.line([ax + 14, ay - 10, ax, ay], fill=fg, width=lw)
                d.line([ax + 14, ay + 10, ax, ay], fill=fg, width=lw)
            d.rounded_rectangle([cx - int(S * 0.13), cy + int(S * 0.02), cx + int(S * 0.13), cy + int(S * 0.26)],
                                radius=12, outline=fg, width=lw)
            d.line([cx, cy + int(S * 0.02), cx, cy - int(S * 0.14)], fill=fg, width=lw)

        elif kind == "Open Palm":
            d.rounded_rectangle([cx - int(S * 0.15), cy - int(S * 0.02), cx + int(S * 0.15), cy + int(S * 0.26)],
                                radius=14, outline=fg, width=lw)
            for offset, length in [(-0.13, 0.22), (-0.04, 0.27), (0.04, 0.25), (0.13, 0.19)]:
                fx = cx + int(S * offset)
                d.line([fx, cy - int(S * 0.02), fx, cy - int(S * length)], fill=fg, width=lw)

        elif "Pinch" in kind:
            p1, p2 = (int(S * 0.28), int(S * 0.28)), (int(S * 0.52), int(S * 0.52))
            d.line([p1[0], p1[1], p2[0], p2[1]], fill=fg, width=lw)
            d.line([p1[0], p1[1], p1[0] + 16, p1[1]], fill=fg, width=lw)
            d.line([p1[0], p1[1], p1[0], p1[1] + 16], fill=fg, width=lw)
            d.ellipse([int(S * 0.50), int(S * 0.50), int(S * 0.74), int(S * 0.74)], outline=fg, width=lw)

        else:
            d.rounded_rectangle([cx - int(S * 0.14), cy + int(S * 0.02), cx + int(S * 0.14), cy + int(S * 0.26)],
                                radius=12, outline=fg, width=lw)
            d.line([cx - int(S * 0.04), cy + int(S * 0.02), cx - int(S * 0.04), cy - int(S * 0.25)], fill=fg, width=lw)
            d.ellipse([cx - int(S * 0.08), cy - int(S * 0.29), cx, cy - int(S * 0.21)], fill=fg)

        return ImageTk.PhotoImage(img.resize((size, size), Image.Resampling.LANCZOS))

# ==============================================================================
# 8. SETTINGS VIEW, CALIBRATION CONTROLS & USER MANUAL MIXIN
# ==============================================================================
class WaveSettingsAndManualMixin:
    GESTURE_MANUAL_ITEMS = [
        ("swipe_lr", "Swipe Left / Right", "Motion", "Slide your hand sideways left or right across the camera.", "Prev / Next Slide"),
        ("open_palm", "Hold Open Palm", "Hold 1.2s", "Open all 5 fingers and hold steady to pause/resume & save ink.", "Pause + Save Ink"),
        ("index_draw", "Hold Index Finger", "Hold 0.25s", "Point index finger up to draw ink; curl or lower finger to stop.", "Air-Draw Pen"),
        ("three_undo", "Hold 3 Fingers", "Hold 0.9s", "Hold 3 fingers up with pinky folded to undo your last line.", "Undo Last Stroke"),
        ("four_zoom", "Hold 4 Fingers", "Hold 0.85s", "Hold 4 fingers up with thumb tucked to lock or unlock zoom.", "Lock / Unlock Zoom"),
        ("pinky_star", "Hold Pinky", "Hold 0.65s", "Hold only the pinky finger up to star/unstar & snap the slide.", "Star + Slide Pic"),
        ("peace_mic", "Hold Peace Sign (✌️)", "Hold ~1.0s", "Spread 2 fingers in a V shape to turn the mic ON or OFF.", "Mic ON / OFF"),
        ("thumbs_up", "Hold Thumbs Up (👍)", "Hold 0.85s", "Make a fist with thumb pointing up to toggle slideshow mode.", "Slideshow / Esc"),
    ]

    VOICE_MANUAL_ITEMS = [
        (
            "'focus' / 'spotlight'",
            "Instant once spoken while mic is ON (no hold timer). Dims around drawn ink or screen center; say again to turn off.",
            "Spotlight Dim",
        ),
        (
            "'zoom 100' / 'zoom 200' / 'unlock zoom'",
            "Instant once spoken while mic is ON (no hold timer). Sets zoom percentage directly or unlocks/locks pinch-to-zoom.",
            "Slide Zoom",
        ),
        (
            "'bookmark slide' / 'return slide'",
            "Instant once spoken while mic is ON (no hold timer). Pins the current slide or jumps back to your pinned slide.",
            "Pin Queue",
        ),
        (
            "'star slide' / 'unstar'",
            "Instant once spoken while mic is ON (no hold timer). Marks the current slide as important and saves a slide picture.",
            "Star Slide",
        ),
        (
            "'save question <text>' / 'show questions'",
            "Instant once spoken while mic is ON (no hold timer). Saying 'save question' alone waits for your next spoken question; 'show questions' opens saved Q&A.",
            "Q&A Parking Lot",
        ),
        (
            "'open log' / 'close log'",
            "Instant once spoken while mic is ON (no hold timer). Opens or hides the live session notes window.",
            "Session Log",
        ),
    ]

    HOLD_DURATION_CONTROLS = [
        ("palm_hold_duration", "Open Palm Hold (Pause + Ink)", 0.30, 4.00, 0.05, 1.20),
        ("draw_arm_duration", "Index Finger Arm Hold (Air-Draw)", 0.05, 2.00, 0.05, 0.25),
        ("undo_hold_duration", "3-Finger Hold (Undo Stroke)", 0.30, 3.50, 0.05, 0.90),
        ("zoom_lock_hold_duration", "4-Finger Hold (Lock / Unlock Zoom)", 0.30, 3.50, 0.05, 0.85),
        ("star_hold_duration", "Pinky Hold (Star + Slide Pic)", 0.25, 3.50, 0.05, 0.65),
        ("thumb_hold_duration", "Thumbs Up Hold (Slideshow)", 0.30, 3.50, 0.05, 0.85),
    ]

    # Exact 1-20 reference for LightLiveP.png / DarkLiveP.png
    LIVE_SCREEN_ALL_REFERENCE = [
        ("1", "Navigation Tabs", "Switches between 'Live Presentation' and 'Settings & Keybinds'."),
        ("2", "Camera Active Status", "Shows whether your webcam is running and displays the live camera FPS."),
        ("3", "Engine Toggle", "Turns the gesture recognition engine ON or OFF—when ON, WAVE reads hand gestures to trigger actions; when OFF, hand gesture actions pause without closing your view."),
        ("4", "Theme Toggle", "Switches the screen between Light mode (LightLiveP.png) and Dark mode (DarkLiveP.png)."),
        ("5", "Camera & Green Status Text", "Shows the live camera feed and status text inside the view so you can see readiness, hand tracking, or hold prompts."),
        ("6", "Gesture Telemetry Card", "Shows the last recognized gesture, the STANDBY status badge, and the last dispatched action."),
        ("7", "PIN Pill", "Shows pinned slide numbers in the return queue, or NONE if none are pinned."),
        ("8", "SLIDE Pill", "Shows the current slide number being tracked."),
        ("9", "HAND Pill", "Shows whether a hand is detected in the camera view, or NONE if no hand is seen."),
        ("10", "MODE Pill", "Shows whether gesture recognition mode is currently ON or OFF."),
        ("11", "Pause", "Temporarily pauses or resumes gesture actions so casual hand movement while speaking does not trigger commands."),
        ("12", "Cam Off / On", "Turns the webcam feed ON or OFF."),
        ("13", "Zoom ON / Off", "Toggles slide zoom lock/active state so you can zoom when needed and avoid accidental zooming."),
        ("14", "Mic", "Starts or stops microphone recording for spoken notes and voice commands."),
        ("15", "Session Log", "Opens or hides the yellow floating Live Session Log window (A)."),
        ("16", "Spot", "Turns the spotlight overlay on or off to highlight a focus area."),
        ("17", "Pin", "Pins the current slide to return to later, or jumps back to a pinned slide."),
        ("18", "Undo", "Removes your last drawn stroke."),
        ("19", "CONF", "Shows how confident WAVE was in recognizing your last gesture."),
        ("20", "FPS, LAT, ROI, ZOOM", "Shows video frame rate (FPS), processing latency in ms (LAT), focus zone status (ROI), and zoom state (ZOOM)."),
    ]

    # Grouped in display order: A (1-9) -> B & C -> D (D1-D3) -> E (E1-E2)
    POPUP_GUIDE_SECTIONS = [
        (
            "A",
            "Live Session Log (A — Callouts 1–9)",
            "#D97706",
            "code_live_log",
            960,
            420,
            [
                ("A", "Live Session Log Window", "The yellow floating log window opened from 'Session Log' (15)."),
                ("1", "Start Mic", "Starts or stops voice recording for spoken notes and voice commands."),
                ("2", "Review & Share", "Opens popup D (Traceable Session Review & Share) to review your session log, copy a summary, or save/open in browser."),
                ("3", "Star Slide", "Marks the current slide as important and saves a slide picture."),
                ("4", "Starred List", "Opens popup E (Starred Important Slides) to view starred slides and their captured slide pictures."),
                ("5", "+ Park Q&A", "Opens popup C (Park Audience Question) so you can type and park an audience question for the current slide."),
                ("6", "Saved Q&A", "Opens popup B (Saved Audience Questions) to view all saved audience questions in order."),
                ("7", "Actions", "Quick action buttons for Pin Slide, Return Next, Zoom 150%, and Zoom 100%."),
                ("8", "Live Session Log Area", "Displays your chronological live session notes, timestamps, slide tags, and captured items."),
                ("9", "Add / Clear Input", "Type a note yourself and click Add to append it, or click Clear to clear the log."),
            ],
        ),
        (
            "B & C",
            "Saved Audience Questions (B) & Park Audience Question (C)",
            "#6D28D9",
            "code_qa_pair",
            960,
            250,
            [
                ("B", "Saved Audience Questions", "Opened from Live Session Log button 6 (Saved Q&A). Lists saved questions in order or shows how to park one."),
                ("C", "Park Audience Question", "Opened from Live Session Log button 5 (+ Park Q&A). Type a question or follow-up for the current slide and click OK to save or Cancel to close."),
            ],
        ),
        (
            "D",
            "Traceable Session Review & Share (D — Callouts D1–D3)",
            "#059669",
            "code_share_tab",
            960,
            390,
            [
                ("D", "Session Review & Share Window", "Opened from Live Session Log button 2 (Review & Share) to review and export your full session timeline."),
                ("D1", "Show Starred Slides Only", "Filters the log to show only slides marked as starred."),
                ("D2", "Session Log Timeline", "Shows the session details and chronological log entries (timestamps, slide numbers, stars, and slide images)."),
                ("D3", "Copy Summary / Save HTML, PDF, MD / Open in Browser", "Copies the summary to clipboard, saves as HTML, PDF, or Markdown, or opens the recap in your browser."),
            ],
        ),
        (
            "E",
            "Starred Important Slides (E — Callouts E1–E2)",
            "#DC2626",
            "code_starred_tab",
            960,
            360,
            [
                ("E", "Starred Slides Window", "Opened from Live Session Log button 4 (Starred List) to review slides marked as important."),
                ("E1", "Slide Info & Spoken Highlights", "Shows the slide number, spoken line/image counts, and what was spoken on that starred slide."),
                ("E2", "Export Starred Slides Only", "Opens popup D (Traceable Session Review & Share) filtered to starred slides only (including captured slide pictures)."),
            ],
        ),
    ]

    @classmethod
    def _load_ui_font(cls, size, bold=False):
        if os.name == "nt":
            win_fonts = Path(os.environ.get("WINDIR", "C:\\Windows")) / "Fonts"
            candidates = [win_fonts / "segoeuib.ttf", win_fonts / "arialbd.ttf"] if bold else [win_fonts / "segoeui.ttf", win_fonts / "arial.ttf"]
            for fp in candidates:
                if fp.exists():
                    try:
                        return ImageFont.truetype(str(fp), size=size)
                    except Exception:
                        pass
        return ImageFont.load_default()

    @classmethod
    def _draw_badge(cls, draw, x, y, text, bg_color="#111827", fg_color="#FFFFFF", size=14, font=None):
        """Helper to draw standardized circular callout badges."""
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        r = max(size, tw + 6, th + 6)

        draw.ellipse([x - r // 2, y - r // 2, x + r // 2, y + r // 2], fill=bg_color, outline="#FFFFFF", width=2)
        draw.text((x - tw // 2, y - th // 2 - 1), text, fill=fg_color, font=font)

    @classmethod
    def _resolve_asset_file(cls, filenames):
        """Checks BUNDLE_DIR/assets and RUNTIME_DIR/assets for any matching filename."""
        search_dirs = [BUNDLE_DIR / "assets", RUNTIME_DIR / "assets"]
        for base_dir in search_dirs:
            for fname in filenames:
                p = base_dir / fname
                if p.exists():
                    return p
        return None

    @classmethod
    def _render_live_screen_overview(cls, is_dark=False, width=1100, height=460):
        """Loads LightLiveP.png or DarkLiveP.png from assets/ first; falls back to code diagram."""
        target_names = (
            ["DarkLiveP.png", "DarkLiveP.jpg", "darklivep.png", "darklivep.jpg"]
            if is_dark
            else ["LightLiveP.png", "LightLiveP.jpg", "lightlivep.png", "lightlivep.jpg"]
        )
        img_path = cls._resolve_asset_file(target_names)
        if img_path is not None:
            try:
                base = Image.open(str(img_path)).convert("RGB")
                base.thumbnail((width, height), Image.Resampling.LANCZOS)
                return ImageTk.PhotoImage(base)
            except Exception:
                pass

        scale = 2
        W, H = width * scale, height * scale

        bg_main = "#0F172A" if is_dark else "#F1F5F9"
        card_bg = "#1E293B" if is_dark else "#FFFFFF"
        text_fg = "#F8FAFC" if is_dark else "#0F172A"
        border_col = "#334155" if is_dark else "#CBD5E1"

        img = Image.new("RGB", (W, H), bg_main)
        d = ImageDraw.Draw(img)

        f_norm = cls._load_ui_font(10 * scale, bold=False)
        f_bold = cls._load_ui_font(10 * scale, bold=True)
        f_title = cls._load_ui_font(15 * scale, bold=True)
        f_btn = cls._load_ui_font(9 * scale, bold=True)
        f_badge = cls._load_ui_font(10 * scale, bold=True)

        # 1. Navbar
        d.rounded_rectangle([10 * scale, 10 * scale, W - 10 * scale, 58 * scale], radius=8 * scale, fill=card_bg, outline=border_col, width=2)
        d.rounded_rectangle([22 * scale, 18 * scale, 48 * scale, 44 * scale], radius=6 * scale, fill="#136DEC")
        d.text((58 * scale, 22 * scale), "WAVE", fill=text_fg, font=f_title)

        d.rounded_rectangle([155 * scale, 18 * scale, 285 * scale, 44 * scale], radius=6 * scale, fill="#334155" if is_dark else "#F8FAFC", outline=border_col, width=2)
        d.text((166 * scale, 24 * scale), "Live Presentation", fill=text_fg, font=f_bold)
        d.text((302 * scale, 24 * scale), "Settings & Keybinds", fill="#94A3B8" if is_dark else "#64748B", font=f_norm)

        d.rounded_rectangle([W - 455 * scale, 20 * scale, W - 255 * scale, 44 * scale], radius=12 * scale, fill="#0F172A" if is_dark else "#F8FAFC", outline=border_col, width=1)
        d.text((W - 438 * scale, 25 * scale), "● CAM ACTIVE (41.7 FPS)", fill="#10B981", font=f_norm)

        d.text((W - 225 * scale, 25 * scale), "ENGINE", fill="#94A3B8" if is_dark else "#475569", font=f_norm)
        d.rounded_rectangle([W - 155 * scale, 21 * scale, W - 115 * scale, 43 * scale], radius=11 * scale, fill="#136DEC")

        d.ellipse([W - 95 * scale, 21 * scale, W - 65 * scale, 43 * scale], fill="#1E3A8A" if is_dark else "#E0E7FF")
        d.text((W - 86 * scale, 25 * scale), "👤", fill="#93C5FD" if is_dark else "#3730A3", font=f_norm)
        d.rounded_rectangle([W - 55 * scale, 21 * scale, W - 14 * scale, 43 * scale], radius=6 * scale, fill="#0F172A" if is_dark else "#F8FAFC", outline=border_col, width=1)
        d.text((W - 48 * scale, 25 * scale), "Theme", fill=text_fg, font=f_norm)

        # 2. Camera Feed
        d.rounded_rectangle([16 * scale, 68 * scale, W - 16 * scale, 336 * scale], radius=6 * scale, fill="#111827" if is_dark else "#2B2D30", outline=border_col, width=2)
        d.text((36 * scale, 84 * scale), "DIRECTION: READY (NO HAND)", fill="#4ADE80", font=f_title)
        d.text((W // 2 - 140 * scale, 195 * scale), "Live Camera Feed & Hand Overlay", fill="#94A3B8", font=f_bold)

        # 3. Telemetry Card
        d.rounded_rectangle([16 * scale, 346 * scale, W - 16 * scale, 408 * scale], radius=6 * scale, fill=card_bg, outline=border_col, width=2)
        d.rounded_rectangle([32 * scale, 356 * scale, 66 * scale, 390 * scale], radius=6 * scale, fill="#1E3A8A" if is_dark else "#E8F1FD")
        d.text((82 * scale, 354 * scale), "Awaiting Gesture...", fill=text_fg, font=f_bold)
        d.rounded_rectangle([245 * scale, 356 * scale, 320 * scale, 378 * scale], radius=4 * scale, fill="#0F172A" if is_dark else "#F1F5F9")
        d.text((254 * scale, 360 * scale), "STANDBY", fill="#94A3B8" if is_dark else "#64748B", font=f_norm)
        d.text((82 * scale, 382 * scale), "Last Dispatched: None", fill="#94A3B8" if is_dark else "#64748B", font=f_norm)

        pills = ["PIN: NONE", "SLIDE: 1", "HAND: NONE", "MODE: ON"]
        px = W - 470 * scale
        for p in pills:
            d.rounded_rectangle([px, 362 * scale, px + 106 * scale, 390 * scale], radius=6 * scale, fill="#0F172A" if is_dark else "#F8FAFC", outline=border_col, width=1)
            d.text((px + 10 * scale, 370 * scale), p, fill=text_fg, font=f_norm)
            px += 112 * scale

        # 4. Bottom Control Bar
        d.rounded_rectangle([16 * scale, 416 * scale, W - 16 * scale, H - 10 * scale], radius=6 * scale, fill=card_bg, outline=border_col, width=2)

        btns = [
            ("Pause", "#0F172A" if is_dark else "#F8FAFC"),
            ("Cam Off", "#2B161A" if is_dark else "#FEF2F2"),
            ("Zoom ON", "#064E3B" if is_dark else "#DCFCE7"),
            ("Mic (✌️)", "#3B2F08" if is_dark else "#FEF9C3"),
            ("Session Log", "#3B2F08" if is_dark else "#FEF9C3"),
            ("Spot", "#0F172A" if is_dark else "#F8FAFC"),
            ("Pin", "#1E3A8A" if is_dark else "#E8F1FD"),
            ("Undo", "#0F172A" if is_dark else "#F8FAFC"),
        ]

        bx = 30 * scale
        bw = 104 * scale
        gap = 10 * scale
        for txt, col in btns:
            d.rounded_rectangle([bx, 428 * scale, bx + bw, 450 * scale], radius=5 * scale, fill=col, outline=border_col, width=1)
            d.text((bx + 10 * scale, 434 * scale), txt, fill=text_fg, font=f_btn)
            bx += bw + gap

        muted = "#94A3B8" if is_dark else "#64748B"
        d.text((bx + 6 * scale, 434 * scale), "CONF: 0.0%", fill=muted, font=f_norm)
        cls._draw_badge(d, bx + 28 * scale, 418 * scale, "19", size=17 * scale, font=f_badge)

        d.text((W - 310 * scale, 434 * scale), "FPS: 41.7 | LAT: 15.3 ms | ROI OFF | ZOOM: IDLE", fill=muted, font=f_norm)
        cls._draw_badge(d, W - 180 * scale, 418 * scale, "20", size=17 * scale, font=f_badge)

        cls._draw_badge(d, 215 * scale, 14 * scale, "1", size=17 * scale, font=f_badge)
        cls._draw_badge(d, W - 455 * scale, 14 * scale, "2", size=17 * scale, font=f_badge)
        cls._draw_badge(d, W - 225 * scale, 14 * scale, "3", size=17 * scale, font=f_badge)
        cls._draw_badge(d, W - 48 * scale, 14 * scale, "4", size=17 * scale, font=f_badge)
        cls._draw_badge(d, 28 * scale, 78 * scale, "5", size=17 * scale, font=f_badge)
        cls._draw_badge(d, 28 * scale, 352 * scale, "6", size=17 * scale, font=f_badge)

        px = W - 470 * scale
        for idx_p in range(7, 11):
            cls._draw_badge(d, px + 8 * scale, 356 * scale, str(idx_p), size=17 * scale, font=f_badge)
            px += 112 * scale

        bx = 30 * scale
        for idx_b in range(11, 19):
            cls._draw_badge(d, bx + 8 * scale, 418 * scale, str(idx_b), size=17 * scale, font=f_badge)
            bx += bw + gap

        return ImageTk.PhotoImage(img.resize((width, height), Image.Resampling.LANCZOS))

    @classmethod
    def _render_single_guide_image(cls, diagram_key, is_dark=False, width=960, height=360):
        """Renders each popup/tab diagram cleanly in code with matching callout badges."""
        scale = 2
        W, H = width * scale, height * scale

        bg_main = "#F1F5F9"
        card_bg = "#FFFFFF"
        text_fg = "#0F172A"
        border_col = "#CBD5E1"

        img = Image.new("RGB", (W, H), bg_main)
        d = ImageDraw.Draw(img)

        f_norm = cls._load_ui_font(9 * scale, bold=False)
        f_bold = cls._load_ui_font(10 * scale, bold=True)
        f_title = cls._load_ui_font(13 * scale, bold=True)
        f_badge = cls._load_ui_font(10 * scale, bold=True)

        if diagram_key == "code_live_log":
            ax0, ay0, ax1, ay1 = 24 * scale, 22 * scale, W - 24 * scale, H - 16 * scale
            d.rounded_rectangle([ax0, ay0, ax1, ay1], radius=8 * scale, fill="#FEF9C3", outline="#CA8A04", width=2)
            d.rectangle([ax0 + 2, ay0 + 2, ax1 - 2, ay0 + 44 * scale], fill="#FDE047")
            d.text((ax0 + 42 * scale, ay0 + 13 * scale), "LIVE SESSION LOG", fill="#713F12", font=f_title)
            cls._draw_badge(d, ax0 + 14 * scale, ay0 + 12 * scale, "A", size=18 * scale, font=f_badge)

            d.rounded_rectangle([ax1 - 295 * scale, ay0 + 10 * scale, ax1 - 165 * scale, ay0 + 36 * scale], radius=5 * scale, fill="#10B981")
            d.text((ax1 - 262 * scale, ay0 + 16 * scale), "Start Mic", fill="#FFFFFF", font=f_bold)
            cls._draw_badge(d, ax1 - 295 * scale, ay0 + 12 * scale, "1", size=17 * scale, font=f_badge)

            d.rounded_rectangle([ax1 - 155 * scale, ay0 + 10 * scale, ax1 - 36 * scale, ay0 + 36 * scale], radius=5 * scale, fill="#2563EB")
            d.text((ax1 - 138 * scale, ay0 + 16 * scale), "Review & Share", fill="#FFFFFF", font=f_bold)
            cls._draw_badge(d, ax1 - 155 * scale, ay0 + 12 * scale, "2", size=17 * scale, font=f_badge)

            d.text((ax0 + 20 * scale, ay0 + 56 * scale), "Slide #1 — WAVE Presentation", fill="#1E3A8A", font=f_bold)

            d.rounded_rectangle([ax0 + 20 * scale, ay0 + 84 * scale, ax0 + 150 * scale, ay0 + 114 * scale], radius=5 * scale, fill="#FEF08A", outline="#CA8A04")
            d.text((ax0 + 45 * scale, ay0 + 92 * scale), "☆ Star Slide", fill="#713F12", font=f_bold)
            cls._draw_badge(d, ax0 + 20 * scale, ay0 + 84 * scale, "3", size=17 * scale, font=f_badge)

            d.rounded_rectangle([ax0 + 166 * scale, ay0 + 84 * scale, ax0 + 305 * scale, ay0 + 114 * scale], radius=5 * scale, fill="#FFE4E6", outline="#F43F5E")
            d.text((ax0 + 190 * scale, ay0 + 92 * scale), "★ Starred List", fill="#9F1239", font=f_bold)
            cls._draw_badge(d, ax0 + 166 * scale, ay0 + 84 * scale, "4", size=17 * scale, font=f_badge)

            d.rounded_rectangle([ax1 - 300 * scale, ay0 + 84 * scale, ax1 - 165 * scale, ay0 + 114 * scale], radius=5 * scale, fill="#9333EA")
            d.text((ax1 - 268 * scale, ay0 + 92 * scale), "+ Park Q&A", fill="#FFFFFF", font=f_bold)
            cls._draw_badge(d, ax1 - 300 * scale, ay0 + 84 * scale, "5", size=17 * scale, font=f_badge)

            d.rounded_rectangle([ax1 - 150 * scale, ay0 + 84 * scale, ax1 - 20 * scale, ay0 + 114 * scale], radius=5 * scale, fill="#F3E8FF", outline="#A855F7")
            d.text((ax1 - 122 * scale, ay0 + 92 * scale), "📌 Saved Q&A", fill="#581C87", font=f_bold)
            cls._draw_badge(d, ax1 - 150 * scale, ay0 + 84 * scale, "6", size=17 * scale, font=f_badge)

            d.text((ax0 + 36 * scale, ay0 + 132 * scale), "Actions:", fill="#713F12", font=f_bold)
            cls._draw_badge(d, ax0 + 16 * scale, ay0 + 132 * scale, "7", size=17 * scale, font=f_badge)
            for idx_a, act_txt in enumerate(["Pin Slide", "Return Next", "Zoom 150%", "Zoom 100%"]):
                x_a = ax0 + (100 + idx_a * 124) * scale
                d.rounded_rectangle([x_a, ay0 + 126 * scale, x_a + 112 * scale, ay0 + 150 * scale], radius=4 * scale, fill="#DBEAFE", outline="#93C5FD")
                d.text((x_a + 14 * scale, ay0 + 132 * scale), act_txt, fill="#1E3A8A", font=f_norm)

            d.rectangle([ax0 + 20 * scale, ay0 + 164 * scale, ax1 - 20 * scale, ay1 - 54 * scale], fill="#FFFBEB", outline="#FDE047", width=2)
            d.text((ax0 + 36 * scale, ay0 + 178 * scale), "Chronological Session Notes & Captured Events", fill="#64748B", font=f_norm)
            cls._draw_badge(d, ax0 + 20 * scale, ay0 + 164 * scale, "8", size=17 * scale, font=f_badge)

            d.rectangle([ax0 + 20 * scale, ay1 - 42 * scale, ax1 - 165 * scale, ay1 - 14 * scale], fill="#FFFFFF", outline="#CA8A04", width=1)
            d.rounded_rectangle([ax1 - 152 * scale, ay1 - 42 * scale, ax1 - 88 * scale, ay1 - 14 * scale], radius=4 * scale, fill="#D97706")
            d.text((ax1 - 134 * scale, ay1 - 35 * scale), "Add", fill="#FFFFFF", font=f_bold)
            d.rounded_rectangle([ax1 - 80 * scale, ay1 - 42 * scale, ax1 - 20 * scale, ay1 - 14 * scale], radius=4 * scale, fill="#FEF08A", outline="#CA8A04")
            d.text((ax1 - 66 * scale, ay1 - 35 * scale), "Clear", fill="#713F12", font=f_bold)
            cls._draw_badge(d, ax0 + 14 * scale, ay1 - 42 * scale, "9", size=17 * scale, font=f_badge)

        elif diagram_key == "code_qa_pair":
            mid_x = W // 2
            bx0, by0, bx1, by1 = 20 * scale, 22 * scale, mid_x - 16 * scale, H - 16 * scale
            d.rounded_rectangle([bx0, by0, bx1, by1], radius=8 * scale, fill=card_bg, outline=border_col, width=2)
            d.text((bx0 + 24 * scale, by0 + 14 * scale), "Saved Audience Questions (Q&A)", fill=text_fg, font=f_title)
            cls._draw_badge(d, bx0 + 12 * scale, by0 + 12 * scale, "B", size=18 * scale, font=f_badge)
            d.text((bx0 + 24 * scale, by0 + 66 * scale), "Shows parked audience questions in chronological order", fill="#475569", font=f_norm)
            d.text((bx0 + 24 * scale, by0 + 88 * scale), "with timestamps and slide numbers.", fill="#475569", font=f_norm)

            cx0, cy0, cx1, cy1 = mid_x + 16 * scale, 22 * scale, W - 20 * scale, H - 16 * scale
            d.rounded_rectangle([cx0, cy0, cx1, cy1], radius=8 * scale, fill=card_bg, outline=border_col, width=2)
            d.text((cx0 + 24 * scale, cy0 + 14 * scale), "Park Audience Question", fill=text_fg, font=f_title)
            cls._draw_badge(d, cx0 + 12 * scale, cy0 + 12 * scale, "C", size=18 * scale, font=f_badge)
            d.text((cx0 + 24 * scale, cy0 + 52 * scale), "Question or follow-up to park for Slide #1:", fill=text_fg, font=f_bold)
            d.rectangle([cx0 + 24 * scale, cy0 + 78 * scale, cx1 - 24 * scale, cy0 + 112 * scale], fill="#F8FAFC", outline=border_col, width=2)
            d.rounded_rectangle([cx0 + 90 * scale, cy1 - 54 * scale, cx0 + 190 * scale, cy1 - 20 * scale], radius=5 * scale, fill="#E2E8F0", outline="#94A3B8")
            d.text((cx0 + 128 * scale, cy1 - 44 * scale), "OK", fill=text_fg, font=f_bold)
            d.rounded_rectangle([cx0 + 206 * scale, cy1 - 54 * scale, cx0 + 316 * scale, cy1 - 20 * scale], radius=5 * scale, fill="#E2E8F0", outline="#94A3B8")
            d.text((cx0 + 238 * scale, cy1 - 44 * scale), "Cancel", fill=text_fg, font=f_bold)

        elif diagram_key == "code_share_tab":
            dx0, dy0, dx1, dy1 = 24 * scale, 22 * scale, W - 24 * scale, H - 16 * scale
            d.rounded_rectangle([dx0, dy0, dx1, dy1], radius=8 * scale, fill=card_bg, outline=border_col, width=2)
            d.text((dx0 + 36 * scale, dy0 + 14 * scale), "Chronological Session Review & Export", fill=text_fg, font=f_title)
            cls._draw_badge(d, dx0 + 14 * scale, dy0 + 12 * scale, "D", size=18 * scale, font=f_badge)

            d.rounded_rectangle([dx0 + 20 * scale, dy0 + 48 * scale, dx1 - 20 * scale, dy0 + 82 * scale], radius=5 * scale, fill="#F8FAFC", outline=border_col)
            d.text((dx0 + 48 * scale, dy0 + 58 * scale), "☐ Show Starred Slides Only", fill=text_fg, font=f_bold)
            cls._draw_badge(d, dx0 + 24 * scale, dy0 + 58 * scale, "D1", size=17 * scale, font=f_badge)
            d.rounded_rectangle([dx1 - 150 * scale, dy0 + 53 * scale, dx1 - 30 * scale, dy0 + 77 * scale], radius=4 * scale, fill="#DCFCE7")
            d.text((dx1 - 136 * scale, dy0 + 59 * scale), "✓ Sorted by time", fill="#15803D", font=f_norm)

            d.rectangle([dx0 + 20 * scale, dy0 + 94 * scale, dx1 - 20 * scale, dy1 - 62 * scale], fill="#FFFFFF", outline=border_col, width=1)
            d.text((dx0 + 36 * scale, dy0 + 108 * scale), "Session Timeline & Captured Log Entries", fill="#475569", font=f_norm)
            cls._draw_badge(d, dx0 + 20 * scale, dy0 + 94 * scale, "D2", size=17 * scale, font=f_badge)

            d.rounded_rectangle([dx0 + 36 * scale, dy1 - 48 * scale, dx0 + 185 * scale, dy1 - 16 * scale], radius=5 * scale, fill="#2563EB")
            d.text((dx0 + 54 * scale, dy1 - 39 * scale), "Copy Summary", fill="#FFFFFF", font=f_bold)
            d.rounded_rectangle([dx0 + 198 * scale, dy1 - 48 * scale, dx0 + 380 * scale, dy1 - 16 * scale], radius=5 * scale, fill="#059669")
            d.text((dx0 + 214 * scale, dy1 - 39 * scale), "Save HTML / PDF / MD", fill="#FFFFFF", font=f_bold)
            d.rounded_rectangle([dx0 + 393 * scale, dy1 - 48 * scale, dx0 + 545 * scale, dy1 - 16 * scale], radius=5 * scale, fill="#E2E8F0")
            d.text((dx0 + 412 * scale, dy1 - 39 * scale), "Open in Browser", fill=text_fg, font=f_bold)
            cls._draw_badge(d, dx0 + 16 * scale, dy1 - 32 * scale, "D3", size=17 * scale, font=f_badge)

        elif diagram_key == "code_starred_tab":
            ex0, ey0, ex1, ey1 = 24 * scale, 22 * scale, W - 24 * scale, H - 16 * scale
            d.rounded_rectangle([ex0, ey0, ex1, ey1], radius=8 * scale, fill=card_bg, outline=border_col, width=2)
            d.text((ex0 + 36 * scale, ey0 + 14 * scale), "Starred Slides — Spoken Highlights & Slide Pictures", fill=text_fg, font=f_title)
            cls._draw_badge(d, ex0 + 14 * scale, ey0 + 12 * scale, "E", size=18 * scale, font=f_badge)

            d.rounded_rectangle([ex0 + 24 * scale, ey0 + 62 * scale, ex1 - 24 * scale, ey0 + 150 * scale], radius=6 * scale, fill="#FFFBEB", outline="#FDE047", width=2)
            d.text((ex0 + 42 * scale, ey0 + 74 * scale), "Slide #1 • Spoken Lines & Images", fill=text_fg, font=f_bold)
            d.text((ex0 + 42 * scale, ey0 + 102 * scale), "Talked about: spoken highlights & timestamps", fill="#475569", font=f_norm)
            cls._draw_badge(d, ex0 + 24 * scale, ey0 + 62 * scale, "E1", size=17 * scale, font=f_badge)

            d.rounded_rectangle([ex0 + 36 * scale, ey1 - 52 * scale, ex0 + 260 * scale, ey1 - 18 * scale], radius=5 * scale, fill="#DC2626")
            d.text((ex0 + 54 * scale, ey1 - 43 * scale), "Export Starred Slides Only", fill="#FFFFFF", font=f_bold)
            cls._draw_badge(d, ex0 + 16 * scale, ey1 - 35 * scale, "E2", size=17 * scale, font=f_badge)

        return ImageTk.PhotoImage(img.resize((width, height), Image.Resampling.LANCZOS))

    @classmethod
    def _draw_hand_pose(cls, draw, cx, cy, scale_f, skin_fill, skin_outline, finger_states, sideways_dir=0):
        thumb_up, idx_up, mid_up, rng_up, pnk_up = finger_states
        s = scale_f

        if sideways_dir != 0:
            d_sign = 1 if sideways_dir > 0 else -1
            pw = int(16 * s)
            ph = int(12 * s)
            draw.rounded_rectangle(
                [cx - pw, cy - ph, cx + pw, cy + ph],
                radius=max(6, int(7 * s)),
                fill=skin_fill,
                outline=skin_outline,
                width=max(2, int(2.2 * s))
            )
            if thumb_up:
                draw.line(
                    [(cx - d_sign * int(3 * s), cy - ph + 2), (cx + d_sign * int(10 * s), cy - ph - int(10 * s))],
                    fill=skin_outline, width=max(4, int(5 * s))
                )
                r_t = max(3, int(2.8 * s))
                tx = cx + d_sign * int(10 * s)
                ty = cy - ph - int(10 * s)
                draw.ellipse([tx - r_t, ty - r_t, tx + r_t, ty + r_t], fill=skin_fill, outline=skin_outline, width=max(2, int(1.8 * s)))

            y_offsets = [-0.65, -0.22, 0.22, 0.65]
            f_lens = [15, 18, 16, 13]
            f_ups = [idx_up, mid_up, rng_up, pnk_up]
            for yf, flen, fup in zip(y_offsets, f_lens, f_ups):
                fy = cy + int(yf * ph)
                if fup:
                    tip_x = cx + d_sign * (pw + int(flen * s))
                    draw.line([(cx + d_sign * (pw - 2), fy), (tip_x, fy)], fill=skin_outline, width=max(4, int(4.8 * s)))
                    r = max(3, int(2.6 * s))
                    draw.ellipse([tip_x - r, fy - r, tip_x + r, fy + r], fill=skin_fill, outline=skin_outline, width=max(2, int(1.8 * s)))
                else:
                    kn_x = cx + d_sign * (pw + int(2 * s))
                    r = max(3, int(2.8 * s))
                    draw.ellipse([kn_x - r, fy - r, kn_x + r, fy + r], fill=skin_fill, outline=skin_outline, width=max(2, int(1.8 * s)))
            return

        pw = int(15 * s)
        ph = int(17 * s)
        palm_top = cy - int(4 * s)
        palm_bot = palm_top + ph
        draw.rounded_rectangle(
            [cx - pw, palm_top, cx + pw, palm_bot],
            radius=max(6, int(7 * s)),
            fill=skin_fill,
            outline=skin_outline,
            width=max(2, int(2.2 * s))
        )

        if thumb_up:
            draw.line(
                [(cx - pw + 2, palm_top + int(5 * s)), (cx - pw - int(10 * s), palm_top - int(12 * s))],
                fill=skin_outline, width=max(4, int(5.5 * s))
            )
            draw.ellipse(
                [cx - pw - int(14 * s), palm_top - int(16 * s), cx - pw - int(6 * s), palm_top - int(8 * s)],
                fill=skin_fill, outline=skin_outline, width=max(2, int(2 * s))
            )
        else:
            draw.rounded_rectangle(
                [cx - pw - int(7 * s), palm_top + int(3 * s), cx - pw + int(3 * s), palm_top + int(13 * s)],
                radius=4, fill=skin_fill, outline=skin_outline, width=max(2, int(2 * s))
            )

        is_peace_v = (idx_up and mid_up and not rng_up and not pnk_up)
        specs = [
            (-0.68, 17, idx_up, -int(5 * s) if is_peace_v else 0),
            (-0.23, 21, mid_up, +int(5 * s) if is_peace_v else 0),
            (0.23, 19, rng_up, 0),
            (0.68, 15, pnk_up, 0),
        ]
        for x_frac, ext_len, is_up, tip_spread in specs:
            fx = cx + int(x_frac * pw)
            if is_up:
                top_y = palm_top - int(ext_len * s)
                tip_x = fx + tip_spread
                draw.line([(fx, palm_top + 2), (tip_x, top_y)], fill=skin_outline, width=max(4, int(5.0 * s)))
                r = max(3, int(2.8 * s))
                draw.ellipse([tip_x - r, top_y - r, tip_x + r, top_y + r], fill=skin_fill, outline=skin_outline, width=max(2, int(1.8 * s)))
            else:
                kn_y = palm_top - int(3 * s)
                r = max(3, int(3.2 * s))
                draw.ellipse([fx - r, kn_y - r, fx + r, kn_y + r], fill=skin_fill, outline=skin_outline, width=max(2, int(1.8 * s)))

    @classmethod
    def _build_animated_gesture_frames(cls, kind, is_dark=False, size=48):
        scale = 3
        num_frames = 6
        frames = []

        is_swipe = (kind == "swipe_lr")
        box_w = int(size * 1.45) if is_swipe else size
        box_h = size
        W = box_w * scale
        H = box_h * scale

        bg_col = "#1E293B" if is_dark else "#F1F5F9"
        border_col = "#475569" if is_dark else "#CBD5E1"
        hand_fill = "#334155" if is_dark else "#FFFFFF"
        hand_line = "#93C5FD" if is_dark else "#1E3A8A"
        active_col = "#34D399" if is_dark else "#059669"
        arrow_col = "#FBBF24" if is_dark else "#D97706"
        ink_col = "#FB7185" if is_dark else "#DC2626"
        track_bg = "#0F172A" if is_dark else "#E2E8F0"

        for f_idx in range(num_frames):
            t = f_idx / float(num_frames - 1)
            img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            d = ImageDraw.Draw(img)
            d.rounded_rectangle([0, 0, W - 1, H - 1], radius=int(H * 0.20), fill=bg_col, outline=border_col, width=3)

            if is_swipe:
                if f_idx < 3:
                    p = f_idx / 2.0
                    direction = 1
                    start_x = int(W * 0.24)
                    end_x = int(W * 0.76)
                else:
                    p = (f_idx - 3) / 2.0
                    direction = -1
                    start_x = int(W * 0.76)
                    end_x = int(W * 0.24)

                curr_x = int(start_x + (end_x - start_x) * p)
                hand_y = int(H * 0.64)
                arrow_y = int(H * 0.22)

                d.line([int(W * 0.20), arrow_y, int(W * 0.80), arrow_y], fill=track_bg, width=4)
                if abs(curr_x - start_x) > 2:
                    d.line([start_x, arrow_y, curr_x, arrow_y], fill=arrow_col, width=5)
                head_x = curr_x + direction * 10
                d.polygon(
                    [(head_x + direction * 8, arrow_y), (head_x - direction * 8, arrow_y - 8), (head_x - direction * 8, arrow_y + 8)],
                    fill=arrow_col
                )

                cls._draw_hand_pose(
                    d, curr_x, hand_y, scale_f=0.92,
                    skin_fill=hand_fill, skin_outline=hand_line,
                    finger_states=(True, True, True, True, True),
                    sideways_dir=direction
                )

            else:
                cx = W // 2
                cy = int(H * 0.56)
                hold_done = (f_idx >= num_frames - 2)
                pose_line = active_col if hold_done else hand_line

                if kind == "open_palm":
                    cls._draw_hand_pose(d, cx, cy, scale_f=1.05, skin_fill=hand_fill, skin_outline=pose_line,
                                        finger_states=(True, True, True, True, True))
                elif kind == "index_draw":
                    cls._draw_hand_pose(d, cx - 8, cy, scale_f=1.05, skin_fill=hand_fill, skin_outline=pose_line,
                                        finger_states=(False, True, False, False, False))
                    ink_x0 = cx + 10
                    ink_y0 = int(H * 0.26)
                    ink_x1 = ink_x0 + int(10 + t * 28)
                    d.line([ink_x0, ink_y0, ink_x1, ink_y0 - 8], fill=ink_col, width=4)
                elif kind == "three_undo":
                    cls._draw_hand_pose(d, cx, cy, scale_f=1.05, skin_fill=hand_fill, skin_outline=pose_line,
                                        finger_states=(False, True, True, True, False))
                elif kind == "four_zoom":
                    cls._draw_hand_pose(d, cx, cy, scale_f=1.05, skin_fill=hand_fill, skin_outline=pose_line,
                                        finger_states=(False, True, True, True, True))
                elif kind == "pinky_star":
                    cls._draw_hand_pose(d, cx, cy, scale_f=1.05, skin_fill=hand_fill, skin_outline=pose_line,
                                        finger_states=(False, False, False, False, True))
                elif kind == "peace_mic":
                    cls._draw_hand_pose(d, cx, cy, scale_f=1.05, skin_fill=hand_fill, skin_outline=pose_line,
                                        finger_states=(False, True, True, False, False))
                elif kind == "thumbs_up":
                    cls._draw_hand_pose(d, cx, int(H * 0.60), scale_f=1.0, skin_fill=hand_fill, skin_outline=pose_line,
                                        finger_states=(True, False, False, False, False),
                                        sideways_dir=1)

                bar_x0, bar_y0 = 14, H - 16
                bar_x1, bar_y1 = W - 14, H - 8
                d.rounded_rectangle([bar_x0, bar_y0, bar_x1, bar_y1], radius=4, fill=track_bg)
                fill_w = int((bar_x1 - bar_x0) * ((f_idx + 1) / float(num_frames)))
                bar_col = active_col if hold_done else hand_line
                d.rounded_rectangle([bar_x0, bar_y0, bar_x0 + max(6, fill_w), bar_y1], radius=4, fill=bar_col)

            frames.append(ImageTk.PhotoImage(img.resize((box_w, box_h), Image.Resampling.LANCZOS)))

        return frames

    def _start_manual_animation_loop(self):
        self._stop_manual_animation_loop()

        def _tick():
            if (
                not getattr(self, "_manual_expanded", False)
                or getattr(self, "_manual_category", "gestures") != "gestures"
                or self.config.get("active_tab") != "settings"
            ):
                self._manual_anim_job = None
                return

            self._manual_anim_idx = (getattr(self, "_manual_anim_idx", 0) + 1) % 6
            for kind, lbl_widget in getattr(self, "_manual_anim_labels", {}).items():
                frames = getattr(self, "_manual_anim_frames", {}).get(kind)
                if frames and lbl_widget.winfo_exists():
                    lbl_widget.configure(image=frames[self._manual_anim_idx])

            self._manual_anim_job = self.root.after(160, _tick)

        self._manual_anim_job = self.root.after(160, _tick)

    def _stop_manual_animation_loop(self):
        job = getattr(self, "_manual_anim_job", None)
        if job is not None:
            try:
                self.root.after_cancel(job)
            except Exception:
                pass
            self._manual_anim_job = None

    def _on_lighting_slider_change(self, val):
        float_val = float(val)
        if hasattr(self, "light_val_lbl"):
            self.light_val_lbl.configure(text=f"{int(round(float_val * 100))}%")
        self.config["lighting_sensitivity"] = round(float_val, 2)
        self.ipc_config.save(self.config)

    def _on_confidence_slider_change(self, val):
        float_val = float(val)
        if hasattr(self, "conf_val_lbl"):
            self.conf_val_lbl.configure(text=f"{float_val:.2f}")
        self.config["min_detection_confidence"] = round(float_val, 2)
        self.ipc_config.save(self.config)

    def _on_hold_duration_change(self, cfg_key, val_lbl_attr, val):
        clean_val = IPCConfigManager.sanitize_hold_duration(cfg_key, val)
        val_lbl = getattr(self, val_lbl_attr, None)
        if val_lbl is not None and val_lbl.winfo_exists():
            val_lbl.configure(text=f"{clean_val:.2f}s")
        self.config[cfg_key] = clean_val
        self.ipc_config.save(self.config)
        if hasattr(self, "_apply_hold_durations_from_config"):
            self._apply_hold_durations_from_config()

    def _build_vertical_settings_view(self):
        self._stop_manual_animation_loop()

        is_dark = (self.config.get("theme", "light") == "dark")
        row_surface = "#162032" if is_dark else "#F8FAFC"
        row_text_fg = "#E2E8F0" if is_dark else "#1E293B"
        row_sub_fg = "#94A3B8" if is_dark else "#475569"
        chip_bg = "#26354F" if is_dark else "#EEF2FF"
        chip_fg = "#93C5FD" if is_dark else "#3730A3"
        effect_bg = "#132A24" if is_dark else "#ECFDF5"
        effect_fg = "#6EE7B7" if is_dark else "#047857"

        if not hasattr(self, "_manual_expanded"):
            self._manual_expanded = False
        if not hasattr(self, "_manual_category"):
            self._manual_category = "gestures"

        self._manual_anim_frames = {
            kind: self._build_animated_gesture_frames(kind, is_dark=is_dark, size=48)
            for kind, _, _, _, _ in self.GESTURE_MANUAL_ITEMS
        }
        self._manual_anim_labels = {}
        self._manual_anim_idx = 0

        outer_canvas = tk.Canvas(self.settings_view, bg=self.BG_MAIN, highlightthickness=0, bd=0)
        v_scroll = tk.Scrollbar(self.settings_view, orient="vertical", command=outer_canvas.yview)
        outer_canvas.configure(yscrollcommand=v_scroll.set)

        v_scroll.pack(side="right", fill="y")
        outer_canvas.pack(side="left", fill="both", expand=True)

        wrapper = tk.Frame(outer_canvas, bg=self.BG_MAIN)
        win_id = outer_canvas.create_window((0, 0), window=wrapper, anchor="nw")

        def _sync_scroll_region(event=None):
            if outer_canvas.winfo_exists():
                outer_canvas.configure(scrollregion=outer_canvas.bbox("all"))
                outer_canvas.itemconfigure(win_id, width=max(outer_canvas.winfo_width(), 600))

        wrapper.bind("<Configure>", _sync_scroll_region)
        outer_canvas.bind("<Configure>", _sync_scroll_region)

        def _on_mousewheel(event):
            if not outer_canvas.winfo_exists() or self.config.get("active_tab") != "settings":
                return
            if getattr(event, "num", None) == 4:
                outer_canvas.yview_scroll(-3, "units")
            elif getattr(event, "num", None) == 5:
                outer_canvas.yview_scroll(3, "units")
            elif getattr(event, "delta", 0):
                steps = int(-event.delta / 120)
                if steps == 0:
                    steps = -1 if event.delta > 0 else 1
                outer_canvas.yview_scroll(steps * 2, "units")

        outer_canvas.bind_all("<MouseWheel>", _on_mousewheel, add="+")
        outer_canvas.bind_all("<Button-4>", _on_mousewheel, add="+")
        outer_canvas.bind_all("<Button-5>", _on_mousewheel, add="+")

        padded = tk.Frame(wrapper, bg=self.BG_MAIN)
        padded.pack(fill="both", expand=True, padx=56, pady=8)

        header_row = tk.Frame(padded, bg=self.BG_MAIN)
        header_row.pack(fill="x", pady=(0, 8))

        title_col = tk.Frame(header_row, bg=self.BG_MAIN)
        title_col.pack(side="left", anchor="w")

        tk.Label(
            title_col, text="⚙  CAMERA-FIRST HARDWARE REPLACEMENT & MULTIMODAL SUITE", font=("Segoe UI", 8, "bold"),
            fg=self.BLUE_PRIMARY, bg=self.BG_MAIN
        ).pack(anchor="w")

        tk.Label(
            title_col, text="Settings & Gesture Key Mappings", font=("Segoe UI", 18, "bold"),
            fg=self.SLATE_900, bg=self.BG_MAIN
        ).pack(anchor="w")

        right_actions = tk.Frame(header_row, bg=self.BG_MAIN)
        right_actions.pack(side="right", anchor="s")

        reset_btn = tk.Label(
            right_actions, text="↺ Reset Defaults", font=("Segoe UI", 9, "bold"),
            fg="#FFFFFF", bg=self.BLUE_PRIMARY, padx=14, pady=6, cursor="hand2"
        )
        reset_btn.pack(side="right", padx=(8, 0))
        reset_btn.bind("<Button-1>", lambda e: self.reset_default_mappings())

        export_btn = tk.Label(
            right_actions, text="↓ Export JSON", font=("Segoe UI", 8, "bold"),
            fg=self.SLATE_700, bg=self.BG_CARD, highlightthickness=1, highlightbackground=self.BORDER_LIGHT,
            padx=12, pady=6, cursor="hand2"
        )
        export_btn.pack(side="right")
        export_btn.bind("<Button-1>", lambda e: self.export_json_dialog())

        video_card = tk.Frame(
            padded, bg=self.BG_CARD, highlightthickness=1, highlightbackground=self.BORDER_LIGHT,
            padx=22, pady=8
        )
        video_card.pack(fill="x", pady=(0, 10))

        vc_head = tk.Frame(video_card, bg=self.BG_CARD)
        vc_head.pack(fill="x", pady=(0, 4))
        tk.Label(
            vc_head, text="VISION ENGINE, ZOOM LOCK & SPOTLIGHT CONTROLS",
            font=("Segoe UI", 9, "bold"), fg=self.BLUE_PRIMARY, bg=self.BG_CARD
        ).pack(side="left")

        self.live_lat_badge = tk.Label(
            vc_head, text="Pipeline Latency: -- ms", font=("Segoe UI", 8, "bold"),
            fg=self.GREEN_TEXT, bg=self.GREEN_BG, padx=8, pady=2
        )
        self.live_lat_badge.pack(side="right")

        v_row0 = tk.Frame(video_card, bg=self.BG_CARD)
        v_row0.pack(fill="x", pady=2)
        tk.Label(
            v_row0, text="Webcam Sensor Capture (Hardware Power)",
            font=("Segoe UI", 9, "bold"), fg=self.SLATE_900, bg=self.BG_CARD
        ).pack(side="left")
        self._create_info_badge(
            v_row0,
            "Webcam Sensor Capture",
            "Physically turns your laptop webcam ON or OFF."
        )
        self.settings_cam_toggle = tk.Label(
            v_row0,
            image=self.assets["toggle_on"] if self.config.get("camera_enabled", True) else self.assets["toggle_off"],
            bg=self.BG_CARD, cursor="hand2"
        )
        self.settings_cam_toggle.pack(side="right")
        self.settings_cam_toggle.bind("<Button-1>", lambda e: self.toggle_camera())

        v_row_comp = tk.Frame(video_card, bg=self.BG_CARD)
        v_row_comp.pack(fill="x", pady=4)
        comp_left = tk.Frame(v_row_comp, bg=self.BG_CARD)
        comp_left.pack(side="left", fill="x", expand=True)
        tk.Label(
            comp_left, text="Hand Tracking Mode",
            font=("Segoe UI", 9, "bold"), fg=self.SLATE_900, bg=self.BG_CARD
        ).pack(side="left")
        self._create_info_badge(
            comp_left,
            "Hand Tracking Mode",
            "Fast is lighter and quicker on most laptops; High Accuracy helps when standing farther back or at an angle."
        )

        mp_btn_box = tk.Frame(v_row_comp, bg=self.BG_CARD)
        mp_btn_box.pack(side="right")
        curr_comp = int(self.config.get("model_complexity", 0))

        self.btn_comp_lite = tk.Label(
            mp_btn_box, text="Fast (Light)", font=("Segoe UI", 8, "bold"),
            bg=self.BLUE_PRIMARY if curr_comp == 0 else self.PILL_BG,
            fg="#FFFFFF" if curr_comp == 0 else self.SLATE_700,
            padx=14, pady=3, cursor="hand2"
        )
        self.btn_comp_lite.pack(side="left", padx=(0, 6))
        self.btn_comp_lite.bind("<Button-1>", lambda e: self._set_model_complexity(0))

        self.btn_comp_full = tk.Label(
            mp_btn_box, text="High Accuracy (Distant)", font=("Segoe UI", 8, "bold"),
            bg=self.BLUE_PRIMARY if curr_comp == 1 else self.PILL_BG,
            fg="#FFFFFF" if curr_comp == 1 else self.SLATE_700,
            padx=14, pady=3, cursor="hand2"
        )
        self.btn_comp_full.pack(side="left")
        self.btn_comp_full.bind("<Button-1>", lambda e: self._set_model_complexity(1))

        hold_head = tk.Frame(video_card, bg=self.BG_CARD)
        hold_head.pack(fill="x", pady=(10, 4))
        hold_title_left = tk.Frame(hold_head, bg=self.BG_CARD)
        hold_title_left.pack(side="left", fill="x", expand=True)
        tk.Label(
            hold_title_left, text="CUSTOM GESTURE HOLD DURATIONS",
            font=("Segoe UI", 9, "bold"), fg=self.BLUE_PRIMARY, bg=self.BG_CARD
        ).pack(side="left")
        self._create_info_badge(
            hold_title_left,
            "Custom Gesture Hold Durations",
            "Sets how long you must hold a gesture pose before it triggers. Lower values trigger faster; higher values help prevent accidental triggers."
        )

        reset_holds_btn = tk.Label(
            hold_head, text="↺ Reset Hold Durations", font=("Segoe UI", 8, "bold"),
            fg=self.SLATE_700, bg=self.PILL_BG, highlightthickness=1, highlightbackground=self.BORDER_LIGHT,
            padx=10, pady=2, cursor="hand2"
        )
        reset_holds_btn.pack(side="right")
        reset_holds_btn.bind("<Button-1>", lambda e: self.reset_default_hold_durations())

        self._hold_sliders = {}
        self._hold_val_labels = {}
        for cfg_key, h_label, min_v, max_v, step_v, def_v in self.HOLD_DURATION_CONTROLS:
            cur_v = IPCConfigManager.sanitize_hold_duration(cfg_key, self.config.get(cfg_key, def_v))
            val_attr = f"_hold_lbl_{cfg_key}"

            h_row = tk.Frame(video_card, bg=self.BG_CARD)
            h_row.pack(fill="x", pady=(2, 0))
            tk.Label(
                h_row, text=h_label, font=("Segoe UI", 8, "bold"),
                fg=self.SLATE_900, bg=self.BG_CARD
            ).pack(side="left")

            v_lbl = tk.Label(
                h_row, text=f"{cur_v:.2f}s", font=("Segoe UI", 8, "bold"),
                fg=self.BLUE_PRIMARY, bg=self.BG_CARD
            )
            v_lbl.pack(side="right")
            setattr(self, val_attr, v_lbl)
            self._hold_val_labels[cfg_key] = v_lbl

            h_slider = tk.Scale(
                video_card, from_=min_v, to=max_v, resolution=step_v, orient="horizontal",
                showvalue=False, bg=self.BG_CARD, highlightthickness=0,
                troughcolor=self.PILL_BG, fg=self.BLUE_PRIMARY,
                command=lambda v, k=cfg_key, va=val_attr: self._on_hold_duration_change(k, va, v)
            )
            h_slider.set(cur_v)
            h_slider.pack(fill="x", pady=(0, 4))
            self._hold_sliders[cfg_key] = h_slider

        tk.Label(
            video_card, text="ENVIRONMENT & DETECTION CALIBRATION",
            font=("Segoe UI", 9, "bold"), fg=self.BLUE_PRIMARY, bg=self.BG_CARD
        ).pack(anchor="w", pady=(10, 6))

        self.light_row = tk.Frame(video_card, bg=self.BG_CARD)
        self.light_row.pack(fill="x", pady=2)
        tk.Label(self.light_row, text="Lighting Sensitivity (Brightness Boost)", font=("Segoe UI", 9, "bold"), fg=self.SLATE_900, bg=self.BG_CARD).pack(side="left")

        self.light_val_lbl = tk.Label(self.light_row, text=f"{int(self.config.get('lighting_sensitivity', 0.5)*100)}%", font=("Segoe UI", 9, "bold"), fg=self.BLUE_PRIMARY, bg=self.BG_CARD)
        self.light_val_lbl.pack(side="right")

        self.light_slider = tk.Scale(
            video_card, from_=0.0, to=1.0, resolution=0.05, orient="horizontal",
            showvalue=False, bg=self.BG_CARD, highlightthickness=0,
            troughcolor=self.PILL_BG, fg=self.BLUE_PRIMARY,
            command=self._on_lighting_slider_change
        )
        self.light_slider.set(float(self.config.get("lighting_sensitivity", 0.50)))
        self.light_slider.pack(fill="x", pady=(0, 8))

        self.conf_row = tk.Frame(video_card, bg=self.BG_CARD)
        self.conf_row.pack(fill="x", pady=2)
        tk.Label(self.conf_row, text="Minimum Detection Confidence", font=("Segoe UI", 9, "bold"), fg=self.SLATE_900, bg=self.BG_CARD).pack(side="left")

        self.conf_val_lbl = tk.Label(self.conf_row, text=f"{self.config.get('min_detection_confidence', 0.65):.2f}", font=("Segoe UI", 9, "bold"), fg=self.BLUE_PRIMARY, bg=self.BG_CARD)
        self.conf_val_lbl.pack(side="right")

        self.conf_slider = tk.Scale(
            video_card, from_=0.40, to=0.95, resolution=0.05, orient="horizontal",
            showvalue=False, bg=self.BG_CARD, highlightthickness=0,
            troughcolor=self.PILL_BG, fg=self.BLUE_PRIMARY,
            command=self._on_confidence_slider_change
        )
        self.conf_slider.set(float(self.config.get("min_detection_confidence", 0.65)))
        self.conf_slider.pack(fill="x", pady=(0, 8))

        v_row_auto = tk.Frame(video_card, bg=self.BG_CARD)
        v_row_auto.pack(fill="x", pady=2)
        tk.Label(v_row_auto, text="Enable Auto-Lighting Adaptive Exposure", font=("Segoe UI", 9, "bold"), fg=self.SLATE_900, bg=self.BG_CARD).pack(side="left")
        self.auto_light_toggle = tk.Label(
            v_row_auto,
            image=self.assets["toggle_on"] if self.config.get("enable_auto_lighting_optional", False) else self.assets["toggle_off"],
            bg=self.BG_CARD, cursor="hand2"
        )
        self.auto_light_toggle.pack(side="right")
        self.auto_light_toggle.bind("<Button-1>", lambda e: self._toggle_boolean_setting("enable_auto_lighting_optional", self.auto_light_toggle))

        v_row_clahe = tk.Frame(video_card, bg=self.BG_CARD)
        v_row_clahe.pack(fill="x", pady=2)
        tk.Label(v_row_clahe, text="Low-Light Contrast Boost (CLAHE)", font=("Segoe UI", 9, "bold"), fg=self.SLATE_900, bg=self.BG_CARD).pack(side="left")
        self.clahe_toggle = tk.Label(
            v_row_clahe,
            image=self.assets["toggle_on"] if self.config.get("low_light_clahe", False) else self.assets["toggle_off"],
            bg=self.BG_CARD, cursor="hand2"
        )
        self.clahe_toggle.pack(side="right")
        self.clahe_toggle.bind("<Button-1>", lambda e: self._toggle_boolean_setting("low_light_clahe", self.clahe_toggle))

        v_row_tremor = tk.Frame(video_card, bg=self.BG_CARD)
        v_row_tremor.pack(fill="x", pady=2)
        tk.Label(v_row_tremor, text="♿ Accessibility: Tremor Stabilization", font=("Segoe UI", 9, "bold"), fg=self.SLATE_900, bg=self.BG_CARD).pack(side="left")
        self.tremor_toggle = tk.Label(
            v_row_tremor,
            image=self.assets["toggle_on"] if self.config.get("accessibility_tremor_filter", False) else self.assets["toggle_off"],
            bg=self.BG_CARD, cursor="hand2"
        )
        self.tremor_toggle.pack(side="right")
        self.tremor_toggle.bind("<Button-1>", lambda e: self._toggle_boolean_setting("accessibility_tremor_filter", self.tremor_toggle))

        v_row_roi = tk.Frame(video_card, bg=self.BG_CARD)
        v_row_roi.pack(fill="x", pady=2)
        tk.Label(v_row_roi, text="Presenter Region of Interest (ROI) Focus Zone", font=("Segoe UI", 9, "bold"), fg=self.SLATE_900, bg=self.BG_CARD).pack(side="left")

        self.roi_toggle = tk.Label(
            v_row_roi,
            image=self.assets["toggle_on"] if self.config.get("enable_roi_optional", False) else self.assets["toggle_off"],
            bg=self.BG_CARD, cursor="hand2"
        )
        self.roi_toggle.pack(side="right")
        self.roi_toggle.bind("<Button-1>", lambda e: self._toggle_boolean_setting("enable_roi_optional", self.roi_toggle))

        reset_roi_btn = tk.Label(
            v_row_roi, text="↺ Reset ROI Box", font=("Segoe UI", 8, "bold"),
            fg=self.SLATE_700, bg=self.PILL_BG, highlightthickness=1, highlightbackground=self.BORDER_LIGHT,
            padx=10, pady=2, cursor="hand2"
        )
        reset_roi_btn.pack(side="right", padx=(0, 12))
        reset_roi_btn.bind("<Button-1>", lambda e: self.reset_roi_bounds())

        col_header = tk.Frame(padded, bg=self.BG_MAIN)
        col_header.pack(fill="x", padx=12, pady=(2, 4))
        tk.Label(col_header, text="GESTURE KEYBINDINGS & ACTIVE STATES", font=("Segoe UI", 8, "bold"), fg=self.SLATE_400, bg=self.BG_MAIN).pack(side="left")
        tk.Label(col_header, text="STATE", font=("Segoe UI", 8, "bold"), fg=self.SLATE_400, bg=self.BG_MAIN).pack(side="right", padx=(0, 8))
        tk.Label(col_header, text="EMULATED SHORTCUT", font=("Segoe UI", 8, "bold"), fg=self.SLATE_400, bg=self.BG_MAIN).pack(side="right", padx=(0, 110))

        self.rows_container = tk.Frame(padded, bg=self.BG_MAIN)
        self.rows_container.pack(fill="x")

        self.row_widgets = {}
        ordered_gestures = ["Right Swipe", "Left Swipe", "Open Palm", "Pinch In / Out", "Index Finger Point"]

        for gesture in ordered_gestures:
            row_card = tk.Frame(
                self.rows_container, bg=self.BG_CARD, highlightthickness=1, highlightbackground=self.BORDER_LIGHT,
                padx=16, pady=6
            )
            row_card.pack(fill="x", pady=(0, 6))

            tk.Label(row_card, image=self.assets["icons"][gesture], bg=self.BG_CARD).pack(side="left", padx=(0, 14))

            title_sub_col = tk.Frame(row_card, bg=self.BG_CARD)
            title_sub_col.pack(side="left")
            tk.Label(title_sub_col, text=gesture, font=("Segoe UI", 10, "bold"), fg=self.SLATE_900, bg=self.BG_CARD).pack(anchor="w")

            _, default_pill, _ = self.DESCRIPTIONS.get(gesture, ("Action", "Key", "Key"))
            mapped_val = self.config.get("gesture_mappings", {}).get(gesture, default_pill)
            dyn_desc = self._get_dynamic_row_description(gesture, mapped_val)
            desc_lbl = tk.Label(title_sub_col, text=dyn_desc, font=("Segoe UI", 8), fg=self.SLATE_500, bg=self.BG_CARD)
            desc_lbl.pack(anchor="w")

            is_enabled = self.config.get("gesture_states", {}).get(gesture, True)
            toggle_lbl = tk.Label(
                row_card,
                image=self.assets["toggle_on"] if is_enabled else self.assets["toggle_off"],
                bg=self.BG_CARD, cursor="hand2"
            )
            toggle_lbl.pack(side="right", padx=(12, 0))
            toggle_lbl.bind("<Button-1>", lambda e, g=gesture: self.toggle_gesture_row(g))

            rebind_btn = tk.Label(
                row_card, text="REBIND", font=("Segoe UI", 8, "bold"),
                fg=self.SLATE_700, bg=self.BG_CARD, highlightthickness=1, highlightbackground=self.BORDER_LIGHT,
                padx=10, pady=4, cursor="hand2"
            )
            rebind_btn.pack(side="right", padx=(14, 4))
            rebind_btn.bind("<Button-1>", lambda e, g=gesture: self.start_rebind(g))

            display_pill = self._format_keycode_badge(gesture, mapped_val)
            key_badge = tk.Label(
                row_card, text=display_pill, font=("Segoe UI", 9, "bold"),
                fg=self.BLUE_PRIMARY, bg=self.BLUE_LIGHT_BG, padx=12, pady=4
            )
            key_badge.pack(side="right")

            self.row_widgets[gesture] = {
                "badge": key_badge,
                "rebind": rebind_btn,
                "toggle": toggle_lbl,
                "desc": desc_lbl
            }

        manual_card = tk.Frame(
            padded, bg=self.BG_CARD, highlightthickness=1, highlightbackground=self.BORDER_LIGHT,
            padx=20, pady=12
        )
        manual_card.pack(fill="x", pady=(10, 18))

        manual_header = tk.Frame(manual_card, bg=self.BG_CARD, cursor="hand2")
        manual_header.pack(fill="x")

        arrow_char = "▾" if self._manual_expanded else "▸"
        manual_toggle_lbl = tk.Label(
            manual_header,
            text=f"{arrow_char}  User Manual — Gestures, Voice & Live Screen Guide",
            font=("Segoe UI", 10, "bold"),
            fg=self.BLUE_PRIMARY,
            bg=self.BG_CARD,
            cursor="hand2"
        )
        manual_toggle_lbl.pack(side="left")

        hint_lbl = tk.Label(
            manual_header,
            text="Click to collapse" if self._manual_expanded else "Click to expand",
            font=("Segoe UI", 8, "bold"),
            fg=self.SLATE_500,
            bg=self.PILL_BG,
            padx=8,
            pady=2,
            cursor="hand2"
        )
        hint_lbl.pack(side="right")

        manual_body = tk.Frame(manual_card, bg=self.BG_CARD)
        if self._manual_expanded:
            manual_body.pack(fill="x", pady=(10, 0))

        cat_tabs = tk.Frame(manual_body, bg=self.BG_CARD)
        cat_tabs.pack(fill="x", pady=(0, 8))

        gesture_list_frame = tk.Frame(manual_body, bg=self.BG_CARD)
        voice_list_frame = tk.Frame(manual_body, bg=self.BG_CARD)
        screen_guide_frame = tk.Frame(manual_body, bg=self.BG_CARD)

        btn_gestures = tk.Label(
            cat_tabs, text="✋ Gesture Commands", font=("Segoe UI", 9, "bold"),
            padx=12, pady=4, cursor="hand2"
        )
        btn_gestures.pack(side="left", padx=(0, 6))

        btn_voice = tk.Label(
            cat_tabs, text="🎙️ Voice Commands", font=("Segoe UI", 9, "bold"),
            padx=12, pady=4, cursor="hand2"
        )
        btn_voice.pack(side="left", padx=(0, 6))

        btn_screen = tk.Label(
            cat_tabs, text="🖥️ Live Screen & Popups", font=("Segoe UI", 9, "bold"),
            padx=12, pady=4, cursor="hand2"
        )
        btn_screen.pack(side="left")

        def _sync_animation_state():
            if self._manual_expanded and self._manual_category == "gestures":
                self._start_manual_animation_loop()
            else:
                self._stop_manual_animation_loop()

        def _toggle_manual_dropdown(event=None):
            self._manual_expanded = not self._manual_expanded
            if self._manual_expanded:
                manual_toggle_lbl.configure(text="▾  User Manual — Gestures, Voice & Live Screen Guide")
                hint_lbl.configure(text="Click to collapse")
                manual_body.pack(fill="x", pady=(10, 0))
            else:
                manual_toggle_lbl.configure(text="▸  User Manual — Gestures, Voice & Live Screen Guide")
                hint_lbl.configure(text="Click to expand")
                manual_body.pack_forget()
            _sync_animation_state()
            self.root.after_idle(_sync_scroll_region)

        manual_header.bind("<Button-1>", _toggle_manual_dropdown)
        manual_toggle_lbl.bind("<Button-1>", _toggle_manual_dropdown)
        hint_lbl.bind("<Button-1>", _toggle_manual_dropdown)

        def _select_manual_category(cat_name):
            self._manual_category = cat_name
            for b_w, c_k in [(btn_gestures, "gestures"), (btn_voice, "voice"), (btn_screen, "screen")]:
                if c_k == cat_name:
                    b_w.configure(bg=self.BLUE_PRIMARY, fg="#FFFFFF")
                else:
                    b_w.configure(bg=self.PILL_BG, fg=self.SLATE_700)

            gesture_list_frame.pack_forget()
            voice_list_frame.pack_forget()
            screen_guide_frame.pack_forget()

            if cat_name == "voice":
                voice_list_frame.pack(fill="x")
            elif cat_name == "screen":
                screen_guide_frame.pack(fill="x")
            else:
                gesture_list_frame.pack(fill="x")

            _sync_animation_state()
            self.root.after_idle(_sync_scroll_region)

        btn_gestures.bind("<Button-1>", lambda e: _select_manual_category("gestures"))
        btn_voice.bind("<Button-1>", lambda e: _select_manual_category("voice"))
        btn_screen.bind("<Button-1>", lambda e: _select_manual_category("screen"))

        for kind, g_title, timing_txt, g_desc, effect_txt in self.GESTURE_MANUAL_ITEMS:
            g_row = tk.Frame(
                gesture_list_frame, bg=row_surface,
                highlightthickness=1, highlightbackground=self.BORDER_LIGHT,
                padx=12, pady=7
            )
            g_row.pack(fill="x", pady=3)

            anim_lbl = tk.Label(g_row, image=self._manual_anim_frames[kind][0], bg=row_surface)
            anim_lbl.pack(side="left", padx=(0, 12))
            self._manual_anim_labels[kind] = anim_lbl

            txt_box = tk.Frame(g_row, bg=row_surface)
            txt_box.pack(side="left", fill="x", expand=True)

            top_line = tk.Frame(txt_box, bg=row_surface)
            top_line.pack(anchor="w")
            tk.Label(top_line, text=g_title, font=("Segoe UI", 9, "bold"), fg=row_text_fg, bg=row_surface).pack(side="left", padx=(0, 8))
            tk.Label(top_line, text=timing_txt, font=("Segoe UI", 8, "bold"), fg=chip_fg, bg=chip_bg, padx=6, pady=1).pack(side="left")

            tk.Label(txt_box, text=g_desc, font=("Segoe UI", 9), fg=row_sub_fg, bg=row_surface, anchor="w", justify="left", wraplength=560).pack(anchor="w", pady=(2, 0))

            tk.Label(
                g_row, text=effect_txt, font=("Segoe UI", 8, "bold"),
                fg=effect_fg, bg=effect_bg, padx=8, pady=3
            ).pack(side="right")

        for phrase_txt, v_desc, effect_txt in self.VOICE_MANUAL_ITEMS:
            v_row = tk.Frame(
                voice_list_frame, bg=row_surface,
                highlightthickness=1, highlightbackground=self.BORDER_LIGHT,
                padx=12, pady=7
            )
            v_row.pack(fill="x", pady=3)
            tk.Label(
                v_row, text=phrase_txt, font=("Segoe UI", 9, "bold"),
                fg=chip_fg, bg=chip_bg, padx=9, pady=3
            ).pack(side="left", padx=(0, 12))
            tk.Label(
                v_row, text=v_desc, font=("Segoe UI", 9),
                fg=row_sub_fg, bg=row_surface, anchor="w", justify="left", wraplength=480
            ).pack(side="left", fill="x", expand=True)
            tk.Label(
                v_row, text=effect_txt, font=("Segoe UI", 8, "bold"),
                fg=effect_fg, bg=effect_bg, padx=8, pady=3
            ).pack(side="right")

        # 1. Live Presentation Screen (LightLiveP.png / DarkLiveP.png) + 1-20 guide
        tk.Label(
            screen_guide_frame,
            text="1. Live Presentation Screen & Controls (Numbers 1–20 map to every element):",
            font=("Segoe UI", 9, "bold"),
            fg=row_text_fg,
            bg=self.BG_CARD,
            anchor="w"
        ).pack(fill="x", pady=(2, 4))

        self._live_screen_photo = self._render_live_screen_overview(is_dark=is_dark, width=1100, height=460)
        tk.Label(screen_guide_frame, image=self._live_screen_photo, bg=self.BG_CARD).pack(anchor="w", pady=(0, 8))

        for num_str, b_name, b_desc in self.LIVE_SCREEN_ALL_REFERENCE:
            ref_row = tk.Frame(
                screen_guide_frame, bg=row_surface,
                highlightthickness=1, highlightbackground=self.BORDER_LIGHT,
                padx=10, pady=4
            )
            ref_row.pack(fill="x", pady=2)
            tk.Label(
                ref_row, text=f" {num_str} ", font=("Segoe UI", 8, "bold"),
                fg="#FFFFFF", bg=self.BLUE_PRIMARY, padx=5, pady=1
            ).pack(side="left", padx=(0, 8))
            tk.Label(
                ref_row, text=f"{b_name}:", font=("Segoe UI", 9, "bold"),
                fg=row_text_fg, bg=row_surface, width=28, anchor="w"
            ).pack(side="left")
            tk.Label(
                ref_row, text=b_desc, font=("Segoe UI", 9),
                fg=row_sub_fg, bg=row_surface, anchor="w", justify="left", wraplength=620
            ).pack(side="left", fill="x", expand=True)

        # 2. Standalone / paired popup diagrams, each immediately followed by its guide (A -> B & C -> D -> E)
        self._popup_guide_photos = []
        for pop_code, pop_title, badge_col, diagram_key, img_w, img_h, bullets_list in self.POPUP_GUIDE_SECTIONS:
            p_card = tk.Frame(
                screen_guide_frame, bg=row_surface,
                highlightthickness=1, highlightbackground=self.BORDER_LIGHT,
                padx=12, pady=10
            )
            p_card.pack(fill="x", pady=(10, 4))

            p_head = tk.Frame(p_card, bg=row_surface)
            p_head.pack(fill="x", pady=(0, 6))
            tk.Label(
                p_head, text=f" {pop_code} ", font=("Segoe UI", 8, "bold"),
                fg="#FFFFFF", bg=badge_col,
                padx=5, pady=1
            ).pack(side="left", padx=(0, 8))
            tk.Label(
                p_head, text=pop_title, font=("Segoe UI", 9, "bold"),
                fg=row_text_fg, bg=row_surface, anchor="w"
            ).pack(side="left")

            sec_photo = self._render_single_guide_image(diagram_key, is_dark=is_dark, width=img_w, height=img_h)
            self._popup_guide_photos.append(sec_photo)
            tk.Label(p_card, image=sec_photo, bg=row_surface).pack(anchor="w", pady=(0, 8))

            for b_code, b_title, b_line in bullets_list:
                bullet_row = tk.Frame(p_card, bg=row_surface)
                bullet_row.pack(fill="x", padx=(12, 0), pady=1)
                tk.Label(
                    bullet_row, text=f"[{b_code}]", font=("Segoe UI", 8, "bold"),
                    fg=self.BLUE_PRIMARY, bg=row_surface, width=4, anchor="w"
                ).pack(side="left")
                tk.Label(
                    bullet_row, text=f"{b_title}: {b_line}", font=("Segoe UI", 8),
                    fg=row_sub_fg, bg=row_surface, anchor="w", justify="left", wraplength=760
                ).pack(side="left", fill="x", expand=True)

        _select_manual_category(self._manual_category)
        _sync_animation_state()

    @classmethod
    def _get_dynamic_action_summary(cls, gesture_name, mapped_val):
        low = str(mapped_val).lower()
        if "right" in low:
            return "Next Slide (Right Arrow)"
        elif "left" in low:
            return "Previous Slide (Left Arrow)"
        elif "engine" in low or "toggle" in low or "pause" in low:
            return "Pause / Resume Engine"
        elif "draw" in low:
            return "Air-Draw Screen Annotation"
        elif "ctrl" in low:
            return "Zoom Slide"
        elif "key l" in low or low == "l":
            return "Laser Pointer / Air-Draw (Key L)"
        elif "key " in low:
            ch = low.replace("key ", "").strip().upper()
            return f"Custom Shortcut (Key {ch})"
        return f"Custom Shortcut ({mapped_val})"

    @classmethod
    def _get_dynamic_row_description(cls, gesture_name, mapped_val):
        if gesture_name == "Open Palm":
            return "Pause Engine & Wipe+Save Ink — Hold Open Palm to toggle recognition"
        if gesture_name == "Pinch In / Out":
            return "Zoom Slide — Unlock first (4-finger hold / button / 'Unlock zoom'), then Pinch or say 'Zoom 200'"

        low = str(mapped_val).lower()
        if gesture_name in ("Right Swipe", "Left Swipe"):
            if "right" in low:
                return "Next Slide — Fires Right Arrow once per swipe (auto-scaled for 5m-10m+ range)"
            elif "left" in low:
                return "Previous Slide — Fires Left Arrow once per swipe (auto-scaled for 5m-10m+ range)"
            else:
                return f"Custom Action ({mapped_val}) — Fires once per swipe (return hand to center to re-arm)"

        if "draw" in low or "key l" in low or low == "l":
            return "Air-Draw & Laser — Hold pointer finger to arm drawing; fold/hide finger to stop"
        elif "right" in low:
            return "Next Slide — Triggers Right Arrow shortcut"
        elif "left" in low:
            return "Previous Slide — Triggers Left Arrow shortcut"
        return f"Air-Draw + Custom Shortcut — Draws on screen & emulates '{mapped_val}'"

    def _draw_roi_overlay(self, img, card_w, card_h, inside_roi=True):
        roi_bounds = self.config.get("roi_bounds", [0.16, 0.10, 0.84, 0.90])
        x0 = int(roi_bounds[0] * card_w)
        y0 = int(roi_bounds[1] * card_h)
        x1 = int(roi_bounds[2] * card_w)
        y1 = int(roi_bounds[3] * card_h)

        is_dragging = (self.roi_drag_mode is not None)
        color = (255, 200, 0) if is_dragging else ((236, 109, 19) if inside_roi else (0, 165, 255))
        cv2.rectangle(img, (x0, y0), (x1, y1), color, 2 if is_dragging else 1, cv2.LINE_AA)

        clen = 22
        thick = 3
        handle_r = 5
        for cx, cy, dx, dy in [
            (x0, y0, clen, clen),
            (x1, y0, -clen, clen),
            (x0, y1, clen, -clen),
            (x1, y1, -clen, -clen)
        ]:
            cv2.line(img, (cx, cy), (cx + dx, cy), color, thick, cv2.LINE_AA)
            cv2.line(img, (cx, cy), (cx, cy + dy), color, thick, cv2.LINE_AA)
            cv2.rectangle(img, (cx - handle_r, cy - handle_r), (cx + handle_r, cy + handle_r), (255, 255, 255), -1)
            cv2.rectangle(img, (cx - handle_r, cy - handle_r), (cx + handle_r, cy + handle_r), color, 2)

        tag = "ACTIVE ROI ZONE" if inside_roi else "ROI LOCKED: IGNORING BACKGROUND"
        cv2.putText(
            img, tag, (max(x0 + 6, 12), max(y0 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 2, cv2.LINE_AA
        )


# ==============================================================================
# 9. MAIN DESKTOP APPLICATION & REAL-TIME CONTROL LOOP SECTION
# ==============================================================================
class WaveDesktopApp(WaveSettingsAndManualMixin):
    BG_MAIN = "#F8FAFC"
    BG_CARD = "#FFFFFF"
    BORDER_LIGHT = "#E2E8F0"
    BLUE_PRIMARY = "#136DEC"
    BLUE_LIGHT_BG = "#E8F1FD"
    GREEN_TEXT = "#10B981"
    GREEN_BG = "#DCFCE7"
    AMBER_TEXT = "#D97706"
    AMBER_BG = "#FEF3C7"
    RED_TEXT = "#EF4444"
    RED_BG = "#FEE2E2"
    SLATE_900 = "#0F172A"
    SLATE_700 = "#334155"
    SLATE_500 = "#64748B"
    SLATE_400 = "#94A3B8"
    PILL_BG = "#F1F5F9"

    DESCRIPTIONS = {
        "Right Swipe": ("Next Slide — Fires once per swipe (auto-scaled for 5m-10m+ range)", "→ Right Arrow", "→ Right Arrow"),
        "Left Swipe": ("Previous Slide — Fires once per swipe (auto-scaled for 5m-10m+ range)", "← Left Arrow", "← Left Arrow"),
        "Open Palm": ("Pause Engine & Wipe+Save Ink — Hold Open Palm to toggle engine", "⏸ Engine Toggle", "⏸ Engine Toggle"),
        "Pinch In / Out": ("Zoom Slide — Unlock first (4-finger hold / button / 'Unlock zoom'), then Pinch or say 'Zoom 200'", "⊕ Ctrl + / -", "⊕ Ctrl + / -"),
        "Index Finger Point": ("Air-Draw Annotation — Hold pointer finger to arm drawing; fold/hide finger to stop", "✏️ Air-Draw Pen", "✏️ Air-Draw Pen")
    }

    THEMES = {
        "light": {
            "BG_MAIN": "#F8FAFC", "BG_CARD": "#FFFFFF", "BORDER": "#E2E8F0",
            "FG_PRIMARY": "#0F172A", "FG_MUTED": "#64748B", "ACCENT": "#136DEC", "PILL_BG": "#F1F5F9"
        },
        "dark": {
            "BG_MAIN": "#0B1120", "BG_CARD": "#1E293B", "BORDER": "#334155",
            "FG_PRIMARY": "#F8FAFC", "FG_MUTED": "#94A3B8", "ACCENT": "#3B82F6", "PILL_BG": "#1E293B"
        }
    }

    def __init__(self, root):
        self.root = root
        self.root.title("WAVE - Multimodal Camera-First Presentation Controller")
        self.root.geometry("1280x860")
        self.root.minsize(1150, 810)
        self.root.configure(bg=self.BG_MAIN)

        self.ipc_config = IPCConfigManager(CONFIG_FILE)
        self.personalization_engine = PersonalizationEngine()
        self.error_handler = ErrorHandler(
            root=self.root,
            callbacks={
                "retry_camera": self._retry_camera_connection,
                "open_calibration": lambda: self.switch_tab("settings"),
                "reset_settings": self.reset_default_mappings
            }
        )
        self.no_hand_since = time.time()
        self.low_conf_streak = 0
        if getattr(self.ipc_config, "had_load_error", False):
            self.root.after(600, self.error_handler.notify_config_error)
        self.config = self.ipc_config.state
        self.os_dispatcher = OSActionDispatcher()
        self.vision_engine = VisionGestureEngine(MODEL_FILE)
        self.zoom_controller = TabletPinchZoomController()
        self.zoom_controller.set_unlocked(bool(self.config.get("zoom_unlocked", False)))

        self.slide_tracker = SlideContextTracker()
        self.knowledge_base = TraceableSlideKnowledgeBase(
            session_root=SESSIONS_DIR,
            deck_title=self.slide_tracker.deck_title,
        )

        self.spotlight_overlay = SpotlightFocusOverlay(self.root, radius=210)
        self.air_canvas = AirCanvasOverlay(self.root)
        self.voice_notes = VoiceStickyNoteManager(
            self.root,
            self.slide_tracker,
            self.knowledge_base,
            self.os_dispatcher,
            on_state_change=self._sync_voice_btn_ui,
            on_focus_word=self.toggle_spotlight_on_drawn_ink,
            on_zoom_command=self._set_zoom_unlocked,
            on_zoom_percent=self._apply_voice_zoom_percent,
            on_bookmark_command=self._handle_bookmark_command,
            on_jump_to_slide=self._jump_to_specific_slide,
        )
        self.draw_x_ema = ExponentialMovingAverage(alpha=0.72, fast_alpha=1.00, velocity_threshold=0.04)
        self.draw_y_ema = ExponentialMovingAverage(alpha=0.72, fast_alpha=1.00, velocity_threshold=0.04)

        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        cam_start_on = self.config.get("camera_enabled", True)
        self.cam_stream = ThreadedCameraStream(src=0, width=640, height=480, start_enabled=cam_start_on)

        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.async_tracker = AsyncMediaPipeTracker(self.cam_stream, lambda: self.config)

        os.makedirs(str(RUNTIME_DIR / "results"), exist_ok=True)
        os.makedirs(SNAPSHOT_DIR, exist_ok=True)
        os.makedirs(SESSIONS_DIR, exist_ok=True)
        self.log_start_time = time.time()
        self.logged_seconds = set()
        self._init_60s_telemetry_log()

        self.roi_drag_mode = None
        self.roi_drag_start_xy = (0.0, 0.0)
        self.roi_orig_bounds = [0.16, 0.10, 0.84, 0.90]
        self.MIN_ROI_SPAN = 0.15
        self._spot_dragging = False

        self.last_processed_cam_id = -1
        self.frame_count = 0
        self.cached_landmarks = None
        self.cached_hand_score = 0.0
        self.cached_second_hand_ignored = False

        self.palm_hold_start = 0.0
        self.PALM_HOLD_DURATION = 1.2
        self.last_palm_toggle_time = 0.0
        self._palm_ink_anchored_this_hold = False

        self.zoom_lock_hold_start = 0.0
        self.ZOOM_LOCK_HOLD_DURATION = 0.85
        self.last_zoom_lock_toggle_time = 0.0

        self.peace_hold_start = 0.0
        self.PEACE_HOLD_DURATION = 1.0
        self.last_peace_trigger_time = 0.0

        self.thumb_hold_start = 0.0
        self.THUMB_HOLD_DURATION = 0.85
        self.last_thumb_trigger_time = 0.0

        self.undo_hold_start = 0.0
        self.UNDO_HOLD_DURATION = 0.90
        self.last_undo_trigger_time = 0.0

        self.star_hold_start = 0.0
        self.STAR_HOLD_DURATION = 0.65
        self.last_star_trigger_time = 0.0

        self.draw_arm_start = 0.0
        self.DRAW_ARM_DURATION = 0.25
        self.last_draw_time = 0.0

        self.global_cooldown_until = 0.0
        self.zoom_release_grace_until = 0.0
        self.undo_draw_cooldown_until = 0.0
        self._was_zoom_active = False

        self.last_recognized_ui_time = 0.0
        self.last_displayed_gesture = None
        self.last_loop_tick_time = time.time()
        self.cam_off_rendered = False

        self.direction_banner_text = "DIRECTION: READY"
        self.latency_ema = ExponentialMovingAverage(alpha=0.25, fast_alpha=0.50)
        self.live_conf_ema = ExponentialMovingAverage(alpha=0.35, fast_alpha=0.70)
        self.rebinding_gesture = None
        self.tooltips = []

        self.assets = {
            "logo": GraphicsFactory.create_wave_logo(34),
            "avatar": GraphicsFactory.create_avatar_icon(32),
            "toggle_on": GraphicsFactory.create_toggle_switch(42, 24, True),
            "toggle_off": GraphicsFactory.create_toggle_switch(42, 24, False),
            "icons": {
                g: GraphicsFactory.create_gesture_icon(g, 38)
                for g in ["Right Swipe", "Left Swipe", "Open Palm", "Pinch In / Out", "Index Finger Point"]
            }
        }

        self._build_navbar()
        self._build_views()
        self._apply_hold_durations_from_config()
        self._apply_accessibility_profile()
        self._bind_shortcuts()

        start_theme = self.config.get("theme", "light")
        if start_theme not in ("light", "dark"):
            start_theme = "light"
        self.apply_theme(start_theme)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.update_loop()

    def _sync_hold_duration_ui(self):
        if hasattr(self, "_hold_sliders"):
            for k, v in IPCConfigManager.DEFAULT_HOLD_DURATIONS.items():
                cur_v = IPCConfigManager.sanitize_hold_duration(k, self.config.get(k, v))
                slider = self._hold_sliders.get(k)
                if slider is not None and slider.winfo_exists():
                    slider.set(cur_v)
                lbl = getattr(self, "_hold_val_labels", {}).get(k)
                if lbl is not None and lbl.winfo_exists():
                    lbl.configure(text=f"{cur_v:.2f}s")

    def _apply_hold_durations_from_config(self):
        tremor_on = bool(self.config.get("accessibility_tremor_filter", False))
        scale = 1.40 if tremor_on else 1.0
        self.PALM_HOLD_DURATION = round(
            IPCConfigManager.sanitize_hold_duration("palm_hold_duration", self.config.get("palm_hold_duration")) * scale,
            2,
        )
        self.DRAW_ARM_DURATION = round(
            IPCConfigManager.sanitize_hold_duration("draw_arm_duration", self.config.get("draw_arm_duration")) * scale,
            2,
        )
        self.UNDO_HOLD_DURATION = round(
            IPCConfigManager.sanitize_hold_duration("undo_hold_duration", self.config.get("undo_hold_duration")) * scale,
            2,
        )
        self.ZOOM_LOCK_HOLD_DURATION = round(
            IPCConfigManager.sanitize_hold_duration("zoom_lock_hold_duration", self.config.get("zoom_lock_hold_duration")) * scale,
            2,
        )
        self.STAR_HOLD_DURATION = round(
            IPCConfigManager.sanitize_hold_duration("star_hold_duration", self.config.get("star_hold_duration")) * scale,
            2,
        )
        self.THUMB_HOLD_DURATION = round(
            IPCConfigManager.sanitize_hold_duration("thumb_hold_duration", self.config.get("thumb_hold_duration")) * scale,
            2,
        )

    def reset_default_hold_durations(self):
        for k, v in IPCConfigManager.DEFAULT_HOLD_DURATIONS.items():
            self.config[k] = float(v)
        self.ipc_config.save(self.config)
        self._apply_hold_durations_from_config()
        self._sync_hold_duration_ui()
        self._reset_all_gesture_holds()

    def _get_calibration_sample(self):
        _, frame, _, _ = self.cam_stream.read()
        return frame, float(self.cached_hand_score)

    def _retry_camera_connection(self):
        self.config["camera_enabled"] = True
        self.ipc_config.save(self.config)
        self.cam_stream.set_camera_enabled(True)
        self._sync_camera_ui(True)

    def _apply_accessibility_profile(self):
        tremor_on = bool(self.config.get("accessibility_tremor_filter", False))
        if tremor_on:
            self.draw_x_ema.alpha = 0.16
            self.draw_y_ema.alpha = 0.16
            self.live_conf_ema.alpha = 0.20
            self.PEACE_HOLD_DURATION = 1.65
        else:
            self.draw_x_ema.alpha = 0.45
            self.draw_y_ema.alpha = 0.45
            self.live_conf_ema.alpha = 0.40
            self.PEACE_HOLD_DURATION = 1.00
        self._apply_hold_durations_from_config()

    def _on_calibration_changed(self):
        self.config = self.ipc_config.state
        if hasattr(self, "clahe_toggle"):
            self.clahe_toggle.configure(
                image=self.assets["toggle_on"] if self.config.get("low_light_clahe", False) else self.assets["toggle_off"]
            )
        if hasattr(self, "roi_toggle"):
            self.roi_toggle.configure(
                image=self.assets["toggle_on"] if self.config.get("enable_roi_optional", False) else self.assets["toggle_off"]
            )
        self._apply_accessibility_profile()

    def toggle_theme(self):
        new_theme = "dark" if self.config.get("theme", "light") == "light" else "light"
        self.config["theme"] = new_theme
        self.ipc_config.save(self.config)
        self.apply_theme(new_theme)

    def _sync_tab_styles(self):
        active_tab = self.config.get("active_tab", "live")
        is_dark = (self.config.get("theme", "light") == "dark")
        inactive_bg = "#0F172A" if is_dark else "#F1F5F9"
        inactive_fg = "#94A3B8" if is_dark else "#64748B"
        active_bg = "#334155" if is_dark else "#FFFFFF"
        active_live_fg = "#F8FAFC" if is_dark else "#0F172A"
        active_settings_fg = "#60A5FA" if is_dark else "#136DEC"

        if hasattr(self, "tab_live_btn") and self.tab_live_btn.winfo_exists():
            if active_tab == "live":
                self.tab_live_btn.configure(bg=active_bg, fg=active_live_fg)
                self.tab_settings_btn.configure(bg=inactive_bg, fg=inactive_fg)
            else:
                self.tab_live_btn.configure(bg=inactive_bg, fg=inactive_fg)
                self.tab_settings_btn.configure(bg=active_bg, fg=active_settings_fg)

        if hasattr(self, "theme_btn") and self.theme_btn.winfo_exists():
            self.theme_btn.configure(
                bg="#1E293B" if is_dark else "#F1F5F9",
                fg="#F8FAFC" if is_dark else "#334155",
                highlightbackground="#334155" if is_dark else "#E2E8F0"
            )

    def apply_theme(self, theme_name="light"):
        pal = self.THEMES.get(theme_name, self.THEMES["light"])
        self.config["theme"] = theme_name
        self.BG_MAIN = pal["BG_MAIN"]
        self.BG_CARD = pal["BG_CARD"]
        self.BORDER_LIGHT = pal["BORDER"]
        self.SLATE_900 = pal["FG_PRIMARY"]
        self.SLATE_700 = pal["FG_MUTED"]
        self.SLATE_500 = pal["FG_MUTED"]
        self.SLATE_400 = pal["FG_MUTED"]
        self.BLUE_PRIMARY = pal["ACCENT"]
        self.PILL_BG = pal["PILL_BG"]

        if theme_name == "dark":
            self.BLUE_LIGHT_BG = "#1E3A8A"
            self.GREEN_BG = "#064E3B"
            self.AMBER_BG = "#78350F"
            self.RED_BG = "#7F1D1D"
        else:
            self.BLUE_LIGHT_BG = "#E8F1FD"
            self.GREEN_BG = "#DCFCE7"
            self.AMBER_BG = "#FEF3C7"
            self.RED_BG = "#FEE2E2"

        self.root.configure(bg=pal["BG_MAIN"])
        self.content_container.configure(bg=pal["BG_MAIN"])
        self.live_view.configure(bg=pal["BG_MAIN"])
        self.settings_view.configure(bg=pal["BG_MAIN"])

        self._rebuild_navbar()

        for child in self.live_view.winfo_children():
            child.destroy()
        self._build_live_presentation_view()

        for child in self.settings_view.winfo_children():
            child.destroy()
        self._build_vertical_settings_view()

        self._apply_hold_durations_from_config()
        self._sync_camera_ui(bool(self.config.get("camera_enabled", True)))
        self._sync_engine_ui(bool(self.config.get("recognition_enabled", True)))
        self._sync_spotlight_ui(bool(self.config.get("spotlight_enabled", False)))
        self._sync_zoom_lock_ui(bool(self.zoom_controller.unlocked))
        self._sync_voice_btn_ui(bool(self.voice_notes.is_listening))
        self._refresh_bookmark_pills()
        self.switch_tab(self.config.get("active_tab", "live"))

    def switch_tab(self, tab_name):
        if tab_name not in ("live", "settings"):
            tab_name = "live"
        self.config["active_tab"] = tab_name
        self.ipc_config.save(self.config)

        self.live_view.pack_forget()
        self.settings_view.pack_forget()

        if tab_name == "live":
            self._stop_manual_animation_loop()
            self.live_view.pack(fill="both", expand=True)
            if not self.config.get("camera_enabled", True):
                self.cam_off_rendered = False
        else:
            self.settings_view.pack(fill="both", expand=True)
            if getattr(self, "_manual_expanded", False) and getattr(self, "_manual_category", "gestures") == "gestures":
                self._start_manual_animation_loop()

        self._sync_tab_styles()

    def _anchor_ink_to_slide(self, slide_num, clear_after=True):
        if not self.air_canvas.has_ink:
            return None
        self.spotlight_overlay.hide_temporarily()
        try:
            crop_rect = SlideContextTracker.get_presentation_window_rect()
            snap_path, used_bbox = self.air_canvas.capture_slide_snapshot(
                slide_num, crop_rect=crop_rect, label="NOTE"
            )
        finally:
            self.spotlight_overlay.restore_if_enabled()
        if snap_path:
            self.voice_notes.add_ink_snapshot_note(
                slide_num, snap_path, bbox=used_bbox
            )
            if clear_after:
                self.air_canvas.clear_all()
        return snap_path

    def _jump_to_specific_slide(self, target_n: int):
        old_slide = self.slide_tracker.current_slide
        self._anchor_ink_to_slide(old_slide, clear_after=True)
        self.slide_tracker.set_slide(target_n)
        self.os_dispatcher.execute_jump_to_slide(target_n, current_slide=old_slide)
        self.voice_notes._update_slide_badge()
        self._update_telemetry_card(
            "Right Swipe", 99.0,
            custom_action=f"Jumped to Slide #{target_n}",
            custom_key=f"🔢 Slide #{target_n}"
        )

    def _init_60s_telemetry_log(self):
        try:
            if not os.path.exists(LIVE_LOG_FILE):
                with open(LIVE_LOG_FILE, "w", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow(["Elapsed_Sec", "Timestamp", "Camera_FPS", "Pipeline_Latency_ms", "ROI_Enabled"])
        except Exception:
            pass

    def _log_60s_telemetry_sample(self, cam_fps, latency_ms):
        elapsed = int(time.time() - self.log_start_time)
        if 1 <= elapsed <= 60 and elapsed not in self.logged_seconds:
            self.logged_seconds.add(elapsed)
            try:
                with open(LIVE_LOG_FILE, "a", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        elapsed,
                        time.strftime("%H:%M:%S"),
                        round(float(cam_fps), 2),
                        round(float(latency_ms), 2),
                        bool(self.config.get("enable_roi_optional", False))
                    ])
            except Exception:
                pass

    def _apply_clahe_low_light(self, bgr_frame):
        ycrcb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = cv2.split(ycrcb)
        y_eq = self.clahe.apply(y)
        merged = cv2.merge((y_eq, cr, cb))
        return cv2.cvtColor(merged, cv2.COLOR_YCrCb2BGR)

    def _create_info_badge(self, parent, tooltip_title, tooltip_body):
        badge = tk.Label(
            parent, text=" ⓘ ", font=("Segoe UI", 9, "bold"),
            fg=self.BLUE_PRIMARY, bg=self.BLUE_LIGHT_BG,
            padx=3, pady=0, cursor="question_arrow"
        )
        badge.pack(side="left", padx=(8, 0))
        self.tooltips.append(HoverTooltip(badge, tooltip_title, tooltip_body))
        return badge

    def _build_navbar(self):
        self.navbar = tk.Frame(self.root, bg=self.BG_CARD, height=64, highlightthickness=1, highlightbackground=self.BORDER_LIGHT)
        self.navbar.pack(side="top", fill="x")
        self.navbar.pack_propagate(False)

        brand_frame = tk.Frame(self.navbar, bg=self.BG_CARD)
        brand_frame.pack(side="left", padx=(24, 20), pady=12)

        logo_lbl = tk.Label(brand_frame, image=self.assets["logo"], bg=self.BG_CARD)
        logo_lbl.pack(side="left", padx=(0, 10))

        title_lbl = tk.Label(brand_frame, text="WAVE", font=("Segoe UI", 14, "bold"), fg=self.SLATE_900, bg=self.BG_CARD)
        title_lbl.pack(side="left")

        tab_outer = tk.Frame(self.navbar, bg=self.PILL_BG, highlightthickness=1, highlightbackground=self.BORDER_LIGHT, padx=3, pady=3)
        tab_outer.pack(side="left", pady=12)

        self.tab_live_btn = tk.Label(
            tab_outer, text="Live Presentation", font=("Segoe UI", 9, "bold"),
            bg=self.PILL_BG, fg=self.SLATE_700,
            padx=16, pady=5, cursor="hand2"
        )
        self.tab_live_btn.pack(side="left")
        self.tab_live_btn.bind("<Button-1>", lambda e: self.switch_tab("live"))

        self.tab_settings_btn = tk.Label(
            tab_outer, text="⚙ Settings & Keybinds", font=("Segoe UI", 9, "bold"),
            bg=self.PILL_BG, fg=self.SLATE_700,
            padx=16, pady=5, cursor="hand2"
        )
        self.tab_settings_btn.pack(side="left")
        self.tab_settings_btn.bind("<Button-1>", lambda e: self.switch_tab("settings"))

        right_frame = tk.Frame(self.navbar, bg=self.BG_CARD)
        right_frame.pack(side="right", padx=24, pady=12)

        self.theme_btn = tk.Label(
            right_frame, text="🌓 Theme", font=("Segoe UI", 8, "bold"),
            fg=self.SLATE_700, bg=self.PILL_BG, highlightthickness=1, highlightbackground=self.BORDER_LIGHT,
            padx=10, pady=4, cursor="hand2"
        )
        self.theme_btn.pack(side="right", padx=(10, 0))
        self.theme_btn.bind("<Button-1>", lambda e: self.toggle_theme())

        avatar_lbl = tk.Label(right_frame, image=self.assets["avatar"], bg=self.BG_CARD, cursor="hand2")
        avatar_lbl.pack(side="right", padx=(14, 0))
        avatar_lbl.bind("<Button-1>", lambda e: self.switch_tab("settings"))

        self.engine_toggle_lbl = tk.Label(
            right_frame,
            image=self.assets["toggle_on"] if self.config.get("recognition_enabled", True) else self.assets["toggle_off"],
            bg=self.BG_CARD, cursor="hand2"
        )
        self.engine_toggle_lbl.pack(side="right", padx=(8, 0))
        self.engine_toggle_lbl.bind("<Button-1>", lambda e: self.toggle_engine())

        engine_txt = tk.Label(right_frame, text="ENGINE", font=("Segoe UI", 8, "bold"), fg=self.SLATE_500, bg=self.BG_CARD)
        engine_txt.pack(side="right", padx=(12, 0))

        sep = tk.Frame(right_frame, bg=self.BORDER_LIGHT, width=1, height=22)
        sep.pack(side="right", padx=12)

        self.cam_pill = tk.Frame(
            right_frame, bg=self.PILL_BG, highlightthickness=1, highlightbackground=self.BORDER_LIGHT,
            padx=10, pady=4, cursor="hand2"
        )
        self.cam_pill.pack(side="right")
        self.cam_pill.bind("<Button-1>", lambda e: self.toggle_camera())

        self.cam_dot = tk.Label(self.cam_pill, text="●", font=("Segoe UI", 8), fg=self.GREEN_TEXT, bg=self.PILL_BG, cursor="hand2")
        self.cam_dot.pack(side="left", padx=(0, 4))
        self.cam_dot.bind("<Button-1>", lambda e: self.toggle_camera())

        self.cam_txt = tk.Label(self.cam_pill, text="CAM ACTIVE", font=("Segoe UI", 8, "bold"), fg=self.SLATE_700, bg=self.PILL_BG, cursor="hand2")
        self.cam_txt.pack(side="left")
        self.cam_txt.bind("<Button-1>", lambda e: self.toggle_camera())

    def _rebuild_navbar(self):
        if hasattr(self, "navbar") and self.navbar.winfo_exists():
            self.navbar.destroy()
        self._build_navbar()
        if hasattr(self, "content_container") and self.content_container.winfo_exists():
            self.navbar.pack_forget()
            self.navbar.pack(side="top", fill="x", before=self.content_container)
        self._sync_tab_styles()

    def _build_views(self):
        self.content_container = tk.Frame(self.root, bg=self.BG_MAIN)
        self.content_container.pack(side="top", fill="both", expand=True)

        self.live_view = tk.Frame(self.content_container, bg=self.BG_MAIN)
        self.settings_view = tk.Frame(self.content_container, bg=self.BG_MAIN)

        self._build_live_presentation_view()
        self._build_vertical_settings_view()

    def _build_live_presentation_view(self):
        is_dark = (self.config.get("theme", "light") == "dark")
        mic_bg = "#3B2F08" if is_dark else "#FEF9C3"
        mic_fg = "#FDE047" if is_dark else "#854D0E"
        mic_bd = "#A16207" if is_dark else "#FDE047"
        log_bg = "#2E2405" if is_dark else "#FEF9C3"
        log_fg = "#FACC15" if is_dark else "#713F12"
        log_bd = "#CA8A04" if is_dark else "#FACC15"

        wrapper = tk.Frame(self.live_view, bg=self.BG_MAIN)
        wrapper.pack(expand=True, fill="both", padx=48, pady=(14, 14))

        self.video_card = tk.Frame(
            wrapper, bg="#0F172A", highlightthickness=1, highlightbackground=self.BORDER_LIGHT,
            width=960, height=500
        )
        self.video_card.pack(side="top", fill="both", expand=True, pady=(0, 12))
        self.video_card.pack_propagate(False)

        self.video_label = tk.Label(self.video_card, bg="#0F172A", bd=0)
        self.video_label.pack(fill="both", expand=True)

        self.video_label.bind("<Motion>", self._on_video_mouse_hover)
        self.video_label.bind("<ButtonPress-1>", self._on_video_mouse_down)
        self.video_label.bind("<B1-Motion>", self._on_video_mouse_drag)
        self.video_label.bind("<ButtonRelease-1>", self._on_video_mouse_up)

        self.telemetry_card = tk.Frame(
            wrapper, bg=self.BG_CARD, highlightthickness=1, highlightbackground=self.BORDER_LIGHT,
            padx=18, pady=12
        )
        self.telemetry_card.pack(side="top", fill="x", pady=(0, 10))

        left_info = tk.Frame(self.telemetry_card, bg=self.BG_CARD)
        left_info.pack(side="left")

        self.live_gesture_icon_lbl = tk.Label(
            left_info, image=self.assets["icons"]["Right Swipe"], bg=self.BG_CARD
        )
        self.live_gesture_icon_lbl.pack(side="left", padx=(0, 14))

        text_col = tk.Frame(left_info, bg=self.BG_CARD)
        text_col.pack(side="left")

        top_row = tk.Frame(text_col, bg=self.BG_CARD)
        top_row.pack(side="top", anchor="w")

        self.live_gesture_title = tk.Label(
            top_row, text="Awaiting Gesture...", font=("Segoe UI", 14, "bold"), fg=self.SLATE_900, bg=self.BG_CARD
        )
        self.live_gesture_title.pack(side="left", padx=(0, 10))

        self.recognized_badge = tk.Label(
            top_row, text=" STANDBY ", font=("Segoe UI", 8, "bold"),
            fg=self.SLATE_500, bg=self.PILL_BG, padx=6, pady=2
        )
        self.recognized_badge.pack(side="left")

        bottom_row = tk.Frame(text_col, bg=self.BG_CARD)
        bottom_row.pack(side="top", anchor="w", pady=(4, 0))

        tk.Label(
            bottom_row, text="Last Dispatched: ", font=("Segoe UI", 9), fg=self.SLATE_500, bg=self.BG_CARD
        ).pack(side="left")

        self.dispatched_action_lbl = tk.Label(
            bottom_row, text="None", font=("Segoe UI", 9, "bold"), fg=self.BLUE_PRIMARY, bg=self.BG_CARD
        )
        self.dispatched_action_lbl.pack(side="left", padx=(0, 8))

        self.dispatched_key_badge = tk.Label(
            bottom_row, text="—", font=("Segoe UI", 8, "bold"),
            fg=self.BLUE_PRIMARY, bg=self.BLUE_LIGHT_BG, highlightthickness=1, highlightbackground=self.BORDER_LIGHT,
            padx=8, pady=1
        )
        self.dispatched_key_badge.pack(side="left")

        pills_frame = tk.Frame(self.telemetry_card, bg=self.BG_CARD)
        pills_frame.pack(side="right")

        self.pill_bm_dot, self.pill_bm_val = self._create_status_pill(
            pills_frame, "PIN:", "NONE", self.SLATE_500
        )
        self.pill_slide_dot, self.pill_slide_val = self._create_status_pill(
            pills_frame, "SLIDE:", "1", self.BLUE_PRIMARY
        )
        self.pill_hand_dot, self.pill_hand_val = self._create_status_pill(
            pills_frame, "HAND:", "NONE", self.SLATE_400
        )
        self.pill_mode_dot, self.pill_mode_val = self._create_status_pill(
            pills_frame, "MODE:", "ON", self.GREEN_TEXT
        )

        self.footer_card = tk.Frame(
            wrapper, bg=self.BG_CARD, highlightthickness=1, highlightbackground=self.BORDER_LIGHT,
            padx=12, pady=8
        )
        self.footer_card.pack(side="top", fill="x")

        self.pause_btn_frame = tk.Frame(
            self.footer_card, bg=self.PILL_BG, highlightthickness=1, highlightbackground=self.BORDER_LIGHT,
            padx=6, pady=4, cursor="hand2"
        )
        self.pause_btn_frame.pack(side="left")
        self.pause_btn_frame.bind("<Button-1>", lambda e: self.toggle_engine())

        self.pause_icon_lbl = tk.Label(
            self.pause_btn_frame, text="⏸", font=("Segoe UI", 9), fg=self.BLUE_PRIMARY, bg=self.PILL_BG, cursor="hand2"
        )
        self.pause_icon_lbl.pack(side="left", padx=(0, 3))
        self.pause_icon_lbl.bind("<Button-1>", lambda e: self.toggle_engine())

        self.pause_txt_lbl = tk.Label(
            self.pause_btn_frame, text="Pause", font=("Segoe UI", 8, "bold"), fg=self.SLATE_700, bg=self.PILL_BG, cursor="hand2"
        )
        self.pause_txt_lbl.pack(side="left")
        self.pause_txt_lbl.bind("<Button-1>", lambda e: self.toggle_engine())

        self.cam_btn_frame = tk.Frame(
            self.footer_card, bg=self.PILL_BG, highlightthickness=1, highlightbackground=self.BORDER_LIGHT,
            padx=6, pady=4, cursor="hand2"
        )
        self.cam_btn_frame.pack(side="left", padx=(4, 0))
        self.cam_btn_frame.bind("<Button-1>", lambda e: self.toggle_camera())

        self.cam_btn_icon = tk.Label(
            self.cam_btn_frame, text="📷", font=("Segoe UI", 9), fg=self.RED_TEXT, bg=self.PILL_BG, cursor="hand2"
        )
        self.cam_btn_icon.pack(side="left", padx=(0, 3))
        self.cam_btn_icon.bind("<Button-1>", lambda e: self.toggle_camera())

        self.cam_btn_txt = tk.Label(
            self.cam_btn_frame, text="Cam Off", font=("Segoe UI", 8, "bold"), fg=self.SLATE_700, bg=self.PILL_BG, cursor="hand2"
        )
        self.cam_btn_txt.pack(side="left")
        self.cam_btn_txt.bind("<Button-1>", lambda e: self.toggle_camera())

        self.zoom_lock_btn_frame = tk.Frame(
            self.footer_card, bg=self.PILL_BG, highlightthickness=1, highlightbackground=self.BORDER_LIGHT,
            padx=6, pady=4, cursor="hand2"
        )
        self.zoom_lock_btn_frame.pack(side="left", padx=(4, 0))
        self.zoom_lock_btn_frame.bind("<Button-1>", lambda e: self._toggle_zoom_unlocked())

        self.zoom_lock_btn_lbl = tk.Label(
            self.zoom_lock_btn_frame, text="🔒 Zoom", font=("Segoe UI", 8, "bold"),
            fg=self.SLATE_700, bg=self.PILL_BG, cursor="hand2"
        )
        self.zoom_lock_btn_lbl.pack(side="left")
        self.zoom_lock_btn_lbl.bind("<Button-1>", lambda e: self._toggle_zoom_unlocked())

        self.voice_btn_frame = tk.Frame(
            self.footer_card, bg=mic_bg, highlightthickness=1, highlightbackground=mic_bd,
            padx=6, pady=4, cursor="hand2"
        )
        self.voice_btn_frame.pack(side="left", padx=(4, 0))
        self.voice_btn_frame.bind("<Button-1>", lambda e: self._toggle_voice_note_action(show_window=False))

        self.voice_btn_lbl = tk.Label(
            self.voice_btn_frame, text="🎙️ Mic (✌️)", font=("Segoe UI", 8, "bold"),
            fg=mic_fg, bg=mic_bg, cursor="hand2"
        )
        self.voice_btn_lbl.pack(side="left")
        self.voice_btn_lbl.bind("<Button-1>", lambda e: self._toggle_voice_note_action(show_window=False))

        self.notes_win_btn_frame = tk.Frame(
            self.footer_card, bg=log_bg, highlightthickness=1, highlightbackground=log_bd,
            padx=6, pady=4, cursor="hand2"
        )
        self.notes_win_btn_frame.pack(side="left", padx=(4, 0))
        self.notes_win_btn_frame.bind("<Button-1>", lambda e: self.voice_notes.toggle_notes_window_visibility())

        self.notes_win_lbl = tk.Label(
            self.notes_win_btn_frame, text="📝 Session Log", font=("Segoe UI", 8, "bold"),
            fg=log_fg, bg=log_bg, cursor="hand2"
        )
        self.notes_win_lbl.pack(side="left")
        self.notes_win_lbl.bind("<Button-1>", lambda e: self.voice_notes.toggle_notes_window_visibility())

        self.spotlight_btn_frame = tk.Frame(
            self.footer_card, bg=self.PILL_BG, highlightthickness=1, highlightbackground=self.BORDER_LIGHT,
            padx=6, pady=4, cursor="hand2"
        )
        self.spotlight_btn_frame.pack(side="left", padx=(4, 0))
        self.spotlight_btn_frame.bind("<Button-1>", lambda e: self.toggle_spotlight_on_drawn_ink())

        self.spotlight_btn_lbl = tk.Label(
            self.spotlight_btn_frame, text="🔦 Spot", font=("Segoe UI", 8, "bold"),
            fg=self.SLATE_700, bg=self.PILL_BG, cursor="hand2"
        )
        self.spotlight_btn_lbl.pack(side="left")
        self.spotlight_btn_lbl.bind("<Button-1>", lambda e: self.toggle_spotlight_on_drawn_ink())

        self.bm_btn_frame = tk.Frame(
            self.footer_card, bg=self.BLUE_LIGHT_BG, highlightthickness=1, highlightbackground="#BFDBFE",
            padx=6, pady=4, cursor="hand2"
        )
        self.bm_btn_frame.pack(side="left", padx=(4, 0))
        self.bm_btn_frame.bind("<Button-1>", lambda e: self._handle_bookmark_command("pin_or_return"))

        self.bm_btn_lbl = tk.Label(
            self.bm_btn_frame, text="📌 Pin", font=("Segoe UI", 8, "bold"),
            fg=self.BLUE_PRIMARY, bg=self.BLUE_LIGHT_BG, cursor="hand2"
        )
        self.bm_btn_lbl.pack(side="left")
        self.bm_btn_lbl.bind("<Button-1>", lambda e: self._handle_bookmark_command("pin_or_return"))

        self.undo_ink_btn = tk.Frame(
            self.footer_card, bg=self.PILL_BG, highlightthickness=1, highlightbackground=self.BORDER_LIGHT,
            padx=6, pady=4, cursor="hand2"
        )
        self.undo_ink_btn.pack(side="left", padx=(4, 0))
        self.undo_ink_btn.bind("<Button-1>", lambda e: self._on_undo_ink_click())

        undo_lbl = tk.Label(
            self.undo_ink_btn, text="↩ Undo", font=("Segoe UI", 8, "bold"),
            fg=self.SLATE_700, bg=self.PILL_BG, cursor="hand2"
        )
        undo_lbl.pack(side="left")
        undo_lbl.bind("<Button-1>", lambda e: self._on_undo_ink_click())

        tk.Frame(self.footer_card, bg=self.BORDER_LIGHT, width=1, height=18).pack(side="left", padx=6)

        tk.Label(
            self.footer_card, text="CONF: ", font=("Segoe UI", 8, "bold"),
            fg=self.SLATE_400, bg=self.BG_CARD
        ).pack(side="left")

        self.confidence_val_lbl = tk.Label(
            self.footer_card, text="0.0%", font=("Segoe UI", 8, "bold"),
            fg=self.SLATE_400, bg=self.BG_CARD
        )
        self.confidence_val_lbl.pack(side="left")

        self.fps_footer_lbl = tk.Label(
            self.footer_card,
            text="FPS: -- | LAT: -- ms | ZOOM: LOCKED",
            font=("Segoe UI", 8, "bold"),
            fg=self.SLATE_400, bg=self.BG_CARD
        )
        self.fps_footer_lbl.pack(side="right")

    def _apply_voice_zoom_percent(self, target_pct: int):
        res_msg = self.os_dispatcher.execute_zoom_percent(target_pct)
        self._update_telemetry_card(
            "Pinch In / Out", 99.0,
            custom_action=res_msg,
            custom_key=f"🔍 {target_pct}%"
        )

    def _toggle_zoom_unlocked(self):
        self._set_zoom_unlocked(not self.zoom_controller.unlocked)

    def _set_zoom_unlocked(self, unlocked: bool):
        self.zoom_controller.set_unlocked(unlocked)
        self.config["zoom_unlocked"] = bool(unlocked)
        self.ipc_config.save(self.config)
        self._sync_zoom_lock_ui(bool(unlocked))
        self._update_telemetry_card(
            "Pinch In / Out", 99.0,
            custom_action="Zoom UNLOCKED (Pinch or say 'Zoom 200')" if unlocked else "Zoom LOCKED (Swipes Protected)",
            custom_key="🔓 Zoom ON" if unlocked else "🔒 Zoom Locked"
        )

    def _sync_zoom_lock_ui(self, unlocked: bool):
        if not hasattr(self, "zoom_lock_btn_lbl"):
            return
        if unlocked:
            self.zoom_lock_btn_frame.configure(bg="#DCFCE7", highlightbackground="#16A34A")
            self.zoom_lock_btn_lbl.configure(text="🔓 Zoom ON", fg="#15803D", bg="#DCFCE7")
        else:
            self.zoom_lock_btn_frame.configure(bg=self.PILL_BG, highlightbackground=self.BORDER_LIGHT)
            self.zoom_lock_btn_lbl.configure(text="🔒 Zoom", fg=self.SLATE_700, bg=self.PILL_BG)

    def _refresh_bookmark_pills(self):
        q_list = list(self.slide_tracker.bookmark_queue)
        if q_list:
            self.pill_bm_dot.configure(fg=self.BLUE_PRIMARY)
            self.pill_bm_val.configure(text=f" {','.join(str(x) for x in q_list)}")
            self.bm_btn_lbl.configure(text=f"↩ #{q_list[0]}")
        else:
            self.pill_bm_dot.configure(fg=self.SLATE_500)
            self.pill_bm_val.configure(text=" NONE")
            self.bm_btn_lbl.configure(text="📌 Pin")

    def _handle_bookmark_command(self, action: str):
        if action == "pin" or (action == "pin_or_return" and not self.slide_tracker.bookmark_queue):
            pinned = self.slide_tracker.enqueue_bookmark_slide()
            q_str = " → ".join(f"#{x}" for x in self.slide_tracker.bookmark_queue)
            self._refresh_bookmark_pills()
            self.voice_notes.log_bookmark_event(f"Pinned Slide #{pinned} (Queue: {q_str})", pinned)
            self._update_telemetry_card(
                "Right Swipe", 99.0,
                custom_action=f"Pinned Slide #{pinned} (Queue: {q_str})",
                custom_key=f"📌 Pin #{pinned}"
            )
        elif action == "remove_pin":
            s_num = self.slide_tracker.current_slide
            removed = self.slide_tracker.remove_bookmark_slide(s_num)
            if removed:
                q_str = " → ".join(f"#{x}" for x in self.slide_tracker.bookmark_queue) or "Empty"
                self._refresh_bookmark_pills()
                self.voice_notes.log_bookmark_event(f"Removed Pin for Slide #{removed} (Queue: {q_str})", removed)
                self._update_telemetry_card(
                    "Right Swipe", 99.0,
                    custom_action=f"Removed Pin #{removed}",
                    custom_key=f"❌ Unpin #{removed}"
                )
        else:
            target = self.slide_tracker.pop_next_bookmark_slide()
            self._refresh_bookmark_pills()
            if target is not None:
                self._jump_to_specific_slide(target)
                rem_q = list(self.slide_tracker.bookmark_queue)
                rem_txt = f" (Next in queue: #{rem_q[0]})" if rem_q else " (Queue empty)"
                self.voice_notes.log_bookmark_event(f"Returned to Slide #{target}{rem_txt}", target)
        self.voice_notes._update_slide_badge()

    def toggle_spotlight_on_drawn_ink(self):
        """Toggles borderless Spotlight centered on drawn ink ON when OFF, and OFF when ON."""
        currently_on = bool(self.spotlight_overlay.enabled)
        new_flag = not currently_on
        self.config["spotlight_enabled"] = new_flag
        self.ipc_config.save(self.config)
        if new_flag:
            ink_center = self.air_canvas.get_ink_center()
            self.spotlight_overlay.set_enabled(True, center_override=ink_center)
            self._update_telemetry_card(
                "Index Finger Point", 99.0,
                custom_action="Focus Spotlight ON (Say 'focus' again to exit)",
                custom_key="🔦 Focus ON"
            )
        else:
            self._spot_dragging = False
            self.spotlight_overlay.set_enabled(False)
            self._update_telemetry_card(
                "Index Finger Point", 99.0,
                custom_action="Focus Spotlight OFF",
                custom_key="🔦 Focus OFF"
            )
        self._sync_spotlight_ui(new_flag)

    def _sync_spotlight_ui(self, is_on: bool):
        if hasattr(self, "spotlight_btn_lbl"):
            if is_on:
                self.spotlight_btn_frame.configure(bg="#DBEAFE", highlightbackground="#2563EB")
                self.spotlight_btn_lbl.configure(text="🔦 Spot ON", fg="#1D4ED8", bg="#DBEAFE")
            else:
                self.spotlight_btn_frame.configure(bg=self.PILL_BG, highlightbackground=self.BORDER_LIGHT)
                self.spotlight_btn_lbl.configure(text="🔦 Spot", fg=self.SLATE_700, bg=self.PILL_BG)

    def _on_undo_ink_click(self):
        self.air_canvas.undo_last_stroke()
        self.undo_draw_cooldown_until = time.time() + 1.15
        self.draw_arm_start = 0.0
        self._update_telemetry_card(
            "Index Finger Point", 99.0,
            custom_action="Undid Last Drawing Stroke",
            custom_key="↩ Undo"
        )

    def _sync_voice_btn_ui(self, is_listening):
        if not hasattr(self, "voice_btn_lbl"):
            return
        is_dark = (self.config.get("theme", "light") == "dark")
        if is_listening:
            self.voice_btn_frame.configure(bg="#7F1D1D" if is_dark else "#FEE2E2", highlightbackground="#EF4444")
            self.voice_btn_lbl.configure(text="⏹ Mic ON", fg="#FCA5A5" if is_dark else "#DC2626", bg="#7F1D1D" if is_dark else "#FEE2E2")
        else:
            idle_bg = "#3B2F08" if is_dark else "#FEF9C3"
            idle_fg = "#FDE047" if is_dark else "#854D0E"
            idle_bd = "#A16207" if is_dark else "#FDE047"
            self.voice_btn_frame.configure(bg=idle_bg, highlightbackground=idle_bd)
            self.voice_btn_lbl.configure(text="🎙️ Mic (✌️)", fg=idle_fg, bg=idle_bg)

    def _toggle_voice_note_action(self, show_window=False):
        started = self.voice_notes.toggle_continuous_listening(
            on_phrase_callback=lambda txt: self._update_telemetry_card(
                "Open Palm", 99.5,
                custom_action=f"Slide {self.slide_tracker.current_slide} Logged",
                custom_key="🎙️ Voice AI"
            ),
            show_window=show_window,
        )
        if started:
            self._update_telemetry_card(
                "Open Palm", 99.0,
                custom_action="Background Session Mic Active",
                custom_key="🔴 Mic Active"
            )
            self.live_gesture_title.configure(text="Hands-Free Voice AI (✌️)")
        else:
            self._update_telemetry_card(
                "Open Palm", 99.0,
                custom_action="Voice Mic Stopped",
                custom_key="✓ Saved"
            )
            self.live_gesture_title.configure(text="Session Log Saved (✌️)")

    def _create_status_pill(self, parent, prefix, value, dot_color):
        pill = tk.Frame(
            parent, bg=self.PILL_BG, highlightthickness=1, highlightbackground=self.BORDER_LIGHT,
            padx=9, pady=4
        )
        pill.pack(side="left", padx=(6, 0))
        dot = tk.Label(pill, text="●", font=("Segoe UI", 7), fg=dot_color, bg=self.PILL_BG)
        dot.pack(side="left", padx=(0, 3))
        tk.Label(pill, text=prefix, font=("Segoe UI", 8, "bold"), fg=self.SLATE_500, bg=self.PILL_BG).pack(side="left")
        val = tk.Label(pill, text=f" {value}", font=("Segoe UI", 8, "bold"), fg=self.SLATE_900, bg=self.PILL_BG)
        val.pack(side="left")
        return dot, val

    def _hit_test_roi_mode(self, nx, ny):
        x0, y0, x1, y1 = self.config.get("roi_bounds", [0.16, 0.10, 0.84, 0.90])
        tol = 0.035

        near_l = abs(nx - x0) <= tol and (y0 - tol <= ny <= y1 + tol)
        near_r = abs(nx - x1) <= tol and (y0 - tol <= ny <= y1 + tol)
        near_t = abs(ny - y0) <= tol and (x0 - tol <= nx <= x1 + tol)
        near_b = abs(ny - y1) <= tol and (x0 - tol <= nx <= x1 + tol)

        if near_t and near_l:
            return "tl"
        if near_t and near_r:
            return "tr"
        if near_b and near_l:
            return "bl"
        if near_b and near_r:
            return "br"
        if near_l:
            return "l"
        if near_r:
            return "r"
        if near_t:
            return "t"
        if near_b:
            return "b"
        if x0 < nx < x1 and y0 < ny < y1:
            return "move"
        return "draw"

    def _on_video_mouse_hover(self, event):
        if self.config.get("spotlight_enabled", False):
            self.video_label.configure(cursor="fleur")
            return
        if not self.config.get("enable_roi_optional", False):
            self.video_label.configure(cursor="")
            return
        w = max(self.video_card.winfo_width(), 1)
        h = max(self.video_card.winfo_height(), 1)
        nx, ny = event.x / w, event.y / h
        mode = self._hit_test_roi_mode(nx, ny)

        cursor_map = {
            "tl": "top_left_corner",
            "tr": "top_right_corner",
            "bl": "bottom_left_corner",
            "br": "bottom_right_corner",
            "l": "sb_h_double_arrow",
            "r": "sb_h_double_arrow",
            "t": "sb_v_double_arrow",
            "b": "sb_v_double_arrow",
            "move": "fleur",
            "draw": "crosshair"
        }
        self.video_label.configure(cursor=cursor_map.get(mode, ""))

    def _on_video_mouse_down(self, event):
        if self.config.get("spotlight_enabled", False):
            self._spot_dragging = True
            self.spotlight_overlay.move_to_screen_pos(event.x_root, event.y_root)
            return
        if not self.config.get("enable_roi_optional", False):
            return
        w = max(self.video_card.winfo_width(), 1)
        h = max(self.video_card.winfo_height(), 1)
        nx = float(np.clip(event.x / w, 0.02, 0.98))
        ny = float(np.clip(event.y / h, 0.02, 0.98))

        self.roi_drag_mode = self._hit_test_roi_mode(nx, ny)
        self.roi_drag_start_xy = (nx, ny)
        self.roi_orig_bounds = list(self.config.get("roi_bounds", [0.16, 0.10, 0.84, 0.90]))

    def _on_video_mouse_drag(self, event):
        if self._spot_dragging and self.config.get("spotlight_enabled", False):
            self.spotlight_overlay.move_to_screen_pos(event.x_root, event.y_root)
            return
        if not self.roi_drag_mode or not self.config.get("enable_roi_optional", False):
            return
        w = max(self.video_card.winfo_width(), 1)
        h = max(self.video_card.winfo_height(), 1)
        nx = float(np.clip(event.x / w, 0.02, 0.98))
        ny = float(np.clip(event.y / h, 0.02, 0.98))

        sx, sy = self.roi_drag_start_xy
        dx = nx - sx
        dy = ny - sy
        ox0, oy0, ox1, oy1 = self.roi_orig_bounds
        min_s = self.MIN_ROI_SPAN

        if self.roi_drag_mode == "move":
            bw = ox1 - ox0
            bh = oy1 - oy0
            nx0 = float(np.clip(ox0 + dx, 0.02, 0.98 - bw))
            ny0 = float(np.clip(oy0 + dy, 0.02, 0.98 - bh))
            new_b = [round(nx0, 3), round(ny0, 3), round(nx0 + bw, 3), round(ny0 + bh, 3)]
        elif self.roi_drag_mode == "draw":
            x_min, x_max = min(sx, nx), max(sx, nx)
            y_min, y_max = min(sy, ny), max(sy, ny)
            if (x_max - x_min) < min_s:
                x_max = min(0.98, x_min + min_s)
            if (y_max - y_min) < min_s:
                y_max = min(0.98, y_min + min_s)
            new_b = [round(x_min, 3), round(y_min, 3), round(x_max, 3), round(y_max, 3)]
        else:
            x0, y0, x1, y1 = ox0, oy0, ox1, oy1
            if "l" in self.roi_drag_mode:
                x0 = min(nx, x1 - min_s)
            if "r" in self.roi_drag_mode:
                x1 = max(nx, x0 + min_s)
            if "t" in self.roi_drag_mode:
                y0 = min(ny, y1 - min_s)
            if "b" in self.roi_drag_mode:
                y1 = max(ny, y0 + min_s)
            new_b = [round(x0, 3), round(y0, 3), round(x1, 3), round(y1, 3)]

        self.config["roi_bounds"] = new_b

    def _on_video_mouse_up(self, event):
        self._spot_dragging = False
        if self.roi_drag_mode is not None:
            self.roi_drag_mode = None
            self.ipc_config.save(self.config)

    def reset_roi_bounds(self):
        self.config["roi_bounds"] = list(IPCConfigManager.DEFAULT_ROI)
        self.ipc_config.save(self.config)

    def _reset_all_gesture_holds(self):
        self.zoom_controller.reset_active_session()
        self.vision_engine.reset_tracking()
        self.vision_engine.swipe_latched = False
        self.vision_engine.thumb_latched = False
        self.vision_engine.peace_latched = False
        self.vision_engine.undo_latched = False
        self.vision_engine.star_latched = False
        self.vision_engine.zoom_lock_latched = False
        self.palm_hold_start = 0.0
        self.zoom_lock_hold_start = 0.0
        self.peace_hold_start = 0.0
        self.thumb_hold_start = 0.0
        self.undo_hold_start = 0.0
        self.star_hold_start = 0.0
        self.draw_arm_start = 0.0
        self._palm_ink_anchored_this_hold = False
        self.air_canvas.lift_pen()

    def toggle_camera(self):
        new_cam_state = not self.config.get("camera_enabled", True)
        self.config["camera_enabled"] = new_cam_state
        self.ipc_config.save(self.config)
        self.cam_stream.set_camera_enabled(new_cam_state)
        if hasattr(self, "async_tracker") and hasattr(self.async_tracker, "reset_primary_hand_lock"):
            self.async_tracker.reset_primary_hand_lock()
        self.cached_landmarks = None
        self.cached_hand_score = 0.0
        self.cached_second_hand_ignored = False
        self._reset_all_gesture_holds()
        self.cam_off_rendered = False
        self._sync_camera_ui(new_cam_state)

    def _sync_camera_ui(self, cam_on):
        if hasattr(self, "settings_cam_toggle"):
            self.settings_cam_toggle.configure(image=self.assets["toggle_on"] if cam_on else self.assets["toggle_off"])
        if cam_on:
            self.cam_dot.configure(fg=self.GREEN_TEXT)
            self.cam_txt.configure(text="CAM ACTIVE", fg=self.SLATE_700)
            self.cam_btn_txt.configure(text="Cam Off")
            self.cam_btn_icon.configure(fg=self.RED_TEXT)
        else:
            self.cam_dot.configure(fg=self.RED_TEXT)
            self.cam_txt.configure(text="CAM OFF (CLICK TO START)", fg=self.RED_TEXT)
            self.pill_hand_dot.configure(fg=self.SLATE_400)
            self.pill_hand_val.configure(text=" NONE")
            self.cam_btn_txt.configure(text="Cam On")
            self.cam_btn_icon.configure(fg=self.GREEN_TEXT)
            self.confidence_val_lbl.configure(text="0.0%", fg=self.SLATE_400)
            self.recognized_badge.configure(text=" STANDBY ", fg=self.SLATE_500, bg=self.PILL_BG)
            self.fps_footer_lbl.configure(text="FPS: 0.0 | LAT: 0.0 ms | ZOOM: LOCKED")
            if hasattr(self, "live_lat_badge"):
                self.live_lat_badge.configure(text="Camera Off (0.0 ms)")

    def _render_camera_off_placeholder(self):
        card_w = max(self.video_card.winfo_width(), 860)
        card_h = max(self.video_card.winfo_height(), 460)
        canvas = np.full((card_h, card_w, 3), (38, 23, 15), dtype=np.uint8)
        cx, cy = card_w // 2, card_h // 2
        cv2.circle(canvas, (cx, cy - 28), 38, (65, 51, 35), -1, cv2.LINE_AA)
        cv2.putText(canvas, "CAMERA TURNED OFF", (cx - 165, cy + 40),
                    cv2.FONT_HERSHEY_DUPLEX, 0.95, (248, 250, 252), 2, cv2.LINE_AA)
        cv2.putText(canvas, "Click 'Cam On' to resume live video feed", (cx - 195, cy + 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (148, 163, 184), 1, cv2.LINE_AA)
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        self.tk_video_img = ImageTk.PhotoImage(image=Image.fromarray(rgb))
        self.video_label.configure(image=self.tk_video_img)
        self.cam_off_rendered = True

    def _set_model_complexity(self, comp):
        self.config["model_complexity"] = int(comp)
        self.ipc_config.save(self.config)
        if hasattr(self, "btn_comp_lite"):
            self.btn_comp_lite.configure(
                bg=self.BLUE_PRIMARY if comp == 0 else self.PILL_BG,
                fg="#FFFFFF" if comp == 0 else self.SLATE_700
            )
        if hasattr(self, "btn_comp_full"):
            self.btn_comp_full.configure(
                bg=self.BLUE_PRIMARY if comp == 1 else self.PILL_BG,
                fg="#FFFFFF" if comp == 1 else self.SLATE_700
            )

    def _toggle_boolean_setting(self, key, label_widget):
        new_val = not self.config.get(key, True)
        self.config[key] = new_val
        self.ipc_config.save(self.config)
        label_widget.configure(image=self.assets["toggle_on"] if new_val else self.assets["toggle_off"])
        if key == "accessibility_tremor_filter":
            self._apply_accessibility_profile()

    @staticmethod
    def _format_keycode_badge(gesture, mapped_val):
        low = str(mapped_val).lower()
        if "engine" in low or "toggle" in low or "pause" in low:
            return "⏸ Engine Toggle"
        elif "draw" in low:
            return "✏️ Air-Draw Pen"
        elif "right" in low:
            return "→ Right Arrow"
        elif "left" in low:
            return "← Left Arrow"
        elif "ctrl" in low:
            return "⊕ Ctrl + / -"
        elif "key l" in low or low == "l":
            return "✦ Key L / Draw"
        return f"⌨ {mapped_val}"

    def _bind_shortcuts(self):
        self.root.bind("<Tab>", self._on_tab_key)
        self.root.bind("<space>", self._on_space_key)
        self.root.bind("<Key>", self._on_any_key)

    def _on_tab_key(self, event):
        order = ("live", "settings")
        curr = self.config.get("active_tab", "live")
        next_tab = order[(order.index(curr) + 1) % len(order)] if curr in order else "live"
        self.switch_tab(next_tab)
        return "break"

    def _on_space_key(self, event):
        if self.rebinding_gesture is not None:
            return
        if (time.time() - self.os_dispatcher.last_emulated_time) < 0.25:
            return
        self.toggle_engine()

    def _on_any_key(self, event):
        if self.rebinding_gesture is not None:
            g = self.rebinding_gesture
            key_sym = event.keysym
            if key_sym == "Escape":
                self.rebinding_gesture = None
                self.row_widgets[g]["rebind"].configure(text="REBIND", bg=self.BG_CARD, fg=self.SLATE_700)
                return

            if key_sym in ("Right", "Left"):
                new_binding = f"{key_sym} Arrow"
            elif len(key_sym) == 1:
                new_binding = f"Key {key_sym.upper()}"
            else:
                new_binding = key_sym

            self.config["gesture_mappings"][g] = new_binding
            self.ipc_config.save(self.config)

            formatted_badge = self._format_keycode_badge(g, new_binding)
            self.row_widgets[g]["badge"].configure(text=formatted_badge)
            self.row_widgets[g]["desc"].configure(text=self._get_dynamic_row_description(g, new_binding))
            self.row_widgets[g]["rebind"].configure(text="REBIND", bg=self.BG_CARD, fg=self.SLATE_700)

            if self.last_displayed_gesture == g:
                self.dispatched_action_lbl.configure(text=self._get_dynamic_action_summary(g, new_binding))
                self.dispatched_key_badge.configure(text=formatted_badge)

            self.rebinding_gesture = None
            return

    def toggle_engine(self):
        new_state = not self.config.get("recognition_enabled", True)
        self.config["recognition_enabled"] = new_state
        self.ipc_config.save(self.config)
        self._reset_all_gesture_holds()
        self._sync_engine_ui(new_state)

    def _sync_engine_ui(self, is_on):
        self.engine_toggle_lbl.configure(image=self.assets["toggle_on"] if is_on else self.assets["toggle_off"])
        if is_on:
            self.pill_mode_dot.configure(fg=self.GREEN_TEXT)
            self.pill_mode_val.configure(text=" ON")
            self.pause_txt_lbl.configure(text="Pause")
            self.pause_icon_lbl.configure(text="⏸", fg=self.BLUE_PRIMARY)
        else:
            self.pill_mode_dot.configure(fg="#EF4444")
            self.pill_mode_val.configure(text=" OFF")
            self.pause_txt_lbl.configure(text="Resume")
            self.pause_icon_lbl.configure(text="▶", fg=self.GREEN_TEXT)

    def toggle_gesture_row(self, gesture):
        states = self.config.setdefault("gesture_states", {})
        new_val = not states.get(gesture, True)
        states[gesture] = new_val
        self.ipc_config.save(self.config)
        self.row_widgets[gesture]["toggle"].configure(
            image=self.assets["toggle_on"] if new_val else self.assets["toggle_off"]
        )

    def start_rebind(self, gesture):
        if self.rebinding_gesture and self.rebinding_gesture in self.row_widgets:
            self.row_widgets[self.rebinding_gesture]["rebind"].configure(text="REBIND", bg=self.BG_CARD, fg=self.SLATE_700)
        self.rebinding_gesture = gesture
        self.row_widgets[gesture]["rebind"].configure(text="PRESS KEY...", bg=self.BLUE_LIGHT_BG, fg=self.BLUE_PRIMARY)

    def export_json_dialog(self):
        path = filedialog.asksaveasfilename(
            defaultextension=".json",
            filetypes=[("JSON Configuration", "*.json")],
            initialfile="wave_mappings_export.json"
        )
        if path:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(self.config, f, indent=4)
            messagebox.showinfo("WAVE Export", f"Configuration exported successfully to:\n{path}")

    def reset_default_mappings(self):
        self.config["gesture_mappings"] = IPCConfigManager.DEFAULT_CONFIG["gesture_mappings"].copy()
        self.config["gesture_states"] = IPCConfigManager.DEFAULT_CONFIG["gesture_states"].copy()
        self.config["roi_bounds"] = list(IPCConfigManager.DEFAULT_ROI)
        for k, v in IPCConfigManager.DEFAULT_HOLD_DURATIONS.items():
            self.config[k] = v
        self.ipc_config.save(self.config)
        self._apply_hold_durations_from_config()
        self._sync_hold_duration_ui()

        for g, widgets in self.row_widgets.items():
            mapped_val = self.config["gesture_mappings"][g]
            widgets["badge"].configure(text=self._format_keycode_badge(g, mapped_val))
            widgets["desc"].configure(text=self._get_dynamic_row_description(g, mapped_val))
            is_on = self.config["gesture_states"].get(g, True)
            widgets["toggle"].configure(image=self.assets["toggle_on"] if is_on else self.assets["toggle_off"])

        if self.last_displayed_gesture in self.config["gesture_mappings"]:
            g = self.last_displayed_gesture
            mapped_val = self.config["gesture_mappings"][g]
            self.dispatched_action_lbl.configure(text=self._get_dynamic_action_summary(g, mapped_val))
            self.dispatched_key_badge.configure(text=self._format_keycode_badge(g, mapped_val))

    def _draw_pinch_hud(self, img, pt_thumb, pt_index, zoom_state, smoothed_ratio):
        mid_x = (pt_thumb[0] + pt_index[0]) // 2
        mid_y = (pt_thumb[1] + pt_index[1]) // 2

        if zoom_state == TabletPinchZoomController.STATE_ZOOM_IN:
            line_color = (16, 185, 129)
            tag = "PINCH OUT (ZOOM IN +)"
        elif zoom_state == TabletPinchZoomController.STATE_ZOOM_OUT:
            line_color = (236, 109, 19)
            tag = "PINCH IN (ZOOM OUT -)"
        else:
            line_color = (0, 180, 255)
            tag = "PINCH READY"

        cv2.line(img, pt_thumb, pt_index, line_color, 4, cv2.LINE_AA)
        cv2.circle(img, pt_thumb, 9, line_color, -1, cv2.LINE_AA)
        cv2.circle(img, pt_index, 9, line_color, -1, cv2.LINE_AA)
        cv2.circle(img, (mid_x, mid_y), 6, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.putText(img, tag, (mid_x + 14, mid_y + 5),
                    cv2.FONT_HERSHEY_DUPLEX, 0.55, line_color, 2, cv2.LINE_AA)

    def _update_telemetry_card(self, gesture_name, confidence_pct, custom_action=None, custom_key=None):
        self.last_displayed_gesture = gesture_name
        icon_key = gesture_name if gesture_name in self.assets["icons"] else "Pinch In / Out"
        self.live_gesture_icon_lbl.configure(image=self.assets["icons"][icon_key])
        self.live_gesture_title.configure(text=gesture_name)
        self.recognized_badge.configure(text=" RECOGNIZED ", fg=self.GREEN_TEXT, bg=self.GREEN_BG)
        self.last_recognized_ui_time = time.time()

        live_mapped_val = self.config.get("gesture_mappings", {}).get(gesture_name, "")
        if custom_key:
            display_key_badge = custom_key
        elif live_mapped_val:
            display_key_badge = self._format_keycode_badge(gesture_name, live_mapped_val)
        else:
            _, _, display_key_badge = self.DESCRIPTIONS.get(gesture_name, ("", "", "—"))

        if custom_action:
            display_action_text = custom_action
        elif live_mapped_val:
            display_action_text = self._get_dynamic_action_summary(gesture_name, live_mapped_val)
        else:
            desc, _, _ = self.DESCRIPTIONS.get(gesture_name, ("Action", "", "—"))
            display_action_text = desc.split("—")[0].strip()

        self.dispatched_action_lbl.configure(text=display_action_text)
        self.dispatched_key_badge.configure(text=display_key_badge)
        self.confidence_val_lbl.configure(text=f"{confidence_pct:.1f}%", fg=self.GREEN_TEXT)

    def update_loop(self):
        try:
            now_tick = time.time()
            if (now_tick - self.last_loop_tick_time) > 1.5:
                self._reset_all_gesture_holds()
            self.last_loop_tick_time = now_tick

            if self.roi_drag_mode is None:
                prev_tab = self.config.get("active_tab", "live")
                self.config = self.ipc_config.poll_if_needed(interval=2.0)
                self.config["active_tab"] = prev_tab
                self._apply_hold_durations_from_config()

            cam_on = self.config.get("camera_enabled", True)
            is_live_tab = (self.config.get("active_tab", "live") == "live")

            if not cam_on:
                if is_live_tab and not self.cam_off_rendered:
                    self._render_camera_off_placeholder()
                self.root.after(30, self.update_loop)
                return

            if cam_on and (self.cam_stream.cap is None or not self.cam_stream.cap.isOpened()) and (now_tick - self.log_start_time) > 3.0:
                self.error_handler.notify_camera_not_found()

            ret, raw_frame, cam_frame_id, measured_cam_fps = self.cam_stream.read()

            if ret and raw_frame is not None and cam_frame_id != self.last_processed_cam_id:
                self.cam_off_rendered = False
                self.last_processed_cam_id = cam_frame_id
                self.frame_count += 1

                recognition_on = bool(self.config.get("recognition_enabled", True))
                self._sync_engine_ui(recognition_on)

                if hasattr(self.async_tracker, "get_tracking_state"):
                    (
                        self.cached_landmarks,
                        self.cached_hand_score,
                        mean_lat,
                        self.cached_second_hand_ignored,
                    ) = self.async_tracker.get_tracking_state()
                else:
                    self.cached_landmarks, self.cached_hand_score, mean_lat = self.async_tracker.get_latest()
                    self.cached_second_hand_ignored = False

                now_time = time.time()

                if hasattr(self, "personalization_engine"):
                    self.personalization_engine.process(self.cached_landmarks, now_time)
                    if getattr(self.personalization_engine, "active", False) and len(getattr(self.personalization_engine, "scales", [])) > 150:
                        results = self.personalization_engine.finish()
                        if results:
                            self.config["user_swipe_speed"] = results["user_swipe_speed"]
                            self.ipc_config.save(self.config)
                            messagebox.showinfo("Success", "Personalization Complete! Swipe speed calibrated.")

                active_title = self.os_dispatcher._get_active_window_title()
                s_num, deck_t, _ = self.slide_tracker.get_live_slide_info(active_title)
                self.knowledge_base.set_deck_title(deck_t)
                self.pill_slide_val.configure(text=f" {s_num}")
                self.voice_notes._update_slide_badge()

                hand_detected = (self.cached_landmarks is not None) and (self.cached_hand_score >= 0.72)
                if not hand_detected:
                    if recognition_on and is_live_tab and (now_time - self.no_hand_since) > 15.0:
                        self.error_handler.notify_no_hand_detected()
                else:
                    self.no_hand_since = now_time

                base_cooldown = max(float(self.config.get("swipe_cooldown", 0.85)), 0.80)
                swipe_cooldown = max(base_cooldown, 1.85) if self.config.get("accessibility_tremor_filter", False) else base_cooldown
                zoom_sens = float(self.config.get("zoom_sensitivity", 0.026))
                roi_enabled = bool(self.config.get("enable_roi_optional", False))
                roi_bounds = self.config.get("roi_bounds", [0.16, 0.10, 0.84, 0.90])

                if is_live_tab:
                    card_w = max(self.video_card.winfo_width(), 860)
                    card_h = max(self.video_card.winfo_height(), 460)
                    lit_frame = AsyncMediaPipeTracker.apply_lighting_calibration(
                        raw_frame,
                        sensitivity=self.config.get("lighting_sensitivity", 0.50),
                        auto_light=self.config.get("enable_auto_lighting_optional", False)
                    )
                    base_vis = self._apply_clahe_low_light(lit_frame) if self.config.get("low_light_clahe", False) else lit_frame
                    display_frame = cv2.resize(base_vis, (card_w, card_h), interpolation=cv2.INTER_NEAREST)
                else:
                    card_w, card_h = 960, 500
                    display_frame = None

                wave_is_active = ("wave -" in active_title.lower()) and is_live_tab

                in_presenter_roi = True
                if not hand_detected:
                    if is_live_tab and roi_enabled and display_frame is not None:
                        self._draw_roi_overlay(display_frame, card_w, card_h, inside_roi=True)

                    if self._was_zoom_active:
                        self.zoom_release_grace_until = now_time + 0.45
                        self._was_zoom_active = False

                    self.air_canvas.step_grace_or_lift()
                    self.pill_hand_dot.configure(fg=self.SLATE_400)
                    self.pill_hand_val.configure(text=" NONE")
                    self.direction_banner_text = "DIRECTION: READY (NO HAND)"
                    self.live_conf_ema.reset()
                    self.confidence_val_lbl.configure(text="0.0%", fg=self.SLATE_400)
                    self.recognized_badge.configure(text=" STANDBY ", fg=self.SLATE_500, bg=self.PILL_BG)
                    self._reset_all_gesture_holds()
                else:
                    in_safe_margin = self.vision_engine.is_within_safe_frame_margin(self.cached_landmarks)
                    in_presenter_roi = (
                        self.vision_engine.is_within_presenter_roi(self.cached_landmarks, roi_bounds)
                        if roi_enabled else True
                    )
                    hand_valid = in_safe_margin and in_presenter_roi

                    if is_live_tab and roi_enabled and display_frame is not None:
                        self._draw_roi_overlay(display_frame, card_w, card_h, inside_roi=in_presenter_roi)

                    if in_presenter_roi:
                        self.pill_hand_dot.configure(fg=self.BLUE_PRIMARY)
                        hand_suffix = " | 2ND HAND IGNORED" if self.cached_second_hand_ignored else ""
                        self.pill_hand_val.configure(text=f" DETECTED ({self.cached_hand_score * 100:.0f}%){hand_suffix}")
                    else:
                        self.pill_hand_dot.configure(fg=self.AMBER_TEXT)
                        self.pill_hand_val.configure(text=" OUTSIDE ROI")
                        self._was_zoom_active = False
                        self._reset_all_gesture_holds()

                    wrist = self.cached_landmarks.landmark[0]
                    thumb_tip = self.cached_landmarks.landmark[4]
                    index_tip = self.cached_landmarks.landmark[8]

                    if is_live_tab and self.config.get("show_skeleton_overlay", True):
                        skel_col = (60, 255, 60) if in_presenter_roi else (0, 140, 255)
                        self.mp_drawing.draw_landmarks(
                            display_frame,
                            self.cached_landmarks,
                            self.mp_hands.HAND_CONNECTIONS,
                            self.mp_drawing.DrawingSpec(color=skel_col, thickness=2, circle_radius=3),
                            self.mp_drawing.DrawingSpec(color=(0, 255, 255), thickness=2)
                        )

                    pt_wrist = (int(wrist.x * card_w), int(wrist.y * card_h))
                    pt_index = (int(index_tip.x * card_w), int(index_tip.y * card_h))
                    pt_thumb = (int(thumb_tip.x * card_w), int(thumb_tip.y * card_h))

                    gesture_states = self.config.get("gesture_states", {})
                    zoom_enabled = (
                        self.config.get("enable_zoom_optional", True) and
                        gesture_states.get("Pinch In / Out", True) and
                        self.zoom_controller.unlocked
                    )

                    if self.air_canvas.is_drawing_active:
                        self.last_draw_time = now_time

                    if not recognition_on:
                        self.thumb_hold_start = 0.0
                        self.peace_hold_start = 0.0
                        self.undo_hold_start = 0.0
                        self.star_hold_start = 0.0
                        self.zoom_lock_hold_start = 0.0
                        self.draw_arm_start = 0.0
                        self.air_canvas.lift_pen()
                        self.zoom_controller.reset_active_session()
                        self.vision_engine.reset_tracking()
                        norm_vel_x = 0.0
                    else:
                        if self.air_canvas.is_drawing_active or now_time < self.zoom_release_grace_until:
                            self.vision_engine.reset_tracking()
                            norm_vel_x, velocity_swipe, vel_conf = 0.0, None, 0.0
                            static_dir_gesture, dir_banner, dir_conf = None, "DIRECTION: READY", 0.0
                        elif self.zoom_controller.state not in (TabletPinchZoomController.STATE_LOCKED, TabletPinchZoomController.STATE_IDLE):
                            norm_vel_x, velocity_swipe, vel_conf = 0.0, None, 0.0
                            static_dir_gesture, dir_banner, dir_conf = None, "ZOOM ACTIVE", 0.0
                        else:
                            norm_vel_x, velocity_swipe, vel_conf = self.vision_engine.compute_velocity_and_swipe(
                                self.cached_landmarks, now_time, mp_hand_score=self.cached_hand_score
                            )
                            static_dir_gesture, dir_banner, dir_conf = self.vision_engine.detect_static_direction_pose(
                                self.cached_landmarks, mp_hand_score=self.cached_hand_score
                            )

                        raw_pinch_ratio = TabletPinchZoomController.get_pinch_ratio(self.cached_landmarks)
                        candidate_pinch = (
                            zoom_enabled and
                            self.zoom_controller.is_pinch_zoom_posture(
                                self.cached_landmarks, raw_pinch_ratio, norm_velocity_x=norm_vel_x
                            )
                        )

                        if candidate_pinch:
                            self.vision_engine.reset_tracking()
                            self.draw_arm_start = 0.0
                            self.air_canvas.lift_pen()

                        if static_dir_gesture is None and velocity_swipe is None and abs(norm_vel_x) < 0.70:
                            self.vision_engine.swipe_latched = False

                        if not in_presenter_roi:
                            self.direction_banner_text = "STATUS: OUTSIDE ROI (BACKGROUND IGNORED)"
                        elif not in_safe_margin:
                            self.direction_banner_text = "STATUS: EDGE BORDER (SAFE GUARD)"
                        elif now_time < self.global_cooldown_until:
                            rem_cd = max(0.0, self.global_cooldown_until - now_time)
                            self.direction_banner_text = f"ACTION LOCKED — WAIT ({rem_cd:.1f}s)"
                        else:
                            self.direction_banner_text = dir_banner

                        if (now_time - self.last_recognized_ui_time) > 0.60 and self.zoom_controller.state in (TabletPinchZoomController.STATE_LOCKED, TabletPinchZoomController.STATE_IDLE):
                            self.recognized_badge.configure(text=" STANDBY ", fg=self.SLATE_500, bg=self.PILL_BG)

                        is_four_finger = (
                            abs(norm_vel_x) < 0.75 and
                            self.vision_engine.is_four_finger_zoom_lock_gesture(self.cached_landmarks)
                        )
                        if not is_four_finger:
                            self.vision_engine.zoom_lock_latched = False
                            self.zoom_lock_hold_start = 0.0

                        is_peace = (
                            self.config.get("enable_voice_notes", True) and
                            abs(norm_vel_x) < 1.20 and
                            self.vision_engine.is_peace_voice_gesture(self.cached_landmarks)
                        )
                        if not is_peace:
                            self.vision_engine.peace_latched = False

                        palm_scale_now = self.vision_engine.get_palm_scale(self.cached_landmarks)
                        max_thumb_vel = 1.45 if palm_scale_now < 0.115 else 1.05
                        is_thumbs_up = (
                            self.config.get("enable_slideshow_launch", True) and
                            abs(norm_vel_x) < max_thumb_vel and
                            self.vision_engine.is_thumbs_up_slideshow_gesture(self.cached_landmarks)
                        )
                        if not is_thumbs_up:
                            self.vision_engine.thumb_latched = False
                            self.thumb_hold_start = 0.0
                        else:
                            velocity_swipe = None
                            static_dir_gesture = None
                            self.vision_engine.reset_tracking()

                        is_static_undo = (
                            self.config.get("enable_air_draw", True) and
                            abs(norm_vel_x) < 0.85 and
                            self.vision_engine.is_static_undo_three_finger_gesture(self.cached_landmarks)
                        )
                        if not is_static_undo:
                            self.vision_engine.undo_latched = False
                            self.undo_hold_start = 0.0
                        else:
                            self.draw_arm_start = 0.0
                            self.air_canvas.lift_pen()

                        is_static_star = (
                            self.config.get("enable_voice_notes", True) and
                            abs(norm_vel_x) < 0.75 and
                            self.vision_engine.is_static_star_pinky_gesture(self.cached_landmarks)
                        )
                        if not is_static_star:
                            self.vision_engine.star_latched = False
                            self.star_hold_start = 0.0

                        four_finger_toggled_this_frame = False
                        if hand_valid and not self.air_canvas.is_drawing_active:
                            if is_four_finger and not self.vision_engine.zoom_lock_latched and (now_time - self.last_zoom_lock_toggle_time) > 1.2:
                                if self.zoom_lock_hold_start == 0.0:
                                    self.zoom_lock_hold_start = now_time
                                held_z = now_time - self.zoom_lock_hold_start
                                rem_z = max(0.0, self.ZOOM_LOCK_HOLD_DURATION - held_z)
                                next_z_word = "LOCK" if self.zoom_controller.unlocked else "UNLOCK"
                                self.direction_banner_text = f"HOLD 4 FINGERS TO {next_z_word} ZOOM ({rem_z:.1f}s)"
                                if held_z >= self.ZOOM_LOCK_HOLD_DURATION:
                                    self.last_zoom_lock_toggle_time = now_time
                                    self.zoom_lock_hold_start = 0.0
                                    self.vision_engine.zoom_lock_latched = True
                                    self.global_cooldown_until = now_time + 0.85
                                    self.zoom_release_grace_until = now_time + 0.45
                                    self._toggle_zoom_unlocked()
                                    four_finger_toggled_this_frame = True
                            elif is_four_finger and self.vision_engine.zoom_lock_latched:
                                z_state_txt = "ZOOM UNLOCKED" if self.zoom_controller.unlocked else "ZOOM LOCKED"
                                self.direction_banner_text = f"{z_state_txt} (RELEASE 4 FINGERS)"
                                four_finger_toggled_this_frame = True

                        if (
                            hand_valid and
                            now_time >= self.global_cooldown_until and
                            now_time >= self.zoom_release_grace_until and
                            not self.air_canvas.is_drawing_active and
                            not four_finger_toggled_this_frame and
                            not is_four_finger and
                            not candidate_pinch and
                            self.zoom_controller.state in (TabletPinchZoomController.STATE_LOCKED, TabletPinchZoomController.STATE_IDLE) and
                            (velocity_swipe is not None or static_dir_gesture is not None)
                        ):
                            self.draw_arm_start = 0.0
                            self.zoom_controller.reset_active_session()
                            self.air_canvas.lift_pen()
                            if is_live_tab:
                                cv2.arrowedLine(display_frame, pt_wrist, pt_index, (0, 0, 255), 4, cv2.LINE_AA, 0, 0.15)

                            detected_gesture = velocity_swipe if velocity_swipe is not None else static_dir_gesture
                            is_deliberate_point = (static_dir_gesture is not None)
                            raw_conf_pct = (vel_conf if velocity_swipe is not None else dir_conf) * 100.0
                            dyn_conf_pct = self.live_conf_ema.filter(raw_conf_pct)
                            self.confidence_val_lbl.configure(text=f"{dyn_conf_pct:.1f}%", fg=self.GREEN_TEXT)

                            recoil_blocked = self.vision_engine.is_recoil_blocked(
                                detected_gesture, is_deliberate_point, now_time
                            )

                            if self.vision_engine.swipe_latched:
                                self.direction_banner_text = f"{detected_gesture.upper()} DONE (RETURN HAND TO CENTER)"
                            elif not recoil_blocked and (now_time - self.vision_engine.last_trigger_time) >= swipe_cooldown:
                                action_res = self.os_dispatcher.execute_shortcut(
                                    detected_gesture,
                                    self.config.get("gesture_mappings", {}),
                                    gesture_states
                                )
                                if action_res != "Disabled":
                                    if detected_gesture == "Right Swipe":
                                        self._anchor_ink_to_slide(self.slide_tracker.current_slide, clear_after=True)
                                        self.slide_tracker.advance_slide(1)
                                    elif detected_gesture == "Left Swipe":
                                        self._anchor_ink_to_slide(self.slide_tracker.current_slide, clear_after=True)
                                        self.slide_tracker.advance_slide(-1)
                                    self._update_telemetry_card(detected_gesture, dyn_conf_pct)
                                    self.vision_engine.last_trigger_time = now_time
                                    self.vision_engine.last_swipe_dir = detected_gesture
                                    self.vision_engine.last_swipe_time = now_time
                                    self.vision_engine.swipe_latched = True
                                    self.global_cooldown_until = now_time + 0.85
                                    self.vision_engine.reset_tracking()

                        elif hand_valid:
                            zoom_state = self.zoom_controller.state
                            zoom_ticks = 0
                            smoothed_ratio = 0.0
                            zoom_label = ""
                            zoom_conf_pct = 0.0

                            if (
                                not is_thumbs_up and not is_peace and not is_static_undo and not is_static_star and
                                not is_four_finger and not four_finger_toggled_this_frame and
                                zoom_enabled
                            ):
                                zoom_state, zoom_ticks, smoothed_ratio, zoom_label, zoom_conf_pct = self.zoom_controller.update(
                                    self.cached_landmarks, norm_vel_x,
                                    mp_hand_score=self.cached_hand_score,
                                    step_sensitivity=zoom_sens,
                                    draw_active=False
                                )

                            if zoom_state not in (TabletPinchZoomController.STATE_LOCKED, TabletPinchZoomController.STATE_IDLE):
                                self._was_zoom_active = True
                                self.draw_arm_start = 0.0
                                self.air_canvas.lift_pen()
                                if is_live_tab:
                                    self._draw_pinch_hud(display_frame, pt_thumb, pt_index, zoom_state, smoothed_ratio)
                                self.direction_banner_text = zoom_label
                                dyn_zoom_conf = self.live_conf_ema.filter(zoom_conf_pct)
                                self.confidence_val_lbl.configure(text=f"{dyn_zoom_conf:.1f}%", fg=self.GREEN_TEXT)

                                if zoom_state == TabletPinchZoomController.STATE_ARMED and zoom_ticks == 0:
                                    self.recognized_badge.configure(text=" PINCH READY ", fg=self.BLUE_PRIMARY, bg=self.BLUE_LIGHT_BG)

                                if zoom_ticks > 0:
                                    self.os_dispatcher.execute_zoom(zoom_ticks)
                                    self._update_telemetry_card(
                                        "Pinch Out (Zoom In)", dyn_zoom_conf,
                                        custom_action="Zoom In (+)", custom_key="⊕ Ctrl + Plus (+)"
                                    )
                                elif zoom_ticks < 0:
                                    self.os_dispatcher.execute_zoom(zoom_ticks)
                                    self._update_telemetry_card(
                                        "Pinch In (Zoom Out)", dyn_zoom_conf,
                                        custom_action="Zoom Out (-)", custom_key="⊕ Ctrl + Minus (-)"
                                    )
                                self.vision_engine.reset_tracking()
                            else:
                                if self._was_zoom_active:
                                    self.zoom_release_grace_until = now_time + 0.45
                                    self._was_zoom_active = False
                                    self.vision_engine.reset_tracking()

                                can_draw_now = (
                                    self.config.get("enable_air_draw", True) and
                                    gesture_states.get("Index Finger Point", True) and
                                    now_time >= self.global_cooldown_until and
                                    now_time >= self.undo_draw_cooldown_until and
                                    not candidate_pinch and
                                    not is_peace and not is_thumbs_up and not is_static_undo and not is_static_star and
                                    not is_four_finger and not four_finger_toggled_this_frame and
                                    (self.air_canvas.is_drawing_active or abs(norm_vel_x) < 0.75) and
                                    self.vision_engine.is_index_draw_pose(
                                        self.cached_landmarks,
                                        zoom_active=False,
                                        already_drawing=self.air_canvas.is_drawing_active
                                    )
                                )

                                if can_draw_now:
                                    if self.air_canvas.is_drawing_active:
                                        self.vision_engine.reset_tracking()
                                        sm_x = self.draw_x_ema.filter(index_tip.x)
                                        sm_y = self.draw_y_ema.filter(index_tip.y)
                                        sx, sy = self.air_canvas.compute_screen_pixel(
                                            sm_x, sm_y,
                                            video_widget=self.video_label,
                                            wave_is_active=wave_is_active,
                                            roi_enabled=roi_enabled,
                                            roi_bounds=roi_bounds
                                        )
                                        self.air_canvas.add_screen_point(sx, sy, pen_down=True)
                                        self.direction_banner_text = "AIR-DRAWING (FOLD/HIDE POINTER FINGER TO STOP)"
                                        self._update_telemetry_card("Index Finger Point", 98.5)
                                    else:
                                        if self.draw_arm_start == 0.0:
                                            self.draw_arm_start = now_time
                                        held_d = now_time - self.draw_arm_start
                                        if held_d < self.DRAW_ARM_DURATION:
                                            self.direction_banner_text = f"HOLD INDEX TO ARM PEN ({self.DRAW_ARM_DURATION - held_d:.1f}s)"
                                        else:
                                            self.draw_x_ema.reset()
                                            self.draw_y_ema.reset()
                                            sm_x = self.draw_x_ema.filter(index_tip.x)
                                            sm_y = self.draw_y_ema.filter(index_tip.y)
                                            sx, sy = self.air_canvas.compute_screen_pixel(
                                                sm_x, sm_y,
                                                video_widget=self.video_label,
                                                wave_is_active=wave_is_active,
                                                roi_enabled=roi_enabled,
                                                roi_bounds=roi_bounds
                                            )
                                            self.air_canvas.add_screen_point(sx, sy, pen_down=True)
                                else:
                                    self.draw_arm_start = 0.0
                                    self.air_canvas.lift_pen()

                                if is_static_undo and not self.vision_engine.undo_latched and (now_time - self.last_undo_trigger_time) > 1.0:
                                    if self.undo_hold_start == 0.0:
                                        self.undo_hold_start = now_time
                                    else:
                                        held_u = now_time - self.undo_hold_start
                                        rem_u = max(0.0, self.UNDO_HOLD_DURATION - held_u)
                                        self.direction_banner_text = f"HOLD 3 FINGERS TO UNDO STROKE ({rem_u:.1f}s)"
                                        if held_u >= self.UNDO_HOLD_DURATION:
                                            self.last_undo_trigger_time = now_time
                                            self.undo_hold_start = 0.0
                                            self.draw_arm_start = 0.0
                                            self.air_canvas.lift_pen()
                                            self.vision_engine.undo_latched = True
                                            self.global_cooldown_until = now_time + 0.90
                                            self.undo_draw_cooldown_until = now_time + 1.15
                                            self.air_canvas.undo_last_stroke()
                                            self._update_telemetry_card(
                                                "Index Finger Point", 99.0,
                                                custom_action="Undid Last Stroke (3-Finger Hold)",
                                                custom_key="↩ Undo"
                                            )
                                elif is_static_undo and self.vision_engine.undo_latched:
                                    self.direction_banner_text = "UNDO DONE (RELEASE 3 FINGERS)"

                                if is_static_star and not self.vision_engine.star_latched and (now_time - self.last_star_trigger_time) > 1.2:
                                    if self.star_hold_start == 0.0:
                                        self.star_hold_start = now_time
                                    else:
                                        held_s = now_time - self.star_hold_start
                                        rem_s = max(0.0, self.STAR_HOLD_DURATION - held_s)
                                        curr_entry = self.knowledge_base.get_slide_entry(s_num)
                                        star_action_lbl = "UNSTAR" if curr_entry.starred else "STAR"
                                        self.direction_banner_text = f"HOLD PINKY TO {star_action_lbl} SLIDE #{s_num} ({rem_s:.1f}s)"
                                        if held_s >= self.STAR_HOLD_DURATION:
                                            self.last_star_trigger_time = now_time
                                            self.star_hold_start = 0.0
                                            self.vision_engine.star_latched = True
                                            self.global_cooldown_until = now_time + 0.8
                                            self.voice_notes.toggle_star_current_slide(
                                                slide_override=s_num, show_window=False
                                            )
                                            now_starred = self.knowledge_base.get_slide_entry(s_num).starred
                                            if now_starred:
                                                self._update_telemetry_card(
                                                    "Open Palm", 99.0,
                                                    custom_action=f"Starred Slide #{s_num} (Important)",
                                                    custom_key="⭐ Starred"
                                                )
                                            else:
                                                self._update_telemetry_card(
                                                    "Open Palm", 99.0,
                                                    custom_action=f"Unstarred Slide #{s_num}",
                                                    custom_key="☆ Unstarred"
                                                )
                                elif is_static_star and self.vision_engine.star_latched:
                                    now_starred = self.knowledge_base.get_slide_entry(s_num).starred
                                    state_txt = "STARRED" if now_starred else "UNSTARRED"
                                    self.direction_banner_text = f"SLIDE #{s_num} {state_txt} (RELEASE PINKY)"

                                if now_time >= self.global_cooldown_until and not self.air_canvas.is_drawing_active:
                                    if is_peace and not self.vision_engine.peace_latched and (now_time - self.last_peace_trigger_time) > 2.0:
                                        self.last_peace_trigger_time = now_time
                                        self.vision_engine.peace_latched = True
                                        self.global_cooldown_until = now_time + 1.0
                                        self._toggle_voice_note_action(show_window=False)
                                    elif is_peace and self.vision_engine.peace_latched:
                                        state_msg = "BACKGROUND MIC ON" if self.voice_notes.is_listening else "MIC STOPPED"
                                        self.direction_banner_text = f"{state_msg} (RELEASE PEACE SIGN)"
                                    else:
                                        self.peace_hold_start = 0.0

                                    thumb_hold_req = min(self.THUMB_HOLD_DURATION, 0.65) if palm_scale_now < 0.115 else self.THUMB_HOLD_DURATION
                                    if is_thumbs_up and not self.vision_engine.thumb_latched and (now_time - self.last_thumb_trigger_time) > 2.0:
                                        if self.thumb_hold_start == 0.0:
                                            self.thumb_hold_start = now_time
                                        else:
                                            held_t = now_time - self.thumb_hold_start
                                            rem_t = max(0.0, thumb_hold_req - held_t)
                                            mode_lbl = "EXIT SLIDESHOW" if self.os_dispatcher.slideshow_active else "ENTER SLIDESHOW"
                                            self.direction_banner_text = f"HOLD THUMBS UP TO {mode_lbl} ({rem_t:.1f}s)"
                                            if held_t >= thumb_hold_req:
                                                self.last_thumb_trigger_time = now_time
                                                self.thumb_hold_start = 0.0
                                                self.vision_engine.thumb_latched = True
                                                self.global_cooldown_until = now_time + 1.2
                                                res_str = self.os_dispatcher.execute_toggle_slideshow()
                                                self._update_telemetry_card(
                                                    "Right Swipe", 98.8,
                                                    custom_action=res_str,
                                                    custom_key="👍 Esc" if not self.os_dispatcher.slideshow_active else "👍 Fullscreen"
                                                )
                                                self.live_gesture_title.configure(text=f"Thumbs Up ({'Slideshow' if self.os_dispatcher.slideshow_active else 'Exit'})")
                                    elif is_thumbs_up and self.vision_engine.thumb_latched:
                                        self.direction_banner_text = "SLIDESHOW TOGGLED (RELEASE THUMBS UP)"
                                    else:
                                        self.thumb_hold_start = 0.0

                    time_since_draw = now_time - self.last_draw_time
                    open_palm_enabled = gesture_states.get("Open Palm", True)
                    is_open_palm = (
                        open_palm_enabled and
                        in_presenter_roi and
                        abs(norm_vel_x) < 0.90 and
                        time_since_draw > 1.2 and
                        self.vision_engine.is_strict_open_palm(
                            self.cached_landmarks,
                            zoom_active=(self.zoom_controller.state not in (TabletPinchZoomController.STATE_LOCKED, TabletPinchZoomController.STATE_IDLE))
                        )
                    )
                    if is_open_palm and recognition_on:
                        self.draw_arm_start = 0.0
                        if not self._palm_ink_anchored_this_hold:
                            self._palm_ink_anchored_this_hold = True
                            self._anchor_ink_to_slide(self.slide_tracker.current_slide, clear_after=True)

                    if is_open_palm and (now_time - self.last_palm_toggle_time) > 2.0:
                        if self.palm_hold_start == 0.0:
                            self.palm_hold_start = now_time
                        else:
                            held_sec = now_time - self.palm_hold_start
                            if held_sec >= 0.25:
                                rem = max(0.0, self.PALM_HOLD_DURATION - held_sec)
                                action_word = "PAUSE" if recognition_on else "RESUME"
                                self.direction_banner_text = f"HOLD OPEN PALM TO {action_word} ({rem:.1f}s)"
                            if held_sec >= self.PALM_HOLD_DURATION:
                                self.toggle_engine()
                                recognition_on = bool(self.config.get("recognition_enabled", True))
                                state_str = "Engine Resumed (ON)" if recognition_on else "Engine Paused (OFF)"
                                self._update_telemetry_card(
                                    "Open Palm", 98.5,
                                    custom_action=state_str,
                                    custom_key="⏸ Engine Toggle"
                                )
                                self.last_palm_toggle_time = now_time
                                self.palm_hold_start = 0.0
                                self._palm_ink_anchored_this_hold = False
                                self.global_cooldown_until = now_time + 1.0
                    else:
                        self.palm_hold_start = 0.0
                        self._palm_ink_anchored_this_hold = False

                self._log_60s_telemetry_sample(measured_cam_fps, mean_lat)

                roi_status_str = "ON" if roi_enabled else "OFF"
                zoom_footer_str = self.zoom_controller.state if self.zoom_controller.unlocked else "LOCKED"
                self.cam_txt.configure(text=f"CAM ACTIVE ({measured_cam_fps:.1f} FPS)")
                self.fps_footer_lbl.configure(
                    text=f"FPS: {measured_cam_fps:.1f} | LAT: {mean_lat:.1f} ms | ROI: {roi_status_str} | ZOOM: {zoom_footer_str}"
                )
                if hasattr(self, "live_lat_badge"):
                    self.live_lat_badge.configure(text=f"Pipeline Latency: {mean_lat:.1f} ms")

                if is_live_tab and display_frame is not None:
                    if not recognition_on and self.palm_hold_start == 0.0:
                        overlay_text = "ENGINE PAUSED (HOLD OPEN PALM TO RESUME)"
                    else:
                        overlay_text = self.direction_banner_text

                    if hand_detected and self.cached_second_hand_ignored and not overlay_text.endswith("2ND HAND IGNORED)"):
                        overlay_text = f"{overlay_text}  [2ND HAND IGNORED]"

                    if not recognition_on:
                        overlay_color = (60, 60, 235)
                    elif hand_detected and not in_presenter_roi:
                        overlay_color = (0, 165, 255)
                    elif hand_detected and self.cached_second_hand_ignored:
                        overlay_color = (0, 200, 255)
                    else:
                        overlay_color = (50, 235, 50)

                    cv2.putText(
                        display_frame, overlay_text, (16, 36),
                        cv2.FONT_HERSHEY_DUPLEX, 0.74, overlay_color, 2, cv2.LINE_AA
                    )
                    rgb_display = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
                    pil_img = Image.fromarray(rgb_display)
                    self.tk_video_img = ImageTk.PhotoImage(image=pil_img)
                    self.video_label.configure(image=self.tk_video_img)
        except Exception as e:
            print(f"[WARN] Non-fatal loop recovery: {e}")

        self.root.after(8, self.update_loop)

    def on_close(self):
        try:
            self._stop_manual_animation_loop()
            self.spotlight_overlay.set_enabled(False)
            self.voice_notes.stop_continuous_listening()
            self.async_tracker.close()
            self.cam_stream.release()
        except Exception:
            pass
        self.root.destroy()


def main():
    root = tk.Tk()
    app = WaveDesktopApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()