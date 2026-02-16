import base64
import json
import os
import queue
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import websocket
from dotenv import load_dotenv
from openai_tts import OpenAITTSSpeaker
from PyQt5 import QtCore, QtGui, QtWidgets
try:
    import mediapipe as mp
except ImportError:
    mp = None

SCRIPT_DIR = Path(__file__).resolve().parent
LOCAL_ENV_PATH = SCRIPT_DIR / ".env"
if LOCAL_ENV_PATH.exists():
    load_dotenv(dotenv_path=LOCAL_ENV_PATH)
else:
    load_dotenv()


DEFAULT_MODEL = os.environ.get("MODEL", "gpt-realtime")
DEFAULT_SOURCE = os.environ.get("SOURCE", "0")
DEFAULT_FPS = float(os.environ.get("FPS", "1"))
DEFAULT_WINDOW = int(os.environ.get("WINDOW", "4"))
DEFAULT_DETAIL = os.environ.get("DETAIL", "auto")
DEFAULT_JPEG_QUALITY = int(os.environ.get("JPEG_QUALITY", "75"))
DEFAULT_SAVE_FRAMES = os.environ.get("SAVE_FRAMES", "1") not in ("0", "false", "False")
DEFAULT_SAVE_DIR = os.environ.get("SAVE_DIR", "captures")
DEFAULT_MODEL_FRAME_WIDTH = int(os.environ.get("MODEL_FRAME_WIDTH", "244"))
DEFAULT_MODEL_FRAME_HEIGHT = int(os.environ.get("MODEL_FRAME_HEIGHT", "144"))
DEFAULT_SENTENCE_MODEL = os.environ.get("SENTENCE_MODEL", "gpt-4o-mini")
DEFAULT_SENTENCE_MIN_CAPTIONS = max(1, int(os.environ.get("SENTENCE_MIN_CAPTIONS", "3")))
DEFAULT_SENTENCE_MAX_WAIT = max(0.2, float(os.environ.get("SENTENCE_MAX_WAIT", "2.0")))
DEFAULT_NO_HAND_CLEAR_SECONDS = max(0.2, float(os.environ.get("NO_HAND_CLEAR_SECONDS", "0.8")))
DEFAULT_TTS_ENABLED = os.environ.get("TTS_ENABLED", "1") not in ("0", "false", "False")
DEFAULT_TTS_MODEL = os.environ.get("TTS_MODEL", "tts-1")
DEFAULT_TTS_VOICE = os.environ.get("TTS_VOICE", "shimmer")
DEFAULT_TTS_COOLDOWN = max(0.2, float(os.environ.get("TTS_COOLDOWN", "1.2")))


OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "....................")
DEFAULT_PROMPT_TEXT = os.environ.get(
    "PROMPT_TEXT",
    (
        "Caption only ASL hand gestures. "
        "Ignore background, face, clothing, objects, and any non-hand cues. "
        "The camera typically shows one or two hands signing in front of the signer. "
        "Use the most likely English gloss, 2-3 words. "
        "When at least one hand is visible, always return your best guess and never return empty. "
        "Return an empty string only if no hands are visible. "
        "Do not add any extra commentary."
    ),
)

DEFAULT_INSTRUCTIONS = os.environ.get(
    "INSTRUCTIONS",
    (
        "You are a precise ASL captioning assistant for a Deaf viewer. "
        "Given a short sequence of frames, focus only on the hand gestures. "
        "Ignore background, face, clothing, objects, and any non-hand cues. "
        "Assume the signer is centered and one or both hands may be visible. "
        "Keep it to 2-3 words when possible and use a short English gloss. "
        "Never invent details, never add extra commentary, and do not include punctuation "
        "or any prefix like 'CC:'. "
        "If at least one hand is visible, output your best guess and do not output an empty string. "
        "Output an empty string only when no hands are visible."
    ),
)

DEFAULT_SENTENCE_PROMPT = os.environ.get(
    "SENTENCE_PROMPT",
    (
        "You convert ASL gloss words into corrected English text. "
        "Return only corrected text, with no explanation and no quotes. "
        "If input is non-empty, return the best corrected text and do not return empty."
    ),
)


def parse_source(value):
    if isinstance(value, int):
        return value
    try:
        return int(value)
    except (TypeError, ValueError):
        return value


def encode_frame_jpeg(frame, quality):
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return None
    return base64.b64encode(buf.tobytes()).decode("ascii")


def resize_for_model(frame, width, height):
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


def extract_text_from_response(event):
    response = event.get("response", {})
    outputs = response.get("output", []) or []
    texts = []
    for item in outputs:
        if item.get("type") == "message":
            for part in item.get("content", []) or []:
                if part.get("type") in ("output_text", "text") and part.get("text"):
                    texts.append(part["text"])
        elif item.get("type") == "output_text" and item.get("text"):
            texts.append(item["text"])
    return " ".join(texts).strip()


def normalize_asl_caption(text):
    cleaned = re.sub(r"[_-]+", " ", str(text or ""))
    cleaned = re.sub(r"[^\w\s]+", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def extract_text_from_chat_completion(payload):
    choices = payload.get("choices", []) or []
    if not choices:
        return ""
    message = choices[0].get("message", {}) or {}
    content = message.get("content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text" and part.get("text"):
                parts.append(part["text"])
        return " ".join(parts).strip()
    return ""


def is_confused_llm_reply(text):
    lowered = (text or "").strip().lower()
    if not lowered:
        return True
    confusion_prefixes = (
        "sorry",
        "i'm sorry",
        "i am sorry",
        "i cannot",
        "i can't",
        "i can not",
        "unable",
        "not enough",
        "unclear",
    )
    return any(lowered.startswith(prefix) for prefix in confusion_prefixes)


def request_sentence_correction(api_key, model, prompt, raw_text, debug=False):
    raw_text = normalize_asl_caption(raw_text)
    if not raw_text:
        return ""
    if not api_key or not model:
        return raw_text

    body = {
        "model": model,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": raw_text},
        ],
    }
    data = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=data,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=8) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        if debug:
            print(f"[sentence-llm] request failed: {exc}", flush=True)
        return raw_text

    text = normalize_asl_caption(extract_text_from_chat_completion(payload))
    if is_confused_llm_reply(text):
        return raw_text
    return text or raw_text


def sanitize_filename(text, max_len=80):
    if not text:
        return "no_caption"
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", str(text)).strip("_")
    if not safe:
        safe = "no_caption"
    if len(safe) > max_len:
        safe = safe[:max_len].rstrip("_")
    return safe


def save_frames(frames, caption, ts, save_dir):
    if not frames:
        return 0
    os.makedirs(save_dir, exist_ok=True)
    stamp = datetime.fromtimestamp(ts).strftime("%Y%m%d_%H%M%S_%f")
    safe_caption = sanitize_filename(caption)
    saved = 0
    for idx, frame in enumerate(frames, start=1):
        filename = f"{stamp}_{safe_caption}_{idx:02d}.jpg"
        path = os.path.join(save_dir, filename)
        if cv2.imwrite(path, frame):
            saved += 1
    return saved


@dataclass
class StreamConfig:
    api_key: str
    model: str
    source: str
    fps: float
    window: int
    detail: str
    jpeg_quality: int
    save_frames: bool
    save_dir: str
    model_width: int
    model_height: int
    prompt_text: str
    instructions: str
    sentence_model: str
    sentence_prompt: str
    sentence_min_captions: int
    sentence_max_wait: float
    tts_enabled: bool
    tts_model: str
    tts_voice: str
    tts_cooldown: float
    debug: bool = False


class RealtimeVLMClient:
    def __init__(self, model, instructions, detail, prompt_text, api_key, debug=False):
        self.model = model
        self.instructions = instructions
        self.detail = detail
        self.prompt_text = prompt_text
        self.api_key = api_key
        self.debug = debug

        self.caption_queue = queue.Queue()
        self.connected = threading.Event()
        self.ready = threading.Event()
        self.inflight = threading.Event()
        self.last_error = ""
        self.last_event = ""

        self._partial_text = ""
        self._lock = threading.Lock()

        url = f"wss://api.openai.com/v1/realtime?model={self.model}"
        headers = [
            f"Authorization: Bearer {self.api_key}",
            "OpenAI-Beta: realtime=v1",
        ]
        self.ws = websocket.WebSocketApp(
            url,
            header=headers,
            on_open=self._on_open,
            on_message=self._on_message,
            on_error=self._on_error,
            on_close=self._on_close,
        )
        self.thread = threading.Thread(target=self.ws.run_forever, daemon=True)

    def _log(self, message):
        if self.debug:
            print(message, flush=True)

    def start(self):
        self.thread.start()
        return self.connected.wait(timeout=10)

    def close(self):
        try:
            self.ws.close()
        finally:
            if self.thread.is_alive():
                self.thread.join(timeout=2)

    def send_event(self, event):
        if not self.ws.sock or not self.ws.sock.connected:
            self._log("[realtime] socket not connected; dropping event")
            return
        self.ws.send(json.dumps(event))

    def send_images(self, images_b64):
        if self.inflight.is_set() or self.last_error:
            return False

        content = []
        if self.prompt_text:
            content.append({"type": "input_text", "text": self.prompt_text})
        for image_b64 in images_b64:
            content.append(
                {
                    "type": "input_image",
                    "image_url": f"data:image/jpeg;base64,{image_b64}",
                    "detail": self.detail,
                }
            )

        event = {
            "type": "conversation.item.create",
            "item": {"type": "message", "role": "user", "content": content},
        }
        self.send_event(event)
        self.send_event({"type": "response.create"})
        self.inflight.set()
        self._log(f"[realtime] sent {len(images_b64)} frame(s)")
        return True

    def _on_open(self, _ws):
        self.connected.set()
        self._log("[realtime] connected")
        self.send_event(
            {
                "type": "session.update",
                "session": {
                    "instructions": self.instructions,
                    "modalities": ["text"],
                },
            }
        )

    def _on_message(self, _ws, message):
        try:
            data = json.loads(message)
        except json.JSONDecodeError:
            return

        event_type = data.get("type")
        self.last_event = event_type or ""

        if event_type and event_type.endswith("error"):
            self.last_error = data.get("message", "") or json.dumps(data)
            self.inflight.clear()
            self._log(f"[realtime] error: {self.last_error}")
            return

        if event_type in ("session.created", "session.updated"):
            self.ready.set()
            return

        if event_type == "response.output_text.delta":
            delta = data.get("delta") or data.get("text") or ""
            if delta:
                with self._lock:
                    self._partial_text += delta
            return

        if event_type == "response.done":
            text = extract_text_from_response(data)
            with self._lock:
                if not text and self._partial_text:
                    text = self._partial_text
                self._partial_text = ""
            self.inflight.clear()
            if text:
                self.caption_queue.put(text)

    def _on_error(self, _ws, error):
        self.last_error = str(error)
        self.inflight.clear()
        self._log(f"[realtime] socket error: {self.last_error}")

    def _on_close(self, _ws, _status_code, _msg):
        self.inflight.clear()
        self._log("[realtime] socket closed")


class RealtimeStreamWorker(QtCore.QThread):
    frame_ready = QtCore.pyqtSignal(QtGui.QImage)
    caption_ready = QtCore.pyqtSignal(str)
    sentence_ready = QtCore.pyqtSignal(str)
    status_ready = QtCore.pyqtSignal(str)
    stats_ready = QtCore.pyqtSignal(int, int, int)
    error_ready = QtCore.pyqtSignal(str)
    log_ready = QtCore.pyqtSignal(str)

    def __init__(self, config):
        super().__init__()
        self.config = config
        self._running = True

    def stop(self):
        self._running = False

    def _emit_status(self, client):
        if client.last_error:
            status = "ERROR"
        elif client.inflight.is_set():
            status = "INFLIGHT"
        elif client.ready.is_set():
            status = "READY"
        else:
            status = "CONNECTING"
        self.status_ready.emit(status)
        return status

    def _to_qimage(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, c = rgb.shape
        img = QtGui.QImage(rgb.data, w, h, c * w, QtGui.QImage.Format_RGB888)
        return img.copy()

    def run(self):
        if not self.config.api_key:
            self.error_ready.emit("Missing API key. Add it in the GUI field or .env file.")
            self.status_ready.emit("ERROR")
            return

        source = parse_source(self.config.source)
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            self.error_ready.emit(f"Unable to open source: {self.config.source}")
            self.status_ready.emit("ERROR")
            return

        client = RealtimeVLMClient(
            model=self.config.model,
            instructions=self.config.instructions,
            detail=self.config.detail,
            prompt_text=self.config.prompt_text,
            api_key=self.config.api_key,
            debug=self.config.debug,
        )

        self.status_ready.emit("CONNECTING")
        if not client.start():
            cap.release()
            self.error_ready.emit("Failed to connect to Realtime API.")
            self.status_ready.emit("ERROR")
            return
        speaker = OpenAITTSSpeaker(
            api_key=self.config.api_key,
            model=self.config.tts_model,
            voice=self.config.tts_voice,
            cooldown_sec=self.config.tts_cooldown,
            debug=self.config.debug,
        )
        tts_enabled = bool(self.config.tts_enabled)
        if tts_enabled and not speaker.start():
            self.log_ready.emit(f"TTS disabled: {speaker.reason}")
            tts_enabled = False

        interval = 1.0 / max(self.config.fps, 0.01)
        last_time = 0.0
        b64_buffer = deque(maxlen=max(self.config.window, 1))
        frame_buffer = deque(maxlen=max(self.config.window, 1))
        hand_buffer = deque(maxlen=max(self.config.window, 1))
        pending_window_has_hands = deque()
        pending_save_batches = deque()
        hands_detector = None
        if mp is not None:
            hands_detector = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=2,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        else:
            self.log_ready.emit("mediapipe not available; cannot enforce no-hand empty-caption rule.")

        sent_windows = 0
        captions = 0
        saved_frames = 0
        last_status = ""
        last_sentence = None
        last_caption = ""
        last_hand_seen_at = 0.0

        sentence_input_queue = queue.Queue()
        sentence_output_queue = queue.Queue()
        sentence_stop = threading.Event()
        sentence_stop_token = object()

        def sentence_loop():
            history = []
            pending_count = 0
            last_request_time = time.time()
            while not sentence_stop.is_set():
                item = None
                try:
                    item = sentence_input_queue.get(timeout=0.2)
                except queue.Empty:
                    pass
                if item is sentence_stop_token:
                    break
                if isinstance(item, str):
                    normalized = normalize_asl_caption(item)
                    if normalized:
                        history.append(normalized)
                        pending_count += 1

                now = time.time()
                if pending_count <= 0:
                    continue
                should_send = pending_count >= max(1, int(self.config.sentence_min_captions))
                if not should_send and (now - last_request_time) >= max(0.2, float(self.config.sentence_max_wait)):
                    should_send = True
                if not should_send:
                    continue

                joined_text = " ".join(history).strip()
                corrected = request_sentence_correction(
                    api_key=self.config.api_key,
                    model=self.config.sentence_model,
                    prompt=self.config.sentence_prompt,
                    raw_text=joined_text,
                    debug=self.config.debug,
                )
                sentence_output_queue.put(corrected)
                pending_count = 0
                last_request_time = now

        sentence_thread = threading.Thread(target=sentence_loop, daemon=True)
        sentence_thread.start()

        try:
            while self._running:
                ok, frame = cap.read()
                if not ok:
                    self.error_ready.emit("Camera stream ended or failed to read frame.")
                    break

                now = time.time()
                if now - last_time >= interval:
                    last_time = now
                    resized = resize_for_model(frame, self.config.model_width, self.config.model_height)
                    image_b64 = encode_frame_jpeg(resized, self.config.jpeg_quality)
                    has_hands = True
                    if hands_detector is not None:
                        hand_results = hands_detector.process(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
                        has_hands = bool(hand_results.multi_hand_landmarks)
                    hand_buffer.append(has_hands)
                    if has_hands:
                        last_hand_seen_at = now
                    if image_b64:
                        b64_buffer.append(image_b64)
                        frame_buffer.append(resized)

                    if len(b64_buffer) == b64_buffer.maxlen and client.ready.is_set():
                        window_has_hands = any(hand_buffer)
                        if window_has_hands and client.send_images(list(b64_buffer)):
                            sent_windows += 1
                            pending_window_has_hands.append(window_has_hands)
                            if self.config.save_frames:
                                pending_save_batches.append((list(frame_buffer), now))
                            self.stats_ready.emit(sent_windows, captions, saved_frames)

                try:
                    while True:
                        new_caption = normalize_asl_caption(client.caption_queue.get_nowait())
                        window_has_hands = pending_window_has_hands.popleft() if pending_window_has_hands else True
                        if not new_caption:
                            if not window_has_hands:
                                continue
                            new_caption = last_caption or "UNKNOWN_SIGN"
                        captions += 1
                        last_caption = new_caption
                        if tts_enabled:
                            speaker.enqueue(new_caption)
                        self.caption_ready.emit(new_caption)
                        sentence_input_queue.put(new_caption)
                        if self.config.save_frames and pending_save_batches:
                            frames_to_save, sent_ts = pending_save_batches.popleft()
                            saved_frames += save_frames(
                                frames_to_save,
                                new_caption,
                                sent_ts or time.time(),
                                self.config.save_dir,
                            )
                        self.stats_ready.emit(sent_windows, captions, saved_frames)
                except queue.Empty:
                    pass

                try:
                    while True:
                        corrected_sentence = sentence_output_queue.get_nowait()
                        if corrected_sentence == last_sentence:
                            continue
                        self.sentence_ready.emit(corrected_sentence)
                        last_sentence = corrected_sentence
                except queue.Empty:
                    pass

                status = self._emit_status(client)
                if status != last_status:
                    self.log_ready.emit(f"Status changed to {status}")
                    last_status = status
                if client.last_error:
                    self.error_ready.emit(client.last_error)

                no_hands_too_long = (
                    last_caption
                    and last_hand_seen_at > 0
                    and (time.time() - last_hand_seen_at) >= DEFAULT_NO_HAND_CLEAR_SECONDS
                )
                if no_hands_too_long:
                    last_caption = ""
                    self.caption_ready.emit("")

                self.frame_ready.emit(self._to_qimage(frame))
                self.msleep(5)
        finally:
            sentence_stop.set()
            sentence_input_queue.put(sentence_stop_token)
            if sentence_thread.is_alive():
                sentence_thread.join(timeout=2)
            cap.release()
            if hands_detector is not None:
                hands_detector.close()
            speaker.close()
            client.close()
            self.status_ready.emit("STOPPED")
            self.log_ready.emit("Stream stopped")


class MainWindow(QtWidgets.QMainWindow):
    STATUS_COLORS = {
        "CONNECTING": "#f4c95d",
        "READY": "#4cc38a",
        "INFLIGHT": "#5aa8ff",
        "ERROR": "#ff6b6b",
        "STOPPED": "#8f9bb3",
    }

    def __init__(self):
        super().__init__()
        self.worker = None
        self.last_pixmap = None
        self._build_ui()
        self._apply_styles()
        self._bind_defaults()

    def _build_ui(self):
        self.setWindowTitle("Realtime ASL Caption Studio (OpenAI VLM)")
        self.resize(1400, 860)

        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root = QtWidgets.QVBoxLayout(central)
        root.setContentsMargins(18, 18, 18, 18)
        root.setSpacing(14)

        title = QtWidgets.QLabel("Realtime ASL Caption Studio")
        title.setObjectName("title")
        subtitle = QtWidgets.QLabel("OpenAI Realtime VLM with live captioning and frame-save tracking")
        subtitle.setObjectName("subtitle")
        root.addWidget(title)
        root.addWidget(subtitle)

        body = QtWidgets.QHBoxLayout()
        body.setSpacing(14)
        root.addLayout(body)

        self.video_card = QtWidgets.QFrame()
        self.video_card.setObjectName("videoCard")
        video_layout = QtWidgets.QVBoxLayout(self.video_card)
        video_layout.setContentsMargins(14, 14, 14, 14)
        video_layout.setSpacing(12)

        self.video_label = QtWidgets.QLabel("Camera preview will appear here")
        self.video_label.setObjectName("video")
        self.video_label.setMinimumSize(900, 540)
        self.video_label.setAlignment(QtCore.Qt.AlignCenter)

        caption_title = QtWidgets.QLabel("LIVE CAPTION")
        caption_title.setObjectName("sectionTitle")
        self.caption_label = QtWidgets.QLabel("...")
        self.caption_label.setObjectName("caption")
        self.caption_label.setWordWrap(True)
        self.caption_label.setMinimumHeight(90)
        sentence_title = QtWidgets.QLabel("SENTENCE CONSTRUCTION")
        sentence_title.setObjectName("sectionTitle")
        self.sentence_label = QtWidgets.QLabel("")
        self.sentence_label.setObjectName("sentence")
        self.sentence_label.setWordWrap(True)
        self.sentence_label.setMinimumHeight(90)

        video_layout.addWidget(self.video_label, 1)
        video_layout.addWidget(caption_title)
        video_layout.addWidget(self.caption_label)
        video_layout.addWidget(sentence_title)
        video_layout.addWidget(self.sentence_label)
        body.addWidget(self.video_card, 3)

        self.side_card = QtWidgets.QFrame()
        self.side_card.setObjectName("sideCard")
        side_layout = QtWidgets.QVBoxLayout(self.side_card)
        side_layout.setContentsMargins(14, 14, 14, 14)
        side_layout.setSpacing(10)

        self.status_badge = QtWidgets.QLabel("STOPPED")
        self.status_badge.setObjectName("statusBadge")
        self.status_badge.setAlignment(QtCore.Qt.AlignCenter)

        stats_row = QtWidgets.QHBoxLayout()
        stats_row.setSpacing(8)
        self.sent_card, self.sent_value = self._make_stat_card("Sent", "0")
        self.captions_card, self.captions_value = self._make_stat_card("Captions", "0")
        self.saved_card, self.saved_value = self._make_stat_card("Saved", "0")
        stats_row.addWidget(self.sent_card)
        stats_row.addWidget(self.captions_card)
        stats_row.addWidget(self.saved_card)

        side_layout.addWidget(self.status_badge)
        side_layout.addLayout(stats_row)

        form = QtWidgets.QFormLayout()
        form.setLabelAlignment(QtCore.Qt.AlignRight)
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(8)

        self.source_edit = QtWidgets.QLineEdit()
        self.api_key_edit = QtWidgets.QLineEdit()
        self.api_key_edit.setEchoMode(QtWidgets.QLineEdit.Password)
        self.api_key_edit.setPlaceholderText("sk-...")
        self.model_edit = QtWidgets.QLineEdit()
        self.detail_combo = QtWidgets.QComboBox()
        self.detail_combo.addItems(["low", "auto", "high"])
        self.fps_spin = QtWidgets.QDoubleSpinBox()
        self.fps_spin.setDecimals(2)
        self.fps_spin.setRange(0.1, 60.0)
        self.window_spin = QtWidgets.QSpinBox()
        self.window_spin.setRange(1, 32)
        self.jpeg_spin = QtWidgets.QSpinBox()
        self.jpeg_spin.setRange(30, 100)
        self.save_check = QtWidgets.QCheckBox("Save sent frames with matched caption")
        self.save_dir_edit = QtWidgets.QLineEdit()
        self.save_dir_btn = QtWidgets.QPushButton("Browse")
        save_dir_row = QtWidgets.QHBoxLayout()
        save_dir_row.setSpacing(6)
        save_dir_row.addWidget(self.save_dir_edit, 1)
        save_dir_row.addWidget(self.save_dir_btn)

        self.prompt_edit = QtWidgets.QTextEdit()
        self.prompt_edit.setMinimumHeight(90)
        self.instructions_edit = QtWidgets.QTextEdit()
        self.instructions_edit.setMinimumHeight(130)
        self.sentence_model_edit = QtWidgets.QLineEdit()
        self.sentence_prompt_edit = QtWidgets.QTextEdit()
        self.sentence_prompt_edit.setMinimumHeight(110)
        self.sentence_min_captions_spin = QtWidgets.QSpinBox()
        self.sentence_min_captions_spin.setRange(1, 20)
        self.sentence_max_wait_spin = QtWidgets.QDoubleSpinBox()
        self.sentence_max_wait_spin.setRange(0.2, 30.0)
        self.sentence_max_wait_spin.setDecimals(1)

        form.addRow("OpenAI API key", self.api_key_edit)
        form.addRow("Source", self.source_edit)
        form.addRow("Model", self.model_edit)
        form.addRow("Detail", self.detail_combo)
        form.addRow("FPS", self.fps_spin)
        form.addRow("Window", self.window_spin)
        form.addRow("JPEG", self.jpeg_spin)
        form.addRow("Saving", self.save_check)
        form.addRow("Save dir", save_dir_row)
        form.addRow("Prompt", self.prompt_edit)
        form.addRow("Instructions", self.instructions_edit)
        form.addRow("Sentence model", self.sentence_model_edit)
        form.addRow("Sentence prompt", self.sentence_prompt_edit)
        form.addRow("Sentence min captions", self.sentence_min_captions_spin)
        form.addRow("Sentence max wait (s)", self.sentence_max_wait_spin)
        side_layout.addLayout(form)

        button_row = QtWidgets.QHBoxLayout()
        button_row.setSpacing(8)
        self.start_btn = QtWidgets.QPushButton("Start Stream")
        self.stop_btn = QtWidgets.QPushButton("Stop")
        self.stop_btn.setEnabled(False)
        button_row.addWidget(self.start_btn)
        button_row.addWidget(self.stop_btn)
        side_layout.addLayout(button_row)

        log_title = QtWidgets.QLabel("LOG")
        log_title.setObjectName("sectionTitle")
        self.log_output = QtWidgets.QTextEdit()
        self.log_output.setReadOnly(True)
        self.log_output.setMinimumHeight(160)
        side_layout.addWidget(log_title)
        side_layout.addWidget(self.log_output, 1)
        body.addWidget(self.side_card, 2)

        self.start_btn.clicked.connect(self.start_stream)
        self.stop_btn.clicked.connect(self.stop_stream)
        self.save_dir_btn.clicked.connect(self.pick_save_dir)

    def _make_stat_card(self, label, value):
        box = QtWidgets.QFrame()
        box.setObjectName("statCard")
        layout = QtWidgets.QVBoxLayout(box)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(2)
        label_w = QtWidgets.QLabel(label)
        label_w.setObjectName("statLabel")
        value_w = QtWidgets.QLabel(value)
        value_w.setObjectName("statValue")
        layout.addWidget(label_w, alignment=QtCore.Qt.AlignCenter)
        layout.addWidget(value_w, alignment=QtCore.Qt.AlignCenter)
        return box, value_w

    def _apply_styles(self):
        self.setStyleSheet(
            """
            QMainWindow, QWidget {
                background: #0f172a;
                color: #d8e1ee;
                font-family: "Segoe UI Variable Text", "Segoe UI", sans-serif;
            }
            QLabel#title {
                color: #f8fafc;
                font-size: 30px;
                font-weight: 700;
                letter-spacing: 1px;
            }
            QLabel#subtitle {
                color: #93a5bf;
                font-size: 13px;
                margin-bottom: 4px;
            }
            QFrame#videoCard, QFrame#sideCard {
                border-radius: 16px;
                border: 1px solid #263244;
                background: qlineargradient(
                    spread:pad, x1:0, y1:0, x2:1, y2:1,
                    stop:0 #111b2e, stop:1 #17253a
                );
            }
            QLabel#video {
                border-radius: 14px;
                border: 1px solid #2e3f59;
                background: #0a1220;
                color: #6f86a6;
                font-size: 18px;
            }
            QLabel#sectionTitle {
                color: #8aa2c6;
                font-size: 11px;
                letter-spacing: 1.5px;
                font-weight: 700;
            }
            QLabel#caption {
                border-radius: 12px;
                padding: 12px;
                background: #0b1220;
                border: 1px solid #2e3f59;
                color: #e2f5ee;
                font-size: 24px;
                font-weight: 700;
            }
            QLabel#sentence {
                border-radius: 12px;
                padding: 12px;
                background: #0b1220;
                border: 1px solid #2e3f59;
                color: #fef3c7;
                font-size: 20px;
                font-weight: 600;
            }
            QLabel#statusBadge {
                border-radius: 11px;
                padding: 8px;
                font-size: 12px;
                font-weight: 700;
                color: #081320;
                background: #8f9bb3;
            }
            QFrame#statCard {
                border-radius: 10px;
                background: #0b1220;
                border: 1px solid #2a3a52;
            }
            QLabel#statLabel {
                color: #8aa2c6;
                font-size: 11px;
                font-weight: 600;
            }
            QLabel#statValue {
                color: #f1f6ff;
                font-size: 20px;
                font-weight: 700;
            }
            QLineEdit, QTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {
                background: #0b1220;
                color: #e1e8f4;
                border: 1px solid #31425d;
                border-radius: 8px;
                padding: 6px;
            }
            QPushButton {
                border-radius: 10px;
                padding: 8px 12px;
                border: 1px solid #375173;
                background: #14304f;
                color: #e6f4ff;
                font-weight: 700;
            }
            QPushButton:hover {
                background: #19406a;
            }
            QPushButton:disabled {
                background: #1d2a3b;
                border-color: #2b3a4f;
                color: #7789a5;
            }
            QCheckBox {
                color: #d8e1ee;
            }
            """
        )

    def _bind_defaults(self):
        self.api_key_edit.setText((OPENAI_API_KEY or "").strip())
        self.source_edit.setText(str(DEFAULT_SOURCE))
        self.model_edit.setText(DEFAULT_MODEL)
        self.fps_spin.setValue(DEFAULT_FPS)
        self.window_spin.setValue(DEFAULT_WINDOW)
        self.jpeg_spin.setValue(DEFAULT_JPEG_QUALITY)
        idx = self.detail_combo.findText(DEFAULT_DETAIL)
        self.detail_combo.setCurrentIndex(idx if idx >= 0 else 1)
        self.save_check.setChecked(DEFAULT_SAVE_FRAMES)
        self.save_dir_edit.setText(DEFAULT_SAVE_DIR)
        self.prompt_edit.setPlainText(DEFAULT_PROMPT_TEXT)
        self.instructions_edit.setPlainText(DEFAULT_INSTRUCTIONS)
        self.sentence_model_edit.setText(DEFAULT_SENTENCE_MODEL)
        self.sentence_prompt_edit.setPlainText(DEFAULT_SENTENCE_PROMPT)
        self.sentence_min_captions_spin.setValue(DEFAULT_SENTENCE_MIN_CAPTIONS)
        self.sentence_max_wait_spin.setValue(DEFAULT_SENTENCE_MAX_WAIT)

    def _set_status(self, status):
        color = self.STATUS_COLORS.get(status, "#8f9bb3")
        self.status_badge.setText(status)
        self.status_badge.setStyleSheet(
            f"border-radius: 11px; padding: 8px; font-size: 12px; font-weight: 700; color: #081320; background: {color};"
        )

    def _append_log(self, text):
        stamp = datetime.now().strftime("%H:%M:%S")
        self.log_output.append(f"[{stamp}] {text}")

    def _current_config(self):
        api_key = self.api_key_edit.text().strip() or (OPENAI_API_KEY or "").strip()
        return StreamConfig(
            api_key=api_key,
            model=self.model_edit.text().strip() or DEFAULT_MODEL,
            source=self.source_edit.text().strip() or "0",
            fps=float(self.fps_spin.value()),
            window=int(self.window_spin.value()),
            detail=self.detail_combo.currentText().strip(),
            jpeg_quality=int(self.jpeg_spin.value()),
            save_frames=self.save_check.isChecked(),
            save_dir=self.save_dir_edit.text().strip() or DEFAULT_SAVE_DIR,
            model_width=DEFAULT_MODEL_FRAME_WIDTH,
            model_height=DEFAULT_MODEL_FRAME_HEIGHT,
            prompt_text=self.prompt_edit.toPlainText().strip(),
            instructions=self.instructions_edit.toPlainText().strip(),
            sentence_model=self.sentence_model_edit.text().strip() or DEFAULT_SENTENCE_MODEL,
            sentence_prompt=self.sentence_prompt_edit.toPlainText().strip() or DEFAULT_SENTENCE_PROMPT,
            sentence_min_captions=int(self.sentence_min_captions_spin.value()),
            sentence_max_wait=float(self.sentence_max_wait_spin.value()),
            tts_enabled=DEFAULT_TTS_ENABLED,
            tts_model=DEFAULT_TTS_MODEL,
            tts_voice=DEFAULT_TTS_VOICE,
            tts_cooldown=DEFAULT_TTS_COOLDOWN,
            debug=False,
        )

    def start_stream(self):
        if self.worker and self.worker.isRunning():
            return

        config = self._current_config()
        if not config.api_key:
            QtWidgets.QMessageBox.critical(self, "Missing API key", "Enter OpenAI API key in the GUI field or set OPENAI_API_KEY in .env.")
            return

        self.worker = RealtimeStreamWorker(config)
        self.worker.frame_ready.connect(self.on_frame)
        self.worker.caption_ready.connect(self.on_caption)
        self.worker.sentence_ready.connect(self.on_sentence)
        self.worker.status_ready.connect(self.on_status)
        self.worker.stats_ready.connect(self.on_stats)
        self.worker.error_ready.connect(self.on_error)
        self.worker.log_ready.connect(self._append_log)

        self.sent_value.setText("0")
        self.captions_value.setText("0")
        self.saved_value.setText("0")
        self.caption_label.setText("...")
        self.sentence_label.setText("")

        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self._set_status("CONNECTING")
        self._append_log("Starting stream")
        self.worker.start()

    def stop_stream(self):
        if self.worker:
            self.worker.stop()
            self.worker.wait(3000)
            self.worker = None
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self._set_status("STOPPED")
        self._append_log("Stopped by user")

    def pick_save_dir(self):
        selected = QtWidgets.QFileDialog.getExistingDirectory(self, "Select save directory", self.save_dir_edit.text().strip() or ".")
        if selected:
            self.save_dir_edit.setText(selected)

    def on_frame(self, image):
        pixmap = QtGui.QPixmap.fromImage(image)
        self.last_pixmap = pixmap
        scaled = pixmap.scaled(self.video_label.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)
        self.video_label.setPixmap(scaled)

    def on_caption(self, text):
        self.caption_label.setText(text)

    def on_sentence(self, text):
        self.sentence_label.setText(text or "")

    def on_status(self, status):
        self._set_status(status)

    def on_stats(self, sent_windows, captions, saved_frames):
        self.sent_value.setText(str(sent_windows))
        self.captions_value.setText(str(captions))
        self.saved_value.setText(str(saved_frames))

    def on_error(self, message):
        if message:
            self._append_log(f"Error: {message}")
            self._set_status("ERROR")

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.last_pixmap:
            scaled = self.last_pixmap.scaled(
                self.video_label.size(),
                QtCore.Qt.KeepAspectRatio,
                QtCore.Qt.SmoothTransformation,
            )
            self.video_label.setPixmap(scaled)

    def closeEvent(self, event):
        self.stop_stream()
        super().closeEvent(event)


def main():
    app = QtWidgets.QApplication(sys.argv)
    app.setStyle("Fusion")
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
