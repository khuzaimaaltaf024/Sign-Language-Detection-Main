"""
VLM-based Sign Language Recognizer
Core recognition logic extracted from realtime_vlm_pyqt5.py (no GUI dependencies).
Uses OpenAI Realtime API (WebSocket) for real-time ASL captioning.
"""

import base64
import json
import os
import queue
import re
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2

try:
    import websocket
except ImportError:
    websocket = None

try:
    import mediapipe as mp
except ImportError:
    mp = None

from dotenv import load_dotenv

# ── Load .env ──────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
LOCAL_ENV_PATH = SCRIPT_DIR / ".env"
if LOCAL_ENV_PATH.exists():
    load_dotenv(dotenv_path=LOCAL_ENV_PATH)
else:
    load_dotenv()


# ── Defaults ───────────────────────────────────────────────────────────────
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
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


# ── Helper Functions ───────────────────────────────────────────────────────
def parse_source(value):
    if isinstance(value, int):
        return value
    try:
        return int(value)
    except (TypeError, ValueError):
        return value


def encode_frame_jpeg(frame, quality=75):
    """Encode an OpenCV frame as base64-encoded JPEG."""
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return None
    return base64.b64encode(buf.tobytes()).decode("ascii")


def resize_for_model(frame, width=244, height=144):
    """Resize frame to the dimensions expected by the model."""
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


def extract_text_from_response(event):
    """Extract text from an OpenAI Realtime API response.done event."""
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
    """Normalize an ASL caption: remove punctuation, collapse whitespace."""
    cleaned = re.sub(r"[_-]+", " ", str(text or ""))
    cleaned = re.sub(r"[^\w\s]+", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def extract_text_from_chat_completion(payload):
    """Extract text from an OpenAI Chat Completions API response."""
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
    """Check if the LLM returned a confused/refusal response."""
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
    """Send ASL captions to GPT for sentence correction via the Chat Completions API."""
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
    """Save a batch of frames to disk with caption-based filenames."""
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


# ── StreamConfig ───────────────────────────────────────────────────────────
@dataclass
class StreamConfig:
    """Configuration for the realtime VLM streaming pipeline."""
    api_key: str = ""
    model: str = DEFAULT_MODEL
    source: str = DEFAULT_SOURCE
    fps: float = DEFAULT_FPS
    window: int = DEFAULT_WINDOW
    detail: str = DEFAULT_DETAIL
    jpeg_quality: int = DEFAULT_JPEG_QUALITY
    save_frames: bool = DEFAULT_SAVE_FRAMES
    save_dir: str = DEFAULT_SAVE_DIR
    model_width: int = DEFAULT_MODEL_FRAME_WIDTH
    model_height: int = DEFAULT_MODEL_FRAME_HEIGHT
    prompt_text: str = DEFAULT_PROMPT_TEXT
    instructions: str = DEFAULT_INSTRUCTIONS
    sentence_model: str = DEFAULT_SENTENCE_MODEL
    sentence_prompt: str = DEFAULT_SENTENCE_PROMPT
    sentence_min_captions: int = DEFAULT_SENTENCE_MIN_CAPTIONS
    sentence_max_wait: float = DEFAULT_SENTENCE_MAX_WAIT
    tts_enabled: bool = DEFAULT_TTS_ENABLED
    tts_model: str = DEFAULT_TTS_MODEL
    tts_voice: str = DEFAULT_TTS_VOICE
    tts_cooldown: float = DEFAULT_TTS_COOLDOWN
    debug: bool = False


# ── RealtimeVLMClient ──────────────────────────────────────────────────────
class RealtimeVLMClient:
    """
    OpenAI Realtime API WebSocket client for VLM-based ASL recognition.
    Sends image frames and receives text captions via the Realtime API.
    """

    def __init__(self, model, instructions, detail, prompt_text, api_key, debug=False):
        if websocket is None:
            raise ImportError("websocket-client is required: pip install websocket-client")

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
        """Start the WebSocket connection and wait for handshake."""
        self.thread.start()
        return self.connected.wait(timeout=10)

    def close(self):
        """Close the WebSocket connection."""
        try:
            self.ws.close()
        finally:
            if self.thread.is_alive():
                self.thread.join(timeout=2)

    def send_event(self, event):
        """Send a JSON event to the Realtime API."""
        if not self.ws.sock or not self.ws.sock.connected:
            self._log("[realtime] socket not connected; dropping event")
            return
        self.ws.send(json.dumps(event))

    def send_images(self, images_b64):
        """Send a window of base64-encoded JPEG images for captioning."""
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

    def get_status(self):
        """Return the current connection status string."""
        if self.last_error:
            return "ERROR"
        elif self.inflight.is_set():
            return "INFLIGHT"
        elif self.ready.is_set():
            return "READY"
        else:
            return "CONNECTING"

    # ── WebSocket callbacks ────────────────────────────────────────────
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


# ── Recognition via Chat Completions (single frame) ───────────────────────
def recognize_single_frame(frame_b64, api_key, model="gpt-4o-mini",
                           prompt=None, instructions=None, debug=False):
    """
    Recognize sign language from a single base64-encoded JPEG frame
    using the OpenAI Chat Completions API.
    Returns the recognized text.
    """
    if not prompt:
        prompt = DEFAULT_PROMPT_TEXT
    if not instructions:
        instructions = DEFAULT_INSTRUCTIONS

    body = {
        "model": model,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": instructions},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{frame_b64}",
                            "detail": "auto",
                        },
                    },
                ],
            },
        ],
    }
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=data,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=15) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        if debug:
            print(f"[recognize] request failed: {exc}", flush=True)
        return ""

    text = normalize_asl_caption(extract_text_from_chat_completion(payload))
    if is_confused_llm_reply(text):
        return ""
    return text
