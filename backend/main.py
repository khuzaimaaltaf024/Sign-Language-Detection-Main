"""
FastAPI Backend for Sign Language Recognition
Uses OpenAI VLM (Realtime API + Chat Completions) for ASL recognition.
"""

import asyncio
import base64
import json
import logging
import time
from datetime import datetime

from fastapi import FastAPI, File, UploadFile, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

import cv2
import numpy as np

from config import Settings
from models import RecognitionResponse, HealthResponse
from vlm_recognizer import (
    RealtimeVLMClient,
    StreamConfig,
    encode_frame_jpeg,
    resize_for_model,
    normalize_asl_caption,
    recognize_single_frame,
    OPENAI_API_KEY,
    DEFAULT_MODEL,
    DEFAULT_DETAIL,
    DEFAULT_PROMPT_TEXT,
    DEFAULT_INSTRUCTIONS,
    DEFAULT_MODEL_FRAME_WIDTH,
    DEFAULT_MODEL_FRAME_HEIGHT,
    DEFAULT_JPEG_QUALITY,
)

# ── App Setup ──────────────────────────────────────────────────────────────
settings = Settings()
logging.basicConfig(level=getattr(logging, settings.log_level.upper(), logging.INFO))
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Sign Language Recognition API",
    description="VLM-powered backend for real-time ASL recognition",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

START_TIME = time.time()


# ── Health Check ───────────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(
        status="healthy",
        timestamp=datetime.utcnow(),
        version="2.0.0",
        uptime=time.time() - START_TIME,
    )


@app.get("/")
async def root():
    return {
        "message": "Sign Language VLM API is running",
        "docs": "/docs",
        "redoc": "/redoc",
    }


@app.get("/config")
async def get_config():
    """
    Return backend configuration and supported languages/models.
    """
    return {
        "status": "configured",
        "version": "2.0.0",
        "supported_languages": {"asl": "American Sign Language"},
        "default": "asl",
        "model_type": settings.vlm_model or "gpt-4o",
        "features": {
            "realtime": True,
            "video_upload": False,  # Not yet implemented
            "tts": False            # Not yet implemented
        }
    }


# ── Single-Frame Recognition (REST) ───────────────────────────────────────
@app.post("/recognize/image", response_model=RecognitionResponse)
@app.post("/api/recognize", response_model=RecognitionResponse, include_in_schema=False)
async def recognize_image(file: UploadFile = File(...)):
    """
    Recognize sign language from an uploaded image using OpenAI Chat Completions.
    """
    api_key = settings.openai_api_key or OPENAI_API_KEY
    if not api_key:
        raise HTTPException(status_code=500, detail="OPENAI_API_KEY not configured")

    # Validate file type
    if file.content_type not in ("image/jpeg", "image/png", "image/jpg"):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported image type: {file.content_type}. Use JPEG or PNG.",
        )

    start = time.time()
    try:
        contents = await file.read()
        np_arr = np.frombuffer(contents, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise HTTPException(status_code=400, detail="Failed to decode image")

        # Resize and encode
        resized = resize_for_model(
            frame,
            settings.model_frame_width or DEFAULT_MODEL_FRAME_WIDTH,
            settings.model_frame_height or DEFAULT_MODEL_FRAME_HEIGHT,
        )
        frame_b64 = encode_frame_jpeg(resized, settings.jpeg_quality or DEFAULT_JPEG_QUALITY)
        if not frame_b64:
            raise HTTPException(status_code=500, detail="Failed to encode frame")

        # Recognize
        text = recognize_single_frame(
            frame_b64=frame_b64,
            api_key=api_key,
            model=settings.recognition_model or "gpt-4o-mini",
            debug=settings.debug,
        )

        processing_time = time.time() - start
        return RecognitionResponse(
            success=True,
            text=text,
            confidence=85.0 if text else 0.0,
            timestamp=datetime.utcnow(),
            processing_time=processing_time,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Recognition error: {e}")
        return RecognitionResponse(
            success=False,
            text="",
            confidence=0.0,
            timestamp=datetime.utcnow(),
            processing_time=time.time() - start,
            error=str(e),
        )


# ── WebSocket Real-Time Recognition ───────────────────────────────────────
@app.websocket("/ws/realtime")
@app.websocket("/ws/recognize")  # Alias for backward compatibility
async def websocket_recognize(ws: WebSocket):
    """
    WebSocket endpoint for real-time sign language recognition.

    Client sends JSON messages with base64-encoded JPEG frames:
        {"type": "frames", "images": ["<base64>", ...]}

    Server responds with:
        {"type": "caption", "text": "HELLO", "timestamp": "..."}
        {"type": "status", "status": "READY|INFLIGHT|ERROR", "timestamp": "..."}
        {"type": "error", "message": "...", "timestamp": "..."}
    """
    await ws.accept()

    api_key = settings.openai_api_key or OPENAI_API_KEY
    if not api_key:
        await ws.send_json({
            "type": "error",
            "message": "OPENAI_API_KEY not configured",
            "timestamp": datetime.utcnow().isoformat(),
        })
        await ws.close()
        return

    # Create the VLM client
    client = RealtimeVLMClient(
        model=settings.vlm_model or DEFAULT_MODEL,
        instructions=DEFAULT_INSTRUCTIONS,
        detail=settings.detail or DEFAULT_DETAIL,
        prompt_text=DEFAULT_PROMPT_TEXT,
        api_key=api_key,
        debug=settings.debug,
    )

    if not client.start():
        await ws.send_json({
            "type": "error",
            "message": "Failed to connect to OpenAI Realtime API",
            "timestamp": datetime.utcnow().isoformat(),
        })
        await ws.close()
        return

    await ws.send_json({
        "type": "status",
        "status": "READY",
        "timestamp": datetime.utcnow().isoformat(),
    })

    try:
        # Background task: poll captions from VLM client
        async def poll_captions():
            while True:
                try:
                    caption = client.caption_queue.get_nowait()
                    caption = normalize_asl_caption(caption)
                    if caption:
                        await ws.send_json({
                            "type": "caption",
                            "text": caption,
                            "timestamp": datetime.utcnow().isoformat(),
                        })
                except Exception:
                    pass
                # Also send status updates
                status = client.get_status()
                await ws.send_json({
                    "type": "status",
                    "status": status,
                    "timestamp": datetime.utcnow().isoformat(),
                })
                await asyncio.sleep(0.1)

        caption_task = asyncio.create_task(poll_captions())

        try:
            while True:
                data = await ws.receive_json()
                msg_type = data.get("type", "")

                if msg_type == "frames":
                    images_b64 = data.get("images", [])
                    if images_b64:
                        client.send_images(images_b64)

                elif msg_type == "ping":
                    await ws.send_json({
                        "type": "pong",
                        "timestamp": datetime.utcnow().isoformat(),
                    })
        except WebSocketDisconnect:
            logger.info("WebSocket client disconnected")
        finally:
            caption_task.cancel()

    finally:
        client.close()


# ── Entry Point ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        log_level=settings.log_level.lower(),
    )
