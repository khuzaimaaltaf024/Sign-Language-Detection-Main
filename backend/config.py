"""
Configuration management for Sign Language Recognition API (VLM-powered)
"""

from pydantic_settings import BaseSettings
from pydantic import Field
import os


class Settings(BaseSettings):
    """Application settings"""

    # OpenAI API Key
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")

    # VLM Model (for Realtime API WebSocket)
    vlm_model: str = os.getenv("VLM_MODEL", "gpt-realtime")

    # Recognition Model (for Chat Completions single-frame)
    recognition_model: str = os.getenv("RECOGNITION_MODEL", "gpt-4o-mini")

    # Frame Parameters
    detail: str = os.getenv("DETAIL", "auto")
    jpeg_quality: int = int(os.getenv("JPEG_QUALITY", "75"))
    model_frame_width: int = int(os.getenv("MODEL_FRAME_WIDTH", "244"))
    model_frame_height: int = int(os.getenv("MODEL_FRAME_HEIGHT", "144"))

    # Server Configuration
    host: str = os.getenv("HOST", "0.0.0.0")
    port: int = int(os.getenv("PORT", "8000"))
    debug: bool = os.getenv("DEBUG", "false").lower() == "true"

    # Logging
    log_level: str = os.getenv("LOG_LEVEL", "INFO")

    class Config:
        env_file = ".env"
        case_sensitive = False
        extra = "ignore"
        protected_namespaces = ()
