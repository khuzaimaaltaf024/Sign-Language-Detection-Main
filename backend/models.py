"""
Pydantic models for Sign Language Recognition API (VLM-powered)
"""

from pydantic import BaseModel, Field
from typing import Optional, Dict, Any
from datetime import datetime


class RecognitionResponse(BaseModel):
    """Response model for recognition results"""
    success: bool
    text: str = ""
    confidence: float = 0.0
    timestamp: datetime
    processing_time: Optional[float] = 0.0
    error: Optional[str] = None


class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    timestamp: datetime
    version: str
    uptime: Optional[float] = None


class WebSocketMessage(BaseModel):
    """WebSocket message format"""
    type: str
    data: Dict[str, Any] = {}
    timestamp: datetime = Field(default_factory=datetime.utcnow)
