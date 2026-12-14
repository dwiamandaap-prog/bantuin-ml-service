"""
Skema request/response -- HARUS selaras dengan kontrak yang diharapkan
MLClientService.php di sisi Laravel. Jika salah satu field di sini berubah,
MLClientService.php wajib ikut diperbarui.
"""
from pydantic import BaseModel, Field
from typing import Optional


class ClassifyRequest(BaseModel):
    description: str = Field(..., min_length=3, max_length=2000)


class ClassifyResponse(BaseModel):
    category: str
    urgency: str  # low | normal | high
    confidence: float


class PricePredictRequest(BaseModel):
    category: Optional[str] = None
    distance_km: float = Field(..., ge=0)
    urgency: str = "normal"
    hour_of_day: int = Field(..., ge=0, le=23)


class PricePredictResponse(BaseModel):
    suggested_price: float


class TrustScoreRequest(BaseModel):
    completion_rate: float = Field(..., ge=0, le=1)
    campus_verified: bool
    account_age_days: float = Field(..., ge=0)
    completed_tasks_count: int = Field(..., ge=0)
    cancelled_tasks_count: int = Field(..., ge=0)
    average_rating: float = Field(..., ge=0, le=5)


class TrustScoreResponse(BaseModel):
    trust_score: float


class SentimentCheckRequest(BaseModel):
    rating: int = Field(..., ge=1, le=5)
    comment: str = Field(..., min_length=1, max_length=1000)


class SentimentCheckResponse(BaseModel):
    mismatch: bool
