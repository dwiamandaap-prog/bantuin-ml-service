from fastapi import APIRouter
from app.schemas import SentimentCheckRequest, SentimentCheckResponse
from app.models import sentiment_checker

router = APIRouter()


@router.post("/sentiment-check", response_model=SentimentCheckResponse)
def sentiment_check(payload: SentimentCheckRequest):
    mismatch = sentiment_checker.check_mismatch(payload.rating, payload.comment)
    return {"mismatch": mismatch}
