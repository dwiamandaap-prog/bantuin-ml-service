from fastapi import APIRouter, HTTPException
from app.schemas import TrustScoreRequest, TrustScoreResponse
from app.models import trust_score_model

router = APIRouter()


@router.post("/predict-trust-score", response_model=TrustScoreResponse)
def predict_trust_score(payload: TrustScoreRequest):
    score = trust_score_model.predict_trust_score(payload.model_dump())

    if score is None:
        raise HTTPException(status_code=503, detail="Model trust score belum tersedia. TrustScoreService.php akan fallback ke rule-based.")

    return {"trust_score": score}
