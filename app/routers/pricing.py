from fastapi import APIRouter, HTTPException
from app.schemas import PricePredictRequest, PricePredictResponse
from app.models import price_predictor

router = APIRouter()


@router.post("/predict-price", response_model=PricePredictResponse)
def predict_price(payload: PricePredictRequest):
    price = price_predictor.predict_price(
        category=payload.category,
        distance_km=payload.distance_km,
        urgency=payload.urgency,
        hour_of_day=payload.hour_of_day,
    )

    if price is None:
        raise HTTPException(status_code=503, detail="Model harga belum tersedia. PricingService.php akan fallback ke rule-based.")

    return {"suggested_price": price}
