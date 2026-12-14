from fastapi import APIRouter, HTTPException
from app.schemas import ClassifyRequest, ClassifyResponse
from app.models import task_classifier

router = APIRouter()


@router.post("/classify", response_model=ClassifyResponse)
def classify_task(payload: ClassifyRequest):
    result = task_classifier.classify(payload.description)

    if result is None:
        # 503 -> MLClientService.php di Laravel akan menangkap ini sebagai
        # kegagalan dan otomatis fallback ke kategori manual/default.
        raise HTTPException(status_code=503, detail="Model klasifikasi belum tersedia. Jalankan training terlebih dahulu.")

    return result
