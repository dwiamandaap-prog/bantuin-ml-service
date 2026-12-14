from fastapi import APIRouter, HTTPException
from app.models import task_classifier

router = APIRouter()


@router.get("/categories")
def get_categories():
    result = task_classifier.get_valid_categories()
    if result is None:
        raise HTTPException(status_code=503, detail="Model belum tersedia. Jalankan training terlebih dahulu.")
    return result