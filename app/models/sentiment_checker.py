"""
FR-27: deteksi ketidakcocokan rating-bintang vs sentimen komentar.

Pendekatan lexicon-based sederhana (bukan model terlatih) -- cukup untuk
skeleton/demo dan tidak butuh dataset berlabel sentimen Bahasa Indonesia
yang besar. Bisa diganti model klasifikasi sentimen terlatih (mis. IndoBERT
fine-tuned) di kemudian hari tanpa mengubah kontrak endpoint.
"""
import re

POSITIVE_WORDS = {
    "bagus", "mantap", "cepat", "ramah", "baik", "memuaskan", "sopan",
    "amanah", "tepat", "rapi", "responsif", "membantu", "terima kasih",
    "sigap", "oke", "top", "recommended", "puas",
}

NEGATIVE_WORDS = {
    "lambat", "lama", "buruk", "jelek", "kecewa", "tidak", "kasar",
    "salah", "batal", "telat", "rusak", "hilang", "kurang", "parah",
    "menyebalkan", "komplain", "gagal",
}


def _simple_sentiment_score(comment: str) -> int:
    words = set(re.findall(r"[a-zA-Z]+", comment.lower()))
    positive_hits = len(words & POSITIVE_WORDS)
    negative_hits = len(words & NEGATIVE_WORDS)
    return positive_hits - negative_hits


def check_mismatch(rating: int, comment: str) -> bool:
    sentiment_score = _simple_sentiment_score(comment)

    # Rating tinggi (4-5) tapi sentimen jelas negatif -> mismatch
    if rating >= 4 and sentiment_score < 0:
        return True

    # Rating rendah (1-2) tapi sentimen jelas positif -> mismatch
    if rating <= 2 and sentiment_score > 0:
        return True

    return False
