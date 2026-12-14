def _predict(client, **overrides):
    payload = {
        "completion_rate": 0.9, "campus_verified": True, "account_age_days": 100,
        "completed_tasks_count": 10, "cancelled_tasks_count": 1, "average_rating": 4.5,
    }
    payload.update(overrides)
    return client.post("/predict-trust-score", json=payload).json()["trust_score"]


def test_predict_trust_score_within_valid_range(client):
    score = _predict(client)
    assert 0 <= score <= 100


def test_good_track_record_scores_higher_than_bad(client):
    """
    Sanity check arah hubungan (bukan nilai eksak): user dengan completion
    rate tinggi, terverifikasi, akun lama, dan rating bagus HARUS mendapat
    skor lebih tinggi daripada user dengan rekam jejak buruk. Kalau test ini
    gagal, kemungkinan ada bug di pipeline training atau label dataset
    sintetis terbalik.
    """
    good_score = _predict(
        client,
        completion_rate=0.98, campus_verified=True, account_age_days=300,
        completed_tasks_count=50, cancelled_tasks_count=1, average_rating=4.9,
    )
    bad_score = _predict(
        client,
        completion_rate=0.2, campus_verified=False, account_age_days=5,
        completed_tasks_count=1, cancelled_tasks_count=4, average_rating=2.0,
    )

    assert good_score > bad_score


def test_rejects_rating_out_of_range(client):
    response = client.post("/predict-trust-score", json={
        "completion_rate": 0.9, "campus_verified": True, "account_age_days": 100,
        "completed_tasks_count": 10, "cancelled_tasks_count": 1, "average_rating": 6.0,  # > 5
    })

    assert response.status_code == 422
