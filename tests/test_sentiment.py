def test_detects_mismatch_high_rating_negative_comment(client):
    response = client.post("/sentiment-check", json={
        "rating": 5, "comment": "pelayanan lambat dan mengecewakan, barang juga rusak",
    })

    assert response.status_code == 200
    assert response.json()["mismatch"] is True


def test_no_mismatch_when_sentiment_aligned(client):
    response = client.post("/sentiment-check", json={
        "rating": 5, "comment": "runner sangat ramah dan cepat, mantap",
    })

    assert response.json()["mismatch"] is False


def test_detects_mismatch_low_rating_positive_comment(client):
    response = client.post("/sentiment-check", json={
        "rating": 1, "comment": "bagus dan memuaskan sekali",
    })

    assert response.json()["mismatch"] is True


def test_rejects_rating_out_of_range(client):
    response = client.post("/sentiment-check", json={"rating": 9, "comment": "oke"})

    assert response.status_code == 422
