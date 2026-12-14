def test_predict_price_returns_positive_number(client):
    response = client.post("/predict-price", json={
        "category": "print", "distance_km": 1.5, "urgency": "normal", "hour_of_day": 10,
    })

    assert response.status_code == 200
    assert response.json()["suggested_price"] > 0


def test_predict_price_higher_urgency_tends_to_cost_more(client):
    base_payload = {"category": "print", "distance_km": 2.0, "hour_of_day": 10}

    low = client.post("/predict-price", json={**base_payload, "urgency": "low"}).json()["suggested_price"]
    high = client.post("/predict-price", json={**base_payload, "urgency": "high"}).json()["suggested_price"]

    # Sanity check arah hubungan, bukan nilai eksak -- model sintetis dilatih
    # dari formula yang memang menaikkan harga untuk urgensi tinggi.
    assert high >= low


def test_predict_price_rejects_invalid_hour(client):
    response = client.post("/predict-price", json={
        "distance_km": 1.0, "urgency": "normal", "hour_of_day": 25,  # di luar 0-23
    })

    assert response.status_code == 422


def test_predict_price_rejects_negative_distance(client):
    response = client.post("/predict-price", json={
        "distance_km": -1.0, "urgency": "normal", "hour_of_day": 10,
    })

    assert response.status_code == 422
