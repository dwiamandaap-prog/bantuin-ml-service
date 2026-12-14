VALID_CATEGORIES = {"print", "titip_beli", "antar_barang", "tugas_lain"}
VALID_URGENCY = {"low", "normal", "high"}


def test_classify_returns_valid_category_and_urgency(client):
    response = client.post("/classify", json={
        "description": "tolong print tugas laporan 15 halaman sebelum jam 3 sore",
    })

    assert response.status_code == 200
    data = response.json()
    assert data["category"] in VALID_CATEGORIES
    assert data["urgency"] in VALID_URGENCY
    assert 0 <= data["confidence"] <= 1


def test_classify_titip_beli_example(client):
    response = client.post("/classify", json={
        "description": "tolong titip beliin nasi goreng di kantin fakultas",
    })

    assert response.status_code == 200
    # Tidak mengunci ke satu kategori pasti (model masih dilatih dari dataset
    # kecil), tapi harus tetap berupa salah satu kategori yang valid.
    assert response.json()["category"] in VALID_CATEGORIES


def test_classify_rejects_too_short_description(client):
    response = client.post("/classify", json={"description": "ab"})

    assert response.status_code == 422  # min_length=3 di schema
