def run_contract(client, transaction):
    assert client.get("/").status_code == 200
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}
    info = client.get("/model-info").json()
    assert info["data_source"] == "synthetic" and 0 <= info["threshold"] <= 1
    assert "selected_model" in client.get("/metrics").json()

    single = client.post("/predict", json={"transaction": transaction})
    assert single.status_code == 200, single.text
    body = single.json()
    assert 0 <= body["fraud_probability"] <= 1 and body["explanation"]["summary"]
    assert single.headers["x-content-type-options"] == "nosniff"

    batch = client.post("/predict-batch", json={"transactions": [transaction] * 3})
    assert batch.status_code == 200 and batch.json()["count"] == 3

    history = client.get("/prediction-history?limit=2").json()
    assert history["total"] == 4 and len(history["items"]) == 2

    feedback = client.post("/feedback", json={"prediction_id": body["prediction_id"], "actual_class": 0})
    assert feedback.status_code == 200
    assert client.get("/monitoring").json()["performance"]["labelled_rows"] == 1


def run_errors(client, transaction):
    incomplete = {key: value for key, value in transaction.items() if key != "V7"}
    assert client.post("/predict", json={"transaction": incomplete}).status_code == 422
    sensitive = {**transaction, "card_number": "4111111111111111"}
    rejected = client.post("/predict", json={"transaction": sensitive})
    assert rejected.status_code == 422 and "4111111111111111" not in rejected.text
    assert client.post("/predict", json={"transaction": {**transaction, "Amount": -5}}).status_code == 422
    assert client.post("/predict-batch", json={"transactions": []}).status_code == 422
    assert client.post("/predict-batch", json={"transactions": [transaction] * 1001}).status_code in (413, 422)
    assert client.post("/predict", content=b"{broken", headers={"content-type": "application/json"}).status_code == 422
    assert client.post("/feedback", json={"prediction_id": 999999, "actual_class": 1}).status_code == 404
    assert client.get("/prediction-history?limit=0").status_code == 422
    assert client.get("/unknown").status_code == 404
    assert client.get("/predict").status_code == 405
    oversized = b" " * 2_000_001
    assert client.post("/predict", content=oversized).status_code == 413
