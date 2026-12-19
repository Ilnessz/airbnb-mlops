
import numpy as np
from fastapi.testclient import TestClient
from app import app


class ModelStub:
    def predict(self, X):
        return np.full(len(X), 150.0)


def test_predict_contract(monkeypatch):
    monkeypatch.setattr(app.state, 'model', ModelStub(), raising=False)

    client=TestClient(app)

    response=client.post('/predict', json={
        'latitude': 51.5074,
        'longitude': -0.1278,
        'accommodates': 2,
        'bathrooms': 1,
        'bedrooms': 1,
        'beds': 1,
        'minimum_nights': 2,
        'neighbourhood_cleansed': 'Westminster',
        'property_type': 'Entire rental unit',
        'room_type': 'Entire home/apt'})

    assert response.status_code==200

    body=response.json()

    assert type(body['price']) is float
    assert body['price']==150.0

    bad=client.post('/predict',json={})

    assert bad.status_code==422

