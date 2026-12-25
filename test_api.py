from fastapi.testclient import TestClient
from app.main import app

def test_health():
    with TestClient(app) as client:
        assert client.get('/health').json() == {'status': 'ok', 'model_loaded': True}

def test_predictions():
    with TestClient(app) as client:
        for features, expected in [({'feature1': 2, 'feature2': 2}, 1), ({'feature1': -2, 'feature2': -2}, 0)]:
            response = client.post('/predict', json=features)
            assert response.status_code == 200
            result = response.json()
            assert result['prediction'] == expected
            assert 0 <= result['probability_class_1'] <= 1

def test_invalid_input():
    with TestClient(app) as client:
        assert client.post('/predict', json={'feature1': 1}).status_code == 422
        assert client.post('/predict', json={'feature1': 101, 'feature2': 0}).status_code == 422
