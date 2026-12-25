# PyTorch Model Inference API with Docker

A small FastAPI service loads a trained PyTorch binary classifier at startup and serves predictions through JSON. The included model is trained on synthetic two-feature data, not real-world data. Class 1 is defined by `feature1 + 0.8 * feature2 > 0`; class 0 otherwise. This is a deployment demonstration, not a production model.

## Project layout

```
app/                 FastAPI service and model architecture
models/classifier.pt Trained model weights (included)
models/metrics.json  Held-out synthetic test metrics
scripts/train.py     Reproducible training script
scripts/verify.py    HTTP smoke test
tests/              API tests
Dockerfile           CPU-only container build
requirements.txt     Runtime API dependencies
requirements-dev.txt Local testing dependencies
```

## Docker quick start

Install and start Docker Desktop (Linux containers). Open a terminal in the project root:

```powershell
docker build -t pytorch-inference-api .
docker run --rm -p 8000:8000 --name pytorch-inference-api pytorch-inference-api
```

Open http://localhost:8000/docs for interactive Swagger UI, or http://localhost:8000/health for health status. The image installs CPU PyTorch from the official wheel index; first build needs internet access. Port 8000 must be free.

### Test inference (PowerShell)

In a second terminal:

```powershell
Invoke-RestMethod -Uri http://localhost:8000/health
Invoke-RestMethod -Uri http://localhost:8000/predict -Method Post -ContentType 'application/json' -Body '{"feature1":2,"feature2":2}'
python scripts/verify.py
```

Example request: `POST /predict` with `{"feature1":2,"feature2":2}`. Response contains `prediction` (0 or 1), `label`, and `probability_class_1`. Invalid or missing values return HTTP 422. The probability is the model's sigmoid output, not a calibrated confidence guarantee.

Stop with Ctrl+C, or `docker stop pytorch-inference-api` from another terminal.

## Local development and tests

Python 3.11 recommended. Install CPU PyTorch and dependencies:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q tests
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

To retrain the included model, run `.\.venv\Scripts\python.exe scripts/train.py`. Training overwrites `models/classifier.pt` and `models/metrics.json`; rebuild the image afterward. The model uses a fixed seed, 1,000 training examples and 200 held-out synthetic examples. See metrics.json for the measured accuracy.

## Submission evidence

1. Build and run the Docker image as above.
2. Capture your own screenshots of `docker build`, `docker ps`, and the Swagger `/predict` response.
3. Save screenshots under `evidence/` and commit them along with the project.
4. Upload the project to a public GitHub repository and submit its URL. Do not upload virtual environments or credentials.

Suggested repository name: `pytorch-docker-inference-api`.

The API tests were run locally in the project creation environment. Docker build and container execution must be verified on your machine; no container execution evidence is included.
