from pathlib import Path
from contextlib import asynccontextmanager
import torch
from fastapi import FastAPI
from pydantic import BaseModel, Field
from app.model import Classifier

MODEL_PATH = Path(__file__).resolve().parents[1] / 'models' / 'classifier.pt'

@asynccontextmanager
async def lifespan(app: FastAPI):
    model = Classifier()
    model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu', weights_only=True))
    model.eval()
    app.state.model = model
    yield

app = FastAPI(title='PyTorch Inference API', version='1.0.0', lifespan=lifespan)

class PredictionInput(BaseModel):
    feature1: float = Field(ge=-100, le=100, allow_inf_nan=False)
    feature2: float = Field(ge=-100, le=100, allow_inf_nan=False)

class PredictionOutput(BaseModel):
    prediction: int
    label: str
    probability_class_1: float

@app.get('/')
def root():
    return {'service': 'PyTorch Inference API', 'docs': '/docs', 'health': '/health'}

@app.get('/health')
def health():
    return {'status': 'ok', 'model_loaded': hasattr(app.state, 'model')}

@app.post('/predict', response_model=PredictionOutput)
def predict(data: PredictionInput):
    x = torch.tensor([[data.feature1, data.feature2]], dtype=torch.float32)
    with torch.inference_mode():
        probability = torch.sigmoid(app.state.model(x)).item()
    prediction = int(probability >= 0.5)
    return PredictionOutput(prediction=prediction, label=f'class_{prediction}', probability_class_1=probability)
