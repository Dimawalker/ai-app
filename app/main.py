from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pathlib import Path
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from prometheus_fastapi_instrumentator import Instrumentator
from contextlib import asynccontextmanager

MODEL_DIR = Path("/app/model")
session = None
tokenizer = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global session, tokenizer
    session = ort.InferenceSession(str(MODEL_DIR / "model_int8.onnx"))
    tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=128)
    tokenizer.enable_padding(length=128)
    yield

app = FastAPI(title="Sentiment AI API", lifespan=lifespan)
Instrumentator().instrument(app).expose(app, endpoint="/metrics")

class TextIn(BaseModel):
    text: str

class Prediction(BaseModel):
    label: str
    score: float

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/ready")
def ready():
    if session is None:
        raise HTTPException(503, "model not loaded")
    return {"status": "ready"}

@app.post("/predict", response_model=Prediction)
def predict(payload: TextIn):
    if not payload.text.strip():
        raise HTTPException(400, "empty text")
    enc = tokenizer.encode(payload.text)
    ids = np.array([enc.ids], dtype=np.int64)
    mask = np.array([enc.attention_mask], dtype=np.int64)
    logits = session.run(None, {"input_ids": ids, "attention_mask": mask})[0][0]
    exp = np.exp(logits - logits.max())
    probs = exp / exp.sum()
    idx = int(probs.argmax())
    label = "POSITIVE" if idx == 1 else "NEGATIVE"
    return Prediction(label=label, score=float(probs[idx]))