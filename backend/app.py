from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from pydantic import BaseModel

from .inference import custom_model, load_custom_model
from .lfm3_inference import load_lfm3_model, predict_lfm3


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.emoji_classifier, app.state.vocab = load_custom_model()
    app.state.lfm3_classifier = load_lfm3_model()
    yield


app = FastAPI(lifespan=lifespan)


class PredictionRequest(BaseModel):
    text: str


@app.post("/api/predict")
def predict(payload: PredictionRequest, request: Request):
    return {
        "input": payload.text,
        "custom_model": custom_model(
            payload.text, request.app.state.emoji_classifier, request.app.state.vocab
        ),
        "transformer_model": (
            predict_lfm3(payload.text, request.app.state.lfm3_classifier)
            if request.app.state.lfm3_classifier is not None
            else None
        ),
    }
