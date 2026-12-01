from fastapi import FastAPI
from pydantic import BaseModel
from .model_arch import emoji_classifier, label_to_emoji

app = FastAPI()

class PredictionRequest(BaseModel):
    text: str

@app.post("/api/predict")
def predict(request: PredictionRequest):
    return {
        "input": request.text,
        "custom_model": {
            "emoji": {emoji},
            "confidence": 0.85
        },
        "transformer_model": {
            "emoji": "🎉",
            "confidence": 0.92
        }
    }



