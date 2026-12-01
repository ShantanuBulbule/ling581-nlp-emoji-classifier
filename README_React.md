# Emoji classifier

A React frontend for comparing emoji predictions from a fine-tuned Hugging Face model and a PyTorch model trained from scratch.

Run the frontend locally:

```sh
npm install
npm run dev
```

## Connect a backend

With the Python dependencies installed in `.venv`, start FastAPI from the project root in a separate terminal:

```sh
.venv/bin/python -m uvicorn backend.app:app --reload --port 8000
```

The frontend sends `POST /api/predict` with a JSON body containing `{"text":"the user's input"}`. During local development, Vite forwards `/api` requests to FastAPI on port 8000. For a separate API origin, set `VITE_CLASSIFY_URL` to the full endpoint URL in `.env.local` and allow the frontend origin in the API's CORS configuration.

The endpoint returns a JSON object with these fields:

```json
{
  "transformer_model": null,
  "custom_model": { "emoji": "🎉", "label": "Celebration" }
}
```

Each panel displays the emoji and an optional label. Return `null` or omit the field when a model is unavailable. The current FastAPI route returns hardcoded sample predictions for both models.

The Python backend will load `emoji-model.pth`. The frontend treats both models through the same response format and leaves the Hugging Face model selection to the backend.
