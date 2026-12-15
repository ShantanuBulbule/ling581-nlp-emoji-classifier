# Emoji classifier

A React frontend for comparing emoji predictions from a fine-tuned LFM3 model and a PyTorch model trained from scratch. FastAPI runs both models; React receives their predictions as JSON.

Run the frontend locally:

```sh
npm install
npm run dev
```

## Connect a backend

Install the Python dependencies and start FastAPI from the project root in a separate terminal:

```sh
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m uvicorn backend.app:app --port 8000
```

## Add the fine-tuned LFM3 model

Run [the Colab notebook](notebooks/LoRA_emoji_classifier.ipynb) through its export section. Download `lfm3-emoji.zip` and extract it into `notebooks/`. The resulting folder must contain:

```text
notebooks/lfm3-emoji/
  adapter/
  tokenizer/
  classifier.pt
  config.json
  mapping.json
```

The adapter and classification head are the trained part of the model. The tokenizer is included in the ZIP. LFM3's token embeddings are in the base model weights, not in a separate file. On startup, the backend downloads `LiquidAI/LFM3-1.7B` from Hugging Face if the base files are not already in `notebooks/lfm3-emoji-base/`. The base download is about 3.5 GB. To keep a local copy for offline use:

```sh
.venv/bin/hf download LiquidAI/LFM3-1.7B --local-dir notebooks/lfm3-emoji-base
```

Set `LFM3_EMOJI_DIR` or `LFM3_BASE_MODEL_DIR` if you use different folders. Set `LFM3_DEVICE=cpu` if your Mac's PyTorch installation cannot run this model on MPS. Without an exported adapter folder, the transformer panel shows “Unavailable” and the original PyTorch model still runs.

The frontend sends `POST /api/predict` with a JSON body containing `{"text":"the user's input"}`. During local development, Vite forwards `/api` requests to FastAPI on port 8000. For a separate API origin, set `VITE_CLASSIFY_URL` to the full endpoint URL in `.env.local` and allow the frontend origin in the API's CORS configuration.

The endpoint returns a JSON object with these fields:

```json
{
  "input": "I finished my project!",
  "transformer_model": [
    { "emoji": "🎉", "label": "party popper", "confidence": 0.4 }
  ],
  "custom_model": [
    { "emoji": "🎉", "label": "party popper", "confidence": 0.3 }
  ]
}
```

Each panel displays the top three emoji predictions and their scores. The route returns `null` for the transformer until an exported model is installed.

At startup, the backend loads the vocabulary from `notebooks/emoji_prediction/vocab.json` and opens the PyTorch checkpoint at `notebooks/emoji-model`. It reuses them for each prediction.
