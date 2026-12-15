# Emoji classifier

A React app that compares emoji suggestions from an LSTM trained from scratch and a fine-tuned Liquid AI LFM3-1.7B model. Enter a sentence to see each model's top three suggestions. FastAPI runs the models locally and sends the results to React.

## Run the app locally

**Suggested minimum for running both models:** An Apple silicon Mac with **16 GB of unified memory**, or a computer with **16 GB of RAM** and a compatible NVIDIA GPU with **8 GB of VRAM**. Allow **15 GB of free disk space** for the dependencies, model files, and Hugging Face cache. These are planning estimates, not measured minimums. The backend keeps both models loaded at once and runs them one after the other for each submission. It uses CUDA or Apple MPS when PyTorch can access it, and can fall back to slower CPU inference.

Use Python **3.14** to match the project environment and Node.js **22.12 or newer**. Run these commands from the GitHub checkout:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
npm ci
```

### Files to share outside GitHub

A fresh clone includes the code and `notebooks/emoji_prediction/mapping.txt`. To share a working copy of the two-model demo, give users these three artifacts separately:

| File to share | Where it goes | What it provides |
| --- | --- | --- |
| `emoji-model` (about 1.04 GiB) | `notebooks/emoji-model` | The LSTM checkpoint. It exceeds GitHub's regular per-file limit. |
| `vocab.json` (about 73 MiB) | `notebooks/emoji_prediction/vocab.json` | The word IDs for that exact LSTM checkpoint. Git ignores this file to keep the checkout small. |
| `lfm3-emoji.zip` (or the complete `lfm3-emoji/` folder) | Extract into `notebooks/` to create `notebooks/lfm3-emoji/` | The trained LoRA adapter, classifier head, tokenizer, configuration, and emoji mapping. Git ignores this export. |

For an **offline setup**, also share the full LFM3 base checkpoint in `notebooks/lfm3-emoji-base/`, including `model.safetensors`, the configuration, and the model code. With internet access, FastAPI fetches these files from Hugging Face on first startup.

For **training or evaluation**, share `train_text.txt`, `train_labels.txt`, `test_text.txt`, and `test_labels.txt` separately as needed. The app's prediction endpoint can run without the dataset. For the benchmark alone, users only need the two test files in addition to the runtime setup.

### Put the model files in place

After extracting the LFM3 export, check the layout:

```text
notebooks/
├── emoji-model
├── emoji_prediction/
│   ├── mapping.txt                     # included in Git
│   └── vocab.json
└── lfm3-emoji/
    ├── classifier.pt
    ├── config.json
    ├── mapping.json
    ├── adapter/
    │   ├── adapter_config.json
    │   └── adapter_model.safetensors
    └── tokenizer/
        ├── tokenizer.json
        ├── tokenizer_config.json
        └── chat_template.jinja
```

- **LSTM.** Use the `vocab.json` from the same training run as `emoji-model`. Keep the label mapping from that run as well if you replace the original checkpoint.
- **LFM3.** Keep the full export folder together. If you have no export, [LoRA_emoji_classifier.ipynb](notebooks/LoRA_emoji_classifier.ipynb) contains the training and ZIP export steps. With the export installed, the backend downloads and caches the base model from Hugging Face on first startup (about **3.5 GB**). For offline use, put a complete copy of the matching base checkpoint in `notebooks/lfm3-emoji-base/` before starting the app. Use the `base_revision` in the export's `config.json` if it is recorded.

To download the base checkpoint in advance, run the following from the project root. If your export records a base revision, add `--revision` with that revision.

```sh
.venv/bin/hf download LiquidAI/LFM3-1.7B --local-dir notebooks/lfm3-emoji-base
```

Set `LFM3_EMOJI_DIR` or `LFM3_BASE_MODEL_DIR` if you use different folders. Set `LFM3_DEVICE=cpu` if your PyTorch installation cannot run LFM3 on MPS.

The original LSTM files are required for startup. If you leave out the LFM3 export folder, the app still runs the LSTM and shows “Unavailable” for LFM3. The training and test text and label files are only needed for training or benchmarking.

### Start the backend and frontend

In one terminal, start FastAPI from the project root and wait for it to finish loading the models:

```sh
.venv/bin/python -m uvicorn backend.app:app --port 8000
```

In a second terminal, also from the project root, start Vite:

```sh
npm run dev
```

Open [http://localhost:5173](http://localhost:5173) and submit a sentence. Keep both terminals open while using the app.

## API configuration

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

## Train the LSTM on Google Colab

1. Open [notebooks/emoji_classifier.ipynb](notebooks/emoji_classifier.ipynb) in Google Colab. Select **Runtime → Change runtime type → GPU**.
2. Get the prepared 300-label dataset from the project team. Copy the five files below to **My Drive/emoji_prediction/**. Keep each text file in the same row order as its matching label file, and use the corresponding `mapping.txt`.

   ```text
   My Drive/emoji_prediction/
   ├── train_text.txt
   ├── train_labels.txt
   ├── test_text.txt
   ├── test_labels.txt
   └── mapping.txt
   ```

3. Run the notebook from the top and grant access when the Drive mount prompts you. The notebook uses `/content/drive/MyDrive/emoji_prediction` and defaults to 100,000 training examples and five epochs.
4. The original save cell writes `/content/emoji-model`. To use the new model in the app, add a cell after training that exports the matching `ids` vocabulary:

   ```python
   import json

   with open("/content/vocab.json", "w", encoding="utf-8") as file:
       json.dump(ids, file, ensure_ascii=False)
   ```

5. Download both files from the Colab **Files** panel before disconnecting. Copy `emoji-model` to `notebooks/`, and copy `vocab.json` and the same training `mapping.txt` to `notebooks/emoji_prediction/`. Restart the backend to load the new checkpoint.

The prepared data comes from the [Emoji Prediction Datasets MMS repository](https://github.com/hikari-NYU/Emoji_Prediction_Datasets_MMS). The repository's [conversion script](convert_dataset.py) is the starting point for preparing the raw CSVs. Use the project's prepared files to reproduce the benchmark below.

## Benchmark results

Both models ran on Apple MPS (`mps:0`) using the same 10,000 nonblank test examples (seed 42).

| Metric | LSTM | LFM3 LoRA |
| --- | ---: | ---: |
| Training examples (notebook default) | 100,000 | 20,000 |
| Training epochs (notebook default) | 5 | 1 |
| Test examples | 10,000 | 10,000 |
| Top-1 accuracy | 3.66% | 3.43% |
| Top-3 accuracy | 5.27% | 6.82% |
| Macro F1 | 2.07% | 1.74% |
| Average inference time | 1.69 ms | 31.77 ms |
| Model size (loaded parameters) | 1,066.3 MiB | 3,331.2 MiB |

Macro F1 weights all 300 classes equally. Timing includes tokenization and ranking and excludes loading and warm-up. Model size counts parameter memory and includes LFM3's backbone, adapter, and classification head.

To rerun the comparison, put `test_text.txt` and `test_labels.txt` in `notebooks/emoji_prediction/` alongside the mapping. Run the benchmark from the project root with both model bundles installed:

```sh
.venv/bin/python benchmark_emoji_models.py --examples 10000 --seed 42
```
