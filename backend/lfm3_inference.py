"""Load the Colab-trained LFM3 emoji adapter for the FastAPI app."""

import json
import os
from pathlib import Path

import torch
import torch.nn as nn


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_BUNDLE_DIR = PROJECT_DIR / "notebooks" / "lfm3-emoji"
DEFAULT_BASE_DIR = PROJECT_DIR / "notebooks" / "lfm3-emoji-base"


class LFM3EmojiClassifier(nn.Module):
    def __init__(self, encoder, hidden_size, num_labels):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(hidden_size, num_labels)

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            return_dict=True,
        )
        last_index = attention_mask.sum(dim=1) - 1
        final_state = outputs.last_hidden_state[
            torch.arange(input_ids.size(0), device=input_ids.device), last_index
        ]
        return self.head(final_state.float())


def load_lfm3_model(bundle_dir=None):
    bundle_dir = Path(
        bundle_dir or os.environ.get("LFM3_EMOJI_DIR", DEFAULT_BUNDLE_DIR)
    ).expanduser()
    if not bundle_dir.exists():
        return None

    from peft import PeftModel
    from transformers import AutoModel, AutoTokenizer

    config = json.loads((bundle_dir / "config.json").read_text(encoding="utf-8"))
    mapping = json.loads((bundle_dir / "mapping.json").read_text(encoding="utf-8"))
    num_labels = int(config["num_labels"])
    if len(mapping) != num_labels or set(map(int, mapping)) != set(range(num_labels)):
        raise ValueError("The LFM3 emoji bundle has an incomplete label mapping")

    local_base = Path(
        os.environ.get("LFM3_BASE_MODEL_DIR", DEFAULT_BASE_DIR)
    ).expanduser()
    base_source = str(local_base) if local_base.exists() else config["base_model"]
    device = os.environ.get("LFM3_DEVICE") or (
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    if device not in {"cuda", "mps", "cpu"}:
        raise ValueError("LFM3_DEVICE must be cuda, mps, or cpu")
    dtype = torch.float16

    tokenizer = AutoTokenizer.from_pretrained(
        str(bundle_dir / "tokenizer"), trust_remote_code=True
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    backbone = AutoModel.from_pretrained(
        base_source,
        trust_remote_code=True,
        dtype=dtype,
        low_cpu_mem_usage=True,
        revision=None if local_base.exists() else config.get("base_revision"),
    )
    encoder = PeftModel.from_pretrained(
        backbone, str(bundle_dir / "adapter"), is_trainable=False
    )
    model = LFM3EmojiClassifier(encoder, backbone.config.hidden_size, num_labels)
    saved = torch.load(
        bundle_dir / "classifier.pt", map_location="cpu", weights_only=True
    )
    model.head.load_state_dict(saved["head"])
    model = model.to(device).eval()
    return model, tokenizer, mapping, int(config["max_length"])


def predict_lfm3(text, loaded):
    model, tokenizer, mapping, max_length = loaded
    device = model.head.weight.device
    inputs = tokenizer(
        text, truncation=True, max_length=max_length, return_tensors="pt"
    ).to(device)
    with torch.inference_mode():
        logits = model(**inputs)
        probabilities = logits.float().sigmoid()
        scores, ids = probabilities[0].topk(min(3, probabilities.shape[-1]))
    return [
        {
            "emoji": mapping[str(label_id)]["emoji"],
            "label": mapping[str(label_id)]["label"],
            "confidence": float(score),
        }
        for score, label_id in zip(scores.tolist(), ids.tolist())
    ]
