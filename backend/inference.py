import json
from pathlib import Path

import torch

from .model_arch import EmojiClassifier, label_to_emoji
from .preprocessing import encode

NOTEBOOKS_DIR = Path(__file__).resolve().parents[1] / "notebooks"


def load_custom_model():
    torch.set_num_threads(2)
    vocab_path = NOTEBOOKS_DIR / "emoji_prediction" / "vocab.json"
    ids = json.loads(vocab_path.read_text(encoding="utf-8"))
    weights = torch.load(
        NOTEBOOKS_DIR / "emoji-model",
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    with torch.device("meta"):
        model = EmojiClassifier(vocab_size=len(ids))
    
    model.load_state_dict(weights, assign=True)
    # can change to "cuda" if you have a GPU and want to use it
    model.to("mps" if torch.backends.mps.is_available() else "cpu")
    return model.eval(), ids


def custom_model(text, model, ids):
    device = model.embedding.weight.device
    tokens = encode(text, ids).to(device)
    lengths = torch.tensor([tokens.numel()], device="cpu")
    with torch.inference_mode():
        logits = model(tokens.unsqueeze(0), lengths)
        probabilities = torch.sigmoid(logits)
        confidence, label_id = probabilities[0].max(dim=0)
        top_probs, top_labels = torch.topk(probabilities, 3, dim=1)
        top_predictions = list(zip(top_labels[0].tolist(), top_probs[0].tolist()))
    mapped_label = label_to_emoji.get(label_id.item())
    if mapped_label is None:
        return None

    emoji, description = mapped_label
    return [
        {
            "emoji": label_to_emoji[label][0],
            "label": label_to_emoji[label][1].strip("_").replace("_", " "),
            "confidence": prob,
        }
        for label, prob in top_predictions
    ]
    # return {
    #     "emoji": emoji,
    #     "label": description.strip("_").replace("_", " "),
    #     "confidence": confidence.item(),
    #     "top_predictions": top_predictions
    # }
