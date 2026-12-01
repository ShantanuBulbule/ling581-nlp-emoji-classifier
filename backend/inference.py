import torch
from pathlib import Path
import json

from .model_arch import EmojiClassifier
from .model_arch import label_to_emoji

vocab_path = (
    Path(__file__).resolve().parents[1]
    / "notebooks" / "emoji_prediction" / "vocab.json"
)
ids = json.loads(vocab_path.read_text(encoding="utf-8"))
def custom_model(text):
    # Placeholder for custom model prediction logic
    # Replace this with your actual model inference code

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")
    unknown_id = ids["<<unk>>"]
    tokens_ids = [ids.get(word, unknown_id) for word in text.lower().split()]
    tokens_ids = tokens_ids or [unknown_id]
    # [tokens_ids] is a list of lists, where each inner list contains the token IDs for a single input text. We wrap it in another list to create a batch of size 1.
    # the outer brackets give the model a batch dimension, which is required for the LSTM to process the input correctly. The model expects input in the shape (batch_size, sequence_length), and by wrapping tokens_ids in another list, we create a batch of size 1 with the sequence length equal to the number of tokens in the input text.
    input_tensor = torch.tensor([tokens_ids], dtype=torch.long, device=device)
    lengths = torch.tensor([len(tokens_ids)]) # keep lengths on CPU for pack_padded_sequence
    model = EmojiClassifier(vocab_size=len(ids))
    model.load_state_dict(
        torch.load("emoji_model", map_location="cpu", weights_only=True)
    )

    model.eval()
    model.to(device)
    emoji = label_to_emoji[label][0]
    return {
        "emoji": emoji,
        "confidence": 0.85
    }