import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence
from torch.utils.data import Dataset, DataLoader, Subset
from pathlib import Path

mapping_path = (
    Path(__file__).resolve().parents[1]
    / "notebooks"
    / "emoji_prediction"
    / "mapping.txt"
)

label_to_emoji = {}
with mapping_path.open(encoding="utf-8") as mapping_file:
    for line in mapping_file:
        label, emoji, text_repr = line.split()
        label_to_emoji[int(label)] = (emoji, text_repr)

LABELS = [n for n in range(300)]
EMBEDDING_SIZE = 100
HIDDEN_SIZE = 1000

class EmojiClassifier(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, EMBEDDING_SIZE, padding_idx=0)
        self.lstm = nn.LSTM(
            input_size = EMBEDDING_SIZE,                                                             
            hidden_size = HIDDEN_SIZE,
            batch_first = True,
        )
        self.linear = nn.Linear(HIDDEN_SIZE, len(LABELS))

    def forward(self, input, lens):
        embedded = self.embedding(input)
        _, (hidden, _) = self.lstm(
            pack_padded_sequence(embedded, lens, batch_first=True, enforce_sorted=False)
        )
        # return last layer
        return self.linear(hidden[-1])
