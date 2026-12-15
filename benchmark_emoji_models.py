"""Compare the two app models on identical held-out rows.

Run from the project root:
    .venv/bin/python benchmark_emoji_models.py --examples 10000

The default seed is 42. Use --examples 100 for a shorter run.
Training counts in the report are notebook defaults.
"""

import argparse
import gc
import random
import sys
from array import array
from collections import Counter
from time import perf_counter

from backend.device import select_device
from backend.inference import NOTEBOOKS_DIR, custom_model, load_custom_model
from backend.lfm3_inference import load_lfm3_model, predict_lfm3
from backend.model_arch import label_to_emoji


def load_test_examples(count, seed):
    data_dir = NOTEBOOKS_DIR / "emoji_prediction"
    texts_path = data_dir / "test_text.txt"
    labels_path = data_dir / "test_labels.txt"
    with texts_path.open(encoding="utf-8") as texts:
        eligible = array("I", (index for index, text in enumerate(texts) if text.strip()))
    if not 1 <= count <= len(eligible):
        raise ValueError(f"--examples must be between 1 and {len(eligible):,} nonblank rows.")

    selected = set(random.Random(seed).sample(eligible, count))
    with texts_path.open(encoding="utf-8") as texts:
        with labels_path.open(encoding="utf-8") as labels:
            return [
                (text.rstrip("\r\n"), label_to_emoji[int(label)][0])
                for index, (text, label) in enumerate(zip(texts, labels, strict=True))
                if index in selected
            ]


def evaluate(name, predict, model, examples):
    expected = Counter(emoji for _, emoji in examples)
    predicted = Counter()
    true_positives = Counter()
    top_three_correct = 0
    seconds = 0.0
    model_size_mib = sum(p.numel() * p.element_size() for p in model.parameters()) / 2**20
    device = str(next(model.parameters()).device)
    print(f"{name}: warming up on {device}", file=sys.stderr, flush=True)
    for text, _ in examples[:5]:
        predict(text)

    for index, (text, actual) in enumerate(examples, start=1):
        start = perf_counter()
        result = predict(text)
        seconds += perf_counter() - start
        if not result:
            raise RuntimeError(f"{name} returned no predictions for sample {index}.")
        ranked = [entry["emoji"] for entry in result]
        first = ranked[0]
        predicted[first] += 1
        if first == actual:
            true_positives[actual] += 1
        top_three_correct += actual in ranked[:3]
        if index == 1 or index % 250 == 0 or index == len(examples):
            print(f"{name}: {index:,}/{len(examples):,}", file=sys.stderr, flush=True)

    # F1 for a class is 2*TP / (actual count + predicted count).
    # Assign zero when the class is absent from both sets.
    classes = {emoji for emoji, _ in label_to_emoji.values()}
    macro_f1 = sum(
        2 * true_positives[emoji] / max(1, expected[emoji] + predicted[emoji])
        for emoji in classes
    ) / len(classes)
    count = len(examples)
    return (
        f"{count:,}",
        f"{sum(true_positives.values()) / count:.2%}",
        f"{top_three_correct / count:.2%}",
        f"{macro_f1:.2%}",
        f"{1000 * seconds / count:.2f} ms",
        f"{model_size_mib:,.1f} MiB",
    ), device


def benchmark_lstm(examples, device):
    model, vocab = load_custom_model(device=device)
    return evaluate("LSTM", lambda text: custom_model(text, model, vocab), model, examples)


def benchmark_lfm3(examples, device):
    loaded = load_lfm3_model(device=device)
    if loaded is None:
        raise FileNotFoundError("Missing LFM3 bundle. Extract it to notebooks/lfm3-emoji/.")
    model, _, mapping, _ = loaded
    expected = {emoji for emoji, _ in label_to_emoji.values()}
    if {entry["emoji"] for entry in mapping.values()} != expected:
        raise ValueError("The LSTM and LFM3 emoji sets differ.")
    return evaluate("LFM3 LoRA", lambda text: predict_lfm3(text, loaded), model, examples)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--examples", type=int, default=10_000, help="Sample size (default: 10000).")
    parser.add_argument("--seed", type=int, default=42, help="Test sampling seed (default: 42).")
    parser.add_argument(
        "--device", choices=("auto", "cuda", "mps", "cpu"), default="auto",
        help="Device for both models. Auto tries CUDA, then MPS, then CPU.",
    )
    args = parser.parse_args()

    try:
        device = select_device(args.device)
    except RuntimeError as error:
        parser.error(str(error))
    examples = load_test_examples(args.examples, args.seed)
    print(f"Loading LSTM on {device}", file=sys.stderr, flush=True)
    lstm, lstm_device = benchmark_lstm(examples, device)
    gc.collect()
    print(f"Loading LFM3 LoRA on {device}", file=sys.stderr, flush=True)
    lfm3, lfm3_device = benchmark_lfm3(examples, device)

    print("| Metric | LSTM | LFM3 LoRA |")
    print("| --- | ---: | ---: |")
    print("| Training examples (notebook default) | 100,000 | 20,000 |")
    print("| Training epochs (notebook default) | 5 | 1 |")
    metrics = (
        "Test examples", "Top-1 accuracy", "Top-3 accuracy", "Macro F1",
        "Average inference time", "Model size (parameter memory)",
    )
    for metric, left, right in zip(metrics, lstm, lfm3, strict=True):
        print(f"| {metric} | {left} | {right} |")
    print(f"\nSeed: {args.seed}. Devices: LSTM {lstm_device}, LFM3 {lfm3_device}.")
    print("Both models use the same sample of nonblank test rows.")
    print("Macro F1 averages all emoji classes. Timings include tokenization and "
          "ranking, excluding model loading and warm-up.")
    print("Model size counts loaded parameters, including the LFM3 backbone, adapter, and head.")


if __name__ == "__main__":
    main()
