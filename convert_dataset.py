DATASET_IN = "Emoji_Prediction_Datasets_MMS"
DATASET_OUT = "emoji_prediction"

import csv
from emoji import demojize
from pathlib import Path

def get_labeled_samples(paths, emoji_to_label=None, emoji_to_text=None):
    if not emoji_to_label:
        emoji_to_label = dict()
    if not emoji_to_text:
        emoji_to_text = dict()
    next_label = 0

    sample_list = []
    label_list = []

    for path in paths:
        with open(path) as csvfile:
            reader = csv.reader(csvfile)
            reader.__next__() # skip header
            for _, sample, emoji in reader:
                if not sample or not emoji or ";" in emoji:
                    continue
                if emoji not in emoji_to_label:
                    try:
                        emoji_to_text[emoji] = demojize(emoji).replace(":", "_")
                    except:
                        pass
                    emoji_to_label[emoji] = next_label
                    next_label += 1
                sample_list.append(sample)
                label_list.append(emoji_to_label[emoji])
    return sample_list, label_list, emoji_to_label, emoji_to_text

train_csvs = Path(DATASET_IN).glob("*dev.csv")
test_csvs = Path(DATASET_IN).glob("*test.csv")

samples, labels, label_map, text_map = get_labeled_samples(train_csvs)
assert len(samples) == len(labels)

with open(f"{DATASET_OUT}/train_labels.txt", "w") as file:
    file.writelines(f"{l}\n" for l in labels)
    
with open(f"{DATASET_OUT}/train_text.txt", "w") as file:
    file.writelines(f"{s.strip().replace("\n", "")}\n" for s in samples)

samples, labels, label_map, text_map = get_labeled_samples(test_csvs, label_map, text_map)
assert len(samples) == len(labels)

with open(f"{DATASET_OUT}/test_labels.txt", "w") as file:
    file.writelines(f"{l}\n" for l in labels)
    
with open(f"{DATASET_OUT}/test_text.txt", "w") as file:
    file.writelines(f"{s.strip().replace("\n", "")}\n" for s in samples)

# mapping.txt
with open(f"{DATASET_OUT}/mapping.txt", "w") as file:
    file.writelines(
        f"{l}\t{e}\t{text_map.get(e, "_unknown_emoji_")}\n"
        for e, l in label_map.items()
    )