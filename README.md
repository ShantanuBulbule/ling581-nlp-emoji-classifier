# Emoji NLP

## Local App
To run the app locally:
```
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
npm ci
```
Start the backend:
```
.venv/bin/python -m uvicorn backend.app:app --port 8000
```
Start the frontend (in a separate terminal):
```
npm run dev
```

To access the app, open `http://localhost:5173`. The app returns responses from both of the pre-trained models (the fine-tuned model and the LSTM).

## Train the LSTM on Google Colab

1. Open [notebooks/emoji_classifier.ipynb](notebooks/emoji_classifier.ipynb) in Google Colab. Select **Runtime → Change runtime type → GPU**.
2. Copy the five files below to **My Drive/emoji_prediction/**.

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

## AI-Assisted Coding Statement
AI (Gemma 4 31B) was used for assistance in using the PyTorch API to implement the LSTM model. ChatGPT 6.2 Sol was used to help with building the front end application along with setting up training for the fine-tuned LFM3 model and testing.

## Citations

`tweeteval_emoji` is taken from the TweetEval dataset:
```bibtex
@inproceedings{barbieri2018semeval,
  title={Semeval 2018 task 2: Multilingual emoji prediction},
  author={Barbieri, Francesco and Camacho-Collados, Jose and Ronzano, Francesco and Espinosa-Anke, Luis and 
    Ballesteros, Miguel and Basile, Valerio and Patti, Viviana and Saggion, Horacio},
  booktitle={Proceedings of The 12th International Workshop on Semantic Evaluation},
  pages={24--33},
  year={2018}
}
```

`emoji_prediction` is a subset of the data provided by the *Emoji Prediction: Extensions and Benchmarking* paper:
```bibtex
Ma, Weicheng, Ruibo Liu, Lili Wang, and Soroush Vosoughi. “Emoji Prediction: Extensions and Benchmarking.” arXiv preprint arXiv:2007.07389 (2020).

@article{ma2020emoji,
title={Emoji Prediction: Extensions and Benchmarking},
author={Ma, Weicheng and Liu, Ruibo and Wang, Lili and Vosoughi, Soroush},
journal={arXiv preprint arXiv:2007.07389},
year={2020}}
```
