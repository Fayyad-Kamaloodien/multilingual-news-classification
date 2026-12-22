# Multilingual News Topic Classification (English, isiXhosa, chiShona)

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)

Multinomial logistic regression in PyTorch that sorts news articles into topics for three languages, two of them low-resource South African and Zimbabwean languages, using the MasakhaNEWS dataset.

**Highlights**
- Built and trained the model myself in PyTorch, with early stopping, across 3 languages × 2 text representations.
- Reached 91 to 93% test accuracy for all three languages.
- Tackled class imbalance in isiXhosa with up- and downsampling, and tested cross-lingual training.

## Results

Best model per language on the test set (TF-IDF features):

| Language | Training articles | Test accuracy | Macro F1 |
|---|---|---|---|
| English | 3,309 | 90.8% | 0.905 |
| isiXhosa | 1,032 | 90.9% | 0.824 |
| chiShona | 1,288 | **93.0%** | **0.930** |

- **TF-IDF needs a much bigger learning rate.** Its rows are normalised, so small learning rates barely move the weights. The best learning rate was 10 for all three languages.
- **The English model learned sensible words.** Sports leans on "olympic", "team" and "champion"; health on "covid", "nhs" and "hospital"; technology on "cyber", "data" and "app".
- **Rebalancing helped isiXhosa's rare topics.** isiXhosa has 350 entertainment articles but only 50 business ones. Upsampling at rate 0.75 raised macro F1 from 0.800 to 0.828, and downsampling at rate 0.5 gave the best accuracy (91.2%).
- **Language similarity matters in multilingual training.** Training isiXhosa with chiShona, a related Bantu language, kept its results about the same. Adding English hurt (macro F1 0.633), because the much larger English data crowded isiXhosa words out of the shared vocabulary.

![Grid search heatmaps](figures/grid_stage2.png)

## Approach

1. **Data:** join headline and body, encode labels, and fit the vocabulary on training data only to avoid leakage.
2. **Model:** one linear layer plus softmax (`nn.Linear` + cross-entropy), mini-batch SGD and early stopping on validation accuracy.
3. **Features:** bag-of-words counts vs TF-IDF (scikit-learn), kept sparse and converted per mini-batch.
4. **Tuning:** two-stage grid search over learning rate, batch size, vocabulary size and minimum document frequency for every language and feature type.
5. **Analysis:** inspection of learned weights, class-imbalance experiments, bilingual training, and micro and macro metrics with confusion matrices.

## Repository structure

```
├── news_classification.ipynb   # all code, outputs and analysis
├── report/
│   └── report.pdf              # written report: design, tuning, results, discussion
├── results/                    # CSV tables written by the notebook
├── figures/                    # plots saved by the notebook
└── requirements.txt            # package versions used
```

## Getting started

```
python -m venv .venv
.venv\Scripts\activate      # Windows
source .venv/bin/activate   # macOS / Linux
pip install -r requirements.txt
```

PyTorch runs on the CPU, so no GPU is needed. The dataset isn't included: download MasakhaNEWS and put the files so this path exists next to the notebook:

```
data/{eng,xho,sna}/{train,dev,test}.tsv
```

Then open `news_classification.ipynb` and run all cells (about 12 minutes on a laptop). Everything is seeded (`SEED = 42`), so the results reproduce.

## Built with

Python, PyTorch, scikit-learn, pandas, NumPy, Matplotlib, Jupyter

## Acknowledgements

- Coursework for CSC2042S (Machine Learning), University of Cape Town, 2026. Published with the course convenor's permission.
- Dataset: MasakhaNEWS, news topic classification for African languages, from the Masakhane research community.
