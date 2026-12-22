# News Topic Classification in English, isiXhosa and chiShona

Multinomial logistic regression in PyTorch that sorts news articles into topics (business, health, politics, sports and so on) for three languages, using the MasakhaNEWS dataset.

Done for CSC2042S (Machine Learning) at the University of Cape Town, 2026.

## The problem

Given a news article, predict its topic. The three languages are very different to work with:

- **English:** 3,309 training articles across 6 topics, fairly balanced.
- **chiShona:** 1,288 articles across 4 topics, balanced.
- **isiXhosa:** only 1,032 articles across 5 topics, and badly imbalanced (350 entertainment articles but only 50 business).

![Class distribution](figures/class_distribution.png)

## What I did

- Built the model myself in PyTorch: one linear layer plus softmax, trained with mini-batch SGD, cross-entropy loss and early stopping on validation accuracy.
- Compared two text features: bag-of-words counts and TF-IDF (scikit-learn).
- Tuned learning rate, batch size, vocabulary size and minimum word frequency for each language and feature type, using a two-stage grid search.
- Looked inside the trained English model to see which words push it towards each topic.
- Tried upsampling and downsampling to handle the isiXhosa class imbalance.
- Tested whether training isiXhosa together with chiShona or English helps it.
- Evaluated everything with accuracy, micro and macro precision, recall and F1, and confusion matrices.

## Results

Best model per language on the test set (TF-IDF features):

| Language | Test accuracy | Macro F1 |
|---|---|---|
| English | 90.8% | 0.905 |
| isiXhosa | 90.9% | 0.824 |
| chiShona | 93.0% | 0.930 |

- **TF-IDF needs a much bigger learning rate.** Its rows are normalised, so small learning rates barely move the weights. The best learning rate was 10 for all three languages.
- **The English model learned sensible words.** Sports leans on "olympic", "team" and "champion"; health on "covid", "nhs" and "hospital"; technology on "cyber", "data" and "app".
- **Rebalancing helped isiXhosa's rare topics.** Upsampling at rate 0.75 raised macro F1 from 0.800 to 0.828. Downsampling at rate 0.5 gave the best accuracy (91.2%).
- **The second language matters.** Training isiXhosa with chiShona (a related Bantu language) kept its results about the same. Adding English hurt, with macro F1 dropping to 0.633, because the much larger English data crowded isiXhosa words out of the shared vocabulary.

![Stage 2 grid search](figures/grid_stage2.png)

## Tools

Python, PyTorch, scikit-learn, pandas, NumPy, Matplotlib, Jupyter

## Files

- `news_classification.ipynb`: all the code, outputs and analysis
- `report.pdf`: the write-up (design, tuning, results, discussion)
- `results/`: CSV tables the notebook writes (grid search, best models on test, top English words, isiXhosa sampling and bilingual results)
- `figures/`: plots the notebook saves (class balance, grid heatmaps, loss curves, confusion matrices)
- `requirements.txt`: package versions I used

## Running it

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

Then open `news_classification.ipynb` and run all cells (about 12 minutes on a laptop). Everything is seeded (`SEED = 42`), so the numbers come out the same.
