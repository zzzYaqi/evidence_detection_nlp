# Evidence Detection — SVM (TF-IDF) vs BiGRU (GloVe)

**Pairwise sequence classification:** given a *claim* and a candidate
*evidence* sentence, decide whether the evidence is relevant to the
claim. Two complementary approaches — a tuned classical ML pipeline
and a deep recurrent model — implemented and compared end-to-end.

By **DetectiveZ** (Yaqi Zhao, Ruoqing Zheng).

![Poster — DetectiveZ team summary of the project](poster.jpg)

---

## Headline result

Two very different model families end up **within 0.3 percentage points
of each other** on the held-out dev set — the tuned classical pipeline
just edges out the deep model:

| Final model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---:|---:|---:|---:|---:|
| **SVM (TF-IDF, rbf, C=10, γ=1)** | **0.834** | 0.801 | 0.756 | 0.774 | 0.756 |
| **BiGRU + GloVe + Attention** | 0.831 | 0.798 | 0.750 | 0.768 | 0.750 |

Per-baseline numbers (dev-set accuracy, all 8 traditional combinations
plus the deep-learning ablation ladder) are reproduced in the relevant
notebook outputs and in [`poster.jpg`](poster.jpg).

---

## Approach

### Shared input representation

Each `(claim, evidence)` pair is collapsed to a single feature vector
by taking the **element-wise absolute difference** of the two
sentence embeddings — `|emb(claim) − emb(evidence)|`. This works for
both the sparse TF-IDF vectors (SVM/LR/NB path) and the dense
Word2Vec/GloVe vectors (deep-learning path).

### Traditional ML — `01_traditional_ml_svm.ipynb`

* **Preprocessing**: lowercase → strip punctuation → tokenise (NLTK) →
  optional stop-word removal → WordNet lemmatisation.
* **Two embeddings tested**: TF-IDF and Word2Vec (skip-gram,
  `vector_size=100`).
* **Four classifiers tested**: Logistic Regression, Multinomial Naive
  Bayes, SVM with RBF kernel, SVM with linear kernel — so eight
  embedding × classifier combinations in total.
* **Headline**: TF-IDF dominated Word2Vec across every classifier.
  SVM(rbf)+TF-IDF won and was selected for grid search.
* **Grid search**: 5-fold CV over `C ∈ {0.1, 1, 10, 100, 1000}` and
  `γ ∈ {1, 0.1, 0.01, 0.001, 0.0001}`. Best: `C=10, γ=1`.
* **Final dev-set accuracy: 0.834** (up from 0.821 baseline).

### Deep learning — `02_deep_learning_bigru.ipynb`

A **dual-tower Bi-GRU** with attention, ~9.2 M parameters total
(1.0 M trainable; GloVe embeddings frozen):

```
claim ──► Embedding (GloVe 100d, frozen) ──► Bi-GRU 128 ──► Bi-GRU 128 ──┐
                                                                          ├─► Attention
evidence ► Embedding (GloVe 100d, frozen) ──► Bi-GRU 128 ──► Bi-GRU 128 ──┘       │
                                                                                  ▼
                                                Concatenate(claim, evidence, attn)
                                                       │
                                                       ▼
                                              Dense 128 (relu) ► Dropout 0.7 ► sigmoid
```

* Pre-trained **GloVe 6B 100d** embeddings (non-trainable).
* **Attention** across the two final BiGRU hidden states, concatenated
  with both towers before a 128-unit ReLU dense + 70 % dropout for
  regularisation.
* Trained 5 epochs, Adam + binary cross-entropy, batch 32.
* **Ablation ladder reported in the notebook**: 1× GRU 77.2 % → 2× BiGRU
  + Attention 79.3 % → + GloVe 81.2 % → + hyper-param tuning **83.1 %**.

### Model cards

`03_svm_model_card.ipynb` and `04_bigru_model_card.ipynb` build
[Hugging Face](https://huggingface.co/docs/huggingface_hub/main/en/guides/model-cards)
`ModelCard` objects from the two final models — standard one-page
documentation covering training data, hyper-parameters, hardware,
results, biases, and limitations.

---

## Notebooks

| # | Notebook | What it does |
|---|---|---|
| 01 | [`01_traditional_ml_svm.ipynb`](01_traditional_ml_svm.ipynb) | Full classical ML pipeline + 8-model comparison + grid search |
| 02 | [`02_deep_learning_bigru.ipynb`](02_deep_learning_bigru.ipynb) | Dual-tower BiGRU + Attention + GloVe |
| 03 | [`03_svm_model_card.ipynb`](03_svm_model_card.ipynb) | Generates the SVM Hugging Face model card |
| 04 | [`04_bigru_model_card.ipynb`](04_bigru_model_card.ipynb) | Generates the BiGRU Hugging Face model card |

All notebooks have **outputs preserved** so GitHub renders the actual
training curves, grid-search progress, and final tables inline — no
need to clone or re-run anything to see the results.

---

## Reproducing the work

```bash
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet')"
```

Then place the following files alongside the notebooks (not committed
to this repo — see notes below):

* `train.csv` and `dev.csv` — the labelled claim–evidence pairs.
* `glove.6B.100d.txt` — Stanford's pretrained GloVe vectors
  ([download](https://nlp.stanford.edu/projects/glove/)).
* `COMP34812_modelcard_template.md` — Jinja template used by the model-
  card notebooks.

Open each notebook in Jupyter / Colab and run the cells top-to-bottom.

---

## Data & artefacts not in this repo

* **The dataset** (`train.csv`, `dev.csv`) is not redistributable, so
  it's `.gitignore`-d.
* **Trained model files** are large (BiGRU `.keras` ≈ 190 MB, SVM
  `.pkl` ≈ 7 MB) and live on the team's Google Drive; the download
  links are inside each notebook's opening markdown cell.
* The **detailed task brief** lives at [`docs/task_brief.pdf`](docs/task_brief.pdf)
  for context on the evaluation protocol.

---

## Authors

A team project by **DetectiveZ** — Yaqi Zhao & Ruoqing Zheng.
