<div align="center">

# 🚀 LENDING CLUB LOAN DEFAULT PREDICTION
### *Can a neural network spot a defaulting borrower — before the money leaves the bank?* 🧠💸

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.22-FF6F00?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-3.16-D00000?logo=keras&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![ROC-AUC](https://img.shields.io/badge/ROC--AUC-0.667-success)
![Dataset](https://img.shields.io/badge/Loans-9%2C578-blueviolet)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

**A deep-learning credit-risk engine** that reads a borrower's application profile and predicts
the probability their loan will **not be fully paid** — trained on 9,578 real Lending Club loans,
engineered through correlation pruning & feature crafting, and honest about what the data can (and can't) say.

[**📓 Notebook**](notebook/Lending_Club_Loan_Default_Prediction.ipynb) · [**📄 Writeup (PDF)**](submission_pdfs/01_Writeup_Lending_Club_Report.pdf) · [**🖼️ Screenshots (PDF)**](submission_pdfs/02_Screenshots_Lending_Club.pdf) · [**💻 Code PDF**](submission_pdfs/03_Notebook_Code_Lending_Club.pdf) · [**⚙️ Pipeline script**](lending_club_analysis.py)

</div>

---

## ⚡ TL;DR — The Numbers That Matter

| | **Keras Neural Network** | Logistic Regression | "Predict everyone pays" |
|---|---|---|---|
| 🎯 ROC-AUC | **0.667** | 0.672 | 0.500 |
| 🏆 Accuracy | 0.658 | 0.656 | 0.840 |
| 🎯 Precision | 0.242 | 0.242 | 0.000 |
| 🔎 Recall | **0.534** | 0.537 | **0.000** |
| ⭐ F1 | **0.333** | 0.333 | 0.000 |

> 💡 **The plot twist:** the naive model scores 84% accuracy while catching **zero** defaulters.
> This network finds **164 of 307 defaults** on the untouched test set — that's the difference between a model that *looks* smart and one that actually works. 🏦💥

---

## 🗺️ The Mission

For a lender, approving a loan that never comes back is pure loss; rejecting a good borrower is opportunity burned.
This project builds a **Keras/TensorFlow neural network** that ranks new applications by default risk using only
information known *before funding* — no leakage, no post-loan peeking. 🔮

```mermaid
flowchart LR
    A[📊 9,578 loans<br/>84% paid / 16% default] --> B[🔍 EDA<br/>risk drivers exposed]
    B --> C[🛠️ Feature engineering<br/>one-hot · pruning · caps]
    C --> D[🧠 Keras NN<br/>64 → 32 → 16 + dropout]
    D --> E[📈 ROC-AUC 0.667<br/>Recall 0.534]
    E --> F{Deploy?}
    F -->|threshold by<br/>loss cost| G[🏦 Smarter lending]
```

---

## 📊 The Data — 9,578 Loans, One Brutal Imbalance

| Fact | Value |
|---|---|
| Rows × columns | 9,578 × 14 |
| Missing values / duplicates | **0 / 0** — squeaky clean |
| Fully paid (0) | 8,045 (**84.0%**) |
| Not fully paid (1) | 1,533 (**16.0%**) |
| Split (stratified) | Train 6,512 · Validation 1,150 · **Test 1,916 (untouched)** |

<img src="outputs/figures/target_distribution.png" width="560" alt="Target distribution">

### 🔍 EDA discoveries that drove every later decision

- 🏢 **`small_business` loans are the riskiest segment — 27.8% default**, vs ~11% for `major_purchase` / `credit_card`
- 🚦 Borrowers **not** meeting `credit.policy` default at **27.8%** — double the 13.2% of those who meet it
- 📈 Risk rises *monotonically* with interest rate (5% → 25%), inquiries (12% → 32%) and revolving utilisation
- 📉 Risk *falls* with FICO score — 31% default below 660, just 7% above 750
- 🐋 `revol.bal` is a monster: max **$1,207,359** vs a median of ~$8,596 (skewness 11.2!) — it needs taming before a neural net sees it

<img src="outputs/figures/default_rate_by_binned_features.png" width="760" alt="Binned default rates">

---

## 🛠️ Feature Engineering — Where the Model Is Really Built

### 1️⃣ Categorical → discrete (Task 1)
`purpose` (7 nominal categories) → **one-hot encoding** into 7 binary columns. No fake ordering, honest segments.

### 2️⃣ Correlation pruning (Task 3) — the great FICO sacrifice ⚔️
The training correlation scan found exactly **one** pair above |r| = 0.70:

| Pair | r | Verdict |
|---|---|---|
| `int.rate` ↔ `fico` | **−0.709** | Drop `fico`, keep `int.rate` (the lender's own risk price) |

After pruning + engineering, the strongest remaining pair is only |r| = 0.56. Multicollinearity: eliminated. 🎯

<img src="outputs/figures/int_rate_vs_fico.png" width="620" alt="Interest rate vs FICO">

### 3️⃣ Outlier capping + crafted features
- ✂️ Winsorised at the train 99th percentile (`revol.bal` $1.21M → ~$164k, inquiries 33 → 9, …)
- 🪵 `log_revol_bal = log1p(revol.bal)` — skewness 11.2 → ~1
- 📅 `credit_line_years = days.with.cr.line / 365.25` — interpretable credit age
- 💳 `installment_to_income_ratio = (installment × 12) / exp(log.annual.inc)` — real debt-service burden

➡️ **19 final features**, standardised with a train-fitted scaler. Zero leakage: *everything* is fitted on training data only.

---

## 🧠 The Neural Network

| Layer | Output | Activation | Params |
|---|---|---|---|
| Input | `(None, 19)` | — | 0 |
| Dense | `(None, 64)` | ReLU + Dropout(0.20) | 1,280 |
| Dense | `(None, 32)` | ReLU + Dropout(0.20) | 2,080 |
| Dense | `(None, 16)` | ReLU + Dropout(0.20) | 528 |
| Dense (out) | `(None, 1)` | Sigmoid | 17 |
| **Total** | | | **3,905** |

- ⚖️ **Balanced class weights** (default ≈ 2.6×) — the 16% minority refuses to be ignored
- 🛑 **Early stopping** on validation loss (patience 12; delivered run stopped at epoch 49, best weights restored)
- 🏆 Architecture chosen by **validation ROC-AUC** from a 10-config grid — never by peeking at the test set
- 🎛️ Adam (lr 0.001) · binary cross-entropy · batch 64 · max 100 epochs

<img src="outputs/figures/training_curves.png" width="760" alt="Training curves">

---

## 📈 Results — Proof, Not Promises

<table>
<tr>
<td align="center"><b>Confusion Matrix (test, thr = 0.5)</b><br><img src="outputs/figures/confusion_matrix.png" width="330" alt="Confusion matrix"></td>
<td align="center"><b>ROC Curve — AUC 0.667</b><br><img src="outputs/figures/roc_curve.png" width="330" alt="ROC curve"></td>
</tr>
</table>

- ✅ **164 / 307 defaults caught** (recall 0.534) at 24.2% precision — roughly **1 in 4 flags is a true default**, against a 16% base rate
- ✅ Validation-tuned threshold (0.45) lifts recall to 0.635 at 22.6% precision but leaves F1 unchanged (0.334) — the default 0.5 operating point is honest
- ✅ Competitive with logistic regression (AUC 0.672) on a small tabular set where the signal is largely additive — no inflated claims, just a clean, reproducible deep-learning pipeline

### 🎯 What the network actually learned (permutation importance)

<img src="outputs/figures/permutation_importance.png" width="640" alt="Permutation importance">

`int.rate` → inquiries → `credit.policy` → income → utilisation. The model's top drivers **exactly mirror the EDA risk gradient** — a beautiful sanity check that it learned real credit economics, not artefacts. 🧠✨

---

## 📁 Repository Map

```
Lending-Club-loan-default-prediction/
├── 📓 notebook/Lending_Club_Loan_Default_Prediction.ipynb   ← executed end-to-end notebook
├── ⚙️  lending_club_analysis.py                              ← one-command reproducible pipeline
├── 📄 submission_pdfs/
│   ├── 01_Writeup_Lending_Club_Report.pdf                   ← 12-page formal report
│   ├── 02_Screenshots_Lending_Club.pdf                      ← captioned evidence album
│   └── 03_Notebook_Code_Lending_Club.pdf                    ← notebook as print-ready PDF
├── 📊 outputs/
│   ├── figures/          ← 11 charts (EDA, heatmap, curves, ROC, ...)
│   ├── model/            ← lending_club_default_model.keras + preprocessor.pkl
│   ├── metrics.json      ← full test metrics for NN + baseline
│   ├── predictions_test.csv / permutation_importance.csv
├── 🗂️  data/loan_data.csv + input.csv + output.csv         ← all three brief datasets (imported & validated)
├── 🔨 build_notebook.py / build_pdfs.py                     ← generators for the .ipynb & PDFs
├── 🧩 make_input_output.py                                  ← derives input.csv / output.csv from loan_data.csv
└── 📋 requirements.txt / README.md
```

## 🚀 Run It in 60 Seconds

```bash
git clone https://github.com/maddurvignesh/Lending-Club-loan-default-prediction.git
cd Lending-Club-loan-default-prediction
pip install -r requirements.txt
python lending_club_analysis.py
```

That's it — EDA plots, the trained Keras model, metrics and predictions are regenerated under `outputs/`.
Or simply open the notebook top-to-bottom. Seeds are fixed (42); expect ≈ ±0.01 AUC seed variation on CPU.

## ⚠️ Honest Limitations (because real data science admits them)

- 🔑 `int.rate` partially encodes Lending Club's *own* risk judgement — a production scorecard for unpriced applicants should re-validate without it
- 🎚️ AUC ≈ 0.67 is solid for application-time data, not clairvoyance — behavioural/post-funding data would be needed for more
- 💸 The operating threshold should come from **loss economics** (cost of a missed default vs a wrongly declined loan), not F1 alone
- 🌱 Next steps: seed ensembling, calibrated probabilities, tuned GBM comparison, SMOTE-vs-weights ablation, segment thresholds

## 🏁 Conclusion

Four tasks, one pipeline, zero leakage: **one-hot transformation → EDA → correlation pruning + feature crafting →
a regularised Keras network** that ranks default risk at AUC 0.67 and actually finds defaulters — unlike the 84%-accurate
model that finds none. Every number above is reproducible from `lending_club_analysis.py`. 🎯

---

<div align="center">

**Built with 🐍 Python · ⚡ TensorFlow/Keras · 📓 Jupyter · 📊 scikit-learn**

⭐ Star this repo if a neural network outsmarting a coin flip impressed you — then go build a better credit model. 🏦🚀

</div>
