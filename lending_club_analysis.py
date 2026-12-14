"""
Lending Club Loan Default Prediction
====================================
Course-End Project 1 - Deep Learning with Keras and TensorFlow

Tasks covered
-------------
1. Feature transformation  : one-hot encode the nominal categorical
                             variable ``purpose`` into discrete binary columns.
2. Exploratory data analysis : target balance, default rate by purpose and
                             credit.policy, distributions by target, binned
                             default rates, correlation heatmap.
3. Additional feature engineering
                           : correlation pruning (|r| > 0.7), outlier capping,
                             skewed-feature handling (``log_revol_bal``),
                             interpretable engineered features
                             (``installment_to_income_ratio``,
                             ``credit_line_years``).
4. Modelling               : Keras / TensorFlow feed-forward neural network
                             for binary classification
                             (``not.fully.paid``: 1 = defaulted / not fully
                             paid, 0 = fully paid), with class weights to
                             handle the ~84/16 class imbalance.

The project brief supplies three datasets, all imported by ``load_data``:
``loan_data.csv`` (full loan table, used for EDA), ``input.csv`` (feature
matrix) and ``output.csv`` (target labels ``not.fully.paid``). They are
validated row by row to describe the same 9,578 loans.

Usage
-----
    python lending_club_analysis.py
    python lending_club_analysis.py --data data/loan_data.csv --input data/input.csv --output data/output.csv --epochs 100

Outputs (outputs/)
    figures/*.png          EDA plots, training curves, confusion matrix, ROC
    model/*.keras          trained Keras model
    model/preprocessor.pkl fitted preprocessing config + scaler (pickle)
    metrics.json           test-set metrics for the NN and a logistic baseline
    predictions_test.csv   test-set predictions with probabilities
    permutation_importance.csv
"""

import argparse
import json
import pickle
import warnings
from pathlib import Path

import matplotlib

if __name__ == "__main__":
    # Headless file output when run as a script; when imported by the
    # notebook, leave the notebook's inline backend untouched so that
    # plt.show() embeds figures in the notebook.
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

TARGET = "not.fully.paid"
RANDOM_STATE = 42
CORRELATION_THRESHOLD = 0.70
# Features with extreme right skew / outliers (skewness > 3 in the raw data).
OUTLIER_CAP_FEATURES = ["revol.bal", "inq.last.6mths", "delinq.2yrs", "pub.rec", "days.with.cr.line"]
CAP_QUANTILE = 0.99

PALETTE = {"paid": "#2E86AB", "default": "#E94F37"}
sns.set_theme(style="whitegrid", palette="deep")


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_data(path, input_path=None, output_path=None):
    """Import the three datasets required by the brief and validate alignment.

    Parameters
    ----------
    path        : loan_data.csv - full loan table (features + target), used for EDA
    input_path  : input.csv     - feature matrix, one row per loan
                  (defaults to input.csv next to loan_data.csv)
    output_path : output.csv    - target labels not.fully.paid, one row per loan
                  (defaults to output.csv next to loan_data.csv)

    Returns the full loan table assembled from input.csv + output.csv after
    checking it matches loan_data.csv row by row.
    """
    loan_path = Path(path)
    input_path = Path(input_path) if input_path is not None else loan_path.with_name("input.csv")
    output_path = Path(output_path) if output_path is not None else loan_path.with_name("output.csv")

    for p in (loan_path, input_path, output_path):
        if not p.exists():
            raise FileNotFoundError(
                f"Required dataset not found: {p} "
                "(run make_input_output.py to derive input.csv/output.csv from loan_data.csv)"
            )

    loan_data = pd.read_csv(loan_path)
    X_input = pd.read_csv(input_path)
    y_output = pd.read_csv(output_path)

    # 1) all three files must describe the same loans, one row each
    if not (len(loan_data) == len(X_input) == len(y_output)):
        raise ValueError(
            "Dataset row mismatch - loan_data.csv: "
            f"{len(loan_data)}, input.csv: {len(X_input)}, output.csv: {len(y_output)}"
        )

    # 2) input.csv must carry every predictor column of loan_data.csv
    feature_cols = [c for c in loan_data.columns if c != TARGET]
    missing = [c for c in feature_cols if c not in X_input.columns]
    if missing:
        raise ValueError(f"input.csv is missing feature columns: {missing}")

    # 3) output.csv must carry the target, aligned with loan_data.csv
    target_col = TARGET if TARGET in y_output.columns else y_output.columns[-1]
    y_output = y_output[target_col].astype(int)
    if not np.array_equal(y_output.to_numpy(), loan_data[TARGET].to_numpy()):
        raise ValueError(
            f"output.csv column '{target_col}' does not match loan_data.csv '{TARGET}' row by row"
        )

    print(
        f"Imported 3 datasets - loan_data.csv {loan_data.shape}, "
        f"input.csv {X_input.shape}, output.csv {y_output.shape} (aligned, target verified)"
    )
    # the modelling table is built from the brief's input (features) and output (labels)
    df = pd.concat([X_input[feature_cols], y_output.rename(TARGET)], axis=1)
    return df


# --------------------------------------------------------------------------- #
# 2. Exploratory data analysis
# --------------------------------------------------------------------------- #
def plot_target_distribution(df, out_dir):
    counts = df[TARGET].value_counts().sort_index()
    pct = df[TARGET].value_counts(normalize=True).sort_index() * 100
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(
        ["Fully paid\n(0)", "Not fully paid / default\n(1)"],
        counts.values,
        color=[PALETTE["paid"], PALETTE["default"]],
        edgecolor="white",
    )
    for bar, c, p in zip(bars, counts.values, pct.values):
        ax.annotate(f"{c:,}\n({p:.1f}%)", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    ha="center", va="bottom", fontsize=11)
    ax.set_title("Loan outcome distribution — highly imbalanced (84% / 16%)", fontsize=13, weight="bold")
    ax.set_ylabel("Number of loans")
    ax.set_ylim(0, counts.max() * 1.18)
    fig.tight_layout()
    fig.savefig(out_dir / "target_distribution.png", dpi=150)
    plt.close(fig)


def eda_summary(df):
    """Return a dict of key EDA findings (used in the report / notebook)."""
    by_purpose = (
        df.groupby("purpose")[TARGET].agg(["mean", "count"]).sort_values("mean", ascending=False)
    )
    by_policy = df.groupby("credit.policy")[TARGET].agg(["mean", "count"])
    corr_target = df.corr(numeric_only=True)[TARGET].drop(TARGET).sort_values()
    return {
        "shape": list(df.shape),
        "missing_per_column": df.isna().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "default_rate_overall": float(df[TARGET].mean()),
        "default_rate_by_purpose": by_purpose.round(4).to_dict("index"),
        "default_rate_by_credit_policy": by_policy.round(4).to_dict("index"),
        "correlation_with_target": corr_target.round(4).to_dict(),
        "purpose_categories": sorted(df["purpose"].unique().tolist()),
    }


def plot_default_rate_by_purpose(df, out_dir):
    g = df.groupby("purpose")[TARGET].agg(["mean", "count"]).sort_values("mean", ascending=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.barh(g.index, g["mean"] * 100, color=PALETTE["default"], edgecolor="white")
    for bar, rate, n in zip(bars, g["mean"], g["count"]):
        ax.annotate(f"{rate*100:.1f}%  (n={n:,})", (bar.get_width() + 0.4, bar.get_y() + bar.get_height() / 2),
                    va="center", fontsize=10)
    ax.axvline(df[TARGET].mean() * 100, color="black", linestyle="--", linewidth=1.2,
               label=f"Overall default rate ({df[TARGET].mean()*100:.1f}%)")
    ax.set_xlabel("Default rate (%)")
    ax.set_title("Default rate by loan purpose", fontsize=13, weight="bold")
    ax.set_xlim(0, g["mean"].max() * 100 * 1.35)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "default_rate_by_purpose.png", dpi=150)
    plt.close(fig)


def plot_default_rate_by_credit_policy(df, out_dir):
    g = df.groupby("credit.policy")[TARGET].agg(["mean", "count"])
    labels = ["Does not meet\ncredit policy (0)", "Meets\ncredit policy (1)"]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(labels, g["mean"].values * 100, color=[PALETTE["default"], PALETTE["paid"]], edgecolor="white")
    for bar, rate, n in zip(bars, g["mean"].values, g["count"].values):
        ax.annotate(f"{rate*100:.1f}%\n(n={n:,})", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    ha="center", va="bottom", fontsize=11)
    ax.set_ylabel("Default rate (%)")
    ax.set_title("Default rate by credit.policy", fontsize=13, weight="bold")
    ax.set_ylim(0, g["mean"].max() * 100 * 1.25)
    fig.tight_layout()
    fig.savefig(out_dir / "default_rate_by_credit_policy.png", dpi=150)
    plt.close(fig)


def plot_distributions_by_target(df, out_dir):
    cols = ["int.rate", "fico", "inq.last.6mths", "revol.util"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, col in zip(axes.flat, cols):
        sns.kdeplot(data=df, x=col, hue=TARGET, ax=ax, fill=True,
                    palette={0: PALETTE["paid"], 1: PALETTE["default"]}, linewidth=1.8)
        ax.set_title(col, fontsize=12, weight="bold")
        ax.set_ylabel("Density")
    fig.suptitle("Numeric feature distributions by loan outcome (0 = fully paid, 1 = default)",
                 fontsize=13, weight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_dir / "distributions_by_target.png", dpi=150)
    plt.close(fig)


def plot_binned_default_rates(df, out_dir):
    specs = [
        ("int.rate", [0, 0.09, 0.11, 0.13, 0.15, 1.0], "Interest rate"),
        ("fico", [0, 660, 690, 720, 750, 1000], "FICO score"),
        ("inq.last.6mths", [-1, 0, 1, 2, 4, 1000], "Inquiries (last 6 months)"),
        ("revol.util", [-1, 20, 40, 60, 80, 1000], "Revolving utilisation (%)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, (col, bins, label) in zip(axes.flat, specs):
        g = df.groupby(pd.cut(df[col], bins), observed=True)[TARGET].agg(["mean", "count"])
        bars = ax.bar([str(i) for i in g.index], g["mean"].values * 100, color="#2E86AB", edgecolor="white")
        for bar, rate in zip(bars, g["mean"].values):
            ax.annotate(f"{rate*100:.0f}%", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        ha="center", va="bottom", fontsize=9)
        ax.set_xlabel(label)
        ax.set_ylabel("Default rate (%)")
        ax.set_title(f"Default rate by {label}", fontsize=12, weight="bold")
        ax.tick_params(axis="x", rotation=30)
    fig.suptitle("Default risk rises monotonically with interest rate, inquiries and utilisation;\n"
                 "and falls as FICO score rises", fontsize=12, weight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_dir / "default_rate_by_binned_features.png", dpi=150)
    plt.close(fig)


def plot_correlation_heatmap(df, out_dir):
    numeric = df.select_dtypes(include=[np.number]).drop(columns=[TARGET])
    corr = numeric.corr()
    fig, ax = plt.subplots(figsize=(10, 7.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1,
                square=True, linewidths=0.5, ax=ax, annot_kws={"size": 9})
    ax.set_title("Correlation matrix (numeric features)", fontsize=13, weight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "correlation_heatmap.png", dpi=150)
    plt.close(fig)
    return corr


def plot_int_rate_vs_fico(df, out_dir):
    fig, ax = plt.subplots(figsize=(8, 5))
    for val, label, color in [(0, "Fully paid", PALETTE["paid"]), (1, "Default", PALETTE["default"])]:
        sub = df[df[TARGET] == val]
        ax.scatter(sub["fico"], sub["int.rate"] * 100, s=8, alpha=0.35, label=label, color=color)
    r = df["int.rate"].corr(df["fico"])
    ax.set_xlabel("FICO score")
    ax.set_ylabel("Interest rate (%)")
    ax.set_title(f"Interest rate vs FICO score (r = {r:.2f}) — strong negative correlation", fontsize=12, weight="bold")
    ax.legend(markerscale=3)
    fig.tight_layout()
    fig.savefig(out_dir / "int_rate_vs_fico.png", dpi=150)
    plt.close(fig)


def make_eda_plots(df, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_target_distribution(df, out_dir)
    plot_default_rate_by_purpose(df, out_dir)
    plot_default_rate_by_credit_policy(df, out_dir)
    plot_distributions_by_target(df, out_dir)
    plot_binned_default_rates(df, out_dir)
    corr = plot_correlation_heatmap(df, out_dir)
    plot_int_rate_vs_fico(df, out_dir)
    return corr


# --------------------------------------------------------------------------- #
# 1 + 3. Feature transformation & feature engineering
# --------------------------------------------------------------------------- #
def find_correlated_pairs(df_numeric, threshold=CORRELATION_THRESHOLD):
    """Return (pairs, dropped) using the standard upper-triangle scan.

    When |r| > threshold for a pair, the *later* column is dropped, so the
    earlier (kept) feature retains the shared signal.
    """
    corr = df_numeric.corr().abs()
    pairs, dropped = [], []
    cols = list(corr.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            if corr.iloc[i, j] > threshold:
                pairs.append((cols[i], cols[j], float(df_numeric.corr().iloc[i, j])))
                if cols[j] not in dropped:
                    dropped.append(cols[j])
    return pairs, dropped


def fit_preprocessing(train_df):
    """Fit correlation pruning and outlier caps on training data only."""
    numeric_cols = train_df.select_dtypes(include=[np.number]).columns.drop(TARGET).tolist()
    pairs, dropped = find_correlated_pairs(train_df[numeric_cols], CORRELATION_THRESHOLD)
    caps = {
        c: float(train_df[c].quantile(CAP_QUANTILE))
        for c in OUTLIER_CAP_FEATURES
        if c in train_df.columns
    }
    purpose_categories = sorted(train_df["purpose"].unique().tolist())
    return {
        "correlated_pairs": pairs,
        "dropped_correlated": dropped,
        "caps": caps,
        "purpose_categories": purpose_categories,
        "correlation_threshold": CORRELATION_THRESHOLD,
    }


def transform(df, config):
    """Apply fitted preprocessing. Returns (X DataFrame, y Series)."""
    X = df.copy()
    # --- outlier capping (winsorise at the train 99th percentile) ---
    for col, cap in config["caps"].items():
        if col in X.columns:
            X[col] = X[col].clip(upper=cap)
    # --- drop highly correlated features identified on train ---
    X = X.drop(columns=[c for c in config["dropped_correlated"] if c in X.columns])
    # --- engineered features (from retained features only) ---
    annual_inc = np.exp(X["log.annual.inc"])
    X["installment_to_income_ratio"] = (X["installment"] * 12) / annual_inc
    X["credit_line_years"] = X["days.with.cr.line"] / 365.25
    X = X.drop(columns=["days.with.cr.line"])  # replaced by credit_line_years
    X["log_revol_bal"] = np.log1p(X["revol.bal"])
    X = X.drop(columns=["revol.bal"])  # replaced by log version (skew 11.2 -> ~1)
    # --- 1. categorical -> discrete one-hot (purpose, 7 nominal categories) ---
    purpose_dummies = pd.get_dummies(X["purpose"], prefix="purpose", dtype=float)
    X = pd.concat([X.drop(columns=["purpose"]), purpose_dummies], axis=1)
    # ensure every fitted category is present (e.g. a split missing a rare one)
    for cat in config["purpose_categories"]:
        col = f"purpose_{cat}"
        if col not in X.columns:
            X[col] = 0.0
    # --- drop any remaining non-numeric / target ---
    y = X.pop(TARGET).astype(int)
    X = X.select_dtypes(include=[np.number])
    return X, y


def split_data(df, seed=RANDOM_STATE):
    """Stratified 68% train / 12% validation / 20% test split."""
    train_all, test = train_test_split(
        df, test_size=0.20, random_state=seed, stratify=df[TARGET]
    )
    train, val = train_test_split(
        train_all, test_size=0.15, random_state=seed, stratify=train_all[TARGET]
    )
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def prepare_matrices(train_df, val_df, test_df):
    """Fit preprocessing + scaler on train only; return scaled matrices + artefacts."""
    config = fit_preprocessing(train_df)
    X_train_raw, y_train = transform(train_df, config)
    X_val_raw, y_val = transform(val_df, config)
    X_test_raw, y_test = transform(test_df, config)
    # align columns exactly
    feature_names = list(X_train_raw.columns)
    X_val_raw = X_val_raw.reindex(columns=feature_names, fill_value=0.0)
    X_test_raw = X_test_raw.reindex(columns=feature_names, fill_value=0.0)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_val = scaler.transform(X_val_raw)
    X_test = scaler.transform(X_test_raw)
    config["scaler"] = scaler
    config["feature_names"] = feature_names
    return (X_train, y_train.values, X_val, y_val.values,
            X_test, y_test.values, config)


# --------------------------------------------------------------------------- #
# 4. Modelling (Keras / TensorFlow)
# --------------------------------------------------------------------------- #
def build_model(input_dim, seed=RANDOM_STATE):
    import tensorflow as tf
    from tensorflow import keras

    tf.random.set_seed(seed)
    np.random.seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass
    # Architecture selected by validation ROC-AUC among a small grid
    # (hidden sizes / dropout / learning rate); see README.
    model = keras.Sequential([
        keras.layers.Input(shape=(input_dim,)),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dropout(0.20),
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dropout(0.20),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dropout(0.20),
        keras.layers.Dense(1, activation="sigmoid"),
    ], name="lending_club_default_nn")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=[keras.metrics.AUC(name="auc"),
                 keras.metrics.Precision(name="precision"),
                 keras.metrics.Recall(name="recall")],
    )
    return model


def class_weights(y):
    """Balanced class weights for the imbalanced target (84% / 16%)."""
    n0 = int(np.sum(y == 0))
    n1 = int(np.sum(y == 1))
    n = len(y)
    return {0: n / (2.0 * n0), 1: n / (2.0 * n1)}


def evaluate(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),  # [[TN, FP],[FN, TP]]
    }


def best_f1_threshold(y_true, y_prob):
    thresholds = np.round(np.arange(0.05, 0.95, 0.01), 2)
    f1s = [f1_score(y_true, (y_prob >= t).astype(int), zero_division=0) for t in thresholds]
    return float(thresholds[int(np.argmax(f1s))])


def plot_training_history(history, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric, title in zip(
        axes, ["loss", "auc"], ["Loss", "ROC-AUC (train vs validation)"]
    ):
        ax.plot(history.history[metric], label="train")
        ax.plot(history.history[f"val_{metric}"], label="validation")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(metric)
        ax.set_title(title, fontsize=12, weight="bold")
        ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "training_curves.png", dpi=150)
    plt.close(fig)


def plot_confusion_matrix(cm, out_dir):
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(np.array(cm), annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["Predicted paid", "Predicted default"],
                yticklabels=["Actual paid", "Actual default"])
    ax.set_title("Confusion matrix (test set, threshold = 0.5)", fontsize=12, weight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)


def plot_roc_curve(y_true, y_prob, out_dir):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fpr, tpr, color=PALETTE["default"], lw=2, label=f"Model (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Random (AUC = 0.500)")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (recall)")
    ax.set_title("ROC curve (test set)", fontsize=12, weight="bold")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_dir / "roc_curve.png", dpi=150)
    plt.close(fig)


def permutation_importance(model, X, y, feature_names, n_repeats=5, seed=RANDOM_STATE):
    """Manual permutation importance measured by drop in ROC-AUC."""
    rng = np.random.default_rng(seed)
    base = roc_auc_score(y, model.predict(X, verbose=0).ravel())
    rows = []
    for j, name in enumerate(feature_names):
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            drops.append(base - roc_auc_score(y, model.predict(Xp, verbose=0).ravel()))
        rows.append({"feature": name, "auc_drop_mean": float(np.mean(drops)),
                     "auc_drop_std": float(np.std(drops))})
    return pd.DataFrame(rows).sort_values("auc_drop_mean", ascending=False).reset_index(drop=True)


def plot_permutation_importance(imp, out_dir, top_n=15):
    top = imp.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, max(4, top_n * 0.45)))
    ax.barh(top["feature"], top["auc_drop_mean"], xerr=top["auc_drop_std"],
            color="#2E86AB", edgecolor="white", capsize=3)
    ax.set_xlabel("Mean drop in ROC-AUC when feature is shuffled")
    ax.set_title(f"Permutation importance (top {top_n}, test set)", fontsize=12, weight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "permutation_importance.png", dpi=150)
    plt.close(fig)


def logistic_baseline(X_train, y_train, X_test, y_test):
    from sklearn.linear_model import LogisticRegression

    clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)
    clf.fit(X_train, y_train)
    prob = clf.predict_proba(X_test)[:, 1]
    return evaluate(y_test, prob, 0.5)


# --------------------------------------------------------------------------- #
# End-to-end pipeline
# --------------------------------------------------------------------------- #
def run(data_path, output_dir, max_epochs=100, input_path=None, output_path=None):
    import tensorflow as tf
    from tensorflow import keras

    output_dir = Path(output_dir)
    fig_dir = output_dir / "figures"
    model_dir = output_dir / "model"
    fig_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    df = load_data(data_path, input_path, output_path)
    print(f"Loaded {df.shape[0]:,} rows x {df.shape[1]} columns from {data_path}")
    print(f"Overall default rate: {df[TARGET].mean():.3f}")

    # ---- EDA ----
    summary = eda_summary(df)
    corr = make_eda_plots(df, fig_dir)
    print("EDA plots written to", fig_dir)

    # ---- splits + preprocessing (fit on train only) ----
    train_df, val_df, test_df = split_data(df)
    X_train, y_train, X_val, y_val, X_test, y_test, config = prepare_matrices(
        train_df, val_df, test_df
    )
    print(f"Train/val/test rows: {len(y_train)}/{len(y_val)}/{len(y_test)}")
    print("Highly correlated pairs (|r| > "
          f"{config['correlation_threshold']}): {config['correlated_pairs']}")
    print("Dropped correlated features:", config["dropped_correlated"])
    print(f"Final feature count: {len(config['feature_names'])}")
    print("Features:", config["feature_names"])

    # ---- model ----
    model = build_model(X_train.shape[1])
    model.summary()
    cw = class_weights(y_train)
    print("Class weights (balanced):", cw)
    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=12, restore_best_weights=True
    )
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=max_epochs, batch_size=64,
        class_weight=cw, callbacks=[early_stop], verbose=2,
    )
    plot_training_history(history, fig_dir)

    # ---- evaluation on the untouched test set ----
    val_prob = model.predict(X_val, verbose=0).ravel()
    test_prob = model.predict(X_test, verbose=0).ravel()
    metrics_nn = evaluate(y_test, test_prob, 0.5)
    best_t = best_f1_threshold(y_val, val_prob)
    metrics_nn_best = evaluate(y_test, test_prob, best_t)
    metrics_lr = logistic_baseline(X_train, y_train, X_test, y_test)
    plot_confusion_matrix(metrics_nn["confusion_matrix"], fig_dir)
    plot_roc_curve(y_test, test_prob, fig_dir)

    # permutation importance on test set
    imp = permutation_importance(model, X_test, y_test, config["feature_names"])
    imp.to_csv(output_dir / "permutation_importance.csv", index=False)
    plot_permutation_importance(imp, fig_dir)

    # ---- save artefacts ----
    model_path = model_dir / "lending_club_default_model.keras"
    model.save(model_path)
    with open(model_dir / "preprocessor.pkl", "wb") as f:
        pickle.dump(config, f)

    preds = pd.DataFrame({
        "actual_not_fully_paid": y_test,
        "predicted_probability": test_prob,
        "predicted_label_0.5": (test_prob >= 0.5).astype(int),
    })
    preds.to_csv(output_dir / "predictions_test.csv", index=False)

    metrics = {
        "task": "binary classification: not.fully.paid (1 = default)",
        "data_shape": summary["shape"],
        "default_rate_overall": summary["default_rate_overall"],
        "splits": {"train": int(len(y_train)), "validation": int(len(y_val)), "test": int(len(y_test))},
        "correlated_pairs_above_threshold": [
            {"feature_a": a, "feature_b": b, "correlation": r}
            for a, b, r in config["correlated_pairs"]
        ],
        "dropped_correlated_features": config["dropped_correlated"],
        "outlier_caps_99th_percentile": config["caps"],
        "purpose_categories": config["purpose_categories"],
        "feature_names": config["feature_names"],
        "n_features_used": len(config["feature_names"]),
        "class_weights_balanced": {str(k): float(v) for k, v in cw.items()},
        "epochs_trained": len(history.history["loss"]),
        "keras_model": {
            "at_threshold_0.5": metrics_nn,
            "best_f1_threshold_from_validation": best_t,
            "at_best_f1_threshold": metrics_nn_best,
        },
        "logistic_regression_baseline_at_0.5": metrics_lr,
        "majority_class_baseline_accuracy": float(max(np.mean(y_test == 0), np.mean(y_test == 1))),
        "top_permutation_features": imp.head(10).to_dict("records"),
        "tensorflow_version": tf.__version__,
    }
    with open(output_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("\n=== Test-set results (threshold 0.5) ===")
    for k in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        print(f"  Keras NN   {k:10s} {metrics_nn[k]:.4f}    |  LogReg {metrics_lr[k]:.4f}")
    print(f"  Majority-class baseline accuracy: {metrics['majority_class_baseline_accuracy']:.4f}")
    print(f"  Best-F1 threshold (from validation): {best_t:.2f} -> "
          f"F1 {metrics_nn_best['f1']:.4f}, precision {metrics_nn_best['precision']:.4f}, "
          f"recall {metrics_nn_best['recall']:.4f}")
    print(f"\nSaved model to {model_path}")
    print(f"Saved metrics to {output_dir / 'metrics.json'}")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(Path(__file__).parent / "data" / "loan_data.csv"))
    parser.add_argument("--input", default=None, help="Feature matrix CSV (default: input.csv next to --data)")
    parser.add_argument("--output", default=None, help="Target CSV (default: output.csv next to --data)")
    parser.add_argument("--output-dir", default=str(Path(__file__).parent / "outputs"))
    parser.add_argument("--epochs", type=int, default=100, help="Maximum training epochs (early stopping applies)")
    args = parser.parse_args()
    run(args.data, Path(args.output_dir), max_epochs=args.epochs,
        input_path=args.input, output_path=args.output)


if __name__ == "__main__":
    main()
