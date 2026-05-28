"""
Protocol demonstration: (b) loss & metrics, (c) architecture, (d) data preparation.
Output: console + protocol_output.md
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (f1_score, precision_score, recall_score,
                             accuracy_score, confusion_matrix)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.model import MLPClassifier
from src.preprocessing import DataPreprocessor, FEATURE_NAMES


OUTPUT_PATH = Path(__file__).resolve().parent.parent / "protocol_output.md"


# ---------------------------------------------------------------------------
# Utilities (ASCII-safe output)
# ---------------------------------------------------------------------------

def write(text: str = ""):
    safe = text.encode("utf-8", errors="replace").decode("utf-8")
    try:
        print(safe)
    except UnicodeEncodeError:
        print(safe.encode("utf-8", errors="replace").decode("cp1251", errors="replace"))
    with open(OUTPUT_PATH, "a", encoding="utf-8") as f:
        f.write(safe + "\n")


def write_table(headers, rows):
    sep = "| " + " | ".join("---" for _ in headers) + " |"
    header_line = "| " + " | ".join(headers) + " |"
    write(header_line)
    write(sep)
    for row in rows:
        write("| " + " | ".join(str(v) for v in row) + " |")


def sep():
    write()


# ---------------------------------------------------------------------------
# (b) Formalize the deep learning task
# ---------------------------------------------------------------------------

def section_b(preprocessor):
    write("# Protocol")
    sep()
    write("## (b) Formalization of the deep learning task")
    sep()
    write("**Task type:** Binary classification (supervised).")
    sep()
    write("**Input:** 8 numerical features of the pulse profile and DM-SNR curve.")
    sep()
    write("**Output:** 0 - non-pulsar (RF interference / noise), 1 - pulsar.")
    sep()
    write("**Loss function:** Binary cross-entropy (CrossEntropyLoss).")
    sep()
    write("The dataset is highly imbalanced (91% class 0, 9% class 1). "
          "Weighted cross-entropy is used to compensate: "
          "loss for the minority class is multiplied by a larger weight.")
    sep()
    write("```python")
    write("criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))")
    write("```")
    sep()
    write("**Quality metrics:**")
    sep()
    write("- **Macro F1** (primary) - harmonic mean of precision and recall "
          "across both classes, robust to imbalance")
    write("- **Precision** - fraction of correctly predicted pulsars among "
          "all predicted pulsars")
    write("- **Recall** - fraction of found pulsars among all real pulsars")
    write("- **Accuracy** - fraction of correct answers (less informative "
          "under imbalance)")
    sep()

    X_train, y_train, X_val, y_val, X_test, y_test = preprocessor.load_data()
    X_train_norm, X_val_norm, X_test_norm = preprocessor.normalize(
        X_train, X_val, X_test
    )
    class_weights = preprocessor.compute_class_weights(y_train)

    model = MLPClassifier(
        input_dim=8, hidden_dims=[32], num_classes=2, dropout_rates=[0.0]
    )
    device = torch.device("cpu")
    model.to(device)

    train_dataset = torch.utils.data.TensorDataset(
        torch.FloatTensor(X_train_norm), torch.LongTensor(y_train)
    )
    test_dataset = torch.utils.data.TensorDataset(
        torch.FloatTensor(X_test_norm), torch.LongTensor(y_test)
    )
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=256, shuffle=True
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=512, shuffle=False
    )

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    model.train()
    for _ in range(10):
        for Xb, yb in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(Xb), yb)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        logits = model(torch.FloatTensor(X_test_norm))
        preds = torch.argmax(logits, dim=1).numpy()

    y_true = y_test
    y_pred = preds
    cm = confusion_matrix(y_true, y_pred)

    f1_macro = f1_score(y_true, y_pred, average="macro")
    prec_macro = precision_score(y_true, y_pred, average="macro")
    rec_macro = recall_score(y_true, y_pred, average="macro")
    acc = accuracy_score(y_true, y_pred)

    f1_class = f1_score(y_true, y_pred, average=None)
    prec_class = precision_score(y_true, y_pred, average=None)
    rec_class = recall_score(y_true, y_pred, average=None)

    write("### Metrics demonstration")
    sep()
    write("**Confusion Matrix:**")
    sep()
    write("```")
    write(f"              Predicted")
    write(f"              Neg    Pos")
    write(f"Actual Neg    {cm[0,0]:5d}  {cm[0,1]:5d}")
    write(f"       Pos    {cm[1,0]:5d}  {cm[1,1]:5d}")
    write("```")
    sep()

    write("**Per-class metrics:**")
    sep()
    write_table(
        ["Class", "Precision", "Recall", "F1"],
        [
            ["0 (non-pulsar)",
             f"{prec_class[0]:.4f}", f"{rec_class[0]:.4f}", f"{f1_class[0]:.4f}"],
            ["1 (pulsar)",
             f"{prec_class[1]:.4f}", f"{rec_class[1]:.4f}", f"{f1_class[1]:.4f}"],
            ["Macro avg",
             f"{prec_macro:.4f}", f"{rec_macro:.4f}", f"{f1_macro:.4f}"],
        ],
    )
    sep()
    write(f"**Accuracy:** {acc:.4f}")
    sep()


# ---------------------------------------------------------------------------
# (c) Architecture
# ---------------------------------------------------------------------------

def section_c():
    write("## (c) Neural network architecture")
    sep()
    write("**Architecture:** Multi-Layer Perceptron (MLP).")
    sep()
    write("```")
    write("Input(8)")
    write("  |")
    write("Linear(8 -> 128)")
    write("  |")
    write("BatchNorm1d(128)")
    write("  |")
    write("ReLU")
    write("  |")
    write("Dropout(p=0.2)")
    write("  |")
    write("Linear(128 -> 64)")
    write("  |")
    write("BatchNorm1d(64)")
    write("  |")
    write("ReLU")
    write("  |")
    write("Dropout(p=0.2)")
    write("  |")
    write("Linear(64 -> 32)")
    write("  |")
    write("BatchNorm1d(32)")
    write("  |")
    write("ReLU")
    write("  |")
    write("Dropout(p=0.1)")
    write("  |")
    write("Linear(32 -> 2)")
    write("  |")
    write("Output(2) - logits")
    write("```")
    sep()

    model = MLPClassifier(
        input_dim=8,
        hidden_dims=[128, 64, 32],
        num_classes=2,
        dropout_rates=[0.2, 0.2, 0.1],
    )

    write("**Parameter count:**")
    sep()
    rows = []
    total_params = 0
    for name, param in model.named_parameters():
        n = param.numel()
        total_params += n
        rows.append([name, str(list(param.shape)), f"{n:,}"])
    rows.append(["**Total**", "", f"**{total_params:,}**"])
    write_table(["Layer", "Shape", "Parameters"], rows)
    sep()

    write("**Design rationale:**")
    sep()
    write("- 3 hidden layers with gradual narrowing (128 -> 64 -> 32) "
          "let the model learn hierarchical features")
    write("- BatchNorm accelerates convergence and stabilizes training")
    write("- Dropout prevents overfitting (ensemble effect)")
    write("- ReLU avoids vanishing gradient problem")
    sep()
    write(f"Total trainable parameters: **{total_params:,}** - "
          "sufficient capacity for ~18k records, not excessive.")
    sep()


# ---------------------------------------------------------------------------
# (d) Data preparation
# ---------------------------------------------------------------------------

def section_d(preprocessor):
    write("## (d) Dataset formation and preprocessing")
    sep()

    df = pd.read_csv(preprocessor.data_path, sep=",", header=None)
    X_all = df.iloc[:, :8].values
    y_all = df.iloc[:, 8].values

    write("**Data loading:** Single CSV file (no header, comma separator). "
          f"Total records: {len(df)}.")
    sep()

    write("**Table 1 - Feature statistics**")
    sep()
    stats = pd.DataFrame({
        "Feature": FEATURE_NAMES,
        "mean": X_all.mean(axis=0),
        "std": X_all.std(axis=0),
        "min": X_all.min(axis=0),
        "25%": np.percentile(X_all, 25, axis=0),
        "50%": np.median(X_all, axis=0),
        "75%": np.percentile(X_all, 75, axis=0),
        "max": X_all.max(axis=0),
    })
    stats_rounded = stats.round(4)
    write_table(
        ["Feature", "mean", "std", "min", "25%", "50%", "75%", "max"],
        stats_rounded.values.tolist(),
    )
    sep()

    n0 = int((y_all == 0).sum())
    n1 = int((y_all == 1).sum())
    write("**Table 2 - Label distribution**")
    sep()
    write_table(
        ["Class", "Count", "Proportion"],
        [
            ["0 (non-pulsar)", n0, f"{n0 / len(y_all):.4f}"],
            ["1 (pulsar)", n1, f"{n1 / len(y_all):.4f}"],
        ],
    )
    sep()
    write(f"Imbalance: pulsars are only **{n1 / len(y_all) * 100:.1f}%** "
          "of the dataset.")
    sep()

    X_train, y_train, X_val, y_val, X_test, y_test = preprocessor.load_data()
    write("**Train / Validation / Test split:**")
    sep()
    write("1. Split into train (80%) and test (20%) with stratification")
    write("2. Split train into train (80% of train -> 64% total) "
          "and validation (20% of train -> 16% total)")
    sep()
    write_table(
        ["Set", "Size", "Class 0", "Class 1"],
        [
            ["Train", str(len(y_train)),
             str(int((y_train == 0).sum())), str(int((y_train == 1).sum()))],
            ["Val", str(len(y_val)),
             str(int((y_val == 0).sum())), str(int((y_val == 1).sum()))],
            ["Test", str(len(y_test)),
             str(int((y_test == 0).sum())), str(int((y_test == 1).sum()))],
        ],
    )
    sep()

    X_train_norm, X_val_norm, X_test_norm = preprocessor.normalize(
        X_train, X_val, X_test
    )
    write("**Standardization:**")
    sep()
    write("Each feature is transformed using mean and std from training set:")
    sep()
    write("```")
    write("X_norm = (X - mean_train) / std_train")
    write("```")
    sep()
    write("After standardization, training set has "
          f"mean = {X_train_norm.mean():.6f} and "
          f"std = {X_train_norm.std():.6f}.")
    sep()

    cw = preprocessor.compute_class_weights(y_train)
    write("**Class weights:**")
    sep()
    write(f"  Class 0 weight: {cw[0].item():.4f}")
    write(f"  Class 1 weight: {cw[1].item():.4f}")
    sep()
    write("Minority class (pulsars) gets higher weight in the loss function "
          "to compensate for imbalance.")
    sep()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        f.write("")

    preprocessor = DataPreprocessor(
        "data/HTRU_2.csv",
        test_size=0.2,
        random_seed=42,
    )

    section_b(preprocessor)
    section_c()
    section_d(preprocessor)

    write("---")
    write("*Report generated by `src/protocol_demo.py`*")


if __name__ == "__main__":
    main()
