"""Derive input.csv (features) and output.csv (target) from loan_data.csv.

The project brief requires all three datasets to be imported:
  - loan_data.csv : full loan table (features + target) used for EDA
  - input.csv     : feature matrix, one row per loan
  - output.csv    : target labels (not.fully.paid), same row order

Usage: python make_input_output.py
"""
from pathlib import Path

import pandas as pd

TARGET = "not.fully.paid"
DATA_DIR = Path(__file__).parent / "data"


def main():
    df = pd.read_csv(DATA_DIR / "loan_data.csv")
    features = df.drop(columns=[TARGET])
    target = df[[TARGET]]
    features.to_csv(DATA_DIR / "input.csv", index=False)
    target.to_csv(DATA_DIR / "output.csv", index=False)
    print(f"loan_data.csv: {df.shape}")
    print(f"input.csv    : {features.shape}  -> {DATA_DIR / 'input.csv'}")
    print(f"output.csv   : {target.shape}  -> {DATA_DIR / 'output.csv'}")


if __name__ == "__main__":
    main()
