# Fraud Detection Machine Learning Project

This repository walks through a complete-yet-approachable workflow for the IEEE‑CIS fraud dataset: clean the raw CSVs, engineer a few high-signal features, train a LightGBM model, and explore the results through a lightweight Streamlit dashboard. Everything runs locally with plain Python—no container tooling required.

## Table of Contents

- [Project Overview](#project-overview)
- [How It Works](#how-it-works)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Usage](#usage)
- [Features](#features)
- [Requirements](#requirements)
- [Dataset](#dataset)
- [License](#license)

## Project Overview

- **Preprocessing** – `src/features.py` handles missing values, encodes categoricals, and performs a few practical feature engineering steps.
- **Model training** – `src/modeling/train.py` trains a LightGBM model and saves it to `models/model.pkl`.
- **Lightweight dashboard** – `src/dashboard_app.py` surfaces core metrics, feature importances, and sample rows without advanced interactive widgets. It is optimized for demos and quick reviews.

## How It Works

1. **Raw data intake**  
   Place the Kaggle CSVs in `data/raw/`. The preprocessing script reads them, logs shapes, and ensures the target column (`isFraud`) is present.

2. **Feature engineering pipeline**  
   `src/features.py`:
   - fills numeric gaps with medians and categorical gaps with modes,
   - label-encodes string columns (skipping identifiers like `TransactionID`),
   - derives time-based features from `TransactionDT`,
   - summarizes anonymized `V*` columns (sum, mean, non-zero count),
   - writes the cleaned dataset to `data/processed/train_processed.csv`.

3. **Model training and evaluation**  
   `src/modeling/train.py`:
   - drops IDs and remaining non-numeric columns,
   - uses an 80/20 stratified split so the fraud ratio is preserved,
   - trains a LightGBM booster with class-imbalance aware params,
   - logs validation AUC, a classification report, and a confusion matrix,
   - saves the trained booster to `models/model.pkl`.

4. **Demo dashboard**  
   `src/dashboard_app.py`:
   - samples up to 5,000 processed rows for quick loads,
   - reloads the LightGBM model, recomputes a small validation split on the fly, and displays AUC/precision/recall/F1 plus fraud rate,
   - plots top feature importances (gain) and lists sample transactions so you can sanity-check the data.

Running these three scripts in order gives you a reproducible path from CSVs to a shareable, easy-to-navigate report.

## Project Structure

```
fraud-detection-ml/
├── data/
│   ├── processed/          # Output of src/features.py
│   └── raw/                # Raw Kaggle CSVs (not committed)
├── models/                 # Trained model artifacts
├── notebooks/              # Optional EDA notebooks
├── reports/                # Optional metrics/plots you generate
├── src/
│   ├── features.py         # Preprocessing pipeline
│   ├── dashboard_app.py    # Simplified Streamlit app
│   └── modeling/
│       └── train.py        # LightGBM training script
├── requirements.txt        # Python dependencies
├── setup.sh / setup.bat    # Helper scripts
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.9+
- `pip`

### Quick Setup

```bash
python -m venv venv
source venv/bin/activate          # or venv\Scripts\activate on Windows
pip install -r requirements.txt
```

Download the IEEE‑CIS dataset from Kaggle and place the CSVs in `data/raw/`.

## Usage

1. **Preprocess data**
   ```bash
   python src/features.py
   ```
   Outputs `data/processed/train_processed.csv`.

2. **Train the model**
   ```bash
   python src/modeling/train.py
   ```
   Saves `models/model.pkl`.

3. **Run the lightweight dashboard**
   ```bash
   streamlit run src/dashboard_app.py
   ```
   Visit `http://localhost:8501` to view key metrics and feature importances.

4. **Optional: Explore notebooks**
   ```bash
   jupyter notebook notebooks/
   ```

## Features

- Straightforward preprocessing and LightGBM training pipeline.
- Simplified Streamlit dashboard (single page, no advanced controls).
- Minimal dependency list for quicker installs.
- Optional notebooks for deeper EDA or reporting.

## Requirements

Core libraries (see `requirements.txt` for versions):

- `pandas`
- `numpy`
- `scikit-learn`
- `lightgbm`
- `streamlit`

## Dataset

The project uses the [IEEE‑CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection) dataset. Download the CSVs locally (they are not distributed with this repo) and place them in `data/raw/`.

## License

This project is released under the MIT License. See `LICENSE` for details.

