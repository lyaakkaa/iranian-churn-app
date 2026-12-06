# Iran the Numbers: churn risk app

Streamlit app for the MSc Machine Learning group project (Team 11, Iranian Churn).
It loads the tuned Gradient Boosting pipeline from Week 3, predicts the churn probability of a telecom client,
labels the client with a threshold chosen on out-of-fold predictions, and shows a SHAP waterfall explanation.

Two models can be selected in the sidebar:

| Model | Features | CV PR-AUC | Test PR-AUC | Threshold |
|---|---|---|---|---|
| Full model (with `complains` and `status`) | 12 | 0.942 ± 0.026 | 0.949 | 0.18 |
| No-flags model (set C, usage only) | 9 | 0.892 ± 0.018 | 0.840 | 0.10 |

## Files

- `app.py`: the Streamlit app (one client form, CSV upload, SHAP waterfall)
- `churn_features.py`: the Week 2 / Week 3 preprocessing (`add_ratios`, `build_pipeline`)
- `train.py`: re-trains both models with the Week 3 settings and writes `models/` and `example_clients.csv`
- `models/`: saved pipelines and `model_card.json` with the metrics
- `requirements.txt`: pinned versions (the saved models need scikit-learn 1.9.1)

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Push this folder to a public GitHub repository (`models/` must be included; `.gitignore` excludes the raw data).
2. On share.streamlit.io: Create app → choose the repository, branch and `app.py` as the main file.
3. Open **Advanced settings** and select **Python 3.13**: the versions in `requirements.txt` are pinned and
   the saved models need scikit-learn 1.9.1.
4. After deployment, open the URL from another device and network, and test both models and the CSV upload.

## Reproducibility

The two saved models are rebuilt by `train.py` with the tuned Week 3 hyperparameters (same split, folds and seed).
Their metrics match the Week 3 notebook: full model CV PR-AUC 0.9424, test PR-AUC 0.9492, threshold 0.18.

To re-train: download the dataset from https://archive.ics.uci.edu/dataset/563/iranian+churn and run
`python train.py "Customer Churn.csv"` (the zip file also works).

Data: Iranian Churn, UCI Machine Learning Repository (2020), https://doi.org/10.24432/C5JW3Z, CC BY 4.0.
Research demonstration only.
