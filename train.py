"""Re-trains the two Week 3 models for the app and saves them to models/.

Usage:  python train.py "Customer Churn.csv"      (CSV or the UCI zip)
Same data preparation, split, folds and tuned hyperparameters as 11_Week3_Modelling.ipynb.
"""
import json
import sys
import warnings
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn import set_config
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import average_precision_score, f1_score, matthews_corrcoef, recall_score, precision_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score, train_test_split

from churn_features import RANDOM_STATE, RAW_COLS, TARGET, build_pipeline, normalise_columns

set_config(transform_output='pandas')
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', message='Inconsistent values')


def load(path):
    path = Path(path)
    if path.suffix == '.zip':
        with zipfile.ZipFile(path) as z:
            name = next(n for n in z.namelist() if n.lower().endswith('.csv'))
            with z.open(name) as f:
                return pd.read_csv(f)
    return pd.read_csv(path)


df = normalise_columns(load(sys.argv[1] if len(sys.argv) > 1 else 'Customer Churn.csv'))
assert list(df.columns) == RAW_COLS + [TARGET], df.columns
print(f'Rows: {len(df)}, duplicated: {df.duplicated().sum()}')
df = df.drop_duplicates().reset_index(drop=True)

X, y = df.drop(columns=TARGET), df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

# Tuned Gradient Boosting from Week 3 (RandomizedSearchCV, section 6)
GB_PARAMS = dict(subsample=0.8, n_estimators=300, min_samples_leaf=7, max_depth=12, learning_rate=0.05,
                 random_state=RANDOM_STATE)

out = Path('models')
out.mkdir(exist_ok=True)
summary = {}
for key, feature_set, label in [('full', 'full', 'Full model (with complaints and status)'),
                                ('no_flags', 'C', 'No-flags model (set C: usage only)')]:
    pipe = build_pipeline(GradientBoostingClassifier(**GB_PARAMS), feature_set)
    cv_ap = cross_val_score(pipe, X_train, y_train, scoring='average_precision', cv=cv, n_jobs=-1)

    # threshold = highest out-of-fold F1 for churners (Week 3 section 9), chosen on training data only
    oof = cross_val_predict(pipe, X_train, y_train, cv=cv, method='predict_proba', n_jobs=-1)[:, 1]
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
    f1s = [f1_score(y_train, (oof >= t).astype(int)) for t in grid]
    thr = float(grid[int(np.argmax(f1s))])

    pipe.fit(X_train, y_train)
    p = pipe.predict_proba(X_test)[:, 1]
    pred = (p >= thr).astype(int)
    metrics = {
        'cv_pr_auc_mean': round(float(cv_ap.mean()), 4), 'cv_pr_auc_std': round(float(cv_ap.std()), 4),
        'test_pr_auc': round(float(average_precision_score(y_test, p)), 4),
        'threshold': thr,
        'test_recall_churn': round(float(recall_score(y_test, pred)), 3),
        'test_precision_churn': round(float(precision_score(y_test, pred)), 3),
        'test_mcc': round(float(matthews_corrcoef(y_test, pred)), 3),
    }
    features = list(pipe.named_steps['select'].get_feature_names_out())
    joblib.dump({'pipeline': pipe, 'threshold': thr, 'label': label, 'feature_set': feature_set,
                 'features': features, 'metrics': metrics}, out / f'churn_{key}.joblib', compress=3)
    summary[key] = {'label': label, 'features': features, **metrics}
    print(f'{label}: CV PR-AUC {cv_ap.mean():.4f} ± {cv_ap.std():.4f} | test PR-AUC {metrics["test_pr_auc"]} '
          f'| threshold {thr} | {len(features)} features')

summary['versions'] = {'scikit-learn': sklearn.__version__}
(out / 'model_card.json').write_text(json.dumps(summary, indent=2))

# Example clients for the app: a few test-split rows (raw values, original UCI column names are not needed)
examples = X_test.assign(churn=y_test).iloc[[85, 34, 0, 1, 2, 3, 4, 5]]
examples.insert(0, 'example', ['Churner caught without a complaint (test row 85)',
                               'Missed "silent" churner (test row 34)'] +
                [f'Test row {i}' for i in range(6)])
examples.to_csv('example_clients.csv', index=False)
print('Saved models/ and example_clients.csv')
