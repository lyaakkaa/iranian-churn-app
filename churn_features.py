"""Week 2 / Week 3 preprocessing shared by train.py and app.py.

The saved pipelines reference add_ratios from this module, so the app must import it
(joblib stores a reference to the function, not its code).
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

RANDOM_STATE = 42
TARGET = 'churn'

# The 13 raw predictors of the UCI file, after name normalisation
RAW_COLS = ['call_failure', 'complains', 'subscription_length', 'charge_amount', 'seconds_of_use',
            'frequency_of_use', 'frequency_of_sms', 'distinct_called_numbers', 'age_group', 'tariff_plan',
            'status', 'age', 'customer_value']
COUNT_COLS = ['call_failure', 'seconds_of_use', 'frequency_of_use', 'frequency_of_sms',
              'distinct_called_numbers', 'charge_amount']
RATIO_COLS = ['avg_call_duration', 'sms_share', 'failure_rate']
FLAGS = ['complains', 'status']


def normalise_columns(df):
    """'Call  Failure' -> 'call_failure' (same rule as the Week 2 notebook)."""
    df = df.copy()
    df.columns = df.columns.str.strip().str.lower().str.replace(r'\s+', '_', regex=True)
    return df


def add_ratios(X):
    """Three usage ratios (+1 in the denominator avoids division by zero), Week 2 section 7."""
    X = X.copy()
    X['avg_call_duration'] = X['seconds_of_use'] / (X['frequency_of_use'] + 1)
    X['sms_share'] = X['frequency_of_sms'] / (X['frequency_of_sms'] + X['frequency_of_use'] + 1)
    X['failure_rate'] = X['call_failure'] / (X['frequency_of_use'] + 1)
    return X


def build_pipeline(model, feature_set='full'):
    """Week 3 build_pipeline: 'full' (= Week 2 final pipeline) or 'C' (no complains / status, with ratios)."""
    no_flags = feature_set in ('B', 'C')
    binary = [c for c in ['complains', 'tariff_plan', 'status'] if not (no_flags and c in FLAGS)]
    removed = ['age', 'customer_value'] + (FLAGS if no_flags else [])
    prep = ColumnTransformer([
        ('log_counts', FunctionTransformer(np.log1p, feature_names_out='one-to-one'), COUNT_COLS),
        ('binary', 'passthrough', binary),
        ('numeric', 'passthrough', ['subscription_length', 'age_group'] + RATIO_COLS),
        ('removed', 'drop', removed),
    ], verbose_feature_names_out=False)
    return Pipeline([
        ('ratios', FunctionTransformer(add_ratios)),
        ('prep', prep),
        ('impute', SimpleImputer(strategy='median')),
        ('scale', StandardScaler()),
        ('select', SelectFromModel(LogisticRegression(penalty='l1', solver='liblinear', C=0.1,
                                                      random_state=RANDOM_STATE))),
        ('model', model),
    ])


def to_frame(rows):
    """List of dicts / DataFrame -> DataFrame with the 13 raw columns in training order."""
    df = pd.DataFrame(rows)
    return df[RAW_COLS].astype(float)
