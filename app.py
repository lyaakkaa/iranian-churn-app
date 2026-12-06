"""Iran the Numbers: churn risk demo app (MSc ML group project, Week 4).

Run locally:  streamlit run app.py
"""
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import shap
import streamlit as st
from sklearn import set_config

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

import churn_features  # noqa: F401  (needed so joblib can find add_ratios)
from churn_features import FLAGS, RAW_COLS, add_ratios, normalise_columns

set_config(transform_output='pandas')
HERE = Path(__file__).parent

st.set_page_config(page_title='Iranian Churn: churn risk', page_icon='📉', layout='wide')

MODEL_FILES = {
    'Full model (with complaints and status)': 'churn_full.joblib',
    'No-flags model (usage only, set C)': 'churn_no_flags.joblib',
}

# Input ranges: training data (Iranian Churn, UCI 563), with some room for new clients
FIELDS = {
    'call_failure':            ('Call failures', 0, 60, 1),
    'complains':               ('Complaint filed', 0, 1, 1),
    'subscription_length':     ('Subscription length (months)', 1, 60, 1),
    'charge_amount':           ('Charge amount level (0 = lowest, 10 = highest)', 0, 10, 1),
    'seconds_of_use':          ('Seconds of use (months 1-9)', 0, 20000, 10),
    'frequency_of_use':        ('Number of calls', 0, 300, 1),
    'frequency_of_sms':        ('Number of SMS', 0, 600, 1),
    'distinct_called_numbers': ('Distinct called numbers', 0, 100, 1),
    'age_group':               ('Age group (1 = youngest, 5 = oldest)', 1, 5, 1),
    'tariff_plan':             ('Tariff plan', 1, 2, 1),
    'status':                  ('Account status', 1, 2, 1),
}
AGE_BY_GROUP = {1: 15, 2: 25, 3: 30, 4: 45, 5: 55}   # 1:1 mapping in the data (Week 2)
NICE = {k: v[0].split(' (')[0] for k, v in FIELDS.items()} | {
    'avg_call_duration': 'Average call duration (s)', 'sms_share': 'SMS share of contacts',
    'failure_rate': 'Failed calls per call'}


@st.cache_resource
def load_model(fname):
    bundle = joblib.load(HERE / 'models' / fname)
    explainer = shap.TreeExplainer(bundle['pipeline'].named_steps['model'])
    return bundle, explainer


@st.cache_data
def load_examples():
    return pd.read_csv(HERE / 'example_clients.csv')


def complete(df):
    """Fill the two columns the model drops anyway (age, customer_value) and the flags for the no-flags model."""
    df = df.copy()
    if 'age' not in df:
        df['age'] = df['age_group'].map(AGE_BY_GROUP).fillna(30)
    if 'customer_value' not in df:
        df['customer_value'] = 0.0      # removed in Week 2, not used by either model
    for f in FLAGS:
        if f not in df:
            df[f] = 0 if f == 'complains' else 1   # ignored by the no-flags model
    return df[RAW_COLS].astype(float)


def explain(bundle, explainer, X_raw):
    """SHAP values on what the model sees; displayed with readable raw values."""
    pipe = bundle['pipeline']
    X_t = pipe[:-1].transform(X_raw)
    sv = explainer(X_t)
    if sv.values.ndim == 3:
        sv = sv[:, :, 1]
    raw = add_ratios(X_raw)[list(X_t.columns)]
    return shap.Explanation(values=sv.values, base_values=sv.base_values, data=raw.values,
                            feature_names=[NICE.get(c, c) for c in X_t.columns])


def fmt_proba(p):
    """Readable probability: very small / very large values are not rounded to 0.0% / 100.0%."""
    if p < 0.001:
        return '< 0.1%'
    if p > 0.999:
        return '> 99.9%'
    return f'{p:.1%}'


def out_of_range(df, cols):
    """Rows with a value below the allowed minimum (impossible) or above the allowed maximum (unusual)."""
    below = pd.Series(False, index=df.index)
    above = pd.Series(False, index=df.index)
    for c in cols:
        _, lo, hi, _ = FIELDS[c]
        below |= df[c] < lo
        above |= df[c] > hi
    return below, above


def show_result(bundle, explainer, X_raw, i=0):
    p = float(bundle['pipeline'].predict_proba(X_raw.iloc[[i]])[:, 1][0])
    thr = bundle['threshold']
    churn = p >= thr
    c1, c2 = st.columns([1, 2])
    with c1:
        st.metric('Churn probability', fmt_proba(p))
        if churn:
            st.error(f'**Likely to churn** (probability ≥ threshold {thr:.2f})')
        else:
            st.success(f'**Likely to stay** (probability < threshold {thr:.2f})')
        r = add_ratios(X_raw.iloc[[i]]).iloc[0]
        st.caption(f"Average call duration: {r['avg_call_duration']:.0f} s · "
                   f"failed calls per call: {r['failure_rate']:.2f} · SMS share: {r['sms_share']:.2f}")
    with c2:
        sv = explain(bundle, explainer, X_raw.iloc[[i]])
        fig = plt.figure()
        shap.plots.waterfall(sv[0], max_display=12, show=False)
        fig = plt.gcf()
        fig.set_size_inches(8, 5)
        plt.title('Why: SHAP contributions (log-odds of churn)', fontsize=11)
        plt.tight_layout()
        st.pyplot(fig, clear_figure=True)
        st.caption('Red bars push the client towards churn, blue bars towards staying. '
                   'The plot starts at the average prediction E[f(X)] and ends at this client\'s score f(x).')


# ---------------- sidebar ----------------
st.sidebar.title('Model')
choice = st.sidebar.radio('Which model?', list(MODEL_FILES), index=0)
bundle, explainer = load_model(MODEL_FILES[choice])
m = bundle['metrics']
no_flags = bundle['feature_set'] == 'C'
st.sidebar.markdown(
    f"Gradient Boosting, tuned in Week 3  \n"
    f"CV PR-AUC: **{m['cv_pr_auc_mean']:.3f} ± {m['cv_pr_auc_std']:.3f}**  \n"
    f"Test PR-AUC: **{m['test_pr_auc']:.3f}**  \n"
    f"Decision threshold: **{bundle['threshold']:.2f}** (best out-of-fold F1)  \n"
    f"Features used: {len(bundle['features'])}")
if no_flags:
    st.sidebar.info('This model does not use the complaint flag or the account status: '
                    'it predicts churn from usage behaviour only.')
st.sidebar.caption('Research demonstration: Iranian Churn dataset (UCI 563). Not for real customer decisions.')

# ---------------- main ----------------
st.title('Will this telecom client churn?')
st.write('Enter a client\'s account and usage values for months 1-9. The app returns the probability that the '
         'client leaves by month 12, a yes/no label, and the reasons behind the prediction.')

tab_one, tab_batch = st.tabs(['One client', 'Many clients (CSV upload)'])

with tab_one:
    ex = load_examples()
    pick = st.selectbox('Start from an example client (optional)', ['—'] + list(ex['example']))
    base = ex[ex['example'] == pick].iloc[0] if pick != '—' else None

    def default(col, fallback):
        return int(base[col]) if base is not None else fallback

    defaults = {'call_failure': 7, 'complains': 0, 'subscription_length': 32, 'charge_amount': 1,
                'seconds_of_use': 4000, 'frequency_of_use': 70, 'frequency_of_sms': 70,
                'distinct_called_numbers': 23, 'age_group': 3, 'tariff_plan': 1, 'status': 1}
    with st.form('client'):
        cols = st.columns(3)
        values = {}
        k = 0
        for col, (label, lo, hi, step) in FIELDS.items():
            if no_flags and col in FLAGS:
                continue
            with cols[k % 3]:
                v = default(col, defaults[col])
                if col == 'complains':
                    values[col] = st.selectbox(label, [0, 1], index=v, format_func=lambda x: 'Yes' if x else 'No')
                elif col == 'status':
                    values[col] = st.selectbox(label, [1, 2], index=v - 1,
                                               format_func=lambda x: 'Active' if x == 1 else 'Non-active')
                elif col == 'tariff_plan':
                    values[col] = st.selectbox(label, [1, 2], index=v - 1,
                                               format_func=lambda x: 'Pay as you go' if x == 1 else 'Contractual')
                else:
                    values[col] = st.number_input(label, min_value=lo, max_value=hi, value=min(max(v, lo), hi),
                                                  step=step)
            k += 1
        submitted = st.form_submit_button('Predict', type='primary')
    if submitted or base is not None:
        if base is not None and not submitted:
            st.caption(f"Example: {pick}. True outcome in the data: "
                       f"{'churned' if int(base['churn']) == 1 else 'stayed'}.")
        show_result(bundle, explainer, complete(pd.DataFrame([values])))

with tab_batch:
    need = [c for c in FIELDS if not (no_flags and c in FLAGS)]
    st.write('Upload a CSV with one row per client. Required columns (UCI names like "Call  Failure" also work): '
             + ', '.join(f'`{c}`' for c in need) + '.')
    st.download_button('Download a CSV template', load_examples().drop(columns=['example', 'churn'])[need]
                       .to_csv(index=False), 'clients_template.csv', 'text/csv')
    up = st.file_uploader('CSV file', type='csv')
    if up is not None:
        try:
            data = normalise_columns(pd.read_csv(up))
            missing = [c for c in need if c not in data]
            if missing:
                raise ValueError('missing columns: ' + ', '.join(missing))
            bad = data[need].apply(pd.to_numeric, errors='coerce').isna().any(axis=1)
            if bad.any():
                st.warning(f'{int(bad.sum())} row(s) with empty or non-numeric values were skipped.')
            data = data.loc[~bad].reset_index(drop=True)
            data[need] = data[need].apply(pd.to_numeric)
            # Values below the allowed minimum (e.g. negative counts) are impossible: skip these rows.
            # Values above the allowed maximum are outside the training data: keep them, but warn.
            below, above = out_of_range(data, need)
            if below.any():
                st.warning(f'{int(below.sum())} row(s) with impossible values (below the allowed minimum, '
                           f'e.g. negative counts) were skipped.')
            data = data.loc[~below].reset_index(drop=True)
            above = above.loc[~below].reset_index(drop=True)
            if above.any():
                st.warning(f'{int(above.sum())} row(s) have values above the range of the training data '
                           f'(see the `outside_training_range` column): treat their predictions with caution.')
            X_raw = complete(data[need])
            proba = bundle['pipeline'].predict_proba(X_raw)[:, 1] if len(X_raw) else np.array([])
            res = data.copy()
            res.insert(0, 'outside_training_range', above.values)
            res.insert(0, 'prediction', np.where(proba >= bundle['threshold'], 'churn', 'stay'))
            res.insert(0, 'churn_probability', proba.round(4))
            st.write(f"**{len(res)} clients**, {int((res['prediction'] == 'churn').sum())} flagged as likely to churn.")
            st.dataframe(res, width='stretch')
            st.download_button('Download predictions', res.to_csv(index=False), 'churn_predictions.csv', 'text/csv')
            if len(res):
                i = st.number_input('Explain row number', 0, len(res) - 1, 0)
                show_result(bundle, explainer, X_raw, int(i))
        except Exception as e:     # malformed file: show a message instead of a stack trace
            st.error(f'Could not read the file: {e}')
