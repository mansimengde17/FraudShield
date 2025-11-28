"""Fraud Shield console: hybrid modeling, human oversight, monitoring, and RAI."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

try:  # optional dependency for explainability
    import shap  # type: ignore
except Exception:  # pragma: no cover
    shap = None

PROJECT_ROOT = Path(__file__).parent.parent
PROCESSED_DATA = PROJECT_ROOT / "data" / "processed" / "train_processed.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "model.pkl"
FEEDBACK_LOG = PROJECT_ROOT / "data" / "feedback" / "feedback_log.csv"
FEEDBACK_LOG.parent.mkdir(parents=True, exist_ok=True)

st.set_page_config(page_title="Fraud Shield Console", layout="wide")


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    drop_cols = ["isFraud", "TransactionID", "TransactionDT"]
    features = df.drop(drop_cols, axis=1, errors="ignore")
    object_cols = features.select_dtypes(exclude=["number"]).columns
    return features.drop(object_cols, axis=1)


def align_to_model(features: pd.DataFrame, booster) -> pd.DataFrame:
    """Ensure feature columns match the LightGBM training schema."""
    trained_cols = list(getattr(booster, "feature_name", lambda: features.columns)())
    if not trained_cols:
        return features

    aligned = features.copy()
    feature_set = set(aligned.columns)
    missing = [col for col in trained_cols if col not in feature_set]
    for col in missing:
        aligned[col] = 0.0

    extra = [col for col in aligned.columns if col not in trained_cols]
    if extra:
        aligned = aligned.drop(columns=extra)

    return aligned[trained_cols]


@st.cache_data(show_spinner=False)
def load_processed_data(limit: int = 40000) -> Optional[pd.DataFrame]:
    if not PROCESSED_DATA.exists():
        return None
    df = pd.read_csv(PROCESSED_DATA)
    if limit and len(df) > limit:
        df = df.sample(limit, random_state=42).reset_index(drop=True)
    return df


@st.cache_resource(show_spinner=False)
def load_boost_model():
    if not MODEL_PATH.exists():
        return None
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_resource(show_spinner=False)
def fit_anomaly_model(df: pd.DataFrame) -> IsolationForest:
    model = IsolationForest(
        n_estimators=300,
        contamination=0.02,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(prepare_features(df))
    return model


def score_transactions(
    df: pd.DataFrame,
    booster,
    anomaly: IsolationForest,
    config: Dict[str, float],
) -> pd.DataFrame:
    feats = align_to_model(prepare_features(df), booster)
    best_iter = getattr(booster, "best_iteration", None)
    kwargs = {"num_iteration": best_iter} if best_iter else {}
    supervised = booster.predict(feats, **kwargs)
    anomaly_raw = -anomaly.decision_function(feats)
    anomaly_scaled = (anomaly_raw - anomaly_raw.min()) / (
        anomaly_raw.max() - anomaly_raw.min() + 1e-9
    )
    combined = (
        config["supervised_weight"] * supervised
        + (1 - config["supervised_weight"]) * anomaly_scaled
    )
    decisions = np.where(
        combined >= config["block_threshold"],
        "Block",
        np.where(
            combined >= config["review_threshold"],
            "Review",
            "Approve",
        ),
    )
    enriched = df.copy()
    enriched["fraud_probability"] = supervised
    enriched["anomaly_score"] = anomaly_scaled
    enriched["combined_score"] = combined
    enriched["decision"] = decisions
    return enriched


def compute_metrics(df: pd.DataFrame) -> Dict[str, float]:
    target = df["isFraud"]
    pred = (df["combined_score"] >= 0.5).astype(int)
    proba = df["fraud_probability"]
    return {
        "AUC": float(roc_auc_score(target, proba)),
        "Accuracy": float(accuracy_score(target, pred)),
        "Precision": float(precision_score(target, pred, zero_division=0)),
        "Recall": float(recall_score(target, pred, zero_division=0)),
        "F1": float(f1_score(target, pred, zero_division=0)),
        "Fraud Rate": float(target.mean()),
    }


def load_feedback() -> pd.DataFrame:
    if FEEDBACK_LOG.exists():
        return pd.read_csv(FEEDBACK_LOG)
    return pd.DataFrame(
        columns=[
            "TransactionID",
            "combined_score",
            "model_decision",
            "analyst_action",
            "comments",
        ]
    )


def log_feedback(entry: pd.DataFrame):
    updated = pd.concat([load_feedback(), entry], ignore_index=True)
    updated.to_csv(FEEDBACK_LOG, index=False)


@st.cache_data(show_spinner=False)
def shap_summary(_booster, df: pd.DataFrame):
    if shap is None:
        return None
    feats = align_to_model(prepare_features(df), _booster)
    sample = feats.sample(min(len(feats), 500), random_state=7)
    explainer = shap.TreeExplainer(_booster)
    values = explainer.shap_values(sample)
    if isinstance(values, list):  # LightGBM binary models return list
        values = values[1]
    mean_abs = np.abs(values).mean(axis=0)
    return (
        pd.DataFrame({"feature": sample.columns, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )


def drift_snapshot(stream_df: pd.DataFrame, baseline: pd.DataFrame) -> pd.DataFrame:
    base = prepare_features(baseline).select_dtypes(include="number")
    cur = prepare_features(stream_df).select_dtypes(include="number")
    rows = []
    for col in cur.columns[:10]:
        ref_hist = np.histogram(base[col], bins=10, density=True)[0] + 1e-6
        cur_hist = np.histogram(cur[col], bins=10, density=True)[0] + 1e-6
        psi = np.sum((cur_hist - ref_hist) * np.log(cur_hist / ref_hist))
        rows.append({"feature": col, "psi": float(psi)})
    return pd.DataFrame(rows)


def adversarial_study(df: pd.DataFrame, booster, anomaly: IsolationForest):
    sample = df.sample(min(len(df), 200), random_state=19)
    feats = align_to_model(prepare_features(sample), booster)
    perturbed = feats.copy()
    if "TransactionAmt" in perturbed.columns:
        perturbed["TransactionAmt"] *= 1.25
    if "dist1" in perturbed.columns:
        perturbed["dist1"] = perturbed["dist1"].fillna(0) + 5
    best_iter = getattr(booster, "best_iteration", None)
    kwargs = {"num_iteration": best_iter} if best_iter else {}
    base_prob = booster.predict(feats, **kwargs)
    adv_prob = booster.predict(perturbed, **kwargs)
    base_anom = -anomaly.decision_function(feats)
    adv_anom = -anomaly.decision_function(perturbed)
    return pd.DataFrame(
        {
            "baseline_prob": base_prob,
            "adversarial_prob": adv_prob,
            "delta_prob": adv_prob - base_prob,
            "baseline_anomaly": base_anom,
            "adversarial_anomaly": adv_anom,
        }
    )


def sidebar_controls(df: pd.DataFrame) -> Dict[str, float]:
    with st.sidebar:
        st.header("Fraud Shield Controls")
        st.metric("Rows Loaded", f"{len(df):,}")
        st.metric("Fraud Rows", f"{int(df['isFraud'].sum()):,}")
        st.divider()
        weight = st.slider("Supervised weight", 0.1, 0.9, 0.7, 0.05)
        block = st.slider("Block threshold", 0.6, 0.98, 0.85, 0.01)
        review = st.slider("Review threshold", 0.2, 0.8, 0.55, 0.01)
    return {
        "supervised_weight": weight,
        "block_threshold": block,
        "review_threshold": review,
    }


def render_live_tab(stream_df: pd.DataFrame):
    st.subheader("Live Stream & Decisions")
    st.caption(
        "Hybrid risk scores combining LightGBM probability and Isolation Forest anomaly score."
    )
    st.dataframe(
        stream_df[
            [
                "TransactionID",
                "TransactionAmt",
                "fraud_probability",
                "anomaly_score",
                "combined_score",
                "decision",
            ]
        ].head(50),
        use_container_width=True,
    )


def render_queue_tab(stream_df: pd.DataFrame):
    st.subheader("Analyst Review Queue")
    queue = stream_df[stream_df["decision"] == "Review"]
    st.write(f"Queued transactions: {len(queue)}")
    if queue.empty:
        st.info("No items awaiting human triage.")
        return

    st.dataframe(queue.head(20), use_container_width=True)
    txn_id = st.selectbox(
        "Select TransactionID",
        queue["TransactionID"].astype(str),
    )
    action = st.radio("Analyst action", ["Approve", "Block"], horizontal=True)
    comment = st.text_input("Comment (optional)")
    if st.button("Submit decision"):
        entry = queue[queue["TransactionID"].astype(str) == txn_id].copy()
        entry["model_decision"] = entry["decision"]
        entry["analyst_action"] = action
        entry["comments"] = comment
        log_feedback(
            entry[
                [
                    "TransactionID",
                    "combined_score",
                    "model_decision",
                    "analyst_action",
                    "comments",
                ]
            ]
        )
        st.success(f"Decision recorded for TransactionID {txn_id}")

    feedback = load_feedback()
    if not feedback.empty:
        st.markdown("#### Recent analyst feedback")
        st.dataframe(feedback.tail(10), use_container_width=True)


def render_health_tab(enriched_df: pd.DataFrame):
    st.subheader("Model Health & Performance")
    metrics = compute_metrics(enriched_df)
    cols = st.columns(len(metrics))
    for col, (name, value) in zip(cols, metrics.items()):
        display = f"{value:.3f}" if name != "Fraud Rate" else f"{value*100:.2f}%"
        col.metric(name, display)

    cm = confusion_matrix(
        enriched_df["isFraud"], (enriched_df["combined_score"] >= 0.5).astype(int)
    )
    st.markdown("#### Confusion matrix (0.5 cut)")
    st.dataframe(
        pd.DataFrame(
            cm,
            index=["Actual 0", "Actual 1"],
            columns=["Pred 0", "Pred 1"],
        ),
        use_container_width=False,
    )


def render_explainability_tab(df: pd.DataFrame, booster):
    st.subheader("Explainability & Responsible AI")
    summary = shap_summary(booster, df)
    if summary is None:
        st.info("Install `shap` to enable SHAP-based explanations.")
    else:
        st.markdown("#### Mean absolute SHAP contributions")
        st.bar_chart(summary.head(20).set_index("feature"), height=420)

    if "ProductCD" in df.columns:
        subgroup = (
            df.groupby("ProductCD")["isFraud"]
            .agg(["mean", "count"])
            .rename(columns={"mean": "fraud_rate"})
        )
        st.markdown("#### Subgroup fraud rates (fairness proxy)")
        st.dataframe(subgroup, use_container_width=True)
    else:
        st.info("Subgroup fairness preview needs `ProductCD` in processed data.")


def render_monitoring_tab(
    stream_df: pd.DataFrame,
    baseline_df: pd.DataFrame,
    booster,
    anomaly: IsolationForest,
):
    st.subheader("Monitoring, Drift & Adversarial Hardening")
    drift = drift_snapshot(stream_df, baseline_df)
    st.markdown("#### PSI drift snapshot (low<0.1, med 0.1-0.25, high>0.25)")
    st.dataframe(drift, use_container_width=True)

    adv = adversarial_study(stream_df, booster, anomaly)
    st.markdown("#### Adversarial stress test deltas")
    st.dataframe(
        adv[["baseline_prob", "adversarial_prob", "delta_prob"]].head(15),
        use_container_width=True,
    )


def main():
    st.title("Fraud Shield – Adaptive Fraud & Account Compromise Console")
    st.caption(
        "Hybrid modeling with analyst-in-the-loop triage, adversarial testing, and Responsible AI insights."
    )

    df = load_processed_data()
    booster = load_boost_model()

    if df is None:
        st.error("Processed data not found. Run `python src/features.py` first.")
        return

    if booster is None:
        st.error("Trained model not found. Run `python src/modeling/train.py` first.")
        return

    anomaly_model = fit_anomaly_model(df)
    config = sidebar_controls(df)
    batch_size = st.slider("Simulated stream batch size", 200, 4000, 800, 100)
    stream_df = df.sample(batch_size, random_state=21).reset_index(drop=True)
    enriched_stream = score_transactions(stream_df, booster, anomaly_model, config)

    tabs = st.tabs(
        [
            "Live Stream",
            "Analyst Queue",
            "Model Health",
            "Explainability",
            "Monitoring & Adversarial",
        ]
    )
    with tabs[0]:
        render_live_tab(enriched_stream)
    with tabs[1]:
        render_queue_tab(enriched_stream)
    with tabs[2]:
        render_health_tab(enriched_stream)
    with tabs[3]:
        render_explainability_tab(df, booster)
    with tabs[4]:
        render_monitoring_tab(enriched_stream, df, booster, anomaly_model)


if __name__ == "__main__":
    main()


