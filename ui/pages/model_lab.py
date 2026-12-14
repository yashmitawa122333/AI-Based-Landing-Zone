"""Model Lab: train, compare and evaluate classifiers with a safety-tuned threshold."""
import streamlit as st

from lzsafe import data as D
from lzsafe import model as M
from lzsafe.config import MODELS_DIR
from ui import charts, state
from ui.theme import HIGHLIGHT

METRICS = [("accuracy", "Accuracy"), ("precision_safe", "Precision (safe)"), ("recall_safe", "Recall (safe)"),
           ("f1_safe", "F1 (safe)"), ("false_safe_rate", "False-safe rate"), ("roc_auc", "ROC-AUC"),
           ("cost", "Cost / tile")]
LOWER_IS_BETTER = {"false_safe_rate", "cost"}


def training_controls():
    labeled = state.labeled_datasets()
    c = st.columns([2, 2, 1, 1, 1])
    ds = c[0].selectbox("Training dataset", list(labeled), index=state.index_of(labeled, st.session_state.train_ds))
    name = c[1].selectbox("Model", M.MODEL_NAMES)
    test_size = c[2].slider("Test share", 0.1, 0.5, 0.3, 0.05)
    max_fsr = c[3].slider("Max false-safe rate", 0.01, 0.5, 0.10, 0.01,
                          help="Share of truly UNSAFE tiles we accept being cleared as safe. Sets the decision threshold.")
    calibrate = c[4].checkbox("Calibrate", help="Isotonic calibration so probabilities mean what they say.")
    df, _ = D.validate_and_clean(state.get_dataset(labeled[ds]))
    fp = D.dataset_fingerprint(df)

    b = st.columns([1, 1, 4])
    if b[0].button("🚀 Train", type="primary"):
        state.set_model(state.train_model(fp, name, test_size, 42, max_fsr, calibrate, df), ds)
    if b[1].button("⚖️ Compare all models (5-fold CV)"):
        st.session_state.compare = state.compare_models(fp, df)
    if "compare" in st.session_state:
        st.dataframe(st.session_state.compare.style.format(precision=4)
                     .highlight_max(subset=["ROC-AUC", "PR-AUC", "F1 (safe)"], color=HIGHLIGHT)
                     .highlight_min(subset=["Brier"], color=HIGHLIGHT), hide_index=True, width="stretch")
    return fp, test_size


def metric_cards(m: dict, m50: dict) -> None:
    for col, (key, label) in zip(st.columns(len(METRICS)), METRICS):
        delta = None if key == "roc_auc" else f"{m[key] - m50[key]:+.3f} vs 0.5"
        col.metric(label, f"{m[key]:.3f}", delta, delta_color="inverse" if key in LOWER_IS_BETTER else "normal")


def accuracy_explainer(tm, m: dict, m50: dict, thr: float) -> None:
    one_in = max(1, round(1 / max(m50["false_safe_rate"], 1e-9)))
    with st.expander("Why accuracy alone is not enough for a safety-critical system", expanded=True):
        st.markdown(f"""
* A trivial *"everything is safe"* model scores **{tm.y_test.mean():.0%} accuracy** here, but clears **100 %** of unsafe tiles.
* At the default 0.5 threshold this model has accuracy **{m50['accuracy']:.1%}** yet a false-safe rate of
  **{m50['false_safe_rate']:.0%}**: about one in {one_in} unsafe tiles would be approved for landing.
* Errors are **asymmetric**: a false *safe* can destroy the aircraft or hurt people; a false *unsafe* only costs a diversion.
  Accuracy weighs them equally. We therefore report precision/recall per class, the false-safe rate, ROC/PR-AUC
  (threshold-free ranking quality), calibration (are 0.9 predictions right 90 % of the time?) and an explicit cost.
* At the chosen threshold **{thr:.2f}** accuracy drops to {m['accuracy']:.1%} but the false-safe rate falls to
  **{m['false_safe_rate']:.1%}** and expected cost goes from {m50['cost']:.2f} to {m['cost']:.2f} per tile.
  That is the right trade for an aircraft.
""")


# --- page ------------------------------------------------------------------------
st.title("Model Lab")
fp, test_size = training_controls()

tm = state.current_model()
st.divider()
st.subheader(f"{tm.name}: evaluated on {tm.meta['n_test']} held-out tiles")
thr = st.slider("Decision threshold (predict SAFE if p ≥ threshold)", 0.05, 0.95, float(tm.threshold), 0.01,
                help=f"Auto-tuned value {tm.threshold:.2f} keeps the false-safe rate ≤ {tm.meta['max_fsr']:.0%}")
cost_fs = st.sidebar.number_input("Cost of a false SAFE (crash)", 1.0, 100.0, 10.0,
                                  help="Relative to a false UNSAFE (diversion), which costs 1.")
m, m50 = tm.metrics(thr, cost_fs=cost_fs), tm.metrics(0.5, cost_fs=cost_fs)
metric_cards(m, m50)

left, right = st.columns(2)
left.plotly_chart(charts.confusion(m), width="stretch")
right.plotly_chart(charts.threshold_tradeoff(M.threshold_sweep(tm.y_test, tm.proba_test, cost_fs=cost_fs), thr),
                   width="stretch")

curves = M.curves(tm)
c1, c2, c3 = st.columns(3)
c1.plotly_chart(charts.roc(curves, m), width="stretch")
c2.plotly_chart(charts.precision_recall(curves, m), width="stretch")
c3.plotly_chart(charts.calibration(M.reliability(tm), m["brier"]), width="stretch")

imp = state.permutation_importance(f"{fp}_{tm.name}_{tm.calibrated}_{test_size}", tm)
st.plotly_chart(charts.importance(imp), width="stretch")

accuracy_explainer(tm, m, m50, thr)

if st.button("💾 Save model to models/"):
    st.success(f"Saved to {tm.save().relative_to(MODELS_DIR.parent)}")
