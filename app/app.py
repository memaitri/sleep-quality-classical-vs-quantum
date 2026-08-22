"""
Live demo: enter a day's habits -> classical RF prediction + quantum VQC
prediction shown side by side, plus the stored comparison metrics.

Run with: streamlit run app/app.py  (from the sleepq/ directory)
"""
import json
import numpy as np
import pandas as pd
import joblib
import streamlit as st
from pathlib import Path

BASE_DIR   = Path(__file__).resolve().parent.parent
MODELS     = BASE_DIR / "models"
ASSETS     = Path(__file__).resolve().parent / "assets"
TOP_FEATURES = ["steps", "screen_time", "bedtime_variance"]
ALL_FEATURES = ["steps", "heart_rate", "screen_time", "bedtime_variance"]

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Sleep Quality: Classical vs Quantum", layout="centered")

# ── Global CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Tighten default Streamlit top padding */
.block-container { padding-top: 1.2rem !important; }

/* Result cards */
.result-card {
    border-radius: 12px;
    padding: 1.1rem 1.4rem 1.0rem;
    box-shadow: 0 2px 8px rgba(0,0,0,0.10);
    margin-bottom: 0.4rem;
}
.card-good {
    background: #e8f5e9;
    border: 1.5px solid #43a047;
}
.card-poor {
    background: #fff3e0;
    border: 1.5px solid #ef6c00;
}
.card-title {
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: #555;
    margin-bottom: 0.25rem;
}
.card-label {
    font-size: 1.75rem;
    font-weight: 700;
    line-height: 1.15;
}
.card-good  .card-label { color: #2e7d32; }
.card-poor  .card-label { color: #e65100; }
.card-sub {
    font-size: 0.82rem;
    color: #666;
    margin-top: 0.2rem;
}

/* Comparison table */
.cmp-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.88rem;
    margin-top: 0.5rem;
}
.cmp-table th {
    background: #37474f;
    color: #fff;
    padding: 7px 12px;
    text-align: center;
}
.cmp-table th:first-child { text-align: left; border-radius: 8px 0 0 0; }
.cmp-table th:last-child  { border-radius: 0 8px 0 0; }
.cmp-table td {
    padding: 6px 12px;
    border-bottom: 1px solid #e0e0e0;
    text-align: center;
}
.cmp-table td:first-child { text-align: left; font-weight: 500; }
.cmp-table tr:last-child td { border-bottom: none; }
.cmp-table tr:nth-child(even) td { background: #f9f9f9; }
.winner {
    font-weight: 700;
    background: #e8f5e9 !important;
    color: #2e7d32;
    border-radius: 4px;
}
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.title("💤 Sleep Quality Predictor")
st.caption("Classical Random Forest vs Quantum VQC — same data, live comparison")


# ── Model loaders ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_classical():
    clf    = joblib.load(MODELS / "classical_rf.joblib")
    scaler = joblib.load(MODELS / "scaler.joblib")
    return clf, scaler


@st.cache_resource
def load_quantum():
    from qiskit.circuit.library import zz_feature_map, real_amplitudes
    from qiskit_machine_learning.algorithms.classifiers import VQC
    from qiskit_algorithms.optimizers import COBYLA

    weights  = np.load(MODELS / "quantum_weights.npy")
    q_scaler = joblib.load(MODELS / "quantum_scaler.joblib")
    num_qubits  = len(TOP_FEATURES)
    feature_map = zz_feature_map(feature_dimension=num_qubits, reps=2, entanglement="linear")
    ansatz      = real_amplitudes(num_qubits=num_qubits, reps=2)
    min_iters   = len(weights) + 2
    vqc = VQC(
        feature_map=feature_map,
        ansatz=ansatz,
        optimizer=COBYLA(maxiter=min_iters),
        initial_point=weights,
    )
    X_train  = pd.read_csv(MODELS / "X_train.csv")[TOP_FEATURES]
    y_train  = pd.read_csv(MODELS / "y_train.csv").iloc[:, 0].values
    X_train_q = q_scaler.transform(X_train)
    vqc.fit(X_train_q, y_train)
    return vqc, q_scaler


clf, scaler = load_classical()


# ── Input sliders ─────────────────────────────────────────────────────────────
st.subheader("Enter today's habits")
steps            = st.slider("Steps", 500, 20000, 7000, step=100)
heart_rate       = st.slider("Avg resting heart rate (bpm)", 45, 110, 70)
screen_time      = st.slider("Screen time before bed (hrs)", 0.5, 14.0, 5.0, step=0.5)
bedtime_variance = st.slider("Bedtime variance vs usual (min)", 0, 180, 45)


# ── Helper: render a result card ──────────────────────────────────────────────
def result_card(title: str, pred: int, subtitle: str = "") -> None:
    css_class = "card-good" if pred == 1 else "card-poor"
    label     = "Good 😴"   if pred == 1 else "Poor 😩"
    sub_html  = f'<div class="card-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(f"""
    <div class="result-card {css_class}">
        <div class="card-title">{title}</div>
        <div class="card-label">{label}</div>
        {sub_html}
    </div>
    """, unsafe_allow_html=True)


# ── Helper: render highlighted comparison table ───────────────────────────────
def comparison_table(c: dict, q: dict) -> None:
    rows = [
        # (label, c_val, q_val, higher_is_better)
        ("Accuracy",       c["accuracy"],       q["accuracy"],       True),
        ("F1 Score",       c["f1"],             q["f1"],             True),
        ("Precision",      c["precision"],       q["precision"],      True),
        ("Recall",         c["recall"],         q["recall"],         True),
        ("Train time (s)", c["train_time_sec"], q["train_time_sec"], False),
    ]

    def fmt(val, is_time):
        return f"{val:.2f}s" if is_time else f"{val:.2%}"

    html = ['<table class="cmp-table">',
            '<tr><th>Metric</th><th>Classical (RF)</th><th>Quantum (VQC)</th></tr>']

    for label, cv, qv, higher_better in rows:
        is_time = label == "Train time (s)"
        c_wins  = (cv > qv) if higher_better else (cv < qv)
        q_wins  = (qv > cv) if higher_better else (qv < cv)
        c_cls   = ' class="winner"' if c_wins else ""
        q_cls   = ' class="winner"' if q_wins else ""
        html.append(
            f"<tr>"
            f"<td>{label}</td>"
            f"<td{c_cls}>{fmt(cv, is_time)}</td>"
            f"<td{q_cls}>{fmt(qv, is_time)}</td>"
            f"</tr>"
        )

    html.append("</table>")
    st.markdown("\n".join(html), unsafe_allow_html=True)


# ── Predict ───────────────────────────────────────────────────────────────────
if st.button("Predict sleep quality", use_container_width=True):

    X_df = pd.DataFrame(
        [[steps, heart_rate, screen_time, bedtime_variance]],
        columns=ALL_FEATURES,
    )
    X_scaled      = scaler.transform(X_df)
    classical_pred = clf.predict(X_scaled)[0]
    probas         = clf.predict_proba(X_scaled)[0]
    confidence     = probas[classical_pred] * 100

    col1, col2 = st.columns(2)

    with col1:
        result_card(
            "Classical (Random Forest)",
            classical_pred,
            f"{confidence:.1f}% confidence",
        )

    with col2:
        with st.spinner("Running quantum circuit..."):
            vqc, q_scaler = load_quantum()
            X_top_df = pd.DataFrame(
                [[steps, screen_time, bedtime_variance]],
                columns=TOP_FEATURES,
            )
            X_q    = q_scaler.transform(X_top_df)
            q_pred = int(np.asarray(vqc.predict(X_q)).flat[0])
        result_card("Quantum (VQC, 3 qubits)", q_pred)

    # ── Quantum circuit diagram ───────────────────────────────────────────────
    circuit_img = ASSETS / "quantum_circuit.png"
    if circuit_img.exists():
        st.markdown("**Quantum circuit** (ZZFeatureMap + RealAmplitudes ansatz):")
        st.image(str(circuit_img), use_container_width=True)

    st.divider()

    # ── Metrics table ─────────────────────────────────────────────────────────
    st.subheader("Model comparison (test set)")
    with open(MODELS / "classical_metrics.json") as f:
        c_metrics = json.load(f)
    with open(MODELS / "quantum_metrics.json") as f:
        q_metrics = json.load(f)

    comparison_table(c_metrics, q_metrics)
    st.caption(
        "Green highlight = better score in that row. "
        "Quantum model: ZZFeatureMap + RealAmplitudes ansatz, 3 qubits, "
        "COBYLA optimizer, Qiskit Aer statevector simulator."
    )
