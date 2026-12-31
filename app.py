from __future__ import annotations

import os
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import robot_kinematics as rk


st.set_page_config(
    page_title="UR5 Kinematics Studio",
    page_icon="🦾",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "ur5_dataset_clean.csv"
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "figures"

JOINT_COLS = ["q1(rad)", "q2(rad)", "q3(rad)", "q4(rad)", "q5(rad)", "q6(rad)"]
EE_COLS = ["x(m)", "y(m)", "z(m)"]
RPY_COLS = ["roll(rad)", "pitch(rad)", "yaw(rad)"]

PRESETS = {
    "Home (all zeros)": [0, 0, 0, 0, 0, 0],
    "Upright": [0, -90, 0, -90, 0, 0],
    "Ready / pick pose": [0, -110, 100, -80, -90, 0],
    "Reach forward": [45, -45, 30, -75, -90, 0],
    "Folded": [-60, -150, 140, -170, 90, 30],
}

MODEL_COLORS = {
    "Decision Tree": "#60a5fa",
    "Random Forest": "#34d399",
    "XGBoost": "#f87171",
    "Deep Learning": "#a78bfa",
    "DH FK (Math)": "#fbbf24",
}


# =========================
# Styling
# =========================
def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
            :root {
                --bg-card: rgba(11, 21, 38, 0.88);
                --text-main: #f5f7fb;
                --text-soft: #b7c2d7;
                --accent: #22d3ee;
                --border: rgba(148, 163, 184, 0.16);
            }
            [data-testid="stAppViewContainer"] {
                background:
                    radial-gradient(circle at top left, rgba(34, 211, 238, 0.09), transparent 28%),
                    radial-gradient(circle at top right, rgba(167, 139, 250, 0.10), transparent 24%),
                    linear-gradient(180deg, #08111f 0%, #0b1324 40%, #050914 100%);
            }
            [data-testid="stHeader"] { background: rgba(0, 0, 0, 0); }
            [data-testid="stSidebar"] {
                background: linear-gradient(180deg, rgba(9, 17, 31, 0.98) 0%, rgba(7, 11, 22, 0.98) 100%);
                border-right: 1px solid var(--border);
            }
            .block-container { padding-top: 2rem; padding-bottom: 2.5rem; }
            .stButton > button, .stFormSubmitButton > button {
                border: 0 !important;
                border-radius: 14px !important;
                background: linear-gradient(135deg, #06b6d4 0%, #0ea5e9 100%) !important;
                color: white !important;
                font-weight: 700 !important;
                box-shadow: 0 12px 28px rgba(14, 165, 233, 0.18) !important;
            }
            .hero-card, .metric-card {
                border: 1px solid var(--border);
                background: var(--bg-card);
                border-radius: 22px;
                padding: 1.2rem 1.4rem;
                box-shadow: 0 18px 50px rgba(0, 0, 0, 0.28);
            }
            .hero-card h1 { margin: 0; color: var(--text-main); font-size: 2.1rem; line-height: 1.15; }
            .hero-card p { margin: 0.7rem 0 0 0; color: var(--text-soft); line-height: 1.6; }
            .hero-badges { display: flex; gap: 0.5rem; flex-wrap: wrap; margin-top: 0.9rem; }
            .hero-badge {
                padding: 0.35rem 0.7rem; border-radius: 999px;
                border: 1px solid rgba(34, 211, 238, 0.22); background: rgba(34, 211, 238, 0.08);
                color: #d8fbff; font-size: 0.82rem; font-weight: 600;
            }
            .metric-card { padding: 0.9rem 1.1rem; }
            .metric-card .metric-label { color: var(--text-soft); font-size: 0.85rem; margin-bottom: 0.35rem; }
            .metric-card .metric-value { color: white; font-size: 1.55rem; font-weight: 800; line-height: 1.1; }
            .metric-card .metric-note { color: #8fe9ff; font-size: 0.78rem; margin-top: 0.35rem; }
            .section-title { color: white; font-size: 1.2rem; font-weight: 800; margin: 0.3rem 0 0.2rem 0; }
            .section-caption { color: var(--text-soft); margin-bottom: 0.8rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def metric_card(label: str, value: str, note: str = "") -> None:
    note_html = f'<div class="metric-note">{note}</div>' if note else ""
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div>{note_html}</div>',
        unsafe_allow_html=True,
    )


def section(title: str, caption: str = "") -> None:
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
    if caption:
        st.markdown(f'<div class="section-caption">{caption}</div>', unsafe_allow_html=True)


# =========================
# Data / model loading
# =========================
@st.cache_data
def load_dataset() -> pd.DataFrame | None:
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)
    return None


@st.cache_resource(show_spinner="Loading ML models ...")
def load_ml_models() -> dict:
    models = {}
    files = {
        "Decision Tree": "decision_tree_model.pkl",
        "Random Forest": "random_forest_model.pkl",
        "XGBoost": "xgboost_model.pkl",
    }
    for name, file_name in files.items():
        path = MODELS_DIR / file_name
        if path.exists():
            models[name] = joblib.load(path)
    scaler_path = MODELS_DIR / "scaler.pkl"
    nn_path = MODELS_DIR / "deep_learning_model.keras"
    if scaler_path.exists() and nn_path.exists():
        from tensorflow.keras.models import load_model

        models["scaler"] = joblib.load(scaler_path)
        models["Deep Learning"] = load_model(nn_path, compile=False)
    return models


def make_features(q: np.ndarray) -> pd.DataFrame:
    # Same sin / cos features used in notebook 05
    q = np.atleast_2d(q)
    feats = {}
    for i in range(6):
        feats[f"sin_q{i + 1}"] = np.sin(q[:, i])
        feats[f"cos_q{i + 1}"] = np.cos(q[:, i])
    return pd.DataFrame(feats)


# =========================
# 3D robot plot
# =========================
def axis_layout(height: int = 620) -> dict:
    return dict(
        template="plotly_dark",
        height=height,
        margin=dict(l=0, r=0, t=30, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        scene=dict(
            xaxis=dict(title="X (m)", range=[-1.0, 1.0], backgroundcolor="#0b1324"),
            yaxis=dict(title="Y (m)", range=[-1.0, 1.0], backgroundcolor="#0b1324"),
            zaxis=dict(title="Z (m)", range=[-0.45, 1.1], backgroundcolor="#0b1324"),
            aspectmode="manual",
            aspectratio=dict(x=1, y=1, z=0.78),
            camera=dict(eye=dict(x=1.5, y=1.3, z=0.9)),
        ),
        legend=dict(orientation="h", yanchor="bottom", y=0.0, x=0.0),
    )


def arm_traces(q, color="#22d3ee", name="Arm", show_frames=True, opacity=1.0, width=10):
    _, frames = rk.forward_kinematics(q)
    p = np.array([F[:3, 3] for F in frames])
    traces = [
        go.Scatter3d(
            x=p[:, 0], y=p[:, 1], z=p[:, 2],
            mode="lines+markers",
            line=dict(color=color, width=width),
            marker=dict(size=5, color="#e2e8f0"),
            opacity=opacity,
            name=name,
            hovertext=["Base"] + rk.JOINT_LABELS[1:] + ["End-effector"],
        ),
        go.Scatter3d(
            x=[p[-1, 0]], y=[p[-1, 1]], z=[p[-1, 2]],
            mode="markers", marker=dict(size=8, color="#f43f5e"),
            name=f"{name} EE", showlegend=False,
        ),
    ]
    if show_frames:
        for F in [frames[0], frames[-1]]:
            o = F[:3, 3]
            for k, c in enumerate(["#ef4444", "#22c55e", "#3b82f6"]):
                tip = o + F[:3, k] * 0.12
                traces.append(go.Scatter3d(
                    x=[o[0], tip[0]], y=[o[1], tip[1]], z=[o[2], tip[2]],
                    mode="lines", line=dict(color=c, width=5), showlegend=False, hoverinfo="skip",
                ))
    return traces


def floor_trace():
    g = np.linspace(-1, 1, 2)
    return go.Surface(
        x=np.array([g, g]), y=np.array([[-1, -1], [1, 1]]), z=np.zeros((2, 2)),
        showscale=False, opacity=0.12, colorscale=[[0, "#334155"], [1, "#334155"]], hoverinfo="skip",
    )


# =========================
# Session state
# =========================
def init_state() -> None:
    st.session_state.setdefault("preset_choice", "Ready / pick pose")
    for i, v in enumerate(PRESETS["Ready / pick pose"]):
        st.session_state.setdefault(f"j{i}", float(v))
    q0 = np.radians(PRESETS["Reach forward"])
    T0, _ = rk.forward_kinematics(q0)
    rpy0 = np.degrees(rk.rotation_to_rpy(T0[:3, :3]))
    defaults = {"ik_x": T0[0, 3], "ik_y": T0[1, 3], "ik_z": T0[2, 3],
                "ik_roll": rpy0[0], "ik_pitch": rpy0[1], "ik_yaw": rpy0[2]}
    for k, v in defaults.items():
        st.session_state.setdefault(k, round(float(v), 4) if k in ("ik_x", "ik_y", "ik_z") else round(float(v), 2))


def set_joints(values_deg) -> None:
    for i, v in enumerate(values_deg):
        st.session_state[f"j{i}"] = float(np.clip(round(float(v), 1), -360.0, 360.0))


def current_q() -> np.ndarray:
    return np.radians([st.session_state[f"j{i}"] for i in range(6)])


def apply_preset() -> None:
    set_joints(PRESETS[st.session_state["preset_choice"]])


def random_dataset_pose() -> None:
    df = load_dataset()
    if df is not None:
        row = df.sample(1).iloc[0]
        set_joints(np.degrees(row[JOINT_COLS].values.astype(float)))


def copy_fk_to_ik() -> None:
    T, _ = rk.forward_kinematics(current_q())
    rpy = np.degrees(rk.rotation_to_rpy(T[:3, :3]))
    st.session_state.update({
        "ik_x": round(float(T[0, 3]), 4), "ik_y": round(float(T[1, 3]), 4), "ik_z": round(float(T[2, 3]), 4),
        "ik_roll": round(float(rpy[0]), 2), "ik_pitch": round(float(rpy[1]), 2), "ik_yaw": round(float(rpy[2]), 2),
    })


def send_solution_to_fk(q_rad) -> None:
    set_joints(np.degrees(q_rad))


# =========================
# Sections
# =========================
def render_hero(df: pd.DataFrame | None) -> None:
    left, right = st.columns([1.7, 1.0], gap="large")
    with left:
        st.markdown(
            """
            <div class="hero-card">
                <h1>🦾 UR5 Kinematics Studio</h1>
                <p>Interactive Forward &amp; Inverse Kinematics for the Universal Robots UR5 (6-DOF):
                Denavit-Hartenberg, geometric/algebraic closed-form IK, Jacobian damped least squares,
                and machine-learning models trained on the robot motion dataset.</p>
                <div class="hero-badges">
                    <span class="hero-badge">D-H Parameters</span>
                    <span class="hero-badge">Analytical IK (8 solutions)</span>
                    <span class="hero-badge">Jacobian DLS</span>
                    <span class="hero-badge">DT · RF · XGBoost · NN</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        c1, c2 = st.columns(2)
        with c1:
            metric_card("Robot", "UR5", "6 revolute joints")
            metric_card("Samples", f"{len(df):,}" if df is not None else "—", "clean dataset")
        with c2:
            metric_card("Max reach", "0.95 m", "from shoulder")
            metric_card("Trajectories", f"{df['trajectory_id'].nunique()}" if df is not None else "—", "10 Hz motion logs")


def render_sidebar() -> None:
    st.sidebar.markdown("## 🎛️ Joint Control")
    st.sidebar.caption("These joint angles drive the FK view and the ML comparison.")
    st.sidebar.selectbox("Preset", list(PRESETS.keys()), key="preset_choice", on_change=apply_preset)
    st.sidebar.button("🎲 Random pose from dataset", on_click=random_dataset_pose, width="stretch")
    for i in range(6):
        st.sidebar.slider(
            f"q{i + 1} – {rk.JOINT_LABELS[i]} (deg)",
            min_value=-360.0, max_value=360.0, step=0.5, key=f"j{i}",
        )
    st.sidebar.button("➡️ Use this pose as IK target", on_click=copy_fk_to_ik, width="stretch")

    with st.sidebar.expander("D-H Table (UR5)", expanded=False):
        st.dataframe(pd.DataFrame({
            "θ": [f"q{i}" for i in range(1, 7)],
            "d (m)": rk.D,
            "a (m)": rk.A,
            "α (deg)": np.degrees(rk.ALPHA).round(0),
        }, index=range(1, 7)), width="stretch")
    with st.sidebar.expander("How to run the notebooks", expanded=False):
        st.markdown(
            "1. `00_dataset_generation`\n2. `01_data_exploration`\n3. `02_data_cleaning`\n"
            "4. `03_forward_kinematics`\n5. `04_inverse_kinematics`\n6. `05_ml_models`\n7. `06_evaluation`"
        )


def render_fk_tab() -> None:
    q = current_q()
    T, frames = rk.forward_kinematics(q)
    pos = T[:3, 3]
    rpy = np.degrees(rk.rotation_to_rpy(T[:3, :3]))
    J = rk.jacobian(q)
    manip = np.sqrt(abs(np.linalg.det(J @ J.T)))

    cols = st.columns(4, gap="medium")
    with cols[0]:
        metric_card("X", f"{pos[0] * 1000:.1f} mm")
    with cols[1]:
        metric_card("Y", f"{pos[1] * 1000:.1f} mm")
    with cols[2]:
        metric_card("Z", f"{pos[2] * 1000:.1f} mm")
    with cols[3]:
        metric_card("Roll / Pitch / Yaw", f"{rpy[0]:.0f}° / {rpy[1]:.0f}° / {rpy[2]:.0f}°")

    left, right = st.columns([1.6, 1.0], gap="large")
    with left:
        fig = go.Figure(arm_traces(q, name="UR5") + [floor_trace()])
        fig.update_layout(**axis_layout())
        st.plotly_chart(fig, width="stretch", config={"displaylogo": False})
    with right:
        section("Homogeneous transform ⁰T₆", "Product of the six D-H matrices.")
        st.dataframe(pd.DataFrame(T, columns=["c1", "c2", "c3", "c4"]).round(4), width="stretch")

        section("Frame origins", "Position of every joint frame (m).")
        st.dataframe(pd.DataFrame(
            [F[:3, 3] for F in frames], columns=["x", "y", "z"],
            index=["0 Base"] + [f"{i} {n}" for i, n in enumerate(rk.JOINT_LABELS[1:], 1)] + ["6 Flange"],
        ).round(4), width="stretch")

        section("Singularity check")
        if manip < 0.005:
            st.error(f"Manipulability = {manip:.5f} — very close to a singularity!")
        elif manip < 0.02:
            st.warning(f"Manipulability = {manip:.5f} — near a singular configuration.")
        else:
            st.success(f"Manipulability = {manip:.5f} — well-conditioned.")
        if abs(np.sin(q[4])) < 0.05:
            st.info("q5 ≈ 0° / 180° → wrist singularity (q4 and q6 axes align).")

    with st.expander("Geometric Jacobian J(q) (6×6)"):
        st.dataframe(pd.DataFrame(J, index=["vx", "vy", "vz", "wx", "wy", "wz"],
                                  columns=[f"q{i}" for i in range(1, 7)]).round(4), width="stretch")


def render_ik_tab() -> None:
    section("Inverse Kinematics", "Give a target end-effector pose, get the joint angles.")
    c = st.columns(6)
    c[0].number_input("x (m)", step=0.01, format="%.4f", key="ik_x")
    c[1].number_input("y (m)", step=0.01, format="%.4f", key="ik_y")
    c[2].number_input("z (m)", step=0.01, format="%.4f", key="ik_z")
    c[3].number_input("roll (deg)", step=1.0, format="%.2f", key="ik_roll")
    c[4].number_input("pitch (deg)", step=1.0, format="%.2f", key="ik_pitch")
    c[5].number_input("yaw (deg)", step=1.0, format="%.2f", key="ik_yaw")

    method = st.radio(
        "Method",
        ["Analytical (Geometric / Algebraic)", "Jacobian DLS – full pose", "Jacobian DLS – position only"],
        horizontal=True,
    )

    target_pos = np.array([st.session_state.ik_x, st.session_state.ik_y, st.session_state.ik_z])
    target_R = rk.rpy_to_rotation(*np.radians([st.session_state.ik_roll, st.session_state.ik_pitch, st.session_state.ik_yaw]))
    T_target = np.eye(4)
    T_target[:3, :3] = target_R
    T_target[:3, 3] = target_pos

    if method.startswith("Analytical"):
        sols = rk.ik_analytic(T_target)
        if len(sols) == 0:
            st.error("No solution: the target pose is outside the reachable workspace.")
            return
        errs = [np.linalg.norm(rk.forward_kinematics(s)[0][:3, 3] - target_pos) * 1000 for s in sols]
        q_cur = current_q()
        dist = np.abs(rk.wrap_angle(sols - q_cur)).sum(axis=1)
        best = int(np.argmin(dist))

        table = pd.DataFrame(np.degrees(sols), columns=[f"q{i}" for i in range(1, 7)]).round(2)
        table.insert(0, "Solution", [f"#{i + 1}" + ("  ★ closest" if i == best else "") for i in range(len(sols))])
        table["pos error (mm)"] = np.round(errs, 6)

        left, right = st.columns([1.5, 1.0], gap="large")
        with right:
            m1, m2 = st.columns(2)
            with m1:
                metric_card("Solutions found", str(len(sols)), "max 8 for UR5")
            with m2:
                metric_card("Max position error", f"{max(errs):.1e} mm", "closed form = exact")
            st.dataframe(table, width="stretch", hide_index=True)
            choice = st.selectbox("Show solution", ["All solutions"] + [f"#{i + 1}" for i in range(len(sols))], index=best + 1)
            if choice != "All solutions":
                k = int(choice[1:]) - 1
                st.button("⬅️ Send this solution to the joint sliders", on_click=send_solution_to_fk, args=(sols[k],))
        with left:
            palette = ["#22d3ee", "#a78bfa", "#34d399", "#f87171", "#fbbf24", "#60a5fa", "#f472b6", "#94a3b8"]
            traces = [floor_trace()]
            for i, s in enumerate(sols):
                if choice == "All solutions" or choice == f"#{i + 1}":
                    traces += arm_traces(s, color=palette[i % 8], name=f"#{i + 1}",
                                         show_frames=(choice != "All solutions"), width=8)
            traces.append(go.Scatter3d(x=[target_pos[0]], y=[target_pos[1]], z=[target_pos[2]], mode="markers",
                                       marker=dict(size=10, color="white", symbol="x"), name="Target"))
            fig = go.Figure(traces)
            fig.update_layout(**axis_layout())
            st.plotly_chart(fig, width="stretch", config={"displaylogo": False})
    else:
        full_pose = "full pose" in method
        c1, c2, c3 = st.columns(3)
        damping = c1.slider("Damping λ", 0.001, 0.5, 0.05, step=0.001, format="%.3f")
        max_iter = c2.slider("Max iterations", 10, 1000, 300, step=10)
        start = c3.selectbox("Initial guess", ["Current slider pose", "Home (zeros)"])
        q0 = current_q() if start.startswith("Current") else np.zeros(6)

        q_sol, pos_err, iters, ok = rk.ik_jacobian(target_pos, q0, target_R=target_R if full_pose else None,
                                                   max_iter=max_iter, damping=damping)
        T_sol, _ = rk.forward_kinematics(q_sol)
        R_err = np.degrees(np.arccos(np.clip((np.trace(T_sol[:3, :3].T @ target_R) - 1) / 2, -1, 1)))

        left, right = st.columns([1.5, 1.0], gap="large")
        with right:
            m1, m2 = st.columns(2)
            with m1:
                metric_card("Converged", "Yes ✅" if ok else "No ❌", f"{iters} iterations")
            with m2:
                metric_card("Position error", f"{pos_err * 1000:.4f} mm", f"orientation error {R_err:.3f}°")
            st.dataframe(pd.DataFrame({
                "Joint": [f"q{i} {n}" for i, n in enumerate(rk.JOINT_LABELS, 1)],
                "Initial (deg)": np.degrees(q0).round(2),
                "Solution (deg)": np.degrees(q_sol).round(2),
            }), width="stretch", hide_index=True)
            st.button("⬅️ Send solution to the joint sliders", on_click=send_solution_to_fk, args=(q_sol,))
            if not full_pose:
                st.caption("Position only = 3 equations / 6 unknowns (redundant), so the orientation is free.")
        with left:
            traces = [floor_trace()]
            traces += arm_traces(q0, color="#64748b", name="Initial", show_frames=False, opacity=0.45, width=6)
            traces += arm_traces(q_sol, color="#22d3ee", name="IK solution")
            traces.append(go.Scatter3d(x=[target_pos[0]], y=[target_pos[1]], z=[target_pos[2]], mode="markers",
                                       marker=dict(size=10, color="white", symbol="x"), name="Target"))
            fig = go.Figure(traces)
            fig.update_layout(**axis_layout())
            st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


def render_ml_tab() -> None:
    section("ML models vs Forward Kinematics",
            "Every model predicts the end-effector position from the joint angles in the sidebar; the DH FK is the reference.")
    if not MODELS_DIR.exists() or not (MODELS_DIR / "scaler.pkl").exists():
        st.warning("Models not found. Run notebook `05_ml_models.ipynb` first.")
        return
    models = load_ml_models()

    q = current_q()
    fk_pos = rk.forward_kinematics(q)[0][:3, 3]
    X = make_features(q)

    preds = {}
    for name in ["Decision Tree", "Random Forest", "XGBoost"]:
        if name in models:
            preds[name] = np.asarray(models[name].predict(X)).reshape(-1)[:3]
    if "Deep Learning" in models:
        Xs = models["scaler"].transform(X)
        preds["Deep Learning"] = np.asarray(models["Deep Learning"].predict(Xs, verbose=0)).reshape(-1)[:3]

    rows = [[name, *p, np.linalg.norm(p - fk_pos) * 1000] for name, p in preds.items()]
    rows.append(["DH FK (Math)", *fk_pos, 0.0])
    table = pd.DataFrame(rows, columns=["Model", "x (m)", "y (m)", "z (m)", "Error vs FK (mm)"])

    left, right = st.columns([1.3, 1.0], gap="large")
    with left:
        traces = [floor_trace()] + arm_traces(q, name="UR5", show_frames=False)
        for name, p in preds.items():
            traces.append(go.Scatter3d(x=[p[0]], y=[p[1]], z=[p[2]], mode="markers",
                                       marker=dict(size=7, color=MODEL_COLORS[name], symbol="diamond"), name=name))
        fig = go.Figure(traces)
        fig.update_layout(**axis_layout(560))
        st.plotly_chart(fig, width="stretch", config={"displaylogo": False})
    with right:
        st.dataframe(table.round(4), width="stretch", hide_index=True)
        bar = go.Figure(go.Bar(
            x=table["Model"][:-1], y=table["Error vs FK (mm)"][:-1],
            marker_color=[MODEL_COLORS[m] for m in table["Model"][:-1]],
            text=table["Error vs FK (mm)"][:-1].round(1), textposition="outside",
        ))
        bar.update_layout(template="plotly_dark", height=300, paper_bgcolor="rgba(0,0,0,0)",
                          margin=dict(l=10, r=10, t=30, b=10), yaxis_title="Error (mm)",
                          title="Error for this pose")
        st.plotly_chart(bar, width="stretch", config={"displaylogo": False})

    results_path = MODELS_DIR / "ml_results.csv"
    if results_path.exists():
        section("Test-set results (notebook 05)", "Evaluated on 30 unseen trajectories.")
        res = pd.read_csv(results_path)
        st.dataframe(res.round(4), width="stretch", hide_index=True)


def render_trajectory_tab(df: pd.DataFrame | None) -> None:
    section("Trajectory player", "Replay a recorded trajectory: measured path vs FK path, with the arm animated.")
    if df is None:
        st.warning("Dataset not found. Run notebooks 00 and 02 first.")
        return
    c1, c2 = st.columns([1, 3])
    traj_id = c1.selectbox("Trajectory", sorted(df["trajectory_id"].unique()), index=5)
    traj = df[df["trajectory_id"] == traj_id].reset_index(drop=True)
    Q = traj[JOINT_COLS].values
    fk_path = np.array([rk.forward_kinematics(q)[0][:3, 3] for q in Q])
    err = np.linalg.norm(fk_path - traj[EE_COLS].values, axis=1) * 1000
    with c1:
        metric_card("Samples", str(len(traj)), f"{traj['time(s)'].iloc[-1]:.1f} s")
        metric_card("FK mean error", f"{err.mean():.2f} mm", f"max {err.max():.2f} mm")

    step = 3
    idxs = list(range(0, len(traj), step))

    def arm_xyz(q):
        _, frames = rk.forward_kinematics(q)
        p = np.array([F[:3, 3] for F in frames])
        return p[:, 0], p[:, 1], p[:, 2]

    x0, y0, z0 = arm_xyz(Q[0])
    base = [
        floor_trace(),
        go.Scatter3d(x=traj["x(m)"], y=traj["y(m)"], z=traj["z(m)"], mode="markers",
                     marker=dict(size=2, color="#94a3b8"), name="Measured"),
        go.Scatter3d(x=fk_path[:, 0], y=fk_path[:, 1], z=fk_path[:, 2], mode="lines",
                     line=dict(color="#f43f5e", width=4), name="FK (DH)"),
        go.Scatter3d(x=x0, y=y0, z=z0, mode="lines+markers", line=dict(color="#22d3ee", width=10),
                     marker=dict(size=5, color="#e2e8f0"), name="UR5"),
    ]
    frames = []
    for i in idxs:
        x, y, z = arm_xyz(Q[i])
        frames.append(go.Frame(data=[go.Scatter3d(x=x, y=y, z=z)], traces=[3], name=str(i)))

    fig = go.Figure(data=base, frames=frames)
    layout = axis_layout(640)
    layout["updatemenus"] = [dict(
        type="buttons", showactive=False, x=0.0, y=1.06, xanchor="left",
        buttons=[
            dict(label="▶ Play", method="animate",
                 args=[None, dict(frame=dict(duration=60, redraw=True), fromcurrent=True, transition=dict(duration=0))]),
            dict(label="⏸ Pause", method="animate",
                 args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")]),
        ],
    )]
    layout["sliders"] = [dict(
        active=0, x=0.1, len=0.9, y=0.02,
        currentvalue=dict(prefix="t = ", suffix=" s"),
        steps=[dict(method="animate", label=f"{traj['time(s)'].iloc[i]:.1f}",
                    args=[[str(i)], dict(mode="immediate", frame=dict(duration=0, redraw=True))]) for i in idxs],
    )]
    fig.update_layout(**layout)
    with c2:
        st.plotly_chart(fig, width="stretch", config={"displaylogo": False})

    jfig = go.Figure()
    for k, col in enumerate(JOINT_COLS):
        jfig.add_trace(go.Scatter(x=traj["time(s)"], y=np.degrees(traj[col]), mode="lines", name=f"q{k + 1}"))
    jfig.update_layout(template="plotly_dark", height=300, paper_bgcolor="rgba(0,0,0,0)",
                       margin=dict(l=10, r=10, t=30, b=10), xaxis_title="Time (s)", yaxis_title="deg",
                       title="Joint angles")
    st.plotly_chart(jfig, width="stretch", config={"displaylogo": False})


def render_workspace_tab(df: pd.DataFrame | None) -> None:
    section("Robot workspace", "Forward kinematics of random joint configurations = reachable workspace.")
    c1, c2, c3 = st.columns(3)
    n = c1.slider("Random configurations", 1000, 30000, 8000, step=1000)
    show_data = c2.checkbox("Overlay dataset end-effector positions", value=True)
    seed = c3.number_input("Random seed", value=0, step=1)

    rng = np.random.default_rng(int(seed))
    Q = rng.uniform(-np.pi, np.pi, size=(n, 6))
    P = np.array([rk.forward_kinematics(q)[0][:3, 3] for q in Q])

    traces = [go.Scatter3d(x=P[:, 0], y=P[:, 1], z=P[:, 2], mode="markers",
                           marker=dict(size=1.6, color=P[:, 2], colorscale="Viridis", opacity=0.45),
                           name="Workspace")]
    if show_data and df is not None:
        s = df.sample(min(4000, len(df)), random_state=0)
        traces.append(go.Scatter3d(x=s["x(m)"], y=s["y(m)"], z=s["z(m)"], mode="markers",
                                   marker=dict(size=1.6, color="#fb923c"), name="Dataset"))
    traces += arm_traces(current_q(), name="Current pose", show_frames=False)
    fig = go.Figure(traces)
    fig.update_layout(**axis_layout(650))
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})

    reach = np.linalg.norm(P - np.array([0, 0, rk.D[0]]), axis=1)
    m = st.columns(3)
    with m[0]:
        metric_card("Max reach", f"{reach.max():.3f} m", "from shoulder")
    with m[1]:
        metric_card("Z range", f"{P[:, 2].min():.2f} → {P[:, 2].max():.2f} m")
    with m[2]:
        metric_card("Radial range", f"{np.hypot(P[:, 0], P[:, 1]).min():.2f} → {np.hypot(P[:, 0], P[:, 1]).max():.2f} m")


def render_results_tab() -> None:
    section("Project results", "Summary tables and figures saved by the notebooks.")
    summary_path = PROJECT_ROOT / "data" / "final_summary.csv"
    ik_path = PROJECT_ROOT / "data" / "ik_results.csv"
    if summary_path.exists():
        st.markdown("**Final summary (notebook 06)**")
        st.dataframe(pd.read_csv(summary_path).round(4), width="stretch", hide_index=True)
    if ik_path.exists():
        st.markdown("**Inverse kinematics (notebook 04)**")
        st.dataframe(pd.read_csv(ik_path).round(4), width="stretch", hide_index=True)

    if FIGURES_DIR.exists():
        figs = sorted(FIGURES_DIR.glob("*.png"))
        if figs:
            choice = st.selectbox("Figure", [f.name for f in figs])
            st.image(str(FIGURES_DIR / choice), width="stretch")


def main() -> None:
    inject_custom_css()
    init_state()
    df = load_dataset()
    render_sidebar()
    render_hero(df)
    st.write("")

    tabs = st.tabs(["🦾 Forward Kinematics", "🎯 Inverse Kinematics", "🤖 ML Prediction",
                    "📈 Trajectory Player", "🌐 Workspace", "📊 Results"])
    with tabs[0]:
        render_fk_tab()
    with tabs[1]:
        render_ik_tab()
    with tabs[2]:
        render_ml_tab()
    with tabs[3]:
        render_trajectory_tab(df)
    with tabs[4]:
        render_workspace_tab(df)
    with tabs[5]:
        render_results_tab()


if __name__ == "__main__":
    main()
