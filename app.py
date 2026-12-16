"""
DiamondPrice AI — Aplikasi Web Machine Learning Regresi Multi-Model
Tugas Besar Ilmu Data Lanjut

Menjalankan secara lokal:
    streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ==============================================================================
# KONFIGURASI HALAMAN & PATH
# ==============================================================================
st.set_page_config(
    page_title="DiamondPrice AI — Prediksi Harga Berlian",
    page_icon="💎",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"

PRESETS: dict[str, dict[str, Any]] = {
    "ekonomis": {
        "label": "✨ Berlian Ekonomis (0.30 ct)",
        "carat": 0.30,
        "cut": "Ideal",
        "color": "E",
        "clarity": "SI1",
        "depth": 61.5,
        "table": 56.0,
        "x": 4.30,
        "y": 4.33,
        "z": 2.65,
    },
    "menengah": {
        "label": "💎 Berlian Menengah (1.01 ct)",
        "carat": 1.01,
        "cut": "Premium",
        "color": "G",
        "clarity": "VS2",
        "depth": 62.0,
        "table": 58.0,
        "x": 6.45,
        "y": 6.40,
        "z": 3.98,
    },
    "mewah": {
        "label": "👑 Berlian Mewah (2.00 ct)",
        "carat": 2.00,
        "cut": "Ideal",
        "color": "D",
        "clarity": "VVS1",
        "depth": 61.6,
        "table": 57.0,
        "x": 8.08,
        "y": 8.12,
        "z": 4.99,
    },
}

DEFAULT_COLORS = ["#38BDF8", "#34D399", "#A78BFA", "#F59E0B", "#F43F5E", "#22D3EE", "#FB923C"]


# ==============================================================================
# CUSTOM CSS MODERN (LUXURY DARK DASHBOARD)
# ==============================================================================
def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', sans-serif;
        }

        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
            max-width: 1260px;
        }

        footer {visibility: hidden;}

        /* Hero Banner */
        .hero-box {
            background: radial-gradient(circle at 12% 20%, rgba(56, 189, 248, 0.22), transparent 45%),
                        radial-gradient(circle at 88% 80%, rgba(167, 139, 250, 0.18), transparent 48%),
                        linear-gradient(135deg, #0F172A 0%, #131C31 60%, #0E1A2F 100%);
            border: 1px solid rgba(56, 189, 248, 0.24);
            border-radius: 18px;
            padding: 1.6rem 2rem;
            margin-bottom: 1.4rem;
            box-shadow: 0 12px 32px rgba(2, 6, 23, 0.45);
        }
        .hero-badge {
            display: inline-block;
            background: rgba(56, 189, 248, 0.14);
            color: #7DD3FC;
            border: 1px solid rgba(56, 189, 248, 0.35);
            border-radius: 999px;
            padding: 0.22rem 0.78rem;
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            margin-bottom: 0.6rem;
        }
        .hero-title {
            font-size: 2rem;
            font-weight: 800;
            color: #F8FAFC;
            margin: 0;
            line-height: 1.2;
        }
        .hero-subtitle {
            color: #94A3B8;
            font-size: 0.96rem;
            margin-top: 0.45rem;
            margin-bottom: 0;
        }

        /* Ensemble Summary Banner */
        .ensemble-hero {
            background: linear-gradient(135deg, rgba(14, 165, 233, 0.16) 0%, rgba(52, 211, 153, 0.12) 100%);
            border: 1px solid rgba(56, 189, 248, 0.35);
            border-radius: 16px;
            padding: 1.4rem 1.8rem;
            margin-top: 0.6rem;
            margin-bottom: 1.2rem;
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 1rem;
        }
        .ensemble-label {
            font-size: 0.82rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #7DD3FC;
            font-weight: 700;
        }
        .ensemble-usd {
            font-size: 2.35rem;
            font-weight: 800;
            color: #F8FAFC;
            line-height: 1.15;
            margin-top: 0.15rem;
        }
        .ensemble-idr {
            font-size: 1.02rem;
            color: #6EE7B7;
            font-weight: 600;
            margin-top: 0.2rem;
        }
        .ensemble-meta {
            text-align: right;
            color: #CBD5E1;
            font-size: 0.88rem;
            line-height: 1.65;
        }

        /* Model Prediction Cards */
        .model-card {
            background: #131C31;
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 14px;
            padding: 1.15rem 1.2rem;
            height: 100%;
            box-shadow: 0 6px 18px rgba(2, 6, 23, 0.28);
            transition: transform 0.15s ease, border-color 0.15s ease;
        }
        .model-card:hover {
            transform: translateY(-2px);
            border-color: rgba(56, 189, 248, 0.45);
        }
        .model-card-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 0.4rem;
            margin-bottom: 0.35rem;
        }
        .model-name {
            font-size: 1rem;
            font-weight: 700;
            color: #F8FAFC;
        }
        .best-pill {
            background: rgba(52, 211, 153, 0.16);
            color: #6EE7B7;
            border: 1px solid rgba(52, 211, 153, 0.42);
            border-radius: 999px;
            padding: 0.12rem 0.55rem;
            font-size: 0.68rem;
            font-weight: 700;
            white-space: nowrap;
        }
        .model-author {
            font-size: 0.78rem;
            color: #94A3B8;
            margin-bottom: 0.75rem;
        }
        .model-price-usd {
            font-size: 1.65rem;
            font-weight: 800;
            color: #F8FAFC;
            line-height: 1.2;
        }
        .model-price-idr {
            font-size: 0.85rem;
            color: #7DD3FC;
            font-weight: 600;
            margin-top: 0.15rem;
            margin-bottom: 0.7rem;
        }
        .model-stats {
            font-size: 0.76rem;
            color: #94A3B8;
            border-top: 1px solid rgba(148, 163, 184, 0.14);
            padding-top: 0.55rem;
            display: flex;
            justify-content: space-between;
        }

        /* KPI Cards */
        .kpi-card {
            background: #131C31;
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 14px;
            padding: 1rem 1.2rem;
        }
        .kpi-label {
            font-size: 0.76rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #94A3B8;
            font-weight: 700;
        }
        .kpi-value {
            font-size: 1.45rem;
            font-weight: 800;
            color: #F8FAFC;
            margin-top: 0.2rem;
        }
        .kpi-sub {
            font-size: 0.78rem;
            color: #38BDF8;
            margin-top: 0.15rem;
        }

        /* Section Card Wrapper */
        .section-title {
            font-size: 1.05rem;
            font-weight: 700;
            color: #E2E8F0;
            margin-bottom: 0.5rem;
        }

        /* Primary Button Glow */
        div.stButton > button[kind="primary"] {
            background: linear-gradient(90deg, #0284C7 0%, #0EA5E9 50%, #38BDF8 100%);
            color: #082F49;
            font-weight: 800;
            border: none;
            border-radius: 10px;
            padding: 0.65rem 1.4rem;
            box-shadow: 0 6px 20px rgba(14, 165, 233, 0.32);
        }
        div.stButton > button[kind="primary"]:hover {
            box-shadow: 0 8px 26px rgba(56, 189, 248, 0.48);
        }

        /* Tabs styling */
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.5rem;
            border-bottom: 1px solid rgba(148, 163, 184, 0.16);
            padding-bottom: 0.25rem;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 10px 10px 0 0;
            padding: 0.55rem 1.1rem;
            font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ==============================================================================
# UTILITAS LOAD METADATA & MODEL (PLUG-AND-PLAY)
# ==============================================================================
@st.cache_data(show_spinner=False)
def load_metadata(mtime: float) -> dict[str, Any]:
    _ = mtime
    with METADATA_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource(show_spinner="Memuat model Machine Learning...")
def load_models(model_entries: tuple[tuple[str, str], ...]) -> dict[str, Any]:
    loaded: dict[str, Any] = {}
    for model_id, filename in model_entries:
        path = MODELS_DIR / filename
        if path.exists():
            loaded[model_id] = joblib.load(path)
    return loaded


def format_usd(value: float) -> str:
    return f"${value:,.2f}"


def format_idr(usd_value: float, rate: float) -> str:
    idr = usd_value * rate
    return f"Rp {idr:,.0f}".replace(",", ".")


def init_input_state(default_preset_key: str = "menengah") -> None:
    preset = PRESETS[default_preset_key]
    defaults = {
        "inp_carat": preset["carat"],
        "inp_cut": preset["cut"],
        "inp_color": preset["color"],
        "inp_clarity": preset["clarity"],
        "inp_depth": preset["depth"],
        "inp_table": preset["table"],
        "inp_x": preset["x"],
        "inp_y": preset["y"],
        "inp_z": preset["z"],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def apply_preset(preset_key: str) -> None:
    preset = PRESETS[preset_key]
    st.session_state["inp_carat"] = float(preset["carat"])
    st.session_state["inp_cut"] = str(preset["cut"])
    st.session_state["inp_color"] = str(preset["color"])
    st.session_state["inp_clarity"] = str(preset["clarity"])
    st.session_state["inp_depth"] = float(preset["depth"])
    st.session_state["inp_table"] = float(preset["table"])
    st.session_state["inp_x"] = float(preset["x"])
    st.session_state["inp_y"] = float(preset["y"])
    st.session_state["inp_z"] = float(preset["z"])


# ==============================================================================
# TAMPILAN PANDUAN JIKA ARTIFACTS BELUM DI-GENERATE
# ==============================================================================
def render_missing_artifacts_guide() -> None:
    st.warning("File model belum ditemukan di folder `artifacts/`.")
    st.markdown(
        """
        ### Langkah Cepat Generate Model (Cukup 1 Kali, ±2 Menit)

        Karena aplikasi web membaca file `.joblib` dan `metadata.json` dari folder `artifacts/`, jalankan salah satu cara berikut:

        **Opsi A — Paling Mudah lewat Google Colab (Tanpa Install Python di Laptop):**
        1. Upload file `notebooks/colab_train_and_export.ipynb` ke [Google Colab](https://colab.research.google.com/).
        2. Klik **`Runtime` → `Run all`**.
        3. File **`artifacts.zip`** akan otomatis terunduh.
        4. Ekstrak folder `artifacts/` ke folder utama proyek ini (sejajar dengan `app.py`), lalu refresh halaman ini!

        **Opsi B — Jalankan Lokal (Jika Python Terpasang):**
        ```bash
        pip install -r requirements.txt
        python src/train_and_export.py
        streamlit run app.py
        ```
        """
    )


# ==============================================================================
# RENDER SIDEBAR
# ==============================================================================
def render_sidebar(metadata: dict[str, Any], active_models: list[dict[str, Any]]) -> tuple[float, bool]:
    with st.sidebar:
        st.markdown("## 💎 DiamondPrice AI")
        st.caption("Kalkulator Estimasi Harga Berlian Berbasis AI")
        st.divider()

        st.markdown("### 💱 Pengaturan Mata Uang")
        usd_to_idr = float(
            st.number_input(
                "Kurs 1 USD ke IDR (Rp)",
                min_value=10000,
                max_value=25000,
                value=16000,
                step=100,
                help="Digunakan untuk menampilkan perkiraan harga berlian dalam Rupiah.",
            )
        )

        st.divider()
        st.markdown("### ℹ️ Tentang Aplikasi")
        best_acc = active_models[0]["metrics"]["r2"] * 100.0
        st.markdown(
            f"""
            Estimasi harga dihitung secara otomatis berdasarkan standar **4C GIA** (*Carat, Cut, Color, Clarity*)
            dan dimensi fisik berlian menggunakan **{len(active_models)} mesin AI** dengan tingkat akurasi hingga **{best_acc:.1f}%**.
            """
        )

        st.divider()
        eval_mode = st.toggle(
            "🔧 Mode Evaluasi (Presentasi)",
            value=False,
            help="Aktifkan khusus untuk sesi presentasi / audit teknis (menampilkan metrik R², RMSE, HPO, nama tim, & seleksi fitur).",
        )

        if eval_mode:
            st.divider()
            st.markdown(f"### 👥 Tim & Model Aktif ({len(active_models)})")
            for idx, m in enumerate(active_models):
                accent = m.get("color", DEFAULT_COLORS[idx % len(DEFAULT_COLORS)])
                r2 = m["metrics"]["r2"]
                member_html = (
                    f'<div style="border-left: 3px solid {accent}; padding: 0.3rem 0.65rem; '
                    f'margin-bottom: 0.45rem; background: rgba(148,163,184,0.06); border-radius: 0 8px 8px 0;">'
                    f'<div style="font-weight: 700; font-size: 0.88rem; color: #F1F5F9;">'
                    f'{m["name"]} <span style="color:{accent}; font-weight:600;">(R² {r2:.4f})</span>'
                    f'</div>'
                    f'<div style="font-size: 0.76rem; color: #94A3B8;">{m["author"]}</div>'
                    f'</div>'
                )
                st.markdown(member_html, unsafe_allow_html=True)

            ds = metadata.get("dataset", {})
            st.divider()
            st.markdown("### 📦 Info Pipeline Seragam")
            st.markdown(
                f"""
                - **Dataset**: {ds.get('name', 'Diamonds')}
                - **Data Bersih**: `{ds.get('clean_rows', 53775):,}` baris
                - **Train / Test**: `{ds.get('train_rows', 43020):,}` / `{ds.get('test_rows', 10755):,}` (`80:20`)
                - **Preprocessing**: `OrdinalEncoder (GIA)` + `StandardScaler`
                - **Seleksi Fitur**: `f_regression`
                """
            )

    return usd_to_idr, eval_mode


# ==============================================================================
# TAB 1: PREDIKSI HARGA BERLIAN
# ==============================================================================
def render_prediction_tab(
    metadata: dict[str, Any],
    active_models: list[dict[str, Any]],
    loaded_models: dict[str, Any],
    usd_to_idr: float,
    eval_mode: bool = False,
) -> None:
    schema = metadata["feature_schema"]
    cat_opts = schema["categorical"]
    feature_order = schema["feature_order"]
    best_model_id = active_models[0]["id"]

    # Baris Preset 1-Klik
    preset_heading = (
        "⚡ Contoh Cepat (1-Klik untuk Demo Presentasi)" if eval_mode else "⚡ Coba Contoh Cepat"
    )
    st.markdown(f'<div class="section-title">{preset_heading}</div>', unsafe_allow_html=True)
    p_cols = st.columns(len(PRESETS))
    for col, (key, preset) in zip(p_cols, PRESETS.items()):
        with col:
            st.button(
                preset["label"],
                key=f"btn_preset_{key}",
                on_click=apply_preset,
                args=(key,),
                use_container_width=True,
            )

    st.markdown("")

    # Mode Prediksi
    mode_col1, mode_col2 = st.columns([1.2, 1.3])
    with mode_col1:
        pred_mode = st.radio(
            "Mode Estimasi",
            options=["Bandingkan Semua Model Sekaligus", "Pilih 1 Model Spesifik"],
            horizontal=True,
        )
    selected_model_rec = active_models[0]
    with mode_col2:
        if pred_mode == "Pilih 1 Model Spesifik":
            if eval_mode:
                model_labels = {
                    f"{m['name']} — {m['author']} (R²: {m['metrics']['r2']:.4f})": m
                    for m in active_models
                }
            else:
                model_labels = {
                    f"{m['name']} (Akurasi ~{m['metrics']['r2'] * 100:.1f}%)": m
                    for m in active_models
                }
            chosen_label = st.selectbox("Pilih Mesin Estimasi AI", options=list(model_labels.keys()))
            selected_model_rec = model_labels[chosen_label]
        else:
            st.info(
                f"Seluruh **{len(active_models)} model AI** akan menghitung estimasi harga secara bersamaan agar hasil lebih akurat.",
                icon="🤖",
            )

    st.divider()

    # Form Input 2 Kolom
    left, right = st.columns(2, gap="large")

    with left:
        st.markdown('<div class="section-title">💎 Spesifikasi Kualitas 4C (Utama)</div>', unsafe_allow_html=True)
        carat = st.number_input(
            "Carat (Berat Berlian)",
            min_value=0.10,
            max_value=5.50,
            step=0.05,
            format="%.2f",
            key="inp_carat",
            help="Berat berlian dalam satuan karat (1 carat = 0.2 gram). Fitur paling berpengaruh terhadap harga.",
        )
        cut = st.selectbox(
            "Cut (Kualitas Potongan)",
            options=cat_opts["cut"],
            key="inp_cut",
            help="Urutan terendah ke tertinggi: Fair → Good → Very Good → Premium → Ideal.",
        )
        color = st.selectbox(
            "Color (Tingkat Warna GIA)",
            options=cat_opts["color"],
            key="inp_color",
            help="Urutan terendah ke tertinggi (paling jernih): J → I → H → G → F → E → D.",
        )
        clarity = st.selectbox(
            "Clarity (Kejernihan)",
            options=cat_opts["clarity"],
            key="inp_clarity",
            help="Urutan terendah ke tertinggi: I1 → SI2 → SI1 → VS2 → VS1 → VVS2 → VVS1 → IF.",
        )

    with right:
        st.markdown('<div class="section-title">📐 Proporsi & Dimensi Fisik (mm)</div>', unsafe_allow_html=True)
        r1c1, r1c2 = st.columns(2)
        with r1c1:
            depth = st.number_input(
                "Depth (%)",
                min_value=40.0,
                max_value=80.0,
                step=0.1,
                format="%.1f",
                key="inp_depth",
                help="Persentase kedalaman total berlian: 2 * z / (x + y).",
            )
        with r1c2:
            table = st.number_input(
                "Table (%)",
                min_value=40.0,
                max_value=95.0,
                step=0.5,
                format="%.1f",
                key="inp_table",
                help="Lebar permukaan atas berlian relatif terhadap titik terlebar.",
            )

        r2c1, r2c2, r2c3 = st.columns(3)
        with r2c1:
            x_val = st.number_input(
                "Panjang x (mm)",
                min_value=0.10,
                max_value=12.00,
                step=0.05,
                format="%.2f",
                key="inp_x",
            )
        with r2c2:
            y_val = st.number_input(
                "Lebar y (mm)",
                min_value=0.10,
                max_value=12.00,
                step=0.05,
                format="%.2f",
                key="inp_y",
            )
        with r2c3:
            z_val = st.number_input(
                "Kedalaman z (mm)",
                min_value=0.10,
                max_value=10.00,
                step=0.05,
                format="%.2f",
                key="inp_z",
            )

        with st.expander("ℹ️ Panduan Singkat Skala GIA (Cut, Color, Clarity)"):
            st.markdown(
                """
                - **Cut**: `Fair` (terendah) → `Good` → `Very Good` → `Premium` → `Ideal` (terbaik)
                - **Color**: `J` (sedikit kekuningan) → `I` → `H` → `G` → `F` → `E` → `D` (paling bening/colorless)
                - **Clarity**: `I1` (terdapat inklusi) → `SI2` → `SI1` → `VS2` → `VS1` → `VVS2` → `VVS1` → `IF` (Internally Flawless)
                """
            )

    input_df = pd.DataFrame(
        [
            {
                "carat": float(carat),
                "cut": str(cut),
                "color": str(color),
                "clarity": str(clarity),
                "depth": float(depth),
                "table": float(table),
                "x": float(x_val),
                "y": float(y_val),
                "z": float(z_val),
            }
        ],
        columns=feature_order,
    )

    st.markdown("")
    predict_clicked = st.button(
        "🔮 Prediksi Harga Berlian Sekarang",
        type="primary",
        use_container_width=True,
    )

    current_specs = {
        "carat": float(carat),
        "cut": str(cut),
        "color": str(color),
        "clarity": str(clarity),
        "depth": float(depth),
        "table": float(table),
        "x": float(x_val),
        "y": float(y_val),
        "z": float(z_val),
    }

    if predict_clicked:
        if pred_mode == "Bandingkan Semua Model Sekaligus":
            results = []
            for idx, m in enumerate(active_models):
                pipe = loaded_models[m["id"]]
                raw_pred = float(pipe.predict(input_df)[0])
                pred_usd = max(0.0, raw_pred)
                results.append(
                    {
                        "id": m["id"],
                        "name": m["name"],
                        "author": m["author"],
                        "color": m.get("color", DEFAULT_COLORS[idx % len(DEFAULT_COLORS)]),
                        "pred_usd": pred_usd,
                        "r2": m["metrics"]["r2"],
                        "rmse": m["metrics"]["rmse"],
                        "mae": m["metrics"]["mae"],
                    }
                )
            st.session_state["last_prediction"] = {
                "mode": "all",
                "specs": current_specs,
                "results": results,
            }
        else:
            pipe = loaded_models[selected_model_rec["id"]]
            pred_usd = max(0.0, float(pipe.predict(input_df)[0]))
            st.session_state["last_prediction"] = {
                "mode": "single",
                "specs": current_specs,
                "model": selected_model_rec,
                "pred_usd": pred_usd,
            }

    last_pred = st.session_state.get("last_prediction")
    if not last_pred:
        st.markdown(
            '<div style="background: rgba(19, 28, 49, 0.7); border: 1px dashed rgba(56, 189, 248, 0.35); '
            'border-radius: 14px; padding: 1.5rem; text-align: center; color: #94A3B8; margin-top: 0.75rem;">'
            '✨ Isi spesifikasi berlian di atas (atau klik salah satu <b>Contoh Cepat</b>), lalu tekan tombol '
            '<b style="color:#38BDF8;">Prediksi Harga Berlian Sekarang</b> untuk menampilkan estimasi harga.'
            '</div>',
            unsafe_allow_html=True,
        )
        return

    # Pengingat halus jika user mengubah input atau mode setelah prediksi terakhir
    expected_mode = "all" if pred_mode == "Bandingkan Semua Model Sekaligus" else "single"
    inputs_changed = (
        last_pred["specs"] != current_specs
        or last_pred["mode"] != expected_mode
        or (expected_mode == "single" and last_pred.get("model", {}).get("id") != selected_model_rec["id"])
    )
    if inputs_changed:
        st.info(
            "Input atau pilihan model telah berubah. Klik **🔮 Prediksi Harga Berlian Sekarang** untuk memperbarui hasil prediksi.",
            icon="🔄",
        )

    sp = last_pred["specs"]

    # Tampilkan Hasil Prediksi
    if last_pred["mode"] == "all":
        results = last_pred["results"]
        preds_arr = np.array([r["pred_usd"] for r in results])
        avg_usd = float(np.mean(preds_arr))
        min_usd = float(np.min(preds_arr))
        max_usd = float(np.max(preds_arr))
        std_usd = float(np.std(preds_arr))

        # Hero Ensemble Summary
        ensemble_html = (
            f'<div class="ensemble-hero">'
            f'<div>'
            f'<div class="ensemble-label">Estimasi Rata-Rata ({len(results)} Model Regresi)</div>'
            f'<div class="ensemble-usd">{format_usd(avg_usd)}</div>'
            f'<div class="ensemble-idr">≈ {format_idr(avg_usd, usd_to_idr)}</div>'
            f'</div>'
            f'<div class="ensemble-meta">'
            f'<div><b>Rentang Prediksi:</b> {format_usd(min_usd)} — {format_usd(max_usd)}</div>'
            f'<div><b>Simpangan Antar Model (Std):</b> ±{format_usd(std_usd)}</div>'
            f'<div><b>Spesifikasi:</b> {sp["carat"]:.2f} ct · {sp["cut"]} · Color {sp["color"]} · {sp["clarity"]}</div>'
            f'</div>'
            f'</div>'
        )
        st.markdown(ensemble_html, unsafe_allow_html=True)

        # Grid Kartu Prediksi Dinamis (otomatis rapi untuk 4, 5, 6+ model)
        cols_per_row = min(len(results), 4)
        for row_start in range(0, len(results), cols_per_row):
            chunk = results[row_start : row_start + cols_per_row]
            row_cols = st.columns(len(chunk))
            for col, item in zip(row_cols, chunk):
                if eval_mode:
                    badge_html = '<span class="best-pill">🏆 Best R²</span>' if item["id"] == best_model_id else ""
                    author_html = f'<div class="model-author">{item["author"]}</div>'
                    stats_html = (
                        f'<div class="model-stats">'
                        f'<span>R²: <b>{item["r2"]:.4f}</b></span>'
                        f'<span>RMSE: <b>${item["rmse"]:,.0f}</b></span>'
                        f'</div>'
                    )
                else:
                    badge_html = '<span class="best-pill">⭐ Paling Akurat</span>' if item["id"] == best_model_id else ""
                    author_html = ""
                    stats_html = (
                        f'<div class="model-stats">'
                        f'<span>Tingkat Akurasi: <b>{item["r2"] * 100:.1f}%</b></span>'
                        f'</div>'
                    )

                card_html = (
                    f'<div class="model-card" style="border-top: 3px solid {item["color"]};">'
                    f'<div class="model-card-header">'
                    f'<span class="model-name">{item["name"]}</span>{badge_html}'
                    f'</div>'
                    f'{author_html}'
                    f'<div class="model-price-usd">{format_usd(item["pred_usd"])}</div>'
                    f'<div class="model-price-idr">≈ {format_idr(item["pred_usd"], usd_to_idr)}</div>'
                    f'{stats_html}'
                    f'</div>'
                )
                with col:
                    st.markdown(card_html, unsafe_allow_html=True)

        st.markdown("")

        # Grafik Bar Perbandingan Prediksi Antar Model (Plotly)
        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                y=[r["name"] for r in results],
                x=[r["pred_usd"] for r in results],
                orientation="h",
                marker=dict(color=[r["color"] for r in results], line=dict(width=0)),
                text=[f"{format_usd(r['pred_usd'])}" for r in results],
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>Prediksi: $%{x:,.2f}<extra></extra>",
            )
        )
        fig.add_vline(
            x=avg_usd,
            line_dash="dash",
            line_color="#E2E8F0",
            annotation_text=f"Rata-rata: {format_usd(avg_usd)}",
            annotation_position="top",
            annotation_font_color="#E2E8F0",
        )
        fig.update_layout(
            title="Perbandingan Estimasi Harga Antar Model AI (USD)",
            xaxis_title="Estimasi Harga (USD)",
            yaxis=dict(autorange="reversed"),
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(19, 28, 49, 0.55)",
            height=max(290, 68 * len(results)),
            margin=dict(l=20, r=90, t=55, b=40),
        )
        st.plotly_chart(fig, use_container_width=True)

    else:
        pred_usd = last_pred["pred_usd"]
        m = last_pred["model"]
        metrics = m["metrics"]
        accent_color = m.get("color", "#38BDF8")

        header_label = (
            f'Prediksi Model {m["name"]} — {m["author"]}'
            if eval_mode
            else f'Estimasi Harga ({m["name"]} · Akurasi ~{metrics["r2"] * 100:.1f}%)'
        )
        extra_meta = f'<div><b>Metode HPO:</b> {m["hpo_method"]}</div>' if eval_mode else ""

        single_html = (
            f'<div class="ensemble-hero" style="border-color: {accent_color};">'
            f'<div>'
            f'<div class="ensemble-label">{header_label}</div>'
            f'<div class="ensemble-usd">{format_usd(pred_usd)}</div>'
            f'<div class="ensemble-idr">≈ {format_idr(pred_usd, usd_to_idr)}</div>'
            f'</div>'
            f'<div class="ensemble-meta">'
            f'{extra_meta}'
            f'<div><b>Spesifikasi:</b> {sp["carat"]:.2f} ct · {sp["cut"]} · Color {sp["color"]} · {sp["clarity"]}</div>'
            f'<div><b>Dimensi:</b> {sp["x"]:.2f} × {sp["y"]:.2f} × {sp["z"]:.2f} mm</div>'
            f'</div>'
            f'</div>'
        )
        st.markdown(single_html, unsafe_allow_html=True)

        if eval_mode:
            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric("R² Score (Test)", f"{metrics['r2']:.4f}")
            mc2.metric("RMSE (Test)", f"${metrics['rmse']:,.2f}")
            mc3.metric("MAE (Test)", f"${metrics['mae']:,.2f}")
            mc4.metric("MAPE (Test)", f"{metrics['mape']:.2f}%")

            with st.expander(f"⚙️ Lihat Best Hyperparameters HPO — {m['name']}"):
                st.json(m["best_params"])


# ==============================================================================
# TAB 2: PERBANDINGAN MODEL & HPO
# ==============================================================================
def render_comparison_tab(active_models: list[dict[str, Any]]) -> None:
    best_r2 = max(active_models, key=lambda m: m["metrics"]["r2"])
    best_rmse = min(active_models, key=lambda m: m["metrics"]["rmse"])
    best_mae = min(active_models, key=lambda m: m["metrics"]["mae"])

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">🏆 Model Terbaik (R²)</div>
                <div class="kpi-value">{best_r2['name']}</div>
                <div class="kpi-sub">R² = {best_r2['metrics']['r2']:.4f}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">📉 RMSE Terendah</div>
                <div class="kpi-value">${best_rmse['metrics']['rmse']:,.2f}</div>
                <div class="kpi-sub">{best_rmse['name']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">🎯 MAE Terendah</div>
                <div class="kpi-value">${best_mae['metrics']['mae']:,.2f}</div>
                <div class="kpi-sub">{best_mae['name']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">🤖 Total Model Aktif</div>
                <div class="kpi-value">{len(active_models)} Model</div>
                <div class="kpi-sub">Evaluasi adil pada 80:20 split</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("")
    st.markdown('<div class="section-title">📋 Tabel Evaluasi Performa (Data Test Identik)</div>', unsafe_allow_html=True)

    table_rows = []
    for m in active_models:
        short_hpo = m["hpo_method"].split("(")[0].strip()
        table_rows.append(
            {
                "Model": m["name"],
                "Anggota": m["author"],
                "R²": m["metrics"]["r2"],
                "RMSE": m["metrics"]["rmse"],
                "MAE": m["metrics"]["mae"],
                "MAPE": m["metrics"]["mape"],
                "HPO": short_hpo,
                "Ukuran": m.get("file_size_mb", 0.0),
            }
        )
    df_comp = pd.DataFrame(table_rows)
    st.dataframe(
        df_comp.style.format(
            {
                "R²": "{:.4f}",
                "RMSE": "${:,.2f}",
                "MAE": "${:,.2f}",
                "MAPE": "{:.2f}%",
                "Ukuran": "{:.2f} MB",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("")
    g1, g2 = st.columns(2, gap="large")

    with g1:
        names = [m["name"] for m in active_models]
        rmses = [m["metrics"]["rmse"] for m in active_models]
        maes = [m["metrics"]["mae"] for m in active_models]

        fig_err = go.Figure()
        fig_err.add_trace(
            go.Bar(name="RMSE (USD)", x=names, y=rmses, marker_color="#38BDF8", text=[f"${v:,.0f}" for v in rmses], textposition="outside")
        )
        fig_err.add_trace(
            go.Bar(name="MAE (USD)", x=names, y=maes, marker_color="#34D399", text=[f"${v:,.0f}" for v in maes], textposition="outside")
        )
        fig_err.update_layout(
            title="Perbandingan Error: RMSE vs MAE (Lebih Rendah = Lebih Baik)",
            barmode="group",
            yaxis_title="Error (USD)",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(19, 28, 49, 0.55)",
            height=410,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_err, use_container_width=True)

    with g2:
        scatter_map = {m["name"]: m for m in active_models if m.get("scatter_sample")}
        if scatter_map:
            chosen_scatter = st.selectbox("Pilih Model untuk Plot Actual vs Predicted", options=list(scatter_map.keys()))
            sm = scatter_map[chosen_scatter]
            actual = np.array(sm["scatter_sample"]["actual"])
            predicted = np.array(sm["scatter_sample"]["predicted"])
            abs_err = np.abs(actual - predicted)
            max_val = float(max(actual.max(), predicted.max()))

            fig_sc = go.Figure()
            fig_sc.add_trace(
                go.Scatter(
                    x=actual,
                    y=predicted,
                    mode="markers",
                    marker=dict(
                        size=6,
                        color=abs_err,
                        colorscale="Viridis",
                        showscale=True,
                        colorbar=dict(title="Abs Error ($)"),
                        opacity=0.8,
                    ),
                    hovertemplate="Actual: $%{x:,.0f}<br>Predicted: $%{y:,.0f}<extra></extra>",
                    name="Sampel Test",
                )
            )
            fig_sc.add_trace(
                go.Scatter(
                    x=[0, max_val],
                    y=[0, max_val],
                    mode="lines",
                    line=dict(color="#F43F5E", dash="dash", width=2),
                    name="Garis Sempurna (y = x)",
                )
            )
            fig_sc.update_layout(
                title=f"Actual vs Predicted — {chosen_scatter} (R² = {sm['metrics']['r2']:.4f})",
                xaxis_title="Harga Sebenarnya (USD)",
                yaxis_title="Harga Prediksi (USD)",
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(19, 28, 49, 0.55)",
                height=360,
                showlegend=False,
            )
            st.plotly_chart(fig_sc, use_container_width=True)

    st.markdown('<div class="section-title">⚙️ Detail Best Hyperparameters Hasil HPO Tiap Anggota</div>', unsafe_allow_html=True)
    for m in active_models:
        with st.expander(f"{m['name']} — {m['author']} ({m['hpo_method']})"):
            st.json(m["best_params"])


# ==============================================================================
# TAB 3: ANALISIS SELEKSI FITUR
# ==============================================================================
def render_feature_selection_tab(metadata: dict[str, Any]) -> None:
    fs = metadata.get("feature_selection")
    if not fs:
        st.info("Data analisis seleksi fitur belum tersedia di metadata.json.")
        return

    st.markdown(
        f"""
        Metode seleksi fitur yang diterapkan adalah **`{fs['method']}`** pada data latih (`X_train`) untuk mencegah *data leakage*.
        Berdasarkan evaluasi bertahap dari `1` hingga `{len(fs['ranking'])}` fitur, performa terbaik diperoleh saat menggunakan
        **{fs['best_k']} fitur terbaik** (`{', '.join(fs['selected_features'])}`).
        """
    )

    c1, c2 = st.columns(2, gap="large")

    # Ranking F-Score
    ranking_df = pd.DataFrame(fs["ranking"])
    with c1:
        fig_f = go.Figure(
            go.Bar(
                y=ranking_df["feature"],
                x=ranking_df["f_score"],
                orientation="h",
                marker=dict(color=ranking_df["f_score"], colorscale="Tealgrn"),
                text=[f"{v:,.1f}" for v in ranking_df["f_score"]],
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>F-Score: %{x:,.2f}<extra></extra>",
            )
        )
        fig_f.update_layout(
            title="Ranking Skor F-Regression Tiap Fitur (Skala Log)",
            xaxis_title="F-Statistic (Log Scale)",
            xaxis_type="log",
            yaxis=dict(autorange="reversed"),
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(19, 28, 49, 0.55)",
            height=420,
            margin=dict(l=20, r=70, t=55, b=40),
        )
        st.plotly_chart(fig_f, use_container_width=True)

    # Kurva k=1..9 vs R2 & RMSE
    curve_df = pd.DataFrame(fs["curve"])
    with c2:
        fig_curve = go.Figure()
        fig_curve.add_trace(
            go.Scatter(
                x=curve_df["k"],
                y=curve_df["r2"],
                mode="lines+markers+text",
                text=[f"{v:.4f}" for v in curve_df["r2"]],
                textposition="top center",
                line=dict(color="#38BDF8", width=3),
                marker=dict(size=9, color="#34D399"),
                name="R² Score",
                hovertemplate="Jumlah Fitur: %{x}<br>R² Score: %{y:.4f}<extra></extra>",
            )
        )
        fig_curve.update_layout(
            title="Kurva Performa R² Terhadap Jumlah Fitur Terpilih (1 s/d 9)",
            xaxis=dict(title="Jumlah Fitur Terpilih (k)", dtick=1),
            yaxis=dict(title="R² Score", range=[max(0.8, float(curve_df["r2"].min()) - 0.03), 1.005]),
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(19, 28, 49, 0.55)",
            height=420,
        )
        st.plotly_chart(fig_curve, use_container_width=True)

    st.markdown('<div class="section-title">📑 Tabel Detail Skor F-Regression & P-Value</div>', unsafe_allow_html=True)
    st.dataframe(
        ranking_df.rename(
            columns={"rank": "Peringkat", "feature": "Nama Fitur", "f_score": "F-Score", "p_value": "P-Value"}
        ).style.format({"F-Score": "{:,.2f}", "P-Value": "{:.2e}"}),
        use_container_width=True,
        hide_index=True,
    )


# ==============================================================================
# MAIN APP
# ==============================================================================
def main() -> None:
    inject_custom_css()
    init_input_state("menengah")

    metadata = load_metadata(METADATA_PATH.stat().st_mtime) if METADATA_PATH.exists() else None

    if metadata is None:
        st.markdown(
            '<div class="hero-box">'
            '<div class="hero-badge">DiamondPrice AI · Setup Mode</div>'
            '<h1 class="hero-title">💎 DiamondPrice AI</h1>'
            '<p class="hero-subtitle">Kalkulator estimasi harga berlian berbasis Artificial Intelligence.</p>'
            '</div>',
            unsafe_allow_html=True,
        )
        render_missing_artifacts_guide()
        return

    model_entries = tuple((m["id"], m["filename"]) for m in metadata["models"])
    loaded_models = load_models(model_entries)
    active_models = [m for m in metadata["models"] if m["id"] in loaded_models]

    if not active_models:
        render_missing_artifacts_guide()
        return

    usd_to_idr, eval_mode = render_sidebar(metadata, active_models)

    # Hero Header menyesuaikan mode (End-User bersih vs Mode Evaluasi Presentasi)
    if eval_mode:
        badge_text = f"Mode Evaluasi & Presentasi · {len(active_models)} Model Regresi Aktif"
        subtitle_html = (
            "Aplikasi prediksi harga berlian berbasis Machine Learning Regresi dengan <b>Seleksi Fitur</b>, "
            "<b>Hyperparameter Optimization (HPO)</b>, dan evaluasi performa multi-model."
        )
    else:
        badge_text = "💎 Kalkulator Estimasi Harga Berlian"
        subtitle_html = (
            "Ketahui estimasi harga pasar berlian Anda secara instan berdasarkan standar kualitas <b>4C GIA</b> "
            "(<i>Carat, Cut, Color, Clarity</i>) dan dimensi fisik."
        )

    st.markdown(
        f'<div class="hero-box">'
        f'<div class="hero-badge">{badge_text}</div>'
        f'<h1 class="hero-title">💎 DiamondPrice AI</h1>'
        f'<p class="hero-subtitle">{subtitle_html}</p>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if eval_mode:
        tab1, tab2, tab3 = st.tabs(
            [
                "💎 Prediksi Harga Berlian",
                "📊 Perbandingan Model & HPO",
                "🔍 Analisis Seleksi Fitur",
            ]
        )
        with tab1:
            render_prediction_tab(metadata, active_models, loaded_models, usd_to_idr, eval_mode=True)
        with tab2:
            render_comparison_tab(active_models)
        with tab3:
            render_feature_selection_tab(metadata)
    else:
        render_prediction_tab(metadata, active_models, loaded_models, usd_to_idr, eval_mode=False)


if __name__ == "__main__":
    main()
