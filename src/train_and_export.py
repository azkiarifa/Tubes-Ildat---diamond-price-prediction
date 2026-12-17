"""
Script Penyatuan Preprocessing, Seleksi Fitur, Training 4 Model HPO, & Export Artefak
Proyek Tugas Besar Ilmu Data Lanjut: Diamond Price Prediction (Regresi)

Cara menjalankan (lokal):
    python src/train_and_export.py

Cara menambah model baru (misal AdaBoost / CatBoost) di kemudian hari:
    1. Tambahkan 1 entri baru pada fungsi `build_model_specs()`.
    2. Jalankan ulang script ini (atau notebook Colab).
    3. Aplikasi web `app.py` otomatis mendeteksi model baru tanpa perlu diubah!
"""

from __future__ import annotations

import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    AdaBoostRegressor,  # noqa: F401 - siap dipakai jika ingin menambah AdaBoost
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.feature_selection import f_regression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

# ==============================================================================
# 1. KONFIGURASI GLOBAL PROYEK
# ==============================================================================
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_CSV_PATH = ROOT_DIR / "data" / "diamonds.csv"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"

TARGET_COL = "price"
CAT_COLS = ["cut", "color", "clarity"]
NUM_COLS = ["carat", "depth", "table", "x", "y", "z"]
FEATURE_COLS = ["carat", "cut", "color", "clarity", "depth", "table", "x", "y", "z"]

# Urutan kategori resmi GIA (terendah -> tertinggi), seragam dengan seluruh tim
CUT_ORDER = ["Fair", "Good", "Very Good", "Premium", "Ideal"]
COLOR_ORDER = ["J", "I", "H", "G", "F", "E", "D"]
CLARITY_ORDER = ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]

TEST_SIZE = 0.2
RANDOM_STATE = 42


def load_and_clean_dataset() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Memuat dataset diamonds (dari CSV lokal jika ada, atau bawaan seaborn) dan membersihkannya."""
    if DATA_CSV_PATH.exists():
        print(f"[INFO] Memuat dataset lokal dari: {DATA_CSV_PATH}")
        df = pd.read_csv(DATA_CSV_PATH)
        source_label = "data/diamonds.csv"
    else:
        print("[INFO] Memuat dataset bawaan seaborn: sns.load_dataset('diamonds')")
        df = sns.load_dataset("diamonds")
        source_label = "seaborn::diamonds"

    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    raw_rows = int(len(df))

    # Cleaning seragam: hapus duplikat & dimensi fisik bernilai <= 0 (anomali dataset diamonds)
    df = df.drop_duplicates().copy()
    after_dedup = int(len(df))
    df = df[(df["x"] > 0) & (df["y"] > 0) & (df["z"] > 0)].copy()
    clean_rows = int(len(df))

    # Pastikan urutan kolom dan tipe data rapi
    for col in CAT_COLS:
        df[col] = df[col].astype(str)

    dataset_info = {
        "name": "Diamonds Dataset",
        "source": source_label,
        "raw_rows": raw_rows,
        "duplicates_removed": raw_rows - after_dedup,
        "zero_dimension_removed": after_dedup - clean_rows,
        "clean_rows": clean_rows,
        "num_features": len(FEATURE_COLS),
        "target_col": TARGET_COL,
        "target_unit": "USD",
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
    }
    print(
        f"[INFO] Dataset siap: {clean_rows:,} baris bersih "
        f"(hapus {raw_rows - after_dedup} duplikat & {after_dedup - clean_rows} dimensi 0)."
    )
    return df, dataset_info


def build_preprocessor() -> ColumnTransformer:
    """Membangun ColumnTransformer seragam (OrdinalEncoder GIA + StandardScaler)."""
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OrdinalEncoder(
                    categories=[CUT_ORDER, COLOR_ORDER, CLARITY_ORDER],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
                CAT_COLS,
            ),
            ("num", StandardScaler(), NUM_COLS),
        ],
        remainder="drop",
    )


def run_feature_selection_analysis(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> dict[str, Any]:
    """Menjalankan analisis seleksi fitur f_regression pada data latih dan kurva k=1..9."""
    print("\n[INFO] Menjalankan analisis Seleksi Fitur (f_regression)...")
    prep = build_preprocessor()
    X_train_t = prep.fit_transform(X_train)
    X_test_t = prep.transform(X_test)
    transformed_cols = CAT_COLS + NUM_COLS

    f_scores, p_values = f_regression(X_train_t, y_train)
    ranked_idx = np.argsort(f_scores)[::-1]

    ranking = []
    for rank, idx in enumerate(ranked_idx, start=1):
        ranking.append(
            {
                "rank": rank,
                "feature": transformed_cols[idx],
                "f_score": round(float(f_scores[idx]), 2),
                "p_value": float(p_values[idx]),
            }
        )

    # Kurva performa jumlah fitur k=1..9 menggunakan GradientBoosting sebagai evaluator seragam
    curve = []
    for k in range(1, len(transformed_cols) + 1):
        top_idx = ranked_idx[:k]
        top_names = [transformed_cols[i] for i in top_idx]
        probe = GradientBoostingRegressor(
            n_estimators=100, learning_rate=0.1, max_depth=5, random_state=RANDOM_STATE
        )
        probe.fit(X_train_t[:, top_idx], y_train)
        pred_k = probe.predict(X_test_t[:, top_idx])
        r2_k = float(r2_score(y_test, pred_k))
        rmse_k = float(np.sqrt(mean_squared_error(y_test, pred_k)))
        curve.append(
            {
                "k": k,
                "features": top_names,
                "r2": round(r2_k, 4),
                "rmse": round(rmse_k, 2),
            }
        )
        print(f"  k={k} fitur ({top_names[-1]:>7s}) -> R2={r2_k:.4f} | RMSE=${rmse_k:,.2f}")

    best_k_entry = max(curve, key=lambda item: item["r2"])
    return {
        "method": "F-Regression (Univariate Linear Regression Test)",
        "best_k": best_k_entry["k"],
        "selected_features": best_k_entry["features"],
        "ranking": ranking,
        "curve": curve,
    }


def build_feature_schema(df: pd.DataFrame) -> dict[str, Any]:
    """Menyusun statistik dan rentang input fitur agar form web selalu akurat."""
    numeric_meta = {}
    for col in NUM_COLS:
        series = df[col]
        numeric_meta[col] = {
            "min": round(float(series.min()), 2),
            "max": round(float(series.max()), 2),
            "median": round(float(series.median()), 2),
            "mean": round(float(series.mean()), 2),
            "p05": round(float(series.quantile(0.05)), 2),
            "p95": round(float(series.quantile(0.95)), 2),
        }

    return {
        "feature_order": FEATURE_COLS,
        "numeric": numeric_meta,
        "categorical": {
            "cut": CUT_ORDER,
            "color": COLOR_ORDER,
            "clarity": CLARITY_ORDER,
        },
    }


def build_model_specs() -> list[dict[str, Any]]:
    """
    Daftar seluruh model yang akan dilatih & diekspor ke web.
    Untuk menambah model baru (misal AdaBoost), cukup tambahkan 1 dict di list ini!
    """
    return [
        {
            "id": "lgbm",
            "name": "LightGBM",
            "author": "Lailatul Badriah",
            "filename": "lgbm_pipeline.joblib",
            "color": "#38BDF8",
            "hpo_method": "RandomizedSearchCV (5-Fold CV, 25 iterasi)",
            "estimator": lgb.LGBMRegressor(
                n_estimators=800,
                learning_rate=0.03,
                max_depth=6,
                num_leaves=255,
                min_child_samples=10,
                subsample=0.8,
                colsample_bytree=1.0,
                reg_alpha=1.0,
                reg_lambda=0.1,
                random_state=RANDOM_STATE,
                verbose=-1,
                n_jobs=-1,
            ),
            "best_params": {
                "n_estimators": 800,
                "learning_rate": 0.03,
                "max_depth": 6,
                "num_leaves": 255,
                "min_child_samples": 10,
                "subsample": 0.8,
                "colsample_bytree": 1.0,
                "reg_alpha": 1.0,
                "reg_lambda": 0.1,
            },
            "param_grid": None,
        },
        {
            "id": "rf",
            "name": "Random Forest",
            "author": "Azkia Rifa Arsyana",
            "filename": "rf_pipeline.joblib",
            "color": "#34D399",
            "hpo_method": "RandomizedSearchCV (3-Fold CV + Seleksi Fitur f_regression)",
            "estimator": RandomForestRegressor(
                n_estimators=150,
                max_depth=15,
                min_samples_split=10,
                min_samples_leaf=2,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            "best_params": {
                "n_estimators": 150,
                "max_depth": 15,
                "min_samples_split": 10,
                "min_samples_leaf": 2,
            },
            "param_grid": None,
        },
        {
            "id": "gbr",
            "name": "Gradient Boosting",
            "author": "Farrel Rayhan Maulana Putra",
            "filename": "gbr_pipeline.joblib",
            "color": "#A78BFA",
            "hpo_method": "GridSearchCV (5-Fold CV + Seleksi Fitur f_regression)",
            "estimator": GradientBoostingRegressor(
                n_estimators=200,
                learning_rate=0.1,
                max_depth=5,
                subsample=1.0,
                random_state=RANDOM_STATE,
            ),
            "best_params": {
                "n_estimators": 200,
                "learning_rate": 0.1,
                "max_depth": 5,
                "subsample": 1.0,
            },
            "param_grid": None,
        },
        {
            "id": "xgb",
            "name": "XGBoost",
            "author": "Rizky Nurdiansyah",
            "filename": "xgb_pipeline.joblib",
            "color": "#F59E0B",
            "hpo_method": "GridSearchCV (3-Fold CV)",
            "estimator": xgb.XGBRegressor(
                random_state=RANDOM_STATE,
                n_jobs=-1,
                verbosity=0,
            ),
            "best_params": None,
            # Melengkapi HPO GridSearchCV dari notebook Rizky yang sebelumnya terkendala FileNotFoundError
            "param_grid": {
                "model__n_estimators": [100, 200],
                "model__learning_rate": [0.05, 0.1],
                "model__max_depth": [3, 5, 7],
            },
        },
        {
         "id": "adaboost",
         "name": "AdaBoost",
         "author": "Faiz Syafiq Nabily",
         "filename": "adaboost_pipeline.joblib",
         "color": "#F43F5E",
         "hpo_method": "RandomizedSearchCV (3-Fold CV + Seleksi Fitur f_regression)",
         "estimator": AdaBoostRegressor(
             estimator=DecisionTreeRegressor(
                 max_depth=12,
                 min_samples_split=10,
                 min_samples_leaf=3,
                 random_state=RANDOM_STATE,
             ),
             n_estimators=120,
             learning_rate=0.3,
             loss="square",
             random_state=RANDOM_STATE,
         ),
         "best_params": {
             "estimator__max_depth": 12,
             "estimator__min_samples_split": 10,
             "estimator__min_samples_leaf": 3,
             "n_estimators": 120,
             "learning_rate": 0.3,
             "loss": "square",
         },
         "param_grid": None,
     },
    ]


def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Menghitung metrik evaluasi regresi standar."""
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true.to_numpy() - y_pred) / y_true.to_numpy())) * 100.0)
    return {
        "r2": round(r2, 4),
        "rmse": round(rmse, 2),
        "mae": round(mae, 2),
        "mape": round(mape, 2),
        "mse": round(mse, 2),
    }


def run_smoke_test(model_records: list[dict[str, Any]]) -> None:
    """Memuat ulang setiap file .joblib dan memastikan prediksi 3 berlian uji berjalan mulus."""
    print("\n[INFO] Menjalankan Smoke Test pemuatan & inferensi seluruh model...")
    samples = pd.DataFrame(
        [
            {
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
            {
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
            {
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
        ],
        columns=FEATURE_COLS,
    )

    for rec in model_records:
        path = MODELS_DIR / rec["filename"]
        loaded_pipe = joblib.load(path)
        preds = loaded_pipe.predict(samples)
        assert not np.isnan(preds).any(), f"NaN terdeteksi pada model {rec['name']}!"
        assert (preds > 0).all(), f"Prediksi non-positif pada model {rec['name']}!"
        formatted = ", ".join(f"${p:,.2f}" for p in preds)
        print(f"  [OK] {rec['name']:<18s} ({rec['file_size_mb']:.2f} MB) -> [{formatted}]")


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df, dataset_info = load_and_clean_dataset()
    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COL].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    dataset_info["train_rows"] = int(len(X_train))
    dataset_info["test_rows"] = int(len(X_test))

    feature_selection = run_feature_selection_analysis(X_train, X_test, y_train, y_test)
    feature_schema = build_feature_schema(df)

    # Indeks sampel acak deterministik untuk grafik Actual vs Predicted di web
    rng = np.random.default_rng(RANDOM_STATE)
    sample_size = min(350, len(y_test))
    sample_idx = rng.choice(len(y_test), size=sample_size, replace=False)
    y_test_sample = [round(float(v), 2) for v in y_test.iloc[sample_idx].to_numpy()]

    model_records: list[dict[str, Any]] = []
    specs = build_model_specs()

    print("\n[INFO] Melatih dan mengekspor seluruh model ke artifacts/models/ ...")
    for spec in specs:
        t0 = time.perf_counter()
        print(f"\n--- Melatih {spec['name']} (oleh {spec['author']}) ---")
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("model", spec["estimator"]),
            ]
        )

        if spec["param_grid"]:
            print(f"  Menjalankan GridSearchCV: {spec['param_grid']}")
            search = GridSearchCV(
                estimator=pipeline,
                param_grid=spec["param_grid"],
                scoring="r2",
                cv=3,
                n_jobs=-1,
                refit=True,
                verbose=0,
            )
            search.fit(X_train, y_train)
            final_pipeline = search.best_estimator_
            best_params = {
                k.replace("model__", ""): v for k, v in search.best_params_.items()
            }
            print(f"  Best Params HPO: {best_params}")
        else:
            pipeline.fit(X_train, y_train)
            final_pipeline = pipeline
            best_params = spec["best_params"]

        y_pred = final_pipeline.predict(X_test)
        metrics = evaluate_predictions(y_test, y_pred)
        elapsed = round(time.perf_counter() - t0, 2)

        model_path = MODELS_DIR / spec["filename"]
        joblib.dump(final_pipeline, model_path, compress=3)
        file_size_mb = round(model_path.stat().st_size / (1024 * 1024), 2)

        print(
            f"  Selesai ({elapsed}s) | R2={metrics['r2']:.4f} | "
            f"RMSE=${metrics['rmse']:,.2f} | MAE=${metrics['mae']:,.2f} | "
            f"MAPE={metrics['mape']:.2f}% | File={file_size_mb:.2f} MB"
        )

        model_records.append(
            {
                "id": spec["id"],
                "name": spec["name"],
                "author": spec["author"],
                "filename": spec["filename"],
                "color": spec["color"],
                "file_size_mb": file_size_mb,
                "train_time_sec": elapsed,
                "hpo_method": spec["hpo_method"],
                "best_params": best_params,
                "metrics": metrics,
                "scatter_sample": {
                    "actual": y_test_sample,
                    "predicted": [round(float(v), 2) for v in y_pred[sample_idx]],
                },
            }
        )

    # Urutkan model di metadata berdasarkan R2 tertinggi
    model_records.sort(key=lambda m: m["metrics"]["r2"], reverse=True)

    metadata = {
        "project_title": "DiamondPrice AI — Prediksi Harga Berlian Multi-Model",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "lightgbm": lgb.__version__,
            "xgboost": xgb.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
        "dataset": dataset_info,
        "feature_schema": feature_schema,
        "feature_selection": feature_selection,
        "models": model_records,
    }

    with METADATA_PATH.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\n[INFO] Metadata tersimpan di: {METADATA_PATH}")
    run_smoke_test(model_records)
    print("\n[SELESAI] Seluruh model & metadata siap digunakan oleh app.py!")


if __name__ == "__main__":
    main()
