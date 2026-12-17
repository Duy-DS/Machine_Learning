"""Training entrypoint for Phase 1 (leakage-free baselines) and Phase 2 (boosting + SHAP)."""

import argparse
import json
import os
from pathlib import Path
import time
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

# Import LightGBM/XGBoost before scikit-learn to avoid Windows OpenMP DLL conflicts.
try:
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover
    LGBMClassifier = None
    XGBClassifier = None

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config import load_config, resolve_path
from src.data.ingest import load_raw_bookings
from src.data.preprocess import clean_and_engineer
from src.features.build_features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_preprocessor,
    build_preprocessor_steps,
)
from src.models.evaluate import compute_classification_metrics, find_optimal_f1_threshold
from src.utils.plotting import (
    plot_confusion_matrix_figure,
    plot_correlation_heatmap,
    plot_eda_cancellation_overview,
    plot_model_comparison_bar,
    plot_roc_and_pr_curves,
)


def _build_phase1_models(cfg: dict[str, Any]) -> dict[str, Any]:
    """Instantiate the 4 baseline algorithms from the original thesis cleanly."""
    seed = cfg["project"]["random_state"]
    mcfg = cfg["training"]["models"]
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=mcfg["logistic_regression"]["max_iter"],
            C=mcfg["logistic_regression"]["C"],
            class_weight=mcfg["logistic_regression"]["class_weight"],
            random_state=seed,
        ),
        "Gaussian Naive Bayes": GaussianNB(priors=[0.7251, 0.2749]),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=mcfg["decision_tree"]["max_depth"],
            min_samples_leaf=mcfg["decision_tree"]["min_samples_leaf"],
            class_weight=mcfg["decision_tree"]["class_weight"],
            random_state=seed,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=mcfg["random_forest"]["n_estimators"],
            max_depth=mcfg["random_forest"]["max_depth"],
            min_samples_leaf=mcfg["random_forest"]["min_samples_leaf"],
            class_weight=mcfg["random_forest"]["class_weight"],
            n_jobs=mcfg["random_forest"]["n_jobs"],
            random_state=seed,
        ),
    }


def _build_phase2_models(cfg: dict[str, Any], scale_pos_weight: float) -> dict[str, Any]:
    """Instantiate Phase 2 gradient boosting models alongside top Phase 1 baselines."""
    if LGBMClassifier is None or XGBClassifier is None:
        raise ImportError("xgboost and lightgbm must be installed to run Phase 2.")

    seed = cfg["project"]["random_state"]
    mcfg = cfg["training"]["models"]
    models = _build_phase1_models(cfg)
    models["LightGBM"] = LGBMClassifier(
        n_estimators=mcfg["lightgbm"]["n_estimators"],
        num_leaves=mcfg["lightgbm"]["num_leaves"],
        learning_rate=mcfg["lightgbm"]["learning_rate"],
        subsample=mcfg["lightgbm"]["subsample"],
        colsample_bytree=mcfg["lightgbm"]["colsample_bytree"],
        scale_pos_weight=scale_pos_weight,
        n_jobs=mcfg["lightgbm"]["n_jobs"],
        random_state=seed,
        verbose=-1,
    )
    models["XGBoost"] = XGBClassifier(
        n_estimators=mcfg["xgboost"]["n_estimators"],
        max_depth=mcfg["xgboost"]["max_depth"],
        learning_rate=mcfg["xgboost"]["learning_rate"],
        subsample=mcfg["xgboost"]["subsample"],
        colsample_bytree=mcfg["xgboost"]["colsample_bytree"],
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        n_jobs=mcfg["xgboost"]["n_jobs"],
        random_state=seed,
    )
    return models


def _evaluate_models(
    models: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Pipeline], dict[str, np.ndarray]]:
    """Train each model inside a fresh leakage-free Pipeline and collect CV + test metrics."""
    cv = StratifiedKFold(
        n_splits=cfg["training"]["cv_folds"],
        shuffle=True,
        random_state=cfg["project"]["random_state"],
    )
    rows: list[dict[str, Any]] = []
    fitted_pipelines: dict[str, Pipeline] = {}
    prob_map: dict[str, np.ndarray] = {}

    for name, clf in models.items():
        preprocessor = build_preprocessor(
            numeric_cols=NUMERIC_FEATURES,
            categorical_cols=CATEGORICAL_FEATURES,
            top_k_countries=cfg["preprocessing"]["top_k_countries"],
            top_k_agents=cfg["preprocessing"]["top_k_agents"],
            scale_numeric=True,
        )
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("classifier", clf)])

        t0 = time.perf_counter()
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=1)
        pipe.fit(X_train, y_train)
        elapsed = time.perf_counter() - t0

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        metrics = compute_classification_metrics(y_test.to_numpy(), y_pred, y_prob)
        metrics["model"] = name
        metrics["cv_roc_auc_mean"] = float(np.mean(cv_auc))
        metrics["cv_roc_auc_std"] = float(np.std(cv_auc))
        metrics["fit_and_cv_seconds"] = round(elapsed, 2)

        rows.append(metrics)
        fitted_pipelines[name] = pipe
        prob_map[name] = y_prob
        print(
            f"[{name}] Test ROC-AUC={metrics['roc_auc']:.4f} | "
            f"F1(macro)={metrics['f1_macro']:.4f} | F1(canceled)={metrics['f1_canceled']:.4f} | "
            f"Acc={metrics['accuracy']:.4f} | CV-AUC={metrics['cv_roc_auc_mean']:.4f} ({elapsed:.1f}s)"
        )

    results_df = pd.DataFrame(rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    return results_df, fitted_pipelines, prob_map


def run_phase1(cfg: dict[str, Any]) -> None:
    """Execute Phase 1: clean data, EDA charts, and leakage-free baseline benchmarks."""
    raw_df = load_raw_bookings(resolve_path(cfg["data"]["raw_path"]))
    clean_df, stats = clean_and_engineer(
        raw_df,
        drop_duplicates=cfg["preprocessing"]["drop_duplicates"],
        drop_cols=cfg["preprocessing"]["drop_cols"],
    )
    processed_path = resolve_path(cfg["data"]["processed_path"])
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(processed_path, index=False)

    assets_dir = resolve_path(cfg["artifacts"]["assets_dir"])
    reports_dir = resolve_path(cfg["artifacts"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    plot_eda_cancellation_overview(clean_df, assets_dir / "eda_cancellation_rate.png")
    plot_correlation_heatmap(clean_df, NUMERIC_FEATURES, assets_dir / "correlation_heatmap.png")

    target_col = cfg["data"]["target_col"]
    X = clean_df.drop(columns=[target_col])
    y = clean_df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=cfg["data"]["test_size"],
        stratify=y if cfg["data"]["stratify"] else None,
        random_state=cfg["project"]["random_state"],
    )

    models = _build_phase1_models(cfg)
    results_df, fitted, prob_map = _evaluate_models(models, X_train, y_train, X_test, y_test, cfg)

    best_name = results_df.iloc[0]["model"]
    best_pipe = fitted[best_name]
    y_pred_best = best_pipe.predict(X_test)

    plot_roc_and_pr_curves(
        y_test.to_numpy(),
        prob_map,
        assets_dir / "phase1_roc_pr_curves.png",
        title_prefix="Phase 1 (Leakage-Free Baselines)",
    )
    plot_confusion_matrix_figure(
        y_test.to_numpy(),
        y_pred_best,
        best_name,
        assets_dir / "phase1_confusion_matrix_best.png",
    )
    plot_model_comparison_bar(
        results_df,
        assets_dir / "phase1_model_comparison.png",
        title="Phase 1 Leakage-Free Baseline Comparison",
    )

    payload = {
        "phase": 1,
        "dataset_stats": stats,
        "split": {
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_canceled_rate": float(y_train.mean()),
            "test_canceled_rate": float(y_test.mean()),
        },
        "results": results_df.to_dict(orient="records"),
    }
    with (reports_dir / "phase1_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"Phase 1 complete. Metrics saved to {reports_dir / 'phase1_metrics.json'}")


def run_phase2(cfg: dict[str, Any]) -> None:
    """Execute Phase 2: XGBoost, LightGBM, SMOTE experiment, threshold tuning, and SHAP."""
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    raw_df = load_raw_bookings(resolve_path(cfg["data"]["raw_path"]))
    clean_df, stats = clean_and_engineer(
        raw_df,
        drop_duplicates=cfg["preprocessing"]["drop_duplicates"],
        drop_cols=cfg["preprocessing"]["drop_cols"],
    )

    target_col = cfg["data"]["target_col"]
    X = clean_df.drop(columns=[target_col])
    y = clean_df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=cfg["data"]["test_size"],
        stratify=y if cfg["data"]["stratify"] else None,
        random_state=cfg["project"]["random_state"],
    )

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = neg_count / pos_count

    models = _build_phase2_models(cfg, scale_pos_weight=scale_pos_weight)
    results_df, fitted, prob_map = _evaluate_models(models, X_train, y_train, X_test, y_test, cfg)

    # Also test LightGBM + SMOTE strictly inside imblearn Pipeline (no leakage across folds)
    preproc_steps = build_preprocessor_steps(
        numeric_cols=NUMERIC_FEATURES,
        categorical_cols=CATEGORICAL_FEATURES,
        top_k_countries=cfg["preprocessing"]["top_k_countries"],
        top_k_agents=cfg["preprocessing"]["top_k_agents"],
        scale_numeric=True,
    )
    smote_pipe = ImbPipeline(
        steps=[
            *preproc_steps,
            ("smote", SMOTE(random_state=cfg["project"]["random_state"])),
            (
                "classifier",
                LGBMClassifier(
                    n_estimators=cfg["training"]["models"]["lightgbm"]["n_estimators"],
                    num_leaves=cfg["training"]["models"]["lightgbm"]["num_leaves"],
                    learning_rate=cfg["training"]["models"]["lightgbm"]["learning_rate"],
                    subsample=cfg["training"]["models"]["lightgbm"]["subsample"],
                    colsample_bytree=cfg["training"]["models"]["lightgbm"]["colsample_bytree"],
                    n_jobs=cfg["training"]["models"]["lightgbm"]["n_jobs"],
                    random_state=cfg["project"]["random_state"],
                    verbose=-1,
                ),
            ),
        ]
    )
    cv = StratifiedKFold(
        n_splits=cfg["training"]["cv_folds"],
        shuffle=True,
        random_state=cfg["project"]["random_state"],
    )
    t0 = time.perf_counter()
    cv_auc_smote = cross_val_score(smote_pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=1)
    smote_pipe.fit(X_train, y_train)
    elapsed_smote = time.perf_counter() - t0
    y_pred_smote = smote_pipe.predict(X_test)
    y_prob_smote = smote_pipe.predict_proba(X_test)[:, 1]
    smote_metrics = compute_classification_metrics(y_test.to_numpy(), y_pred_smote, y_prob_smote)
    smote_metrics.update(
        {
            "model": "LightGBM + SMOTE",
            "cv_roc_auc_mean": float(np.mean(cv_auc_smote)),
            "cv_roc_auc_std": float(np.std(cv_auc_smote)),
            "fit_and_cv_seconds": round(elapsed_smote, 2),
        }
    )
    print(
        f"[LightGBM + SMOTE] Test ROC-AUC={smote_metrics['roc_auc']:.4f} | "
        f"F1(macro)={smote_metrics['f1_macro']:.4f} | F1(canceled)={smote_metrics['f1_canceled']:.4f} | "
        f"Acc={smote_metrics['accuracy']:.4f} | CV-AUC={smote_metrics['cv_roc_auc_mean']:.4f} ({elapsed_smote:.1f}s)"
    )

    results_df = pd.concat([results_df, pd.DataFrame([smote_metrics])], ignore_index=True)
    results_df = results_df.sort_values("roc_auc", ascending=False).reset_index(drop=True)
    fitted["LightGBM + SMOTE"] = smote_pipe
    prob_map["LightGBM + SMOTE"] = y_prob_smote

    best_name = results_df.iloc[0]["model"]
    best_pipe = fitted[best_name]

    # Out-of-fold threshold tuning strictly on X_train
    oof_probs = cross_val_predict(
        best_pipe, X_train, y_train, cv=cv, method="predict_proba", n_jobs=1
    )[:, 1]
    best_thr, oof_best_f1 = find_optimal_f1_threshold(y_train.to_numpy(), oof_probs)
    y_prob_best = prob_map[best_name]
    y_pred_default = (y_prob_best >= 0.50).astype(int)
    y_pred_tuned = (y_prob_best >= best_thr).astype(int)
    default_metrics = compute_classification_metrics(y_test.to_numpy(), y_pred_default, y_prob_best)
    tuned_metrics = compute_classification_metrics(y_test.to_numpy(), y_pred_tuned, y_prob_best)

    assets_dir = resolve_path(cfg["artifacts"]["assets_dir"])
    reports_dir = resolve_path(cfg["artifacts"]["reports_dir"])
    models_dir = resolve_path(cfg["artifacts"]["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    plot_roc_and_pr_curves(
        y_test.to_numpy(),
        prob_map,
        assets_dir / "roc_auc_comparison.png",
        title_prefix="All Models (Leakage-Free)",
    )
    plot_confusion_matrix_figure(
        y_test.to_numpy(),
        y_pred_tuned,
        f"{best_name} (thr={best_thr:.2f})",
        assets_dir / "confusion_matrix_best_model.png",
    )
    plot_model_comparison_bar(
        results_df,
        assets_dir / "model_comparison_metrics.png",
        title="Full Benchmark — Leakage-Free Model Comparison",
    )

    # SHAP explainability on transformed test sample
    clf = best_pipe.named_steps["classifier"]
    X_test_sample = X_test.sample(n=min(1500, len(X_test)), random_state=cfg["project"]["random_state"])
    if "preprocessor" in best_pipe.named_steps:
        preproc = best_pipe.named_steps["preprocessor"]
        X_trans = preproc.transform(X_test_sample)
        feature_names = preproc.named_steps["col_transform"].get_feature_names_out()
    else:
        grouped = best_pipe.named_steps["rare_grouper"].transform(X_test_sample)
        col_tr = best_pipe.named_steps["col_transform"]
        X_trans = col_tr.transform(grouped)
        feature_names = col_tr.get_feature_names_out()
    X_trans_df = pd.DataFrame(X_trans, columns=feature_names)

    explainer = shap.TreeExplainer(clf)
    shap_values = explainer.shap_values(X_trans_df)
    if isinstance(shap_values, list):
        shap_vals_pos = shap_values[1]
    elif shap_values.ndim == 3:
        shap_vals_pos = shap_values[:, :, 1]
    else:
        shap_vals_pos = shap_values

    plt.figure(figsize=(10, 7))
    shap.summary_plot(shap_vals_pos, X_trans_df, max_display=15, show=False)
    plt.title(f"Top 15 Feature Impacts (SHAP) — {best_name}", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(assets_dir / "feature_importance_shap.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Mean |SHAP| top-15 table for reporting
    mean_abs_shap = np.abs(shap_vals_pos).mean(axis=0)
    top_shap_df = (
        pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs_shap})
        .sort_values("mean_abs_shap", ascending=False)
        .head(15)
    )

    # Save production model artifact & metadata
    joblib.dump(best_pipe, models_dir / "best_model.joblib")
    metadata = {
        "best_model": best_name,
        "optimal_threshold": round(best_thr, 4),
        "oof_f1_canceled_at_threshold": round(oof_best_f1, 4),
        "test_metrics_default_0_5": default_metrics,
        "test_metrics_tuned_threshold": tuned_metrics,
        "top_shap_features": top_shap_df.to_dict(orient="records"),
        "feature_columns_raw": X.columns.tolist(),
    }
    with (models_dir / "model_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    payload = {
        "phase": 2,
        "dataset_stats": stats,
        "scale_pos_weight": round(scale_pos_weight, 4),
        "best_model": best_name,
        "threshold_tuning": {
            "optimal_threshold": round(best_thr, 4),
            "oof_f1_canceled": round(oof_best_f1, 4),
            "default_0_5_test": default_metrics,
            "tuned_test": tuned_metrics,
        },
        "top_15_shap_features": top_shap_df.to_dict(orient="records"),
        "results": results_df.to_dict(orient="records"),
    }
    with (reports_dir / "phase2_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"Phase 2 complete. Best model={best_name} (thr={best_thr:.2f}) saved to {models_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate hotel cancellation models.")
    parser.add_argument("--phase", type=int, choices=[1, 2], default=2, help="Pipeline phase to run.")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config YAML.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.phase == 1:
        run_phase1(cfg)
    else:
        run_phase2(cfg)


if __name__ == "__main__":
    main()

