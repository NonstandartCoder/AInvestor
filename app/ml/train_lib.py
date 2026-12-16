from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from catboost import CatBoostClassifier, CatBoostRegressor, Pool  # noqa: E402

# GPU-включение обучения (опц.): CATBOOST_TASK_TYPE=GPU + CATBOOST_DEVICES=0.
# По умолчанию None → CatBoost учится на CPU (как в HW3). На GPU нужен catboost с
# GPU-поддержкой (pip-пакет catboost>=1.2.7 её включает) + CUDA-драйвер на хосте.
_TASK_TYPE = os.getenv("CATBOOST_TASK_TYPE") or None  # "GPU" | "CPU" | None
_DEVICES = os.getenv("CATBOOST_DEVICES") or None  # "0", "0,1", ... (GPU) или "/cpu:0" (CPU)


def _with_device(params: dict) -> dict:
    """Добавить task_type/devices, если заданы env-флагами (иначе оставить CPU-дефолт)."""
    p = dict(params)
    if _TASK_TYPE:
        p["task_type"] = _TASK_TYPE
    if _DEVICES:
        p["devices"] = _DEVICES
    return p


# Гиперпараметры зафиксированы диздоком (Этап 2.3, Бейзлайн 1):
REG_PARAMS = dict(
    loss_function="Huber:delta=1.0",
    depth=6,
    learning_rate=0.05,
    iterations=1000,
    l2_leaf_reg=3.0,
    random_seed=C.SEED,
    verbose=False,
    allow_writing_files=False,
)
CLF_PARAMS = dict(
    loss_function="Logloss",
    depth=6,
    learning_rate=0.05,
    iterations=1000,
    random_seed=C.SEED,
    class_weights=[1.0, 1.04],  # компенсация дисбаланса up/down (Этап 2.6)
    verbose=False,
    allow_writing_files=False,
)


def load_dataset() -> tuple[pd.DataFrame, list[str], list[str]]:
    data = pd.read_parquet(C.PROC / "ml_dataset.parquet")
    data["date"] = pd.to_datetime(data["date"])
    fb = pd.read_csv(C.PROC / "feature_list_baseline.csv")
    baseline_features = [c for c in fb["baseline_features"].tolist() if isinstance(c, str)]
    me = pd.read_csv(C.PROC / "feature_list_mvp_extra.csv")
    mvp_extra = [c for c in me["mvp_extra_features"].tolist() if isinstance(c, str)]
    return data, baseline_features, mvp_extra


def _make_pool(df: pd.DataFrame, feature_cols: list[str], label: np.ndarray | None) -> Pool:
    cat_idx = [feature_cols.index(c) for c in C.CAT_FEATURES]
    return Pool(
        df[feature_cols],
        label=label,
        cat_features=cat_idx,
        feature_names=feature_cols,
    )


def run_experiment(
    tag: str,
    feature_cols: list[str],
    data: pd.DataFrame,
    folds: list[dict],
    quick: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Walk-forward прогон: регрессия (return_pct_h, Huber) + бинарная
    классификация (up/down без flat, Logloss) на каждом фолде и горизонте.

    Возвращает (predictions, metrics_rows)."""
    num_cols = [c for c in feature_cols if c not in C.CAT_FEATURES]
    reg_params = _with_device(REG_PARAMS)
    clf_params = _with_device(CLF_PARAMS)
    if quick:
        reg_params["iterations"] = clf_params["iterations"] = 50

    preds_rows: list[dict] = []
    metrics_rows: list[dict] = []

    for split in C.make_splits(data, folds):
        fold_name = str(split["fold"])
        train = data.loc[split["train_idx"]]
        val = data.loc[split["val_idx"]]
        test = data.loc[split["test_idx"]]

        train_p, others_p, _ = C.preprocess_fold(train, [val, test], num_cols)
        val_p, test_p = others_p

        for h in C.HORIZONS:
            target = f"return_pct_{h}d"
            dir_col = f"dir_{h}d"

            # ── Naive (zero-skill): return = 0, направление = majority class
            naive_rmse = C.rmse(test[target].to_numpy(), np.zeros(len(test)))
            naive_mae = C.mae(test[target].to_numpy(), np.zeros(len(test)))
            majority = test[dir_col].value_counts().idxmax()
            naive_da = (test[dir_col] == majority).mean()

            # ── Регрессия: winsorization цели ±3σ train (Этап 2.3 п.5)
            y_tr, w_bound = C.winsorize_target(train_p[target])
            reg = CatBoostRegressor(**reg_params)
            t0 = time.time()
            # Фиксированное число итераций (параметры диздока Этап 2.3, 1000 iter);
            # eval_set используется как walk-forward-валидация (Этап 2.8) — без
            # early stopping: val-месяц мал (~350 строк), шум logloss/RMSE на нём
            # останавливает обучение на 0-3 итерациях (проверено на прогоне).
            reg.fit(_make_pool(train_p, feature_cols, y_tr.to_numpy()))
            fit_s = time.time() - t0
            pred_reg = reg.predict(_make_pool(test_p, feature_cols, None))
            best_iter = reg.tree_count_

            # ── Классификация up/down (без flat; Этап 2.1)
            tr_clf_mask = train_p[dir_col].isin(["up", "down"])
            y_tr_clf = (train_p.loc[tr_clf_mask, dir_col] == "up").astype(int).to_numpy()
            clf = CatBoostClassifier(**clf_params)
            t0 = time.time()
            clf.fit(_make_pool(train_p.loc[tr_clf_mask], feature_cols, y_tr_clf))
            fit_s_clf = time.time() - t0

            te_clf_mask_arr = test_p[dir_col].isin(["up", "down"]).to_numpy()
            p_up = clf.predict_proba(_make_pool(test_p.loc[te_clf_mask_arr], feature_cols, None))[
                :, 1
            ]
            dir_pred = np.where(p_up >= 0.5, "up", "down")
            dir_true = test_p.loc[te_clf_mask_arr, dir_col].to_numpy()
            da_clf = C.directional_accuracy(dir_true, dir_pred)
            # Диагностика: DA по знаку регрессора (на тех же up/down строках)
            reg_sign_full = np.where(pred_reg > 0, "up", "down")
            da_reg = C.directional_accuracy(dir_true, reg_sign_full[te_clf_mask_arr])

            rmse_h = C.rmse(test[target].to_numpy(), pred_reg)
            mae_h = C.mae(test[target].to_numpy(), pred_reg)

            metrics_rows.append(
                {
                    "model": tag,
                    "fold": fold_name,
                    "horizon": h,
                    "rmse": round(rmse_h, 4),
                    "mae": round(mae_h, 4),
                    "rmse_naive": round(naive_rmse, 4),
                    "mae_naive": round(naive_mae, 4),
                    "da_clf": round(da_clf, 4),
                    "da_reg_sign": round(da_reg, 4),
                    "da_naive_majority": round(float(naive_da), 4),
                    "n_test_updown": int(te_clf_mask_arr.sum()),
                    "n_test": len(test),
                    "winsor_bound_pct": round(w_bound, 3),
                    "best_iter_reg": int(best_iter),
                    "best_iter_clf": int(clf.tree_count_),
                    "fit_sec_reg": round(fit_s, 1),
                    "fit_sec_clf": round(fit_s_clf, 1),
                }
            )
            print(
                f"[{tag}] fold={fold_name} h={h}: RMSE={rmse_h:.3f} MAE={mae_h:.3f} "
                f"DA(clf)={da_clf:.3f} DA(reg)={da_reg:.3f} naive_rmse={naive_rmse:.3f} "
                f"(fit {fit_s:.0f}s/{fit_s_clf:.0f}s, iter {best_iter}/{clf.tree_count_})",
                flush=True,
            )

            p_up_full = np.full(len(test_p), np.nan)
            p_up_full[te_clf_mask_arr] = p_up
            dir_pred_full = np.full(len(test_p), np.nan, dtype=object)
            dir_pred_full[te_clf_mask_arr] = dir_pred
            rows = pd.DataFrame(
                {
                    "model": tag,
                    "fold": fold_name,
                    "horizon": h,
                    "date": test_p["date"].to_numpy(),
                    "ticker": test_p["ticker"].to_numpy(),
                    "pred_reg": pred_reg,
                    "actual_ret_pct": test_p[target].to_numpy(),
                    "actual_dir": test_p[dir_col].to_numpy(),
                    "dir_pred_reg_sign": reg_sign_full,
                    "p_up": p_up_full,
                    "dir_pred_clf": dir_pred_full,
                }
            )
            preds_rows.append(rows)

            if not quick:
                reg.save_model(C.MODELS / f"{tag}_reg_fold{fold_name}_h{h}.cbm")
                clf.save_model(C.MODELS / f"{tag}_clf_fold{fold_name}_h{h}.cbm")

    preds = pd.concat(preds_rows, ignore_index=True)
    metrics = pd.DataFrame(metrics_rows)
    return preds, metrics


def pooled_summary(metrics: pd.DataFrame, tag: str, window: str) -> dict:
    """Pooled-метрики по окну: CV-фолды или hold-out (все горизонты/фолды)."""
    m = (
        metrics[metrics["fold"] == window]
        if window == "holdout"
        else metrics[metrics["fold"].isin(["1", "2", "3"])]
    )
    return {
        "model": tag,
        "window": window if window == "holdout" else "cv_folds_1_2_3",
        "rmse": round(float(m["rmse"].mean()), 4),
        "mae": round(float(m["mae"].mean()), 4),
        "rmse_naive": round(float(m["rmse_naive"].mean()), 4),
        "mae_naive": round(float(m["mae_naive"].mean()), 4),
        "da_clf_mean": round(float(m["da_clf"].mean()), 4),
        "da_reg_sign_mean": round(float(m["da_reg_sign"].mean()), 4),
        "da_naive_majority_mean": round(float(m["da_naive_majority"].mean()), 4),
    }
