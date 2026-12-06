"""
04_Classification.py
====================
Etap 4 - klasyfikacja awarii TEP metodami kNN i Random Forest.

Klasy: 0 (stan normalny) oraz awarie 4, 6, 8, 13, 15 - te same symulacje co w etapach 1-2.
Cechy wejściowe: 52 zmienne procesowe (xmeas, xmv); faultNumber służy tylko jako etykieta.

Przebieg:
    1. przygotowanie danych (preprocessing z etapu 2 + standaryzacja w pipeline),
    2. dobór hiperparametrów walidacją krzyżową na danych treningowych
       (StratifiedGroupKFold - całe symulacje w jednym foldzie, zbiór testowy nieużywany),
    3. uczenie na całym zbiorze treningowym i ocena na testowym
       (accuracy, precision, recall, F1, macierze pomyłek),
    4. analiza błędnie sklasyfikowanych przypadków,
    5. ważność zmiennych (Random Forest),
    6. wpływ PCA na klasyfikację (liczba składowych, granice decyzyjne w PC1-PC2),
    7. opcjonalnie: ocena w przestrzeni gotowego modelu PCA (--pca-model),
    8. ograniczenie klasyfikacji pojedynczych próbek - przyczynowe wygładzanie w czasie.

Uruchomienie (z katalogu głównego projektu):
    python -m src.Classification.04_Classification
    python -m src.Classification.04_Classification --skip-tuning           # parametry z best_params.json
    python -m src.Classification.04_Classification --pca-model cache/pca_model.joblib
    python -m src.Classification.04_Classification --fast                  # szybki test kodu
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.preprocessing import StandardScaler

from src.Classification import analysis as A
from src.Classification import plots as P
from src.Classification.data_prep import (
    CLASS_DESCRIPTIONS,
    CLASS_LABELS,
    CLASSES,
    EVAL_COL,
    LABEL_COL,
    SEED,
    TEPData,
    build_pipeline,
    explained_variance_curve,
    n_components_for,
    prepare_data,
)
from src.utils.data_loader import RUN_ID_COL

VARIANCE_THRESHOLDS = (0.80, 0.90, 0.95)


# --------------------------------------------------------------------------------------
# Modele i siatki hiperparametrów
# --------------------------------------------------------------------------------------
def make_knn(n_neighbors: int = 15, weights: str = "distance", n_jobs: int = -1):
    return KNeighborsClassifier(
        n_neighbors=n_neighbors, weights=weights, algorithm="brute", n_jobs=n_jobs
    )


def make_rf(n_estimators: int = 300, n_jobs: int = -1, **params):
    return RandomForestClassifier(
        n_estimators=n_estimators, n_jobs=n_jobs, random_state=SEED, **params
    )


def param_grids(fast: bool) -> dict:
    if fast:
        return {
            "kNN": {"clf__n_neighbors": [5, 25], "clf__weights": ["distance"]},
            "RF": {"clf__max_features": ["sqrt"], "clf__min_samples_leaf": [1, 5]},
        }
    return {
        "kNN": {
            "clf__n_neighbors": [1, 3, 5, 9, 15, 25, 41, 61, 101],
            "clf__weights": ["uniform", "distance"],
        },
        "RF": {
            "clf__max_features": ["sqrt", 0.3],
            "clf__min_samples_leaf": [1, 5],
            "clf__max_depth": [None, 20],
        },
    }


def strip_prefix(params: dict) -> dict:
    return {k.replace("clf__", ""): v for k, v in params.items()}


def build_models(best: dict, n_trees: int) -> dict:
    return {
        "kNN": lambda: make_knn(**best["kNN"]),
        "RF": lambda: make_rf(n_estimators=n_trees, **best["RF"]),
    }


# --------------------------------------------------------------------------------------
# 2. Dobór hiperparametrów
# --------------------------------------------------------------------------------------
def knn_vote(neigh_labels: np.ndarray, neigh_dist: np.ndarray, weights: str) -> np.ndarray:
    """Głosowanie kNN na gotowej liście sąsiadów (jak KNeighborsClassifier.predict)."""
    w = np.ones_like(neigh_dist) if weights == "uniform" else 1.0 / np.maximum(neigh_dist, 1e-12)
    scores = np.stack([(w * (neigh_labels == c)).sum(axis=1) for c in CLASSES], axis=1)
    return np.asarray(CLASSES)[scores.argmax(axis=1)]


def cv_knn(data: TEPData, cv, grid: dict) -> pd.DataFrame:
    """
    Walidacja krzyżowa kNN: sąsiedzi wyznaczani raz na fold dla największego k,
    a wszystkie kombinacje (k, weights) oceniane na tej samej liście sąsiadów.
    Wynik równoważny GridSearchCV, ale bez wielokrotnego liczenia odległości.
    """
    X, y, groups = data.X_train.to_numpy(), data.y_train, data.groups_train
    ks, weights_list = grid["clf__n_neighbors"], grid["clf__weights"]
    scores = {(k, w): {"f1": [], "acc": []} for k in ks for w in weights_list}
    for tr, va in cv.split(X, y, groups):
        scaler = StandardScaler().fit(X[tr])
        nn = NearestNeighbors(n_neighbors=max(ks), algorithm="brute", n_jobs=-1)
        nn.fit(scaler.transform(X[tr]))
        dist, ind = nn.kneighbors(scaler.transform(X[va]))
        neigh_labels = y[tr][ind]
        for k in ks:
            for w in weights_list:
                pred = knn_vote(neigh_labels[:, :k], dist[:, :k], w)
                m = A.overall_metrics(y[va], pred)
                scores[(k, w)]["f1"].append(m["f1_macro"])
                scores[(k, w)]["acc"].append(m["accuracy"])
    res = pd.DataFrame(
        [
            {
                "param_clf__n_neighbors": k,
                "param_clf__weights": w,
                "params": {"clf__n_neighbors": k, "clf__weights": w},
                "mean_test_f1_macro": np.mean(s["f1"]),
                "std_test_f1_macro": np.std(s["f1"]),
                "mean_test_accuracy": np.mean(s["acc"]),
                "std_test_accuracy": np.std(s["acc"]),
            }
            for (k, w), s in scores.items()
        ]
    )
    res["rank_test_f1_macro"] = res["mean_test_f1_macro"].rank(ascending=False, method="min")
    return res


def cv_rf(data: TEPData, cv, grid: dict, n_trees: int) -> pd.DataFrame:
    # Równoległość wewnątrz lasu (wątki), GridSearchCV sekwencyjnie - bez nadsubskrypcji.
    search = GridSearchCV(
        build_pipeline(make_rf(n_estimators=n_trees, n_jobs=-1)),
        grid,
        cv=cv,
        scoring={"f1_macro": "f1_macro", "accuracy": "accuracy"},
        refit=False,
        n_jobs=1,
        verbose=1,
    )
    search.fit(data.X_train, data.y_train, groups=data.groups_train)
    return pd.DataFrame(search.cv_results_)


def tune(data: TEPData, fast: bool, out: Path) -> dict:
    cv = StratifiedGroupKFold(n_splits=3 if fast else 5, shuffle=True, random_state=SEED)
    grids = param_grids(fast)
    runners = {
        "kNN": lambda: cv_knn(data, cv, grids["kNN"]),
        "RF": lambda: cv_rf(data, cv, grids["RF"], n_trees=50 if fast else 100),
    }
    best, cv_tables = {}, {}
    for name, run in runners.items():
        print(f"\n[CV] {name}: {grids[name]}")
        t0 = time.perf_counter()
        res = run()
        best_idx = int(res["mean_test_f1_macro"].idxmax())
        best[name] = strip_prefix(res.loc[best_idx, "params"])
        cv_tables[name] = res
        keep = [c for c in res.columns if c.startswith(("param_", "mean_test", "std_test",
                                                        "rank_test", "mean_fit"))]
        res[keep].sort_values("rank_test_f1_macro").to_csv(out / f"cv_results_{name}.csv",
                                                          index=False)
        print(f"  najlepsze: {best[name]}  F1_macro(CV)="
              f"{res.loc[best_idx, 'mean_test_f1_macro']:.4f} "
              f"± {res.loc[best_idx, 'std_test_f1_macro']:.4f}  "
              f"[{time.perf_counter() - t0:.0f} s]")

    best_cv = {
        name: {
            "f1_macro_mean": float(t["mean_test_f1_macro"].max()),
            "f1_macro_std": float(t.loc[t["mean_test_f1_macro"].idxmax(), "std_test_f1_macro"]),
            "accuracy_mean": float(t.loc[t["mean_test_f1_macro"].idxmax(), "mean_test_accuracy"]),
        }
        for name, t in cv_tables.items()
    }
    with (out / "best_params.json").open("w", encoding="utf-8") as f:
        json.dump({"params": best, "cv": best_cv}, f, indent=4, default=str)

    P.plot_knn_tuning(cv_tables["kNN"], best["kNN"]["n_neighbors"], out / "cv_knn.png")
    P.plot_rf_tuning(cv_tables["RF"], out / "cv_rf.png")
    return {"params": best, "cv": best_cv}


def load_best(out: Path) -> dict:
    path = out / "best_params.json"
    if not path.exists():
        raise FileNotFoundError(f"Brak {path} - uruchom bez --skip-tuning.")
    with path.open(encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------------------------
# 3. Uczenie i ocena
# --------------------------------------------------------------------------------------
def fit_predict(pipe, data: TEPData, X_test: pd.DataFrame) -> dict:
    t0 = time.perf_counter()
    pipe.fit(data.X_train, data.y_train)
    t1 = time.perf_counter()
    proba = pipe.predict_proba(X_test)
    t2 = time.perf_counter()
    pred = pipe.classes_[proba.argmax(axis=1)]
    return {"pipe": pipe, "pred": pred, "proba": proba, "fit_time_s": t1 - t0,
            "predict_time_s": t2 - t1}


def evaluate(name: str, res: dict, y_eval, eval_mask) -> tuple[dict, pd.DataFrame]:
    pred = res["pred"][eval_mask]
    row = {"model": name, **A.overall_metrics(y_eval, pred),
           "fit_time_s": res["fit_time_s"], "predict_time_s": res["predict_time_s"]}
    pc = A.per_class_metrics(y_eval, pred).reset_index()
    pc.insert(0, "model", name)
    return row, pc


# --------------------------------------------------------------------------------------
# 6. Wpływ PCA
# --------------------------------------------------------------------------------------
def pca_sweep(data: TEPData, models: dict, n_list: list[int]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    X_eval = data.test_eval[data.feature_cols]
    y_eval = data.test_eval[LABEL_COL].to_numpy()
    rows, per_class, preds = [], [], {}
    for n in n_list:
        for name, factory in models.items():
            pipe = build_pipeline(factory(), pca=n)
            t0 = time.perf_counter()
            pipe.fit(data.X_train, data.y_train)
            t1 = time.perf_counter()
            pred = pipe.predict(X_eval)
            t2 = time.perf_counter()
            m = A.overall_metrics(y_eval, pred)
            rows.append({"model": name, "n_components": n, **m,
                         "fit_time_s": t1 - t0, "predict_time_s": t2 - t1})
            pc = A.per_class_metrics(y_eval, pred).reset_index()
            pc.insert(0, "n_components", n)
            pc.insert(0, "model", name)
            per_class.append(pc)
            preds[(name, n)] = pred
            print(f"  PCA n={n:>2}  {name:<3}  acc={m['accuracy']:.4f}  "
                  f"F1={m['f1_macro']:.4f}  [{t2 - t0:.1f} s]")
    return pd.DataFrame(rows), pd.concat(per_class, ignore_index=True), preds


def decision_regions(data: TEPData, models: dict, out: Path) -> None:
    scaler = StandardScaler().fit(data.X_train)
    pca = PCA(n_components=2, random_state=SEED).fit(scaler.transform(data.X_train))
    Z_train = pca.transform(scaler.transform(data.X_train))
    test_eval = data.test_eval
    Z_test = pca.transform(scaler.transform(test_eval[data.feature_cols]))
    fitted = {name: factory().fit(Z_train, data.y_train) for name, factory in models.items()}
    P.plot_decision_regions_2d(fitted, Z_train, data.y_train, Z_test,
                               test_eval[LABEL_COL].to_numpy(), out / "pca_decision_regions_2d.png")


# --------------------------------------------------------------------------------------
# Główna funkcja
# --------------------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fast", action="store_true", help="mała siatka i mniej drzew (test kodu)")
    parser.add_argument("--skip-tuning", action="store_true",
                        help="użyj hiperparametrów z best_params.json")
    parser.add_argument("--pca-model", type=Path, default=None,
                        help="gotowy model PCA (.joblib) dopasowany na ustandaryzowanym train")
    parser.add_argument("--pre-fault", choices=["drop", "relabel"], default="drop",
                        help="próbki sprzed awarii w przebiegach awaryjnych")
    parser.add_argument("--out", type=Path, default=Path("results/stage4"))
    args = parser.parse_args()

    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    n_trees = 100 if args.fast else 300

    # ---------- 1. Dane ----------
    data = prepare_data(pre_fault=args.pre_fault)
    test, test_eval = data.test, data.test_eval
    eval_mask = test[EVAL_COL].to_numpy()
    y_eval = test_eval[LABEL_COL].to_numpy()
    print(f"\nZmienne: {len(data.feature_cols)} | usunięte stałe: {data.dropped_constant or 'brak'}")
    print(f"Train (uczenie): {data.train.shape} | test: {test.shape}, ocena na {eval_mask.sum()}")

    classes_table = pd.DataFrame(
        {
            "class": [CLASS_LABELS[c] for c in CLASSES],
            "faultNumber": CLASSES,
            "opis": [CLASS_DESCRIPTIONS[c] for c in CLASSES],
            "train_runs": data.train.groupby(LABEL_COL)[RUN_ID_COL].nunique().reindex(CLASSES).values,
            "train_samples": data.train[LABEL_COL].value_counts().reindex(CLASSES).values,
            "test_samples_eval": test_eval[LABEL_COL].value_counts().reindex(CLASSES).values,
        }
    )
    classes_table.to_csv(out / "classes_used.csv", index=False)
    print(classes_table.to_string(index=False))

    # ---------- 2. Hiperparametry ----------
    best = load_best(out) if args.skip_tuning else tune(data, args.fast, out)
    print(f"\nHiperparametry: {best['params']}")
    models = build_models(best["params"], n_trees)

    # ---------- 3. Uczenie i ocena ----------
    X_test = test[data.feature_cols]
    results, summary_rows, per_class = {}, [], []
    for name, factory in models.items():
        print(f"\n[fit] {name}")
        results[name] = fit_predict(build_pipeline(factory()), data, X_test)
        row, pc = evaluate(name, results[name], y_eval, eval_mask)
        row["cv_f1_macro"] = best["cv"][name]["f1_macro_mean"]
        row["cv_f1_macro_std"] = best["cv"][name]["f1_macro_std"]
        row["params"] = json.dumps(best["params"][name], default=str)
        summary_rows.append(row)
        per_class.append(pc)
        print(f"  accuracy={row['accuracy']:.4f}  F1_macro={row['f1_macro']:.4f}  "
              f"fit={row['fit_time_s']:.1f}s  predict={row['predict_time_s']:.1f}s")

        A.confusion_df(y_eval, results[name]["pred"][eval_mask]).to_csv(
            out / f"confusion_counts_{name}.csv")
        A.confusion_df(y_eval, results[name]["pred"][eval_mask], normalize="true").round(4).to_csv(
            out / f"confusion_norm_{name}.csv")

    preds_eval = {n: r["pred"][eval_mask] for n, r in results.items()}
    P.plot_confusion_pair(
        {n: A.confusion_df(y_eval, p, normalize="true") for n, p in preds_eval.items()},
        out / "confusion_matrices.png",
        "Macierze pomyłek (zbiór testowy, % wiersza = recall na przekątnej)",
    )

    # ---------- 4. Analiza błędów ----------
    confusions = pd.concat(
        [A.top_confusions(y_eval, p, n=10).assign(model=n) for n, p in preds_eval.items()]
    )
    confusions.to_csv(out / "top_confusions.csv", index=False)
    print("\nNajczęstsze pomyłki:\n", confusions.round(2).to_string(index=False))

    rvt = {n: A.recall_vs_time(test_eval, p) for n, p in preds_eval.items()}
    pd.concat(rvt, axis=1).round(4).to_csv(out / "recall_vs_time.csv")
    P.plot_recall_vs_time(rvt, out / "recall_vs_time.png")

    per_run = pd.concat([A.per_run_accuracy(test_eval, p).assign(model=n)
                         for n, p in preds_eval.items()])
    per_run.to_csv(out / "per_run_accuracy.csv", index=False)
    per_run.groupby(["model", "class"])["accuracy"].describe().round(4).to_csv(
        out / "per_run_accuracy_summary.csv")
    P.plot_per_run_accuracy(per_run, out / "per_run_accuracy.png")

    agreement = A.model_agreement(y_eval, preds_eval["kNN"], preds_eval["RF"])
    agreement.round(2).to_csv(out / "model_agreement.csv")
    P.plot_agreement(agreement, out / "model_agreement.png")

    conf = {n: A.confidence_table(y_eval, preds_eval[n], r["proba"][eval_mask])
            for n, r in results.items()}
    pd.concat({n: c.groupby("correct")["confidence"].describe() for n, c in conf.items()}).round(4) \
        .to_csv(out / "confidence_summary.csv")
    P.plot_confidence(conf, out / "confidence.png")

    pre_onset = pd.concat({n: A.pre_onset_behaviour(test, r["pred"]) for n, r in results.items()})
    pre_onset.round(2).to_csv(out / "pre_onset_predictions.csv")
    print("\nPredykcje przed wprowadzeniem awarii [%]:\n", pre_onset.round(1))

    example_runs = {c: int(test.loc[test["faultNumber"] == c, RUN_ID_COL].iloc[0]) for c in CLASSES}
    P.plot_prediction_timelines(test, {n: r["pred"] for n, r in results.items()}, example_runs,
                                out / "prediction_timelines.png")

    pd.DataFrame({
        RUN_ID_COL: test[RUN_ID_COL], "faultNumber": test["faultNumber"],
        "sample": test["sample"], LABEL_COL: test[LABEL_COL], EVAL_COL: test[EVAL_COL],
        **{f"pred_{n}": r["pred"] for n, r in results.items()},
    }).to_csv(out / "predictions_test.csv", index=False)

    # ---------- 5. Ważność zmiennych (RF) ----------
    print("\n[RF] ważność zmiennych")
    rf_pipe = results["RF"]["pipe"]
    rng = np.random.default_rng(SEED)
    sub = np.concatenate([rng.choice(np.flatnonzero(y_eval == c), 2000, replace=False)
                          for c in CLASSES])
    perm = permutation_importance(rf_pipe, test_eval[data.feature_cols].iloc[sub], y_eval[sub],
                                  scoring="f1_macro", n_repeats=3 if args.fast else 5,
                                  random_state=SEED, n_jobs=1)
    importance = pd.DataFrame(
        {
            "impurity": rf_pipe.named_steps["clf"].feature_importances_,
            "permutation_mean": perm.importances_mean,
            "permutation_std": perm.importances_std,
        },
        index=pd.Index(data.feature_cols, name="feature"),
    ).sort_values("permutation_mean", ascending=False)
    importance.round(5).to_csv(out / "rf_feature_importance.csv")
    P.plot_feature_importance(importance, out / "rf_feature_importance.png")
    print(importance.head(10).round(4))

    # kNN na podzbiorze zmiennych o największej ważności impurity (wyznaczonej na train).
    print("\n[kNN] podzbiory zmiennych wg ważności RF")
    ranked = importance.sort_values("impurity", ascending=False).index.tolist()
    n_feat = len(data.feature_cols)
    fs_rows = []
    for k in [3, 5, 7, 10, 15, 20, 30, n_feat]:
        cols = ranked[:k]
        pipe = build_pipeline(models["kNN"]()).fit(data.train[cols], data.y_train)
        pred = pipe.predict(test_eval[cols])
        fs_rows.append({"n_features": k, "features": ",".join(cols),
                        **A.overall_metrics(y_eval, pred),
                        **{f"f1_{c}": v for c, v in A.per_class_metrics(y_eval, pred)["f1"].items()}})
        print(f"  top-{k:>2}: F1_macro={fs_rows[-1]['f1_macro']:.4f}")
    feature_subsets = pd.DataFrame(fs_rows)
    feature_subsets.round(5).to_csv(out / "knn_feature_subsets.csv", index=False)
    rf_f1 = next(r["f1_macro"] for r in summary_rows if r["model"] == "RF")
    P.plot_knn_feature_subsets(feature_subsets, rf_f1, out / "knn_feature_subsets.png")

    # ---------- 6. Wpływ PCA ----------
    print("\n[PCA] wpływ liczby składowych")
    cumvar = explained_variance_curve(data.X_train)
    thresholds = {t: n_components_for(cumvar, t) for t in VARIANCE_THRESHOLDS}
    print(f"  składowe dla progów wariancji: {thresholds}")
    base = [2, 5, 10, 20, 30, n_feat] if args.fast else [2, 5, 10, 15, 20, 25, 30, n_feat]
    n_list = sorted(set(base) | set(thresholds.values()))
    sweep, sweep_pc, sweep_preds = pca_sweep(data, models, n_list)
    sweep["explained_variance"] = sweep["n_components"].map(lambda n: cumvar[n - 1])
    sweep.round(5).to_csv(out / "pca_sweep.csv", index=False)
    sweep_pc.round(5).to_csv(out / "pca_sweep_per_class.csv", index=False)
    with (out / "pca_thresholds.json").open("w", encoding="utf-8") as f:
        json.dump({f"{int(t * 100)}%": n for t, n in thresholds.items()}, f, indent=4)
    P.plot_pca_impact(sweep, cumvar, thresholds, out / "pca_impact.png", n_feat)
    P.plot_pca_per_class(sweep_pc, out / "pca_impact_per_class.png")

    n80 = thresholds[0.80]
    P.plot_confusion_pair(
        {
            **{f"{n} – bez PCA ({n_feat} zmiennych)": A.confusion_df(y_eval, p, "true")
               for n, p in preds_eval.items()},
            **{f"{n} – PCA {n80} skł. (80% war.)": A.confusion_df(y_eval, sweep_preds[(n, n80)], "true")
               for n in models},
        },
        out / "confusion_pca80_vs_raw.png",
        "Wpływ PCA (80% wariancji) na macierze pomyłek",
    )
    for name in models:
        row = sweep[(sweep["model"] == name) & (sweep["n_components"] == n80)].iloc[0].to_dict()
        row["model"] = f"{name} + PCA({n80})"
        summary_rows.append(row)
        pc = sweep_pc[(sweep_pc["model"] == name) & (sweep_pc["n_components"] == n80)].drop(
            columns="n_components").assign(model=row["model"])
        per_class.append(pc)

    decision_regions(data, models, out)

    # ---------- 7. Gotowy model PCA (np. od drugiej osoby z pary) ----------
    if args.pca_model is not None:
        print(f"\n[PCA zewnętrzne] {args.pca_model}")
        ext_preds = {}
        for name, factory in models.items():
            res = fit_predict(build_pipeline(factory(), pca=args.pca_model), data, X_test)
            n_comp = res["pipe"].named_steps["pca"].n_components_
            label = f"{name} + PCA ext({n_comp})"
            row, pc = evaluate(label, res, y_eval, eval_mask)
            summary_rows.append(row)
            per_class.append(pc)
            ext_preds[label] = res["pred"][eval_mask]
            print(f"  {label}: accuracy={row['accuracy']:.4f}  F1_macro={row['f1_macro']:.4f}")
        P.plot_confusion_pair({n: A.confusion_df(y_eval, p, "true") for n, p in ext_preds.items()},
                              out / "confusion_pca_external.png",
                              "Macierze pomyłek – przestrzeń zewnętrznego modelu PCA")

    # ---------- 8. Wygładzanie predykcji w czasie ----------
    smooth_rows = []
    for w in [1, 3, 5, 10, 20, 40]:
        for name, r in results.items():
            sm = A.smooth_predictions(test, r["pred"], w)[eval_mask]
            smooth_rows.append({"model": name, "window": w, **A.overall_metrics(y_eval, sm)})
    smoothing = pd.DataFrame(smooth_rows)
    smoothing.round(5).to_csv(out / "temporal_smoothing.csv", index=False)
    P.plot_smoothing(smoothing, out / "temporal_smoothing.png")

    # ---------- Podsumowanie ----------
    summary = pd.DataFrame(summary_rows)
    cols = ["model", "accuracy", "balanced_accuracy", "precision_macro", "recall_macro",
            "f1_macro", "f1_weighted", "fit_time_s", "predict_time_s"]
    summary = summary[cols + [c for c in summary.columns if c not in cols]]
    summary.round(5).to_csv(out / "metrics_summary.csv", index=False)
    per_class_all = pd.concat(per_class, ignore_index=True)
    per_class_all.round(5).to_csv(out / "metrics_per_class.csv", index=False)
    per_class_all.pivot(index="class", columns="model", values=["precision", "recall", "f1"]) \
        .reindex([CLASS_LABELS[c] for c in CLASSES]).round(4).to_csv(out / "metrics_per_class_wide.csv")

    P.plot_overall_comparison(summary, out / "metrics_overall.png")
    P.plot_per_class_comparison(per_class_all, out / "metrics_per_class.png")

    print("\n=== Podsumowanie (test) ===")
    print(summary[cols].round(4).to_string(index=False))
    print(f"\nWyniki zapisano w: {out}")


if __name__ == "__main__":
    main()
