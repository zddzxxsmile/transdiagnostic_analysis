#!/usr/bin/env python3
"""
Example:

!python codes_figure2.py \
  --basic_csv Basic_Demos.csv \
  --micro_csv Features_F3.csv \
  --phenotype_csv phenotype.csv \
  --outdir figure2


"""

from __future__ import annotations

import argparse
import math
import os
import re
import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

os.environ.pop("MPLBACKEND", None)
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from scipy.stats import chi2
import statsmodels.api as sm
from statsmodels.gam.api import BSplines, GLMGam
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

BAND_CODE_TO_NAME = {
    "14": "delta",
    "48": "theta",
    "812": "alpha",
    "1330": "beta",
    "3045": "gamma",
    "145": "broadband",
}
BAND_ORDER = ["14", "48", "812", "1330", "3045", "145"]
METRIC_ORDER = [
    "Coverage",
    "Occurrence",
    "Duration mean",
    "Duration CV",
    "Repeats mean",
    "Repeats CV",
    "Entropy",
    "Peak power",
    "Peak frequency",
]
METRIC_UNITS = {
    "Coverage": None,
    "Occurrence": "Hz",
    "Duration mean": "ms",
    "Duration CV": None,
    "Repeats mean": None,
    "Repeats CV": None,
    "Entropy": "bits",
    "Peak power": "dB",
    "Peak frequency": "Hz",
}

def extract_subject_id_from_basic(x: object) -> str | float:
    if pd.isna(x):
        return np.nan
    m = re.search(r"(NDAR[A-Z0-9]+)", str(x))
    return m.group(1) if m else np.nan

def extract_subject_id_from_micro(x: object) -> str | float:
    if pd.isna(x):
        return np.nan
    m = re.search(r"sub-(NDAR[A-Z0-9]+)_", str(x))
    if m:
        return m.group(1)
    m = re.search(r"(NDAR[A-Z0-9]+)", str(x))
    return m.group(1) if m else np.nan

def extract_subject_id_generic(x: object) -> str | float:
    if pd.isna(x):
        return np.nan
    m = re.search(r"(NDAR[A-Z0-9]+)", str(x))
    return m.group(1) if m else np.nan

def map_sex_value(x: object) -> str | float:
    if pd.isna(x):
        return np.nan
    s = str(x).strip().lower()
    if s in {"0", "0.0", "m", "male"}:
        return "male"
    if s in {"1", "1.0", "f", "female"}:
        return "female"
    return np.nan

def sanitize_site_value(x: object) -> str | float:
    if pd.isna(x):
        return np.nan
    s = str(x).strip()
    if s == "":
        return np.nan
    try:
        return f"site_{int(float(s))}"
    except Exception:
        return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")

def clean_metric_name(metric_raw: str) -> str:
    mapping = {
        "Global_Coverage": "Coverage",
        "Global_Frequency": "Occurrence",
        "Global_Duration_Mean": "Duration mean",
        "Global_Duration_CV": "Duration CV",
        "Global_Repeats_Mean": "Repeats mean",
        "Global_Repeats_CV": "Repeats CV",
        "Coverage_Shannon_Entropy": "Entropy",
        "PP": "Peak power",
        "CF": "Peak frequency",
    }
    return mapping.get(metric_raw, metric_raw.replace("_", " "))

def parse_feature_name(feature: str) -> Tuple[str, str]:
    feature = str(feature)
    if feature.startswith("Multimer_"):
        parts = feature.split("_")
        state = parts[-1]
        metric_raw = "_".join(parts[1:-1])
    elif feature.startswith("PP_") or feature.startswith("CF_"):
        metric_raw, state = feature.split("_", 1)
    else:
        raise ValueError(f"Unrecognized EEG feature name: {feature}")
    if state not in BAND_CODE_TO_NAME:
        raise ValueError(f"Unrecognized band code in feature name: {feature}")
    return clean_metric_name(metric_raw), state

def get_eeg_feature_columns(df: pd.DataFrame) -> List[str]:
    out = []
    for col in df.columns:
        try:
            parse_feature_name(col)
        except Exception:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            out.append(col)
    return sorted(out, key=lambda c: (METRIC_ORDER.index(parse_feature_name(c)[0]), BAND_ORDER.index(parse_feature_name(c)[1])))

def band_name(state: str) -> str:
    return BAND_CODE_TO_NAME.get(str(state), str(state))

def nice_feature_label(feature: str) -> str:
    metric, state = parse_feature_name(feature)
    metric_lc = metric.lower().replace(" cv", " CV")
    unit = METRIC_UNITS.get(metric)
    label = f"{band_name(state)} {metric_lc}"
    if unit:
        label += f" ({unit})"
    return label

def nice_feature_label_compact(feature: str, max_singleline_chars: int = 14) -> str:
    label = nice_feature_label(feature)
    if " " in label and len(label) > max_singleline_chars:
        band, rest = label.split(" ", 1)
        return f"{band}\n{rest}"
    return label

def cm_to_inch(x_cm: float) -> float:
    return x_cm / 2.54

def standardize_series(x: pd.Series) -> pd.Series:
    sd = x.std(ddof=0)
    if pd.isna(sd) or sd == 0:
        return x * 0.0
    return (x - x.mean()) / sd

def format_pvalue_for_plot(p: float) -> str:
    if pd.isna(p):
        return "NA"
    p = float(p)
    if p == 0:
        return r"$<10^{-300}$"
    if p < 1e-3:
        exp = int(np.floor(np.log10(abs(p))))
        mant = p / (10 ** exp)
        return rf"${mant:.2f}\times10^{{{exp}}}$"
    return f"{p:.3f}"

def set_publication_style(base_fontsize: float = 9.0) -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": base_fontsize,
        "axes.titlesize": base_fontsize,
        "axes.labelsize": base_fontsize,
        "xtick.labelsize": base_fontsize,
        "ytick.labelsize": base_fontsize,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "mathtext.default": "regular",
    })

def add_panel_letter(ax, letter: str, x: float = -0.22, y: float = 1.08) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=12, fontweight="bold", va="bottom", ha="left")

def prepare_demographics(
    basic_csv: str,
    micro_csv: str,
    phenotype_csv: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, int], List[str]]:
    basic = pd.read_csv(basic_csv, low_memory=False)
    micro = pd.read_csv(micro_csv, low_memory=False)
    phenotype = pd.read_csv(phenotype_csv, low_memory=False) if phenotype_csv else None

    if "Identifiers" not in basic.columns:
        raise ValueError("Basic_Demos CSV must contain 'Identifiers'.")
    if "FileName" not in micro.columns:
        raise ValueError("Microstate feature CSV must contain 'FileName'.")

    basic = basic.copy()
    micro = micro.copy()
    basic["subject_id"] = basic["Identifiers"].apply(extract_subject_id_from_basic)
    micro["subject_id"] = micro["FileName"].apply(extract_subject_id_from_micro)
    if micro["subject_id"].isna().any():
        raise ValueError("Some microstate feature rows could not be parsed into subject IDs.")

    required = ["Basic_Demos,Age", "Basic_Demos,Sex"]
    missing = [c for c in required if c not in basic.columns]
    if missing:
        raise ValueError(f"Basic_Demos is missing required columns: {missing}")
    if "Basic_Demos,Study_Site" not in basic.columns:
        basic["Basic_Demos,Study_Site"] = np.nan

    demo = basic[["subject_id", "Basic_Demos,Age", "Basic_Demos,Sex", "Basic_Demos,Study_Site"]].dropna(subset=["subject_id"]).drop_duplicates("subject_id")
    demo = demo.rename(columns={
        "Basic_Demos,Age": "age_basic",
        "Basic_Demos,Sex": "sex_basic_raw",
        "Basic_Demos,Study_Site": "site_raw",
    })
    demo["age_basic"] = pd.to_numeric(demo["age_basic"], errors="coerce")
    demo["sex_basic"] = demo["sex_basic_raw"].apply(map_sex_value)
    demo["site_label"] = demo["site_raw"].apply(sanitize_site_value)

    if phenotype is not None:
        if "ID" not in phenotype.columns or "age" not in phenotype.columns or "sex" not in phenotype.columns:
            raise ValueError("phenotype_csv must contain 'ID', 'age', and 'sex'.")
        ph = phenotype[["ID", "age", "sex"]].copy()
        ph["subject_id"] = ph["ID"].apply(extract_subject_id_generic)
        ph = ph.dropna(subset=["subject_id"]).drop_duplicates("subject_id")
        ph["age_pheno"] = pd.to_numeric(ph["age"], errors="coerce")
        ph["sex_pheno"] = ph["sex"].apply(map_sex_value)
        ph = ph[["subject_id", "age_pheno", "sex_pheno"]]
    else:
        ph = pd.DataFrame(columns=["subject_id", "age_pheno", "sex_pheno"])

    subject_demo = micro[["subject_id"]].drop_duplicates().merge(demo, on="subject_id", how="left").merge(ph, on="subject_id", how="left")
    subject_demo["age"] = subject_demo["age_basic"].combine_first(subject_demo["age_pheno"])
    subject_demo["sex_label"] = subject_demo["sex_basic"].combine_first(subject_demo["sex_pheno"])
    source = np.full(subject_demo.shape[0], "missing", dtype=object)
    basic_ok = subject_demo["age_basic"].notna() & subject_demo["sex_basic"].notna()
    pheno_ok = subject_demo["age_pheno"].notna() & subject_demo["sex_pheno"].notna()
    source[basic_ok.to_numpy()] = "basic_demos"
    source[(~basic_ok & pheno_ok).to_numpy()] = "phenotype_fallback"
    subject_demo["demographic_source"] = source

    feature_cols = get_eeg_feature_columns(micro)
    if not feature_cols:
        raise ValueError("No EEG microstate multimer feature columns were detected.")
    for col in feature_cols:
        micro[col] = pd.to_numeric(micro[col], errors="coerce")

    merged = micro.merge(
        subject_demo[["subject_id", "age", "sex_label", "site_label", "demographic_source"]],
        on="subject_id",
        how="left",
    )
    summary = {
        "micro_n": int(subject_demo.shape[0]),
        "age_sex_available_n": int((subject_demo["age"].notna() & subject_demo["sex_label"].notna()).sum()),
        "known_site_n": int(subject_demo["site_label"].notna().sum()),
        "phenotype_fallback_n": int((subject_demo["demographic_source"] == "phenotype_fallback").sum()),
        "n_features": int(len(feature_cols)),
    }
    return merged, subject_demo, summary, feature_cols

def build_linear_exog(
    df: pd.DataFrame,
    use_site: bool,
    include_age: bool = False,
    columns: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["const"] = 1.0
    if include_age:
        out["age"] = pd.to_numeric(df["age"], errors="coerce").astype(float)
    sex_dummies = pd.get_dummies(df["sex"], prefix="sex", drop_first=True, dtype=float)
    out = pd.concat([out, sex_dummies], axis=1)
    if use_site:
        site_dummies = pd.get_dummies(df["site"], prefix="site", drop_first=True, dtype=float)
        out = pd.concat([out, site_dummies], axis=1)
    out = out.astype(float)
    if columns is not None:
        for col in columns:
            if col not in out.columns:
                out[col] = 0.0
        out = out[list(columns)]
    return out

def fit_penalized_gam(y: pd.Series, age: pd.Series, exog_linear: pd.DataFrame, basis_df: int, alpha_grid: np.ndarray):
    age_df = pd.DataFrame({"age": pd.to_numeric(age, errors="coerce").astype(float)})
    bs = BSplines(age_df, df=[basis_df], degree=[3])
    best_res, best_alpha, best_gcv, best_aic = None, None, np.inf, np.inf
    for alpha in alpha_grid:
        model = GLMGam(
            y.astype(float),
            exog=exog_linear.astype(float),
            smoother=bs,
            alpha=[float(alpha)],
            family=sm.families.Gaussian(),
        )
        res = model.fit(cov_type="HC3")
        gcv = float(res.gcv) if np.isfinite(res.gcv) else np.inf
        aic = float(res.aic) if np.isfinite(res.aic) else np.inf
        if (gcv < best_gcv) or (math.isclose(gcv, best_gcv) and aic < best_aic):
            best_res, best_alpha, best_gcv, best_aic = res, float(alpha), gcv, aic
    if best_res is None:
        raise RuntimeError("GAM fitting failed for all alpha values.")
    edf = float(np.asarray(best_res.edf[best_res.model.k_exog_linear:]).sum())
    return best_res, best_alpha, edf

@dataclass
class GAMBundle:
    result: object
    use_site: bool
    exog_columns: List[str]
    alpha: float
    edf_smooth: float

def extract_pvalue(x: object) -> float:
    arr = np.asarray(x).astype(float).ravel()
    return float(arr[0]) if arr.size else np.nan

def average_prediction_and_ci(bundle: GAMBundle, covariates: pd.DataFrame, age_grid: np.ndarray):
    grouped = covariates.copy().value_counts(dropna=False).rename("n").reset_index()
    grouped["weight"] = grouped["n"] / grouped["n"].sum()
    base_df = grouped.drop(columns=["n", "weight"])
    weights = grouped["weight"].to_numpy()

    params = np.asarray(bundle.result.params).astype(float)
    cov = np.asarray(bundle.result.cov_params()).astype(float)
    pred, lower, upper = [], [], []
    for age in age_grid:
        new_df = base_df.copy()
        new_df["age"] = age
        exog_linear = build_linear_exog(new_df, use_site=bundle.use_site, include_age=False, columns=bundle.exog_columns)
        ex, _ = bundle.result._tranform_predict_exog(exog=exog_linear, exog_smooth=new_df[["age"]], transform=True)
        ex = np.asarray(ex).astype(float)
        xbar = np.average(ex, axis=0, weights=weights)
        mu = float(xbar @ params)
        se = math.sqrt(max(float(xbar @ cov @ xbar), 0.0))
        pred.append(mu)
        lower.append(mu - 1.96 * se)
        upper.append(mu + 1.96 * se)
    return np.asarray(pred), np.asarray(lower), np.asarray(upper)

def fit_one_feature(data: pd.DataFrame, feature: str, basis_df: int, alpha_grid: np.ndarray, use_site: bool, analysis_name: str):
    keep = [feature, "age", "sex_label"] + (["site_label"] if use_site else [])
    d = data[keep].dropna().copy().rename(columns={feature: "y", "sex_label": "sex", "site_label": "site"})
    if d.shape[0] < 50:
        raise ValueError(f"Too few observations: n={d.shape[0]}")
    d["y"] = pd.to_numeric(d["y"], errors="coerce")
    d = d.dropna(subset=["y", "age"]).copy()
    if d["y"].std(ddof=0) == 0 or pd.isna(d["y"].std(ddof=0)):
        raise ValueError("Feature has zero variance.")
    d["y_z"] = standardize_series(d["y"])

    x_null = build_linear_exog(d, use_site=use_site, include_age=False)
    x_linear = build_linear_exog(d, use_site=use_site, include_age=True)
    linear = sm.OLS(d["y"].astype(float), x_linear.astype(float)).fit(cov_type="HC3")
    linear_z = sm.OLS(d["y_z"].astype(float), x_linear.astype(float)).fit(cov_type="HC3")

    gam_res, alpha_best, edf_smooth = fit_penalized_gam(d["y"], d["age"], x_null, basis_df, alpha_grid)
    try:
        p_age = extract_pvalue(gam_res.test_significance(0).pvalue)
    except Exception:
        p_age = np.nan
    p_linear = float(linear.pvalues.get("age", np.nan))

    ll_gain = float(gam_res.llf - linear.llf)
    df_nl = float(edf_smooth - 1.0)
    if np.isfinite(ll_gain) and ll_gain > 0 and np.isfinite(df_nl) and df_nl > 0.05:
        p_nl = float(chi2.sf(2.0 * ll_gain, df_nl))
    else:
        p_nl = 1.0

    age_min, age_max = float(d["age"].min()), float(d["age"].max())
    cov_df = d[["sex", "site"]].copy() if use_site else d[["sex"]].copy()
    bundle = GAMBundle(gam_res, use_site, x_null.columns.tolist(), alpha_best, edf_smooth)
    preds, _, _ = average_prediction_and_ci(bundle, cov_df, np.array([age_min, age_max]))
    delta_pred = float(preds[1] - preds[0])
    sd_y = float(d["y"].std(ddof=0))

    fitted = np.asarray(gam_res.fittedvalues).astype(float)
    y = d["y"].to_numpy(dtype=float)
    sst = float(np.sum((y - y.mean()) ** 2))
    sse = float(np.sum((y - fitted) ** 2))
    r2_gam = 1.0 - sse / sst if sst > 0 else np.nan
    metric, state = parse_feature_name(feature)
    result = {
        "feature": feature,
        "metric": metric,
        "state": state,
        "analysis": analysis_name,
        "n": int(d.shape[0]),
        "p_linear_vs_null": p_linear,
        "p_age_overall": p_age,
        "p_nonlinear": p_nl,
        "aic_linear": float(linear.aic),
        "aic_gam": float(gam_res.aic),
        "r2_linear": float(linear.rsquared),
        "r2_gam": float(r2_gam),
        "beta_age_linear": float(linear.params.get("age", np.nan)),
        "beta_age_linear_stdY": float(linear_z.params.get("age", np.nan)),
        "alpha_gam": float(alpha_best),
        "edf_age_smooth": float(edf_smooth),
        "gcv_gam": float(gam_res.gcv),
        "age_min": age_min,
        "age_max": age_max,
        "pred_min_age": float(preds[0]),
        "pred_max_age": float(preds[1]),
        "delta_pred": delta_pred,
        "delta_pred_stdY": delta_pred / sd_y if sd_y > 0 else np.nan,
    }
    return result, bundle

def run_feature_set(data: pd.DataFrame, feature_cols: Sequence[str], basis_df: int, alpha_grid: np.ndarray, use_site: bool, analysis_name: str):
    rows, models, skipped = [], {}, []
    for feature in feature_cols:
        try:
            res, model = fit_one_feature(data, feature, basis_df, alpha_grid, use_site, analysis_name)
            rows.append(res)
            models[feature] = model
        except Exception as exc:
            skipped.append({"feature": feature, "reason": str(exc)})
    results = pd.DataFrame(rows)
    if results.empty:
        raise RuntimeError(f"No features were successfully fitted for {analysis_name}.")
    results["q_age_overall"] = multipletests(results["p_age_overall"], method="fdr_bh")[1]
    results["q_nonlinear"] = multipletests(results["p_nonlinear"], method="fdr_bh")[1]
    results["q_linear_vs_null"] = multipletests(results["p_linear_vs_null"], method="fdr_bh")[1]
    results["delta_aic_gam_minus_linear"] = results["aic_gam"] - results["aic_linear"]
    results["delta_r2_gam_minus_linear"] = results["r2_gam"] - results["r2_linear"]
    results["abs_delta_pred_stdY"] = results["delta_pred_stdY"].abs()
    results = results.sort_values(["q_age_overall", "q_nonlinear", "p_age_overall", "abs_delta_pred_stdY"], ascending=[True, True, True, False]).reset_index(drop=True)
    return results, models, pd.DataFrame(skipped)

def build_heatmap_matrix(results_df: pd.DataFrame):
    col_order = [c for c in BAND_ORDER if c in results_df["state"].astype(str).unique()]
    heat = np.full((len(METRIC_ORDER), len(col_order)), np.nan)
    sig_age = np.zeros_like(heat, dtype=bool)
    sig_nl = np.zeros_like(heat, dtype=bool)
    for _, row in results_df.iterrows():
        if row["metric"] not in METRIC_ORDER or str(row["state"]) not in col_order:
            continue
        i = METRIC_ORDER.index(row["metric"])
        j = col_order.index(str(row["state"]))
        heat[i, j] = row["delta_pred_stdY"]
        sig_age[i, j] = row["q_age_overall"] < 0.05
        sig_nl[i, j] = row["q_nonlinear"] < 0.05
    return heat, sig_age, sig_nl, col_order

def plot_heatmap(ax, results_df: pd.DataFrame, title: str = "Summary across all EEG microstate features"):
    heat, sig_age, sig_nl, col_order = build_heatmap_matrix(results_df)
    vmax = np.nanmax(np.abs(heat))
    vmax = max(vmax, 0.2) if np.isfinite(vmax) else 1.0
    mesh = ax.pcolormesh(
        np.arange(len(col_order) + 1),
        np.arange(len(METRIC_ORDER) + 1),
        np.ma.masked_invalid(heat),
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
        shading="flat",
        edgecolors="white",
        linewidth=0.7,
    )
    ax.set_xlim(0, len(col_order))
    ax.set_ylim(0, len(METRIC_ORDER))
    ax.invert_yaxis()
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks(np.arange(len(col_order)) + 0.5)
    ax.set_xticklabels([band_name(c) for c in col_order], rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticks(np.arange(len(METRIC_ORDER)) + 0.5)
    ax.set_yticklabels(METRIC_ORDER)
    ax.set_title(title, pad=4, fontsize=8.4)
    ax.tick_params(axis="both", length=0)
    for spine in ("top", "right", "left", "bottom"):
        ax.spines[spine].set_visible(False)

    circle_edge = "#2B2B2B"
    diamond_face = "#5B5F97"
    for i in range(len(METRIC_ORDER)):
        for j in range(len(col_order)):
            if np.isnan(heat[i, j]):
                continue
            x, y = j + 0.5, i + 0.5
            if sig_age[i, j]:
                sc = ax.scatter(x, y, s=74, facecolors="none", edgecolors=circle_edge, linewidths=1.1, marker="o", zorder=3)
                sc.set_path_effects([path_effects.withStroke(linewidth=1.5, foreground="white")])
            if sig_nl[i, j]:
                ax.scatter(x, y, s=22, facecolors=diamond_face, edgecolors="white", linewidths=0.4, marker="D", zorder=4)
    legend_items = [
        Line2D([0], [0], marker="o", color="none", markeredgecolor=circle_edge, markerfacecolor="none", markersize=7.0, linewidth=0, label=r"overall $q<0.05$"),
        Line2D([0], [0], marker="D", color="none", markeredgecolor="white", markeredgewidth=0.35, markerfacecolor=diamond_face, markersize=5.0, linewidth=0, label=r"nonlinear $q<0.05$"),
    ]
    return mesh, legend_items

def plot_trajectory(
    ax,
    data: pd.DataFrame,
    feature: str,
    bundle: GAMBundle,
    results_df: pd.DataFrame,
    panel_label: Optional[str] = None,
    compact: bool = False,
    rasterize_scatter: bool = False,
    subsample_n: Optional[int] = None,
):
    row = results_df.loc[results_df["feature"] == feature].iloc[0]
    keep = [feature, "age", "sex_label"] + (["site_label"] if bundle.use_site else [])
    d = data[keep].dropna().copy().rename(columns={feature: "y", "sex_label": "sex", "site_label": "site"})
    age_grid = np.linspace(float(d["age"].min()), float(d["age"].max()), 160)
    cov_df = d[["sex", "site"]].copy() if bundle.use_site else d[["sex"]].copy()
    pred, lower, upper = average_prediction_and_ci(bundle, cov_df, age_grid)
    scatter_df = d.sample(subsample_n, random_state=42) if (subsample_n and d.shape[0] > subsample_n) else d

    ax.scatter(scatter_df["age"], scatter_df["y"], s=3.2, alpha=0.10, color="#5B8FC6", edgecolors="none", zorder=1, rasterized=rasterize_scatter)
    ax.fill_between(age_grid, lower, upper, color="#9EC3EB", alpha=0.42, linewidth=0, zorder=2)
    ax.plot(age_grid, lower, linewidth=0.55, color="#7FA9DA", alpha=0.65, zorder=2)
    ax.plot(age_grid, upper, linewidth=0.55, color="#7FA9DA", alpha=0.65, zorder=2)
    ax.plot(age_grid, pred, linewidth=2.05, color="#1F5A94", zorder=3)

    if panel_label:
        add_panel_letter(ax, panel_label, x=(-0.34 if compact else -0.22), y=1.04)
    if compact:
        ax.set_xlabel("Age (years)", fontsize=7.0, labelpad=1.5)



        ax.set_ylabel(nice_feature_label_compact(feature), rotation=90, labelpad=2, fontsize=7.0)
        ax.tick_params(axis="both", labelsize=6.4, pad=1.0)
        ax.text(0.03, 1.02, "q = " + format_pvalue_for_plot(row["q_age_overall"]), transform=ax.transAxes, va="bottom", ha="left", fontsize=6.6, color="#333333", clip_on=False)
    else:
        ax.set_xlabel("Age (years)")
        ax.set_ylabel(nice_feature_label(feature), rotation=90, labelpad=3)
        ax.text(0.03, 0.97, "q = " + format_pvalue_for_plot(row["q_age_overall"]), transform=ax.transAxes, va="top", ha="left", fontsize=8.0)
    ax.margins(x=0.02)

def select_main_panels(results_df: pd.DataFrame) -> pd.DataFrame:
    results_df = results_df.copy()
    picked = []
    preferred = [("Peak frequency", "812"), ("Duration mean", "145")]
    for metric, state in preferred:
        subset = results_df[(results_df["metric"] == metric) & (results_df["state"].astype(str) == state)]
        if not subset.empty:
            picked.append(subset.sort_values(["q_age_overall", "q_nonlinear", "p_age_overall"]).iloc[0])
    if len(picked) < 2:
        remaining = results_df[results_df["q_age_overall"] < 0.05].sort_values(["q_age_overall", "q_nonlinear", "abs_delta_pred_stdY"], ascending=[True, True, False])
        used = {row["feature"] for row in picked}
        for _, row in remaining.iterrows():
            if row["feature"] not in used:
                picked.append(row)
                used.add(row["feature"])
            if len(picked) == 2:
                break
    out = pd.DataFrame(picked[:2]).reset_index(drop=True)
    out["panel_label"] = list("BC")[: out.shape[0]]
    return out

def save_main_figure(out_prefix: str, data: pd.DataFrame, results_df: pd.DataFrame, models: Dict[str, GAMBundle], panel_df: pd.DataFrame, width_cm: float, height_cm: float):
    set_publication_style(base_fontsize=9.0)
    fig = plt.figure(figsize=(cm_to_inch(width_cm), cm_to_inch(height_cm)), constrained_layout=False)
    ax_heat = fig.add_axes([0.135, 0.315, 0.195, 0.540])
    add_panel_letter(ax_heat, "A", x=-0.55, y=1.15)
    mesh, legend_items = plot_heatmap(ax_heat, results_df)

    fig.canvas.draw()
    heat_bbox = ax_heat.get_position()
    cax = fig.add_axes([heat_bbox.x1 + 0.010, heat_bbox.y0 + 0.05 * heat_bbox.height, 0.011, heat_bbox.height * 0.90])
    cbar = fig.colorbar(mesh, cax=cax)
    cbar.set_label("Age-related change (SD)", fontsize=7.8)
    cbar.ax.tick_params(labelsize=7.2)
    cbar.outline.set_linewidth(0.6)
    fig.legend(handles=legend_items, loc="upper left", bbox_to_anchor=(heat_bbox.x0 - 0.04, 0.985), ncol=2, frameon=False, handletextpad=0.4, columnspacing=1.2, borderaxespad=0.0, fontsize=7.8)

    gs = fig.add_gridspec(1, 2, left=0.450, right=0.985, top=0.780, bottom=0.305, wspace=0.45)
    axes = [fig.add_subplot(gs[0, c]) for c in range(2)]
    for ax, (_, row) in zip(axes, panel_df.iterrows()):
        plot_trajectory(ax, data, row["feature"], models[row["feature"]], results_df, panel_label=row["panel_label"])
    for ax in axes[len(panel_df):]:
        ax.axis("off")

    png_path = f"{out_prefix}.png"
    pdf_path = f"{out_prefix}.pdf"
    fig.savefig(png_path, dpi=500)
    fig.savefig(pdf_path)
    plt.close(fig)
    return png_path, pdf_path

def save_heatmap_only(out_prefix: str, results_df: pd.DataFrame, title: str):
    set_publication_style(base_fontsize=9.0)


    fig = plt.figure(figsize=(cm_to_inch(12.0), cm_to_inch(9.2)), constrained_layout=False)
    ax = fig.add_axes([0.22, 0.24, 0.42, 0.60])
    add_panel_letter(ax, "A", x=-0.55, y=1.12)
    mesh, legend_items = plot_heatmap(ax, results_df, title=title)
    fig.canvas.draw()
    bbox = ax.get_position()
    cax = fig.add_axes([bbox.x1 + 0.030, bbox.y0 + 0.05 * bbox.height, 0.020, bbox.height * 0.90])
    cbar = fig.colorbar(mesh, cax=cax)
    cbar.set_label("Age-related change (SD)", fontsize=8)
    cbar.ax.tick_params(labelsize=7.2)
    cbar.outline.set_linewidth(0.6)
    fig.legend(
        handles=legend_items,
        loc="upper left",
        bbox_to_anchor=(bbox.x0 - 0.02, 0.975),
        ncol=2,
        frameon=False,
        handletextpad=0.4,
        columnspacing=1.2,
        borderaxespad=0.0,
        fontsize=8,
    )
    png_path = f"{out_prefix}.png"
    pdf_path = f"{out_prefix}.pdf"
    fig.savefig(png_path, dpi=500)
    fig.savefig(pdf_path)
    plt.close(fig)
    return png_path, pdf_path

def save_supplementary_trajectories_pdf(
    pdf_path: str,
    data: pd.DataFrame,
    results_df: pd.DataFrame,
    models: Dict[str, GAMBundle],
    exclude_features: Sequence[str] = (),
    ncols: int = 6,
    nrows: int = 5,
    width_cm: float = 18.5,
    height_cm: float = 14.0,
):
    set_publication_style(base_fontsize=7.0)
    feature_list = results_df.loc[results_df["q_age_overall"] < 0.05, "feature"].tolist()
    feature_list = [f for f in feature_list if f not in set(exclude_features)]
    if not feature_list:
        return None

    per_page = ncols * nrows
    with PdfPages(pdf_path) as pdf:
        for start in range(0, len(feature_list), per_page):
            chunk = feature_list[start:start + per_page]
            fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(cm_to_inch(width_cm), cm_to_inch(height_cm)), constrained_layout=False)
            axes = np.atleast_1d(axes).ravel()
            fig.subplots_adjust(left=0.055, right=0.990, top=0.975, bottom=0.065, hspace=0.55, wspace=0.65)
            last_row = (len(chunk) - 1) // ncols
            for idx, (ax, feature) in enumerate(zip(axes, chunk)):
                plot_trajectory(ax, data, feature, models[feature], results_df, compact=True, rasterize_scatter=False, subsample_n=1800)
                if idx // ncols < last_row:
                    ax.set_xlabel("")
            for ax in axes[len(chunk):]:
                ax.axis("off")
            pdf.savefig(fig)
            plt.close(fig)
    return pdf_path

def write_summary(path: str, summary: Dict[str, int], full_results: pd.DataFrame, site_results: pd.DataFrame) -> None:
    lines = [
        "HBN EEG microstate developmental GAM analysis summary",
        f"EEG subjects: {summary['micro_n']}",
        f"Subjects with age and sex: {summary['age_sex_available_n']}",
        f"Subjects with known site: {summary['known_site_n']}",
        f"Features analyzed: {summary['n_features']}",
        f"No-site model: {(full_results['q_age_overall'] < 0.05).sum()} overall age effects; {(full_results['q_nonlinear'] < 0.05).sum()} nonlinear effects.",
        f"Site-adjusted model: {(site_results['q_age_overall'] < 0.05).sum()} overall age effects; {(site_results['q_nonlinear'] < 0.05).sum()} nonlinear effects.",
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

def main() -> None:
    parser = argparse.ArgumentParser(description="Developmental GAM analysis for HBN EEG microstate multimer features")
    parser.add_argument("--basic_csv", required=True)
    parser.add_argument("--micro_csv", required=True)
    parser.add_argument("--phenotype_csv", default=None)
    parser.add_argument("--outdir", default="hbn_developmental_gam_outputs")
    parser.add_argument("--gam_basis_df", type=int, default=12)
    parser.add_argument("--gam_alpha_min_log10", type=float, default=-3.0)
    parser.add_argument("--gam_alpha_max_log10", type=float, default=6.0)
    parser.add_argument("--gam_alpha_grid_n", type=int, default=12)
    parser.add_argument("--figure_width_cm", type=float, default=18.5)
    parser.add_argument("--figure_height_cm", type=float, default=8.5)
    parser.add_argument("--skip_supplementary", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    dir_no = os.path.join(args.outdir, "results_fullsample_nosite")
    dir_site = os.path.join(args.outdir, "results_fullsample_site")
    os.makedirs(dir_no, exist_ok=True)
    os.makedirs(dir_site, exist_ok=True)

    merged, subject_demo, summary, feature_cols = prepare_demographics(args.basic_csv, args.micro_csv, args.phenotype_csv)
    subject_demo.to_csv(os.path.join(args.outdir, "subject_demographics_used.csv"), index=False)

    full_df = merged.dropna(subset=["age", "sex_label"]).copy()
    site_df = merged.dropna(subset=["age", "sex_label", "site_label"]).copy()
    alpha_grid = np.logspace(args.gam_alpha_min_log10, args.gam_alpha_max_log10, args.gam_alpha_grid_n)

    full_results, full_models, full_skipped = run_feature_set(full_df, feature_cols, args.gam_basis_df, alpha_grid, use_site=False, analysis_name="fullsample_nosite")
    site_results, site_models, site_skipped = run_feature_set(site_df, feature_cols, args.gam_basis_df, alpha_grid, use_site=True, analysis_name="fullsample_site")

    full_results.to_csv(os.path.join(dir_no, "age_model_results.csv"), index=False)
    full_results.loc[full_results["q_age_overall"] < 0.05].to_csv(os.path.join(dir_no, "age_model_results_significant.csv"), index=False)
    site_results.to_csv(os.path.join(dir_site, "age_model_results.csv"), index=False)
    site_results.loc[site_results["q_age_overall"] < 0.05].to_csv(os.path.join(dir_site, "age_model_results_significant.csv"), index=False)
    if not full_skipped.empty:
        full_skipped.to_csv(os.path.join(dir_no, "skipped_features.csv"), index=False)
    if not site_skipped.empty:
        site_skipped.to_csv(os.path.join(dir_site, "skipped_features.csv"), index=False)

    main_panel_df = select_main_panels(full_results)
    main_panel_df.to_csv(os.path.join(args.outdir, "main_panel_selection_fullsample_nosite.csv"), index=False)
    main_png, main_pdf = save_main_figure(
        os.path.join(args.outdir, "Figure2_developmental_trajectories_fullsample_nosite"),
        full_df,
        full_results,
        full_models,
        main_panel_df,
        args.figure_width_cm,
        args.figure_height_cm,
    )

    heat_site_png, heat_site_pdf = save_heatmap_only(
        os.path.join(args.outdir, "supplementary_age_heatmap_fullsample_site"),
        site_results,
        title="Site-adjusted summary across all EEG microstate features",
    )

    supp_no, supp_site = None, None
    if not args.skip_supplementary:
        supp_no = save_supplementary_trajectories_pdf(
            os.path.join(args.outdir, "supplementary_significant_trajectories_fullsample_nosite.pdf"),
            full_df,
            full_results,
            full_models,
            exclude_features=main_panel_df["feature"].tolist(),
        )
        supp_site = save_supplementary_trajectories_pdf(
            os.path.join(args.outdir, "supplementary_significant_trajectories_fullsample_site.pdf"),
            site_df,
            site_results,
            site_models,
            exclude_features=(),
        )

    write_summary(os.path.join(args.outdir, "analysis_summary.txt"), summary, full_results, site_results)

    print("Developmental GAM analysis completed.")
    print(f"Main Figure 2 PNG: {main_png}")
    print(f"Main Figure 2 PDF: {main_pdf}")
    print(f"Site-adjusted heatmap PNG: {heat_site_png}")
    print(f"Site-adjusted heatmap PDF: {heat_site_pdf}")
    if supp_no:
        print(f"No-site supplementary trajectories PDF: {supp_no}")
    if supp_site:
        print(f"Site-adjusted supplementary trajectories PDF: {supp_site}")

if __name__ == "__main__":
    main()
