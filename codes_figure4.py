#!/usr/bin/env python3
"""Run:

!python codes_figure4.py \
  --basic_csv Basic_Demos.csv \
  --micro_csv Features_F3.csv \
  --diag_csv Diagnosis_ClinicianConsensus.csv \
  --phenotype_csv phenotype.csv \
  --cgas_csv CGAS.csv \
  --outdir figure4
  
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import warnings
import textwrap
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

os.environ.pop("MPLBACKEND", None)
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
from matplotlib.artist import Artist
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
from matplotlib.transforms import offset_copy
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.gam.api import BSplines, GLMGam
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


ADMIN_NODX_LABELS = {"No Diagnosis Given", "No Diagnosis Given: Incomplete Eval"}
ADHD_LABELS = {
    "ADHD-Inattentive Type",
    "ADHD-Combined Type",
    "ADHD-Hyperactive/Impulsive Type",
    "Other Specified Attention-Deficit/Hyperactivity Disorder",
    "Unspecified Attention-Deficit/Hyperactivity Disorder",
}
BAND_CODE_TO_NAME = {
    "14": "delta",
    "48": "theta",
    "812": "alpha",
    "1330": "beta",
    "3045": "gamma",
    "145": "broadband",
}
BAND_ORDER_CODES = ["14", "48", "812", "1330", "3045", "145"]
BAND_ORDER_NAMES = ["delta", "theta", "alpha", "beta", "gamma", "broadband"]
BAND_COLORS = {
    "delta":     "#2A9D8F",
    "theta":     "#8AC6BD",
    "alpha":     "#B7B7B7",
    "beta":      "#D5AE63",
    "gamma":     "#C77D5E",
    "broadband": "#5B8FC6",
}


CIRCLE_EDGE = "#2B2B2B"
GROUP_COLORS = {
    "HC": "#C9D9E8",
    "ADHD": "#5B8FC6",
    "ADHD+non-ADHD": "#8B78B8",
    "non-ADHD": "#D6A36A",
    "Other / unclassified": "#C7C7C7",
    "No diagnosis consensus row": "#E2E2E2",
}


class ViolinLegendItem(Artist):
    def __init__(self, color: str, label: str):
        super().__init__()
        self.set_label(label)
        self.color = color


class ViolinLegendHandler(HandlerBase):
    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        color = getattr(orig_handle, "color", "#5B8FC6")
        cx = width / 2.0 - xdescent
        cy = height / 2.0 - ydescent
        h = height * 0.95
        w_max = min(width * 0.45, h * 0.45)
        n = 24
        ys = np.linspace(-h / 2.0, h / 2.0, n)
        widths = w_max * np.exp(-(ys / (h * 0.32)) ** 2)
        left = list(zip(cx - widths, cy + ys))
        right = list(zip(cx + widths[::-1], cy + ys[::-1]))
        verts = left + right
        violin = Polygon(
            verts, closed=True, facecolor=color, edgecolor=color,
            alpha=0.62, linewidth=0.8, transform=trans,
        )
        box_w = w_max * 0.5
        box_h = h * 0.30
        box = Polygon(
            [
                (cx - box_w, cy - box_h / 2.0),
                (cx + box_w, cy - box_h / 2.0),
                (cx + box_w, cy + box_h / 2.0),
                (cx - box_w, cy + box_h / 2.0),
            ],
            closed=True, facecolor="white", edgecolor="#333333",
            linewidth=0.7, transform=trans, zorder=3,
        )
        return [violin, box]
PATTERN_COLORS = {
    "Shared (equivalent)": "#2A9D8F",
    "Shared (indeterminate)": "#8AC6BD",
    "ADHD-predominant": "#4C78A8",
    "non-ADHD-predominant": "#DD8452",
    "No robust effect": "#BDBDBD",
}
PATTERN_ORDER = [
    "Shared (equivalent)",
    "Shared (indeterminate)",
    "ADHD-predominant",
    "non-ADHD-predominant",
    "No robust effect",
]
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


def map_sex_value(x: object) -> float:
    if pd.isna(x):
        return np.nan
    s = str(x).strip().lower()
    if s in {"0", "0.0", "m", "male"}:
        return 0.0
    if s in {"1", "1.0", "f", "female"}:
        return 1.0
    return np.nan


def is_adhd_like_label(label: object) -> bool:
    if pd.isna(label):
        return False
    s = str(label).strip()
    if s in ADHD_LABELS:
        return True
    sl = s.lower()
    return sl.startswith("adhd") or ("attention-deficit/hyperactivity disorder" in sl)


def detect_dx_slots(columns: Sequence[str]) -> List[str]:
    slots = sorted({m.group(1) for c in columns for m in [re.search(r",DX_(\d+)$", str(c))] if m})
    if not slots:
        raise ValueError("Could not detect Diagnosis_ClinicianConsensus,DX_XX columns.")
    return slots


def classify_diagnoses(diag: pd.DataFrame) -> pd.DataFrame:
    diag = diag.copy()
    if "Identifiers" not in diag.columns:
        raise ValueError("Diagnosis CSV must contain 'Identifiers'.")
    diag["subject_id"] = diag["Identifiers"].apply(extract_subject_id_generic)
    slots = detect_dx_slots(diag.columns)
    rows = []
    for _, row in diag.iterrows():
        dx_nonblank = []
        current_confirmed_actual = set()
        current_confirmed_adhd_like = set()
        current_confirmed_nonadhd = set()
        incomplete_eval = False
        for slot in slots:
            dx = row.get(f"Diagnosis_ClinicianConsensus,DX_{slot}")
            conf = pd.to_numeric(row.get(f"Diagnosis_ClinicianConsensus,DX_{slot}_Confirmed"), errors="coerce")
            time = pd.to_numeric(row.get(f"Diagnosis_ClinicianConsensus,DX_{slot}_Time"), errors="coerce")
            if pd.isna(dx):
                continue
            dx_str = str(dx).strip()
            if not dx_str:
                continue
            dx_nonblank.append(dx_str)
            if dx_str == "No Diagnosis Given: Incomplete Eval":
                incomplete_eval = True
            if conf == 1 and time == 1 and dx_str not in ADMIN_NODX_LABELS:
                current_confirmed_actual.add(dx_str)
                if is_adhd_like_label(dx_str):
                    current_confirmed_adhd_like.add(dx_str)
                else:
                    current_confirmed_nonadhd.add(dx_str)
        explicit_no_dx = len(dx_nonblank) > 0 and all(x == "No Diagnosis Given" for x in dx_nonblank) and (not incomplete_eval)
        has_adhd = len(current_confirmed_adhd_like) > 0
        has_nonadhd = len(current_confirmed_nonadhd) > 0
        if explicit_no_dx:
            partition_group = "HC"
        elif has_adhd and has_nonadhd:
            partition_group = "ADHD+non-ADHD"
        elif has_adhd and not has_nonadhd:
            partition_group = "ADHD"
        elif has_nonadhd and not has_adhd:
            partition_group = "non-ADHD"
        else:
            partition_group = "Other / unclassified"
        primary_group = partition_group if partition_group in {"HC", "ADHD", "non-ADHD"} else np.nan
        rows.append({
            "subject_id": row["subject_id"],
            "dx_nonblank_labels": " | ".join(dx_nonblank),
            "current_confirmed_actual_labels": " | ".join(sorted(current_confirmed_actual)),
            "current_confirmed_adhd_like_labels": " | ".join(sorted(current_confirmed_adhd_like)),
            "current_confirmed_nonadhd_labels": " | ".join(sorted(current_confirmed_nonadhd)),
            "n_current_confirmed_actual": len(current_confirmed_actual),
            "n_current_confirmed_nonadhd": len(current_confirmed_nonadhd),
            "explicit_no_dx": bool(explicit_no_dx),
            "incomplete_eval": bool(incomplete_eval),
            "adhd_like_any": bool(has_adhd),
            "nonadhd_case": bool(has_nonadhd),
            "partition_group": partition_group,
            "primary_group_exclusive3": primary_group,
        })
    return pd.DataFrame(rows).drop_duplicates("subject_id", keep="first")


def parse_feature_name(feature: str) -> Tuple[str, str, str]:
    feature = str(feature)
    if feature.startswith("Multimer_Global_Coverage_"):
        metric = "Coverage"; state = feature.split("_")[-1]
    elif feature.startswith("Multimer_Global_Frequency_"):
        metric = "Occurrence"; state = feature.split("_")[-1]
    elif feature.startswith("Multimer_Global_Duration_Mean_"):
        metric = "Duration mean"; state = feature.split("_")[-1]
    elif feature.startswith("Multimer_Global_Duration_CV_"):
        metric = "Duration CV"; state = feature.split("_")[-1]
    elif feature.startswith("Multimer_Global_Repeats_Mean_"):
        metric = "Repeats mean"; state = feature.split("_")[-1]
    elif feature.startswith("Multimer_Global_Repeats_CV_"):
        metric = "Repeats CV"; state = feature.split("_")[-1]
    elif feature.startswith("Multimer_Coverage_Shannon_Entropy_"):
        metric = "Entropy"; state = feature.split("_")[-1]
    elif feature.startswith("PP_"):
        metric = "Peak power"; state = feature.split("_")[-1]
    elif feature.startswith("CF_"):
        metric = "Peak frequency"; state = feature.split("_")[-1]
    else:
        raise ValueError(f"Unknown feature name: {feature}")
    band = BAND_CODE_TO_NAME.get(state, state)
    return metric, state, band


def get_eeg_feature_columns(df: pd.DataFrame) -> List[str]:
    cols = []
    for c in df.columns:
        try:
            _, state, _ = parse_feature_name(c)
            if state in BAND_CODE_TO_NAME:
                cols.append(c)
        except Exception:
            pass

    def key(c):
        metric, state, _ = parse_feature_name(c)
        return (METRIC_ORDER.index(metric), BAND_ORDER_CODES.index(state))
    return sorted(cols, key=key)


def load_and_merge(basic_csv: str, micro_csv: str, diag_csv: str, phenotype_csv: str, cgas_csv: Optional[str]) -> Tuple[pd.DataFrame, List[str]]:
    basic = pd.read_csv(basic_csv, low_memory=False)
    micro = pd.read_csv(micro_csv, low_memory=False)
    diag = pd.read_csv(diag_csv, low_memory=False)
    pheno = pd.read_csv(phenotype_csv, low_memory=False)

    if "FileName" not in micro.columns:
        raise ValueError("micro_csv must contain FileName.")
    micro = micro.copy()
    micro["subject_id"] = micro["FileName"].apply(extract_subject_id_from_micro)
    eeg_features = get_eeg_feature_columns(micro)
    if len(eeg_features) == 0:
        raise ValueError("No EEG microstate feature columns were detected.")
    for c in eeg_features:
        micro[c] = pd.to_numeric(micro[c], errors="coerce")


    basic = basic.copy()
    if "Identifiers" not in basic.columns:
        raise ValueError("basic_csv must contain Identifiers.")
    basic["subject_id"] = basic["Identifiers"].apply(extract_subject_id_from_basic)
    age_basic_col = "Basic_Demos,Age" if "Basic_Demos,Age" in basic.columns else None
    sex_basic_col = "Basic_Demos,Sex" if "Basic_Demos,Sex" in basic.columns else None
    site_col = "Basic_Demos,Study_Site" if "Basic_Demos,Study_Site" in basic.columns else None
    demo_cols = ["subject_id"] + [c for c in [age_basic_col, sex_basic_col, site_col] if c is not None]
    demo = basic[demo_cols].dropna(subset=["subject_id"]).drop_duplicates("subject_id", keep="first").copy()
    if age_basic_col: demo["age_basic"] = pd.to_numeric(demo[age_basic_col], errors="coerce")
    else: demo["age_basic"] = np.nan
    if sex_basic_col: demo["sex_basic"] = demo[sex_basic_col].apply(map_sex_value)
    else: demo["sex_basic"] = np.nan
    if site_col: demo["site_label"] = demo[site_col].apply(lambda x: f"site_{int(float(x))}" if pd.notna(x) else np.nan)
    else: demo["site_label"] = np.nan
    demo = demo[["subject_id", "age_basic", "sex_basic", "site_label"]]


    pheno = pheno.copy()
    if "ID" not in pheno.columns:
        raise ValueError("phenotype_csv must contain ID.")
    pheno["subject_id"] = pheno["ID"].apply(extract_subject_id_generic)
    ph_cols = ["subject_id"]
    for c in ["age", "sex", "p_factor", "attention", "internalizing", "externalizing"]:
        if c in pheno.columns:
            ph_cols.append(c)
    ph = pheno[ph_cols].dropna(subset=["subject_id"]).drop_duplicates("subject_id", keep="first").copy()
    if "age" in ph.columns: ph["age_pheno"] = pd.to_numeric(ph["age"], errors="coerce")
    else: ph["age_pheno"] = np.nan
    if "sex" in ph.columns: ph["sex_pheno"] = ph["sex"].apply(map_sex_value)
    else: ph["sex_pheno"] = np.nan
    for c in ["p_factor", "attention", "internalizing", "externalizing"]:
        if c in ph.columns:
            ph[c] = pd.to_numeric(ph[c], errors="coerce")
    keep_ph = ["subject_id", "age_pheno", "sex_pheno"] + [c for c in ["p_factor", "attention", "internalizing", "externalizing"] if c in ph.columns]
    ph = ph[keep_ph]


    class_df = classify_diagnoses(diag)


    merged = micro.merge(demo, on="subject_id", how="left").merge(ph, on="subject_id", how="left").merge(class_df, on="subject_id", how="left")
    merged["age"] = merged["age_basic"].combine_first(merged["age_pheno"])
    merged["sex_female"] = merged["sex_basic"].combine_first(merged["sex_pheno"])
    merged["sex_label"] = merged["sex_female"].map({0.0: "male", 1.0: "female"})
    merged["partition_group"] = merged["partition_group"].fillna("No diagnosis consensus row")


    if cgas_csv is not None:
        cgas = pd.read_csv(cgas_csv, low_memory=False)
        if "Identifiers" not in cgas.columns:
            raise ValueError("cgas_csv must contain Identifiers.")
        cgas["subject_id"] = cgas["Identifiers"].apply(extract_subject_id_generic)
        score_col = None
        for cand in ["CGAS,CGAS_Score", "CGAS_Score", "CGAS"]:
            if cand in cgas.columns:
                score_col = cand; break
        if score_col is None:
            raise ValueError("Could not find CGAS score column.")
        cgas["CGAS"] = pd.to_numeric(cgas[score_col], errors="coerce")
        cgas_sub = cgas.dropna(subset=["subject_id"]).groupby("subject_id", as_index=False)["CGAS"].first()
        merged = merged.merge(cgas_sub, on="subject_id", how="left")

    return merged, eeg_features


def build_exog(d: pd.DataFrame, group: bool = True, site: bool = True) -> pd.DataFrame:
    X = pd.DataFrame(index=d.index)
    X["const"] = 1.0
    if group:
        X["group_ADHD"] = (d["group"] == "ADHD").astype(float)
        X["group_nonADHD"] = (d["group"] == "non-ADHD").astype(float)
    X["sex_female"] = pd.to_numeric(d["sex_female"], errors="coerce").astype(float)
    if site:
        site_dum = pd.get_dummies(d["site_label"], prefix="site", drop_first=True, dtype=float)
        X = pd.concat([X, site_dum], axis=1)
    return X.astype(float)


def fit_gam(y: pd.Series, age: pd.Series, X: pd.DataFrame, gam_basis_df: int, alpha_grid: Sequence[float], criterion: str = "aic"):
    age_df = pd.DataFrame({"age": pd.to_numeric(age, errors="coerce").astype(float).to_numpy()})
    bs = BSplines(age_df, df=[gam_basis_df], degree=[3])
    best = None; best_alpha = None; best_criterion = np.inf; best_aic = np.inf
    for a in alpha_grid:
        try:
            model = GLMGam(y.astype(float).to_numpy(), exog=X.astype(float), smoother=bs, alpha=[float(a)], family=sm.families.Gaussian())
            res = model.fit(cov_type="HC3")
            gcv_val = float(res.gcv) if np.isfinite(res.gcv) else np.inf
            aic_val = float(res.aic) if np.isfinite(res.aic) else np.inf
            crit_val = aic_val if criterion == "aic" else gcv_val
            tie_val = gcv_val if criterion == "aic" else aic_val
            if crit_val < best_criterion or (math.isclose(crit_val, best_criterion) and tie_val < best_aic):
                best = res; best_alpha = float(a); best_criterion = crit_val; best_aic = tie_val
        except Exception:
            continue
    if best is None:
        raise RuntimeError("GAM fitting failed for all alphas.")
    return best, best_alpha


def wald_p(res, contrast_rows: List[np.ndarray]) -> float:
    R = np.vstack(contrast_rows)
    wt = res.wald_test(R, scalar=True)
    return float(np.asarray(wt.pvalue).ravel()[0])


def run_group3_models(merged: pd.DataFrame, features: Sequence[str], include_site: bool, gam_basis_df: int, alpha_grid: Sequence[float], min_n: int, tost_bound: float, gam_criterion: str = "aic") -> pd.DataFrame:
    rows = []
    for feature in features:
        cols = [feature, "age", "sex_female", "site_label", "primary_group_exclusive3"]
        d = merged[cols].copy().rename(columns={feature: "y", "primary_group_exclusive3": "group"})
        d = d[d["group"].isin(["HC", "ADHD", "non-ADHD"])].dropna(subset=["y", "age", "sex_female"]).copy()
        if include_site:
            d = d.dropna(subset=["site_label"]).copy()
        if len(d) < min_n or d["group"].nunique() < 3:
            continue
        d = d.reset_index(drop=True)
        X = build_exog(d, group=True, site=include_site)
        try:
            res, alpha = fit_gam(d["y"], d["age"], X, gam_basis_df, alpha_grid, criterion=gam_criterion)
        except Exception as e:
            print(f"[WARN] feature skipped due to GAM failure: {feature}: {e}", file=sys.stderr)
            continue
        names = X.columns.tolist()
        idx_a = names.index("group_ADHD")
        idx_n = names.index("group_nonADHD")
        params = np.asarray(res.params)
        cov = np.asarray(res.cov_params())
        beta_a = float(params[idx_a])
        beta_n = float(params[idx_n])
        beta_diff = beta_a - beta_n

        p_a = float(np.asarray(res.pvalues[idx_a]).ravel()[0])
        p_n = float(np.asarray(res.pvalues[idx_n]).ravel()[0])
        R_a = np.zeros(len(params)); R_a[idx_a] = 1
        R_n = np.zeros(len(params)); R_n[idx_n] = 1
        R_diff = np.zeros(len(params)); R_diff[idx_a] = 1; R_diff[idx_n] = -1
        p_omni = wald_p(res, [R_a, R_n])
        p_diff = wald_p(res, [R_diff])

        y_sd = float(d["y"].std(ddof=0))
        beta_a_std = beta_a / y_sd if y_sd > 0 else np.nan
        beta_n_std = beta_n / y_sd if y_sd > 0 else np.nan
        beta_diff_std = beta_diff / y_sd if y_sd > 0 else np.nan
        se_diff_raw = float(np.sqrt(max(R_diff @ cov @ R_diff.T, 0)))
        se_diff_std = se_diff_raw / y_sd if y_sd > 0 else np.nan
        if np.isfinite(se_diff_std) and se_diff_std > 0:
            p_tost_l = 1.0 - stats.norm.cdf((beta_diff_std + tost_bound) / se_diff_std)
            p_tost_u = stats.norm.cdf((beta_diff_std - tost_bound) / se_diff_std)
            p_tost = max(float(p_tost_l), float(p_tost_u))
            z90 = stats.norm.ppf(0.95)
            ci90_low = beta_diff_std - z90 * se_diff_std
            ci90_high = beta_diff_std + z90 * se_diff_std
        else:
            p_tost = np.nan; ci90_low = np.nan; ci90_high = np.nan
        metric, state, band = parse_feature_name(feature)
        rows.append({
            "feature": feature,
            "metric": metric,
            "state": state,
            "band": band,
            "n": int(len(d)),
            "n_hc": int((d["group"] == "HC").sum()),
            "n_adhd": int((d["group"] == "ADHD").sum()),
            "n_nonadhd": int((d["group"] == "non-ADHD").sum()),
            "p_omnibus": p_omni,
            "p_adhd_vs_hc": p_a,
            "p_nonadhd_vs_hc": p_n,
            "p_adhd_vs_nonadhd": p_diff,
            "p_tost_equiv": p_tost,
            "beta_adhd_vs_hc_raw": beta_a,
            "beta_nonadhd_vs_hc_raw": beta_n,
            "beta_adhd_vs_nonadhd_raw": beta_diff,
            "beta_adhd_vs_hc_std": beta_a_std,
            "beta_nonadhd_vs_hc_std": beta_n_std,
            "beta_adhd_vs_nonadhd_std": beta_diff_std,
            "se_adhd_vs_nonadhd_std": se_diff_std,
            "ci90_adhd_vs_nonadhd_low_std": ci90_low,
            "ci90_adhd_vs_nonadhd_high_std": ci90_high,
            "alpha_gam": alpha,
            "aic": float(res.aic),
        })
    out = pd.DataFrame(rows)
    if out.empty:
        raise RuntimeError("No group3 models were successfully fitted.")
    for pcol, qcol in [
        ("p_omnibus", "q_omnibus"),
        ("p_adhd_vs_hc", "q_adhd_vs_hc"),
        ("p_nonadhd_vs_hc", "q_nonadhd_vs_hc"),
        ("p_adhd_vs_nonadhd", "q_adhd_vs_nonadhd"),
        ("p_tost_equiv", "q_tost_equiv"),
    ]:
        vals = pd.to_numeric(out[pcol], errors="coerce")
        q = np.full(len(out), np.nan)
        mask = vals.notna().to_numpy()
        if mask.any():
            q[mask] = multipletests(vals[mask], method="fdr_bh")[1]
        out[qcol] = q

    sig_a = (out["q_omnibus"] < 0.05) & (out["q_adhd_vs_hc"] < 0.05)
    sig_n = (out["q_omnibus"] < 0.05) & (out["q_nonadhd_vs_hc"] < 0.05)
    same_dir = np.sign(out["beta_adhd_vs_hc_std"]) == np.sign(out["beta_nonadhd_vs_hc_std"])
    equiv = sig_a & sig_n & same_dir & (out["q_tost_equiv"] < 0.05) & (out["ci90_adhd_vs_nonadhd_low_std"] > -tost_bound) & (out["ci90_adhd_vs_nonadhd_high_std"] < tost_bound)
    cat = np.array(["No robust effect"] * len(out), dtype=object)
    cat[equiv.to_numpy()] = "Shared (equivalent)"
    shared_ind = sig_a & sig_n & same_dir & (~equiv)
    cat[shared_ind.to_numpy()] = "Shared (indeterminate)"
    adhd_pred = sig_a & (~sig_n)
    non_pred = sig_n & (~sig_a)
    cat[adhd_pred.to_numpy()] = "ADHD-predominant"
    cat[non_pred.to_numpy()] = "non-ADHD-predominant"
    out["sig_adhd_vs_hc_omnibus_gated"] = sig_a
    out["sig_nonadhd_vs_hc_omnibus_gated"] = sig_n
    out["equivalent_tost"] = equiv
    out["pattern_category"] = cat
    out = out.sort_values(["metric", "state"]).reset_index(drop=True)
    return out


def make_composites(merged: pd.DataFrame, group3: pd.DataFrame, min_feature_fraction: float = 0.80) -> Tuple[pd.DataFrame, pd.DataFrame]:
    merged = merged.copy()
    defs = []
    comp_specs = {
        "shared6_equivalent": ["Shared (equivalent)"],
        "shared13_equiv_plus_indeterminate": ["Shared (equivalent)", "Shared (indeterminate)"],
    }
    for comp, cats in comp_specs.items():
        sub = group3[group3["pattern_category"].isin(cats)].copy()
        signed_cols = []
        for _, r in sub.iterrows():
            feat = r["feature"]
            direction = np.sign(np.nanmean([r["beta_adhd_vs_hc_std"], r["beta_nonadhd_vs_hc_std"]]))
            if not np.isfinite(direction) or direction == 0:
                direction = 1.0
            x = pd.to_numeric(merged[feat], errors="coerce")
            mu = float(x.mean(skipna=True)); sd = float(x.std(skipna=True, ddof=0))
            if not np.isfinite(sd) or sd == 0:
                continue
            col = f"signed_z__{feat}"
            merged[col] = direction * ((x - mu) / sd)
            signed_cols.append(col)
            defs.append({
                "composite": comp,
                "feature": feat,
                "metric": r["metric"],
                "state": r["state"],
                "band": r["band"],
                "pattern_category": r["pattern_category"],
                "sign": int(direction),
                "feature_mean": mu,
                "feature_sd": sd,
                "beta_adhd_vs_hc_std": r["beta_adhd_vs_hc_std"],
                "beta_nonadhd_vs_hc_std": r["beta_nonadhd_vs_hc_std"],
            })
        if signed_cols:
            vals = merged[signed_cols]
            n_present = vals.notna().sum(axis=1)
            min_present = max(1, int(math.ceil(min_feature_fraction * len(signed_cols))))
            raw = vals.mean(axis=1, skipna=True)
            raw[n_present < min_present] = np.nan
            merged[f"{comp}_raw"] = raw
            mu = float(raw.mean(skipna=True)); sd = float(raw.std(skipna=True, ddof=0))
            merged[f"{comp}_z"] = (raw - mu) / sd if sd > 0 else np.nan
            merged[f"{comp}_n_features"] = n_present
        else:
            merged[f"{comp}_raw"] = np.nan
            merged[f"{comp}_z"] = np.nan
            merged[f"{comp}_n_features"] = 0
    return merged, pd.DataFrame(defs)


def build_sample_mask(df: pd.DataFrame, sample: str) -> pd.Series:
    if sample == "all_eeg":
        return pd.Series(True, index=df.index)
    if sample == "exclusive3":
        return df["primary_group_exclusive3"].isin(["HC", "ADHD", "non-ADHD"])
    raise ValueError(f"Unknown sample: {sample}")


def fit_phenotype_model(df: pd.DataFrame, outcome: str, predictor: str, sample: str, include_site: bool, gam_basis_df: int, alpha_grid: Sequence[float], min_n: int, gam_criterion: str = "aic") -> Dict:
    mask = build_sample_mask(df, sample)
    cols = [outcome, predictor, "age", "sex_female", "site_label", "partition_group"]
    d = df.loc[mask, cols].copy()
    d[outcome] = pd.to_numeric(d[outcome], errors="coerce")
    d[predictor] = pd.to_numeric(d[predictor], errors="coerce")
    d = d.dropna(subset=[outcome, predictor, "age", "sex_female"]).copy()
    if include_site:
        d = d.dropna(subset=["site_label"]).copy()
    if len(d) < min_n:
        return {"sample": sample, "outcome": outcome, "predictor": predictor, "n": int(len(d)), "status": "too_few"}

    pred_sd = float(d[predictor].std(ddof=0)); pred_mu = float(d[predictor].mean())
    d["pred_z_model"] = (d[predictor] - pred_mu) / pred_sd if pred_sd > 0 else np.nan
    d = d.dropna(subset=["pred_z_model"]).reset_index(drop=True)
    X = pd.DataFrame(index=d.index)
    X["const"] = 1.0
    X["pred_z_model"] = d["pred_z_model"].astype(float)
    X["sex_female"] = d["sex_female"].astype(float)
    if include_site:
        X = pd.concat([X, pd.get_dummies(d["site_label"], prefix="site", drop_first=True, dtype=float)], axis=1)
    try:
        res, alpha = fit_gam(d[outcome], d["age"], X, gam_basis_df, alpha_grid, criterion=gam_criterion)
        idx = X.columns.tolist().index("pred_z_model")
        beta_raw = float(np.asarray(res.params)[idx])
        se_raw = float(np.sqrt(np.asarray(res.cov_params())[idx, idx]))
        pval = float(np.asarray(res.pvalues[idx]).ravel()[0])
        out_sd = float(d[outcome].std(ddof=0))
        beta_std = beta_raw / out_sd if out_sd > 0 else np.nan
        ci_low_raw = beta_raw - 1.96 * se_raw
        ci_high_raw = beta_raw + 1.96 * se_raw
        ci_low_std = ci_low_raw / out_sd if out_sd > 0 else np.nan
        ci_high_std = ci_high_raw / out_sd if out_sd > 0 else np.nan
        zt = beta_raw / se_raw if se_raw > 0 else np.nan
        status = "ok"
    except Exception as e:
        return {"sample": sample, "outcome": outcome, "predictor": predictor, "n": int(len(d)), "status": f"failed: {e}"}
    counts = d["partition_group"].value_counts(dropna=False).to_dict()
    return {
        "sample": sample,
        "outcome": outcome,
        "predictor": predictor,
        "n": int(len(d)),
        "n_hc": int((d["partition_group"] == "HC").sum()),
        "n_adhd": int((d["partition_group"] == "ADHD").sum()),
        "n_nonadhd": int((d["partition_group"] == "non-ADHD").sum()),
        "n_adhd_nonadhd_comorbid": int((d["partition_group"] == "ADHD+non-ADHD").sum()),
        "n_other_unclassified": int((d["partition_group"] == "Other / unclassified").sum()),
        "n_no_diag_row": int((d["partition_group"] == "No diagnosis consensus row").sum()),
        "group_counts_json": json.dumps(counts, sort_keys=True),
        "beta_raw_per_1sd_predictor": beta_raw,
        "se_raw": se_raw,
        "ci_low_raw": ci_low_raw,
        "ci_high_raw": ci_high_raw,
        "beta_std_per_1sd_predictor": beta_std,
        "ci_low_std": ci_low_std,
        "ci_high_std": ci_high_std,
        "z_or_t": zt,
        "p_value": pval,
        "alpha_gam": alpha,
        "aic": float(res.aic),
        "outcome_mean": float(d[outcome].mean()),
        "outcome_sd": out_sd,
        "predictor_mean_model_sample": pred_mu,
        "predictor_sd_model_sample": pred_sd,
        "status": status,
        "outcome_family": "primary" if outcome in {"p_factor", "CGAS"} else "secondary",
    }


def run_phenotype_models(df: pd.DataFrame, include_site: bool, gam_basis_df: int, alpha_grid: Sequence[float], min_n: int, gam_criterion: str = "aic") -> pd.DataFrame:
    predictors = ["shared6_equivalent_z", "shared13_equiv_plus_indeterminate_z"]
    outcomes = [c for c in ["p_factor", "CGAS"] if c in df.columns]
    samples = ["all_eeg", "exclusive3"]
    rows = []
    for sample in samples:
        for pred in predictors:
            for outcome in outcomes:
                rows.append(fit_phenotype_model(df, outcome, pred, sample, include_site, gam_basis_df, alpha_grid, min_n, gam_criterion=gam_criterion))
    out = pd.DataFrame(rows)
    out["q_value"] = np.nan
    ok = out["status"].eq("ok") if "status" in out.columns else pd.Series(False, index=out.index)

    for (sample, pred, fam), idx in out.loc[ok].groupby(["sample", "predictor", "outcome_family"]).groups.items():
        pvals = out.loc[idx, "p_value"].astype(float).to_numpy()
        out.loc[idx, "q_value"] = multipletests(pvals, method="fdr_bh")[1]
    return out


def set_publication_style(base_fontsize: float = 8.6) -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": base_fontsize,
        "axes.titlesize": base_fontsize,
        "axes.labelsize": base_fontsize,
        "xtick.labelsize": base_fontsize,
        "ytick.labelsize": base_fontsize,
        "legend.fontsize": 7.6,
        "figure.titlesize": base_fontsize,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "savefig.transparent": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "mathtext.default": "regular",
    })


def add_panel_letter(ax, letter: str, x: float = -0.18, y: float = 1.04) -> None:
    ax.text(x, y, letter, transform=ax.transAxes,
            fontsize=12.0, fontweight="bold", va="bottom", ha="left")




def plot_panel_a(ax, merged: pd.DataFrame):
    counts = merged.drop_duplicates("subject_id")["partition_group"].value_counts().reindex([
        "HC", "ADHD", "ADHD+non-ADHD", "non-ADHD", "Other / unclassified", "No diagnosis consensus row"
    ], fill_value=0)
    labels = ["HC", "ADHD without\ncomorbidity", "ADHD with\ncomorbidity",
              "non-ADHD\ndiagnosis", "Ineligible\nsubjects", "Diagnosis\nunknown"]


    order = list(range(len(labels)))[::-1]
    counts_v = counts.values[order]
    labels = [labels[i] for i in order]
    colors = [GROUP_COLORS[g] for g in [counts.index[i] for i in order]]

    total = int(counts_v.sum())
    pcts = counts_v / total * 100.0
    y = np.arange(len(labels))
    ax.barh(y, pcts, color=colors, edgecolor="none", height=0.68)
    ax.set_yticks(y); ax.set_yticklabels(labels)






    max_pct = float(pcts.max())
    xmax = max(35.0, max_pct * 1.08)
    ax.set_xlim(0, xmax)
    inside_threshold = xmax * 0.40
    annotation_fontsize = 7.4
    for i, (pct, n) in enumerate(zip(pcts, counts_v)):
        label = f"N={int(n)}"
        if pct >= inside_threshold:
            ax.text(pct - xmax * 0.018, i, label,
                    va="center", ha="right",
                    fontsize=annotation_fontsize, color="white")
        else:
            ax.text(pct + xmax * 0.015, i, label,
                    va="center", ha="left",
                    fontsize=annotation_fontsize, color="#222222")
    ax.set_xlabel("Proportion (%)")
    ax.grid(axis="x", color="#E8E8E8", linewidth=0.7, alpha=0.85)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    add_panel_letter(ax, "A", x=-0.58, y=1.04)


def heat_matrix(group3: pd.DataFrame, effect_col: str) -> np.ndarray:
    mat = np.full((len(METRIC_ORDER), len(BAND_ORDER_CODES)), np.nan)
    for _, r in group3.iterrows():
        if r["metric"] in METRIC_ORDER and str(r["state"]) in BAND_ORDER_CODES:
            i = METRIC_ORDER.index(r["metric"]); j = BAND_ORDER_CODES.index(str(r["state"]))
            mat[i, j] = r[effect_col]
    return mat


def sig_matrix(group3: pd.DataFrame, q_col: str) -> np.ndarray:
    mat = np.zeros((len(METRIC_ORDER), len(BAND_ORDER_CODES)), dtype=bool)
    for _, r in group3.iterrows():
        if r["metric"] in METRIC_ORDER and str(r["state"]) in BAND_ORDER_CODES:
            i = METRIC_ORDER.index(r["metric"]); j = BAND_ORDER_CODES.index(str(r["state"]))
            mat[i, j] = bool((r["q_omnibus"] < 0.05) and (r[q_col] < 0.05))
    return mat


def _draw_one_heatmap(ax, group3: pd.DataFrame, effect_col: str, q_col: str,
                      title: str, vmax: float, show_y: bool):
    n_rows = len(METRIC_ORDER)
    n_cols = len(BAND_ORDER_CODES)
    mat = heat_matrix(group3, effect_col)
    sig = sig_matrix(group3, q_col)
    mesh = ax.pcolormesh(
        np.arange(n_cols + 1),
        np.arange(n_rows + 1),
        np.ma.masked_invalid(mat),
        cmap="RdBu_r", vmin=-vmax, vmax=vmax,
        shading="flat", edgecolors="white", linewidth=0.7,
    )
    ax.set_xlim(-0.02, n_cols + 0.02)
    ax.set_ylim(0, n_rows)
    ax.invert_yaxis()
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks(np.arange(n_cols) + 0.5)
    ax.set_xticklabels(BAND_ORDER_NAMES, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticks(np.arange(n_rows) + 0.5)
    ax.set_yticklabels(METRIC_ORDER if show_y else [])
    ax.tick_params(axis="x", length=0, pad=1.5)
    ax.tick_params(axis="y", length=0, pad=2)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(title, pad=5, fontsize=8.0)
    for i in range(n_rows):
        for j in range(n_cols):
            if np.isnan(mat[i, j]) or not sig[i, j]:
                continue
            sc = ax.scatter(j + 0.5, i + 0.5, s=52, facecolors="none",
                            edgecolors=CIRCLE_EDGE, linewidths=0.95,
                            marker="o", zorder=3)
            sc.set_path_effects([
                path_effects.withStroke(linewidth=1.5, foreground="white"),
            ])
    return mesh


def plot_panel_b(fig, heat_left: float, heat_right: float,
                 heat_bottom: float, heat_top: float,
                 cbar_right: float, group3: pd.DataFrame):
    contrasts = [
        ("beta_adhd_vs_hc_std", "q_adhd_vs_hc", "ADHD-only vs HC"),
        ("beta_nonadhd_vs_hc_std", "q_nonadhd_vs_hc", "non-ADHD vs HC"),
        ("beta_adhd_vs_nonadhd_std", "q_adhd_vs_nonadhd", "ADHD-only vs non-ADHD"),
    ]
    vmax = max(0.35, float(np.nanmax(np.abs(group3[[c[0] for c in contrasts]].to_numpy()))))




    heat_w_total = heat_right - heat_left
    heat_h = heat_top - heat_bottom
    HEAT_GAP = 0.001
    cell_w = (heat_w_total - 2 * HEAT_GAP) / 3.0

    axes = []; mesh = None
    for k, (eff, q, title) in enumerate(contrasts):
        left = heat_left + k * (cell_w + HEAT_GAP)
        ax = fig.add_axes([left, heat_bottom, cell_w, heat_h])
        axes.append(ax)
        mesh = _draw_one_heatmap(ax, group3, eff, q, title, vmax, show_y=(k == 0))




    cbar_left = heat_right + 0.018
    cbar_w = max(0.012, cbar_right - cbar_left)
    cax = fig.add_axes([cbar_left, heat_bottom + 0.025, cbar_w, heat_h - 0.090])
    cb = fig.colorbar(mesh, cax=cax)
    cb.ax.tick_params(labelsize=7.2)
    cb.set_label("Adjusted effect (SD)", fontsize=7.6, labelpad=3)
    cb.outline.set_linewidth(0.6)
    add_panel_letter(axes[0], "B", x=-0.42, y=1.04)


def plot_panel_c(ax, group3: pd.DataFrame):
    d = group3.dropna(subset=["beta_adhd_vs_hc_std", "beta_nonadhd_vs_hc_std"]).copy()
    if d.shape[0] < 3:
        ax.text(0.5, 0.5, "Too few features", transform=ax.transAxes,
                ha="center", va="center")
        add_panel_letter(ax, "C", x=-0.20, y=1.04)
        return

    x_all = d["beta_adhd_vs_hc_std"].to_numpy(dtype=float)
    y_all = d["beta_nonadhd_vs_hc_std"].to_numpy(dtype=float)
    r, p = stats.pearsonr(x_all, y_all)





    lim = float(np.nanmax(np.abs(np.concatenate([x_all, y_all]))))
    lim = max(lim * 1.15, 0.18)
    ax.axhline(0.0, color="#D0D0D0", linewidth=0.8, zorder=0)
    ax.axvline(0.0, color="#D0D0D0", linewidth=0.8, zorder=0)
    ax.plot([-lim, lim], [-lim, lim], linestyle="--", color="#8A8A8A",
            linewidth=0.9, zorder=1)

    handles = []
    for band in BAND_ORDER_NAMES:
        sub = d[d["band"] == band]
        if sub.empty:
            continue
        color = BAND_COLORS.get(band, "#777777")
        ax.scatter(sub["beta_adhd_vs_hc_std"], sub["beta_nonadhd_vs_hc_std"],
                   s=30, color=color, edgecolors="white", linewidths=0.45,
                   alpha=0.95, zorder=3)
        handles.append(Line2D([0], [0], marker="o", color="none",
                              markerfacecolor=color, markeredgecolor="white",
                              markeredgewidth=0.45, markersize=5.6, linewidth=0,
                              label=band))

    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_box_aspect(1.0)


    ax.set_xlabel("ADHD-only vs HC\n(adjusted effect, SD)")
    ax.set_ylabel("non-ADHD vs HC\n(adjusted effect, SD)")
    ax.set_title("")
    ax.grid(False)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    ax.text(0.03, 0.97,
            f"r = {r:.3f}",
            transform=ax.transAxes, va="top", ha="left", fontsize=7.8)

    if handles:






        ax.legend(handles=handles, loc="lower right",
                  bbox_to_anchor=(0.985, 0.015),
                  frameon=True, fancybox=False, framealpha=0.92,
                  edgecolor="#D0D0D0", facecolor="white",
                  ncol=2, fontsize=6.6, handletextpad=0.32,
                  labelspacing=0.30, columnspacing=0.85, borderaxespad=0.0)

    add_panel_letter(ax, "C", x=-0.20, y=1.04)


def plot_panel_d(ax, group3: pd.DataFrame):
    counts = group3["pattern_category"].value_counts().reindex(PATTERN_ORDER, fill_value=0)
    total = int(len(group3))



    cats_rev = list(PATTERN_ORDER)[::-1]
    n_rev = counts.reindex(cats_rev).fillna(0).to_numpy(dtype=float)
    labels_rev = [
        "No robust\neffect",
        "non-ADHD-\npredominant",
        "ADHD-\npredominant",
        "Shared\n(indeterminate)",
        "Shared\n(equivalent)",
    ]
    colors_rev = [PATTERN_COLORS[c] for c in cats_rev]
    y = np.arange(len(cats_rev))

    ax.barh(y, n_rev, color=colors_rev, edgecolor="none", height=0.68)
    ax.set_yticks(y); ax.set_yticklabels(labels_rev)
    ax.set_xlabel("Number of features")
    ax.set_title("TOST-informed feature categories", pad=4)
    xmax = max(10.0, float(n_rev.max()) * 1.28)
    ax.set_xlim(0, xmax)
    for i, n in enumerate(n_rev):
        pct = 100.0 * n / total if total else 0.0
        ax.text(n + xmax * 0.015, i, f"{int(n)} ({pct:.0f}%)",
                va="center", ha="left", fontsize=7.6)
    ax.grid(axis="x", color="#EAEAEA", linewidth=0.7, alpha=0.85)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    add_panel_letter(ax, "D", x=-0.32, y=1.04)


def plot_panel_e(ax, phen: pd.DataFrame):
    d = phen[(phen["status"] == "ok")
             & (phen["predictor"] == "shared6_equivalent_z")
             & phen["sample"].isin(["all_eeg", "exclusive3"])
             & phen["outcome"].isin(["p_factor", "CGAS"])].copy()
    ybase = {"p_factor": 1.0, "CGAS": 0.0}
    labels = {"p_factor": "p-factor", "CGAS": "CGAS"}
    colors = {"all_eeg": "#1f77b4", "exclusive3": "#ff7f0e"}
    markers = {"all_eeg": "o", "exclusive3": "s"}
    sample_labels = {"all_eeg": "Full EEG sample", "exclusive3": "Primary 3-group sample"}
    offsets = {"all_eeg": 0.11, "exclusive3": -0.11}


    bar_rows = []
    for _, r in d.iterrows():
        y = ybase[r["outcome"]] + offsets[r["sample"]]
        beta = r["beta_std_per_1sd_predictor"]; lo = r["ci_low_std"]; hi = r["ci_high_std"]
        ax.plot([lo, hi], [y, y], color=colors[r["sample"]], lw=2)
        ax.scatter(beta, y, marker=markers[r["sample"]], color=colors[r["sample"]],
                   edgecolor="white", lw=0.6, s=34, zorder=3)
        bar_rows.append((y, hi, r["sample"], r.get("q_value", np.nan)))
    ax.axvline(0, color="0.3", lw=0.9)
    ax.set_yticks([1.0, 0.0]); ax.set_yticklabels([labels["p_factor"], labels["CGAS"]])
    ax.set_xlabel(r"Standardized association ($\beta$)")
    ax.set_title("")
    ax.grid(axis="x", color="#EAEAEA", linewidth=0.7, alpha=0.85)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)




    ax.set_ylim(-0.30, 1.30)
    vals = d[["ci_low_std", "ci_high_std"]].to_numpy().ravel()
    if len(vals) and np.isfinite(vals).any():


        xmin = min(-0.16, float(np.nanmin(vals))-0.01)
        xmax = max(0.20, float(np.nanmax(vals))+0.04)
        ax.set_xlim(xmin, xmax)



    xlo, xhi = ax.get_xlim()
    star_dx = (xhi - xlo) * 0.012
    for y, hi, sample, qv in bar_rows:
        if pd.isna(qv):
            continue
        qv = float(qv)
        if qv < 0.01:
            star = "**"
        elif qv < 0.05:
            star = "*"
        else:
            star = ""
        if not star:
            continue
        ax.text(hi + star_dx, y, star,
                va="center", ha="left",
                fontsize=9.5, fontweight="bold",
                color=colors[sample])
    handles = [Line2D([0], [0], color=colors[s], marker=markers[s], lw=1.5,
                      label=sample_labels[s], markerfacecolor=colors[s],
                      markeredgecolor="white")
               for s in ["all_eeg", "exclusive3"] if s in set(d["sample"])]


    ax.legend(handles=handles, frameon=False, fontsize=6.8,
              loc="lower center", bbox_to_anchor=(0.5, 1.02),
              handletextpad=0.45, borderaxespad=0.0,
              ncol=2, columnspacing=1.4)


    add_panel_letter(ax, "E", x=-0.30, y=1.20)


def make_figure4(merged: pd.DataFrame, group3: pd.DataFrame, phen: pd.DataFrame, outdir: Path):
    set_publication_style(base_fontsize=8.6)



    width_cm, height_cm = 19.6, 13.0
    fig = plt.figure(figsize=(width_cm / 2.54, height_cm / 2.54), dpi=300)






    TOP_Y = 0.895
    TOP_B = 0.535
    top_height = TOP_Y - TOP_B





    ax_part = fig.add_axes([0.090, TOP_B, 0.175, top_height])
    plot_panel_a(ax_part, merged)


    plot_panel_b(
        fig,
        heat_left=0.355, heat_right=0.905,
        heat_bottom=TOP_B, heat_top=TOP_Y,
        cbar_right=0.928,
        group3=group3,
    )




    _circle_legend_handle = Line2D(
        [0], [0], marker="o", color="none",
        markerfacecolor="none", markeredgecolor=CIRCLE_EDGE,
        markersize=6.6, markeredgewidth=0.95, linestyle="None",
    )


    fig.legend(
        [_circle_legend_handle],
        [r"Omnibus q < 0.05 and post-hoc q < 0.05"],
        loc="center", bbox_to_anchor=(0.630, 0.965),
        frameon=False, fontsize=7.4, handletextpad=0.35,
        borderaxespad=0.0,
    )







    BOT_TOP = 0.395
    BOT_BOTTOM = 0.090
    gs_bot = fig.add_gridspec(
        1, 3,
        width_ratios=[1.05, 1.10, 0.85],
        left=0.080, right=0.985, top=BOT_TOP, bottom=BOT_BOTTOM,
        wspace=0.55,
    )
    axC = fig.add_subplot(gs_bot[0, 0]); plot_panel_c(axC, group3)
    axD = fig.add_subplot(gs_bot[0, 1]); plot_panel_d(axD, group3)






    e_slot_pos = gs_bot[0, 2].get_position(fig)
    e_height_factor = 0.62
    e_h = (BOT_TOP - BOT_BOTTOM) * e_height_factor
    e_bottom = BOT_BOTTOM
    axE = fig.add_axes([e_slot_pos.x0, e_bottom, e_slot_pos.width, e_h])
    plot_panel_e(axE, phen)

    fig.savefig(outdir / "figure4_transdiagnostic_dimensional.png", dpi=500)
    fig.savefig(outdir / "figure4_transdiagnostic_dimensional.pdf")
    plt.close(fig)


def make_coefficient_plot(phen: pd.DataFrame, outdir: Path, predictor: str, filename: str, title: str):
    d = phen[
        (phen["status"] == "ok")
        & (phen["predictor"] == f"{predictor}_z")
        & phen["sample"].isin(["all_eeg", "exclusive3"])
        & phen["outcome"].isin(["p_factor", "CGAS"])
    ].copy()
    fig, ax = plt.subplots(figsize=(4.6, 3.0), dpi=300)
    ybase = {"p_factor": 1.0, "CGAS": 0.0}
    labels = {"p_factor": "p-factor", "CGAS": "CGAS"}
    colors = {"all_eeg": "#1f77b4", "exclusive3": "#ff7f0e"}
    markers = {"all_eeg": "o", "exclusive3": "s"}
    sample_labels = {"all_eeg": "Full EEG sample", "exclusive3": "Primary 3-group sample"}
    offsets = {"all_eeg": 0.11, "exclusive3": -0.11}
    rows_for_stars = []
    for _, r in d.iterrows():
        y = ybase[r["outcome"]] + offsets[r["sample"]]
        lo = r["ci_low_std"]
        hi = r["ci_high_std"]
        beta = r["beta_std_per_1sd_predictor"]
        ax.plot([lo, hi], [y, y], color=colors[r["sample"]], lw=2)
        ax.scatter(beta, y, marker=markers[r["sample"]], color=colors[r["sample"]], edgecolor="white", lw=0.6, s=36, zorder=3)
        rows_for_stars.append((y, hi, r["sample"], r.get("q_value", np.nan)))
    ax.axvline(0, color="0.3", lw=0.9)
    ax.set_yticks([1.0, 0.0])
    ax.set_yticklabels([labels["p_factor"], labels["CGAS"]])
    ax.set_xlabel(r"Standardized association ($\beta$)")
    ax.set_title(title)
    ax.grid(axis="x", color="0.9")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim(-0.30, 1.30)
    vals = d[["ci_low_std", "ci_high_std"]].to_numpy().ravel()
    if len(vals) and np.isfinite(vals).any():
        xmin = min(-0.16, float(np.nanmin(vals)) - 0.01)
        xmax = max(0.20, float(np.nanmax(vals)) + 0.04)
        ax.set_xlim(xmin, xmax)
    xlo, xhi = ax.get_xlim()
    star_dx = (xhi - xlo) * 0.012
    for y, hi, sample, qv in rows_for_stars:
        star = significance_stars(qv)
        if star:
            ax.text(hi + star_dx, y, star, va="center", ha="left", fontsize=9.0, fontweight="bold", color=colors[sample])
    handles = [
        Line2D([0], [0], color=colors[s], marker=markers[s], lw=1.5, label=sample_labels[s], markerfacecolor=colors[s], markeredgecolor="white")
        for s in ["all_eeg", "exclusive3"] if s in set(d["sample"])
    ]
    ax.legend(handles=handles, frameon=False, fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(outdir / f"{filename}.png", dpi=300)
    fig.savefig(outdir / f"{filename}.pdf")
    plt.close(fig)



DIAG_DOMAIN_ORDER = [
    "ADHD spectrum",
    "Anxiety/stress",
    "Learning/language",
    "Disruptive/conduct",
    "OCD/tic",
    "Depressive/bipolar",
    "Elimination",
    "Autism spectrum",
    "Other psychiatric",
]
DIAG_DOMAIN_COLORS = {
    "ADHD spectrum": "#5B8FC6",
    "Anxiety/stress": "#C7A970",
    "Learning/language": "#D0BC93",
    "Disruptive/conduct": "#B58C6C",
    "OCD/tic": "#8AA8A5",
    "Depressive/bipolar": "#B487AE",
    "Elimination": "#95ACC9",
    "Autism spectrum": "#879B74",
    "Other psychiatric": "#B7B7B7",
}
DIAG_DOMAIN_DISPLAY_LABELS = {
    "ADHD spectrum": "ADHD spectrum",
    "Anxiety/stress": "Anxiety and stressor-related disorders",
    "Learning/language": "Learning and language disorders",
    "Disruptive/conduct": "Disruptive, impulse-control, and conduct disorders",
    "OCD/tic": "Obsessive-compulsive and tic-related disorders",
    "Depressive/bipolar": "Mood disorders",
    "Elimination": "Elimination disorders",
    "Autism spectrum": "Autism spectrum disorder",
    "Other psychiatric": "Other psychiatric disorders",
}
BAND_TITLES_HZ = {
    "14": "delta (1–4 Hz)",
    "48": "theta (4–8 Hz)",
    "812": "alpha (8–12 Hz)",
    "1330": "beta (13–30 Hz)",
    "3045": "gamma (30–45 Hz)",
    "145": "broadband (1–45 Hz)",
}
_UNIT_MAP = {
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


def wrap_text(s: str, width: int = 16) -> str:
    return "\n".join(textwrap.wrap(str(s), width=width, break_long_words=False))


def nice_feature_label_lower(feature: str, width: int = 16) -> str:
    metric, state, band = parse_feature_name(feature)
    metric_display = metric.lower().replace('cv', 'CV')
    label = f"{band.lower()} {metric_display}"
    unit = _UNIT_MAP.get(metric)
    if unit:
        label += f" ({unit})"
    return wrap_text(label, width=width)


def significance_stars(q: float) -> str:
    if pd.isna(q) or float(q) >= 0.05:
        return ""
    q = float(q)
    if q < 0.001:
        return "***"
    if q < 0.01:
        return "**"
    return "*"




def _split_pipe_labels(s: object) -> List[str]:
    if pd.isna(s):
        return []
    return [x.strip() for x in str(s).split(" | ") if x.strip()]


def map_dx_to_domain(label: object) -> Optional[str]:
    if pd.isna(label):
        return None
    s = str(label).strip().lower()
    if s == "" or "no diagnosis given" in s:
        return None
    if is_adhd_like_label(label):
        return "ADHD spectrum"
    if "autism spectrum disorder" in s:
        return "Autism spectrum"
    if (
        "learning disorder" in s
        or "language disorder" in s
        or "fluency disorder" in s
        or "developmental coordination disorder" in s
        or "intellectual disability" in s
        or "borderline intellectual functioning" in s
    ):
        return "Learning/language"
    if (
        "oppositional defiant disorder" in s
        or "conduct disorder" in s
        or "intermittent explosive disorder" in s
        or "disruptive, impulse-control" in s
    ):
        return "Disruptive/conduct"
    if (
        "anxiety" in s
        or "phobia" in s
        or "panic disorder" in s
        or "agoraphobia" in s
        or "stress disorder" in s
        or "adjustment disorder" in s
    ):
        return "Anxiety/stress"
    if "depressive" in s or "bipolar" in s or "cyclothymic" in s or "mood" in s:
        return "Depressive/bipolar"
    if (
        "obsessive-compulsive" in s
        or "tic disorder" in s
        or "tourette" in s
        or "tourettes" in s
        or "excoriation" in s
    ):
        return "OCD/tic"
    if "enuresis" in s or "encopresis" in s or "sleep arousal" in s:
        return "Elimination"
    return "Other psychiatric"


def make_domain_counts(merged: pd.DataFrame) -> pd.DataFrame:
    subj = merged.drop_duplicates('subject_id').copy()
    total = int(subj['subject_id'].nunique())
    counter = {k: 0 for k in DIAG_DOMAIN_ORDER}
    for _, row in subj.iterrows():
        labels = set(_split_pipe_labels(row.get('current_confirmed_actual_labels', np.nan)))
        domains = {map_dx_to_domain(x) for x in labels}
        domains.discard(None)
        for dom in domains:
            counter[dom] = counter.get(dom, 0) + 1
    out = pd.DataFrame({'domain': list(counter.keys()), 'n': list(counter.values())})
    out = out.loc[out['n'] > 0].copy()
    out['pct_all_eeg'] = 100.0 * out['n'] / total if total > 0 else np.nan
    out['domain'] = pd.Categorical(out['domain'], categories=DIAG_DOMAIN_ORDER, ordered=True)
    out = out.sort_values(['n', 'domain'], ascending=[False, True]).reset_index(drop=True)
    return out


def plot_domain_bar(domain_df: pd.DataFrame, out_prefix: Path, width_cm: float = 16.5, height_cm: float = 10.5) -> None:
    set_publication_style(base_fontsize=9.0)
    fig, ax = plt.subplots(figsize=(width_cm / 2.54, height_cm / 2.54), constrained_layout=False)
    fig.subplots_adjust(left=0.48, right=0.98, top=0.90, bottom=0.16)
    d = domain_df.sort_values('pct_all_eeg', ascending=True).copy()
    ypos = np.arange(d.shape[0])
    colors = [DIAG_DOMAIN_COLORS.get(str(x), '#BDBDBD') for x in d['domain'].astype(str)]
    ax.barh(ypos, d['pct_all_eeg'], color=colors, edgecolor='none', height=0.66)
    ax.set_yticks(ypos)
    ax.set_yticklabels([wrap_text(DIAG_DOMAIN_DISPLAY_LABELS.get(x, x), width=32) for x in d['domain'].astype(str)])
    ax.set_xlabel('Subject prevalence in EEG sample (%)')
    ax.set_title('Current+confirmed diagnostic domains', pad=6)
    xmax = max(46.0, float(d['pct_all_eeg'].max()) * 1.28)
    ax.set_xlim(0, xmax)
    ax.grid(axis='x', color='#E8E8E8', linewidth=0.8)
    ax.set_axisbelow(True)
    for i, (_, row) in enumerate(d.iterrows()):
        ax.text(row['pct_all_eeg'] + xmax * 0.015, i, f"{row['pct_all_eeg']:.1f}%  (N={int(row['n'])})", va='center', ha='left', fontsize=8.3)
    fig.savefig(out_prefix.with_suffix('.png'), dpi=500)
    fig.savefig(out_prefix.with_suffix('.pdf'))
    plt.close(fig)


def get_adjusted_values_group3(merged: pd.DataFrame, feature: str, include_site: bool, gam_basis_df: int, alpha_grid: Sequence[float], gam_criterion: str = 'aic') -> pd.DataFrame:
    cols = [feature, 'age', 'sex_female', 'site_label', 'primary_group_exclusive3']
    d = merged[cols].copy().rename(columns={feature: 'y', 'primary_group_exclusive3': 'group'})
    d = d[d['group'].isin(['HC', 'ADHD', 'non-ADHD'])].dropna(subset=['y', 'age', 'sex_female']).copy().reset_index(drop=True)
    if include_site:
        d = d.dropna(subset=['site_label']).copy().reset_index(drop=True)
    X_red = build_exog(d, group=False, site=include_site)
    red_res, alpha_best = fit_gam(d['y'], d['age'], X_red, gam_basis_df, alpha_grid, criterion=gam_criterion)
    adjusted = d['y'].to_numpy(dtype=float) - np.asarray(red_res.fittedvalues).astype(float) + float(d['y'].mean())
    out = d[['group']].copy()
    out['adjusted_y'] = adjusted
    out['alpha_gam_adjust'] = float(alpha_best)
    return out


def _plot_triplet_panel_adjusted(ax, adjusted_df: pd.DataFrame, feature: str, row: pd.Series, panel_label: str) -> None:
    groups = ['HC', 'ADHD', 'non-ADHD']
    colors = {'HC': GROUP_COLORS['HC'], 'ADHD': GROUP_COLORS['ADHD'], 'non-ADHD': GROUP_COLORS['non-ADHD']}
    data_list = [adjusted_df.loc[adjusted_df['group'] == g, 'adjusted_y'].to_numpy(dtype=float) for g in groups]
    positions = [1, 2, 3]
    parts = ax.violinplot(data_list, positions=positions, widths=0.82, showmeans=False, showmedians=False, showextrema=False)
    for body, g in zip(parts['bodies'], groups):
        body.set_facecolor(colors[g])
        body.set_edgecolor(colors[g])
        body.set_alpha(0.60)
    bp = ax.boxplot(
        data_list, positions=positions, widths=0.18, patch_artist=True, showfliers=False,
        medianprops={'color': '#111111', 'linewidth': 1.0},
        boxprops={'facecolor': 'white', 'edgecolor': '#333333', 'linewidth': 0.7},
        whiskerprops={'color': '#444444', 'linewidth': 0.65},
        capprops={'color': '#444444', 'linewidth': 0.65},
    )
    for patch in bp['boxes']:
        patch.set_zorder(3)
    for med in bp['medians']:
        med.set_zorder(4)
    add_panel_letter(ax, panel_label, x=-0.34, y=1.05)
    ax.set_title('')
    ax.set_xticks(positions)
    ax.set_xticklabels(groups, fontsize=7.0, rotation=30, ha='right', rotation_mode='anchor')
    ax.tick_params(axis='x', length=0, pad=1.0)
    ax.tick_params(axis='y', labelsize=6.7, pad=1.0)
    ax.set_ylabel(nice_feature_label_lower(feature, width=14), rotation=90, labelpad=2, fontsize=7.0)
    y_all = np.concatenate([a for a in data_list if len(a) > 0]) if any(len(a) > 0 for a in data_list) else np.array([0.0])
    y_min = float(np.nanmin(y_all))
    y_max = float(np.nanmax(y_all))
    y_rng = y_max - y_min if y_max > y_min else max(abs(y_max), 1.0) * 0.1 + 1e-6
    pair_specs = [
        ('q_adhd_vs_hc', 1, 2),
        ('q_adhd_vs_nonadhd', 2, 3),
        ('q_nonadhd_vs_hc', 1, 3),
    ]
    sig_pairs = [(x0, x1, significance_stars(row.get(q_col, np.nan))) for q_col, x0, x1 in pair_specs]
    sig_pairs = [(x0, x1, st) for x0, x1, st in sig_pairs if st]
    tick_step = 0.085 * y_rng
    bracket_start = y_max + 0.06 * y_rng
    top_level = bracket_start






    star_fontsize = 7.8
    star_trans = offset_copy(
        ax.transData, fig=ax.figure,
        x=0.0, y=-0.35 * star_fontsize, units='points',
    )
    for idx, (x0, x1, st) in enumerate(sig_pairs):
        y_line = bracket_start + idx * tick_step
        tick = 0.25 * tick_step
        ax.plot([x0, x0, x1, x1], [y_line - tick, y_line, y_line, y_line - tick], color='#333333', linewidth=0.7, clip_on=False, zorder=5)
        ax.text((x0 + x1) / 2.0, y_line, st,
                transform=star_trans,
                ha='center', va='baseline', fontsize=star_fontsize,
                color='#222222', clip_on=False, zorder=6)
        top_level = y_line + 0.55 * tick_step
    y_upper = top_level if sig_pairs else y_max + 0.08 * y_rng
    ax.set_ylim(y_min - 0.08 * y_rng, y_upper + 0.04 * y_rng)
    ax.set_xlim(0.45, 3.55)
    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)


def plot_threegroup_violin_supplement(
    merged: pd.DataFrame,
    group3: pd.DataFrame,
    out_prefix: Path,
    include_site: bool,
    gam_basis_df: int,
    alpha_grid: Sequence[float],
    gam_criterion: str = 'aic',
    max_features: Optional[int] = None,
) -> None:
    set_publication_style(base_fontsize=8.2)
    sig = group3.loc[group3['q_omnibus'] < 0.05].copy()
    if sig.empty:
        return
    sig = sig.sort_values(['q_omnibus', 'feature']).reset_index(drop=True)
    if max_features is not None:
        sig = sig.head(int(max_features)).copy()
    features = sig['feature'].tolist()
    adjusted_cache = {feat: get_adjusted_values_group3(merged, feat, include_site, gam_basis_df, alpha_grid, gam_criterion) for feat in features}
    n_feats = len(features)
    ncols = 6
    per_page_max_rows = 6
    per_page = ncols * per_page_max_rows
    n_pages = int(math.ceil(n_feats / per_page))
    letters = list('ABCDEFGHIJKLMNOPQRSTUVWXYZ') + [f'A{c}' for c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ']
    pdf_path = out_prefix.with_suffix('.pdf')
    png_path = out_prefix.with_name(out_prefix.name + '_page1.png')
    with PdfPages(pdf_path) as pdf:
        for page_idx in range(n_pages):
            chunk = sig.iloc[page_idx * per_page:(page_idx + 1) * per_page].reset_index(drop=True)
            n_on_page = chunk.shape[0]
            nrows = int(math.ceil(n_on_page / ncols))
            width_cm = 18.5
            panel_cm = 3.3
            height_cm = 0.7 + nrows * panel_cm + 0.35
            fig = plt.figure(figsize=(width_cm / 2.54, height_cm / 2.54), constrained_layout=False)
            L, R = 0.065, 0.985
            T = 1.0 - 0.35 / height_cm
            B = 0.30 / height_cm
            gs = fig.add_gridspec(nrows, ncols, left=L, right=R, top=T, bottom=B, hspace=0.95, wspace=0.55)
            legend_handles = [
                ViolinLegendItem(GROUP_COLORS['HC'], 'HC'),
                ViolinLegendItem(GROUP_COLORS['ADHD'], 'ADHD'),
                ViolinLegendItem(GROUP_COLORS['non-ADHD'], 'non-ADHD'),
            ]
            legend_handler_map = {ViolinLegendItem: ViolinLegendHandler()}
            last_row_idx = nrows - 1
            items_in_last_row = n_on_page - last_row_idx * ncols
            n_empty = ncols - items_in_last_row
            if n_empty >= 2:
                first_empty = items_in_last_row
                legend_ax = fig.add_subplot(gs[last_row_idx, first_empty:])
                legend_ax.axis('off')
                legend_ax.legend(handles=legend_handles, loc='center', ncol=1, frameon=False, handletextpad=0.6, columnspacing=1.4, fontsize=9.2, handler_map=legend_handler_map)
            else:
                fig.legend(handles=legend_handles, loc='lower right', bbox_to_anchor=(R, 0.005), ncol=3, frameon=False, handletextpad=0.45, columnspacing=1.3, borderaxespad=0.0, fontsize=8.2, handler_map=legend_handler_map)
            for i in range(n_on_page):
                r = i // ncols
                c = i % ncols
                ax = fig.add_subplot(gs[r, c])
                row = chunk.iloc[i]
                feat = row['feature']
                global_idx = page_idx * per_page + i
                letter = letters[global_idx] if global_idx < len(letters) else f'{global_idx + 1}'
                _plot_triplet_panel_adjusted(ax, adjusted_cache[feat], feat, row, letter)
            pdf.savefig(fig)
            if page_idx == 0:
                fig.savefig(png_path, dpi=400)
            plt.close(fig)


def _forest_xlim(group3: pd.DataFrame, delta: float) -> float:
    vals = np.r_[group3['ci90_adhd_vs_nonadhd_low_std'].to_numpy(float), group3['ci90_adhd_vs_nonadhd_high_std'].to_numpy(float), group3['beta_adhd_vs_nonadhd_std'].to_numpy(float), np.array([-delta, delta], dtype=float)]
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return max(0.30, delta + 0.05)
    xmax = min(max(float(np.max(np.abs(vals))) * 1.12, delta + 0.06, 0.30), 1.0)
    for cand in [0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.75, 1.0]:
        if xmax <= cand:
            return cand
    return xmax


def plot_equivalence_forest(group3: pd.DataFrame, out_prefix: Path, delta: float) -> None:
    set_publication_style(base_fontsize=8.1)



    fig, axes = plt.subplots(2, 3, figsize=(18.0 / 2.54, 15.5 / 2.54), constrained_layout=False)
    fig.subplots_adjust(left=0.08, right=0.985, top=0.955, bottom=0.20, wspace=0.65, hspace=0.55)
    xlim = _forest_xlim(group3, delta)
    metric_order = METRIC_ORDER
    letters = ['A', 'B', 'C', 'D', 'E', 'F']
    for ax, state, letter in zip(axes.flat, BAND_ORDER_CODES, letters):
        sub = group3.loc[group3['state'].astype(str) == str(state)].copy()
        if sub.empty:
            ax.axis('off')
            continue
        sub['metric_order'] = pd.Categorical(sub['metric'], categories=metric_order, ordered=True)
        sub = sub.sort_values('metric_order').reset_index(drop=True)
        y = np.arange(sub.shape[0])
        ax.axvspan(-delta, delta, color='#F3F3F3', alpha=0.95, zorder=0)
        ax.axvline(0, color='#777777', lw=0.9, zorder=1)
        ax.axvline(-delta, color='#AFAFAF', lw=0.9, linestyle='--', zorder=1)
        ax.axvline(delta, color='#AFAFAF', lw=0.9, linestyle='--', zorder=1)
        for yy, (_, row) in zip(y, sub.iterrows()):
            color = PATTERN_COLORS.get(str(row['pattern_category']), '#BDBDBD')
            ax.hlines(yy, row['ci90_adhd_vs_nonadhd_low_std'], row['ci90_adhd_vs_nonadhd_high_std'], color=color, linewidth=1.7, zorder=2)
            ax.scatter(row['beta_adhd_vs_nonadhd_std'], yy, s=24, color=color, edgecolors='white', linewidths=0.4, zorder=3)
        add_panel_letter(ax, letter, x=-0.18, y=1.02)
        ax.set_yticks(y)
        ax.set_yticklabels(sub['metric'].tolist())
        ax.invert_yaxis()
        ax.set_title(BAND_TITLES_HZ.get(str(state), str(state)), pad=4, fontsize=8.3)
        ax.set_xlim(-xlim, xlim)
        ax.grid(axis='x', color='#ECECEC', linewidth=0.7, alpha=0.85)
        ax.set_axisbelow(True)
        ax.tick_params(axis='y', labelsize=7.4, pad=1.5)
        ax.tick_params(axis='x', labelsize=7.4)
        if ax in axes[1, :]:
            ax.set_xlabel('ADHD vs non-ADHD')
        for spine in ('top', 'right'):
            ax.spines[spine].set_visible(False)
    handles = [
        Line2D([0], [0], color=PATTERN_COLORS[label], linewidth=2.0, marker='o', markersize=5, markerfacecolor=PATTERN_COLORS[label], markeredgecolor='white', markeredgewidth=0.4, label=label)
        for label in PATTERN_ORDER
    ]



    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 0.025), ncol=3, frameon=False, handlelength=1.8, columnspacing=1.2, handletextpad=0.45, fontsize=7.8)
    fig.savefig(out_prefix.with_suffix('.png'), dpi=500)
    fig.savefig(out_prefix.with_suffix('.pdf'))
    plt.close(fig)



def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="HBN transdiagnostic EEG multimer analysis and shared-composite phenotype models",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--basic_csv", required=True)
    parser.add_argument("--micro_csv", required=True)
    parser.add_argument("--diag_csv", required=True)
    parser.add_argument("--phenotype_csv", required=True)
    parser.add_argument("--cgas_csv", default=None)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--no_site", action="store_true")
    parser.add_argument("--gam_basis_df", type=int, default=8)
    parser.add_argument("--gam_criterion", choices=["aic", "gcv"], default="aic")
    parser.add_argument("--alpha_grid", default="logspace:-3,6,8", help="Comma-separated alphas, or logspace:start,stop,n")
    parser.add_argument("--min_n", type=int, default=80)
    parser.add_argument("--tost_bound", type=float, default=0.20)
    parser.add_argument("--min_feature_fraction", type=float, default=0.80)
    args = parser.parse_args(argv)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    alpha_arg = str(args.alpha_grid).strip()
    if alpha_arg.lower().startswith("logspace:"):
        parts = [float(x) for x in alpha_arg.split(":", 1)[1].split(",")]
        if len(parts) != 3:
            raise ValueError("--alpha_grid logspace format must be logspace:start,stop,n")
        alpha_grid = np.logspace(parts[0], parts[1], int(parts[2])).tolist()
    else:
        alpha_grid = [float(x) for x in alpha_arg.split(",") if x.strip()]
    include_site = not args.no_site

    merged, features = load_and_merge(args.basic_csv, args.micro_csv, args.diag_csv, args.phenotype_csv, args.cgas_csv)
    print(f"[INFO] Detected {len(features)} EEG features.")
    print(f"[INFO] EEG subjects: {merged['subject_id'].nunique()}")

    group3 = run_group3_models(
        merged,
        features,
        include_site=include_site,
        gam_basis_df=args.gam_basis_df,
        alpha_grid=alpha_grid,
        min_n=args.min_n,
        tost_bound=args.tost_bound,
        gam_criterion=args.gam_criterion,
    )
    group3.to_csv(outdir / "transdiagnostic_group3_tost_results.csv", index=False)

    merged2, comp_defs = make_composites(merged, group3, min_feature_fraction=args.min_feature_fraction)
    comp_defs.to_csv(outdir / "composite_feature_definitions.csv", index=False)

    phen = run_phenotype_models(
        merged2,
        include_site=include_site,
        gam_basis_df=args.gam_basis_df,
        alpha_grid=alpha_grid,
        min_n=args.min_n,
        gam_criterion=args.gam_criterion,
    )
    phen.to_csv(outdir / "composite_association_results.csv", index=False)

    keep = [
        "subject_id", "FileName", "age", "sex_female", "sex_label", "site_label",
        "partition_group", "primary_group_exclusive3", "p_factor", "CGAS",
        "shared6_equivalent_z", "shared13_equiv_plus_indeterminate_z",
        "shared6_equivalent_n_features", "shared13_equiv_plus_indeterminate_n_features",
    ]
    keep = [c for c in keep if c in merged2.columns]
    merged2[keep].to_csv(outdir / "subject_level_with_composites.csv", index=False)

    sample_rows = []
    for sample in ["all_eeg", "exclusive3"]:
        mask = build_sample_mask(merged2, sample)
        for pred in ["shared6_equivalent_z", "shared13_equiv_plus_indeterminate_z"]:
            for outcome in ["p_factor", "CGAS"]:
                if outcome in merged2.columns:
                    req = [outcome, pred, "age", "sex_female"] + (["site_label"] if include_site else [])
                    d = merged2.loc[mask, req + ["partition_group"]].copy().dropna(subset=req)
                    sample_rows.append({
                        "sample": sample,
                        "predictor": pred,
                        "outcome": outcome,
                        "n_complete": int(len(d)),
                        "group_counts": json.dumps(d["partition_group"].value_counts().to_dict(), sort_keys=True),
                    })
    pd.DataFrame(sample_rows).to_csv(outdir / "sample_size_summary.csv", index=False)

    domain_df = make_domain_counts(merged)
    domain_df.to_csv(outdir / "diagnostic_domain_counts.csv", index=False)

    make_figure4(merged2, group3, phen, outdir)
    make_coefficient_plot(phen, outdir, "shared13_equiv_plus_indeterminate", "supplementary_expanded_shared_composite", "Expanded shared composite")
    plot_threegroup_violin_supplement(
        merged2,
        group3,
        outdir / "supplementary_threegroup_violinplots",
        include_site=include_site,
        gam_basis_df=args.gam_basis_df,
        alpha_grid=alpha_grid,
        gam_criterion=args.gam_criterion,
    )
    plot_domain_bar(domain_df, outdir / "supplementary_diagnostic_domains")
    plot_equivalence_forest(group3, outdir / "supplementary_equivalence_forest", args.tost_bound)

    with open(outdir / "analysis_summary.txt", "w", encoding="utf-8") as f:
        f.write("HBN transdiagnostic EEG multimer analysis\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Detected EEG features: {len(features)}\n")
        f.write("Partition counts:\n")
        counts = merged.drop_duplicates("subject_id")["partition_group"].value_counts().reindex(
            ["HC", "ADHD", "ADHD+non-ADHD", "non-ADHD", "Other / unclassified", "No diagnosis consensus row"],
            fill_value=0,
        )
        for k, v in counts.items():
            f.write(f"  {k}: {int(v)}\n")
        f.write("\nPattern counts:\n")
        for k, v in group3["pattern_category"].value_counts().reindex(PATTERN_ORDER, fill_value=0).items():
            f.write(f"  {k}: {int(v)} ({100 * int(v) / len(group3):.1f}%)\n")
        f.write("\nDiagnostic domain counts:\n")
        for _, r in domain_df.iterrows():
            f.write(f"  {r['domain']}: {int(r['n'])} ({r['pct_all_eeg']:.1f}%)\n")
        f.write("\nComposite-phenotype results:\n")
        ok = phen[phen["status"] == "ok"].copy()
        for _, r in ok.iterrows():
            f.write(
                f"  [{r['sample']}] {r['outcome']} ~ {r['predictor']}: N={int(r['n'])}, "
                f"beta_std={r['beta_std_per_1sd_predictor']:.4f}, "
                f"95% CI [{r['ci_low_std']:.4f}, {r['ci_high_std']:.4f}], "
                f"p={r['p_value']:.4g}, q={r['q_value']:.4g}\n"
            )

    print(f"[OK] Results written to {outdir}")
    print(f"[OK] Main figure: {outdir / 'figure4_transdiagnostic_dimensional.png'}")


if __name__ == "__main__":
    main()
