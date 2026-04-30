"""
Example
-------
!python codes_figure3.py \
  --basic_csv Basic_Demos.csv \
  --micro_csv Features_F3.csv \
  --diag_csv Diagnosis_ClinicianConsensus.csv \
  --phenotype_csv phenotype.csv \
  --outdir figure3
"""

from __future__ import annotations

import argparse
import math
import os
import re
import textwrap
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
from matplotlib.artist import Artist
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
import statsmodels.api as sm
from statsmodels.gam.api import BSplines, GLMGam
from statsmodels.stats.multitest import multipletests
from scipy.stats import pearsonr, spearmanr

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


def extract_subject_id_from_basic(x: object) -> str | np.nan:
    if pd.isna(x):
        return np.nan
    m = re.search(r"(NDAR[A-Z0-9]+)", str(x))
    return m.group(1) if m else np.nan


def extract_subject_id_from_micro(x: object) -> str | np.nan:
    if pd.isna(x):
        return np.nan
    m = re.search(r"sub-(NDAR[A-Z0-9]+)_", str(x))
    return m.group(1) if m else np.nan


def extract_subject_id_generic(x: object) -> str | np.nan:
    if pd.isna(x):
        return np.nan
    m = re.search(r"(NDAR[A-Z0-9]+)", str(x))
    return m.group(1) if m else np.nan


def map_sex_value(x: object) -> float:
    if pd.isna(x):
        return np.nan
    s = str(x).strip().lower()
    mapping = {
        "0": 0.0,
        "0.0": 0.0,
        "1": 1.0,
        "1.0": 1.0,
        "m": 0.0,
        "male": 0.0,
        "f": 1.0,
        "female": 1.0,
    }
    return mapping.get(s, np.nan)


def clean_metric_name(metric_raw: str) -> str:
    mapping = {
        "Global_Coverage": "Global Coverage",
        "Global_Frequency": "Global Frequency",
        "Global_Duration_Mean": "Duration Mean",
        "Global_Duration_CV": "Duration CV",
        "Global_Repeats_Mean": "Repeats Mean",
        "Global_Repeats_CV": "Repeats CV",
        "Coverage_Shannon_Entropy": "Coverage Entropy",
        "PP": "PP",
        "CF": "CF",
    }
    return mapping.get(metric_raw, metric_raw.replace("_", " "))


STATE_BAND_INFO = {
    "14": {"band": "delta", "hz": "1–4 Hz", "axis": "delta\n(1–4 Hz)"},
    "48": {"band": "theta", "hz": "4–8 Hz", "axis": "theta\n(4–8 Hz)"},
    "145": {"band": "broadband", "hz": "1–45 Hz", "axis": "broadband\n(1–45 Hz)"},
    "812": {"band": "alpha", "hz": "8–12 Hz", "axis": "alpha\n(8–12 Hz)"},
    "1330": {"band": "beta", "hz": "13–30 Hz", "axis": "beta\n(13–30 Hz)"},
    "3045": {"band": "gamma", "hz": "30–45 Hz", "axis": "gamma\n(30–45 Hz)"},
}


def state_to_band_name(state: str) -> str:
    return STATE_BAND_INFO.get(str(state), {}).get("band", str(state))


def parse_feature_name(feature: str) -> Tuple[str, str]:
    if feature.startswith("Multimer_"):
        parts = feature.split("_")
        state = parts[-1]
        metric_raw = "_".join(parts[1:-1])
    else:
        metric_raw, state = feature.split("_", 1)
    return clean_metric_name(metric_raw), state


def is_eeg_feature_column(column: str) -> bool:

    try:
        metric, state = parse_feature_name(str(column))
    except Exception:
        return False
    return state in STATE_BAND_INFO


def get_eeg_feature_columns(df: pd.DataFrame) -> List[str]:

    cols = [c for c in df.columns if is_eeg_feature_column(c)]
    metric_order = [
        "Global Coverage", "Global Frequency", "Duration Mean", "Duration CV",
        "Repeats Mean", "Repeats CV", "Coverage Entropy", "PP", "CF",
    ]
    band_order = ["14", "48", "812", "1330", "3045", "145"]

    def sort_key(col: str):
        metric, state = parse_feature_name(col)
        mi = metric_order.index(metric) if metric in metric_order else 999
        bi = band_order.index(state) if state in band_order else 999
        return (mi, bi)

    return sorted(cols, key=sort_key)


METRIC_DISPLAY = {
    "Global Coverage": "Coverage",
    "Global Frequency": "Occurrence",
    "Duration Mean": "Duration mean",
    "Duration CV": "Duration CV",
    "Repeats Mean": "Repeats mean",
    "Repeats CV": "Repeats CV",
    "Coverage Entropy": "Entropy",
    "PP": "Peak power",
    "CF": "Peak frequency",
}


_METRIC_UNITS: Dict[str, Optional[str]] = {
    "coverage": None,
    "occurrence": "Hz",
    "duration mean": "ms",
    "duration cv": None,
    "repeats mean": None,
    "repeats cv": None,
    "entropy": "bits",
    "peak power": "dB",
    "peak frequency": "Hz",
}


def display_metric_name(metric: str) -> str:
    return METRIC_DISPLAY.get(metric, metric)


def nice_feature_label(feature: str) -> str:

    metric, state = parse_feature_name(feature)
    display = display_metric_name(metric)
    metric_lc = display.lower().replace(" cv", " CV")
    unit = _METRIC_UNITS.get(display.lower())
    band = state_to_band_name(state).lower()
    label = f"{band} {metric_lc}"
    if unit:
        label = f"{label} ({unit})"
    return label


def cm_to_inch(x_cm: float) -> float:
    return x_cm / 2.54


def wrap_title(text: str, width: int = 22) -> str:
    return "\n".join(
        textwrap.wrap(text, width=width, break_long_words=False, break_on_hyphens=False)
    )


def format_pvalue_for_plot(p: float) -> str:
    if pd.isna(p):
        return "NA"
    if p == 0:
        return r"$<10^{-300}$"
    p = float(p)
    if p < 1e-3:
        exp = int(np.floor(np.log10(abs(p))))
        mant = p / (10 ** exp)
        return rf"${mant:.2f}\times10^{{{exp}}}$"
    return f"{p:.3f}"


def add_panel_letter(ax, letter: str, x: float = -0.18, y: float = 1.04) -> None:
    ax.text(
        x,
        y,
        letter,
        transform=ax.transAxes,
        fontsize=12.0,
        fontweight="bold",
        va="bottom",
        ha="left",
    )


GROUP_COLORS = {"HC": "#C9D9E8", "ADHD": "#5B8FC6"}


class ViolinHandle(Artist):


    def __init__(self, color: str, label: str) -> None:
        super().__init__()
        self.set_label(label)
        self.color = color


class HandlerViolin(HandlerBase):


    def create_artists(self, legend, orig_handle, xdescent, ydescent,
                       width, height, fontsize, trans):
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


def make_group_legend_handles() -> List[ViolinHandle]:
    return [
        ViolinHandle(GROUP_COLORS["HC"], "HC"),
        ViolinHandle(GROUP_COLORS["ADHD"], "ADHD"),
    ]


def group_handler_map() -> Dict[type, HandlerBase]:
    return {ViolinHandle: HandlerViolin()}


def set_publication_style(base_fontsize: float = 10.0) -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": base_fontsize,
            "axes.titlesize": base_fontsize,
            "axes.labelsize": base_fontsize,
            "xtick.labelsize": base_fontsize,
            "ytick.labelsize": base_fontsize,
            "legend.fontsize": 8.0,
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
        }
    )


def prepare_demographics(
    basic: pd.DataFrame,
    micro: pd.DataFrame,
    phenotype: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, float]]:
    basic = basic.copy()
    micro = micro.copy()

    if "Identifiers" not in basic.columns:
        raise ValueError("Basic_Demos CSV must contain an 'Identifiers' column.")
    if "FileName" not in micro.columns:
        raise ValueError("EEG microstate CSV must contain a 'FileName' column.")

    basic["subject_id"] = basic["Identifiers"].apply(extract_subject_id_from_basic)
    micro["subject_id"] = micro["FileName"].apply(extract_subject_id_from_micro)

    if micro["subject_id"].isna().any():
        raise ValueError("Some EEG rows could not be parsed into subject IDs from 'FileName'.")

    need_basic = ["subject_id", "Basic_Demos,Age", "Basic_Demos,Sex"]
    missing_basic = [c for c in need_basic if c not in basic.columns]
    if missing_basic:
        raise ValueError(f"Basic_Demos CSV is missing required columns: {missing_basic}")

    if "Basic_Demos,Study_Site" not in basic.columns:
        basic["Basic_Demos,Study_Site"] = np.nan

    basic_sub = basic[["subject_id", "Basic_Demos,Age", "Basic_Demos,Sex", "Basic_Demos,Study_Site"]].copy()
    basic_sub = basic_sub.dropna(subset=["subject_id"]).drop_duplicates(subset=["subject_id"])
    basic_sub = basic_sub.rename(
        columns={
            "Basic_Demos,Age": "age_basic",
            "Basic_Demos,Sex": "sex_basic_raw",
            "Basic_Demos,Study_Site": "study_site",
        }
    )
    basic_sub["age_basic"] = pd.to_numeric(basic_sub["age_basic"], errors="coerce")
    basic_sub["sex_basic"] = basic_sub["sex_basic_raw"].apply(map_sex_value)

    if phenotype is not None:
        phenotype = phenotype.copy()
        if "ID" not in phenotype.columns:
            raise ValueError("phenotype.csv must contain an 'ID' column.")
        phenotype["subject_id"] = phenotype["ID"].apply(extract_subject_id_generic)
        if "age" not in phenotype.columns or "sex" not in phenotype.columns:
            raise ValueError("phenotype.csv must contain 'age' and 'sex' columns.")
        pheno_sub = phenotype[["subject_id", "age", "sex"]].copy()
        pheno_sub = pheno_sub.dropna(subset=["subject_id"]).drop_duplicates(subset=["subject_id"])
        pheno_sub = pheno_sub.rename(columns={"age": "age_pheno", "sex": "sex_pheno_raw"})
        pheno_sub["age_pheno"] = pd.to_numeric(pheno_sub["age_pheno"], errors="coerce")
        pheno_sub["sex_pheno"] = pheno_sub["sex_pheno_raw"].apply(map_sex_value)
    else:
        pheno_sub = pd.DataFrame(columns=["subject_id", "age_pheno", "sex_pheno_raw", "sex_pheno"])

    micro_subjects = micro[["subject_id"]].drop_duplicates().copy()
    subject_diag = micro_subjects.merge(basic_sub, on="subject_id", how="left")
    subject_diag = subject_diag.merge(pheno_sub, on="subject_id", how="left")

    subject_diag["age"] = subject_diag["age_basic"].combine_first(subject_diag["age_pheno"])
    subject_diag["sex"] = subject_diag["sex_basic"].combine_first(subject_diag["sex_pheno"])
    subject_diag["sex_label"] = subject_diag["sex"].map({0.0: "male", 1.0: "female"})
    subject_diag["site_label"] = subject_diag["study_site"].apply(
        lambda x: f"site_{int(x)}" if pd.notna(x) else np.nan
    )

    source = np.full(subject_diag.shape[0], "missing", dtype=object)
    basic_ok = subject_diag["age_basic"].notna() & subject_diag["sex_basic"].notna()
    pheno_ok = subject_diag["age_pheno"].notna() & subject_diag["sex_pheno"].notna()
    source[basic_ok.to_numpy()] = "basic_demos"
    source[(~basic_ok & pheno_ok).to_numpy()] = "phenotype_fallback"
    subject_diag["demographic_source"] = source

    micro_merged = micro.merge(
        subject_diag[
            [
                "subject_id",
                "age",
                "sex",
                "sex_label",
                "study_site",
                "site_label",
                "demographic_source",
            ]
        ],
        on="subject_id",
        how="left",
    )
    micro_merged = micro_merged.rename(columns={"study_site": "site"})

    summary = {
        "micro_n": int(micro_subjects.shape[0]),
        "basic_match_n": int(subject_diag["age_basic"].notna().sum()),
        "pheno_match_n": int(subject_diag["age_pheno"].notna().sum()),
        "final_age_sex_available_n": int((subject_diag["age"].notna() & subject_diag["sex"].notna()).sum()),
        "known_site_n": int(subject_diag["site_label"].notna().sum()),
        "fallback_from_pheno_n": int((subject_diag["demographic_source"] == "phenotype_fallback").sum()),
    }
    return micro_merged, subject_diag, summary


def detect_dx_slots(columns: Sequence[str]) -> List[str]:
    slots = sorted({m.group(1) for c in columns for m in [re.search(r",DX_(\d+)$", c)] if m})
    if not slots:
        raise ValueError("Could not detect any DX_XX diagnosis slots in Diagnosis_ClinicianConsensus.csv")
    return slots


ADHD_SUBTYPE_LABEL_MAP = {
    "ADHD-Inattentive Type": "ADHD-I",
    "ADHD-Combined Type": "ADHD-C",
    "ADHD-Hyperactive/Impulsive Type": "ADHD-other",
    "Other Specified Attention-Deficit/Hyperactivity Disorder": "ADHD-other",
    "Unspecified Attention-Deficit/Hyperactivity Disorder": "ADHD-other",
}

ADHD_SUBTYPE_DISPLAY = {
    "ADHD-I": "ADHD-I\n(inattentive)",
    "ADHD-C": "ADHD-C\n(combined)",
    "ADHD-other": "ADHD-other\n(H/I + other specified)",
}

ADHD_CASECONTROL_DISPLAY = {
    "HC": "HC",
    "ADHD-I": "ADHD-I",
    "ADHD-C": "ADHD-C",
    "ADHD-other": "ADHD-other",
}

ADMIN_NODX_LABELS = {"No Diagnosis Given", "No Diagnosis Given: Incomplete Eval"}
ADHD_LABELS = set(ADHD_SUBTYPE_LABEL_MAP.keys())


@dataclass
class ClassificationSummary:
    total_subjects: int
    adhd_cases: int
    adhd_i: int
    adhd_c: int
    adhd_other: int
    hc_relaxed_no_confirmed: int
    hc_explicit_no_dx: int
    incomplete_eval: int
    any_confirmed_actual_dx: int
    any_current_confirmed_nonadhd: int


def classify_diagnoses(diag: pd.DataFrame) -> Tuple[pd.DataFrame, ClassificationSummary]:
    diag = diag.copy()
    if "Identifiers" not in diag.columns:
        raise ValueError("Diagnosis_ClinicianConsensus.csv must contain an 'Identifiers' column.")
    diag["subject_id"] = diag["Identifiers"].apply(extract_subject_id_generic)
    slots = detect_dx_slots(diag.columns)

    out_rows = []
    for _, row in diag.iterrows():
        dx_nonblank: List[str] = []
        actual_dx_labels: List[str] = []
        confirmed_labels_all: List[str] = []
        confirmed_labels_actual: List[str] = []
        current_confirmed_adhd_raw: List[str] = []
        current_confirmed_adhd_subtypes: List[str] = []
        current_confirmed_nonadhd: List[str] = []
        incomplete_eval = False

        for slot in slots:
            dx = row.get(f"Diagnosis_ClinicianConsensus,DX_{slot}")
            conf = pd.to_numeric(row.get(f"Diagnosis_ClinicianConsensus,DX_{slot}_Confirmed"), errors="coerce")
            time = pd.to_numeric(row.get(f"Diagnosis_ClinicianConsensus,DX_{slot}_Time"), errors="coerce")

            if pd.isna(dx):
                continue
            dx_str = str(dx).strip()
            if dx_str == "":
                continue

            dx_nonblank.append(dx_str)
            if dx_str == "No Diagnosis Given: Incomplete Eval":
                incomplete_eval = True
            if dx_str not in ADMIN_NODX_LABELS:
                actual_dx_labels.append(dx_str)
            if conf == 1:
                confirmed_labels_all.append(dx_str)
                if dx_str not in ADMIN_NODX_LABELS:
                    confirmed_labels_actual.append(dx_str)

            if conf == 1 and time == 1:
                if dx_str in ADHD_SUBTYPE_LABEL_MAP:
                    current_confirmed_adhd_raw.append(dx_str)
                    current_confirmed_adhd_subtypes.append(ADHD_SUBTYPE_LABEL_MAP[dx_str])
                elif dx_str not in ADMIN_NODX_LABELS:
                    current_confirmed_nonadhd.append(dx_str)

        unique_subtypes = sorted(set(current_confirmed_adhd_subtypes))
        unique_adhd_raw = sorted(set(current_confirmed_adhd_raw))
        unique_current_nonadhd = sorted(set(current_confirmed_nonadhd))

        adhd_case = len(unique_subtypes) >= 1
        if len(unique_subtypes) == 1:
            adhd_subtype = unique_subtypes[0]
        elif len(unique_subtypes) == 0:
            adhd_subtype = np.nan
        else:
            adhd_subtype = "MULTI"

        any_confirmed_actual_dx = len(confirmed_labels_actual) > 0
        any_current_confirmed_nonadhd = len(unique_current_nonadhd) > 0
        explicit_no_dx = len(dx_nonblank) > 0 and all(x == "No Diagnosis Given" for x in dx_nonblank)

        hc_relaxed_no_confirmed = (not any_confirmed_actual_dx) and (not incomplete_eval)
        hc_explicit_no_dx = explicit_no_dx and (not incomplete_eval)

        out_rows.append(
            {
                "subject_id": row["subject_id"],
                "n_dx_nonblank": len(dx_nonblank),
                "dx_nonblank_labels": " | ".join(dx_nonblank),
                "n_actual_dx_labels": len(actual_dx_labels),
                "actual_dx_labels": " | ".join(actual_dx_labels),
                "n_confirmed_dx_all": len(confirmed_labels_all),
                "confirmed_labels_all": " | ".join(confirmed_labels_all),
                "any_confirmed_actual_dx": any_confirmed_actual_dx,
                "n_confirmed_actual_dx": len(confirmed_labels_actual),
                "confirmed_actual_dx_labels": " | ".join(confirmed_labels_actual),
                "incomplete_eval": incomplete_eval,
                "explicit_no_dx": explicit_no_dx,
                "adhd_case": adhd_case,
                "adhd_subtype": adhd_subtype,
                "n_current_confirmed_adhd": len(current_confirmed_adhd_raw),
                "adhd_current_confirmed_labels": " | ".join(unique_adhd_raw),
                "adhd_subtype_labels": " | ".join(unique_subtypes),
                "any_current_confirmed_nonadhd": any_current_confirmed_nonadhd,
                "n_current_confirmed_nonadhd": len(unique_current_nonadhd),
                "current_confirmed_nonadhd_labels": " | ".join(unique_current_nonadhd),
                "hc_relaxed_no_confirmed": hc_relaxed_no_confirmed,
                "hc_explicit_no_dx": hc_explicit_no_dx,
            }
        )

    class_df = pd.DataFrame(out_rows)

    case_relaxed = pd.Series(pd.NA, index=class_df.index, dtype="object")
    case_relaxed.loc[class_df["hc_relaxed_no_confirmed"]] = "HC"
    case_relaxed.loc[class_df["adhd_case"]] = "ADHD"
    class_df["case_control_group_relaxed"] = case_relaxed

    case_explicit = pd.Series(pd.NA, index=class_df.index, dtype="object")
    case_explicit.loc[class_df["hc_explicit_no_dx"]] = "HC"
    case_explicit.loc[class_df["adhd_case"]] = "ADHD"
    class_df["case_control_group_explicit"] = case_explicit

    summary = ClassificationSummary(
        total_subjects=int(class_df.shape[0]),
        adhd_cases=int(class_df["adhd_case"].sum()),
        adhd_i=int((class_df["adhd_subtype"] == "ADHD-I").sum()),
        adhd_c=int((class_df["adhd_subtype"] == "ADHD-C").sum()),
        adhd_other=int((class_df["adhd_subtype"] == "ADHD-other").sum()),
        hc_relaxed_no_confirmed=int(class_df["hc_relaxed_no_confirmed"].sum()),
        hc_explicit_no_dx=int(class_df["hc_explicit_no_dx"].sum()),
        incomplete_eval=int(class_df["incomplete_eval"].sum()),
        any_confirmed_actual_dx=int(class_df["any_confirmed_actual_dx"].sum()),
        any_current_confirmed_nonadhd=int(class_df["any_current_confirmed_nonadhd"].sum()),
    )
    return class_df, summary


def build_casecontrol_exog(df: pd.DataFrame, include_group: bool, include_site: bool) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["const"] = 1.0
    if include_group:
        out["group_ADHD"] = (df["group"] == "ADHD").astype(float)
    sex_dummies = pd.get_dummies(df["sex"], prefix="sex", drop_first=True, dtype=float)
    out = pd.concat([out, sex_dummies], axis=1)
    if include_site:
        site_dummies = pd.get_dummies(df["site"], prefix="site", drop_first=True, dtype=float)
        out = pd.concat([out, site_dummies], axis=1)
    return out.astype(float)


SUBTYPE_ORDER = ["ADHD-I", "ADHD-C", "ADHD-other"]


def build_subtype_exog(df: pd.DataFrame, include_subtype: bool, include_site: bool) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["const"] = 1.0
    if include_subtype:
        subtype_series = pd.Series(
            pd.Categorical(df["subtype"], categories=SUBTYPE_ORDER),
            index=df.index,
            name="subtype",
        )
        subtype_dummies = pd.get_dummies(subtype_series, prefix="sub", drop_first=True, dtype=float)
        out = pd.concat([out, subtype_dummies], axis=1)
    sex_dummies = pd.get_dummies(df["sex"], prefix="sex", drop_first=True, dtype=float)
    out = pd.concat([out, sex_dummies], axis=1)
    if include_site:
        site_dummies = pd.get_dummies(df["site"], prefix="site", drop_first=True, dtype=float)
        out = pd.concat([out, site_dummies], axis=1)
    return out.astype(float)


@dataclass
class GAMBundle:
    result: object
    alpha: float
    exog_columns: List[str]


@dataclass
class CaseFeatureResult:
    feature: str
    metric: str
    state: str
    n: int
    n_hc: int
    n_adhd: int
    p_casecontrol: float
    beta_adhd_raw: float
    beta_adhd_std: float
    alpha_gam: float
    edf_age_smooth: float
    aic_gam: float


@dataclass
class SubtypeFeatureResult:
    feature: str
    metric: str
    state: str
    n: int
    n_adhd_i: int
    n_adhd_c: int
    n_adhd_other: int
    p_subtype: float
    alpha_gam: float
    edf_age_smooth: float
    aic_gam: float


@dataclass
class ReducedAdjustmentBundle:
    feature: str
    adjusted_df: pd.DataFrame
    alpha_gam: float


def fit_penalized_gam(
    y: pd.Series,
    age: pd.Series,
    exog_linear: pd.DataFrame,
    gam_basis_df: int,
    alpha_grid: np.ndarray,
) -> Tuple[object, float, float]:
    age_df = pd.DataFrame({"age": pd.to_numeric(age, errors="coerce").astype(float).to_numpy()})
    bs = BSplines(age_df, df=[gam_basis_df], degree=[3])

    best_res = None
    best_alpha = None
    best_criterion = np.inf
    best_aic = np.inf

    for alpha in alpha_grid:
        model = GLMGam(
            y.astype(float).to_numpy(),
            exog=exog_linear.astype(float),
            smoother=bs,
            alpha=[float(alpha)],
            family=sm.families.Gaussian(),
        )
        res = model.fit(cov_type="HC3")
        criterion = float(res.gcv) if np.isfinite(res.gcv) else float(res.aic)
        aic_val = float(res.aic) if np.isfinite(res.aic) else np.inf
        if (criterion < best_criterion) or (math.isclose(criterion, best_criterion) and aic_val < best_aic):
            best_res = res
            best_alpha = float(alpha)
            best_criterion = criterion
            best_aic = aic_val

    if best_res is None or best_alpha is None:
        raise RuntimeError("GAM fitting failed for all alpha values.")

    edf_smooth = float(np.asarray(best_res.edf[best_res.model.k_exog_linear:]).sum())
    return best_res, best_alpha, edf_smooth


def fit_casecontrol_feature(
    data: pd.DataFrame,
    feature: str,
    include_site: bool,
    gam_basis_df: int,
    alpha_grid: np.ndarray,
    min_n: int,
) -> Tuple[CaseFeatureResult, GAMBundle]:
    keep_cols = [feature, "age", "sex_label", "site_label", "case_control_group"]
    d = data[keep_cols].copy()
    d = d.rename(columns={feature: "y", "sex_label": "sex", "site_label": "site", "case_control_group": "group"})
    d = d[d["group"].isin(["HC", "ADHD"])].dropna(subset=["y", "age", "sex"]).copy().reset_index(drop=True)
    if include_site:
        d = d.dropna(subset=["site"]).copy().reset_index(drop=True)

    if d.shape[0] < min_n:
        raise ValueError(f"Too few observations after filtering: n={d.shape[0]}")
    if d["group"].nunique() < 2:
        raise ValueError("Both HC and ADHD groups are required for case-control analysis.")

    x_full = build_casecontrol_exog(d, include_group=True, include_site=include_site)
    gam_res, alpha_best, edf_smooth = fit_penalized_gam(
        y=d["y"],
        age=d["age"],
        exog_linear=x_full,
        gam_basis_df=gam_basis_df,
        alpha_grid=alpha_grid,
    )

    p_case = float(gam_res.pvalues.get("group_ADHD", np.nan))
    beta_raw = float(gam_res.params.get("group_ADHD", np.nan))
    y_sd = float(d["y"].std(ddof=0))
    beta_std = beta_raw / y_sd if y_sd > 0 else np.nan

    metric, state = parse_feature_name(feature)
    out = CaseFeatureResult(
        feature=feature,
        metric=metric,
        state=state,
        n=int(d.shape[0]),
        n_hc=int((d["group"] == "HC").sum()),
        n_adhd=int((d["group"] == "ADHD").sum()),
        p_casecontrol=p_case,
        beta_adhd_raw=beta_raw,
        beta_adhd_std=beta_std,
        alpha_gam=float(alpha_best),
        edf_age_smooth=float(edf_smooth),
        aic_gam=float(gam_res.aic),
    )
    bundle = GAMBundle(result=gam_res, alpha=float(alpha_best), exog_columns=x_full.columns.tolist())
    return out, bundle


def fit_subtype_feature(
    data: pd.DataFrame,
    feature: str,
    include_site: bool,
    gam_basis_df: int,
    alpha_grid: np.ndarray,
    min_n: int,
) -> Tuple[SubtypeFeatureResult, GAMBundle]:
    keep_cols = [feature, "age", "sex_label", "site_label", "adhd_subtype"]
    d = data[keep_cols].copy()
    d = d.rename(columns={feature: "y", "sex_label": "sex", "site_label": "site", "adhd_subtype": "subtype"})
    d = d[d["subtype"].isin(SUBTYPE_ORDER)].dropna(subset=["y", "age", "sex"]).copy().reset_index(drop=True)
    if include_site:
        d = d.dropna(subset=["site"]).copy().reset_index(drop=True)

    if d.shape[0] < min_n:
        raise ValueError(f"Too few observations after filtering: n={d.shape[0]}")
    if d["subtype"].nunique() < 2:
        raise ValueError("At least two ADHD subtypes are required for subtype analysis.")

    x_full = build_subtype_exog(d, include_subtype=True, include_site=include_site)
    gam_res, alpha_best, edf_smooth = fit_penalized_gam(
        y=d["y"],
        age=d["age"],
        exog_linear=x_full,
        gam_basis_df=gam_basis_df,
        alpha_grid=alpha_grid,
    )

    names = x_full.columns.tolist()
    subtype_cols = [i for i, c in enumerate(names) if c.startswith("sub_")]
    if not subtype_cols:
        raise ValueError("Subtype dummy columns were not created.")

    R = np.zeros((len(subtype_cols), len(gam_res.params)))
    for r, c_idx in enumerate(subtype_cols):
        R[r, c_idx] = 1.0
    wald_res = gam_res.wald_test(R, scalar=True)
    p_subtype = float(np.asarray(wald_res.pvalue).ravel()[0])

    metric, state = parse_feature_name(feature)
    out = SubtypeFeatureResult(
        feature=feature,
        metric=metric,
        state=state,
        n=int(d.shape[0]),
        n_adhd_i=int((d["subtype"] == "ADHD-I").sum()),
        n_adhd_c=int((d["subtype"] == "ADHD-C").sum()),
        n_adhd_other=int((d["subtype"] == "ADHD-other").sum()),
        p_subtype=p_subtype,
        alpha_gam=float(alpha_best),
        edf_age_smooth=float(edf_smooth),
        aic_gam=float(gam_res.aic),
    )
    bundle = GAMBundle(result=gam_res, alpha=float(alpha_best), exog_columns=x_full.columns.tolist())
    return out, bundle


def run_casecontrol_set(
    data: pd.DataFrame,
    feature_cols: Sequence[str],
    include_site: bool,
    gam_basis_df: int,
    alpha_grid: np.ndarray,
    min_n: int,
) -> Tuple[pd.DataFrame, Dict[str, GAMBundle], pd.DataFrame]:
    rows: List[Dict] = []
    models: Dict[str, GAMBundle] = {}
    skipped: List[Tuple[str, str]] = []

    for feature in feature_cols:
        try:
            res, bundle = fit_casecontrol_feature(
                data=data,
                feature=feature,
                include_site=include_site,
                gam_basis_df=gam_basis_df,
                alpha_grid=alpha_grid,
                min_n=min_n,
            )
            rows.append(res.__dict__)
            models[feature] = bundle
        except Exception as exc:
            skipped.append((feature, str(exc)))

    out = pd.DataFrame(rows)
    if out.empty:
        raise RuntimeError("No EEG features were successfully fitted for the case-control analysis.")
    out["q_casecontrol"] = multipletests(out["p_casecontrol"], method="fdr_bh")[1]
    out["abs_beta_adhd_std"] = out["beta_adhd_std"].abs()
    out = out.sort_values(["p_casecontrol", "abs_beta_adhd_std"], ascending=[True, False]).reset_index(drop=True)
    skipped_df = pd.DataFrame(skipped, columns=["feature", "reason"])
    return out, models, skipped_df


def run_subtype_set(
    data: pd.DataFrame,
    feature_cols: Sequence[str],
    include_site: bool,
    gam_basis_df: int,
    alpha_grid: np.ndarray,
    min_n: int,
) -> Tuple[pd.DataFrame, Dict[str, GAMBundle], pd.DataFrame]:
    rows: List[Dict] = []
    models: Dict[str, GAMBundle] = {}
    skipped: List[Tuple[str, str]] = []

    for feature in feature_cols:
        try:
            res, bundle = fit_subtype_feature(
                data=data,
                feature=feature,
                include_site=include_site,
                gam_basis_df=gam_basis_df,
                alpha_grid=alpha_grid,
                min_n=min_n,
            )
            rows.append(res.__dict__)
            models[feature] = bundle
        except Exception as exc:
            skipped.append((feature, str(exc)))

    out = pd.DataFrame(rows)
    if out.empty:
        raise RuntimeError("No EEG features were successfully fitted for the ADHD subtype analysis.")
    out["q_subtype"] = multipletests(out["p_subtype"], method="fdr_bh")[1]
    out = out.sort_values("p_subtype", ascending=True).reset_index(drop=True)
    skipped_df = pd.DataFrame(skipped, columns=["feature", "reason"])
    return out, models, skipped_df


def get_covariate_adjusted_values(
    data: pd.DataFrame,
    feature: str,
    include_site: bool,
    gam_basis_df: int,
    alpha_grid: np.ndarray,
) -> ReducedAdjustmentBundle:
    keep_cols = [feature, "age", "sex_label", "site_label", "case_control_group"]
    d = data[keep_cols].copy()
    d = d.rename(columns={feature: "y", "sex_label": "sex", "site_label": "site", "case_control_group": "group"})
    d = d[d["group"].isin(["HC", "ADHD"])].dropna(subset=["y", "age", "sex"]).copy().reset_index(drop=True)
    if include_site:
        d = d.dropna(subset=["site"]).copy().reset_index(drop=True)

    x_red = build_casecontrol_exog(d, include_group=False, include_site=include_site)
    red_res, alpha_best, _ = fit_penalized_gam(
        y=d["y"],
        age=d["age"],
        exog_linear=x_red,
        gam_basis_df=gam_basis_df,
        alpha_grid=alpha_grid,
    )
    adjusted = d["y"].to_numpy(dtype=float) - np.asarray(red_res.fittedvalues).astype(float) + float(d["y"].mean())
    out_df = d[["group"]].copy()
    out_df["adjusted_y"] = adjusted
    return ReducedAdjustmentBundle(feature=feature, adjusted_df=out_df, alpha_gam=float(alpha_best))


def merge_case_and_subtype_results(case_df: pd.DataFrame, subtype_df: pd.DataFrame) -> pd.DataFrame:
    merged = case_df.merge(
        subtype_df[["feature", "p_subtype", "q_subtype", "n_adhd_i", "n_adhd_c", "n_adhd_other"]],
        on="feature",
        how="left",
    )
    merged["p_subtype"] = merged["p_subtype"].fillna(1.0)
    merged["q_subtype"] = merged["q_subtype"].fillna(1.0)
    return merged


def build_heatmap_matrix(results_df: pd.DataFrame, row_order: List[str], col_order: List[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    heat = np.full((len(row_order), len(col_order)), np.nan)
    sig_case = np.zeros_like(heat, dtype=bool)
    sig_sub = np.zeros_like(heat, dtype=bool)
    for _, row in results_df.iterrows():
        if row["metric"] not in row_order or str(row["state"]) not in col_order:
            continue
        i = row_order.index(row["metric"])
        j = col_order.index(str(row["state"]))
        heat[i, j] = row["beta_adhd_std"]
        sig_case[i, j] = row["q_casecontrol"] < 0.05
        sig_sub[i, j] = row["q_subtype"] < 0.05
    return heat, sig_case, sig_sub


def build_subject_level_summaries(merged: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    subj = merged.drop_duplicates(subset=["subject_id"]).copy()
    short_map = {"HC": "HC", "ADHD-I": "ADHD-I", "ADHD-C": "ADHD-C", "ADHD-other": "ADHD-other"}


    case_sub = subj.loc[subj["case_control_group"].isin(["HC", "ADHD"])].copy()
    total_eeg_n = int(subj.shape[0])
    rows = []
    if total_eeg_n > 0:
        hc_n = int((case_sub["case_control_group"] == "HC").sum())
        rows.append({
            "group": "HC",
            "display": "HC",
            "display_short": short_map["HC"],
            "n": hc_n,
            "pct_of_all_eeg": 100.0 * hc_n / total_eeg_n,
            "denominator_n": total_eeg_n,
        })
        for st in SUBTYPE_ORDER:
            n = int((case_sub["adhd_subtype"] == st).sum())
            rows.append({
                "group": st,
                "display": ADHD_SUBTYPE_DISPLAY.get(st, st),
                "display_short": short_map.get(st, st),
                "n": n,
                "pct_of_all_eeg": 100.0 * n / total_eeg_n,
                "denominator_n": total_eeg_n,
            })
    comp_df = pd.DataFrame(rows)


    rows2 = []
    subtype_sub = subj.loc[subj["adhd_subtype"].isin(SUBTYPE_ORDER)].copy()
    for st in SUBTYPE_ORDER:
        ss = subtype_sub.loc[subtype_sub["adhd_subtype"] == st].copy()
        n_total = int(ss.shape[0])
        n_with = int(ss["any_current_confirmed_nonadhd"].fillna(False).sum())
        n_without = int(n_total - n_with)
        pct_without = 100.0 * n_without / n_total if n_total > 0 else np.nan
        pct_with = 100.0 * n_with / n_total if n_total > 0 else np.nan
        rows2.append({
            "subtype": st,
            "display": ADHD_SUBTYPE_DISPLAY.get(st, st),
            "display_short": short_map.get(st, st),
            "n_total": n_total,
            "n_without_nonadhd": n_without,
            "n_with_nonadhd": n_with,
            "pct_without_nonadhd": pct_without,
            "pct_with_nonadhd": pct_with,
        })
    comorb_df = pd.DataFrame(rows2)
    return comp_df, comorb_df


def plot_casecontrol_composition(ax, comp_df: pd.DataFrame):


    palette = {
        "HC": "#C8CED4",
        "ADHD-I": "#F2A15E",
        "ADHD-C": "#D35A3A",
        "ADHD-other": "#8B3A1D",
    }
    if comp_df.empty:
        ax.axis("off")
        return

    x = np.arange(comp_df.shape[0])
    vals = comp_df["pct_of_all_eeg"].to_numpy(dtype=float)
    colors = [palette.get(g, "#999999") for g in comp_df["group"]]
    bars = ax.bar(x, vals, color=colors, width=0.72, edgecolor="none")
    ax.set_xticks(x)
    ax.set_xticklabels(
        comp_df["display_short"].tolist(),
        rotation=45,
        ha="right",
        rotation_mode="anchor",
        fontsize=10,
    )
    ax.set_ylabel("Proportion (%)")
    ax.set_ylim(0, max(vals.max() * 1.32, 24.0))
    for b, (_, row) in zip(bars, comp_df.iterrows()):
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            b.get_height() + 0.7,
            f"{row['pct_of_all_eeg']:.1f}%\n(N={int(row['n'])})",
            ha="center",
            va="bottom",
            fontsize=8.0,
        )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_subtype_comorbidity(ax, comorb_df: pd.DataFrame):
    if comorb_df.empty:
        ax.axis("off")
        return []

    x = np.arange(comorb_df.shape[0])
    without_vals = comorb_df["pct_without_nonadhd"].to_numpy(dtype=float)
    with_vals = comorb_df["pct_with_nonadhd"].to_numpy(dtype=float)
    colors = {"without": "#5B8FC6", "with": "#8A7CC2"}
    bars1 = ax.bar(
        x, without_vals, color=colors["without"], width=0.72,
        edgecolor="none", label="Without comorbidity",
    )
    bars2 = ax.bar(
        x, with_vals, bottom=without_vals, color=colors["with"], width=0.72,
        edgecolor="none", label="With comorbidity",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(
        comorb_df["display_short"].tolist(),
        rotation=45,
        ha="right",
        rotation_mode="anchor",
        fontsize=10,
    )
    ax.set_ylabel("Proportion (%)")
    ax.set_ylim(0, 100)

    for b, (_, row) in zip(bars1, comorb_df.iterrows()):
        h = float(b.get_height())
        if h >= 12:
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                h / 2.0,
                f"{int(row['n_without_nonadhd'])}\n({row['pct_without_nonadhd']:.1f}%)",
                ha="center",
                va="center",
                color="white",
                fontsize=8.0,
            )
    for b, (_, row) in zip(bars2, comorb_df.iterrows()):
        y0 = float(b.get_y())
        h = float(b.get_height())
        if h >= 12:
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                y0 + h / 2.0,
                f"{int(row['n_with_nonadhd'])}\n({row['pct_with_nonadhd']:.1f}%)",
                ha="center",
                va="center",
                color="white",
                fontsize=8.0,
            )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.03, 1.0),
        frameon=False,
        fontsize=7.5,
        handlelength=1.1,
        handletextpad=0.4,
        borderaxespad=0.0,
    )

    return []


def plot_heatmap(ax, results_df: pd.DataFrame):
    row_order = [
        "Global Coverage",
        "Global Frequency",
        "Duration Mean",
        "Duration CV",
        "Repeats Mean",
        "Repeats CV",
        "Coverage Entropy",
        "PP",
        "CF",
    ]
    col_order = [c for c in ["14", "48", "812", "1330", "3045", "145"] if c in results_df["state"].astype(str).unique().tolist()]
    heat, sig_case, sig_sub = build_heatmap_matrix(results_df, row_order, col_order)

    vmax = np.nanmax(np.abs(heat))
    vmax = max(float(vmax), 0.2) if not np.isnan(vmax) else 1.0
    masked_heat = np.ma.masked_invalid(heat)
    mesh = ax.pcolormesh(
        np.arange(len(col_order) + 1),
        np.arange(len(row_order) + 1),
        masked_heat,
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
        shading="flat",
        edgecolors="white",
        linewidth=0.6,
    )

    n_cols = len(col_order)
    n_rows = len(row_order)
    ax.set_xlim(-0.02, n_cols + 0.02)
    ax.set_ylim(0, n_rows)
    ax.invert_yaxis()
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks(np.arange(n_cols) + 0.5)
    ax.set_xticklabels([state_to_band_name(c) for c in col_order], rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticks(np.arange(n_rows) + 0.5)
    ax.set_yticklabels([display_metric_name(m) for m in row_order])
    ax.tick_params(axis="x", length=0, pad=1)
    ax.tick_params(axis="y", length=0, pad=1)
    for spine in ("top", "right", "left", "bottom"):
        ax.spines[spine].set_visible(False)

    circle_edge = "#2B2B2B"
    diamond_face = "#6C63A6"

    for i in range(n_rows):
        for j in range(n_cols):
            if np.isnan(heat[i, j]):
                continue
            x = j + 0.5
            y = i + 0.5
            if sig_case[i, j]:
                sc = ax.scatter(
                    x,
                    y,
                    s=74,
                    facecolors="none",
                    edgecolors=circle_edge,
                    linewidths=1.1,
                    marker="o",
                    zorder=3,
                )
                sc.set_path_effects([
                    path_effects.withStroke(linewidth=1.5, foreground="white"),
                ])
            if sig_sub[i, j]:
                ax.scatter(
                    x,
                    y,
                    s=22,
                    facecolors=diamond_face,
                    edgecolors="white",
                    linewidths=0.4,
                    marker="D",
                    zorder=4,
                )

    legend_items = [
        Line2D(
            [0], [0], marker="o", color="none", markerfacecolor="none",
            markeredgecolor=circle_edge, markersize=7.2, linewidth=0,
            label=r"ADHD vs HC $q_{FDR}<0.05$",
        ),
        Line2D(
            [0], [0], marker="D", color="none", markerfacecolor=diamond_face,
            markeredgecolor="white", markeredgewidth=0.4, markersize=5.4, linewidth=0,
            label=r"ADHD subtype $q_{FDR}<0.05$",
        ),
    ]
    return mesh, legend_items


def plot_adjusted_group_distribution(
    ax,
    adjusted_bundle: ReducedAdjustmentBundle,
    feature: str,
    results_df: pd.DataFrame,
    panel_label: Optional[str] = None,
    plot_style: str = "violin",
):
    d = adjusted_bundle.adjusted_df.copy()
    row = results_df.loc[results_df["feature"] == feature].iloc[0]

    groups = ["HC", "ADHD"]
    data_list = [d.loc[d["group"] == g, "adjusted_y"].to_numpy(dtype=float) for g in groups]
    positions = [1, 2]

    hc_color = GROUP_COLORS["HC"]
    adhd_color = GROUP_COLORS["ADHD"]
    body_colors = [hc_color, adhd_color]

    if plot_style == "violin":
        parts = ax.violinplot(
            data_list,
            positions=positions,
            widths=0.82,
            showmeans=False,
            showmedians=False,
            showextrema=False,
            bw_method=0.30,
            points=200,
        )
        for body, color in zip(parts["bodies"], body_colors):
            body.set_facecolor(color)
            body.set_edgecolor(color)
            body.set_alpha(0.62)
            body.set_linewidth(0.8)

    bp = ax.boxplot(
        data_list,
        positions=positions,
        widths=0.20,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#111111", "linewidth": 0.95, "solid_capstyle": "butt"},
        boxprops={"facecolor": "white", "edgecolor": "#333333", "linewidth": 0.75},
        whiskerprops={"color": "#444444", "linewidth": 0.70},
        capprops={"color": "#444444", "linewidth": 0.70},
    )
    for patch in bp["boxes"]:
        patch.set_zorder(3)
    for med in bp["medians"]:
        med.set_zorder(4)

    if panel_label is not None:
        add_panel_letter(ax, panel_label, x=-0.30, y=1.04)

    ax.set_title("")
    ax.set_xticks([])
    ax.set_xlabel("")
    ax.tick_params(axis="x", which="both", length=0)
    ax.tick_params(axis="y", labelsize=6.6, pad=1.0)
    ax.set_ylabel(
        wrap_title(nice_feature_label(feature), width=12),
        rotation=90,
        labelpad=2,
        fontsize=7.0,
    )


    ax.text(
        0.09,
        1.03,
        "q = " + format_pvalue_for_plot(row["q_casecontrol"]),
        transform=ax.transAxes,
        va="bottom",
        ha="left",
        fontsize=6.6,
        color="#333333",
        clip_on=False,
    )

    y_all = np.concatenate([x for x in data_list if len(x) > 0])
    if len(y_all) > 0:
        y_min = float(np.nanmin(y_all))
        y_max = float(np.nanmax(y_all))
        y_rng = y_max - y_min
        if y_rng <= 0:
            y_rng = max(abs(y_max), 1.0) * 0.1 + 1e-6
        pad = 0.08 * y_rng
        ax.set_ylim(y_min - pad, y_max + pad)
    ax.set_xlim(0.45, 2.55)


def assign_exclusive_casecontrol_group(df: pd.DataFrame) -> pd.Series:

    out = pd.Series(pd.NA, index=df.index, dtype="object")
    out.loc[df["case_control_group"].eq("HC")] = "HC"
    adhd_only_mask = df["adhd_case"].fillna(False) & ~df["any_current_confirmed_nonadhd"].fillna(False)
    out.loc[adhd_only_mask] = "ADHD"
    return out


def build_inclusive_exclusive_concordance(inclusive_results: pd.DataFrame, exclusive_results: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, float]]:
    inc = inclusive_results[
        ["feature", "metric", "state", "beta_adhd_raw", "beta_adhd_std", "p_casecontrol", "q_casecontrol"]
    ].copy().rename(
        columns={
            "beta_adhd_raw": "beta_raw_inclusive",
            "beta_adhd_std": "beta_std_inclusive",
            "p_casecontrol": "p_casecontrol_inclusive",
            "q_casecontrol": "q_casecontrol_inclusive",
        }
    )
    exc = exclusive_results[
        ["feature", "metric", "state", "beta_adhd_raw", "beta_adhd_std", "p_casecontrol", "q_casecontrol"]
    ].copy().rename(
        columns={
            "beta_adhd_raw": "beta_raw_exclusive",
            "beta_adhd_std": "beta_std_exclusive",
            "p_casecontrol": "p_casecontrol_exclusive",
            "q_casecontrol": "q_casecontrol_exclusive",
        }
    )
    df = inc.merge(exc, on=["feature", "metric", "state"], how="inner")
    if df.empty:
        return df, {"n_features": 0}

    df["band"] = df["state"].astype(str).apply(state_to_band_name)
    x = pd.to_numeric(df["beta_std_inclusive"], errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(df["beta_std_exclusive"], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    df = df.loc[valid].copy().reset_index(drop=True)
    x = x[valid]
    y = y[valid]

    df["same_direction"] = (np.sign(x) * np.sign(y) >= 0) | (np.isclose(x, 0.0)) | (np.isclose(y, 0.0))
    df["sig_inclusive"] = df["q_casecontrol_inclusive"] < 0.05
    df["sig_exclusive"] = df["q_casecontrol_exclusive"] < 0.05
    df["sig_overlap"] = df["sig_inclusive"] & df["sig_exclusive"]
    df["abs_std_diff"] = np.abs(df["beta_std_exclusive"] - df["beta_std_inclusive"])

    stats = {
        "n_features": int(df.shape[0]),
        "n_sig_inclusive": int(df["sig_inclusive"].sum()),
        "n_sig_exclusive": int(df["sig_exclusive"].sum()),
        "n_sig_overlap": int(df["sig_overlap"].sum()),
        "same_direction_n": int(df["same_direction"].sum()),
        "same_direction_pct": float(100.0 * df["same_direction"].mean()) if len(df) else np.nan,
        "median_abs_std_diff": float(np.nanmedian(df["abs_std_diff"])) if len(df) else np.nan,
        "pearson_r": np.nan,
        "pearson_p": np.nan,
        "spearman_rho": np.nan,
        "spearman_p": np.nan,
    }
    if len(df) >= 2:
        try:
            r, p = pearsonr(x, y)
            stats["pearson_r"] = float(r)
            stats["pearson_p"] = float(p)
        except Exception:
            pass
        try:
            rho, p2 = spearmanr(x, y)
            stats["spearman_rho"] = float(rho)
            stats["spearman_p"] = float(p2)
        except Exception:
            pass
    return df, stats


def plot_effect_concordance(ax, concord_df: pd.DataFrame, stats: Dict[str, float]):
    if concord_df.empty:
        ax.axis("off")
        return []

    band_order = ["delta", "theta", "alpha", "beta", "gamma", "broadband"]
    band_colors = {
        "delta": "#2A9D8F",
        "theta": "#8AC6BD",
        "alpha": "#B7B7B7",
        "beta": "#D5AE63",
        "gamma": "#C77D5E",
        "broadband": "#5B8FC6",
    }

    x = concord_df["beta_std_inclusive"].to_numpy(dtype=float)
    y = concord_df["beta_std_exclusive"].to_numpy(dtype=float)
    lim = float(np.nanmax(np.abs(np.concatenate([x, y])))) if len(concord_df) else 0.25
    lim = max(lim * 1.15, 0.18)

    ax.axhline(0, color="#D0D0D0", linewidth=0.8, zorder=0)
    ax.axvline(0, color="#D0D0D0", linewidth=0.8, zorder=0)
    ax.plot([-lim, lim], [-lim, lim], linestyle="--", color="#8A8A8A", linewidth=0.9, zorder=1)

    handles = []
    for band in band_order:
        sub = concord_df.loc[concord_df["band"] == band].copy()
        if sub.empty:
            continue
        ax.scatter(
            sub["beta_std_inclusive"],
            sub["beta_std_exclusive"],
            s=34,
            color=band_colors.get(band, "#777777"),
            edgecolors="white",
            linewidths=0.45,
            alpha=0.95,
            zorder=2,
            label=band,
        )
        handles.append(
            Line2D([0], [0], marker="o", color="none",
                   markerfacecolor=band_colors.get(band, "#777777"),
                   markeredgecolor="white", markeredgewidth=0.45,
                   markersize=5.6, linewidth=0, label=band)
        )

    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_box_aspect(1.0)
    ax.set_xlabel("All ADHD vs HC (SD)")
    ax.set_ylabel("ADHD-only vs HC (SD)")
    ax.margins(x=0.02, y=0.02)

    r_val = stats.get('pearson_r', np.nan)
    txt = f"r = {r_val:.2f}" if np.isfinite(r_val) else "r = NA"
    ax.text(
        0.03, 0.97, txt,
        transform=ax.transAxes, va="top", ha="left",
        fontsize=8.5,
    )
    ax.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        frameon=False,
        ncol=1,
        fontsize=8.0,
        handletextpad=0.4,
        labelspacing=0.45,
        borderaxespad=0.0,
    )
    return handles


def save_main_figure(
    out_prefix: str,
    results_df: pd.DataFrame,
    subtype_comp_df: pd.DataFrame,
    subtype_comorb_df: pd.DataFrame,
    concord_df: pd.DataFrame,
    concord_stats: Dict[str, float],
    width_cm: float,
    height_cm: float,
) -> Tuple[str, str]:
    set_publication_style(base_fontsize=10.0)
    fig = plt.figure(figsize=(cm_to_inch(width_cm), cm_to_inch(height_cm)), constrained_layout=False)

    outer = fig.add_gridspec(
        2,
        2,
        left=0.070,
        right=0.965,
        top=0.94,
        bottom=0.08,
        width_ratios=[0.84, 1.26],
        height_ratios=[1.0, 1.0],
        hspace=0.58,
        wspace=0.52,
    )

    ax_comp = fig.add_subplot(outer[0, 0])
    add_panel_letter(ax_comp, "A", x=-0.18, y=1.06)
    plot_casecontrol_composition(ax_comp, subtype_comp_df)

    right_top = outer[0, 1].subgridspec(1, 2, width_ratios=[0.94, 0.04], wspace=0.08)
    ax_heat = fig.add_subplot(right_top[0, 0])
    cax = fig.add_subplot(right_top[0, 1])
    add_panel_letter(ax_heat, "B", x=-0.12, y=1.18)
    ax_heat.set_anchor("E")
    mesh, legend_items = plot_heatmap(ax_heat, results_df)
    cbar = fig.colorbar(mesh, cax=cax)
    cbar.set_label("ADHD − HC (SD)")
    cbar.outline.set_linewidth(0.6)
    ax_heat.legend(
        handles=legend_items,
        loc="upper center",
        bbox_to_anchor=(0.50, 1.22),
        ncol=2,
        frameon=False,
        handletextpad=0.35,
        columnspacing=1.2,
        borderaxespad=0.0,
        fontsize=8.0,
    )

    ax_comorb = fig.add_subplot(outer[1, 0])
    add_panel_letter(ax_comorb, "C", x=-0.18, y=1.06)
    plot_subtype_comorbidity(ax_comorb, subtype_comorb_df)
    ax_comorb.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        frameon=False,
        fontsize=8.0,
        ncol=1,
        handlelength=1.1,
        handletextpad=0.4,
        labelspacing=0.45,
        borderaxespad=0.0,
    )

    ax_conc = fig.add_subplot(outer[1, 1])
    add_panel_letter(ax_conc, "D", x=-0.12, y=1.06)
    plot_effect_concordance(ax_conc, concord_df, concord_stats)

    png_path = f"{out_prefix}.png"
    pdf_path = f"{out_prefix}.pdf"
    fig.savefig(png_path, dpi=500, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def save_supplementary_violins_pdf(
    pdf_path: str,
    data: pd.DataFrame,
    results_df: pd.DataFrame,
    exclude_features: Sequence[str],
    include_site: bool,
    gam_basis_df: int,
    alpha_grid: np.ndarray,
    plot_style: str = "violin",
    ncols: int = 6,
    nrows: int = 5,
    width_cm: float = 18.5,
    height_cm: float = 18.5,
    sig_only: bool = True,
) -> Optional[str]:


    set_publication_style(base_fontsize=7.4)

    exclude_set = set(exclude_features)
    if sig_only:
        candidates = results_df.loc[results_df["q_casecontrol"] < 0.05, "feature"].tolist()
    else:
        candidates = results_df["feature"].tolist()
    feature_list = [f for f in candidates if f not in exclude_set]

    if not feature_list:
        return None

    nrows = max(nrows, int(math.ceil(len(feature_list) / ncols)))
    height_cm = max(height_cm, 0.7 + nrows * 3.3 + 0.35)
    per_page = ncols * nrows
    with PdfPages(pdf_path) as pdf:
        for page_idx, start in enumerate(range(0, len(feature_list), per_page), start=1):
            chunk = feature_list[start:start + per_page]
            fig, axes = plt.subplots(
                nrows=nrows,
                ncols=ncols,
                figsize=(cm_to_inch(width_cm), cm_to_inch(height_cm)),
                constrained_layout=False,
            )
            axes = np.atleast_1d(axes).ravel()
            fig.subplots_adjust(
                left=0.055, right=0.990, top=0.935, bottom=0.045,
                hspace=0.60, wspace=0.85,
            )
            fig.legend(
                handles=make_group_legend_handles(),
                handler_map=group_handler_map(),
                loc="upper center",
                bbox_to_anchor=(0.5, 0.985),
                ncol=2,
                frameon=False,
                handletextpad=0.45,
                columnspacing=1.4,
                handleheight=1.4,
                handlelength=1.2,
                borderaxespad=0.0,
                fontsize=8.0,
            )

            for ax, feat in zip(axes, chunk):
                try:
                    bundle = get_covariate_adjusted_values(
                        data=data,
                        feature=feat,
                        include_site=include_site,
                        gam_basis_df=gam_basis_df,
                        alpha_grid=alpha_grid,
                    )
                    plot_adjusted_group_distribution(
                        ax=ax,
                        adjusted_bundle=bundle,
                        feature=feat,
                        results_df=results_df,
                        panel_label=None,
                        plot_style=plot_style,
                    )
                except Exception:
                    ax.axis("off")
            for ax in axes[len(chunk):]:
                ax.axis("off")

            pdf.savefig(fig)
            plt.close(fig)

    return pdf_path


def write_summary_file(
    path: str,
    demo_summary: Dict[str, float],
    class_summary: ClassificationSummary,
    hc_definition: str,
    include_site: bool,
    results_df: pd.DataFrame,
) -> None:
    lines = []
    lines.append("HBN EEG microstate ADHD case-control and subtype analysis summary\n\n")
    lines.append(f"HC definition used for main analysis: {hc_definition}\n")
    lines.append(f"Site included as covariate: {include_site}\n\n")
    lines.append(f"EEG subjects: {demo_summary['micro_n']}\n")
    lines.append(f"Subjects with age+sex after fallback: {demo_summary['final_age_sex_available_n']}\n")
    lines.append(f"Subjects with known site: {demo_summary['known_site_n']}\n")
    lines.append(f"Subjects using phenotype fallback: {demo_summary['fallback_from_pheno_n']}\n\n")
    lines.append(f"Diagnosis rows / subjects: {class_summary.total_subjects}\n")
    lines.append(f"ADHD cases (current + confirmed canonical subtype): {class_summary.adhd_cases}\n")
    lines.append(f"  ADHD-I: {class_summary.adhd_i}\n")
    lines.append(f"  ADHD-C: {class_summary.adhd_c}\n")
    lines.append(f"  ADHD-other (H/I + other specified): {class_summary.adhd_other}\n")
    lines.append(f"HC relaxed definition (no confirmed actual dx, not incomplete): {class_summary.hc_relaxed_no_confirmed}\n")
    lines.append(f"HC main explicit-no-dx definition: {class_summary.hc_explicit_no_dx}\n")
    lines.append(f"Incomplete evaluation: {class_summary.incomplete_eval}\n")
    lines.append(f"Any confirmed actual diagnosis: {class_summary.any_confirmed_actual_dx}\n")
    lines.append(f"Any current+confirmed non-ADHD diagnosis: {class_summary.any_current_confirmed_nonadhd}\n\n")
    lines.append(
        f"Significant ADHD vs HC effects after FDR: {int((results_df['q_casecontrol'] < 0.05).sum())}\n"
    )
    lines.append(
        f"Significant ADHD subtype omnibus effects after FDR: {int((results_df['q_subtype'] < 0.05).sum())}\n"
    )
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="HBN EEG microstate multimer ADHD-informed GAM analyses")
    parser.add_argument("--basic_csv", required=True, help="Path to Basic_Demos CSV")
    parser.add_argument("--micro_csv", required=True, help="Path to EEG microstate feature CSV")
    parser.add_argument("--diag_csv", required=True, help="Path to Diagnosis_ClinicianConsensus CSV")
    parser.add_argument("--phenotype_csv", default=None, help="Optional phenotype.csv with fallback age/sex")
    parser.add_argument("--outdir", default="hbn_adhd_informed_outputs", help="Output directory")
    parser.add_argument("--no_site", action="store_true", help="Do not include site as a covariate")
    parser.add_argument("--plot_style", choices=["violin", "box"], default="violin", help="Style for supplementary distributions")
    parser.add_argument("--gam_basis_df", type=int, default=12, help="Basis dimension for the penalized cubic B-spline smooth of age")
    parser.add_argument("--gam_alpha_min_log10", type=float, default=-3.0, help="Lower log10 bound for the GAM alpha grid")
    parser.add_argument("--gam_alpha_max_log10", type=float, default=6.0, help="Upper log10 bound for the GAM alpha grid")
    parser.add_argument("--gam_alpha_grid_n", type=int, default=10, help="Number of alpha values in the GAM alpha grid")
    parser.add_argument("--min_n_feature", type=int, default=50, help="Minimum n required to fit a feature")
    parser.add_argument("--figure_width_cm", type=float, default=18.5, help="Main figure width in cm")
    parser.add_argument("--figure_height_cm", type=float, default=13.6, help="Main figure height in cm")
    parser.add_argument("--supp_all_features", action="store_true",
                        help="If set, supplementary PDF includes all fitted features; default shows only FDR-significant ADHD-HC features")
    parser.add_argument("--skip_supplementary", action="store_true", help="Skip supplementary violin PDF to speed up execution")
    args = parser.parse_args()

    include_site = not args.no_site
    os.makedirs(args.outdir, exist_ok=True)

    basic = pd.read_csv(args.basic_csv)
    micro = pd.read_csv(args.micro_csv)
    diag = pd.read_csv(args.diag_csv, low_memory=False)
    phenotype = pd.read_csv(args.phenotype_csv) if args.phenotype_csv else None

    merged_micro, subject_demo, demo_summary = prepare_demographics(basic=basic, micro=micro, phenotype=phenotype)
    class_df, class_summary = classify_diagnoses(diag)

    merged = merged_micro.merge(class_df, on="subject_id", how="left")

    merged["case_control_group"] = merged["case_control_group_explicit"]
    merged["case_control_group_exclusive"] = assign_exclusive_casecontrol_group(merged)

    subtype_comp_df, subtype_comorb_df = build_subject_level_summaries(merged)
    subtype_comp_df.to_csv(os.path.join(args.outdir, "subtype_casecontrol_sample_composition.csv"), index=False)
    subtype_comorb_df.to_csv(os.path.join(args.outdir, "subtype_comorbidity_within_adhd.csv"), index=False)

    eeg_diag = merged.drop_duplicates(subset=["subject_id"]).copy()
    eeg_diag["has_age_sex"] = eeg_diag[["age", "sex_label"]].notna().all(axis=1)
    eeg_diag["has_age_sex_site"] = eeg_diag[["age", "sex_label", "site_label"]].notna().all(axis=1)

    diag_count_rows = []
    for subset_name, mask in [
        ("all_eeg_subjects", pd.Series(True, index=eeg_diag.index)),
        ("eeg_with_age_sex", eeg_diag["has_age_sex"]),
        ("eeg_with_age_sex_site", eeg_diag["has_age_sex_site"]),
    ]:
        sub = eeg_diag.loc[mask].copy()
        diag_count_rows.extend(
            [
                {"subset": subset_name, "label": "ADHD_all_subtypes_current_confirmed", "n": int(sub["adhd_case"].fillna(False).sum())},
                {"subset": subset_name, "label": "ADHD_only_no_current_nonADHD", "n": int((sub["adhd_case"].fillna(False) & ~sub["any_current_confirmed_nonadhd"].fillna(False)).sum())},
                {"subset": subset_name, "label": "HC_explicit_no_dx", "n": int(sub["hc_explicit_no_dx"].fillna(False).sum())},
            ]
        )
    pd.DataFrame(diag_count_rows).to_csv(
        os.path.join(args.outdir, "diagnosis_group_counts_across_eeg_subsets.csv"),
        index=False,
    )

    feature_cols = get_eeg_feature_columns(micro)
    alpha_grid = np.logspace(args.gam_alpha_min_log10, args.gam_alpha_max_log10, args.gam_alpha_grid_n)


    casecontrol_df = merged[merged["case_control_group"].isin(["HC", "ADHD"])].copy()
    subtype_df = merged[merged["adhd_subtype"].isin(SUBTYPE_ORDER)].copy()
    if include_site:
        casecontrol_df = casecontrol_df.dropna(subset=["site_label"]).copy()
        subtype_df = subtype_df.dropna(subset=["site_label"]).copy()

    case_results, case_models, case_skipped = run_casecontrol_set(
        data=casecontrol_df,
        feature_cols=feature_cols,
        include_site=include_site,
        gam_basis_df=args.gam_basis_df,
        alpha_grid=alpha_grid,
        min_n=args.min_n_feature,
    )
    subtype_results, subtype_models, subtype_skipped = run_subtype_set(
        data=subtype_df,
        feature_cols=feature_cols,
        include_site=include_site,
        gam_basis_df=args.gam_basis_df,
        alpha_grid=alpha_grid,
        min_n=args.min_n_feature,
    )
    combined_results = merge_case_and_subtype_results(case_results, subtype_results)
    combined_results = combined_results.sort_values(["p_casecontrol", "p_subtype"], ascending=[True, True]).reset_index(drop=True)


    exclusive_casecontrol_df = merged[merged["case_control_group_exclusive"].isin(["HC", "ADHD"])].copy()
    if include_site:
        exclusive_casecontrol_df = exclusive_casecontrol_df.dropna(subset=["site_label"]).copy()

    exclusive_casecontrol_model_df = exclusive_casecontrol_df.copy()
    if "case_control_group" in exclusive_casecontrol_model_df.columns:
        exclusive_casecontrol_model_df = exclusive_casecontrol_model_df.drop(columns=["case_control_group"])
    exclusive_casecontrol_model_df = exclusive_casecontrol_model_df.rename(
        columns={"case_control_group_exclusive": "case_control_group"}
    )

    exclusive_results, exclusive_models, exclusive_skipped = run_casecontrol_set(
        data=exclusive_casecontrol_model_df,
        feature_cols=feature_cols,
        include_site=include_site,
        gam_basis_df=args.gam_basis_df,
        alpha_grid=alpha_grid,
        min_n=args.min_n_feature,
    )
    exclusive_results = exclusive_results.sort_values(["p_casecontrol", "abs_beta_adhd_std"], ascending=[True, False]).reset_index(drop=True)

    concord_df, concord_stats = build_inclusive_exclusive_concordance(case_results, exclusive_results)

    case_results.to_csv(os.path.join(args.outdir, "inclusive_casecontrol_results.csv"), index=False)
    subtype_results.to_csv(os.path.join(args.outdir, "subtype_results.csv"), index=False)
    combined_results.to_csv(os.path.join(args.outdir, "combined_results.csv"), index=False)
    exclusive_results.to_csv(os.path.join(args.outdir, "exclusive_casecontrol_results.csv"), index=False)
    concord_df.to_csv(os.path.join(args.outdir, "inclusive_vs_exclusive_effect_concordance.csv"), index=False)

    if not case_skipped.empty:
        case_skipped.to_csv(os.path.join(args.outdir, "casecontrol_skipped_features.csv"), index=False)
    if not subtype_skipped.empty:
        subtype_skipped.to_csv(os.path.join(args.outdir, "subtype_skipped_features.csv"), index=False)
    if not exclusive_skipped.empty:
        exclusive_skipped.to_csv(os.path.join(args.outdir, "exclusive_casecontrol_skipped_features.csv"), index=False)

    stats_txt = [
        "Inclusive vs exclusive ADHD-HC effect-size concordance\n",
        f"n_features = {concord_stats.get('n_features', 0)}\n",
        f"Pearson r = {concord_stats.get('pearson_r', np.nan):.6f}\n",
        f"Pearson p = {concord_stats.get('pearson_p', np.nan):.6g}\n",
        f"Spearman rho = {concord_stats.get('spearman_rho', np.nan):.6f}\n",
        f"Spearman p = {concord_stats.get('spearman_p', np.nan):.6g}\n",
        f"Same direction = {concord_stats.get('same_direction_n', 0)}/{concord_stats.get('n_features', 0)} ({concord_stats.get('same_direction_pct', np.nan):.1f}%)\n",
        f"Significant overlap = {concord_stats.get('n_sig_overlap', 0)}\n",
        f"Median |delta standardized effect| = {concord_stats.get('median_abs_std_diff', np.nan):.6f}\n",
    ]
    with open(os.path.join(args.outdir, "inclusive_vs_exclusive_effect_concordance_stats.txt"), "w", encoding="utf-8") as f:
        f.writelines(stats_txt)

    fig_prefix = os.path.join(args.outdir, "main_figure_adhd_casecontrol")
    main_png, main_pdf = save_main_figure(
        out_prefix=fig_prefix,
        results_df=combined_results,
        subtype_comp_df=subtype_comp_df,
        subtype_comorb_df=subtype_comorb_df,
        concord_df=concord_df,
        concord_stats=concord_stats,
        width_cm=args.figure_width_cm,
        height_cm=args.figure_height_cm,
    )

    supp_result = None
    if not args.skip_supplementary:
        supp_pdf_path = os.path.join(args.outdir, "supplementary_violins_adhd_casecontrol.pdf")
        supp_result = save_supplementary_violins_pdf(
            pdf_path=supp_pdf_path,
            data=casecontrol_df,
            results_df=combined_results,
            exclude_features=[],
            include_site=include_site,
            gam_basis_df=args.gam_basis_df,
            alpha_grid=alpha_grid,
            plot_style=args.plot_style,
            sig_only=not args.supp_all_features,
        )

    write_summary_file(
        path=os.path.join(args.outdir, "analysis_summary.txt"),
        demo_summary=demo_summary,
        class_summary=class_summary,
        hc_definition="explicit_no_dx",
        include_site=include_site,
        results_df=combined_results,
    )
    with open(os.path.join(args.outdir, "analysis_summary.txt"), "a", encoding="utf-8") as f:
        f.write(f"\nInclusive case-control sample subjects: {casecontrol_df['subject_id'].nunique()}\n")
        f.write(f"  HC: {int((casecontrol_df['case_control_group'] == 'HC').sum())}\n")
        f.write(f"  ADHD (inclusive): {int((casecontrol_df['case_control_group'] == 'ADHD').sum())}\n")
        f.write(f"Exclusive case-control sample subjects: {exclusive_casecontrol_df['subject_id'].nunique()}\n")
        f.write(f"  HC: {int((exclusive_casecontrol_df['case_control_group_exclusive'] == 'HC').sum())}\n")
        f.write(f"  ADHD-only: {int((exclusive_casecontrol_df['case_control_group_exclusive'] == 'ADHD').sum())}\n")
        f.write(f"Concordance Pearson r: {concord_stats.get('pearson_r', np.nan):.4f}\n")
        f.write(f"Concordance Spearman rho: {concord_stats.get('spearman_rho', np.nan):.4f}\n")
        f.write(f"Same-direction proportion: {concord_stats.get('same_direction_pct', np.nan):.1f}%\n")

    print("HC definition: explicit_no_dx")
    print(f"Include site: {include_site}")
    print(f"Inclusive case-control sample (HC + all ADHD subtypes): {casecontrol_df['subject_id'].nunique()} subjects")
    print(f"  HC: {int((casecontrol_df['case_control_group'] == 'HC').sum())}")
    print(f"  ADHD (inclusive): {int((casecontrol_df['case_control_group'] == 'ADHD').sum())}")
    print(f"Exclusive case-control sample (HC + ADHD-only): {exclusive_casecontrol_df['subject_id'].nunique()} subjects")
    print(f"  HC: {int((exclusive_casecontrol_df['case_control_group_exclusive'] == 'HC').sum())}")
    print(f"  ADHD-only: {int((exclusive_casecontrol_df['case_control_group_exclusive'] == 'ADHD').sum())}")
    print(f"Subtype sample (inclusive ADHD): {subtype_df['subject_id'].nunique()} subjects")
    print(f"  ADHD-I: {int((subtype_df['adhd_subtype'] == 'ADHD-I').sum())}")
    print(f"  ADHD-C: {int((subtype_df['adhd_subtype'] == 'ADHD-C').sum())}")
    print(f"  ADHD-other: {int((subtype_df['adhd_subtype'] == 'ADHD-other').sum())}")
    print(f"Significant ADHD vs HC effects (inclusive FDR): {int((combined_results['q_casecontrol'] < 0.05).sum())}")
    print(f"Significant ADHD vs HC effects (exclusive FDR): {int((exclusive_results['q_casecontrol'] < 0.05).sum())}")
    print(f"Significant subtype effects (FDR): {int((combined_results['q_subtype'] < 0.05).sum())}")
    print(f"Concordance Pearson r: {concord_stats.get('pearson_r', np.nan):.4f}")
    print(f"Concordance Spearman rho: {concord_stats.get('spearman_rho', np.nan):.4f}")
    print(f"Main figure PNG: {main_png}")
    print(f"Main figure PDF: {main_pdf}")
    if supp_result:
        print(f"Supplementary violin PDF: {supp_result}")
    else:
        print("Supplementary violin PDF: (none — no additional features to show)")


if __name__ == "__main__":
    main()
