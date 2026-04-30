"""
Example:
!python codes_figure5.py \
  --feature_csv Features_F3.csv \
  --diag_csv Diagnosis_ClinicianConsensus.csv \
  --demo_csv Basic_Demos.csv \
  --phenotype_csv phenotype.csv \
  --external_asd_csv Features_F3_asd2.csv \
  --external_mdd_csv Features_F3_pxy2.csv \
  --out_dir figure5 \
  --outer_folds 5 \
  --inner_folds 5 \
  --bootstrap_reps 2000 \
  --permutation_reps 5000
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import warnings
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

os.environ.pop("MPLBACKEND", None)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm
from statsmodels.gam.api import BSplines, GLMGam

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

HC_GROUP = "HC"
ADHD_GROUP = "ADHD"
OTHERDX_GROUP = "non-ADHD"
ASD_GROUP = "ASD"
MDD_GROUP = "MDD"

NO_DIAGNOSIS = "No Diagnosis Given"
INCOMPLETE_EVAL = "No Diagnosis Given: Incomplete Eval"
ADMIN_NODX_LABELS = {NO_DIAGNOSIS, INCOMPLETE_EVAL}

ADHD_EXACT_LABELS = {
    "ADHD-Combined Type",
    "ADHD-Inattentive Type",
    "ADHD-Hyperactive/Impulsive Type",
    "Other Specified Attention-Deficit/Hyperactivity Disorder",
    "Unspecified Attention-Deficit/Hyperactivity Disorder",
}
BAND_CODE_TO_NAME = {
    "14": "delta",
    "48": "theta",
    "145": "broadband",
    "812": "alpha",
    "1330": "beta",
    "3045": "gamma",
}
KNOWN_BAND_ORDER = ["delta", "theta", "alpha", "beta", "gamma", "broadband", "unsuffixed"]
BAND_NAME_ALIASES = {
    "delta": "delta",
    "theta": "theta",
    "alpha": "alpha",
    "beta": "beta",
    "gamma": "gamma",
    "broadband": "broadband",
    "broad": "broadband",
    "bb": "broadband",
    "14": "delta",
    "48": "theta",
    "812": "alpha",
    "1330": "beta",
    "3045": "gamma",
    "145": "broadband",
}

SEX_MAP = {
    0: "Male",
    0.0: "Male",
    "0": "Male",
    1: "Female",
    1.0: "Female",
    "1": "Female",
    "m": "Male",
    "male": "Male",
    "f": "Female",
    "female": "Female",
    "M": "Male",
    "F": "Female",
}

METRIC_ORDER = ["roc_auc", "balanced_accuracy", "sensitivity", "specificity"]
TASK_ORDER = ["source_internal", "crossapply_internal", "external_asd", "external_mdd"]
TASK_COLORS = {
    "source_internal": "#3366AA",
    "crossapply_internal": "#B36A6A",
    "external_asd": "#6A9E6E",
    "external_mdd": "#8E6AB3",
}
TASK_LABELS = {
    ("axis1", "source_internal"): "Internal ADHD-only vs HC",
    ("axis1", "crossapply_internal"): "Internal non-ADHD vs HC\n(ADHD-trained axis)",
    ("axis1", "external_asd"): "External ASD vs HC\n(ADHD-trained axis)",
    ("axis1", "external_mdd"): "External MDD vs HC\n(ADHD-trained axis)",
    ("axis2", "source_internal"): "Internal non-ADHD vs HC",
    ("axis2", "crossapply_internal"): "Internal ADHD-only vs HC\n(non-ADHD-trained axis)",
    ("axis2", "external_asd"): "External ASD vs HC\n(non-ADHD-trained axis)",
    ("axis2", "external_mdd"): "External MDD vs HC\n(non-ADHD-trained axis)",
}

MARKER_MAP = {
    "source_internal": "o",
    "crossapply_internal": "s",
    "external_asd": "^",
    "external_mdd": "D",
}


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


def canonicalize_sex_value(value: object) -> str | np.nan:
    if pd.isna(value):
        return np.nan
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        if int(value) == 0:
            return "Male"
        if int(value) == 1:
            return "Female"
    if isinstance(value, (np.floating, float)) and not pd.isna(value):
        if float(value) == 0.0:
            return "Male"
        if float(value) == 1.0:
            return "Female"
    s = str(value).strip()
    if s == "":
        return np.nan
    if s in SEX_MAP:
        return SEX_MAP[s]
    lowered = s.lower()
    if lowered in {"0", "m", "male"}:
        return "Male"
    if lowered in {"1", "f", "female"}:
        return "Female"
    return np.nan


def sex_label_to_female_indicator(value: object) -> float | np.nan:
    if pd.isna(value):
        return np.nan
    return 1.0 if str(value) == "Female" else 0.0 if str(value) == "Male" else np.nan


def _clean_subject_id_series(series: pd.Series) -> pd.Series:
    return series.apply(lambda x: np.nan if pd.isna(x) else str(x).strip())


def ensure_unique_nonmissing_subject_ids(df: pd.DataFrame, dataset_name: str) -> None:
    if "subject_id" not in df.columns:
        raise ValueError(f"{dataset_name} is missing a subject_id column.")
    s = _clean_subject_id_series(df["subject_id"])
    miss = s.isna() | s.eq("")
    if miss.any():
        raise ValueError(f"{dataset_name} contains missing or empty subject_id values.")
    dup = s.duplicated(keep=False)
    if dup.any():
        vals = s.loc[dup].astype(str).unique().tolist()
        raise ValueError(f"{dataset_name} contains duplicate subject_id values; examples: {', '.join(vals[:10])}")


def ensure_no_subject_overlap(internal_subject_ids: Iterable[object], external_df: pd.DataFrame, dataset_name: str) -> None:
    internal_ids = {str(x).strip() for x in internal_subject_ids if (not pd.isna(x)) and str(x).strip() != ""}
    external_ids = set(_clean_subject_id_series(external_df["subject_id"]).dropna().astype(str))
    overlap = sorted(internal_ids & external_ids)
    if overlap:
        raise ValueError(
            f"{dataset_name} overlaps with the internal analysis set, which would contaminate external validation. "
            f"Overlapping examples: {', '.join(overlap[:10])}"
        )


def benjamini_hochberg_qvalues(p_values: Iterable[object]) -> np.ndarray:
    p_arr = pd.to_numeric(pd.Series(list(p_values), dtype="float64"), errors="coerce").to_numpy(dtype=float)
    q_arr = np.full(len(p_arr), np.nan, dtype=float)
    valid = np.isfinite(p_arr)
    if not valid.any():
        return q_arr
    pv = p_arr[valid]
    n = len(pv)
    order = np.argsort(pv)
    ranked = pv[order]
    q_ranked = np.empty(n, dtype=float)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        rank = i + 1
        candidate = ranked[i] * n / rank
        prev = min(prev, candidate)
        q_ranked[i] = prev
    q_valid = np.empty(n, dtype=float)
    q_valid[order] = np.clip(q_ranked, 0.0, 1.0)
    q_arr[valid] = q_valid
    return q_arr


def infer_first_present(columns: List[str], candidates: List[str]) -> str | None:
    lower_map = {str(c).lower(): c for c in columns}
    for cand in candidates:
        if cand in columns:
            return cand
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def stable_seed_from_tokens(base_seed: int, *tokens: object, modulo: int = 100000) -> int:
    payload = "||".join([str(base_seed)] + [str(tok) for tok in tokens]).encode("utf-8")
    import hashlib
    digest = hashlib.sha256(payload).hexdigest()
    offset = int(digest[:16], 16) % modulo
    return int(base_seed + offset)


def detect_dx_slots(columns: Sequence[str]) -> List[str]:
    slots = sorted({m.group(1) for c in columns for m in [re.search(r",DX_(\d+)$", c)] if m})
    if not slots:
        raise ValueError("Could not detect any DX_XX diagnosis slots in Diagnosis_ClinicianConsensus.csv")
    return slots


def is_true_like(value: object) -> bool:
    if pd.isna(value):
        return False
    if isinstance(value, (int, float, np.integer, np.floating)):
        try:
            return float(value) != 0.0
        except Exception:
            return False
    return str(value).strip().lower() in {"1", "1.0", "true", "t", "yes", "y"}


def is_adhd_label(dx_text: object) -> bool:
    if pd.isna(dx_text):
        return False
    text = str(dx_text).strip()
    if text in ADHD_EXACT_LABELS:
        return True
    if text.startswith("ADHD-"):
        return True
    return "Attention-Deficit/Hyperactivity Disorder" in text


def canonicalize_diag_label(dx_text: object) -> str:
    return str(dx_text).strip() if not pd.isna(dx_text) else ""


def is_asd_label(dx_text: object) -> bool:
    text = canonicalize_diag_label(dx_text)
    return text == "Autism Spectrum Disorder" or "Autism" in text


def is_mdd_label(dx_text: object) -> bool:
    text = canonicalize_diag_label(dx_text)
    return text == "Major Depressive Disorder"


def row_to_dx_entries(row: pd.Series, dx_cols: Iterable[str]) -> List[Dict[str, object]]:
    entries: List[Dict[str, object]] = []
    for dx_col in dx_cols:
        val = row[dx_col]
        if pd.isna(val):
            continue
        dx_text = str(val).strip()
        if not dx_text:
            continue
        confirmed_col = f"{dx_col}_Confirmed"
        time_col = f"{dx_col}_Time"
        confirmed_raw = row[confirmed_col] if confirmed_col in row.index else np.nan
        time_raw = row[time_col] if time_col in row.index else np.nan
        is_current = False
        try:
            is_current = int(float(time_raw)) == 1
        except Exception:
            pass
        entries.append(
            {
                "dx": dx_text,
                "confirmed_bool": is_true_like(confirmed_raw),
                "is_current": is_current,
            }
        )
    return entries


def has_incomplete_eval(entries: List[Dict[str, object]]) -> bool:
    return any(str(entry["dx"]).strip() == INCOMPLETE_EVAL for entry in entries)


def is_explicit_hc(entries: List[Dict[str, object]]) -> bool:
    labels = [str(entry["dx"]).strip() for entry in entries]
    return len(labels) > 0 and all(label == NO_DIAGNOSIS for label in labels)


def current_confirmed_matches(entries: List[Dict[str, object]], predicate) -> List[Dict[str, object]]:
    out = []
    for entry in entries:
        dx = str(entry["dx"]).strip()
        if not bool(entry["confirmed_bool"]) or not bool(entry["is_current"]):
            continue
        if predicate(dx):
            out.append(entry)
    return out


def current_confirmed_nonadhd_matches(entries: List[Dict[str, object]]) -> List[Dict[str, object]]:
    return current_confirmed_matches(
        entries,
        lambda dx: (dx not in ADMIN_NODX_LABELS) and (not is_adhd_label(dx)),
    )


def classify_subjects(
    diag_df: pd.DataFrame,
    inclusive_primary: bool = False,
    include_asd_mdd_in_otherdx: bool = False,
) -> pd.DataFrame:
    diag = diag_df.copy()
    if "Identifiers" not in diag.columns:
        raise ValueError("Diagnosis CSV must contain an 'Identifiers' column.")
    diag["subject_id"] = diag["Identifiers"].apply(extract_subject_id_generic)
    slots = detect_dx_slots(diag.columns)

    rows = []
    dx_cols = [f"Diagnosis_ClinicianConsensus,DX_{slot}" for slot in slots]
    for _, row in diag.iterrows():
        entries = row_to_dx_entries(row, dx_cols)
        adhd_entries = current_confirmed_matches(entries, is_adhd_label)
        nonadhd_entries = current_confirmed_nonadhd_matches(entries)
        asd_entries = current_confirmed_matches(entries, is_asd_label)
        mdd_entries = current_confirmed_matches(entries, is_mdd_label)

        has_adhd = len(adhd_entries) > 0
        has_nonadhd = len(nonadhd_entries) > 0
        has_asd = len(asd_entries) > 0
        has_mdd = len(mdd_entries) > 0
        explicit_hc = is_explicit_hc(entries) and (not has_incomplete_eval(entries))

        if inclusive_primary:
            adhd_primary = has_adhd
            otherdx_primary = has_nonadhd and (not has_adhd)
        else:
            adhd_primary = has_adhd and (not has_nonadhd)
            otherdx_primary = has_nonadhd and (not has_adhd)

        if otherdx_primary and (not include_asd_mdd_in_otherdx) and (has_asd or has_mdd):
            otherdx_primary = False

        rows.append(
            {
                "subject_id": row["subject_id"],
                "explicit_hc": explicit_hc,
                "adhd_current_confirmed": has_adhd,
                "nonadhd_current_confirmed": has_nonadhd,
                "asd_current_confirmed": has_asd,
                "mdd_current_confirmed": has_mdd,
                "adhd_current_confirmed_labels": " | ".join(sorted({str(x['dx']) for x in adhd_entries})),
                "nonadhd_current_confirmed_labels": " | ".join(sorted({str(x['dx']) for x in nonadhd_entries})),
                "adhd_primary": adhd_primary,
                "otherdx_primary": otherdx_primary,
                "group_primary": (
                    HC_GROUP if explicit_hc else ADHD_GROUP if adhd_primary else OTHERDX_GROUP if otherdx_primary else np.nan
                ),
            }
        )
    return pd.DataFrame(rows).drop_duplicates(subset=["subject_id"], keep="first")


def prepare_demographics(
    demo_df: pd.DataFrame,
    feature_df: pd.DataFrame,
    phenotype_df: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    demo = demo_df.copy()
    feat = feature_df.copy()
    if "Identifiers" not in demo.columns:
        raise ValueError("demo_csv must contain an Identifiers column.")
    if "FileName" not in feat.columns:
        raise ValueError("feature_csv must contain a FileName column.")
    demo["subject_id"] = demo["Identifiers"].apply(extract_subject_id_from_basic)
    feat["subject_id"] = feat["FileName"].apply(extract_subject_id_from_micro)

    age_col = infer_first_present(list(demo.columns), ["Basic_Demos,Age", "Age"])
    sex_col = infer_first_present(list(demo.columns), ["Basic_Demos,Sex", "Sex"])
    if age_col is None or sex_col is None:
        raise ValueError("demo_csv is missing age or sex columns.")

    demo_sub = demo[["subject_id", age_col, sex_col]].copy().drop_duplicates(subset=["subject_id"])
    demo_sub = demo_sub.rename(columns={age_col: "age_basic", sex_col: "sex_basic_raw"})
    demo_sub["age_basic"] = pd.to_numeric(demo_sub["age_basic"], errors="coerce")
    demo_sub["sex_basic_label"] = demo_sub["sex_basic_raw"].apply(canonicalize_sex_value)
    demo_sub["sex_basic"] = demo_sub["sex_basic_label"].apply(sex_label_to_female_indicator)

    if phenotype_df is not None:
        ph = phenotype_df.copy()
        if "ID" not in ph.columns:
            raise ValueError("phenotype_csv must contain an 'ID' column.")
        ph["subject_id"] = ph["ID"].apply(extract_subject_id_generic)
        if "age" not in ph.columns or "sex" not in ph.columns:
            raise ValueError("phenotype_csv must contain age and sex columns.")
        ph_sub = ph[["subject_id", "age", "sex"]].copy().drop_duplicates(subset=["subject_id"])
        ph_sub = ph_sub.rename(columns={"age": "age_pheno", "sex": "sex_pheno_raw"})
        ph_sub["age_pheno"] = pd.to_numeric(ph_sub["age_pheno"], errors="coerce")
        ph_sub["sex_pheno_label"] = ph_sub["sex_pheno_raw"].apply(canonicalize_sex_value)
        ph_sub["sex_pheno"] = ph_sub["sex_pheno_label"].apply(sex_label_to_female_indicator)
    else:
        ph_sub = pd.DataFrame(columns=["subject_id", "age_pheno", "sex_pheno"])

    subject_demo = feat[["subject_id"]].drop_duplicates().merge(demo_sub, on="subject_id", how="left").merge(ph_sub, on="subject_id", how="left")
    subject_demo["age_years"] = subject_demo["age_basic"].combine_first(subject_demo.get("age_pheno"))
    subject_demo["sex_female"] = subject_demo["sex_basic"].combine_first(subject_demo.get("sex_pheno"))
    subject_demo["sex_label"] = subject_demo["sex_female"].map({0.0: "Male", 1.0: "Female"})
    feat = feat.merge(subject_demo[["subject_id", "age_years", "sex_female", "sex_label"]], on="subject_id", how="left")
    return feat, subject_demo


def is_eeg_microstate_feature_name(col: object) -> bool:
    name = str(col)
    return bool(
        re.match(r"^Multimer_Global_Coverage_(14|48|812|1330|3045|145)$", name)
        or re.match(r"^Multimer_Global_Frequency_(14|48|812|1330|3045|145)$", name)
        or re.match(r"^Multimer_Global_Duration_Mean_(14|48|812|1330|3045|145)$", name)
        or re.match(r"^Multimer_Global_Duration_CV_(14|48|812|1330|3045|145)$", name)
        or re.match(r"^Multimer_Global_Repeats_Mean_(14|48|812|1330|3045|145)$", name)
        or re.match(r"^Multimer_Global_Repeats_CV_(14|48|812|1330|3045|145)$", name)
        or re.match(r"^Multimer_Coverage_Shannon_Entropy_(14|48|812|1330|3045|145)$", name)
        or re.match(r"^(PP|CF)_(14|48|812|1330|3045|145)$", name)
    )


def get_numeric_feature_columns(feature_df: pd.DataFrame, extra_exclude_cols: Iterable[str] | None = None) -> Tuple[List[str], Dict[str, object]]:
    eeg_cols = [c for c in feature_df.columns if is_eeg_microstate_feature_name(c)]
    if extra_exclude_cols:
        eeg_cols = [c for c in eeg_cols if c not in set(extra_exclude_cols)]
    numeric_cols = []
    nonnumeric_eeg_cols = []
    for col in eeg_cols:
        if pd.api.types.is_numeric_dtype(feature_df[col]):
            numeric_cols.append(col)
        else:
            converted = pd.to_numeric(feature_df[col], errors="coerce")
            if converted.notna().any():
                feature_df[col] = converted
                numeric_cols.append(col)
            else:
                nonnumeric_eeg_cols.append(col)
    if not numeric_cols:
        raise ValueError("No EEG microstate feature columns were detected in feature_csv.")
    meta = {
        "n_eeg_feature_columns_selected": int(len(numeric_cols)),
        "n_nonnumeric_eeg_columns_excluded": int(len(nonnumeric_eeg_cols)),
        "n_numeric_columns_total_in_input": int(sum(pd.api.types.is_numeric_dtype(feature_df[c]) for c in feature_df.columns)),
        "nonnumeric_eeg_columns_excluded": nonnumeric_eeg_cols,
        "extra_excluded_columns_requested": list(extra_exclude_cols or []),
        "feature_selection_rule": "strict EEG microstate multimer feature-name patterns only",
    }
    return numeric_cols, meta


def split_feature_band_suffix(col: str) -> Tuple[str, str | None]:
    match = re.search(r"_(\d+)$", str(col))
    if match:
        return str(col)[: match.start()], match.group(1)
    return str(col), None


def canonical_band_name_from_suffix(suffix: str | None) -> str:
    if suffix is None:
        return "unsuffixed"
    return BAND_CODE_TO_NAME.get(str(suffix), f"code_{suffix}")


def infer_band_info(eeg_feature_cols: List[str]) -> Dict[str, object]:
    band_to_columns: Dict[str, List[str]] = {}
    band_to_codes: Dict[str, List[str]] = {}
    unknown_suffixes: List[str] = []
    for col in eeg_feature_cols:
        _, suffix = split_feature_band_suffix(col)
        band_name = canonical_band_name_from_suffix(suffix)
        band_to_columns.setdefault(band_name, []).append(col)
        if suffix is not None:
            band_to_codes.setdefault(band_name, [])
            if suffix not in band_to_codes[band_name]:
                band_to_codes[band_name].append(suffix)
            if suffix not in BAND_CODE_TO_NAME:
                unknown_suffixes.append(suffix)
        else:
            band_to_codes.setdefault(band_name, [])
    available_bands = list(band_to_columns.keys())
    ordered_bands = [b for b in KNOWN_BAND_ORDER if b in available_bands] + sorted([b for b in available_bands if b not in KNOWN_BAND_ORDER])
    return {
        "band_to_columns": band_to_columns,
        "band_to_codes": band_to_codes,
        "available_bands": ordered_bands,
        "unknown_suffixes": sorted(set(unknown_suffixes), key=lambda x: (len(x), x)),
    }


def normalize_band_token(token: str, available_bands: List[str]) -> str:
    raw = str(token).strip().lower()
    if raw == "":
        raise ValueError("Empty band name.")
    candidate = BAND_NAME_ALIASES.get(raw, raw)
    if candidate in available_bands:
        return candidate
    raise ValueError(f"Unrecognized band '{token}'. Available bands: {', '.join(available_bands)}")


def parse_custom_band_groups(bands_arg: str, available_bands: List[str]) -> List[List[str]]:
    group_specs = [s.strip() for s in re.split(r";", str(bands_arg)) if s.strip()]
    if not group_specs:
        raise ValueError("--bands is empty.")
    groups: List[List[str]] = []
    seen_labels = set()
    for group_spec in group_specs:
        tokens = [t.strip() for t in re.split(r"[+,]", group_spec) if t.strip()]
        bands = [normalize_band_token(tok, available_bands) for tok in tokens]
        deduped = []
        for band in bands:
            if band not in deduped:
                deduped.append(band)
        label = "+".join(deduped)
        if label not in seen_labels:
            groups.append(deduped)
            seen_labels.add(label)
    return groups


def build_band_groups(eeg_feature_cols: List[str], band_info: Dict[str, object], band_mode: str, bands_arg: str | None) -> List[Dict[str, object]]:
    band_to_columns = band_info["band_to_columns"]
    band_to_codes = band_info["band_to_codes"]
    available_bands = band_info["available_bands"]
    if band_mode == "all":
        groups = [available_bands]
    elif band_mode in {"separate", "seperate"}:
        groups = [[band] for band in available_bands]
    elif band_mode == "custom":
        groups = parse_custom_band_groups(str(bands_arg), available_bands)
    else:
        raise ValueError(f"Unknown band_mode: {band_mode}")
    out = []
    seen = set()
    for band_names in groups:
        selected_set = set().union(*(set(band_to_columns[b]) for b in band_names))
        selected_cols = [col for col in eeg_feature_cols if col in selected_set]
        label = "all_bands" if set(band_names) == set(available_bands) and len(groups) == 1 and band_mode == "all" else "+".join(band_names)
        if label in seen:
            continue
        seen.add(label)
        selected_codes: List[str] = []
        for band in band_names:
            for code in band_to_codes.get(band, []):
                if code not in selected_codes:
                    selected_codes.append(code)
        out.append(
            {
                "band_set_label": label,
                "band_names": list(band_names),
                "band_codes": selected_codes,
                "eeg_columns": selected_cols,
                "n_eeg_features": len(selected_cols),
            }
        )
    return out


def canonicalize_external_group_label(value: object) -> str | np.nan:
    if pd.isna(value):
        return np.nan
    text = str(value).strip()
    if text == "":
        return np.nan
    upper = text.upper().replace("_", " ").replace("-", " ")
    upper = re.sub(r"\s+", " ", upper).strip()
    if upper in {"TD", "HC", "HEALTHY", "CONTROL", "HEALTHY CONTROL", "HEALTHY CONTROLS"}:
        return HC_GROUP
    if upper in {"ASD", "AUTISM", "AUTISM SPECTRUM DISORDER", "AUTISTIC DISORDER"} or "AUTISM" in upper or upper.startswith("ASD "):
        return ASD_GROUP
    if upper in {"MDD", "MAJOR DEPRESSIVE DISORDER"} or " DEPRESS" in upper or upper.startswith("MDD "):
        return MDD_GROUP
    if upper in {"ADHD", "ADHD ONLY", "COM", "COMBINED", "ADD"} or "ADHD" in upper:
        return ADHD_GROUP
    return np.nan


def build_external_test_table(external_test_csv: Path, target_label: str) -> Tuple[pd.DataFrame, Dict[str, object]]:
    df = pd.read_csv(external_test_csv, low_memory=False)
    cols = list(df.columns)
    id_col = infer_first_present(cols, ["ID", "subject_id", "SubjectID", "Subject", "Participant_ID", "ParticipantID", "FileName", "Identifiers"])
    age_col = infer_first_present(cols, ["age", "age_years", "Age", "Basic_Demos,Age"])
    sex_col = infer_first_present(cols, ["sex", "Sex", "sex_female", "sex_label", "gender", "Gender", "Basic_Demos,Sex"])
    group_col = infer_first_present(cols, ["group", "Group", "label", "Label", "diagnosis", "Diagnosis"])
    if group_col is None:
        raise ValueError(f"External dataset {external_test_csv.name} is missing a group/label/diagnosis column.")
    ext = df.copy()
    if id_col is None:
        ext["subject_id"] = [f"external_{i+1:05d}" for i in range(len(ext))]
    elif str(id_col) == "FileName":
        ext["subject_id"] = ext[id_col].apply(extract_subject_id_from_micro)
    elif str(id_col) == "Identifiers":
        ext["subject_id"] = ext[id_col].apply(extract_subject_id_generic)
    else:
        ext["subject_id"] = ext[id_col].astype(str)
    ext["subject_id"] = _clean_subject_id_series(ext["subject_id"])
    ensure_unique_nonmissing_subject_ids(ext, f"external dataset {external_test_csv.name}")
    ext["age_years"] = pd.to_numeric(ext[age_col], errors="coerce") if age_col is not None else np.nan
    ext["sex_raw"] = ext[sex_col] if sex_col is not None else np.nan
    ext["sex_label"] = ext["sex_raw"].apply(canonicalize_sex_value)
    ext["sex_female"] = ext["sex_label"].apply(sex_label_to_female_indicator)
    ext["group_raw"] = ext[group_col]
    ext["group_canonical"] = ext["group_raw"].apply(canonicalize_external_group_label)
    ext = ext[ext["group_canonical"].isin([HC_GROUP, target_label])].copy().reset_index(drop=True)
    meta = {
        "external_test_csv": str(external_test_csv),
        "detected_id_col": id_col,
        "detected_age_col": age_col,
        "detected_sex_col": sex_col,
        "detected_group_col": group_col,
        "target_label": target_label,
        "n_rows_after_filter": int(len(ext)),
        "group_counts": ext["group_canonical"].value_counts(dropna=False).to_dict(),
    }
    return ext, meta


def compute_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else np.nan
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    has_both = len(np.unique(y_true)) >= 2
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if has_both else np.nan,
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)) if has_both else np.nan,
        "sensitivity": float(sensitivity) if not pd.isna(sensitivity) else np.nan,
        "specificity": float(specificity) if not pd.isna(specificity) else np.nan,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "threshold": float(threshold),
    }


def _stratified_bootstrap_indices(y_true: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    y_true = np.asarray(y_true).astype(int)
    idx_parts = []
    for cls in np.unique(y_true):
        cls_idx = np.where(y_true == cls)[0]
        if len(cls_idx) == 0:
            continue
        sampled = rng.choice(cls_idx, size=len(cls_idx), replace=True)
        idx_parts.append(sampled)
    if not idx_parts:
        return np.array([], dtype=int)
    out = np.concatenate(idx_parts)
    rng.shuffle(out)
    return out


def bootstrap_metric_summary(y_true: np.ndarray, y_score: np.ndarray, n_bootstrap: int, ci_level: float, random_state: int, threshold: float = 0.5) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    observed = compute_binary_metrics(y_true, y_score, threshold=threshold)
    rng = np.random.default_rng(random_state)
    samples = {m: [] for m in METRIC_ORDER}
    for _ in range(int(n_bootstrap)):
        idx = _stratified_bootstrap_indices(y_true, rng)
        if len(idx) == 0:
            continue
        stat = compute_binary_metrics(y_true[idx], y_score[idx], threshold=threshold)
        for m in METRIC_ORDER:
            if np.isfinite(stat[m]):
                samples[m].append(float(stat[m]))
    alpha = (1.0 - float(ci_level)) / 2.0
    out = dict(observed)
    out["n_bootstrap_valid"] = int(len(next(iter(samples.values()))) if samples else 0)
    for m in METRIC_ORDER:
        arr = np.asarray(samples[m], dtype=float)
        if len(arr) < max(50, int(0.2 * n_bootstrap)):
            out[f"{m}_ci_low"] = np.nan
            out[f"{m}_ci_high"] = np.nan
        else:
            low, high = np.quantile(arr, [alpha, 1.0 - alpha])
            out[f"{m}_ci_low"] = float(low)
            out[f"{m}_ci_high"] = float(high)
    return out


def label_permutation_auc_test_fixed_scores(y_true: np.ndarray, y_score: np.ndarray, n_permutations: int, random_state: int, null_auc: float = 0.5) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    observed_auc = float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) >= 2 else np.nan
    if not np.isfinite(observed_auc):
        return {"roc_auc": observed_auc, "p_perm_one_sided": np.nan, "p_perm_two_sided": np.nan, "n_permutations_valid": 0}
    rng = np.random.default_rng(random_state)
    perm_aucs = []
    for _ in range(int(n_permutations)):
        y_perm = rng.permutation(y_true)
        auc_perm = float(roc_auc_score(y_perm, y_score))
        perm_aucs.append(auc_perm)
    perm_arr = np.asarray(perm_aucs, dtype=float)
    p_one = (np.sum(perm_arr >= observed_auc) + 1.0) / (len(perm_arr) + 1.0)
    p_two = (np.sum(np.abs(perm_arr - null_auc) >= abs(observed_auc - null_auc)) + 1.0) / (len(perm_arr) + 1.0)
    return {
        "roc_auc": float(observed_auc),
        "p_perm_one_sided": float(p_one),
        "p_perm_two_sided": float(p_two),
        "n_permutations_valid": int(len(perm_arr)),
    }


class AgeSexGAMResidualizer(BaseEstimator, TransformerMixin):
    def __init__(self, eeg_columns: Sequence[str], age_col: str = "age_years", sex_col: str = "sex_female", gam_basis_df: int = 8, alpha_grid: Sequence[float] = (1e-3, 1e-2, 1e-1, 1, 10, 100, 1000)) -> None:
                                                               
        self.eeg_columns = tuple(eeg_columns)
        self.age_col = age_col
        self.sex_col = sex_col
        self.gam_basis_df = gam_basis_df
        self.alpha_grid = tuple(alpha_grid)

    def _validate_input(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("AgeSexGAMResidualizer requires a pandas.DataFrame input.")
        required = list(self.eeg_columns) + [self.age_col, self.sex_col]
        missing = [c for c in required if c not in X.columns]
        if missing:
            raise ValueError(f"AgeSexGAMResidualizer missing required columns: {missing[:10]}")
        return X

    def _build_exog(self, X: pd.DataFrame, fit: bool, columns: Optional[List[str]] = None) -> pd.DataFrame:
        out = pd.DataFrame(index=X.index)
        out["const"] = 1.0
        sex_series = pd.to_numeric(X[self.sex_col], errors="coerce")
        if fit:
            sex_nonmissing = sex_series.dropna()
            include_sex = sex_nonmissing.nunique() > 1
            self.include_sex_ = bool(include_sex)
            self.sex_fill_value_ = float(sex_nonmissing.median()) if not sex_nonmissing.empty else 0.0
        if getattr(self, "include_sex_", False):
            filled = sex_series.fillna(getattr(self, "sex_fill_value_", 0.0)).astype(float)
            out[self.sex_col] = filled
        if columns is not None:
            for c in columns:
                if c not in out.columns:
                    out[c] = 0.0
            out = out[list(columns)]
        return out.astype(float)

    def _fit_one_feature(self, y: np.ndarray, age: np.ndarray, exog: pd.DataFrame) -> Tuple[object, float]:
        age_df = pd.DataFrame({"age": age.astype(float)})
        bs = BSplines(age_df, df=[self.gam_basis_df], degree=[3])
        best_res = None
        best_alpha = None
        best_criterion = np.inf
        best_aic = np.inf
        for alpha in self.alpha_grid:
            try:
                model = GLMGam(y, exog=exog, smoother=bs, alpha=[float(alpha)], family=sm.families.Gaussian())
                res = model.fit()
                criterion = float(res.gcv) if np.isfinite(res.gcv) else float(res.aic)
                aic_val = float(res.aic) if np.isfinite(res.aic) else np.inf
                if (criterion < best_criterion) or (math.isclose(criterion, best_criterion) and aic_val < best_aic):
                    best_res = res
                    best_alpha = float(alpha)
                    best_criterion = criterion
                    best_aic = aic_val
            except Exception:
                continue
        if best_res is None:
            raise RuntimeError("GAM residualizer failed for all alpha values")
        return best_res, best_alpha

    def fit(self, X: pd.DataFrame, y: Optional[np.ndarray] = None) -> "AgeSexGAMResidualizer":
        X = self._validate_input(X.copy())
        self.feature_models_ = {}
        self.feature_train_means_ = {}
        age = pd.to_numeric(X[self.age_col], errors="coerce").astype(float).to_numpy()
        if np.isnan(age).any():
            raise ValueError("AgeSexGAMResidualizer encountered missing age values.")
        self.age_min_ = float(np.nanmin(age))
        self.age_max_ = float(np.nanmax(age))
        exog = self._build_exog(X, fit=True)
        self.exog_columns_ = exog.columns.tolist()
        for col in self.eeg_columns:
            ycol = pd.to_numeric(X[col], errors="coerce").astype(float).to_numpy()
            mask = np.isfinite(ycol)
            if mask.sum() < max(20, len(self.exog_columns_) + 3):
                mean_val = float(np.nanmean(ycol)) if np.isfinite(ycol).any() else 0.0
                self.feature_models_[col] = None
                self.feature_train_means_[col] = mean_val
                continue
            res, alpha = self._fit_one_feature(ycol[mask], age[mask], exog.loc[mask, :])
            self.feature_models_[col] = {"result": res, "alpha": alpha}
            self.feature_train_means_[col] = float(np.nanmean(ycol[mask]))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not hasattr(self, "feature_models_"):
            raise RuntimeError("AgeSexGAMResidualizer has not been fitted.")
        X = self._validate_input(X.copy())
        age = pd.to_numeric(X[self.age_col], errors="coerce").astype(float)
        if age.isna().any():
            raise ValueError("AgeSexGAMResidualizer encountered missing age values during transform.")
        age_clipped = age.clip(lower=getattr(self, "age_min_", float(age.min())), upper=getattr(self, "age_max_", float(age.max())))
        exog = self._build_exog(X, fit=False, columns=self.exog_columns_)
        out = pd.DataFrame(index=X.index)
        for col in self.eeg_columns:
            ycol = pd.to_numeric(X[col], errors="coerce").astype(float).to_numpy()
            model_info = self.feature_models_.get(col)
            if model_info is None:
                pred = np.full_like(ycol, self.feature_train_means_.get(col, 0.0), dtype=float)
            else:
                res = model_info["result"]
                pred = np.asarray(res.predict(exog=exog, exog_smooth=pd.DataFrame({"age": age_clipped.to_numpy(dtype=float)}))).astype(float)
            resid = ycol - pred
            resid[~np.isfinite(ycol)] = np.nan
            out[col] = resid
        return out

    def get_feature_names_out(self, input_features: Optional[Sequence[str]] = None) -> np.ndarray:
        return np.asarray(self.eeg_columns, dtype=object)


def get_effective_inner_folds(y: np.ndarray, requested_inner_folds: int) -> int:
    labels = np.asarray(y).astype(int)
    class_counts = np.bincount(labels, minlength=2)
    min_class_n = int(class_counts.min()) if len(class_counts) >= 2 else int(labels.size)
    return int(min(requested_inner_folds, min_class_n))


def make_pipeline(feature_mode: str, eeg_cols: List[str], random_state: int, gam_basis_df: int, alpha_grid: Sequence[float]) -> Pipeline:
    steps: List[Tuple[str, object]] = []
    if feature_mode == "eeg_gam_resid_age_sex":
        steps.append(
            (
                "gam_resid",
                AgeSexGAMResidualizer(
                    eeg_columns=eeg_cols,
                    age_col="age_years",
                    sex_col="sex_female",
                    gam_basis_df=gam_basis_df,
                    alpha_grid=alpha_grid,
                ),
            )
        )
    steps.extend(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(solver="liblinear", penalty="l2", class_weight="balanced", max_iter=5000, random_state=random_state)),
        ]
    )
    return Pipeline(steps=steps)


def make_param_grid() -> List[Dict[str, object]]:
    return [{"model__C": [0.01, 0.1, 1.0, 10.0]}]


def prepare_source_df(df: pd.DataFrame, source_case_label: str, eeg_cols: List[str]) -> pd.DataFrame:
    keep = ["subject_id", "group_primary", "age_years", "sex_female"] + eeg_cols
    out = df.loc[df["group_primary"].isin([HC_GROUP, source_case_label]), keep].copy()
    out = out.dropna(subset=["group_primary", "age_years", "sex_female"]).reset_index(drop=True)
    return out


def prepare_apply_df(df: pd.DataFrame, apply_case_label: str, eeg_cols: List[str]) -> pd.DataFrame:
    keep = ["subject_id", "group_primary", "age_years", "sex_female"] + eeg_cols
    out = df.loc[df["group_primary"] == apply_case_label, keep].copy()
    out = out.dropna(subset=["group_primary", "age_years", "sex_female"]).reset_index(drop=True)
    return out


def nested_cv_train_source_and_crossapply_target(
    source_df: pd.DataFrame,
    target_apply_df: pd.DataFrame,
    eeg_cols: List[str],
    feature_mode: str,
    outer_folds: int,
    inner_folds: int,
    random_state: int,
    n_jobs: int,
    gam_basis_df: int,
    alpha_grid: Sequence[float],
    source_case_label: str,
    apply_case_label: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    used_cols = ["age_years", "sex_female"] + eeg_cols
    model_df = source_df[["subject_id", "group_primary"] + used_cols].copy().reset_index(drop=True)
    y = (model_df["group_primary"] == source_case_label).astype(int).to_numpy()
    X = model_df[used_cols].copy()
    min_class_n = min(int(y.sum()), int((1 - y).sum()))
    if outer_folds > min_class_n:
        raise ValueError(f"outer_folds={outer_folds} exceeds min class size {min_class_n}")

    outer_cv = StratifiedKFold(n_splits=outer_folds, shuffle=True, random_state=random_state)
    all_fold_metrics: List[Dict[str, object]] = []
    all_pred_rows: List[Dict[str, object]] = []
    apply_rows: List[Dict[str, object]] = []

    X_apply = target_apply_df[used_cols].copy().reset_index(drop=True)
    apply_subjects = target_apply_df["subject_id"].astype(str).tolist()

    for fold_idx, (train_idx, test_idx) in enumerate(outer_cv.split(X, y), start=1):
        X_train = X.iloc[train_idx].copy()
        X_test = X.iloc[test_idx].copy()
        y_train = y[train_idx]
        y_test = y[test_idx]
        sid_test = model_df.iloc[test_idx]["subject_id"].astype(str).tolist()

        inner_folds_eff = get_effective_inner_folds(y_train, inner_folds)
        if inner_folds_eff < 2:
            raise ValueError("effective inner folds < 2")
        inner_cv = StratifiedKFold(n_splits=inner_folds_eff, shuffle=True, random_state=random_state + fold_idx)
        pipeline = make_pipeline(feature_mode=feature_mode, eeg_cols=eeg_cols, random_state=random_state + fold_idx, gam_basis_df=gam_basis_df, alpha_grid=alpha_grid)
        grid = GridSearchCV(estimator=pipeline, param_grid=make_param_grid(), scoring="roc_auc", cv=inner_cv, n_jobs=n_jobs, refit=True)
        grid.fit(X_train, y_train)
        best_model = grid.best_estimator_
        y_prob = best_model.predict_proba(X_test)[:, 1]
        fold_metrics = compute_binary_metrics(y_test, y_prob, threshold=0.5)
        fold_metrics.update(
            {
                "fold": fold_idx,
                "n_train": int(len(train_idx)),
                "n_test": int(len(test_idx)),
                "n_train_hc": int((1 - y_train).sum()),
                "n_train_case": int(y_train.sum()),
                "n_test_hc": int((1 - y_test).sum()),
                "n_test_case": int(y_test.sum()),
                "inner_folds_requested": int(inner_folds),
                "inner_folds_used": int(inner_folds_eff),
                "best_inner_cv_roc_auc": float(grid.best_score_),
                "best_params_json": json.dumps(grid.best_params_, sort_keys=True),
            }
        )
        all_fold_metrics.append(fold_metrics)

        y_pred = (y_prob >= 0.5).astype(int)
        for sid, yt, yp, yhat in zip(sid_test, y_test, y_prob, y_pred):
            all_pred_rows.append(
                {
                    "prediction_source": "oof_nested_cv",
                    "fold": fold_idx,
                    "subject_id": sid,
                    "group_true": source_case_label if int(yt) == 1 else HC_GROUP,
                    "y_true": int(yt),
                    "score": float(yp),
                    "y_pred": int(yhat),
                    "group_pred": source_case_label if int(yhat) == 1 else HC_GROUP,
                }
            )

        if not X_apply.empty:
            apply_prob = best_model.predict_proba(X_apply)[:, 1]
            for sid, yp in zip(apply_subjects, apply_prob):
                apply_rows.append({"fold": fold_idx, "subject_id": sid, "group_true": apply_case_label, "score": float(yp)})

    return pd.DataFrame(all_fold_metrics), pd.DataFrame(all_pred_rows), pd.DataFrame(apply_rows)


def build_internal_crossapply_prediction_df(oof_pred_df: pd.DataFrame, apply_score_df: pd.DataFrame, apply_case_label: str) -> pd.DataFrame:
    hc_df = oof_pred_df.loc[oof_pred_df["group_true"] == HC_GROUP, ["subject_id", "group_true", "y_true", "score"]].copy()
    if hc_df.empty:
        return pd.DataFrame()
    apply_avg = apply_score_df.groupby(["subject_id", "group_true"], as_index=False).agg(score=("score", "mean"), n_model_votes=("fold", "nunique"))
    if apply_avg.empty:
        return pd.DataFrame()
    apply_avg["y_true"] = 1
    hc_df["n_model_votes"] = 1
    out = pd.concat(
        [
            hc_df[["subject_id", "group_true", "y_true", "score", "n_model_votes"]],
            apply_avg[["subject_id", "group_true", "y_true", "score", "n_model_votes"]],
        ],
        ignore_index=True,
    )
    out["y_pred"] = (out["score"] >= 0.5).astype(int)
    out["group_pred"] = np.where(out["y_pred"] == 1, apply_case_label, HC_GROUP)
    out["prediction_source"] = "internal_crossapply"
    return out


def fit_full_source_and_external_crossapply(
    source_df: pd.DataFrame,
    external_df: pd.DataFrame | None,
    eeg_cols: List[str],
    feature_mode: str,
    inner_folds: int,
    random_state: int,
    n_jobs: int,
    gam_basis_df: int,
    alpha_grid: Sequence[float],
    source_case_label: str,
    external_case_label: str,
) -> pd.DataFrame:
    if external_df is None or external_df.empty:
        return pd.DataFrame()
    used_cols = ["age_years", "sex_female"] + eeg_cols
    train_model_df = source_df[["subject_id", "group_primary"] + used_cols].copy().reset_index(drop=True)
    y_train = (train_model_df["group_primary"] == source_case_label).astype(int).to_numpy()
    X_train = train_model_df[used_cols].copy()
    missing_cols = [c for c in used_cols if c not in external_df.columns]
    if missing_cols:
        return pd.DataFrame()
    ext_model_df = external_df[["subject_id", "group_canonical"] + used_cols].copy().reset_index(drop=True)
    ext_model_df = ext_model_df[ext_model_df["group_canonical"].isin([HC_GROUP, external_case_label])].dropna(subset=["group_canonical", "age_years", "sex_female"]).reset_index(drop=True)
    if ext_model_df.empty or ext_model_df["group_canonical"].nunique() < 2:
        return pd.DataFrame()
    y_ext = (ext_model_df["group_canonical"] == external_case_label).astype(int).to_numpy()
    X_ext = ext_model_df[used_cols].copy()

    min_class_n = min(int(y_train.sum()), int((1 - y_train).sum()))
    inner_folds_eff = min(inner_folds, min_class_n)
    if inner_folds_eff < 2:
        return pd.DataFrame()
    inner_cv = StratifiedKFold(n_splits=inner_folds_eff, shuffle=True, random_state=random_state + 1000)
    pipeline = make_pipeline(feature_mode=feature_mode, eeg_cols=eeg_cols, random_state=random_state + 1000, gam_basis_df=gam_basis_df, alpha_grid=alpha_grid)
    grid = GridSearchCV(estimator=pipeline, param_grid=make_param_grid(), scoring="roc_auc", cv=inner_cv, n_jobs=n_jobs, refit=True)
    grid.fit(X_train, y_train)
    final_model = grid.best_estimator_
    y_prob = final_model.predict_proba(X_ext)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)
    return pd.DataFrame(
        {
            "prediction_source": "external_crossapply",
            "subject_id": ext_model_df["subject_id"].astype(str),
            "group_true": ext_model_df["group_canonical"].astype(str),
            "y_true": y_ext.astype(int),
            "score": y_prob.astype(float),
            "y_pred": y_pred.astype(int),
            "group_pred": np.where(y_pred == 1, external_case_label, HC_GROUP),
        }
    )


def summarize_prediction_df(
    pred_df: pd.DataFrame,
    axis_name: str,
    task_name: str,
    band_set_label: str,
    selected_bands: str,
    bootstrap_reps: int,
    bootstrap_ci: float,
    permutation_reps: int,
    random_state: int,
) -> Dict[str, object]:
    if pred_df.empty or pred_df["y_true"].nunique() < 2:
        out = {
            "axis": axis_name,
            "task": task_name,
            "band_set_label": band_set_label,
            "selected_bands": selected_bands,
            "n_total": int(len(pred_df)),
            "n_hc": int((pred_df.get("group_true", pd.Series(dtype=object)) == HC_GROUP).sum()) if not pred_df.empty else 0,
            "n_case": int((pred_df.get("y_true", pd.Series(dtype=int)) == 1).sum()) if not pred_df.empty else 0,
            "roc_auc_perm_p": np.nan,
            "roc_auc_perm_q": np.nan,
        }
        for m in METRIC_ORDER:
            out[m] = np.nan
            out[f"{m}_ci_low"] = np.nan
            out[f"{m}_ci_high"] = np.nan
        return out
    y_true = pred_df["y_true"].to_numpy(dtype=int)
    score = pred_df["score"].to_numpy(dtype=float)
    metrics = bootstrap_metric_summary(y_true, score, bootstrap_reps, bootstrap_ci, random_state)
    perm = label_permutation_auc_test_fixed_scores(y_true, score, permutation_reps, random_state + 999)
    out = {
        "axis": axis_name,
        "task": task_name,
        "band_set_label": band_set_label,
        "selected_bands": selected_bands,
        "n_total": int(len(pred_df)),
        "n_hc": int((pred_df["group_true"] == HC_GROUP).sum()),
        "n_case": int((pred_df["y_true"] == 1).sum()),
        "roc_auc_perm_p": perm["p_perm_one_sided"],
        "roc_auc_perm_q": np.nan,
    }
    for m in METRIC_ORDER:
        out[m] = metrics[m]
        out[f"{m}_ci_low"] = metrics.get(f"{m}_ci_low", np.nan)
        out[f"{m}_ci_high"] = metrics.get(f"{m}_ci_high", np.nan)
    return out


def set_publication_style(base_fontsize: float = 10.0) -> None:
    matplotlib.rcParams.update(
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
        }
    )


def add_panel_letter(ax, letter: str, x: float = -0.16, y: float = 1.03) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=12.0, fontweight="bold", va="bottom", ha="left")


def _ordered_band_labels(df: pd.DataFrame) -> List[str]:
    return [b for b in ["delta", "theta", "alpha", "beta", "gamma", "broadband", "all_bands"] if b in df["band_set_label"].astype(str).unique().tolist()]


def _dedup_legend(handles, labels):
    seen = {}
    out_h, out_l = [], []
    for h, lab in zip(handles, labels):
        if lab not in seen:
            seen[lab] = True
            out_h.append(h)
            out_l.append(lab)
    return out_h, out_l


def _ci_available(df: pd.DataFrame, metric: str) -> bool:
    low = pd.to_numeric(df.get(f"{metric}_ci_low", pd.Series(dtype=float)), errors="coerce")
    high = pd.to_numeric(df.get(f"{metric}_ci_high", pd.Series(dtype=float)), errors="coerce")
    return bool(np.isfinite(low).any() and np.isfinite(high).any())


def _plot_task_points_with_ci(ax, sub: pd.DataFrame, band_order: List[str], task: str, axis_name: str, metric: str, offset: float, show_significance: bool = False) -> None:
    if sub.empty:
        return
    xpos = np.array([band_order.index(str(b)) for b in sub["band_set_label"].astype(str)], dtype=float) + offset
    y = pd.to_numeric(sub[metric], errors="coerce").to_numpy(dtype=float)
    ylow = pd.to_numeric(sub.get(f"{metric}_ci_low", np.nan), errors="coerce").to_numpy(dtype=float)
    yhigh = pd.to_numeric(sub.get(f"{metric}_ci_high", np.nan), errors="coerce").to_numpy(dtype=float)

    has_ci = np.isfinite(ylow) & np.isfinite(yhigh) & np.isfinite(y)
    if has_ci.any():
        yerr = np.vstack([np.where(has_ci, y - ylow, np.nan), np.where(has_ci, yhigh - y, np.nan)])
        ax.errorbar(
            xpos,
            y,
            yerr=yerr,
            fmt=MARKER_MAP.get(task, "o"),
            linestyle="None",
            markersize=7.0,
            color=TASK_COLORS[task],
            ecolor=TASK_COLORS[task],
            elinewidth=1.45,
            capsize=2.8,
            capthick=1.05,
            markeredgecolor="white",
            markeredgewidth=0.45,
            label=TASK_LABELS[(axis_name, task)],
            zorder=3,
        )
    else:
        ax.scatter(
            xpos,
            y,
            s=58,
            color=TASK_COLORS[task],
            marker=MARKER_MAP.get(task, "o"),
            edgecolors="white",
            linewidths=0.45,
            label=TASK_LABELS[(axis_name, task)],
            zorder=3,
        )

    if show_significance and "roc_auc_perm_q" in sub.columns:
        qvals = pd.to_numeric(sub["roc_auc_perm_q"], errors="coerce").to_numpy(dtype=float)
        for xx, yy, qq in zip(xpos, y, qvals):
            if np.isfinite(qq) and qq < 0.05 and np.isfinite(yy):
                ax.text(
                    xx,
                    min(0.985, yy + 0.055),
                    "*",
                    ha="center",
                    va="bottom",
                    fontsize=12.5,
                    color=TASK_COLORS[task],
                    zorder=5,
                )


def plot_axis_main_figure(summary_df: pd.DataFrame, axis_name: str, out_prefix: str, width_cm: float = 18.0, height_cm: float = 9.0) -> Tuple[str, str]:
    set_publication_style(base_fontsize=10.0)
    df = summary_df.loc[(summary_df["axis"] == axis_name) & (summary_df["task"].isin(TASK_ORDER))].copy()
    if df.empty:
        raise RuntimeError(f"No summary rows found for {axis_name}")

    band_order = _ordered_band_labels(df)
    df["band_set_label"] = pd.Categorical(df["band_set_label"], categories=band_order, ordered=True)
    df = df.sort_values(["band_set_label", "task"])

    fig, ax = plt.subplots(1, 1, figsize=(width_cm / 2.54, height_cm / 2.54), constrained_layout=False)
    fig.subplots_adjust(left=0.10, right=0.985, top=0.78, bottom=0.21)

    add_panel_letter(ax, "A", x=-0.08, y=1.03)
    task_order = [t for t in TASK_ORDER if t in df["task"].astype(str).unique().tolist()]
    offsets = np.linspace(-0.27, 0.27, num=max(len(task_order), 1))
    x_positions = np.arange(len(band_order), dtype=float)
    for offset, task in zip(offsets, task_order):
        sub = df.loc[df["task"] == task].copy()
        _plot_task_points_with_ci(
            ax=ax,
            sub=sub,
            band_order=band_order,
            task=task,
            axis_name=axis_name,
            metric="roc_auc",
            offset=offset,
            show_significance=True,
        )

    ax.axhline(0.5, linestyle="--", linewidth=0.9, color="#A9A9A9", zorder=1)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlim(-0.55, len(band_order) - 0.45)
    ax.set_xticks(x_positions)
    ax.set_xticklabels(band_order)
    ax.set_ylabel("ROC-AUC")
    ax.set_xlabel("Frequency band")
    ax.grid(axis="y", alpha=0.16, linewidth=0.6)

    handles, labels = ax.get_legend_handles_labels()
    handles, labels = _dedup_legend(handles, labels)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=2, frameon=False, fontsize=8.0)

    title = "Axis 1: ADHD-only-trained EEG axis" if axis_name == "axis1" else "Axis 2: non-ADHD-trained EEG axis"
    fig.suptitle(title, y=0.992)

    has_any_ci = _ci_available(df, "roc_auc")
    note = r"Permutation-based ROC-AUC; * $q_{FDR}<0.05$ within task across bands."
    if has_any_ci:
        note += " Error bars show bootstrap 95% CI where available."
    else:
        note += " Bootstrap CI were unavailable in this quick run."
    fig.text(0.5, 0.075, note, ha="center", va="center", fontsize=8.0)

    png = f"{out_prefix}.png"
    pdf = f"{out_prefix}.pdf"
    fig.savefig(png, dpi=400)
    fig.savefig(pdf)
    plt.close(fig)
    return png, pdf


def build_group_count_summary(subjects_df: pd.DataFrame, sample_label: str = "analysis_sample") -> pd.DataFrame:

    rows = []
    labels = [
        ("HC_explicit", subjects_df["explicit_hc"]),
        ("ADHD_current_confirmed_any", subjects_df["adhd_current_confirmed"]),
        ("nonADHD_current_confirmed_any", subjects_df["nonadhd_current_confirmed"]),
        ("ASD_current_confirmed", subjects_df["asd_current_confirmed"]),
        ("MDD_current_confirmed", subjects_df["mdd_current_confirmed"]),
        ("ADHD_primary", subjects_df["adhd_primary"]),
        ("nonADHD_primary", subjects_df["otherdx_primary"]),
    ]
    for label, mask in labels:
        rows.append({"sample": sample_label, "label": label, "n": int(mask.fillna(False).sum())})
    rows.append({"sample": sample_label, "label": "group_primary_HC", "n": int((subjects_df["group_primary"] == HC_GROUP).sum())})
    rows.append({"sample": sample_label, "label": "group_primary_ADHD", "n": int((subjects_df["group_primary"] == ADHD_GROUP).sum())})
    rows.append({"sample": sample_label, "label": "group_primary_nonADHD", "n": int((subjects_df["group_primary"] == OTHERDX_GROUP).sum())})
    rows.append({"sample": sample_label, "label": "unassigned_or_excluded", "n": int(subjects_df["group_primary"].isna().sum())})
    rows.append({"sample": sample_label, "label": "n_subjects_total", "n": int(subjects_df["subject_id"].nunique(dropna=True))})
    return pd.DataFrame(rows)


def _fmt_ci(lo: float, hi: float) -> str:
    if np.isfinite(lo) and np.isfinite(hi):
        return f" [{lo:.3f}, {hi:.3f}]"
    return ""


def write_results_summary_text(summary_df: pd.DataFrame, axis_name: str, out_path: Path) -> None:
    sub = summary_df.loc[summary_df["axis"] == axis_name].copy()
    if sub.empty:
        return
    title = "Axis 1 (ADHD-only-trained axis)" if axis_name == "axis1" else "Axis 2 (non-ADHD-trained axis)"
    lines = [title, ""]
    task_order = [t for t in TASK_ORDER if t in sub["task"].astype(str).unique().tolist()]
    for task in task_order:
        task_df = sub.loc[sub["task"] == task].copy().sort_values("roc_auc", ascending=False)
        if task_df.empty:
            continue
        best = task_df.iloc[0]
        task_label = TASK_LABELS[(axis_name, task)].replace("\n", " ")
        line = (
            f"{task_label}: best ROC-AUC at {best['band_set_label']} = {best['roc_auc']:.3f}"
            f"{_fmt_ci(best.get('roc_auc_ci_low', np.nan), best.get('roc_auc_ci_high', np.nan))}"
        )
        if np.isfinite(best.get('roc_auc_perm_q', np.nan)):
            line += f", q_perm = {best['roc_auc_perm_q']:.4g}"
        line += (
            f"; balanced accuracy = {best['balanced_accuracy']:.3f}"
            f"{_fmt_ci(best.get('balanced_accuracy_ci_low', np.nan), best.get('balanced_accuracy_ci_high', np.nan))}"
            f"; sensitivity = {best['sensitivity']:.3f}"
            f"{_fmt_ci(best.get('sensitivity_ci_low', np.nan), best.get('sensitivity_ci_high', np.nan))}"
            f"; specificity = {best['specificity']:.3f}"
            f"{_fmt_ci(best.get('specificity_ci_low', np.nan), best.get('specificity_ci_high', np.nan))}."
        )
        if task.startswith("external") and float(best.get('sensitivity', np.nan)) < 0.35 and float(best.get('specificity', np.nan)) > 0.85:
            line += " Threshold-dependent transfer performance was conservative on this external set (low sensitivity with high specificity), so ROC-AUC should be interpreted as the primary metric."
        lines.append(line)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="HBN dual-axis cross-diagnostic ML with fold-wise GAM age/sex residualization")
    parser.add_argument("--feature_csv", required=True, help="EEG feature CSV with FileName column")
    parser.add_argument("--diag_csv", required=True, help="Diagnosis_ClinicianConsensus.csv")
    parser.add_argument("--demo_csv", required=True, help="Basic_Demos.csv")
    parser.add_argument("--phenotype_csv", default=None, help="Optional phenotype.csv for age/sex fallback")
    parser.add_argument("--out_dir", default="ml_dualaxis_outputs", help="Output directory")
    parser.add_argument("--feature_exclude_cols", nargs="*", default=None, help="Additional numeric metadata columns to exclude")
    parser.add_argument("--band_mode", choices=["all", "separate", "seperate", "custom"], default="separate", help="Band grouping mode")
    parser.add_argument("--bands", default=None, help="Custom band groups, e.g. beta+broadband or delta+theta;beta+broadband")
    parser.add_argument("--outer_folds", type=int, default=5, help="Outer CV folds")
    parser.add_argument("--inner_folds", type=int, default=5, help="Inner CV folds")
    parser.add_argument("--random_state", type=int, default=42, help="Random seed")
    parser.add_argument("--n_jobs", type=int, default=1, help="GridSearchCV n_jobs")
    parser.add_argument("--bootstrap_reps", type=int, default=2000, help="Bootstrap repetitions for CIs")
    parser.add_argument("--bootstrap_ci", type=float, default=0.95, help="Bootstrap CI level")
    parser.add_argument("--permutation_reps", type=int, default=5000, help="Permutation repetitions for ROC-AUC")
    parser.add_argument("--gam_basis_df", type=int, default=8, help="Basis dimension for age smooth in GAM residualizer")
    parser.add_argument("--gam_alpha_min_log10", type=float, default=-3.0, help="Lower log10 bound for residualizer alpha grid")
    parser.add_argument("--gam_alpha_max_log10", type=float, default=4.0, help="Upper log10 bound for residualizer alpha grid")
    parser.add_argument("--gam_alpha_grid_n", type=int, default=8, help="Number of residualizer alpha values")
    parser.add_argument("--age_min", type=float, default=None, help="Minimum age")
    parser.add_argument("--age_max", type=float, default=None, help="Maximum age")
    parser.add_argument("--external_asd_csv", default=None, help="External ASD-vs-HC CSV")
    parser.add_argument("--external_mdd_csv", default=None, help="External MDD-vs-HC CSV")
    parser.add_argument("--axis_mode", choices=["both", "axis1", "axis2"], default="both", help="Which transfer axis to run")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    feature_df = pd.read_csv(args.feature_csv, low_memory=False)
    diag_df = pd.read_csv(args.diag_csv, low_memory=False)
    demo_df = pd.read_csv(args.demo_csv, low_memory=False)
    phenotype_df = pd.read_csv(args.phenotype_csv, low_memory=False) if args.phenotype_csv else None

    feature_df, subject_demo = prepare_demographics(demo_df, feature_df, phenotype_df)
    subject_groups_full = classify_subjects(
        diag_df,
        inclusive_primary=False,
        include_asd_mdd_in_otherdx=False,
    )

    merged = feature_df.merge(subject_groups_full, on="subject_id", how="left")
    merged = merged.dropna(subset=["age_years", "sex_female"]).copy()
    if args.age_min is not None:
        merged = merged.loc[merged["age_years"] >= args.age_min].copy()
    if args.age_max is not None:
        merged = merged.loc[merged["age_years"] <= args.age_max].copy()
    ensure_unique_nonmissing_subject_ids(merged[["subject_id"]].drop_duplicates(), "internal sample")

                                                                                   
    subject_groups_analysis = merged[["subject_id"]].drop_duplicates().merge(subject_groups_full, on="subject_id", how="left")

    eeg_feature_cols, feature_meta = get_numeric_feature_columns(merged, extra_exclude_cols=args.feature_exclude_cols)
    band_info = infer_band_info(eeg_feature_cols)
    band_groups = build_band_groups(eeg_feature_cols=eeg_feature_cols, band_info=band_info, band_mode=args.band_mode, bands_arg=args.bands)
    alpha_grid = np.logspace(args.gam_alpha_min_log10, args.gam_alpha_max_log10, args.gam_alpha_grid_n)
    feature_mode = "eeg_gam_resid_age_sex"

                                     
    source_adhd_df = prepare_source_df(merged, ADHD_GROUP, eeg_feature_cols)
    source_other_df = prepare_source_df(merged, OTHERDX_GROUP, eeg_feature_cols)
    apply_other_df = prepare_apply_df(merged, OTHERDX_GROUP, eeg_feature_cols)
    apply_adhd_df = prepare_apply_df(merged, ADHD_GROUP, eeg_feature_cols)

                       
    external_asd_df = None
    external_mdd_df = None
    external_meta = {}
    if args.external_asd_csv:
        external_asd_df, meta_asd = build_external_test_table(Path(args.external_asd_csv), ASD_GROUP)
        ensure_no_subject_overlap(merged["subject_id"].tolist(), external_asd_df, "external ASD dataset")
        external_meta["asd"] = meta_asd
    if args.external_mdd_csv:
        external_mdd_df, meta_mdd = build_external_test_table(Path(args.external_mdd_csv), MDD_GROUP)
        ensure_no_subject_overlap(merged["subject_id"].tolist(), external_mdd_df, "external MDD dataset")
        external_meta["mdd"] = meta_mdd

    summary_rows: List[Dict[str, object]] = []
    predictions_frames: List[pd.DataFrame] = []

    axis_configs_all = [
        ("axis1", ADHD_GROUP, source_adhd_df, OTHERDX_GROUP, apply_other_df, external_asd_df, external_mdd_df),
        ("axis2", OTHERDX_GROUP, source_other_df, ADHD_GROUP, apply_adhd_df, external_asd_df, external_mdd_df),
    ]
    if args.axis_mode == "axis1":
        axis_configs = [axis_configs_all[0]]
    elif args.axis_mode == "axis2":
        axis_configs = [axis_configs_all[1]]
    else:
        axis_configs = axis_configs_all

    for axis_name, source_label, source_df, apply_label, apply_df, ext_asd, ext_mdd in axis_configs:
        for band_group in band_groups:
            eeg_cols_band = band_group["eeg_columns"]
            if len(eeg_cols_band) == 0:
                continue
            fold_df, oof_pred_df, apply_score_df = nested_cv_train_source_and_crossapply_target(
                source_df=source_df,
                target_apply_df=apply_df,
                eeg_cols=eeg_cols_band,
                feature_mode=feature_mode,
                outer_folds=args.outer_folds,
                inner_folds=args.inner_folds,
                random_state=stable_seed_from_tokens(args.random_state, axis_name, band_group["band_set_label"]),
                n_jobs=args.n_jobs,
                gam_basis_df=args.gam_basis_df,
                alpha_grid=alpha_grid,
                source_case_label=source_label,
                apply_case_label=apply_label,
            )
            oof_pred_df["axis"] = axis_name
            oof_pred_df["task"] = "source_internal"
            oof_pred_df["band_set_label"] = band_group["band_set_label"]
            oof_pred_df["selected_bands"] = "+".join(band_group["band_names"])
            predictions_frames.append(oof_pred_df)

            source_summary = summarize_prediction_df(
                pred_df=oof_pred_df,
                axis_name=axis_name,
                task_name="source_internal",
                band_set_label=band_group["band_set_label"],
                selected_bands="+".join(band_group["band_names"]),
                bootstrap_reps=args.bootstrap_reps,
                bootstrap_ci=args.bootstrap_ci,
                permutation_reps=args.permutation_reps,
                random_state=stable_seed_from_tokens(args.random_state, axis_name, band_group["band_set_label"], "source_internal"),
            )
            summary_rows.append(source_summary)

            internal_cross_df = build_internal_crossapply_prediction_df(oof_pred_df, apply_score_df, apply_label)
            if not internal_cross_df.empty:
                internal_cross_df["axis"] = axis_name
                internal_cross_df["task"] = "crossapply_internal"
                internal_cross_df["band_set_label"] = band_group["band_set_label"]
                internal_cross_df["selected_bands"] = "+".join(band_group["band_names"])
                predictions_frames.append(internal_cross_df)
            cross_summary = summarize_prediction_df(
                pred_df=internal_cross_df,
                axis_name=axis_name,
                task_name="crossapply_internal",
                band_set_label=band_group["band_set_label"],
                selected_bands="+".join(band_group["band_names"]),
                bootstrap_reps=args.bootstrap_reps,
                bootstrap_ci=args.bootstrap_ci,
                permutation_reps=args.permutation_reps,
                random_state=stable_seed_from_tokens(args.random_state, axis_name, band_group["band_set_label"], "crossapply_internal"),
            )
            summary_rows.append(cross_summary)

            ext_asd_pred = fit_full_source_and_external_crossapply(
                source_df=source_df,
                external_df=ext_asd,
                eeg_cols=eeg_cols_band,
                feature_mode=feature_mode,
                inner_folds=args.inner_folds,
                random_state=stable_seed_from_tokens(args.random_state, axis_name, band_group["band_set_label"], "external_asd"),
                n_jobs=args.n_jobs,
                gam_basis_df=args.gam_basis_df,
                alpha_grid=alpha_grid,
                source_case_label=source_label,
                external_case_label=ASD_GROUP,
            )
            if not ext_asd_pred.empty:
                ext_asd_pred["axis"] = axis_name
                ext_asd_pred["task"] = "external_asd"
                ext_asd_pred["band_set_label"] = band_group["band_set_label"]
                ext_asd_pred["selected_bands"] = "+".join(band_group["band_names"])
                predictions_frames.append(ext_asd_pred)
            asd_summary = summarize_prediction_df(
                pred_df=ext_asd_pred,
                axis_name=axis_name,
                task_name="external_asd",
                band_set_label=band_group["band_set_label"],
                selected_bands="+".join(band_group["band_names"]),
                bootstrap_reps=args.bootstrap_reps,
                bootstrap_ci=args.bootstrap_ci,
                permutation_reps=args.permutation_reps,
                random_state=stable_seed_from_tokens(args.random_state, axis_name, band_group["band_set_label"], "external_asd"),
            )
            summary_rows.append(asd_summary)

            ext_mdd_pred = fit_full_source_and_external_crossapply(
                source_df=source_df,
                external_df=ext_mdd,
                eeg_cols=eeg_cols_band,
                feature_mode=feature_mode,
                inner_folds=args.inner_folds,
                random_state=stable_seed_from_tokens(args.random_state, axis_name, band_group["band_set_label"], "external_mdd"),
                n_jobs=args.n_jobs,
                gam_basis_df=args.gam_basis_df,
                alpha_grid=alpha_grid,
                source_case_label=source_label,
                external_case_label=MDD_GROUP,
            )
            if not ext_mdd_pred.empty:
                ext_mdd_pred["axis"] = axis_name
                ext_mdd_pred["task"] = "external_mdd"
                ext_mdd_pred["band_set_label"] = band_group["band_set_label"]
                ext_mdd_pred["selected_bands"] = "+".join(band_group["band_names"])
                predictions_frames.append(ext_mdd_pred)
            mdd_summary = summarize_prediction_df(
                pred_df=ext_mdd_pred,
                axis_name=axis_name,
                task_name="external_mdd",
                band_set_label=band_group["band_set_label"],
                selected_bands="+".join(band_group["band_names"]),
                bootstrap_reps=args.bootstrap_reps,
                bootstrap_ci=args.bootstrap_ci,
                permutation_reps=args.permutation_reps,
                random_state=stable_seed_from_tokens(args.random_state, axis_name, band_group["band_set_label"], "external_mdd"),
            )
            summary_rows.append(mdd_summary)

    summary_df = pd.DataFrame(summary_rows)
    if summary_df.empty:
        raise RuntimeError("No ML evaluations were completed.")
                                                                                   
    summary_df["roc_auc_perm_q"] = np.nan
    for (axis_name, task_name), sub_idx in summary_df.groupby(["axis", "task"]).groups.items():
        sub_p = summary_df.loc[list(sub_idx), "roc_auc_perm_p"].tolist()
        summary_df.loc[list(sub_idx), "roc_auc_perm_q"] = benjamini_hochberg_qvalues(sub_p)

    predictions_df = pd.concat(predictions_frames, ignore_index=True) if predictions_frames else pd.DataFrame()
    group_count_df_full = build_group_count_summary(subject_groups_full, sample_label="diagnosis_table")
    group_count_df_analysis = build_group_count_summary(subject_groups_analysis, sample_label="analysis_sample")

                  
    subject_groups_analysis.to_csv(out_dir / "subject_level_groups.csv", index=False)
    group_count_df_analysis.to_csv(out_dir / "group_count_summary.csv", index=False)
    group_count_df_full.to_csv(out_dir / "group_count_summary_diagnosis_table.csv", index=False)
    group_count_df_analysis.to_csv(out_dir / "group_count_summary_analysis_sample.csv", index=False)
    summary_df.to_csv(out_dir / "ml_summary_dualaxis.csv", index=False)
    predictions_df.to_csv(out_dir / "ml_predictions_dualaxis.csv", index=False)

    bootstrap_keep = [
        "axis", "task", "band_set_label", "selected_bands", "n_total", "n_hc", "n_case",
        "roc_auc", "roc_auc_ci_low", "roc_auc_ci_high",
        "balanced_accuracy", "balanced_accuracy_ci_low", "balanced_accuracy_ci_high",
        "sensitivity", "sensitivity_ci_low", "sensitivity_ci_high",
        "specificity", "specificity_ci_low", "specificity_ci_high",
    ]
    perm_keep = ["axis", "task", "band_set_label", "selected_bands", "roc_auc_perm_p", "roc_auc_perm_q"]
    summary_df[bootstrap_keep].to_csv(out_dir / "ml_bootstrap_summary_dualaxis.csv", index=False)
    summary_df[perm_keep].to_csv(out_dir / "ml_permutation_summary_dualaxis.csv", index=False)
    for axis_name in ["axis1", "axis2"]:
        axis_sub = summary_df.loc[summary_df["axis"] == axis_name].copy()
        if not axis_sub.empty:
            axis_sub[bootstrap_keep].to_csv(out_dir / f"ml_bootstrap_summary_{axis_name}.csv", index=False)
            axis_sub[perm_keep].to_csv(out_dir / f"ml_permutation_summary_{axis_name}.csv", index=False)
            write_results_summary_text(summary_df, axis_name, out_dir / f"results_summary_{axis_name}.txt")

    generated_figures = {}
    if args.axis_mode in {"both", "axis1"}:
        fig1_main_png, fig1_main_pdf = plot_axis_main_figure(summary_df, "axis1", str(out_dir / "main_figure_axis1_adhd_trained"))
        generated_figures["axis1_main_png"] = fig1_main_png
        generated_figures["axis1_main_pdf"] = fig1_main_pdf
    if args.axis_mode in {"both", "axis2"}:
        fig2_main_png, fig2_main_pdf = plot_axis_main_figure(summary_df, "axis2", str(out_dir / "main_figure_axis2_nonadhd_trained"))
        generated_figures["axis2_main_png"] = fig2_main_png
        generated_figures["axis2_main_pdf"] = fig2_main_pdf

    config = {
        "feature_csv": str(args.feature_csv),
        "diag_csv": str(args.diag_csv),
        "demo_csv": str(args.demo_csv),
        "phenotype_csv": str(args.phenotype_csv) if args.phenotype_csv else None,
        "out_dir": str(out_dir),
        "feature_mode": feature_mode,
        "band_mode": args.band_mode,
        "bands": args.bands,
        "axis_mode": args.axis_mode,
        "outer_folds": args.outer_folds,
        "inner_folds": args.inner_folds,
        "random_state": args.random_state,
        "n_jobs": args.n_jobs,
        "bootstrap_reps": args.bootstrap_reps,
        "bootstrap_ci": args.bootstrap_ci,
        "permutation_reps": args.permutation_reps,
        "gam_basis_df": args.gam_basis_df,
        "gam_alpha_grid": alpha_grid.tolist(),
        "inclusive_primary": False,
        "include_asd_mdd_in_otherdx": False,
        "external_asd_csv": str(args.external_asd_csv) if args.external_asd_csv else None,
        "external_mdd_csv": str(args.external_mdd_csv) if args.external_mdd_csv else None,
        "feature_meta": feature_meta,
        "band_groups": band_groups,
        "external_meta": external_meta,
        "generated_figures": generated_figures,
    }
    with open(out_dir / "ml_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    print(f"Axis mode: {args.axis_mode}")
    print(f"Analysis-sample subjects: {subject_groups_analysis['subject_id'].nunique()}")
    print(f"Analysis-sample HC: {(subject_groups_analysis['group_primary'] == HC_GROUP).sum()}")
    print(f"Analysis-sample ADHD-only: {(subject_groups_analysis['group_primary'] == ADHD_GROUP).sum()}")
    print(f"Analysis-sample non-ADHD: {(subject_groups_analysis['group_primary'] == OTHERDX_GROUP).sum()}")
    if args.external_asd_csv:
        print(f"External ASD rows after filtering: {0 if external_asd_df is None else len(external_asd_df)}")
    if args.external_mdd_csv:
        print(f"External MDD rows after filtering: {0 if external_mdd_df is None else len(external_mdd_df)}")
    if "axis1_main_pdf" in generated_figures:
        print(f"Axis 1 main ROC-AUC figure: {generated_figures['axis1_main_pdf']}")
    if "axis2_main_pdf" in generated_figures:
        print(f"Axis 2 main ROC-AUC figure: {generated_figures['axis2_main_pdf']}")


if __name__ == "__main__":
    main()
