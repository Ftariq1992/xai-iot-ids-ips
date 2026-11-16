#!/usr/bin/env python
"""
defence_pipeline.py -- one reproducible pipeline for the revised thesis results.

It produces real, re-runnable results for the supervisor's critical checklist items:
  * exact-duplicate removal before any split, with per-class counts before/after
  * hash-grouped splits: an identical feature vector never sits on both sides of a split
  * DDoS/DoS conflict audit: how many identical feature vectors carry BOTH labels
  * ToN_IoT: stratified random sample over ALL classes (normal + every attack type)
  * hyperparameters tuned on a disjoint tuning split with a macro-F1 objective
  * 5-fold grouped CV: accuracy, balanced accuracy, macro-/weighted-F1, MCC; 8-class and
    DDoS+DoS-merged (7-class) metrics from the same predictions
  * significance: McNemar (out-of-fold predictions) and Nadeau-Bengio corrected t-test (folds)
  * bootstrap 95% CIs, including DDoS and DoS recall
  * MEASURED prevalence-matched accuracy at natural CICIoT2023 class proportions (8- and 7-class)
  * corpus class counts computed from your own files
  * single-feature leakage audit, Number ablation, timing-feature ablation (8- and 34-class)
  * SHAP: path-dependent TreeSHAP, stated multiclass aggregation, stability across folds,
    per-class beeswarms, deletion-curve faithfulness
  * per-instance mapping: predicted class -> MITRE ATT&CK technique (+ CWE only where defensible),
    action refined by each alert's top local SHAP features; a rating sheet for practitioners
  * Fleiss'/Cohen's kappa from the returned ratings
  * optional: Neto et al. reproduction on the official merged CSVs, if you have them

First edit paths.json (next to this script) so it points at your dataset folders, then:
  python defence_pipeline.py --stage check       (verifies Python, libraries and dataset paths)
Run the stages one at a time (each writes its own folder under --out), or use run_all.bat / run_all.sh:
  python defence_pipeline.py --stage manifest    (seconds; needs the cic_main cache; records which files built the labels)
  python defence_pipeline.py --stage corpus      (~10 min, disk-bound)
  python defence_pipeline.py --stage cic_main    (~60-90 min)
  python defence_pipeline.py --stage cic_diag    (~20-30 min)
  python defence_pipeline.py --stage cic_xai     (~10-15 min)
  python defence_pipeline.py --stage ton_main    (~30-45 min)
  python defence_pipeline.py --stage ton_xai     (~5-10 min)
  python defence_pipeline.py --stage neto --merged-dir "D:\\path\\to\\merged_csvs"
  python defence_pipeline.py --stage cic_natural (~25 min; natural-proportion holdout from unseen files/blocks)
  python defence_pipeline.py --stage cic_window  (~25 min; window-level aggregate features)
  python defence_pipeline.py --stage cic_improve (~25 min; class-weighting, multipliers, ensemble)
  python defence_pipeline.py --stage cic_window_files (~10 min; window features on UNSEEN files, the decisive test)
  python defence_pipeline.py --stage cic_loto    (~20 min; leave-one-technique-out)
  python defence_pipeline.py --stage cross_dataset (~1 min; schema audit + aligned test)
  python defence_pipeline.py --stage xai_extra   (~12 min; insertion curve, RF TreeSHAP cost, alert latency)
  python defence_pipeline.py --stage mapping_eval (seconds; needs cic_main and ton_main)
  python defence_pipeline.py --stage metrics_table (seconds; precision/recall/F1/MCC for every model from the saved predictions)
  python defence_pipeline.py --stage generic --third-file F.csv --third-label COL   (third dataset)
  python defence_pipeline.py --stage kappa --ratings-dir "D:\\path\\to\\ratings"
Add --quick to any stage for a fast smoke test on tiny samples first.
Every stage writes summary.txt (the numbers for the thesis) plus CSV tables and figures.
"""

import argparse
import datetime
import shutil
import sys
import glob
import json
import os
import platform
import re
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef,
                             classification_report, confusion_matrix, roc_auc_score,
                             average_precision_score, roc_curve, cohen_kappa_score, precision_recall_curve)
from xgboost import XGBClassifier
import shap

warnings.filterwarnings("ignore")
try:
    from lightgbm import LGBMClassifier
    HAVE_LGBM = True
except Exception:
    HAVE_LGBM = False
try:
    from catboost import CatBoostClassifier
    HAVE_CAT = True
except Exception:
    HAVE_CAT = False

def load_paths():
    """Dataset locations are read from paths.json (next to this script, or in the current folder),
    so the script runs unchanged on any machine. Command-line options override the file."""
    for folder in (os.path.dirname(os.path.abspath(__file__)), os.getcwd()):
        f = os.path.join(folder, "paths.json")
        if os.path.exists(f):
            with open(f, encoding="utf-8") as fh:
                return {k: (v or None) for k, v in json.load(fh).items()}
    return {}


PATHS = load_paths()
DEFAULT_CIC_DIR = PATHS.get("cic_dir")
DEFAULT_TON_FILE = PATHS.get("ton_file")
SEED = 42

FULL = dict(files_per_tech=2, rows_per_file=15000, fam_cap=60000, tech_cap_34=10000, tune_cap=40000,
            n_iter=8, folds=5, ton_cap=20000, shap_rows=1500, shap_fold_rows=400, boot=1000,
            prev_reps=200, audit_cap=120000, merged_files=5, latency_rows=10000, deletion_rows=20000,
            alerts_per_class_cic=6, alerts_per_class_ton=4, extra_seeds=[7, 21, 84], inst_del_rows=3000)
QUICK = dict(files_per_tech=1, rows_per_file=300, fam_cap=400, tech_cap_34=150, tune_cap=600,
             n_iter=2, folds=3, ton_cap=200, shap_rows=100, shap_fold_rows=40, boot=30,
             prev_reps=10, audit_cap=2000, merged_files=1, latency_rows=200, deletion_rows=300,
             alerts_per_class_cic=2, alerts_per_class_ton=2, extra_seeds=[7], inst_del_rows=200)

FULL.update(nat_small=40000, nat_chunks=6, nat_test_per_tech=6000, nat_gap=10000, nat_offset=20000, win=50, win_block=500,
            win_folds=4, win_trees=300, improve_folds=3, loto_cap=100000, loto_trees=150, latency_alerts=200,
            rf_shap_max_sec=300, rf_shap_batches=[20, 100], generic_max_rows=0, wf_test_files=3, wf_chunk=4000)
QUICK.update(nat_small=1000, nat_chunks=2, nat_test_per_tech=150, nat_gap=100, nat_offset=50, win=8, win_block=40,
             win_folds=3, win_trees=15, improve_folds=2, loto_cap=600, loto_trees=15, latency_alerts=15,
             rf_shap_max_sec=20, rf_shap_batches=[5, 10], generic_max_rows=0, wf_test_files=2, wf_chunk=60)

FAMILY_RULES = [("benign", "Benign"), ("ddos", "DDoS"), ("dos-", "DoS"), ("recon", "Recon"),
                ("vulnerabilityscan", "Recon"), ("mirai", "Mirai"), ("mitm", "Spoofing"),
                ("spoofing", "Spoofing"), ("browserhijacking", "Web-based"),
                ("commandinjection", "Web-based"), ("sqlinjection", "Web-based"), ("xss", "Web-based"),
                ("uploading_attack", "Web-based"), ("backdoor", "Web-based"),
                ("dictionarybruteforce", "BruteForce")]
TIMING_FEATURES = ["IAT", "Rate", "Srate", "Drate", "flow_duration"]
# Fallback only: family counts published by Tolay (2026). The `corpus` stage replaces these with your own counts.
PUBLISHED_FAMILY_COUNTS = {"DDoS": 33984450, "DoS": 7845120, "Mirai": 2634054, "Benign": 1098191,
                           "Recon": 690534, "Spoofing": 486458, "Web-based": 24829, "BruteForce": 13064}
DEFAULT_PARAMS = {"XGBoost": dict(n_estimators=300, max_depth=8, learning_rate=0.1, subsample=0.8,
                                  colsample_bytree=0.85, reg_lambda=1.0, min_child_weight=1),
                  "RandomForest": dict(n_estimators=200, max_depth=None, min_samples_leaf=2, max_features="sqrt"),
                  "LightGBM": dict(n_estimators=400, num_leaves=63, learning_rate=0.05, subsample=0.8,
                                   colsample_bytree=0.7)}
SEARCH_SPACE = {
    "XGBoost": {"n_estimators": [200, 300, 500], "max_depth": [4, 6, 8], "learning_rate": [0.05, 0.1],
                "subsample": [0.8, 1.0], "colsample_bytree": [0.7, 0.85, 1.0], "reg_lambda": [1.0, 3.0],
                "min_child_weight": [1, 5]},
    "RandomForest": {"rf__n_estimators": [100, 200, 300], "rf__max_depth": [None, 16, 24],
                     "rf__min_samples_leaf": [1, 2, 4], "rf__max_features": ["sqrt", "log2"]},
    "LightGBM": {"n_estimators": [200, 400], "num_leaves": [31, 63, 127], "learning_rate": [0.05, 0.1],
                 "subsample": [0.8, 1.0], "colsample_bytree": [0.7, 1.0]},
}

# ---------------------------------------------------------------------------------------------
# Remediation taxonomy: predicted class -> MITRE ATT&CK technique, CWE only where a weakness is
# actually exploited, and an action family refined per alert by its top local SHAP feature.
# ---------------------------------------------------------------------------------------------
CIC_ATTACK_MAP = {
    "DDoS": dict(technique="T1498 Network Denial of Service", cwe="CWE-770 Allocation of Resources Without Limits or Throttling (via CAPEC-125)", kind="flood"),
    "DoS": dict(technique="T1498/T1499 Network or Endpoint Denial of Service", cwe="CWE-770 Allocation of Resources Without Limits or Throttling (via CAPEC-125)", kind="flood"),
    "Volumetric": dict(technique="T1498 Network Denial of Service", cwe="CWE-770 Allocation of Resources Without Limits or Throttling (via CAPEC-125)", kind="flood"),
    "Mirai": dict(technique="T1498 Network Denial of Service (botnet traffic)", cwe="CWE-798 Use of Hard-coded Credentials (via CAPEC-70)", kind="botnet"),
    "Recon": dict(technique="T1046 Network Service Discovery / T1595 Active Scanning", cwe="CWE-200 Exposure of Sensitive Information (via CAPEC-300)", kind="recon"),
    "Spoofing": dict(technique="T1557 Adversary-in-the-Middle (ARP/DNS spoofing)", cwe="CWE-290 Authentication Bypass by Spoofing (via CAPEC-94)", kind="spoofing"),
    "Web-based": dict(technique="T1190 Exploit Public-Facing Application", cwe="CWE-89 SQL Injection / CWE-79 XSS (via CAPEC-66, CAPEC-63)", kind="web"),
    "BruteForce": dict(technique="T1110 Brute Force", cwe="CWE-307 Improper Restriction of Excessive Authentication Attempts (via CAPEC-49)", kind="bruteforce"),
}
TON_ATTACK_MAP = {
    "backdoor": dict(technique="T1071 Application Layer Protocol (C2 channel) [provisional]", cwe="CWE-912 Hidden Functionality (author-assigned)", kind="c2"),
    "ddos": dict(technique="T1498 Network Denial of Service", cwe="CWE-770 Allocation of Resources Without Limits or Throttling (via CAPEC-125)", kind="flood"),
    "dos": dict(technique="T1498/T1499 Network or Endpoint Denial of Service", cwe="CWE-770 Allocation of Resources Without Limits or Throttling (via CAPEC-125)", kind="flood"),
    "injection": dict(technique="T1190 Exploit Public-Facing Application", cwe="CWE-89 SQL Injection (via CAPEC-66)", kind="web"),
    "mitm": dict(technique="T1557 Adversary-in-the-Middle", cwe="CWE-300 Channel Accessible by Non-Endpoint (via CAPEC-94)", kind="mitm"),
    "password": dict(technique="T1110 Brute Force", cwe="CWE-307 Improper Restriction of Excessive Authentication Attempts (via CAPEC-49)", kind="bruteforce"),
    "ransomware": dict(technique="T1486 Data Encrypted for Impact", cwe="CWE-506 Embedded Malicious Code (author-assigned)", kind="ransomware"),
    "scanning": dict(technique="T1046 Network Service Discovery / T1595 Active Scanning", cwe="CWE-200 Exposure of Sensitive Information (via CAPEC-300)", kind="recon"),
    "xss": dict(technique="T1190 Exploit Public-Facing Application", cwe="CWE-79 Cross-site Scripting (via CAPEC-63)", kind="web"),
}
ACTIONS = {
    "flood": {"flags": "Enable SYN cookies and cap half-open connections at the gateway; rate-limit the source",
              "protocol": "Filter or rate-limit the flooding protocol (e.g. ICMP echo, UDP) at ingress",
              "volume": "Apply per-source rate limiting and request upstream traffic scrubbing",
              "timing": "Throttle by packet arrival rate and request upstream traffic scrubbing",
              "default": "Apply ingress rate limiting and upstream traffic scrubbing"},
    "botnet": {"default": "Isolate the emitting device, reset its default credentials, block Telnet/SSH from the WAN"},
    "recon": {"default": "Block or tarpit the scanning source, close unused services, raise monitoring on targets"},
    "spoofing": {"default": "Enable dynamic ARP inspection / DNS response validation; pin static ARP for critical hosts"},
    "web": {"default": "Apply WAF rules for the payload class, validate input on the target service, patch it"},
    "bruteforce": {"default": "Lock out after repeated failures, enforce strong credentials or MFA, rate-limit logins"},
    "c2": {"default": "Isolate the host, block the remote endpoint, start forensic triage"},
    "ransomware": {"default": "Isolate the host, block lateral movement, restore from backup"},
    "mitm": {"default": "Enforce encrypted, authenticated channels; enable ARP/DHCP snooping on the segment"},
}
MITIGATIONS = {"flood": "M1037", "botnet": "M1037, M1027", "recon": "M1042, M1031, M1030", "spoofing": "M1037, M1031, M1030, M1041",
               "mitm": "M1041, M1035", "web": "M1048, M1050, M1051, M1016", "bruteforce": "M1036, M1032, M1027, M1018",
               "c2": "M1037, M1031", "ransomware": "M1040, M1053"}
GROUP_KEYS = [("flags", ["flag", "syn_count", "ack_count", "fin_count", "rst_count", "conn_state"]),
              ("protocol", ["protocol_type", "tcp", "udp", "icmp", "http", "dns", "arp", "dhcp", "igmp", "ipv",
                            "llc", "smtp", "ssh", "irc", "telnet", "proto", "service"]),
              ("timing", ["iat", "duration", "rate"]),
              ("volume", ["number", "tot_", "avg", "max", "min", "std", "variance", "bytes", "pkts",
                          "header_length", "magnitue", "radius", "covariance", "weight", "time_to_live"])]


# ------------------------------------------------------------------------------- utilities ----
class Report:
    def __init__(self, folder):
        os.makedirs(folder, exist_ok=True)
        self.folder = folder
        self.path = os.path.join(folder, "summary.txt")
        open(self.path, "w", encoding="utf-8").close()
        self(env_note())

    def __call__(self, *lines):
        with open(self.path, "a", encoding="utf-8") as f:
            for line in lines:
                print(line)
                f.write(str(line) + "\n")

    def table(self, df, name, title=None):
        df.to_csv(os.path.join(self.folder, name + ".csv"), index=False)
        if title:
            self("\n" + title)
        self(df.to_string(index=False))


def env_note():
    import sklearn, xgboost, scipy, matplotlib
    lg = __import__("lightgbm").__version__ if HAVE_LGBM else "not installed"
    return (f"Run {datetime.datetime.now():%Y-%m-%d %H:%M} | Python {platform.python_version()} | numpy {np.__version__}, "
            f"pandas {pd.__version__}, scikit-learn {sklearn.__version__}, xgboost {xgboost.__version__}, lightgbm {lg}, "
            f"shap {shap.__version__}, scipy {scipy.__version__} | {platform.system()} {platform.release()}, "
            f"{platform.processor() or platform.machine()}, {os.cpu_count()} logical CPUs")


def require(path, what, key):
    if not path or not os.path.exists(path):
        raise SystemExit(f"\n[!] {what} not found: {path}\n    Set \"{key}\" in paths.json (or pass --{key.replace('_', '-')}), "
                         f"then run:  python defence_pipeline.py --stage check\n")


def family_of(name):
    low = str(name).lower()
    for key, fam in FAMILY_RULES:
        if key in low:
            return fam
    return None


def clean_names(cols):
    seen, out = {}, []
    for c in cols:
        n = re.sub(r"_+", "_", re.sub(r"[^0-9a-zA-Z_]", "_", str(c).strip())).strip("_") or "f"
        if n in seen:
            seen[n] += 1
            n = f"{n}_{seen[n]}"
        else:
            seen[n] = 0
        out.append(n)
    return out


def to_feature_matrix(df, max_onehot=30):
    """Numeric features keep NaN (XGBoost/LightGBM handle it natively; other models impute inside
    their CV pipeline). Low-cardinality nominal fields are one-hot encoded; high-cardinality free-text
    fields (identifier-like, e.g. URIs, user agents, certificate subjects) are dropped and reported."""
    out = {}
    info = {"numeric": [], "onehot": [], "dropped_identifier_like": [], "dropped_constant": []}
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_bool_dtype(s) or pd.api.types.is_numeric_dtype(s):
            out[c] = pd.to_numeric(s, errors="coerce").astype(float)
            info["numeric"].append(c)
            continue
        s2 = s.astype(str).str.strip().replace({"-": np.nan, "": np.nan, "nan": np.nan, "None": np.nan})
        num = pd.to_numeric(s2, errors="coerce")
        nonnull = int(s2.notna().sum())
        if nonnull == 0 or num.notna().sum() >= 0.95 * nonnull:
            out[c] = num.astype(float)
            info["numeric"].append(c)
        elif s2.nunique(dropna=True) <= max_onehot:
            d = pd.get_dummies(s2.fillna("missing"), prefix=c, dtype=float)
            for k in d.columns:
                out[k] = d[k]
            info["onehot"].append(c)
        else:
            info["dropped_identifier_like"].append(c)
    X = pd.DataFrame(out, index=df.index).replace([np.inf, -np.inf], np.nan)
    const = [c for c in X.columns if X[c].nunique(dropna=False) <= 1]
    X = X.drop(columns=const)
    info["dropped_constant"] = const
    X.columns = clean_names(X.columns)
    return X, info


def dedup(X, y, names):
    """Drop exact duplicates (same feature vector AND label); report cross-label conflicts
    (same feature vector carrying different labels). Returns the hash used for grouped splits."""
    key = pd.util.hash_pandas_object(X.fillna(-9.87654321e12), index=False).values
    frame = pd.DataFrame({"h": key, "y": y})
    keep = ~frame.duplicated(subset=["h", "y"]).values
    lab = dict(enumerate(names))
    before = pd.Series(y).map(lab).value_counts()
    after = pd.Series(y[keep]).map(lab).value_counts()
    f2 = frame[keep]
    per_hash = f2.groupby("h")["y"].nunique()
    conflict = per_hash[per_hash > 1].index
    conf_by_class = f2[f2["h"].isin(conflict)]["y"].map(lab).value_counts()
    counts = pd.DataFrame({"class": names,
                           "rows_before_dedup": [int(before.get(n, 0)) for n in names],
                           "rows_after_dedup": [int(after.get(n, 0)) for n in names],
                           "rows_in_cross_label_conflict": [int(conf_by_class.get(n, 0)) for n in names]})
    counts["duplicates_removed_pct"] = (100 * (1 - counts.rows_after_dedup /
                                               counts.rows_before_dedup.replace(0, np.nan))).round(2)
    return keep, key, counts, f2


def pair_conflict(f2, names, a, b):
    if a not in names or b not in names:
        return None
    ia, ib = names.index(a), names.index(b)
    ha, hb = set(f2.loc[f2.y == ia, "h"]), set(f2.loc[f2.y == ib, "h"])
    inter = len(ha & hb)
    return dict(shared_vectors=inter, share_of_a=inter / max(len(ha), 1), share_of_b=inter / max(len(hb), 1))


def group_folds(y, groups, k, seed):
    """Stratified folds, then every row of a feature-vector group is moved to the fold of the group's
    first row, so identical vectors never fall on both sides of a split."""
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    fold = np.empty(len(y), dtype=int)
    for i, (_, te) in enumerate(skf.split(np.zeros(len(y)), y)):
        fold[te] = i
    return pd.Series(fold).groupby(pd.Series(groups)).transform("first").values


def group_cv_splits(y, groups, k, seed):
    f = group_folds(y, groups, k, seed)
    return [(np.where(f != i)[0], np.where(f == i)[0]) for i in range(k)]


def stratified_cap(idx, y, cap, seed=SEED):
    if len(idx) <= cap:
        return idx
    keep, _ = train_test_split(idx, train_size=cap, stratify=y[idx], random_state=seed)
    return np.sort(keep)


def reencode(y, names, keep_classes):
    keep_classes = sorted(keep_classes)
    mask = np.isin(y, keep_classes)
    new_names = [names[c] for c in keep_classes]
    remap = {c: i for i, c in enumerate(keep_classes)}
    return mask, np.array([remap[v] for v in y[mask]]), new_names


def metric_row(y, p):
    return dict(accuracy=accuracy_score(y, p), balanced_accuracy=balanced_accuracy_score(y, p),
                macro_f1=f1_score(y, p, average="macro", zero_division=0),
                weighted_f1=f1_score(y, p, average="weighted", zero_division=0),
                mcc=matthews_corrcoef(y, p))


def summarize(cv, prefix=""):
    cols = ["accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "mcc"]
    g = cv.groupby("model")
    out = pd.DataFrame({"model": list(g.size().index)})
    for c in cols:
        m, s = g[prefix + c].mean().values, g[prefix + c].std(ddof=1).fillna(0).values
        scale = 1 if c == "mcc" else 100
        out[c] = [f"{a * scale:.2f} ± {b * scale:.2f}" for a, b in zip(m, s)]
    if not prefix:
        out["mean_fit_s"] = g["fit_s"].mean().round(1).values
    order = g[prefix + "macro_f1"].mean().sort_values(ascending=False).index
    return out.set_index("model").loc[order].reset_index()


def boot_ci(y, p, fn, B, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(y)
    vals = [fn(y[i], p[i]) for i in (rng.integers(0, n, n) for _ in range(B))]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def mcnemar(y, p1, p2):
    a, b_ = p1 == y, p2 == y
    b, c = int(np.sum(a & ~b_)), int(np.sum(~a & b_))
    if b + c == 0:
        return b, c, 0.0, 1.0
    chi = (abs(b - c) - 1) ** 2 / (b + c)
    return b, c, chi, float(1 - stats.chi2.cdf(chi, 1))


def nadeau_bengio(d, k):
    """Corrected resampled t-test (Nadeau & Bengio, 2003) for k-fold CV differences."""
    d = np.asarray(d, float)
    J = len(d)
    if J < 2 or np.var(d, ddof=1) == 0:
        return float("nan"), float("nan")
    var = np.var(d, ddof=1) * (1.0 / J + 1.0 / (k - 1))
    t = d.mean() / np.sqrt(var)
    return float(t), float(2 * (1 - stats.t.cdf(abs(t), J - 1)))


def shap_3d(model, Xs):
    """Path-dependent TreeSHAP (no background data). Returns (rows, features, classes)."""
    sv = shap.TreeExplainer(model).shap_values(Xs)
    if isinstance(sv, list):
        sv = np.stack(sv, axis=-1)
    sv = np.asarray(sv)
    if sv.ndim == 2:
        sv = np.stack([-sv, sv], axis=-1)
    return sv


def feature_group(f):
    low = f.lower()
    for g, keys in GROUP_KEYS:
        if any(k in low for k in keys):
            return g
    return "default"


def plot_cm(y, p, names, title, path):
    cm = confusion_matrix(y, p, labels=list(range(len(names))))
    cmn = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(1.0 * len(names) + 2.5, 0.9 * len(names) + 2))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if cmn[i, j] > 0.6 else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return cm


def binary_metrics(y, proba, benign_idx):
    yb = (y != benign_idx).astype(int)
    score = 1 - proba[:, benign_idx]
    fpr, tpr, _ = roc_curve(yb, score)

    def fpr_at(t):
        return float(fpr[np.searchsorted(tpr, t, side="left")]) if (tpr >= t).any() else float("nan")

    return dict(roc_auc=roc_auc_score(yb, score), pr_auc=average_precision_score(yb, score),
                fpr_at_recall_95=fpr_at(0.95), fpr_at_recall_99=fpr_at(0.99))


def latency(model, Xs, reps=300):
    for _ in range(5):
        model.predict(Xs.iloc[[0]])
    t = []
    for i in range(reps):
        row = Xs.iloc[[i % len(Xs)]]
        t0 = time.perf_counter()
        model.predict(row)
        t.append(time.perf_counter() - t0)
    t0 = time.perf_counter()
    model.predict(Xs)
    batch = time.perf_counter() - t0
    return dict(single_row_median_ms=round(np.median(t) * 1000, 3), single_row_p95_ms=round(np.percentile(t, 95) * 1000, 3),
                batch_rows=len(Xs), batch_s=round(batch, 3), throughput_rows_per_s=int(len(Xs) / max(batch, 1e-9)))


def hardware_note(jobs):
    return f"Hardware: {platform.processor() or platform.machine()}, {os.cpu_count()} logical CPUs, {platform.system()} {platform.release()}; model threads n_jobs={jobs}"


# ------------------------------------------------------------------------------- models -------
def model_factories(n_classes, params, jobs, which):
    multi = n_classes > 2

    def xgb():
        return XGBClassifier(objective="multi:softprob" if multi else "binary:logistic",
                             eval_metric="mlogloss" if multi else "logloss", tree_method="hist",
                             random_state=SEED, n_jobs=jobs, **params.get("XGBoost", {}))

    def rf():
        return Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                         ("rf", RandomForestClassifier(random_state=SEED, n_jobs=jobs, **params.get("RandomForest", {})))])

    def lgbm():
        return LGBMClassifier(random_state=SEED, n_jobs=jobs, verbose=-1, subsample_freq=1, **params.get("LightGBM", {}))

    def lr():
        return Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", StandardScaler()),
                         ("lr", LogisticRegression(max_iter=500))])

    def mlp():
        return Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", StandardScaler()),
                         ("mlp", MLPClassifier(hidden_layer_sizes=(128, 64), early_stopping=True, max_iter=40,
                                               batch_size=512, random_state=SEED))])

    def cat():
        return CatBoostClassifier(loss_function="MultiClass" if multi else "Logloss", iterations=400, depth=6,
                                  learning_rate=0.1, random_seed=SEED, thread_count=jobs, verbose=0,
                                  allow_writing_files=False)

    table = {"cat": ("CatBoost", cat), "xgb": ("XGBoost", xgb), "rf": ("RandomForest", rf), "lgbm": ("LightGBM", lgbm),
             "lr": ("LogisticRegression", lr), "mlp": ("MLP", mlp)}
    out = {}
    for k in which:
        name, fn = table[k]
        if name == "CatBoost" and not HAVE_CAT:
            print("  CatBoost not installed (pip install catboost) - skipping it")
            continue
        if name == "LightGBM" and not HAVE_LGBM:
            print("  LightGBM not installed (pip install lightgbm) - skipping it")
            continue
        out[name] = fn
    return out


def tune(factories, X, y, groups, cfg, R):
    params = {}
    cv = group_cv_splits(y, groups, 3, SEED)
    for name in ["XGBoost", "RandomForest", "LightGBM"]:
        if name not in factories:
            continue
        t0 = time.time()
        search = RandomizedSearchCV(factories[name](), SEARCH_SPACE[name], n_iter=cfg["n_iter"], scoring="f1_macro",
                                    cv=cv, random_state=SEED, n_jobs=1, refit=False)
        search.fit(X, y)
        best = dict(search.best_params_)
        if name == "RandomForest":
            best = {k.replace("rf__", ""): v for k, v in best.items()}
        params[name] = best
        R(f"  tuned {name} in {(time.time() - t0) / 60:.1f} min: {best} (tuning-split macro-F1 {search.best_score_:.4f})")
    return params


def load_params(path, R):
    if os.path.exists(path):
        with open(path) as f:
            R(f"  using tuned hyperparameters from {path}")
            return json.load(f)
    R("  tuned hyperparameters not found (run the *_main stage first); using DEFAULT_PARAMS")
    return DEFAULT_PARAMS


def run_cv(factories, X, y, folds, k, collapse=None, shap_rows=0, R=print):
    names = list(factories)
    oof = {n: np.full(len(y), -1) for n in names}
    proba, rows, rankings = None, [], []
    for i in range(k):
        tr, te = np.where(folds != i)[0], np.where(folds == i)[0]
        ref_f1 = None
        for n in names:
            m = factories[n]()
            t0 = time.time()
            m.fit(X.iloc[tr], y[tr])
            ft = time.time() - t0
            p = np.asarray(m.predict(X.iloc[te])).astype(int).ravel()
            note = ""
            f1_now = f1_score(y[te], p, average="macro", zero_division=0)
            if n == "XGBoost":
                ref_f1 = f1_now
            elif n == "LightGBM" and ref_f1 is not None and f1_now < 0.5 * ref_f1:
                # LightGBM multiclass can diverge (leaf values explode on near-pure leaves). Refit once with a
                # stabilised configuration and record the event instead of silently reporting a collapsed fold.
                R(f"    [warn] LightGBM diverged on fold {i + 1} (macro-F1 {f1_now:.3f} vs XGBoost {ref_f1:.3f}); "
                  f"refitting with reg_lambda=1.0, min_child_samples=40, new seed")
                m = factories[n]()
                m.set_params(reg_lambda=1.0, min_child_samples=40, random_state=SEED + 1)
                t0 = time.time()
                m.fit(X.iloc[tr], y[tr])
                ft = time.time() - t0
                p = np.asarray(m.predict(X.iloc[te])).astype(int).ravel()
                note = (f"diverged on first attempt (macro-F1 {f1_now:.3f}); refit with reg_lambda=1.0, min_child_samples=40")
            oof[n][te] = p
            r = {"model": n, "fold": i + 1, "fit_s": round(ft, 2), "note": note, **metric_row(y[te], p)}
            if collapse is not None:
                r.update({f"merged_{a}": b for a, b in metric_row(collapse[y[te]], collapse[p]).items()})
            rows.append(r)
            if n == "XGBoost":
                pr = m.predict_proba(X.iloc[te])
                if proba is None:
                    proba = np.zeros((len(y), pr.shape[1]))
                proba[te] = pr
                if shap_rows:
                    rng = np.random.default_rng(SEED + i)
                    sub = rng.choice(te, size=min(shap_rows, len(te)), replace=False)
                    sv = shap_3d(m, X.iloc[sub])
                    rankings.append(pd.Series(np.abs(sv).sum(axis=2).mean(axis=0), index=X.columns))
            R(f"    fold {i + 1}/{k}  {n:18s} acc {r['accuracy'] * 100:6.2f}  macro-F1 {r['macro_f1'] * 100:6.2f}  ({ft:.0f}s)")
    return pd.DataFrame(rows), oof, proba, rankings


def stability(rankings):
    S, J = [], []
    for a in range(len(rankings)):
        for b in range(a + 1, len(rankings)):
            ra, rb = rankings[a], rankings[b].reindex(rankings[a].index)
            S.append(stats.spearmanr(ra.values, rb.values).correlation)
            ta, tb = set(ra.nlargest(10).index), set(rb.nlargest(10).index)
            J.append(len(ta & tb) / len(ta | tb))
    return dict(spearman_mean=float(np.mean(S)), spearman_min=float(np.min(S)),
                top10_jaccard_mean=float(np.mean(J)), top10_jaccard_min=float(np.min(J)))


def significance_table(cv, oof, y, k):
    rows = []
    base = cv[cv.model == "XGBoost"].sort_values("fold")
    for other in oof:
        if other == "XGBoost":
            continue
        o = cv[cv.model == other].sort_values("fold")
        b, c, chi, p = mcnemar(y, oof["XGBoost"], oof[other])
        da = base["accuracy"].values - o["accuracy"].values
        df = base["macro_f1"].values - o["macro_f1"].values
        _, pa = nadeau_bengio(da, k)
        _, pf = nadeau_bengio(df, k)
        rows.append(dict(comparison=f"XGBoost vs {other}", xgb_only_correct=b, other_only_correct=c,
                         mcnemar_chi2=round(chi, 2), mcnemar_p=f"{p:.2e}",
                         accuracy_diff_pts=round(da.mean() * 100, 3), accuracy_nb_p=f"{pa:.3g}",
                         macro_f1_diff_pts=round(df.mean() * 100, 3), macro_f1_nb_p=f"{pf:.3g}"))
    return pd.DataFrame(rows)


def make_collapse(names):
    merged = ["Volumetric" if n in ("DDoS", "DoS") else n for n in names]
    merged_names = sorted(set(merged))
    return np.array([merged_names.index(m) for m in merged]), merged_names


def prevalence_matched(y, p, names, counts, reps, seed=SEED):
    """MEASURED accuracy on held-out rows resampled to the corpus class proportions."""
    share = np.array([counts.get(n, 0) for n in names], float)
    share = share / share.sum()
    avail = np.bincount(y, minlength=len(names)).astype(float)
    pos = share > 0
    T = float(np.min(avail[pos] / share[pos]))
    n_c = np.floor(T * share).astype(int)
    idx_by_c = [np.where(y == c)[0] for c in range(len(names))]
    rng = np.random.default_rng(seed)
    accs, f1s = [], []
    for _ in range(reps):
        idx = np.concatenate([rng.choice(idx_by_c[c], n_c[c], replace=False) for c in range(len(names)) if n_c[c] > 0])
        accs.append(accuracy_score(y[idx], p[idx]))
        f1s.append(f1_score(y[idx], p[idx], labels=np.unique(y[idx]), average="macro", zero_division=0))
    recall = np.array([np.mean(p[idx_by_c[c]] == c) if len(idx_by_c[c]) else 0.0 for c in range(len(names))])
    return dict(test_rows=int(n_c.sum()), rows_per_class=dict(zip(names, n_c.tolist())),
                accuracy_mean=float(np.mean(accs)), accuracy_lo=float(np.percentile(accs, 2.5)),
                accuracy_hi=float(np.percentile(accs, 97.5)), macro_f1_mean=float(np.mean(f1s)),
                estimate_from_recall=float((share * recall).sum()))


def load_corpus_counts(out_root, R):
    path = os.path.join(out_root, "corpus", "family_counts.csv")
    if os.path.exists(path):
        df = pd.read_csv(path)
        R("  corpus class counts: computed from your own files (corpus stage)")
        return dict(zip(df["family"], df["rows"]))
    R("  corpus class counts: corpus stage not run yet -> using published counts (Tolay 2026) as a fallback")
    return dict(PUBLISHED_FAMILY_COUNTS)


def map_alerts(Xs, pred, true, names, sv, attack_map, dataset, benign):
    rows = []
    for i in range(len(Xs)):
        cls = names[pred[i]]
        if cls in benign or cls not in attack_map:
            continue
        phi = sv[i, :, pred[i]]
        top = np.argsort(-np.abs(phi))[:3]
        group = feature_group(Xs.columns[top[0]])
        m = attack_map[cls]
        acts = ACTIONS[m["kind"]]
        ev = [f"{Xs.columns[j]}={Xs.iloc[i, j]:.4g} (SHAP {phi[j]:+.3f})" for j in top]
        rows.append(dict(dataset=dataset, alert_id=f"{dataset}-{i:05d}", predicted_class=cls,
                         true_class=names[true[i]], evidence_1=ev[0], evidence_2=ev[1], evidence_3=ev[2],
                         evidence_group=group, attack_technique=m["technique"], cwe=m["cwe"], attack_mitigations=MITIGATIONS.get(m["kind"], ""),
                         recommended_action=acts.get(group, acts["default"])))
    return pd.DataFrame(rows)


def write_rating_sheet(alerts, per_class, folder, dataset):
    parts = []
    for cls, g in alerts.groupby("predicted_class"):
        parts.append(g.sample(n=min(per_class, len(g)), random_state=SEED))
    sheet = pd.concat(parts, ignore_index=True) if parts else alerts.head(0)
    sheet = sheet.drop(columns=["true_class"])  # raters judge the mapping from the alert evidence only
    sheet["mapping_correct_Y_N"] = ""
    sheet["action_useful_1to5"] = ""
    sheet["comment"] = ""
    path = os.path.join(folder, f"rating_sheet_{dataset}.csv")
    sheet.to_csv(path, index=False)
    with open(os.path.join(folder, "RATER_INSTRUCTIONS.txt"), "w", encoding="utf-8") as f:
        f.write("Rate each alert independently; do not discuss ratings with other raters.\n"
                "mapping_correct_Y_N: Y if the ATT&CK technique (and CWE, where given) fits the alert's predicted class "
                "and evidence; N otherwise.\n"
                "action_useful_1to5: 1 = useless or harmful, 3 = reasonable but generic, 5 = specific and directly actionable.\n"
                "Save your copy as <yourname>_<dataset>.csv (e.g. rater1_cic.csv) and return it unchanged except for "
                "the three rating columns.\n")
    return sheet


def deletion_curve(model, Xt, yt, order, kmax=5, reps=5, seed=SEED):
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(kmax + 1):
        Xm = Xt.copy()
        if k:
            Xm[order[:k]] = np.nan
        top = accuracy_score(yt, model.predict(Xm))
        rand = []
        for _ in range(reps):
            Xr = Xt.copy()
            if k:
                Xr[list(rng.choice(Xt.columns, size=k, replace=False))] = np.nan
            rand.append(accuracy_score(yt, model.predict(Xr)))
        rows.append(dict(features_masked=k, removed=", ".join(order[:k]), accuracy_top_shap_masked=round(top * 100, 2),
                         accuracy_random_masked=round(float(np.mean(rand)) * 100, 2)))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------- data ---------
def load_cic_pool(cic_dir, cfg, R):
    require(cic_dir, "CICIoT2023 folder", "cic_dir")
    folders = sorted(d for d in glob.glob(os.path.join(cic_dir, "*")) if os.path.isdir(d))
    if not folders:
        raise SystemExit(f"No attack-technique folders found under {cic_dir}")
    frames, manifest = [], []
    for folder in folders:
        tech = os.path.basename(folder)
        fam = family_of(tech)
        if fam is None:
            R(f"  [skip] {tech}: no family rule")
            continue
        files = sorted(glob.glob(os.path.join(folder, "*.csv")))
        n = cfg["files_per_tech"] + (2 if fam == "Benign" else 0)
        for f in files[:n]:
            d = pd.read_csv(f, nrows=cfg["rows_per_file"], low_memory=False)
            d.columns = d.columns.str.strip()
            d["__technique"], d["__family"], d["__file"] = tech, fam, os.path.basename(f)
            frames.append(d)
            manifest.append(dict(technique=tech, family=fam, file=os.path.basename(f), rows_read=len(d)))
    return pd.concat(frames, ignore_index=True), pd.DataFrame(manifest)


def cache_path(args, cfg, name, keys, source):
    import hashlib
    sig = json.dumps({k: cfg[k] for k in keys} | {"source": os.path.abspath(source)}, sort_keys=True)
    return os.path.join(args.out, f"cache_{name}_{hashlib.md5(sig.encode()).hexdigest()[:8]}.pkl")


def prepare_cic(args, cfg, R, level):
    cache = cache_path(args, cfg, f"cic_{level}", ["files_per_tech", "rows_per_file", "fam_cap", "tech_cap_34", "folds"], args.cic_dir)
    if os.path.exists(cache) and not args.no_cache:
        R(f"  loading cached {level}-level data ({cache})")
        return pd.read_pickle(cache)
    pool, manifest = load_cic_pool(args.cic_dir, cfg, R)
    label_col = "__family" if level == "family" else "__technique"
    X, info = to_feature_matrix(pool.drop(columns=[c for c in pool.columns if c.startswith("__")]))
    le = LabelEncoder()
    y = le.fit_transform(pool[label_col].astype(str))
    names = list(le.classes_)
    technique = pool["__technique"].values
    keep, key, counts, f2 = dedup(X, y, names)
    conflicts = {}
    if level == "family":
        conflicts["DDoS_vs_DoS"] = pair_conflict(f2, names, "DDoS", "DoS")
    X, y, key, technique = X[keep].reset_index(drop=True), y[keep], key[keep], technique[keep]
    cap = cfg["fam_cap"] if level == "family" else cfg["tech_cap_34"]
    rng = np.random.default_rng(SEED)
    sel = []
    for c in range(len(names)):
        idx = np.where(y == c)[0]
        sel.append(rng.choice(idx, cap, replace=False) if len(idx) > cap else idx)
    sel = np.sort(np.concatenate(sel))
    X, y, key, technique = X.iloc[sel].reset_index(drop=True), y[sel], key[sel], technique[sel]
    minimum = 2 * cfg["folds"] + 2
    present = [c for c in range(len(names)) if np.sum(y == c) >= minimum]
    if len(present) < len(names):
        dropped = [names[c] for c in range(len(names)) if c not in present]
        R(f"  [warn] classes with < {minimum} rows dropped: {dropped}")
        mask, y, names_new = reencode(y, names, present)
        X, key, technique = X[mask].reset_index(drop=True), key[mask], technique[mask]
        counts = counts[counts["class"].isin(names_new)].reset_index(drop=True)
        names = names_new
    counts["rows_used_after_cap"] = [int(np.sum(y == names.index(n))) for n in counts["class"]]
    data = dict(X=X, y=y, names=names, groups=key, technique=technique, counts=counts, manifest=manifest,
                info=info, conflicts=conflicts)
    pd.to_pickle(data, cache)
    return data


def prepare_ton(args, cfg, R):
    cache = cache_path(args, cfg, "ton", ["ton_cap", "folds"], args.ton_file)
    if os.path.exists(cache) and not args.no_cache:
        R(f"  loading cached ToN_IoT data ({cache})")
        return pd.read_pickle(cache)
    require(args.ton_file, "ToN_IoT file", "ton_file")
    df = pd.read_csv(args.ton_file, low_memory=False)
    df.columns = df.columns.str.strip()
    if "type" not in df.columns:
        raise SystemExit("ToN_IoT file has no 'type' column")
    labels = df["type"].astype(str).str.strip()
    drop = [c for c in ["src_ip", "dst_ip", "src_port", "dst_port", "ts", "label", "type"] if c in df.columns]
    X, info = to_feature_matrix(df.drop(columns=drop))
    le = LabelEncoder()
    y = le.fit_transform(labels)
    names = list(le.classes_)
    keep, key, counts, _ = dedup(X, y, names)
    X, y, key = X[keep].reset_index(drop=True), y[keep], key[keep]
    rng = np.random.default_rng(SEED)
    sel = []
    for c in range(len(names)):
        idx = np.where(y == c)[0]
        sel.append(rng.choice(idx, cfg["ton_cap"], replace=False) if len(idx) > cfg["ton_cap"] else idx)
    sel = np.sort(np.concatenate(sel))
    X, y, key = X.iloc[sel].reset_index(drop=True), y[sel], key[sel]
    minimum = 2 * cfg["folds"] + 2
    present = [c for c in range(len(names)) if np.sum(y == c) >= minimum]
    if len(present) < len(names):
        R(f"  [warn] classes with < {minimum} rows dropped: {[names[c] for c in range(len(names)) if c not in present]}")
        mask, y, names_new = reencode(y, names, present)
        X, key = X[mask].reset_index(drop=True), key[mask]
        counts = counts[counts["class"].isin(names_new)].reset_index(drop=True)
        names = names_new
    counts["rows_used_after_cap"] = [int(np.sum(y == names.index(n))) for n in counts["class"]]
    data = dict(X=X, y=y, names=names, groups=key, counts=counts, info=info)
    pd.to_pickle(data, cache)
    return data


def split_eval(d, cfg):
    """Disjoint tuning split (one grouped fifth) and the evaluation set with its grouped CV folds."""
    y, groups = d["y"], d["groups"]
    f5 = group_folds(y, groups, 5, SEED)
    tune_idx, eval_idx = np.where(f5 == 0)[0], np.where(f5 != 0)[0]
    tune_idx = stratified_cap(tune_idx, y, cfg["tune_cap"])
    Xe, ye, ge = d["X"].iloc[eval_idx].reset_index(drop=True), y[eval_idx], groups[eval_idx]
    folds = group_folds(ye, ge, cfg["folds"], SEED + 1)
    return tune_idx, Xe, ye, ge, folds


# ------------------------------------------------------------------------------- stages -------
def stage_corpus(args, cfg):
    R = Report(os.path.join(args.out, "corpus"))
    R("Corpus class counts computed from your own CICIoT2023 files (rows = data lines per CSV)")

    def count_rows(path):
        n, last = 0, b""
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""):
                n += chunk.count(b"\n")
                last = chunk[-1:]
        return n - 1 + (1 if last and last != b"\n" else 0)

    require(args.cic_dir, "CICIoT2023 folder", "cic_dir")
    rows = []
    for folder in sorted(d for d in glob.glob(os.path.join(args.cic_dir, "*")) if os.path.isdir(d)):
        tech, fam = os.path.basename(folder), family_of(os.path.basename(folder))
        files = sorted(glob.glob(os.path.join(folder, "*.csv")))
        rows.append(dict(technique=tech, family=fam, files=len(files), rows=int(sum(count_rows(f) for f in files))))
        R(f"  {tech:28s} {rows[-1]['rows']:>12,d} rows in {len(files)} files")
    tech = pd.DataFrame(rows)
    fam = tech.dropna(subset=["family"]).groupby("family", as_index=False)["rows"].sum()
    fam["share_pct"] = (100 * fam["rows"] / fam["rows"].sum()).round(3)
    fam["published_tolay"] = fam["family"].map(PUBLISHED_FAMILY_COUNTS)
    R.table(tech, "technique_counts", "Per-technique counts:")
    R.table(fam, "family_counts", "Per-family counts (used by cic_main for prevalence matching):")
    R(f"\nTotal rows: {fam['rows'].sum():,d} (published total: {sum(PUBLISHED_FAMILY_COUNTS.values()):,d})")


def stage_cic_main(args, cfg):
    R = Report(os.path.join(args.out, "cic_main"))
    R("CICIoT2023 main study: 8-class labels; DDoS+DoS-merged (7-class) metrics from the same predictions", hardware_note(args.jobs))
    d = prepare_cic(args, cfg, R, "family")
    names = d["names"]
    R.table(d["counts"], "class_counts", "Per-class rows: before/after exact-duplicate removal, cross-label conflicts, after capping:")
    c = d["conflicts"].get("DDoS_vs_DoS")
    if c:
        R(f"\nDDoS/DoS feature-vector conflict: {c['shared_vectors']:,d} identical vectors carry BOTH labels "
          f"({c['share_of_a'] * 100:.2f}% of unique DDoS vectors, {c['share_of_b'] * 100:.2f}% of unique DoS vectors).")
    R(f"Features: {d['X'].shape[1]} (one-hot: {d['info']['onehot']}; dropped identifier-like: {d['info']['dropped_identifier_like']}; "
      f"dropped constant: {d['info']['dropped_constant']})")
    tune_idx, Xe, ye, ge, folds = split_eval(d, cfg)
    R(f"\nDisjoint tuning split: {len(tune_idx):,d} rows; evaluation set: {len(ye):,d} rows in {cfg['folds']} grouped folds")
    params = tune(model_factories(len(names), {}, args.jobs, args.models), d["X"].iloc[tune_idx], d["y"][tune_idx],
                  d["groups"][tune_idx], cfg, R)
    with open(os.path.join(args.out, "tuned_params_cic.json"), "w") as f:
        json.dump(params, f, indent=2)
    collapse, names7 = make_collapse(names)
    cv, oof, proba, rankings = run_cv(model_factories(len(names), params, args.jobs, args.models), Xe, ye, folds,
                                      cfg["folds"], collapse, cfg["shap_fold_rows"], R)
    cv.to_csv(os.path.join(R.folder, "cv_per_fold.csv"), index=False)
    R.table(summarize(cv), "summary_8class", "8-class results (mean ± std over grouped folds; %, MCC raw):")
    R.table(summarize(cv, "merged_"), "summary_7class_merged", "DDoS+DoS-merged (7-class) results, same predictions:")
    R.table(significance_table(cv, oof, ye, cfg["folds"]), "significance",
            "Significance (McNemar on out-of-fold predictions; Nadeau-Bengio corrected t-test on folds):")
    if "XGBoost" in oof:
        p = oof["XGBoost"]
        R("\nXGBoost per-class report (out-of-fold, 8-class):",
          classification_report(ye, p, target_names=names, digits=3, zero_division=0))
        R("XGBoost per-class report (out-of-fold, DDoS+DoS merged):",
          classification_report(collapse[ye], collapse[p], target_names=names7, digits=3, zero_division=0))
        plot_cm(ye, p, names, "CICIoT2023 8-class (XGBoost, out-of-fold)", os.path.join(R.folder, "cm_8class.png"))
        plot_cm(collapse[ye], collapse[p], names7, "CICIoT2023 7-class merged (XGBoost, out-of-fold)",
                os.path.join(R.folder, "cm_7class.png"))
        acc = lambda a, b: accuracy_score(a, b)
        mf1 = lambda a, b: f1_score(a, b, average="macro", zero_division=0)
        ci = [("accuracy 8-class", boot_ci(ye, p, acc, cfg["boot"])),
              ("macro-F1 8-class", boot_ci(ye, p, mf1, cfg["boot"])),
              ("accuracy 7-class", boot_ci(collapse[ye], collapse[p], acc, cfg["boot"]))]
        for cls in ("DDoS", "DoS"):
            if cls in names:
                rows = np.where(ye == names.index(cls))[0]
                ci.append((f"{cls} recall", boot_ci(ye[rows], p[rows], acc, cfg["boot"])))
        R("\nXGBoost bootstrap 95% confidence intervals:")
        for n, (lo, hi) in ci:
            R(f"  {n:20s} [{lo * 100:.2f}, {hi * 100:.2f}]")
        counts8 = load_corpus_counts(args.out, R)
        counts7 = {("Volumetric" if k in ("DDoS", "DoS") else k): 0 for k in counts8}
        for k, v in counts8.items():
            counts7["Volumetric" if k in ("DDoS", "DoS") else k] += v
        pm = []
        for label, yy, pp, nn, cc in [("8-class", ye, p, names, counts8), ("7-class merged", collapse[ye], collapse[p], names7, counts7)]:
            r = prevalence_matched(yy, pp, nn, cc, cfg["prev_reps"])
            pm.append(dict(task=label, measured_accuracy=f"{r['accuracy_mean'] * 100:.2f} [{r['accuracy_lo'] * 100:.2f}, {r['accuracy_hi'] * 100:.2f}]",
                           measured_macro_f1=round(r["macro_f1_mean"] * 100, 2), test_rows=r["test_rows"],
                           estimate_from_recall=round(r["estimate_from_recall"] * 100, 2),
                           rows_per_class=json.dumps(r["rows_per_class"])))
        R.table(pd.DataFrame(pm), "prevalence_matched",
                "Accuracy at natural corpus class proportions (MEASURED on held-out rows resampled to corpus shares):")
        if "Benign" in names:
            bm = binary_metrics(ye, proba, names.index("Benign"))
            R("\nBinary detection (benign vs any attack) from XGBoost out-of-fold probabilities:",
              "  " + ", ".join(f"{k}={v:.4f}" for k, v in bm.items()))
        if rankings:
            st = stability(rankings)
            R("\nSHAP ranking stability across folds (path-dependent TreeSHAP; importance = mean over rows of the "
              "sum over classes of |phi|):", "  " + ", ".join(f"{k}={v:.3f}" for k, v in st.items()))
    pd.to_pickle(dict(oof=oof, proba=proba, folds=folds, names=names), os.path.join(R.folder, "oof.pkl"))


def stage_cic_diag(args, cfg):
    R = Report(os.path.join(args.out, "cic_diag"))
    R("CICIoT2023 diagnostics: single-feature audit, Number ablation, timing-feature ablation (8- and 34-class)")
    params = load_params(os.path.join(args.out, "tuned_params_cic.json"), R)
    d = prepare_cic(args, cfg, R, "family")
    names = d["names"]
    _, Xe, ye, ge, folds = split_eval(d, cfg)
    collapse, _ = make_collapse(names)
    # 1) single-feature audit
    sub = stratified_cap(np.arange(len(ye)), ye, cfg["audit_cap"])
    tr, te = sub[folds[sub] != 0], sub[folds[sub] == 0]
    rows = []
    for col in Xe.columns:
        m = DecisionTreeClassifier(max_depth=8, random_state=SEED)
        m.fit(Xe.iloc[tr][[col]].fillna(-1e12), ye[tr])
        p = m.predict(Xe.iloc[te][[col]].fillna(-1e12))
        rows.append(dict(feature=col, accuracy=round(accuracy_score(ye[te], p) * 100, 2),
                         macro_f1=round(f1_score(ye[te], p, average="macro", zero_division=0) * 100, 2)))
    audit = pd.DataFrame(rows).sort_values("accuracy", ascending=False)
    R.table(audit, "single_feature_audit", "Single-feature audit (depth-8 tree on ONE feature; a near-full-model score flags an artefact):")
    # 2) ablations on the first three grouped folds
    factories = model_factories(len(names), params, args.jobs, ["xgb"])
    variants = [("all features", []), ("without Number", [c for c in Xe.columns if c == "Number"]),
                ("without timing features", [c for c in Xe.columns if c in TIMING_FEATURES])]
    rows = []
    for label, drop in variants:
        X_v = Xe.drop(columns=drop)
        for i in range(min(3, cfg["folds"])):
            tr_i, te_i = np.where(folds != i)[0], np.where(folds == i)[0]
            m = factories["XGBoost"]()
            m.fit(X_v.iloc[tr_i], ye[tr_i])
            p = np.asarray(m.predict(X_v.iloc[te_i])).astype(int)
            r = dict(variant=label, dropped=", ".join(drop) or "-", fold=i + 1, **metric_row(ye[te_i], p),
                     merged_accuracy=accuracy_score(collapse[ye[te_i]], collapse[p]))
            for cls in ("DDoS", "DoS"):
                if cls in names:
                    rows_c = te_i[ye[te_i] == names.index(cls)]
                    r[f"{cls}_recall"] = float(np.mean(m.predict(X_v.iloc[rows_c]) == names.index(cls))) if len(rows_c) else np.nan
            rows.append(r)
            R(f"    {label:24s} fold {i + 1}: acc {r['accuracy'] * 100:.2f}  macro-F1 {r['macro_f1'] * 100:.2f}")
    ab = pd.DataFrame(rows)
    ab.to_csv(os.path.join(R.folder, "ablation_per_fold.csv"), index=False)
    agg_cols = ["accuracy", "macro_f1", "merged_accuracy"] + [c for c in ("DDoS_recall", "DoS_recall") if c in ab]
    agg = ab.groupby(["variant", "dropped"], sort=False)[agg_cols].mean().reset_index()
    for c in agg_cols:
        agg[c] = (agg[c] * 100).round(2)
    R.table(agg, "ablation_8class", "8-class XGBoost ablations (mean over the same 3 grouped folds, %):")
    # 3) 34-class with and without timing features (single grouped hold-out)
    d34 = prepare_cic(args, cfg, R, "technique")
    names34 = d34["names"]
    _, X34, y34, g34, f34 = split_eval(d34, cfg)
    tr, te = np.where(f34 != 0)[0], np.where(f34 == 0)[0]
    p34 = dict(params.get("XGBoost", {}))
    p34["n_estimators"] = min(int(p34.get("n_estimators", 200)), 200)
    rows = []
    for label, drop in [("all features", []), ("without timing features", [c for c in X34.columns if c in TIMING_FEATURES])]:
        m = model_factories(len(names34), {"XGBoost": p34}, args.jobs, ["xgb"])["XGBoost"]()
        Xv = X34.drop(columns=drop)
        t0 = time.time()
        m.fit(Xv.iloc[tr], y34[tr])
        p = np.asarray(m.predict(Xv.iloc[te])).astype(int)
        lo, hi = boot_ci(y34[te], p, lambda a, b: accuracy_score(a, b), cfg["boot"])
        fam_true = np.array([family_of(names34[v]) for v in y34[te]])
        fam_pred = np.array([family_of(names34[v]) for v in p])
        r = dict(variant=label, dropped=", ".join(drop) or "-", accuracy=round(accuracy_score(y34[te], p) * 100, 2),
                 accuracy_ci=f"[{lo * 100:.2f}, {hi * 100:.2f}]",
                 macro_f1=round(f1_score(y34[te], p, average="macro", zero_division=0) * 100, 2),
                 family_level_accuracy=round(np.mean(fam_true == fam_pred) * 100, 2))
        for t in ("DDoS-SYN_Flood", "DoS-SYN_Flood"):
            if t in names34:
                rows_t = y34[te] == names34.index(t)
                r[f"{t}_recall"] = round(float(np.mean(p[rows_t] == names34.index(t))) * 100, 2) if rows_t.any() else np.nan
        rows.append(r)
        R(f"    34-class {label}: acc {r['accuracy']}% ({time.time() - t0:.0f}s)")
    R.table(pd.DataFrame(rows), "ablation_34class", f"34-class XGBoost ({len(names34)} classes), grouped hold-out, with vs without timing features:")


def xai_common(args, cfg, R, d, params, attack_map, dataset, benign, per_class):
    names = d["names"]
    _, Xe, ye, _, folds = split_eval(d, cfg)
    tr, te = np.where(folds != 0)[0], np.where(folds == 0)[0]
    facs = model_factories(len(names), params, args.jobs, ["xgb", "rf", "lr"])
    xgb = facs["XGBoost"]()
    xgb.fit(Xe.iloc[tr], ye[tr])
    rng = np.random.default_rng(SEED)
    ex = rng.choice(te, size=min(cfg["shap_rows"], len(te)), replace=False)
    Xs = Xe.iloc[ex]
    pred = np.asarray(xgb.predict(Xs)).astype(int)
    t0 = time.time()
    sv = shap_3d(xgb, Xs)
    R(f"TreeSHAP variant: path-dependent (TreeExplainer default without background data); {len(ex)} rows explained "
      f"in {time.time() - t0:.1f}s. Global importance = mean over rows of the sum over classes of |phi|.")
    glob_imp = pd.Series(np.abs(sv).sum(axis=2).mean(axis=0), index=Xe.columns).sort_values(ascending=False)
    gain_score = xgb.get_booster().get_score(importance_type="gain")
    gain = pd.Series({c: float(gain_score.get(c, 0.0)) for c in Xe.columns})
    rho = stats.spearmanr(gain.values, glob_imp.reindex(Xe.columns).values).correlation
    top5_gain, top5_shap = set(gain.nlargest(5).index), set(glob_imp.nlargest(5).index)
    R(f"Gain vs SHAP ranking: Spearman rho = {rho:.3f}; top-5 overlap {len(top5_gain & top5_shap)}/5; "
      f"top gain feature = {gain.idxmax()}; top SHAP feature = {glob_imp.index[0]}")
    gi = glob_imp.head(15)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(gi.index[::-1], gi.values[::-1], color="#1f4e79")
    ax.set_xlabel("Mean |SHAP| summed over classes")
    ax.set_title(f"Global TreeSHAP importance - {dataset}")
    fig.tight_layout()
    fig.savefig(os.path.join(R.folder, f"shap_global_{dataset}.png"), dpi=300)
    plt.close(fig)
    for c, n in enumerate(names):
        plt.figure()
        shap.summary_plot(sv[:, :, c], Xs, max_display=10, show=False)
        plt.title(f"{dataset}: SHAP for class '{n}'")
        plt.tight_layout()
        plt.savefig(os.path.join(R.folder, f"shap_beeswarm_{dataset}_{re.sub(r'[^0-9A-Za-z]+', '_', n)}.png"), dpi=200)
        plt.close("all")
    R.table(glob_imp.head(15).rename("mean_abs_shap").reset_index().rename(columns={"index": "feature"}),
            f"shap_global_{dataset}", "Top-15 global TreeSHAP features:")
    dl = stratified_cap(te, ye, cfg["deletion_rows"])
    curve = deletion_curve(xgb, Xe.iloc[dl], ye[dl], list(glob_imp.index))
    R.table(curve, f"deletion_curve_{dataset}",
            "Faithfulness: accuracy when the top-k SHAP features are masked as missing vs k random features:")
    alerts = map_alerts(Xs, pred, ye[ex], names, sv, attack_map, dataset, benign)
    alerts.to_csv(os.path.join(R.folder, f"alerts_mapped_{dataset}.csv"), index=False)
    sheet = write_rating_sheet(alerts, per_class, R.folder, dataset)
    R(f"\nPer-instance mapping: {len(alerts)} alerts mapped (predicted class -> ATT&CK technique/CWE; action chosen by "
      f"each alert's top local SHAP feature). Rating sheet with {len(sheet)} alerts: rating_sheet_{dataset}.csv")
    R.table(pd.DataFrame([dict(predicted_class=k, **v) for k, v in attack_map.items()]), f"mapping_table_{dataset}",
            "Mapping taxonomy used:")
    lat = []
    lat_rows = Xe.iloc[stratified_cap(te, ye, cfg["latency_rows"])]
    for n, f in facs.items():
        m = xgb if n == "XGBoost" else f().fit(Xe.iloc[tr], ye[tr])
        lat.append(dict(model=n, **latency(m, lat_rows)))
    R(hardware_note(args.jobs))
    R.table(pd.DataFrame(lat), f"latency_{dataset}", "Inference latency (single-row) and batched throughput:")


def stage_cic_xai(args, cfg):
    R = Report(os.path.join(args.out, "cic_xai"))
    R("CICIoT2023 explainability and per-instance remediation mapping (8-class XGBoost)")
    params = load_params(os.path.join(args.out, "tuned_params_cic.json"), R)
    d = prepare_cic(args, cfg, R, "family")
    xai_common(args, cfg, R, d, params, CIC_ATTACK_MAP, "cic", {"Benign"}, cfg["alerts_per_class_cic"])


def run_study(args, cfg, R, d, tag, benign):
    names = d["names"]
    R.table(d["counts"], "class_counts", "Per-class rows: before/after exact-duplicate removal, cross-label conflicts, after capping:")
    R(f"Features: {d['X'].shape[1]} (one-hot: {d['info']['onehot']}; dropped identifier-like: {d['info']['dropped_identifier_like']}; "
      f"dropped constant: {d['info']['dropped_constant']})")
    tune_idx, Xe, ye, ge, folds = split_eval(d, cfg)
    R(f"\nDisjoint tuning split: {len(tune_idx):,d} rows; evaluation set: {len(ye):,d} rows in {cfg['folds']} grouped folds")
    params = tune(model_factories(len(names), {}, args.jobs, args.models), d["X"].iloc[tune_idx], d["y"][tune_idx],
                  d["groups"][tune_idx], cfg, R)
    with open(os.path.join(args.out, f"tuned_params_{tag}.json"), "w") as f:
        json.dump(params, f, indent=2)
    cv, oof, proba, rankings = run_cv(model_factories(len(names), params, args.jobs, args.models), Xe, ye, folds,
                                      cfg["folds"], None, cfg["shap_fold_rows"], R)
    cv.to_csv(os.path.join(R.folder, "cv_per_fold.csv"), index=False)
    R.table(summarize(cv), "summary", f"{len(names)}-class results (mean ± std over grouped folds):")
    R.table(significance_table(cv, oof, ye, cfg["folds"]), "significance",
            "Significance (McNemar on out-of-fold predictions; Nadeau-Bengio corrected t-test on folds):")
    if "XGBoost" in oof:
        p = oof["XGBoost"]
        R("\nXGBoost per-class report (out-of-fold):", classification_report(ye, p, target_names=names, digits=3, zero_division=0))
        plot_cm(ye, p, names, f"{tag} (XGBoost, out-of-fold)", os.path.join(R.folder, f"cm_{tag}.png"))
        lo, hi = boot_ci(ye, p, lambda a, b: accuracy_score(a, b), cfg["boot"])
        R(f"XGBoost accuracy 95% CI: [{lo * 100:.2f}, {hi * 100:.2f}]")
        if benign and benign in names:
            bm = binary_metrics(ye, proba, names.index(benign))
            R(f"Binary detection ({benign} vs any attack): " + ", ".join(f"{k}={v:.4f}" for k, v in bm.items()))
        if rankings:
            st = stability(rankings)
            R("SHAP ranking stability across folds: " + ", ".join(f"{k}={v:.3f}" for k, v in st.items()))
    pd.to_pickle(dict(oof=oof, proba=proba, folds=folds, names=names), os.path.join(R.folder, "oof.pkl"))


def stage_ton_main(args, cfg):
    R = Report(os.path.join(args.out, "ton_main"))
    R("ToN_IoT main study: stratified random sample over all classes, deduplicated, grouped folds", hardware_note(args.jobs))
    d = prepare_ton(args, cfg, R)
    run_study(args, cfg, R, d, "ton", "normal")


def stage_ton_xai(args, cfg):
    R = Report(os.path.join(args.out, "ton_xai"))
    R("ToN_IoT explainability and per-instance remediation mapping")
    params = load_params(os.path.join(args.out, "tuned_params_ton.json"), R)
    d = prepare_ton(args, cfg, R)
    xai_common(args, cfg, R, d, params, TON_ATTACK_MAP, "ton", {"normal"}, cfg["alerts_per_class_ton"])


def stage_neto(args, cfg):
    R = Report(os.path.join(args.out, "neto"))
    R("Reproduction of Neto et al. (Random Forest) on the official merged CICIoT2023 CSVs")
    if not args.merged_dir or not os.path.isdir(args.merged_dir):
        R("Merged CSV folder not given or not found. Download the official labelled CSVs from "
          "https://www.unb.ca/cic/datasets/iotdataset-2023.html, then rerun with --merged-dir <folder>.")
        return
    files = sorted(glob.glob(os.path.join(args.merged_dir, "*.csv")))[:cfg["merged_files"]]
    df = pd.concat([pd.read_csv(f, low_memory=False) for f in files], ignore_index=True)
    df.columns = df.columns.str.strip()
    label_col = next((c for c in df.columns if c.lower() == "label"), None)
    if label_col is None:
        R("No 'label' column found in these CSVs.")
        return
    tech = df[label_col].astype(str)
    fam = tech.map(family_of)
    df, tech, fam = df[fam.notna()].reset_index(drop=True), tech[fam.notna()].reset_index(drop=True), fam[fam.notna()].reset_index(drop=True)
    X, _ = to_feature_matrix(df.drop(columns=[label_col]))
    R(f"Loaded {len(df):,d} rows from {len(files)} files; {X.shape[1]} features")
    rf = lambda: Pipeline([("imp", SimpleImputer(strategy="median")),
                           ("rf", RandomForestClassifier(n_estimators=100, n_jobs=args.jobs, random_state=SEED))])
    rows = []
    for level, labels in [("34-class", tech), ("8-class", fam)]:
        le = LabelEncoder()
        y = le.fit_transform(labels)
        names = list(le.classes_)
        ok = [c for c in range(len(names)) if np.sum(y == c) >= 12]
        mask, y, names = reencode(y, names, ok)
        Xl = X[mask].reset_index(drop=True)
        tr, te = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=SEED)
        m = rf().fit(Xl.iloc[tr], y[tr])
        acc_a = accuracy_score(y[te], m.predict(Xl.iloc[te]))
        keep, key, counts, _ = dedup(Xl, y, names)
        Xd, yd, kd = Xl[keep].reset_index(drop=True), y[keep], key[keep]
        f = group_folds(yd, kd, 5, SEED)
        tr, te = np.where(f != 0)[0], np.where(f == 0)[0]
        m = rf().fit(Xd.iloc[tr], yd[tr])
        pd_ = m.predict(Xd.iloc[te])
        acc_b, mf1_b = accuracy_score(yd[te], pd_), f1_score(yd[te], pd_, average="macro", zero_division=0)
        tcols = [c for c in Xd.columns if c in TIMING_FEATURES]
        m = rf().fit(Xd.drop(columns=tcols).iloc[tr], yd[tr])
        pc = m.predict(Xd.drop(columns=tcols).iloc[te])
        rows.append(dict(task=level, classes=len(names), rows=len(y), duplicate_rows_pct=round(100 * (1 - keep.mean()), 2),
                         acc_random_split_no_dedup=round(acc_a * 100, 2), acc_dedup_grouped=round(acc_b * 100, 2),
                         macro_f1_dedup_grouped=round(mf1_b * 100, 2),
                         acc_dedup_grouped_no_timing=round(accuracy_score(yd[te], pc) * 100, 2),
                         timing_features_removed=", ".join(tcols)))
        R(f"  {level}: done")
    R.table(pd.DataFrame(rows), "neto_reproduction",
            "Neto-style random split vs deduplicated grouped split vs the same without timing features:")


def stage_kappa(args, cfg):
    R = Report(os.path.join(args.out, "kappa"))
    folder = args.ratings_dir or os.path.join(args.out, "ratings")
    files = sorted(glob.glob(os.path.join(folder, "*.csv")) + glob.glob(os.path.join(folder, "*.xlsx")))
    if not files:
        R(f"No rating files in {folder}. Expected rater1.xlsx, rater2.xlsx ... (or rater1_cic.csv, rater1_ton.csv ...)")
        return
    per_rater = {}
    for f in files:
        rater = os.path.basename(f).split("_")[0].split(".")[0]
        if f.lower().endswith(".xlsx"):
            sheets = pd.read_excel(f, sheet_name=None)
            df = pd.concat([sh for sh in sheets.values() if "alert_id" in sh.columns], ignore_index=True)
        else:
            df = pd.read_csv(f)
        per_rater.setdefault(rater, []).append(df[["dataset", "alert_id", "mapping_correct_Y_N", "action_useful_1to5"]])
    tables = {r: pd.concat(v).set_index(["dataset", "alert_id"]) for r, v in per_rater.items()}
    raters = sorted(tables)
    common = sorted(set.intersection(*(set(t.index) for t in tables.values())))
    R(f"Raters: {raters}; alerts rated by all: {len(common)}")
    corr = pd.DataFrame({r: tables[r].loc[common, "mapping_correct_Y_N"].astype(str).str.upper().str[0] for r in raters})
    use = pd.DataFrame({r: pd.to_numeric(tables[r].loc[common, "action_useful_1to5"], errors="coerce") for r in raters})
    counts = np.stack([(corr == "Y").sum(axis=1).values, (corr == "N").sum(axis=1).values], axis=1)
    n = counts.sum(axis=1)[0]
    p = counts.sum(axis=0) / counts.sum()
    P = ((counts ** 2).sum(axis=1) - n) / (n * (n - 1)) if n > 1 else np.ones(len(counts))
    pe = (p ** 2).sum()
    fleiss = (P.mean() - pe) / (1 - pe) if pe < 1 else 1.0
    R(f"Mapping judged correct: {100 * (corr == 'Y').values.mean():.1f}% of ratings; Fleiss' kappa = {fleiss:.3f}")
    R(f"Action usefulness: mean {np.nanmean(use.values):.2f} / 5 (SD {np.nanstd(use.values):.2f})")
    for a in range(len(raters)):
        for b in range(a + 1, len(raters)):
            ok = use[[raters[a], raters[b]]].dropna()
            k = cohen_kappa_score(ok[raters[a]], ok[raters[b]], weights="quadratic") if len(ok) else float("nan")
            R(f"  usefulness, quadratic-weighted Cohen's kappa {raters[a]} vs {raters[b]}: {k:.3f}")


def stage_check(args, cfg):
    print("Environment and data check\n" + env_note() + "\n")
    ok = True

    def line(passed, msg):
        nonlocal ok
        ok = ok and passed
        print(("  [ OK ] " if passed else "  [FAIL] ") + msg)

    line(sys.version_info >= (3, 9), f"Python {platform.python_version()} (3.9 or newer needed; 3.12 recommended)")
    line(HAVE_LGBM, "LightGBM importable" + ("" if HAVE_LGBM else " -> pip install lightgbm (or drop it with --models xgb,rf,lr,mlp)"))
    free_gb = shutil.disk_usage(os.path.abspath(args.out if os.path.isdir(args.out) else ".")).free / 1e9
    line(free_gb > 5, f"Free disk space: {free_gb:.0f} GB (5 GB or more recommended for caches and figures)")
    cic = args.cic_dir
    if cic and os.path.isdir(cic):
        folders = [d for d in glob.glob(os.path.join(cic, "*")) if os.path.isdir(d)]
        csvs = glob.glob(os.path.join(cic, "*", "*.csv"))
        fams = sorted({family_of(os.path.basename(d)) for d in folders} - {None})
        line(len(folders) >= 8 and len(csvs) > 0, f"CICIoT2023: {len(folders)} technique folders, {len(csvs)} CSV files, families {fams}")
        if csvs:
            cols = pd.read_csv(csvs[0], nrows=5).columns.str.strip().tolist()
            line(len(cols) >= 30, f"CICIoT2023 sample file has {len(cols)} columns, e.g. {cols[:6]}")
    else:
        line(False, f"CICIoT2023 folder not found: {cic}  -> set cic_dir in paths.json")
    ton = args.ton_file
    if ton and os.path.isfile(ton):
        cols = pd.read_csv(ton, nrows=5).columns.str.strip().tolist()
        line("type" in cols, f"ToN_IoT file found; 'type' label column {'present' if 'type' in cols else 'MISSING'} ({len(cols)} columns)")
    else:
        line(False, f"ToN_IoT file not found: {ton}  -> set ton_file in paths.json")
    if args.merged_dir:
        line(os.path.isdir(args.merged_dir), f"Merged CSV folder (optional, for --stage neto): {args.merged_dir}")
    print(f"\nModel threads (--jobs): {args.jobs}")
    print("\nAll checks passed - ready to run." if ok else "\nFix the [FAIL] items above, then run --stage check again.")
    if not ok:
        raise SystemExit(1)


def stage_manifest(args, cfg):
    R = Report(os.path.join(args.out, "manifest"))
    R("Label construction record: which capture files were read for each technique")
    d = prepare_cic(args, cfg, R, "family")
    m = d["manifest"]
    m.to_csv(os.path.join(R.folder, "label_construction_manifest.csv"), index=False)
    R(f"{len(m)} capture files read across {m['technique'].nunique()} techniques: the first {cfg['rows_per_file']} rows of up to "
      f"{cfg['files_per_tech']} files per technique (2 more for Benign), files taken in sorted file-name order; family labels come "
      f"from the folder name. Full list: label_construction_manifest.csv")
    R.table(m.groupby(["family", "technique"], as_index=False).agg(files=("file", "count"), rows_read=("rows_read", "sum")),
            "manifest_by_technique", "Per-technique sample read:")



# ======================================================================================
# Additional validation stages (supervisor checklist)
# ======================================================================================
def count_csv_rows(path):
    n, last = 0, b""
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            n += chunk.count(b"\n")
            last = chunk[-1:]
    return max(n - 1 + (1 if last and last != b"\n" else 0), 0)


def technique_counts(args, R):
    path = os.path.join(args.out, "corpus", "technique_counts.csv")
    if os.path.exists(path):
        df = pd.read_csv(path)
        R("  technique counts: read from the corpus stage")
    else:
        R("  technique counts: corpus stage not run, counting rows now (can take several minutes)")
        rows = []
        for folder in sorted(d for d in glob.glob(os.path.join(args.cic_dir, "*")) if os.path.isdir(d)):
            files = sorted(glob.glob(os.path.join(folder, "*.csv")))
            rows.append(dict(technique=os.path.basename(folder), rows=int(sum(count_csv_rows(f) for f in files))))
        df = pd.DataFrame(rows)
    return {r.technique: int(r.rows) for r in df.itertuples()}


def read_rows(path, start, n):
    if n <= 0:
        return pd.DataFrame()
    try:
        df = pd.read_csv(path, skiprows=range(1, start + 1) if start > 0 else None, nrows=int(n), low_memory=False)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()
    df.columns = df.columns.str.strip()
    return df


def stage_cic_natural(args, cfg):
    R = Report(os.path.join(args.out, "cic_natural"))
    R("CICIoT2023 natural-proportion holdout: test rows come from files or blocks NOT used for training, deduplicated "
      "against the training set; accuracy is weighted by each technique's corpus share", hardware_note(args.jobs))
    require(args.cic_dir, "CICIoT2023 folder", "cic_dir")
    counts = technique_counts(args, R)
    params = load_params(os.path.join(args.out, "tuned_params_cic.json"), R)
    rng = np.random.default_rng(SEED)
    tr_parts, te_parts, info_rows = [], [], []
    for folder in sorted(d for d in glob.glob(os.path.join(args.cic_dir, "*")) if os.path.isdir(d)):
        tech = os.path.basename(folder)
        fam = family_of(tech)
        if fam is None:
            continue
        files = sorted(glob.glob(os.path.join(folder, "*.csv")))
        R_t = counts.get(tech, 0)
        n_used = cfg["files_per_tech"] + (2 if fam == "Benign" else 0)
        tr, te = [], []
        if R_t <= cfg["nat_small"]:
            mode = "time block 70/30"
            for f in files:
                R_f = count_csv_rows(f)
                tr.append(read_rows(f, 0, int(0.70 * R_f)))
                s0 = int(0.75 * R_f)
                te.append(read_rows(f, s0, R_f - s0))
        else:
            for f in files[:n_used]:
                tr.append(read_rows(f, 0, cfg["rows_per_file"]))
            unused = files[n_used:]
            if unused:
                mode = "unused files"
                pick = rng.choice(len(unused), min(len(unused), cfg["nat_chunks"]), replace=False)
                per = int(np.ceil(cfg["nat_test_per_tech"] / len(pick)))
                for j in pick:
                    te.append(read_rows(unused[j], int(rng.integers(0, cfg["nat_offset"] + 1)), per))
            else:
                mode = "rows after training block"
                per = int(np.ceil(cfg["nat_test_per_tech"] / max(len(files[:n_used]), 1)))
                for f in files[:n_used]:
                    te.append(read_rows(f, cfg["rows_per_file"] + cfg["nat_gap"], per))
        tr = pd.concat([t for t in tr if len(t)], ignore_index=True) if any(len(t) for t in tr) else pd.DataFrame()
        te = pd.concat([t for t in te if len(t)], ignore_index=True) if any(len(t) for t in te) else pd.DataFrame()
        if len(te) > cfg["nat_test_per_tech"]:
            te = te.sample(n=cfg["nat_test_per_tech"], random_state=SEED).reset_index(drop=True)
        for part in (tr, te):
            if len(part):
                part["__technique"], part["__family"] = tech, fam
        tr_parts.append(tr)
        te_parts.append(te)
        info_rows.append(dict(technique=tech, family=fam, corpus_rows=R_t, holdout_source=mode,
                              train_rows_read=len(tr), test_rows_read=len(te)))
        R(f"  {tech:26s} {mode:26s} train {len(tr):>7,d}  test {len(te):>6,d}")
    train_raw = pd.concat([t for t in tr_parts if len(t)], ignore_index=True)
    test_raw = pd.concat([t for t in te_parts if len(t)], ignore_index=True)
    meta = ["__technique", "__family"]
    Xtr, _ = to_feature_matrix(train_raw.drop(columns=meta))
    Xte, _ = to_feature_matrix(test_raw.drop(columns=meta))
    Xte = Xte.reindex(columns=Xtr.columns)
    le = LabelEncoder()
    ytr = le.fit_transform(train_raw["__family"])
    names = list(le.classes_)
    yte = np.array([names.index(f) for f in test_raw["__family"]])
    tech_te = test_raw["__technique"].values
    keep, key, _, _ = dedup(Xtr, ytr, names)
    Xtr, ytr, key = Xtr[keep].reset_index(drop=True), ytr[keep], key[keep]
    train_keys = set(key.tolist())
    sel = []
    for c in range(len(names)):
        idx = np.where(ytr == c)[0]
        sel.append(rng.choice(idx, cfg["fam_cap"], replace=False) if len(idx) > cfg["fam_cap"] else idx)
    sel = np.sort(np.concatenate(sel))
    Xtr, ytr = Xtr.iloc[sel].reset_index(drop=True), ytr[sel]
    kte = pd.util.hash_pandas_object(Xte.fillna(-9.87654321e12), index=False).values
    overlap = np.array([k in train_keys for k in kte.tolist()])
    dup_in_test = pd.Series(kte).duplicated().values
    ok = ~overlap & ~dup_in_test
    R(f"\nTraining rows after dedup and cap: {len(ytr):,d}. Test rows read: {len(yte):,d}; removed because the identical vector "
      f"occurs in the training set: {int(overlap.sum()):,d}; removed as duplicates within the test set: {int((dup_in_test & ~overlap).sum()):,d}; kept: {int(ok.sum()):,d}.")
    Xte, yte, tech_te = Xte[ok].reset_index(drop=True), yte[ok], tech_te[ok]
    total = float(sum(counts.get(t, 0) for t in set(tech_te)))
    w = np.zeros(len(yte))
    for t in set(tech_te):
        ix = np.where(tech_te == t)[0]
        w[ix] = (counts.get(t, 0) / total) / len(ix)
    w = w / w.sum()
    facs = model_factories(len(names), params, args.jobs, [m for m in args.models if m in ("xgb", "rf", "lgbm")])
    preds = {}
    for n, f in facs.items():
        t0 = time.time()
        m = f()
        m.fit(Xtr, ytr)
        preds[n] = np.asarray(m.predict(Xte)).astype(int).ravel()
        R(f"  trained and scored {n} in {time.time() - t0:.0f}s")
    collapse, names7 = make_collapse(names)
    labels8, labels7 = np.unique(yte), np.unique(collapse[yte])
    groups = {t: np.where(tech_te == t)[0] for t in set(tech_te)}
    brng = np.random.default_rng(SEED)

    def boot(p, yy):
        vals = []
        for _ in range(cfg["boot"] if cfg["boot"] < 300 else 300):
            idx = np.concatenate([brng.choice(ix, len(ix), replace=True) for ix in groups.values()])
            vals.append(accuracy_score(yy[idx], p[idx], sample_weight=w[idx]))
        return np.percentile(vals, 2.5), np.percentile(vals, 97.5)

    out = []
    for n, p in preds.items():
        lo8, hi8 = boot(p, yte)
        lo7, hi7 = boot(collapse[p], collapse[yte])
        out.append(dict(model=n, test_rows=len(yte), acc_unweighted=round(accuracy_score(yte, p) * 100, 2),
                        acc_natural_8class=f"{accuracy_score(yte, p, sample_weight=w) * 100:.2f} [{lo8 * 100:.2f}, {hi8 * 100:.2f}]",
                        macro_f1_natural_8class=round(f1_score(yte, p, labels=labels8, average="macro", sample_weight=w, zero_division=0) * 100, 2),
                        acc_natural_merged=f"{accuracy_score(collapse[yte], collapse[p], sample_weight=w) * 100:.2f} [{lo7 * 100:.2f}, {hi7 * 100:.2f}]",
                        macro_f1_natural_merged=round(f1_score(collapse[yte], collapse[p], labels=labels7, average="macro", sample_weight=w, zero_division=0) * 100, 2)))
    R.table(pd.DataFrame(out), "natural_holdout_summary",
            "Technique-weighted accuracy at natural corpus proportions on held-out files/blocks (brackets: 95% stratified bootstrap):")
    rows = []
    for t, ix in groups.items():
        r = dict(technique=t, family=family_of(t), corpus_share_pct=round(100 * counts.get(t, 0) / total, 3), test_rows=len(ix))
        for n, p in preds.items():
            r[f"{n}_recall"] = round(float(np.mean(p[ix] == yte[ix])), 3)
        rows.append(r)
    per_tech = pd.DataFrame(rows).sort_values(["family", "technique"])
    per_tech = per_tech.merge(pd.DataFrame(info_rows)[["technique", "holdout_source"]], on="technique", how="left")
    R.table(per_tech, "per_technique_recall", "Per-technique family-level recall on the held-out rows:")
    fam_rows = []
    for c, nm in enumerate(names):
        ix = np.where(yte == c)[0]
        if len(ix):
            r = dict(family=nm, test_rows=len(ix))
            for n, p in preds.items():
                r[f"{n}_weighted_recall"] = round(float(np.average(p[ix] == yte[ix], weights=w[ix])), 3)
            fam_rows.append(r)
    R.table(pd.DataFrame(fam_rows), "per_family_recall", "Per-family recall, weighted by technique corpus share:")


WINDOW_STAT_COLS = ["Time_To_Live", "Header_Length", "Protocol_Type", "IAT", "Rate", "Tot_sum", "Number"]
DIVERSITY_COLS = ["Time_To_Live", "Header_Length", "Protocol_Type"]


def window_stats(arr, W):
    from numpy.lib.stride_tricks import sliding_window_view
    a = np.asarray(arr, float)
    sw = sliding_window_view(np.concatenate([np.full(W - 1, np.nan), a]), W)
    with np.errstate(all="ignore"):
        srt = np.sort(sw, axis=1)
        nun = ((np.diff(srt, axis=1) != 0) & ~np.isnan(srt[:, 1:])).sum(axis=1) + 1
        return (np.nanmean(sw, axis=1), np.nanstd(sw, axis=1), np.nanmax(sw, axis=1) - np.nanmin(sw, axis=1), nun.astype(float))


def stage_cic_window(args, cfg):
    R = Report(os.path.join(args.out, "cic_window"))
    R("Do window-level aggregates over consecutive flows separate DDoS from DoS better than per-flow features? "
      "(causal windows, contiguous-block splits, burn-in rows excluded, identical vectors removed from the test side)", hardware_note(args.jobs))
    params = load_params(os.path.join(args.out, "tuned_params_cic.json"), R)
    pool, _ = load_cic_pool(args.cic_dir, cfg, R)
    meta = [c for c in pool.columns if c.startswith("__")]
    X, _ = to_feature_matrix(pool.drop(columns=meta))
    fileid = (pool["__technique"].astype(str) + "/" + pool["__file"].astype(str)).values
    le = LabelEncoder()
    y = le.fit_transform(pool["__family"].values)
    names = list(le.classes_)
    W, B, K = cfg["win"], cfg["win_block"], cfg["win_folds"]
    cols = [c for c in WINDOW_STAT_COLS if c in X.columns]
    if not cols or "DDoS" not in names or "DoS" not in names:
        R("Required columns or classes missing for the window experiment."); return
    feats = {}
    for c in cols:
        v = X[c].values.astype(float)
        mean, std, rg, nun = (np.full(len(X), np.nan) for _ in range(4))
        for g in pd.unique(fileid):
            ix = np.where(fileid == g)[0]
            mean[ix], std[ix], rg[ix], nun[ix] = window_stats(v[ix], W)
        if c in DIVERSITY_COLS:
            feats[f"w{W}_{c}_std"], feats[f"w{W}_{c}_range"], feats[f"w{W}_{c}_nunique"] = std, rg, nun
        else:
            feats[f"w{W}_{c}_mean"], feats[f"w{W}_{c}_std"] = mean, std
    Xw = pd.DataFrame(feats, index=X.index)
    Xall = pd.concat([X, Xw], axis=1)
    R(f"Window length W={W} flows (causal), block size {B} rows, {K} block folds; window features: {list(Xw.columns)}")
    pos = pd.Series(np.zeros(len(X), dtype=int)).groupby(fileid).cumcount().values
    block = pd.Series(fileid).astype(str) + "#" + pd.Series(pos // B).astype(str)
    rng = np.random.default_rng(SEED)
    keep = np.zeros(len(X), bool)
    for c in range(len(names)):
        sizes = block.iloc[np.where(y == c)[0]].value_counts()
        order = list(sizes.index)
        rng.shuffle(order)
        total, chosen = 0, set()
        for b_ in order:
            if total >= cfg["fam_cap"]:
                break
            chosen.add(b_)
            total += int(sizes[b_])
        keep |= (y == c) & block.isin(chosen).values
    ublocks = block[keep].unique()
    fold_of = dict(zip(ublocks, rng.integers(0, K, len(ublocks))))
    fold = np.array([fold_of.get(b_, -1) for b_ in block])
    burn = (pos % B) < W
    h = pd.util.hash_pandas_object(X.fillna(-9.87654321e12), index=False).values
    p_x = dict(params.get("XGBoost", DEFAULT_PARAMS["XGBoost"]))
    p_x["n_estimators"] = min(int(p_x.get("n_estimators", 300)), cfg["win_trees"])
    ci_ddos, ci_dos = names.index("DDoS"), names.index("DoS")
    collapse, _ = make_collapse(names)
    res, binres = [], []
    for i in range(K):
        tr = np.where(keep & (fold != i))[0]
        te = np.where(keep & (fold == i) & ~burn)[0]
        te = te[~np.isin(h[te], h[tr])]
        if len(te) < 50 or len(np.unique(y[te])) < 2:
            continue
        for variant, Xv in (("per-flow only", X), ("per-flow + window", Xall)):
            m = model_factories(len(names), {"XGBoost": p_x}, args.jobs, ["xgb"])["XGBoost"]()
            m.fit(Xv.iloc[tr], y[tr])
            p = np.asarray(m.predict(Xv.iloc[te])).astype(int).ravel()
            r = dict(fold=i + 1, variant=variant, test_rows=len(te), **metric_row(y[te], p),
                     merged_accuracy=accuracy_score(collapse[y[te]], collapse[p]))
            for nm, ci in (("DDoS", ci_ddos), ("DoS", ci_dos)):
                msk = y[te] == ci
                r[f"{nm}_recall"] = float(np.mean(p[msk] == ci)) if msk.any() else np.nan
            res.append(r)
            trb, teb = tr[np.isin(y[tr], [ci_ddos, ci_dos])], te[np.isin(y[te], [ci_ddos, ci_dos])]
            if len(teb) >= 20 and len(np.unique(y[teb])) == 2:
                mb = model_factories(2, {"XGBoost": p_x}, args.jobs, ["xgb"])["XGBoost"]()
                mb.fit(Xv.iloc[trb], (y[trb] == ci_dos).astype(int))
                pb = mb.predict_proba(Xv.iloc[teb])[:, 1]
                yb = (y[teb] == ci_dos).astype(int)
                binres.append(dict(fold=i + 1, variant=variant, ddos_vs_dos_auc=roc_auc_score(yb, pb),
                                   ddos_vs_dos_accuracy=accuracy_score(yb, (pb > 0.5).astype(int))))
        R(f"    block fold {i + 1}/{K} done ({len(te):,d} test rows)")
    if not res:
        R("No usable folds."); return
    res, binres = pd.DataFrame(res), pd.DataFrame(binres)
    res.to_csv(os.path.join(R.folder, "window_per_fold.csv"), index=False)
    metrics = ["accuracy", "macro_f1", "merged_accuracy", "DDoS_recall", "DoS_recall"]
    agg = res.groupby("variant")[metrics].agg(["mean", "std"]).round(4)
    rows = []
    for v in ["per-flow only", "per-flow + window"]:
        r = dict(variant=v)
        for mname in metrics:
            r[mname] = f"{agg.loc[v, (mname, 'mean')] * 100:.2f} ± {np.nan_to_num(agg.loc[v, (mname, 'std')]) * 100:.2f}"
        rows.append(r)
    R.table(pd.DataFrame(rows), "window_summary", "8-class XGBoost on contiguous-block folds (mean ± std, %):")
    a, b = res[res.variant == "per-flow only"].sort_values("fold"), res[res.variant == "per-flow + window"].sort_values("fold")
    drows = []
    for mname in metrics:
        d_ = b[mname].values - a[mname].values
        _, pv = nadeau_bengio(d_, K)
        drows.append(dict(metric=mname, window_minus_flow_points=round(float(np.mean(d_)) * 100, 2), corrected_t_p=f"{pv:.3g}"))
    R.table(pd.DataFrame(drows), "window_paired_tests", "Window features minus per-flow only (paired over folds):")
    if len(binres):
        R.table(binres.groupby("variant")[["ddos_vs_dos_auc", "ddos_vs_dos_accuracy"]].mean().round(4).reset_index(),
                "window_ddos_vs_dos", "Binary DDoS-vs-DoS separation (mean over folds):")
    sel = keep & ~burn & np.isin(y, [ci_ddos, ci_dos])
    yb = (y[sel] == ci_dos).astype(int)
    aucs = []
    for c in Xw.columns:
        v = Xw[c].values[sel]
        v = np.where(np.isnan(v), np.nanmedian(v), v)
        if np.nanstd(v) > 0:
            a_ = roc_auc_score(yb, v)
            aucs.append(dict(feature=c, auc=round(a_, 3), separation=round(max(a_, 1 - a_), 3)))
    if aucs:
        R.table(pd.DataFrame(aucs).sort_values("separation", ascending=False).head(10), "window_single_feature_auc",
                "Single window feature as a DDoS-vs-DoS score (separation = max(AUC, 1-AUC); 0.5 = none):")


def optimise_multipliers(proba, y, passes=3):
    C = proba.shape[1]
    w = np.ones(C)
    labels = np.unique(y)
    score = lambda w_: f1_score(y, np.argmax(proba * w_, axis=1), labels=labels, average="macro", zero_division=0)
    best = score(w)
    for _ in range(passes):
        for c in range(C):
            for m in [0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0, 2.8, 4.0, 5.6, 8.0]:
                t = w.copy()
                t[c] = m
                s_ = score(t)
                if s_ > best + 1e-9:
                    best, w = s_, t
    return w, best


def stage_cic_improve(args, cfg):
    R = Report(os.path.join(args.out, "cic_improve"))
    R("Legitimate improvements, evaluated only on held-out folds: class-weighted training, per-class probability multipliers fitted "
      "on a separate calibration split, soft-voting ensemble, and a dedicated benign-vs-attack detector. The baseline here is fitted "
      "on 80% of each training fold (the other 20% is the calibration split), so its numbers sit slightly below cic_main.", hardware_note(args.jobs))
    params = load_params(os.path.join(args.out, "tuned_params_cic.json"), R)
    d = prepare_cic(args, cfg, R, "family")
    names = d["names"]
    C = len(names)
    _, Xe, ye, ge, folds = split_eval(d, cfg)
    collapse, _ = make_collapse(names)
    K = min(cfg["improve_folds"], cfg["folds"])
    idx_of = {n: names.index(n) for n in ("BruteForce", "Web-based", "DDoS", "DoS", "Benign") if n in names}
    rows, mult_rows, bin_rows = [], [], []
    for i in range(K):
        tr, te = np.where(folds != i)[0], np.where(folds == i)[0]
        f5 = group_folds(ye[tr], ge[tr], 5, SEED + 10 + i)
        fit_idx, cal_idx = tr[f5 != 0], tr[f5 == 0]
        cnt = np.bincount(ye[fit_idx], minlength=C).astype(float)
        cw = (cnt.sum() / (C * np.maximum(cnt, 1))) ** 0.5
        facs = model_factories(C, params, args.jobs, ["xgb", "rf", "lgbm"])
        probs = {}
        for tag, key, weighted in [("XGB", "XGBoost", False), ("XGB-w", "XGBoost", True), ("LGBM", "LightGBM", False), ("RF", "RandomForest", False)]:
            if key not in facs:
                continue
            m, t0 = facs[key](), time.time()
            if weighted:
                m.fit(Xe.iloc[fit_idx], ye[fit_idx], sample_weight=cw[ye[fit_idx]])
            else:
                m.fit(Xe.iloc[fit_idx], ye[fit_idx])
            probs[tag] = (m.predict_proba(Xe.iloc[cal_idx]), m.predict_proba(Xe.iloc[te]))
            R(f"    fold {i + 1}/{K}  fitted {tag} ({time.time() - t0:.0f}s)")
        ens = [t for t in ("XGB", "LGBM", "RF") if t in probs]
        probs["ENS"] = (np.mean([probs[t][0] for t in ens], axis=0), np.mean([probs[t][1] for t in ens], axis=0))
        variants = {"V0 XGBoost (baseline)": np.argmax(probs["XGB"][1], axis=1),
                    "V2 XGBoost class-weighted": np.argmax(probs["XGB-w"][1], axis=1),
                    "V3 soft-voting ensemble": np.argmax(probs["ENS"][1], axis=1)}
        for label, tag in [("V1 XGBoost + class multipliers", "XGB"), ("V4 ensemble + class multipliers", "ENS"), ("V5 class-weighted + multipliers", "XGB-w")]:
            w_, _ = optimise_multipliers(probs[tag][0], ye[cal_idx])
            variants[label] = np.argmax(probs[tag][1] * w_, axis=1)
            mult_rows.append(dict(fold=i + 1, variant=label, multipliers=", ".join(f"{n}:{x:.2f}" for n, x in zip(names, w_))))
        for label, p in variants.items():
            r = dict(fold=i + 1, variant=label, **metric_row(ye[te], p), merged_accuracy=accuracy_score(collapse[ye[te]], collapse[p]))
            for nm, c in idx_of.items():
                msk = ye[te] == c
                r[f"{nm}_recall"] = float(np.mean(p[msk] == c)) if msk.any() else np.nan
            rows.append(r)
        if "Benign" in idx_of:
            b = idx_of["Benign"]
            yb = (ye != b).astype(int)
            mb = model_factories(2, {"XGBoost": params.get("XGBoost", {})}, args.jobs, ["xgb"])["XGBoost"]()
            mb.fit(Xe.iloc[fit_idx], yb[fit_idx])
            pb = mb.predict_proba(Xe.iloc[te])[:, 1]
            for label, score in [("multi-class (1 - P(benign))", 1 - probs["XGB"][1][:, b]), ("dedicated binary detector", pb)]:
                fpr, tpr, _ = roc_curve(yb[te], score)
                f95 = float(fpr[np.searchsorted(tpr, 0.95, side="left")]) if (tpr >= 0.95).any() else np.nan
                bin_rows.append(dict(fold=i + 1, detector=label, roc_auc=roc_auc_score(yb[te], score), fpr_at_recall_95=f95))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(R.folder, "improve_per_fold.csv"), index=False)
    metrics = ["accuracy", "balanced_accuracy", "macro_f1", "merged_accuracy"] + [f"{n}_recall" for n in ("BruteForce", "Web-based") if n in idx_of]
    base = res[res.variant.str.startswith("V0")].sort_values("fold")
    out = []
    for v, g in res.groupby("variant", sort=True):
        g = g.sort_values("fold")
        r = dict(variant=v)
        for mname in metrics:
            r[mname] = f"{g[mname].mean() * 100:.2f}"
            if not v.startswith("V0"):
                delta = 100 * (g[mname].mean() - base[mname].mean())
                if len(g) >= 3:
                    _, pv = nadeau_bengio(g[mname].values - base[mname].values, cfg["folds"])
                    r[mname] += f" (Δ {delta:+.2f}, p={pv:.2g})"
                else:
                    r[mname] += f" (Δ {delta:+.2f}, p n/a with fewer than 3 folds)"
        out.append(r)
    R.table(pd.DataFrame(out), "improve_summary", f"Mean over {K} held-out folds, % (Δ and corrected-t p versus the baseline V0):")
    R.table(pd.DataFrame(mult_rows), "improve_multipliers", "Class multipliers learned on the calibration split:")
    if bin_rows:
        bd = pd.DataFrame(bin_rows).groupby("detector")[["roc_auc", "fpr_at_recall_95"]].mean().round(4).reset_index()
        R.table(bd, "improve_binary", "Benign-vs-attack detection (mean over folds):")


def stage_cic_loto(args, cfg):
    R = Report(os.path.join(args.out, "cic_loto"))
    R("Leave-one-technique-out: train on every other technique, test on the held-out one (CICIoT2023 has no device identifiers, "
      "so the attack-technique version of the held-out test is the one that can be run)", hardware_note(args.jobs))
    params = load_params(os.path.join(args.out, "tuned_params_cic.json"), R)
    d = prepare_cic(args, cfg, R, "family")
    names, X, y, tech = d["names"], d["X"], d["y"], d["technique"]
    benign = names.index("Benign") if "Benign" in names else None
    p = dict(params.get("XGBoost", DEFAULT_PARAMS["XGBoost"]))
    p["n_estimators"] = min(int(p.get("n_estimators", 200)), cfg["loto_trees"])
    rows = []
    for t in sorted(set(tech)):
        fam = family_of(t)
        if fam == "Benign" or fam not in names:
            continue
        test = np.where(tech == t)[0]
        if len(test) < 20:
            continue
        train = stratified_cap(np.where(tech != t)[0], y, cfg["loto_cap"])
        present = np.unique(y[train])
        remap = {c: i for i, c in enumerate(present)}
        ytr = np.array([remap[v] for v in y[train]])
        m = model_factories(len(present), {"XGBoost": p}, args.jobs, ["xgb"])["XGBoost"]()
        m.fit(X.iloc[train], ytr)
        pred = present[np.asarray(m.predict(X.iloc[test])).astype(int).ravel()]
        fi = names.index(fam)
        survives = fi in present
        rows.append(dict(technique=t, family=fam, test_rows=len(test), family_seen_in_training=bool(survives),
                         detected_as_attack=round(float(np.mean(pred != benign)), 3) if benign is not None else np.nan,
                         family_recall=round(float(np.mean(pred == fi)), 3) if survives else np.nan,
                         most_common_prediction=names[int(np.bincount(pred, minlength=len(names)).argmax())]))
        R(f"    held out {t:26s} detected as attack {rows[-1]['detected_as_attack']}  family recall {rows[-1]['family_recall']}")
    res = pd.DataFrame(rows)
    R.table(res, "loto_per_technique", "Held-out technique results:")
    if len(res):
        R(f"\nMean detected-as-attack over {len(res)} held-out techniques: {res['detected_as_attack'].mean() * 100:.1f}%; "
          f"mean family recall where the family stays in training: {res['family_recall'].mean() * 100:.1f}% "
          f"({int(res['family_recall'].notna().sum())} techniques)")
        weak = res[res["detected_as_attack"] < 0.5]["technique"].tolist()
        R(f"Techniques detected as attack less than half the time when unseen: {weak or 'none'}")


def stage_cross_dataset(args, cfg):
    R = Report(os.path.join(args.out, "cross_dataset"))
    R("Cross-dataset feasibility: schema audit and the only test the shared features allow")
    cic = prepare_cic(args, cfg, R, "family")
    ton = prepare_ton(args, cfg, R)
    norm = lambda c: re.sub(r"[^a-z0-9]", "", c.lower())
    shared = sorted({norm(c) for c in cic["X"].columns} & {norm(c) for c in ton["X"].columns})
    R(f"CICIoT2023: {cic['X'].shape[1]} features. ToN_IoT: {ton['X'].shape[1]} features. Identical normalised names: {shared or 'none'}.")
    R("Semantics: CICIoT2023 features are aggregates over fixed windows of 10 packets (Number, Tot_sum, IAT, AVG, Header_Length, flag "
      "counts), while ToN_IoT features are Zeek connection-log fields (duration, src_bytes, dst_pkts, conn_state, ...). Only the transport "
      "protocol (TCP/UDP/ICMP indicators versus proto) describes the same property in both, so byte, packet and timing features cannot be aligned.")
    aligned = lambda X, mp: pd.DataFrame({k: (X[v].values if v in X.columns else np.zeros(len(X))) for k, v in mp.items()})
    A_c = aligned(cic["X"], {"tcp": "TCP", "udp": "UDP", "icmp": "ICMP"})
    A_t = aligned(ton["X"], {"tcp": "proto_tcp", "udp": "proto_udp", "icmp": "proto_icmp"})
    y_c = (cic["y"] != cic["names"].index("Benign")).astype(int)
    y_t = (ton["y"] != ton["names"].index("normal")).astype(int)
    small = dict(n_estimators=100, max_depth=4, learning_rate=0.1)

    def fit_auc(Xa, ya, Xb, yb):
        m = XGBClassifier(objective="binary:logistic", random_state=SEED, n_jobs=args.jobs, **small).fit(Xa, ya)
        return roc_auc_score(yb, m.predict_proba(Xb)[:, 1])

    rng = np.random.default_rng(SEED)

    def cap(n, m):
        return rng.choice(n, min(n, m), replace=False)

    ic, it = cap(len(A_c), 60000), cap(len(A_t), 60000)
    in_c = train_test_split(np.arange(len(ic)), test_size=0.3, random_state=SEED, stratify=y_c[ic])
    in_t = train_test_split(np.arange(len(it)), test_size=0.3, random_state=SEED, stratify=y_t[it])
    rows = [dict(test="in-domain CICIoT2023 (aligned features only)", roc_auc=round(fit_auc(A_c.iloc[ic[in_c[0]]], y_c[ic[in_c[0]]], A_c.iloc[ic[in_c[1]]], y_c[ic[in_c[1]]]), 3)),
            dict(test="in-domain ToN_IoT (aligned features only)", roc_auc=round(fit_auc(A_t.iloc[it[in_t[0]]], y_t[it[in_t[0]]], A_t.iloc[it[in_t[1]]], y_t[it[in_t[1]]]), 3)),
            dict(test="train ToN_IoT -> test CICIoT2023", roc_auc=round(fit_auc(A_t.iloc[it], y_t[it], A_c.iloc[ic], y_c[ic]), 3)),
            dict(test="train CICIoT2023 -> test ToN_IoT", roc_auc=round(fit_auc(A_c.iloc[ic], y_c[ic], A_t.iloc[it], y_t[it]), 3))]
    R.table(pd.DataFrame(rows), "aligned_binary_auc", "Benign-vs-attack ROC-AUC using only the three protocol indicators (0.5 = chance):")
    R("Reading: if even the in-domain AUC on the aligned features is low, the shared features carry little signal, and a cross-dataset "
      "result cannot support a generalisation claim; this documents why a meaningful cross-dataset test is not possible with these schemas.")


ID_PATTERN = re.compile(r"(^|[._ -])(ip|srcip|dstip|src_?ip|dst_?ip|ip[._]?src|ip[._]?dst|timestamp|time|date|datetime|ts|stime|ltime|"
                        r"flow_?id|id|seq|mac|saddr|daddr|src_?port|dst_?port|srcport|dstport|sport|dport)([._ -]|$)", re.I)


def prepare_generic(args, cfg, R):
    require(args.third_file, "third dataset file", "third_file")
    cache = cache_path(args, cfg, "third", ["ton_cap", "folds"], args.third_file)
    if os.path.exists(cache) and not args.no_cache:
        R(f"  loading cached third dataset ({cache})")
        return pd.read_pickle(cache)
    df = pd.read_csv(args.third_file, low_memory=False, nrows=(cfg["generic_max_rows"] or None))
    df.columns = df.columns.str.strip()
    if args.third_label not in df.columns:
        raise SystemExit(f"Label column '{args.third_label}' not in the file. Columns: {list(df.columns)[:20]} ...")
    labels = df[args.third_label].astype(str).str.strip()
    user = [c.strip() for c in (args.third_drop or "").split(",") if c.strip() in df.columns]
    keep_words = re.compile(r"byte|pkt|packet|len|size|count|flag|ttl|delta", re.I)   # real traffic features that merely contain 'ip' or 'time'
    auto = [c for c in df.columns if c != args.third_label and ((ID_PATTERN.search(c) and not keep_words.search(c))
                                                                  or re.search(r"label|attack|class|category|target", c, re.I))]
    drop = sorted(set(user + auto + [args.third_label]))
    R(f"Third dataset: {len(df):,d} rows, {df.shape[1]} columns, label '{args.third_label}'. Dropped (identifiers, ports, times, other label-like fields): {drop}")
    X, info = to_feature_matrix(df.drop(columns=drop))
    le = LabelEncoder()
    y = le.fit_transform(labels)
    names = list(le.classes_)
    keep, key, counts, _ = dedup(X, y, names)
    X, y, key = X[keep].reset_index(drop=True), y[keep], key[keep]
    rng = np.random.default_rng(SEED)
    sel = []
    for c in range(len(names)):
        idx = np.where(y == c)[0]
        sel.append(rng.choice(idx, cfg["ton_cap"], replace=False) if len(idx) > cfg["ton_cap"] else idx)
    sel = np.sort(np.concatenate(sel))
    X, y, key = X.iloc[sel].reset_index(drop=True), y[sel], key[sel]
    minimum = 2 * cfg["folds"] + 2
    present = [c for c in range(len(names)) if np.sum(y == c) >= minimum]
    if len(present) < len(names):
        R(f"  [warn] classes with < {minimum} rows dropped: {[names[c] for c in range(len(names)) if c not in present]}")
        mask, y, names_new = reencode(y, names, present)
        X, key = X[mask].reset_index(drop=True), key[mask]
        counts = counts[counts["class"].isin(names_new)].reset_index(drop=True)
        names = names_new
    counts["rows_used_after_cap"] = [int(np.sum(y == names.index(n))) for n in counts["class"]]
    data = dict(X=X, y=y, names=names, groups=key, counts=counts, info=info)
    pd.to_pickle(data, cache)
    return data


def stage_generic(args, cfg):
    name = re.sub(r"[^0-9A-Za-z]+", "_", args.third_name or "third")
    R = Report(os.path.join(args.out, f"third_{name}"))
    R(f"Third dataset ({name}): same strict protocol as the other studies", hardware_note(args.jobs))
    d = prepare_generic(args, cfg, R)
    run_study(args, cfg, R, d, f"third_{name}", args.third_benign)


def stage_xai_extra(args, cfg):
    R = Report(os.path.join(args.out, "xai_extra"))
    R("Extra explanation checks: insertion curve, per-class top features, Random Forest TreeSHAP cost, per-alert pipeline latency", hardware_note(args.jobs))
    for tag, prep, pjson, amap in [("cic", lambda: prepare_cic(args, cfg, R, "family"), "tuned_params_cic.json", CIC_ATTACK_MAP),
                                   ("ton", lambda: prepare_ton(args, cfg, R), "tuned_params_ton.json", TON_ATTACK_MAP)]:
        R(f"\n===== {tag} =====")
        params = load_params(os.path.join(args.out, pjson), R)
        d = prep()
        names = d["names"]
        _, Xe, ye, _, folds = split_eval(d, cfg)
        tr, te = np.where(folds != 0)[0], np.where(folds == 0)[0]
        facs = model_factories(len(names), params, args.jobs, ["xgb", "rf"])
        xgb = facs["XGBoost"]()
        xgb.fit(Xe.iloc[tr], ye[tr])
        rng = np.random.default_rng(SEED)
        ex = rng.choice(te, size=min(cfg["shap_rows"], len(te)), replace=False)
        Xs = Xe.iloc[ex]
        pred = np.asarray(xgb.predict(Xs)).astype(int)
        sv = shap_3d(xgb, Xs)
        glob_imp = pd.Series(np.abs(sv).sum(axis=2).mean(axis=0), index=Xe.columns).sort_values(ascending=False)
        rows = []
        for c, n in enumerate(names):
            sel = np.where(pred == c)[0]
            if len(sel) < 5:
                continue
            imp = pd.Series(np.abs(sv[sel, :, c]).mean(axis=0), index=Xe.columns).sort_values(ascending=False)
            rows.append({"class": n, "alerts": len(sel), **{f"top{k + 1}": f"{imp.index[k]} ({imp.iloc[k]:.2f})" for k in range(min(3, len(imp)))}})
        R.table(pd.DataFrame(rows), f"per_class_shap_{tag}", "Top-3 features per predicted class (mean |phi| for that class over alerts predicted as it):")
        dl = stratified_cap(te, ye, cfg["deletion_rows"])
        Xt, yt = Xe.iloc[dl], ye[dl]
        rng2 = np.random.default_rng(SEED + 3)
        ins = []
        for k in range(6):
            keep_top = list(glob_imp.index[:k])
            Xm = Xt.copy()
            Xm[[c for c in Xt.columns if c not in keep_top]] = np.nan
            rand = []
            for _ in range(5):
                keep_r = list(rng2.choice(Xt.columns, size=k, replace=False)) if k else []
                Xr = Xt.copy()
                Xr[[c for c in Xt.columns if c not in keep_r]] = np.nan
                rand.append(accuracy_score(yt, xgb.predict(Xr)))
            ins.append(dict(features_kept=k, kept=", ".join(keep_top), accuracy_top_shap_kept=round(accuracy_score(yt, xgb.predict(Xm)) * 100, 2),
                            accuracy_random_kept=round(float(np.mean(rand)) * 100, 2)))
        R.table(pd.DataFrame(ins), f"insertion_curve_{tag}", "Insertion curve: accuracy when only the top-k SHAP features are kept (others missing) vs k random features:")
        rf = facs["RandomForest"]()
        rf.fit(Xe.iloc[tr], ye[tr])
        rf_model, rf_imp = rf.named_steps["rf"], rf.named_steps["imp"]
        cost, ex_x, ex_r = [], shap.TreeExplainer(xgb), shap.TreeExplainer(rf_model)
        per_row_rf = None
        for b in cfg["rf_shap_batches"]:
            batch = Xs.iloc[:b]
            t0 = time.time(); ex_x.shap_values(batch); tx = time.time() - t0
            if per_row_rf is not None and per_row_rf * b > cfg["rf_shap_max_sec"]:
                cost.append(dict(rows=b, xgboost_s=round(tx, 2), random_forest_s="skipped (projected over limit)", ratio="n/a"))
                continue
            t0 = time.time(); ex_r.shap_values(rf_imp.transform(batch)); tr_ = time.time() - t0
            per_row_rf = tr_ / b
            cost.append(dict(rows=b, xgboost_s=round(tx, 2), random_forest_s=round(tr_, 2), ratio=f"{tr_ / max(tx, 1e-9):.1f}x"))
        R.table(pd.DataFrame(cost), f"treeshap_cost_{tag}", "Exact TreeSHAP wall-clock time on this hardware, tuned models:")
        lat = []
        for i in range(min(cfg["latency_alerts"], len(Xs))):
            row = Xs.iloc[[i]]
            t0 = time.perf_counter()
            p_ = int(np.asarray(xgb.predict(row)).ravel()[0])
            ex_x.shap_values(row)
            _ = amap.get(names[p_])
            lat.append((time.perf_counter() - t0) * 1000)
        R(f"Per-alert pipeline latency (predict + exact TreeSHAP for one row + mapping lookup), {len(lat)} alerts: "
          f"median {np.median(lat):.1f} ms, 95th percentile {np.percentile(lat, 95):.1f} ms")


TECH_IDS = {"cic": {"DDoS": {"T1498"}, "DoS": {"T1498", "T1499"}, "Mirai": {"T1498"}, "Recon": {"T1046", "T1595"}, "Spoofing": {"T1557"},
                    "Web-based": {"T1190"}, "BruteForce": {"T1110"}, "Benign": set()},
            "ton": {"backdoor": {"T1071"}, "ddos": {"T1498"}, "dos": {"T1498", "T1499"}, "injection": {"T1190"}, "mitm": {"T1557"},
                    "password": {"T1110"}, "ransomware": {"T1486"}, "scanning": {"T1046", "T1595"}, "xss": {"T1190"}, "normal": set()}}


def stage_mapping_eval(args, cfg):
    R = Report(os.path.join(args.out, "mapping_eval"))
    R("Objective check of the mapping: is the ATT&CK technique attached to an alert the right one? (Practitioner ratings judge usefulness; "
      "this measures the correctness ceiling set by the detector.) Technique agreement = the mapped and the true class share an ATT&CK technique id.")
    for tag, prep, folder in [("cic", lambda: prepare_cic(args, cfg, R, "family"), "cic_main"), ("ton", lambda: prepare_ton(args, cfg, R), "ton_main")]:
        path = os.path.join(args.out, folder, "oof.pkl")
        if not os.path.exists(path):
            R(f"\n[{tag}] {path} not found; run {folder} first")
            continue
        o = pd.read_pickle(path)
        d = prep()
        names = d["names"]
        _, _, ye, _, _ = split_eval(d, cfg)
        p = o["oof"]["XGBoost"]
        ids = TECH_IDS[tag]
        tid = lambda c: ids.get(names[c], set())
        M = np.array([[bool(tid(a) & tid(b)) for b in range(len(names))] for a in range(len(names))])
        alert = np.array([len(tid(c)) > 0 for c in range(len(names))])[p]
        attack = np.array([len(tid(c)) > 0 for c in range(len(names))])[ye]
        agree, exact = M[ye, p], (ye == p)
        R(f"\n[{tag}] {len(ye):,d} out-of-fold predictions; {int(alert.sum()):,d} raised as attack alerts")
        R(f"  Alert precision, exact class:        {exact[alert].mean() * 100:.2f}%")
        R(f"  Alert precision, ATT&CK technique:   {agree[alert].mean() * 100:.2f}%   (false alarms on benign traffic count as wrong)")
        R(f"  Attack recall, exact class:          {exact[attack].mean() * 100:.2f}%")
        R(f"  Attack recall, ATT&CK technique:     {(agree[attack] & alert[attack]).mean() * 100:.2f}%   (an attack predicted benign counts as missed)")
        rows = []
        for c, n in enumerate(names):
            ix = np.where(ye == c)[0]
            if not len(ix) or not len(tid(c)):
                continue
            rows.append(dict(true_class=n, rows=len(ix), class_recall=round(float(exact[ix].mean()), 3),
                             technique_agreement=round(float((agree[ix] & alert[ix]).mean()), 3)))
        R.table(pd.DataFrame(rows), f"mapping_by_class_{tag}", "By true class:")



def stage_cic_window_files(args, cfg):
    R = Report(os.path.join(args.out, "cic_window_files"))
    R("Window-level aggregates on UNSEEN capture files, DDoS vs DoS: train on the first rows of two files per technique, test on contiguous "
      "chunks of files never used for training (techniques with no spare file are skipped). This is the test that separates real "
      "source-diversity information from capture-session fingerprints.", hardware_note(args.jobs))
    require(args.cic_dir, "CICIoT2023 folder", "cic_dir")
    params = load_params(os.path.join(args.out, "tuned_params_cic.json"), R)
    W, rng = cfg["win"], np.random.default_rng(SEED)
    tr_parts, te_parts = [], []
    for folder in sorted(d for d in glob.glob(os.path.join(args.cic_dir, "*")) if os.path.isdir(d)):
        tech = os.path.basename(folder)
        fam = family_of(tech)
        if fam not in ("DDoS", "DoS"):
            continue
        files = sorted(glob.glob(os.path.join(folder, "*.csv")))
        unused = files[cfg["files_per_tech"]:]
        if not unused:
            R(f"  skipped {tech}: no file left over for testing")
            continue
        for f in files[:cfg["files_per_tech"]]:
            d = read_rows(f, 0, cfg["rows_per_file"])
            if len(d):
                d["__tech"], d["__fam"], d["__fid"], d["__part"] = tech, fam, f, "train"
                tr_parts.append(d)
        for j in rng.choice(len(unused), min(len(unused), cfg["wf_test_files"]), replace=False):
            d = read_rows(unused[j], int(rng.integers(0, cfg["nat_offset"] + 1)), cfg["wf_chunk"])
            if len(d):
                d["__tech"], d["__fam"], d["__fid"], d["__part"] = tech, fam, unused[j], "test"
                te_parts.append(d)
        R(f"  {tech:26s} {fam:5s} train files {cfg['files_per_tech']}, test files {min(len(unused), cfg['wf_test_files'])}")
    raw = pd.concat(tr_parts + te_parts, ignore_index=True)
    meta = [c for c in raw.columns if c.startswith("__")]
    X, _ = to_feature_matrix(raw.drop(columns=meta))
    fid, fam, tech, part = raw["__fid"].values, raw["__fam"].values, raw["__tech"].values, raw["__part"].values
    y = (fam == "DoS").astype(int)
    cols = [c for c in WINDOW_STAT_COLS if c in X.columns]
    feats = {}
    for c in cols:
        v = X[c].values.astype(float)
        mean, std, rg, nun = (np.full(len(X), np.nan) for _ in range(4))
        for g in pd.unique(fid):
            ix = np.where(fid == g)[0]
            mean[ix], std[ix], rg[ix], nun[ix] = window_stats(v[ix], W)
        if c in DIVERSITY_COLS:
            feats[f"w{W}_{c}_std"], feats[f"w{W}_{c}_range"], feats[f"w{W}_{c}_nunique"] = std, rg, nun
        else:
            feats[f"w{W}_{c}_mean"], feats[f"w{W}_{c}_std"] = mean, std
    Xw = pd.DataFrame(feats, index=X.index)
    pos = pd.Series(np.zeros(len(X), dtype=int)).groupby(fid).cumcount().values
    h = pd.util.hash_pandas_object(X.fillna(-9.87654321e12), index=False).values
    tr = np.where(part == "train")[0]
    te = np.where((part == "test") & (pos >= W))[0]
    overlap = np.isin(h[te], h[tr])
    dup = pd.Series(h[te]).duplicated().values
    te = te[~overlap & ~dup]
    R(f"\nTrain rows {len(tr):,d} (DDoS {int(np.sum(y[tr] == 0)):,d}, DoS {int(np.sum(y[tr] == 1)):,d}); test rows {len(te):,d} after removing "
      f"burn-in rows, {int(overlap.sum()):,d} rows whose vector occurs in training, and {int(dup.sum()):,d} duplicates.")
    p_x = dict(params.get("XGBoost", DEFAULT_PARAMS["XGBoost"]))
    p_x["n_estimators"] = min(int(p_x.get("n_estimators", 300)), cfg["win_trees"])
    cnt = np.bincount(y[tr], minlength=2).astype(float)
    sw = (cnt.sum() / (2 * np.maximum(cnt, 1)))[y[tr]]
    variants = {"per-flow only": X, "window only": Xw, "per-flow + window": pd.concat([X, Xw], axis=1)}
    score = {}
    for name, Xv in variants.items():
        m = model_factories(2, {"XGBoost": p_x}, args.jobs, ["xgb"])["XGBoost"]()
        m.fit(Xv.iloc[tr], y[tr], sample_weight=sw)
        score[name] = m.predict_proba(Xv.iloc[te])[:, 1]
        R(f"    fitted {name}")
    yt, brng = y[te], np.random.default_rng(SEED + 5)
    B = min(cfg["boot"], 200)
    idxs = [brng.integers(0, len(te), len(te)) for _ in range(B)]
    rows = []
    for name, sc in score.items():
        auc = roc_auc_score(yt, sc)
        lo, hi = np.percentile([roc_auc_score(yt[i], sc[i]) for i in idxs if len(np.unique(yt[i])) == 2], [2.5, 97.5])
        rows.append(dict(variant=name, auc=f"{auc:.3f} [{lo:.3f}, {hi:.3f}]", balanced_accuracy=round(balanced_accuracy_score(yt, (sc > 0.5).astype(int)) * 100, 2)))
    R.table(pd.DataFrame(rows), "window_files_summary", "DDoS (0) vs DoS (1) on unseen files (brackets: 95% bootstrap over test rows):")
    base, withw = score["per-flow only"], score["per-flow + window"]
    d_ = [roc_auc_score(yt[i], withw[i]) - roc_auc_score(yt[i], base[i]) for i in idxs if len(np.unique(yt[i])) == 2]
    R(f"AUC gain from adding window features: {roc_auc_score(yt, withw) - roc_auc_score(yt, base):+.3f} (95% bootstrap range {np.percentile(d_, 2.5):+.3f} to {np.percentile(d_, 97.5):+.3f}).")
    t_rows = []
    for t in sorted(set(tech[te])):
        ix = np.where(tech[te] == t)[0]
        t_rows.append(dict(technique=t, test_rows=len(ix), correct_per_flow=round(float(np.mean((base[ix] > 0.5) == yt[ix])), 3),
                           correct_with_window=round(float(np.mean((withw[ix] > 0.5) == yt[ix])), 3)))
    R.table(pd.DataFrame(t_rows), "window_files_per_technique", "Fraction of unseen-file flows given the correct family (DDoS vs DoS) by technique:")
    R("Reading: if the AUC gain is near zero, the block-fold gain of cic_window came from capture-session fingerprints, not from source diversity; "
      "if it stays large on unseen files, window aggregates carry information that generalises.")



def stage_metrics_table(args, cfg):
    R = Report(os.path.join(args.out, "metrics_table"))
    R("Pooled out-of-fold metrics for every model (macro and weighted precision, recall, F1; MCC). Pooled over all folds, so values differ "
      "slightly from the mean-of-folds figures in cic_main and ton_main.")
    from sklearn.metrics import precision_recall_fscore_support
    for tag, prep, folder in [("cic", lambda: prepare_cic(args, cfg, R, "family"), "cic_main"), ("ton", lambda: prepare_ton(args, cfg, R), "ton_main")]:
        path = os.path.join(args.out, folder, "oof.pkl")
        if not os.path.exists(path):
            R(f"\n[{tag}] {path} not found; run {folder} first")
            continue
        o = pd.read_pickle(path)
        d = prep()
        _, _, ye, _, _ = split_eval(d, cfg)
        rows = []
        for model, p in o["oof"].items():
            mp, mr, mf, _ = precision_recall_fscore_support(ye, p, average="macro", zero_division=0)
            wp, wr, wf, _ = precision_recall_fscore_support(ye, p, average="weighted", zero_division=0)
            rows.append(dict(model=model, accuracy=round(accuracy_score(ye, p) * 100, 2), macro_precision=round(mp * 100, 2), macro_recall=round(mr * 100, 2),
                             macro_f1=round(mf * 100, 2), weighted_precision=round(wp * 100, 2), weighted_recall=round(wr * 100, 2),
                             weighted_f1=round(wf * 100, 2), mcc=round(matthews_corrcoef(ye, p), 3)))
        R.table(pd.DataFrame(rows).sort_values("macro_f1", ascending=False), f"metrics_{tag}", f"[{tag}] {len(ye):,d} pooled out-of-fold predictions (%):")


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def stage_review_extras(args, cfg):
    """Analyses requested in the pre-submission review: (1) TreeSHAP cost for LightGBM as well as XGBoost and RF,
    (2) per-instance deletion faithfulness, (3) repeated CV over extra seeds with Holm correction,
    (4) benign-vs-attack precision-recall curve and operating points from the cic_main out-of-fold scores."""
    R = Report(os.path.join(args.out, "review_extras"))
    R("Review extras: LightGBM TreeSHAP cost, per-instance deletion, multi-seed CV with Holm correction, benign PR curve", hardware_note(args.jobs))
    seeds = cfg.get("extra_seeds", [7, 21, 84])
    all_tests = []
    for tag, prep, pjson, benign in [("cic", lambda: prepare_cic(args, cfg, R, "family"), "tuned_params_cic.json", "Benign"),
                                     ("ton", lambda: prepare_ton(args, cfg, R), "tuned_params_ton.json", "normal")]:
        R(f"\n===== {tag} =====")
        params = load_params(os.path.join(args.out, pjson), R)
        d = prep()
        names = d["names"]
        _, Xe, ye, ge, folds = split_eval(d, cfg)
        tr, te = np.where(folds != 0)[0], np.where(folds == 0)[0]
        facs = model_factories(len(names), params, args.jobs, ["xgb", "rf", "lgbm"])
        fitted = {}
        for n, f in facs.items():
            m = f(); m.fit(Xe.iloc[tr], ye[tr]); fitted[n] = m
        xgb = fitted["XGBoost"]
        rng = np.random.default_rng(SEED)
        ex = rng.choice(te, size=min(cfg["shap_rows"], len(te)), replace=False)
        Xs = Xe.iloc[ex]

        # (1) explanation cost, same rows, all three tree ensembles
        cost = []
        for b in cfg["rf_shap_batches"]:
            batch = Xs.iloc[:b]
            row = dict(rows=len(batch))
            for n, m in fitted.items():
                if n == "RandomForest":
                    est, xin = m.named_steps["rf"], m.named_steps["imp"].transform(batch)
                    if row.get("_rf_skip"):
                        row[f"{n}_s"] = "skipped"; continue
                else:
                    est, xin = m, batch
                t0 = time.time(); shap.TreeExplainer(est).shap_values(xin); row[f"{n}_s"] = round(time.time() - t0, 3)
                if n == "RandomForest" and row[f"{n}_s"] / max(1, len(batch)) * max(cfg["rf_shap_batches"]) > cfg["rf_shap_max_sec"]:
                    row["_rf_skip"] = True
            row.pop("_rf_skip", None)
            if isinstance(row.get("LightGBM_s"), float):
                row["LightGBM_over_XGBoost"] = f"{row['LightGBM_s'] / max(row['XGBoost_s'], 1e-9):.1f}x"
            if isinstance(row.get("RandomForest_s"), float):
                row["RandomForest_over_XGBoost"] = f"{row['RandomForest_s'] / max(row['XGBoost_s'], 1e-9):.1f}x"
            cost.append(row)
        R.table(pd.DataFrame(cost), f"treeshap_cost_3models_{tag}", "Exact TreeSHAP wall-clock seconds on the same rows (tuned models):")
        for n in ["XGBoost", "LightGBM"]:
            if n in fitted:
                est = fitted[n]
                trees = est.get_booster().trees_to_dataframe() if n == "XGBoost" else est.booster_.trees_to_dataframe()
                depth_col = "depth" if "depth" in trees else None
                leaves = int((trees["Feature"] == "Leaf").sum()) if n == "XGBoost" else int(trees["split_feature"].isna().sum())
                ntree = trees["Tree"].nunique() if n == "XGBoost" else trees["tree_index"].nunique()
                R(f"  {n}: {ntree} trees, {leaves} leaves in total, {leaves / max(ntree, 1):.1f} leaves per tree"
                  + (f", max depth {int(trees[depth_col].max())}" if depth_col else ""))

        # (2) per-instance deletion: mask each row's OWN top-3 attributed features
        dl = stratified_cap(te, ye, cfg["inst_del_rows"])
        Xt, yt = Xe.iloc[dl].reset_index(drop=True), ye[dl]
        p0 = np.asarray(xgb.predict(Xt)).astype(int).ravel()
        sv = shap_3d(xgb, Xt)
        phi = sv[np.arange(len(Xt)), :, p0]
        rank = np.argsort(-np.abs(phi), axis=1)
        med = Xe.iloc[tr].median().values
        base_arr = Xt.values.astype(float)
        rng2 = np.random.default_rng(SEED + 5)
        res = []
        for k in [1, 3, 5]:
            top = rank[:, :k]
            rnd = np.argsort(rng2.random(base_arr.shape), axis=1)[:, :k]
            rows_i = np.repeat(np.arange(len(Xt)), k)
            for mode in ["missing", "train_median"]:
                A, B = base_arr.copy(), base_arr.copy()
                if mode == "missing":
                    A[rows_i, top.ravel()] = np.nan; B[rows_i, rnd.ravel()] = np.nan
                else:
                    A[rows_i, top.ravel()] = med[top.ravel()]; B[rows_i, rnd.ravel()] = med[rnd.ravel()]
                pm = np.asarray(xgb.predict(pd.DataFrame(A, columns=Xt.columns))).astype(int).ravel()
                pr_ = np.asarray(xgb.predict(pd.DataFrame(B, columns=Xt.columns))).astype(int).ravel()
                res.append(dict(k=k, replacement=mode, rows=len(Xt),
                                prediction_changed_own_topk_pct=round((pm != p0).mean() * 100, 2),
                                prediction_changed_random_k_pct=round((pr_ != p0).mean() * 100, 2),
                                accuracy_own_topk_masked=round(accuracy_score(yt, pm) * 100, 2),
                                accuracy_random_k_masked=round(accuracy_score(yt, pr_) * 100, 2),
                                accuracy_unmasked=round(accuracy_score(yt, p0) * 100, 2)))
        R.table(pd.DataFrame(res), f"per_instance_deletion_{tag}",
                "Per-instance deletion: each row's own top-k |SHAP| features (for its predicted class) replaced, vs k random features:")

        # (3) repeated grouped CV over extra seeds
        rows = []
        for sd in seeds:
            f_sd = group_folds(ye, ge, cfg["folds"], sd)
            for i in range(cfg["folds"]):
                a, b = np.where(f_sd != i)[0], np.where(f_sd == i)[0]
                for n, f in facs.items():
                    m = f(); m.fit(Xe.iloc[a], ye[a])
                    p = np.asarray(m.predict(Xe.iloc[b])).astype(int).ravel()
                    rows.append(dict(seed=sd, fold=i + 1, model=n, accuracy=accuracy_score(ye[b], p),
                                     macro_f1=f1_score(ye[b], p, average="macro", zero_division=0)))
            R(f"  seed {sd} done")
        ms = pd.DataFrame(rows)
        summ = ms.groupby("model").agg(accuracy_mean=("accuracy", "mean"), accuracy_sd=("accuracy", "std"),
                                       macro_f1_mean=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std")).reset_index()
        for c in summ.columns[1:]:
            summ[c] = (summ[c] * 100).round(2)
        R.table(summ, f"multiseed_summary_{tag}", f"Grouped {cfg['folds']}-fold CV repeated over seeds {seeds} ({len(seeds) * cfg['folds']} folds per model):")
        base = ms[ms.model == "XGBoost"].sort_values(["seed", "fold"])
        for other in [n for n in facs if n != "XGBoost"]:
            o = ms[ms.model == other].sort_values(["seed", "fold"])
            for metric in ["accuracy", "macro_f1"]:
                dlt = base[metric].values - o[metric].values
                _, p = nadeau_bengio(dlt, cfg["folds"])
                all_tests.append(dict(dataset=tag, comparison=f"XGBoost vs {other}", metric=metric,
                                      diff_pts=round(dlt.mean() * 100, 3), p=p))

        # (4) benign vs attack precision-recall from cic_main / ton_main out-of-fold scores
        folder = "cic_main" if tag == "cic" else "ton_main"
        path = os.path.join(args.out, folder, "oof.pkl")
        if os.path.exists(path):
            o = pd.read_pickle(path)
            prob, onames = o["proba"], list(o["names"])
            if prob is not None and benign in onames:
                yy = split_eval(prep(), cfg)[2]
                bi = onames.index(benign)
                yb = (yy != bi).astype(int)
                score = 1 - prob[:, bi]
                prec, rec, thr = precision_recall_curve(yb, score)
                fpr, tpr, _ = roc_curve(yb, score)
                ops = []
                for target in [0.90, 0.95, 0.98, 0.99]:
                    j = np.searchsorted(tpr, target, side="left")
                    ops.append(dict(attack_recall=target, benign_flagged_pct=round(float(fpr[min(j, len(fpr) - 1)]) * 100, 2)))
                R.table(pd.DataFrame(ops), f"benign_operating_points_{tag}",
                        f"Benign vs attack operating points ({folder} out-of-fold; PR-AUC {average_precision_score(yb, score):.4f}, "
                        f"benign share {100 * (1 - yb.mean()):.2f}%):")
                fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
                ax[0].plot(rec, prec); ax[0].set_xlabel("Attack recall"); ax[0].set_ylabel("Attack precision"); ax[0].set_title("Precision-recall")
                ax[1].plot(fpr, tpr); ax[1].set_xscale("log"); ax[1].set_xlabel("Benign flows flagged (log)"); ax[1].set_ylabel("Attack recall"); ax[1].set_title("ROC")
                fig.tight_layout(); fig.savefig(os.path.join(R.folder, f"benign_pr_roc_{tag}.png"), dpi=200); plt.close(fig)
        else:
            R(f"  {path} not found; run {folder} first for the benign operating-point analysis")

    if all_tests:
        t = pd.DataFrame(all_tests)
        t["p_holm"] = holm(t["p"].values)
        t["significant_after_holm"] = t["p_holm"] < 0.05
        t["p"] = t["p"].map(lambda v: f"{v:.3g}"); t["p_holm"] = t["p_holm"].map(lambda v: f"{v:.3g}")
        R.table(t, "multiseed_tests_holm", "Corrected resampled t-tests over all seeds and folds, with Holm-Bonferroni adjustment across every comparison:")


STAGES = {"manifest": stage_manifest, "check": stage_check, "corpus": stage_corpus, "cic_main": stage_cic_main, "cic_diag": stage_cic_diag,
          "cic_xai": stage_cic_xai, "ton_main": stage_ton_main, "ton_xai": stage_ton_xai, "neto": stage_neto, "kappa": stage_kappa,
          "cic_natural": stage_cic_natural, "cic_window": stage_cic_window, "cic_improve": stage_cic_improve, "cic_window_files": stage_cic_window_files, "metrics_table": stage_metrics_table, "cic_loto": stage_cic_loto,
          "cross_dataset": stage_cross_dataset, "generic": stage_generic, "xai_extra": stage_xai_extra, "mapping_eval": stage_mapping_eval, "review_extras": stage_review_extras}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=list(STAGES) + ["all"])
    ap.add_argument("--cic-dir", default=DEFAULT_CIC_DIR)
    ap.add_argument("--ton-file", default=DEFAULT_TON_FILE)
    ap.add_argument("--merged-dir", default=PATHS.get("merged_dir"))
    ap.add_argument("--ratings-dir", default=PATHS.get("ratings_dir"))
    ap.add_argument("--third-file", default=PATHS.get("third_file"), help="CSV of a third dataset (e.g. Edge-IIoTset) for --stage generic")
    ap.add_argument("--third-label", default=PATHS.get("third_label"), help="name of its label column")
    ap.add_argument("--third-drop", default=PATHS.get("third_drop"), help="extra comma-separated columns to drop")
    ap.add_argument("--third-benign", default=PATHS.get("third_benign"), help="name of its benign class (optional)")
    ap.add_argument("--third-name", default=PATHS.get("third_name") or "third")
    ap.add_argument("--out", default=PATHS.get("out") or "defence_results")
    ap.add_argument("--jobs", type=int, default=max(1, min(8, (os.cpu_count() or 4) - 1)),
                    help="threads per model (default: logical CPUs minus one, at most 8)")
    ap.add_argument("--models", default="xgb,rf,lgbm,lr,mlp")
    ap.add_argument("--quick", action="store_true", help="tiny samples for a fast smoke test")
    ap.add_argument("--no-cache", action="store_true")
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    args = ap.parse_args()
    args.models = [m.strip() for m in args.models.split(",") if m.strip()]
    if "xgb" not in args.models:
        args.models.insert(0, "xgb")
    cfg = QUICK if args.quick else FULL
    os.makedirs(args.out, exist_ok=True)
    order = ["corpus", "cic_main", "cic_diag", "cic_xai", "ton_main", "ton_xai"] if args.stage == "all" else [args.stage]
    for s in order:
        t0 = time.time()
        print(f"\n===== stage {s} =====")
        STAGES[s](args, cfg)
        print(f"===== stage {s} finished in {(time.time() - t0) / 60:.1f} min =====")


if __name__ == "__main__":
    main()
