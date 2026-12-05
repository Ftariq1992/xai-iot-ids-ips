# controlled_experiment.py
# PRE-DECLARED PROTOCOL. CONFIG is frozen to results_protocol/protocol.json on the first run.
# If CONFIG is changed later, the script stops. Changes need a new out_dir (new protocol version).
import os, json, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

CONFIG = {
    "raw_data": "cic_raw_sample.csv",        # from build_csv.py (capped, not deduplicated)
    "corpus_shares": "corpus_shares.csv",    # from count_corpus.py
    "label": "label",
    "file": "capture_file",
    "identifiers": ["ip_src", "ip_dst", "port_src", "port_dst", "timestamp"],
    "xgb": {"n_estimators": 500, "max_depth": 6, "learning_rate": 0.1,
            "subsample": 0.8, "tree_method": "hist", "n_jobs": 3},
    "tasks": ["8class", "merged7", "binary"],   # primary task: 8class
    "setups": ["A_raw_random", "B_dedup_random", "C_dedup_grouped_vec", "D_dedup_file"],
    "seeds": [42, 43, 44, 45, 46],               # split seed; model seed = same value
    "test_size": 0.2,
    "out_dir": "results_protocol",
}

# ---------- protocol freeze ----------
def freeze_protocol():
    os.makedirs(CONFIG["out_dir"], exist_ok=True)
    path = os.path.join(CONFIG["out_dir"], "protocol.json")
    current = json.dumps(CONFIG, sort_keys=True, indent=2)
    if os.path.exists(path):
        with open(path) as fh:
            if fh.read().strip() != current.strip():
                raise SystemExit("CONFIG differs from frozen protocol.json. "
                                 "Use a new out_dir for a new protocol version.")
        print("protocol.json matches frozen CONFIG.")
    else:
        with open(path, "w") as fh:
            fh.write(current)
        print("protocol.json frozen.")

# ---------- data ----------
def load(path):
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in CONFIG["identifiers"] if c in df.columns])
    y = df[CONFIG["label"]].astype(str).values
    files = df[CONFIG["file"]].astype(str).values
    X = (df.drop(columns=[CONFIG["label"], CONFIG["file"]])
           .apply(pd.to_numeric, errors="coerce")
           .reset_index(drop=True))
    return X, y, files   # NaN kept: XGBoost handles missing values natively

def dedup(X, y, files):
    tmp = pd.concat([X, pd.Series(y, name="_y")], axis=1)
    keep = ~tmp.duplicated().values
    return X[keep].reset_index(drop=True), y[keep], files[keep]

def vector_groups(X):
    return pd.util.hash_pandas_object(X.fillna(-999999), index=False).values

def drop_leaks(g, tr, te):
    """Test rows whose exact feature vector also occurs in training are removed."""
    return te[~np.isin(g[te], np.unique(g[tr]))]

# ---------- splits: always on the 8-class label, return (train_idx, test_idx, info) ----------
def split_random(X, y, files, s):
    tr, te = train_test_split(np.arange(len(y)), test_size=CONFIG["test_size"],
                              stratify=y, random_state=s)
    return tr, te, {}

def split_grouped_vector(X, y, files, s):
    g = vector_groups(X)
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=CONFIG["test_size"],
                                    random_state=s).split(X, y, groups=g))
    return tr, te, {}

def split_file(X, y, files, s):
    """Per class with >=2 files, ~20% of its files go to test (at least 1). Classes with
    a single file stay entirely in train and are reported as not testable."""
    rng = np.random.RandomState(s)
    g = vector_groups(X)
    test_files, not_testable = set(), []
    for lab in np.unique(y):
        fs = np.unique(files[y == lab])
        if len(fs) < 2:
            not_testable.append(lab)
            continue
        k = max(1, int(round(len(fs) * CONFIG["test_size"])))
        test_files.update(rng.choice(fs, size=k, replace=False))
    is_test = np.isin(files, list(test_files))
    tr = np.where(~is_test)[0]
    te = drop_leaks(g, tr, np.where(is_test)[0])
    return tr, te, {"test_files": sorted(test_files), "not_testable": not_testable}

# ---------- tasks and corpus shares ----------
def task_map(y, task):
    if task == "8class":
        return y
    if task == "merged7":
        return np.where(np.isin(y, ["DDoS", "DoS"]), "Volumetric", y)
    if task == "binary":
        return np.where(y == "Benign", "Benign", "Attack")
    raise ValueError(task)

def task_shares(shares, task):
    out = {}
    for c, v in shares.items():
        if task == "8class":
            key = c
        elif task == "merged7":
            key = "Volumetric" if c in ("DDoS", "DoS") else c
        else:
            key = "Benign" if c == "Benign" else "Attack"
        out[key] = out.get(key, 0.0) + v
    return out

# ---------- train and evaluate ----------
def evaluate(X, y_task, tr, te, seed, shares_task):
    le = LabelEncoder().fit(y_task[tr])
    keep = np.isin(y_task[te], le.classes_)
    dropped = int((~keep).sum())          # test rows whose class never appears in train
    te = te[keep]

    model = XGBClassifier(**CONFIG["xgb"], random_state=seed)
    model.fit(X.iloc[tr], le.transform(y_task[tr]))
    yt = y_task[te]
    pred = le.inverse_transform(model.predict(X.iloc[te]))

    classes = list(np.unique(yt))
    rec = {c: float((pred[yt == c] == c).mean()) for c in classes}
    support = {c: int((yt == c).sum()) for c in classes}

    total_share = sum(shares_task.values())
    tested_share = sum(shares_task.get(c, 0.0) for c in classes)
    corpus_acc = sum(shares_task.get(c, 0.0) * rec[c] for c in classes) / tested_share

    metrics = dict(
        n_train=len(tr), n_test=len(te), dropped_from_test=dropped,
        accuracy=accuracy_score(yt, pred),
        balanced_acc=float(np.mean(list(rec.values()))),
        corpus_weighted_acc=corpus_acc,
        coverage=tested_share / total_share,   # share of corpus covered by tested classes
        macro_f1=f1_score(yt, pred, labels=classes, average="macro", zero_division=0),
        mcc=matthews_corrcoef(yt, pred),
    )
    recall_rows = [dict(label=c, recall=rec[c], support=support[c]) for c in classes]
    return metrics, recall_rows

# ---------- main ----------
if __name__ == "__main__":
    freeze_protocol()
    out = CONFIG["out_dir"]
    os.makedirs(os.path.join(out, "splits"), exist_ok=True)

    shares = pd.read_csv(CONFIG["corpus_shares"]).set_index("label")["share"].to_dict()

    X_a, y_a, f_a = load(CONFIG["raw_data"])
    X_b, y_b, f_b = dedup(X_a, y_a, f_a)
    print(f"raw rows {len(y_a)}, dedup rows {len(y_b)}")

    setups = {
        "A_raw_random":        (X_a, y_a, f_a, split_random),
        "B_dedup_random":      (X_b, y_b, f_b, split_random),
        "C_dedup_grouped_vec": (X_b, y_b, f_b, split_grouped_vector),
        "D_dedup_file":        (X_b, y_b, f_b, split_file),
    }

    metric_rows, recall_rows = [], []
    for name in CONFIG["setups"]:
        X, y, files, splitter = setups[name]
        for s in CONFIG["seeds"]:
            tr, te, info = splitter(X, y, files, s)
            not_testable = ",".join(info.get("not_testable", []))
            if "test_files" in info:
                pd.DataFrame({"test_file": info["test_files"]}).to_csv(
                    os.path.join(out, "splits", f"{name}_seed{s}_test_files.csv"), index=False)
            for task in CONFIG["tasks"]:
                y_task = task_map(y, task)
                m, rec = evaluate(X, y_task, tr, te, s, task_shares(shares, task))
                m.update(task=task, setup=name, seed=s, not_testable=not_testable)
                metric_rows.append(m)
                for r in rec:
                    r.update(task=task, setup=name, seed=s)
                recall_rows.extend(rec)
                print(f"{task:8s} {name:22s} seed={s} acc={m['accuracy']:.4f} "
                      f"corpus_acc={m['corpus_weighted_acc']:.4f} "
                      f"n_test={m['n_test']} dropped={m['dropped_from_test']}")

    mdf = pd.DataFrame(metric_rows)
    rdf = pd.DataFrame(recall_rows)
    mdf.to_csv(os.path.join(out, "metrics_per_run.csv"), index=False)
    rdf.to_csv(os.path.join(out, "per_class_recall_per_run.csv"), index=False)

    cols = ["accuracy", "corpus_weighted_acc", "balanced_acc", "macro_f1", "mcc", "coverage"]
    summary = mdf.groupby(["task", "setup"])[cols].agg(["mean", "std"]).round(4)
    summary.to_csv(os.path.join(out, "summary.csv"))
    print("\nSUMMARY (mean, std over split seeds; model seed = split seed):")
    print(summary.to_string())

    print("\nTEST SIZE AND DROPS (mean over seeds):")
    print(mdf.groupby(["task", "setup"])[["n_test", "dropped_from_test"]].mean().round(0).to_string())

    rec_sum = (rdf.groupby(["task", "setup", "label"])
               .agg(recall_mean=("recall", "mean"), recall_std=("recall", "std"),
                    support_mean=("support", "mean"))
               .round(4))
    rec_sum.to_csv(os.path.join(out, "per_class_recall_summary.csv"))
    print("\nPER-CLASS RECALL (mean over seeds):")
    print(rec_sum.to_string())

    print("\nNOT TESTABLE (single-file classes under file split):")
    print(mdf.loc[mdf.setup == "D_dedup_file", ["task", "seed", "not_testable"]]
          .drop_duplicates(subset=["not_testable"]).to_string(index=False))

    print(f"\nSaved to ./{out}/")