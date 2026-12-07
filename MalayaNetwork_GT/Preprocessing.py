
from __future__ import annotations

import argparse
import hashlib
import glob
import json
import pickle
import platform
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy.stats import wasserstein_distance

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    HAS_MATPLOTLIB = True
except ImportError:
    plt = None
    patches = None
    HAS_MATPLOTLIB = False


# ---------------------------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------------------------
SEED = 42
N_QUBITS = 7
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15
TRAIN_FRACTION = 1.0 - VAL_FRACTION - TEST_FRACTION
TIMESTAMP_PARSE_THRESHOLD = 0.95
# Baseline settings. The code exposes these as options; it does not call them optimal.
CLIP_LOWER_QUANTILE = 0.0
CLIP_UPPER_QUANTILE = 1.0
MAX_TRAIN_PER_CLASS = 256  # Exact per-class budget; 0 explicitly retains all rows.

# Whole CSV captures assigned to the recurrent Task 6 experience. The latest
# captures are selected using each CSV's parsed flow timestamps. For a fully
# audited study, inspect capture_file_audit.csv and, if needed, explicitly
# populate CAPTURE_ORDER_OVERRIDE below (earliest to latest).
REVISIT_CAPTURE_COUNTS = {"Bittorrent": 2, "Webex": 1}
TIMESTAMP_FORMAT = None
SOURCE_TIMEZONE = "Asia/Kuala_Lumpur"
SCALE_FLOOR = 0.1
NEGATIVE_IAT_POLICY = "keep"
IAT_MIN_FEATURES = ("flow_iat_min", "fwd_iat_min", "bwd_iat_min")
MIN_EVAL_GROUPS = 30
CAPTURE_ORDER_OVERRIDE: Dict[str, List[str]] = {
    # Example, if timestamp parsing cannot establish the true order:
    # "Bittorrent": ["Bittorent_4G_Nightime1.csv", ...],
    # "Webex": ["Webex_5G_Daytime1.csv", ...],
}

ALL_FEATURES = [
    "src_ip", "dst_ip", "src_port", "dst_port", "protocol", "timestamp", "flow_duration",
    "flow_byts_s", "flow_pkts_s", "fwd_pkts_s", "bwd_pkts_s", "tot_fwd_pkts", "tot_bwd_pkts",
    "totlen_fwd_pkts", "totlen_bwd_pkts", "fwd_pkt_len_max", "fwd_pkt_len_min", "fwd_pkt_len_mean",
    "fwd_pkt_len_std", "bwd_pkt_len_max", "bwd_pkt_len_min", "bwd_pkt_len_mean", "bwd_pkt_len_std",
    "pkt_len_max", "pkt_len_min", "pkt_len_mean", "pkt_len_std", "pkt_len_var", "fwd_header_len",
    "bwd_header_len", "fwd_seg_size_min", "fwd_act_data_pkts", "flow_iat_mean", "flow_iat_max",
    "flow_iat_min", "flow_iat_std", "fwd_iat_tot", "fwd_iat_max", "fwd_iat_min", "fwd_iat_mean",
    "fwd_iat_std", "bwd_iat_tot", "bwd_iat_max", "bwd_iat_min", "bwd_iat_mean", "bwd_iat_std",
    "fwd_psh_flags", "bwd_psh_flags", "fwd_urg_flags", "bwd_urg_flags", "fin_flag_cnt", "syn_flag_cnt",
    "rst_flag_cnt", "psh_flag_cnt", "ack_flag_cnt", "urg_flag_cnt", "ece_flag_cnt", "down_up_ratio",
    "pkt_size_avg", "init_fwd_win_byts", "init_bwd_win_byts", "active_max", "active_min", "active_mean",
    "active_std", "idle_max", "idle_min", "idle_mean", "idle_std", "fwd_byts_b_avg", "fwd_pkts_b_avg",
    "bwd_byts_b_avg", "bwd_pkts_b_avg", "fwd_blk_rate_avg", "bwd_blk_rate_avg", "fwd_seg_size_avg",
    "bwd_seg_size_avg", "cwr_flag_count", "subflow_fwd_pkts", "subflow_bwd_pkts", "subflow_fwd_byts",
    "subflow_bwd_byts",
]

# IPs, ports, protocol, and timestamp are not fed to the model in the primary
# experiment. Protocol should also be evaluated as an ablation because it can
# be a legitimate traffic-classification feature.
INCLUDE_PROTOCOL = False
INCLUDE_PORTS = False
DROPPED_FEATURES: List[str] = []
BEHAVIOR_FEATURES: List[str] = []


def configure_feature_set(include_protocol: bool = False, include_ports: bool = False) -> None:
    """Select the primary behavior features or a declared feature ablation."""
    global INCLUDE_PROTOCOL, INCLUDE_PORTS, DROPPED_FEATURES, BEHAVIOR_FEATURES
    INCLUDE_PROTOCOL = bool(include_protocol)
    INCLUDE_PORTS = bool(include_ports)
    dropped = ["src_ip", "dst_ip", "timestamp"]
    if not INCLUDE_PORTS:
        dropped.extend(["src_port", "dst_port"])
    if not INCLUDE_PROTOCOL:
        dropped.append("protocol")
    DROPPED_FEATURES = dropped
    BEHAVIOR_FEATURES = [column for column in ALL_FEATURES if column not in DROPPED_FEATURES]


configure_feature_set()

FILE_REGISTRY: Dict[str, List[str]] = {
    "Bittorrent": [
        "Bittorent_4G_Nightime1.csv", "Bittorent_5G_Daytime1.csv", "Bittorent_5G_Nightime1.csv",
        "Bittorent_HomeBroadband_Nightime1.csv", "Bittorent_PublicWifi_Nightime1.csv",
    ],
    "ChromeRDP": [
        "ChromeRDP_5G_Daytime1.csv", "ChromeRDP_Campus_Daytime1.csv", "ChromeRDP_PublicWifi_Nightime1.csv",
    ],
    "Discord": [
        "Discord_5G_Daytime1.csv", "Discord_Campus_Daytime1.csv", "Discord_PublicWifi_Nightime1.csv",
    ],
    "EA Origin": [
        "EAOrigin_5G_Daytime1.csv", "EAOrigin_5G_Daytime2.csv", "EAOrigin_Campus_Daytime1.csv",
        "EAOrigin_HomeBroadband_Nighttime1.csv",
    ],
    "Microsoft Teams": ["MicrosoftTeams_5G_Daytime1.csv", "MicrosoftTeams_Campus_Daytime1.csv"],
    "Slack": ["Slack_5G_Daytime1.csv", "Slack_Campus_Daytime1.csv"],
    "Steam": [
        "Steam_5G_Daytime1.csv", "Steam_Campus_Daytime1.csv", "Steam_HomeBroadband_Nightime1.csv",
        "Steam_PublicWiFi_Nightime1.csv",
    ],
    "Teamviewer": ["Teamviewer_5G_Daytime1.csv", "Teamviewer_HomeBroadband_Daytime1.csv"],
    "Webex": ["Webex_5G_Daytime1.csv", "Webex_Campus_Daytime1.csv", "Webex_HomeBroadband_Daytime1.csv"],
    "Zoom": ["Zoom_5G_Daytime1.csv", "Zoom_Campus_Daytime1.csv", "Zoom_HomeBroadband_Nightime1.csv"],
}

TASK_REGISTRY: Dict[str, Tuple[str, str]] = {
    "Task1_Zoom_vs_Discord": ("Zoom", "Discord"),
    "Task2_Bittorrent_vs_Steam": ("Bittorrent", "Steam"),
    "Task3_Webex_vs_Teams": ("Webex", "Microsoft Teams"),
    "Task4_Slack_vs_ChromeRDP": ("Slack", "ChromeRDP"),
    "Task5_EAOrigin_vs_Teamviewer": ("EA Origin", "Teamviewer"),
    "Task6_Bittorrent_vs_Webex": ("Bittorrent", "Webex"),
}

RESERVED = {
    "_source_file", "_row_id", "_flow_uuid", "_original_class", "_parsed_time", "_local_label",
    "_service_id", "_task_id", "_partition", "_capture_start", "_timestamp_parse_rate",
    "_feature_hash", "_split_order", "_environment", "_time_window", "_capture_end",
}


# ---------------------------------------------------------------------------
# Loading and capture ordering
# ---------------------------------------------------------------------------
def normalize_column_name(value: Any) -> str:
    text = str(value).strip().lower()
    text = text.replace(" ", "_").replace("/", "_").replace("-", "_").replace(".", "_")
    text = text.replace("(", "").replace(")", "")
    return re.sub(r"_+", "_", text).strip("_")


def parse_timestamp(series: pd.Series) -> pd.Series:
    """Parse documented formats; ambiguous dates require --timestamp-format.
    Naive wall times are localized to the declared source timezone.
    Epoch values are absolute UTC; explicit offsets are honored.
    """
    from datetime import datetime
    numeric = pd.to_numeric(series, errors="coerce")
    if TIMESTAMP_FORMAT is None and len(series) and numeric.notna().mean() > 0.8:
        median = float(numeric.dropna().abs().median())
        for threshold, unit in ((1e17, "ns"), (1e14, "us"), (1e11, "ms"), (1e9, "s")):
            if median >= threshold:
                return pd.to_datetime(numeric, unit=unit, errors="coerce", utc=True).dt.tz_convert(None)
    formats = [TIMESTAMP_FORMAT] if TIMESTAMP_FORMAT else [
        "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M:%S.%f",
        "%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%dT%H:%M:%S.%f%z",
        "%Y-%m-%d %H:%M:%S%z", "%Y-%m-%d %H:%M:%S.%f%z",
    ]
    parsed = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    for fmt in formats:
        pending = parsed.isna() & series.notna()
        if not pending.any():
            break
        vals = pd.to_datetime(series[pending], format=fmt, errors="coerce", utc=("%z" in fmt))
        if "%z" in fmt:
            vals = vals.dt.tz_convert(None)
        else:
            vals = vals.dt.tz_localize(SOURCE_TIMEZONE, ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC").dt.tz_localize(None)
        parsed.loc[pending] = vals
    return parsed


def behavior_fingerprints(frame: pd.DataFrame) -> List[str]:
    """Stable SHA-256 fingerprints of the ordered numeric behavior features."""
    base_features = [c for c in ALL_FEATURES if c not in {"src_ip", "dst_ip", "src_port", "dst_port", "protocol", "timestamp"}]
    values = frame.reindex(columns=base_features).copy()
    for column in base_features:
        values[column] = pd.to_numeric(values[column], errors="coerce")
    matrix = values.replace([np.inf, -np.inf], np.nan).to_numpy(dtype="<f8", copy=True)
    # Canonicalize NaNs and signed zero so equivalent numeric rows hash alike.
    matrix[np.isnan(matrix)] = np.nan
    matrix[matrix == 0.0] = 0.0
    return [hashlib.sha256(row.tobytes(order="C")).hexdigest() for row in matrix]


def find_unique_csv(input_dir: Path, basename: str) -> Path:
    matches = sorted(Path(p) for p in glob.glob(str(input_dir / "**" / basename), recursive=True))
    if not matches:
        raise FileNotFoundError(f"Required CSV not found below {input_dir}: {basename}")
    if len(matches) > 1:
        raise RuntimeError(f"More than one file is named {basename}; remove ambiguity or edit FILE_REGISTRY:\n" +
                           "\n".join(str(p) for p in matches))
    return matches[0]


def sha256_file(path: Path, chunk_bytes: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def infer_capture_context(filename: str) -> Tuple[str, str]:
    """Parse only the environment/time tokens already encoded in capture names."""
    name = filename.lower()
    environment = "Unknown"
    for token, label in (
        ("homebroadband", "HomeBroadband"),
        ("publicwifi", "PublicWiFi"),
        ("campus", "Campus"),
        ("4g", "4G"),
        ("5g", "5G"),
    ):
        if token in name:
            environment = label
            break
    if "night" in name:
        time_window = "Night"
    elif "day" in name:
        time_window = "Day"
    else:
        time_window = "Unknown"
    return environment, time_window


def load_captures(input_dir: Path) -> Tuple[Dict[str, Dict[str, pd.DataFrame]], pd.DataFrame, pd.DataFrame]:
    captures: Dict[str, Dict[str, pd.DataFrame]] = {}
    audit_rows: List[Dict[str, Any]] = []
    quality_rows: List[Dict[str, Any]] = []
    for class_name, file_names in FILE_REGISTRY.items():
        captures[class_name] = {}
        for basename in file_names:
            path = find_unique_csv(input_dir, basename)
            frame = pd.read_csv(path, low_memory=False)
            frame.columns = [normalize_column_name(c) for c in frame.columns]
            if frame.empty:
                raise ValueError(f"Empty capture: {basename}")
            if frame.columns.duplicated().any():
                duplicates = frame.columns[frame.columns.duplicated()].tolist()
                raise ValueError(f"Duplicate columns after normalization in {basename}: {duplicates}")
            missing = sorted(set(BEHAVIOR_FEATURES) - set(frame.columns))
            if missing:
                raise ValueError(f"{basename} is missing model features: {missing}")
            collision = RESERVED.intersection(frame.columns)
            if collision:
                raise ValueError(f"Source file {basename} contains reserved columns: {sorted(collision)}")

            frame["_row_id"] = np.arange(len(frame), dtype=np.int64)
            frame["_flow_uuid"] = basename + "::" + frame["_row_id"].astype(str)
            frame["_source_file"] = basename
            frame["_original_class"] = class_name
            environment, time_window = infer_capture_context(basename)
            frame["_environment"] = environment
            frame["_time_window"] = time_window

            for column in BEHAVIOR_FEATURES:
                raw = frame[column]
                numeric = pd.to_numeric(raw, errors="coerce")
                infinite = np.isinf(numeric.to_numpy(dtype=np.float64, na_value=np.nan))
                quality_rows.append({
                    "class": class_name,
                    "source_file": basename,
                    "feature": column,
                    "row_count": int(len(frame)),
                    "missing_or_non_numeric": int(numeric.isna().sum()),
                    "missing_or_non_numeric_rate": float(numeric.isna().mean()) if len(frame) else 0.0,
                    "non_numeric_nonmissing": int((raw.notna() & numeric.isna()).sum()),
                    "infinite": int(infinite.sum()),
                    "negative_finite": int(((numeric < 0) & np.isfinite(numeric)).sum()),
                    "zero": int((numeric == 0).sum()),
                })
            if "timestamp" in frame.columns:
                frame["_parsed_time"] = parse_timestamp(frame["timestamp"])
            else:
                frame["_parsed_time"] = pd.NaT

            # Fingerprint the numeric model features before splitting. This is
            # for leakage auditing only; identical feature rows are not
            # automatically removed because repeated behavior can be genuine.
            frame["_feature_hash"] = behavior_fingerprints(frame)

            parse_rate = float(frame["_parsed_time"].notna().mean()) if len(frame) else 0.0
            capture_start = frame["_parsed_time"].min() if parse_rate > 0 else pd.NaT
            capture_end = frame["_parsed_time"].max() if parse_rate > 0 else pd.NaT
            frame["_capture_start"] = capture_start
            frame["_capture_end"] = capture_end
            frame["_timestamp_parse_rate"] = parse_rate
            frame = frame[[c for c in frame.columns if c in BEHAVIOR_FEATURES or c in RESERVED]].copy()
            captures[class_name][basename] = frame
            audit_rows.append({
                "class": class_name,
                "source_file": basename,
                "sha256": sha256_file(path),
                "environment_from_filename": environment,
                "time_window_from_filename": time_window,
                "rows": len(frame),
                "timestamp_parse_rate": parse_rate,
                "capture_start": capture_start.isoformat() if pd.notna(capture_start) else "",
                "capture_end": capture_end.isoformat() if pd.notna(capture_end) else "",
            })
            print(f"Loaded {basename}: {len(frame):,} flows; timestamp parse rate {parse_rate:.1%}")
    return captures, pd.DataFrame(audit_rows), pd.DataFrame(quality_rows)


def ordered_capture_names(class_name: str, frames: Dict[str, pd.DataFrame]) -> List[str]:
    names = list(frames)
    override = CAPTURE_ORDER_OVERRIDE.get(class_name)
    if override:
        if len(override) != len(set(override)):
            raise ValueError(f"CAPTURE_ORDER_OVERRIDE[{class_name!r}] contains duplicate filenames.")
        if set(override) != set(FILE_REGISTRY[class_name]) or not set(names).issubset(set(override)):
            raise ValueError(f"CAPTURE_ORDER_OVERRIDE[{class_name!r}] is missing one or more captures.")
        return [name for name in override if name in frames]

    bad = [n for n in names if float(frames[n]["_timestamp_parse_rate"].iloc[0]) < TIMESTAMP_PARSE_THRESHOLD
           or pd.isna(frames[n]["_capture_start"].iloc[0])]
    if bad:
        raise ValueError(
            f"Cannot establish capture chronology for {class_name}: {bad}. "
            "Check timestamp parsing, then set CAPTURE_ORDER_OVERRIDE in earliest-to-latest order."
        )
    starts = {n: pd.Timestamp(frames[n]["_capture_start"].iloc[0]) for n in names}
    if len(set(starts.values())) != len(starts):
        raise ValueError(
            f"Capture start times tie for {class_name}. Set CAPTURE_ORDER_OVERRIDE explicitly "
            "after checking the collection records."
        )
    return sorted(names, key=lambda n: starts[n])


# ---------------------------------------------------------------------------
# Sequential task construction: repeated classes revisit via whole captures
# ---------------------------------------------------------------------------
def class_task_occurrences() -> Dict[str, List[str]]:
    occurrences = {name: [] for name in FILE_REGISTRY}
    for task_name, (class0, class1) in TASK_REGISTRY.items():
        for name in (class0, class1):
            occurrences[name].append(task_name)
    return occurrences


def build_tasks(captures: Dict[str, Dict[str, pd.DataFrame]]) -> List[Tuple[str, pd.DataFrame]]:
    occurrences = class_task_occurrences()
    class_task_frames: Dict[str, Dict[str, List[pd.DataFrame]]] = {}

    for class_name, file_frames in captures.items():
        task_names = occurrences[class_name]
        class_task_frames[class_name] = {name: [] for name in task_names}
        if len(task_names) == 1:
            class_task_frames[class_name][task_names[0]] = [f.copy() for f in file_frames.values()]
            continue
        if len(task_names) != 2:
            raise NotImplementedError(f"Expected one or two task appearances for {class_name}.")

        chronological_files = ordered_capture_names(class_name, file_frames)
        revisit_count = REVISIT_CAPTURE_COUNTS[class_name]
        if not 1 <= revisit_count < len(chronological_files):
            raise ValueError(
                f"{class_name} has {len(chronological_files)} captures but needs more than "
                f"revisit_count={revisit_count}. Reduce that setting."
            )
        earlier = chronological_files[:-revisit_count]
        revisit = chronological_files[-revisit_count:]
        old_end = max(file_frames[n]["_capture_end"].iloc[0] for n in earlier)
        new_start = min(file_frames[n]["_capture_start"].iloc[0] for n in revisit)
        if pd.isna(old_end) or pd.isna(new_start) or old_end >= new_start:
            print(f"[WARNING] {class_name}: earlier/latest capture timestamp intervals overlap or are unknown. "
                  "Do not claim strictly later recurrence.")
        class_task_frames[class_name][task_names[0]] = [file_frames[n].copy() for n in earlier]
        class_task_frames[class_name][task_names[1]] = [file_frames[n].copy() for n in revisit]
        print(f"Capture-level revisit for {class_name}: {earlier} -> {task_names[0]}; "
              f"{revisit} -> {task_names[1]}")

    class_to_id = {name: idx for idx, name in enumerate(FILE_REGISTRY.keys())}
    tasks: List[Tuple[str, pd.DataFrame]] = []
    for task_name, (class0, class1) in TASK_REGISTRY.items():
        pieces: List[pd.DataFrame] = []
        for local_label, class_name in ((0, class0), (1, class1)):
            for capture in class_task_frames[class_name][task_name]:
                part = capture.copy()
                part["_local_label"] = local_label
                part["_service_id"] = class_to_id[class_name]
                part["_task_id"] = task_name
                pieces.append(part)
        task = pd.concat(pieces, ignore_index=True)
        if set(task["_local_label"].unique()) != {0, 1}:
            raise ValueError(f"{task_name} does not contain both configured classes.")
        tasks.append((task_name, task))
        print(f"{task_name}: {len(task):,} flows; {class0}={int((task['_local_label']==0).sum()):,}; "
              f"{class1}={int((task['_local_label']==1).sum()):,}")

    all_ids = pd.concat([frame["_flow_uuid"] for _, frame in tasks], ignore_index=True)
    if all_ids.duplicated().any():
        raise RuntimeError("A physical flow was assigned to more than one task.")
    return tasks


# ---------------------------------------------------------------------------
# Split policies
# ---------------------------------------------------------------------------
def sort_flows(frame: pd.DataFrame, allow_row_order_fallback: bool = False) -> Tuple[pd.DataFrame, str]:
    per_file_rates = frame.groupby("_source_file", sort=False)["_timestamp_parse_rate"].first()
    all_times_valid = bool(frame["_parsed_time"].notna().all())
    reliable = (not per_file_rates.empty and
                bool((per_file_rates >= TIMESTAMP_PARSE_THRESHOLD).all()) and all_times_valid)
    if reliable:
        return frame.sort_values(["_parsed_time", "_source_file", "_row_id"], kind="mergesort"), "timestamp"
    if not allow_row_order_fallback:
        bad = per_file_rates[per_file_rates < TIMESTAMP_PARSE_THRESHOLD].index.tolist()
        raise ValueError(
            "Cannot make a defensible chronological split. Missing/unreliable timestamps; required complete parsing "
            f"{TIMESTAMP_PARSE_THRESHOLD:.0%} for {bad or 'some rows'}. Correct timestamp parsing "
            "or explicitly pass --allow-row-order-fallback and report that limitation."
        )
    return frame.sort_values(["_source_file", "_row_id"], kind="mergesort"), "row_order_fallback"


def three_way_chronological(frame: pd.DataFrame, train_fraction: float = TRAIN_FRACTION,
                            val_fraction: float = VAL_FRACTION,
                            allow_row_order_fallback: bool = False) -> Dict[str, pd.DataFrame]:
    ordered, order_source = sort_flows(frame, allow_row_order_fallback)
    n = len(ordered)
    if n < 3:
        raise ValueError(f"Capture {frame['_source_file'].iloc[0]} has only {n} flows; need >=3 to split.")
    n_train = max(1, int(np.floor(n * train_fraction)))
    n_val = max(1, int(np.floor(n * val_fraction)))
    if n_train + n_val >= n:
        n_train = n - 2
        n_val = 1
    splits = {
        "train": ordered.iloc[:n_train].copy(),
        "validation": ordered.iloc[n_train:n_train + n_val].copy(),
        "test": ordered.iloc[n_train + n_val:].copy(),
    }
    for split in splits.values():
        split["_split_order"] = order_source
    return splits


def split_chronological(task: pd.DataFrame, allow_row_order_fallback: bool = False) -> Dict[str, pd.DataFrame]:
    parts = {name: [] for name in ("train", "validation", "test")}
    for _, capture in task.groupby("_source_file", sort=False):
        for split_name, split in three_way_chronological(
            capture, allow_row_order_fallback=allow_row_order_fallback
        ).items():
            split["_partition"] = split_name
            parts[split_name].append(split)
    return {name: pd.concat(values, ignore_index=True) for name, values in parts.items()}


def split_group_disjoint(task_frames: List[Tuple[str, pd.DataFrame]], seed: int,
                         train_budget: int = MAX_TRAIN_PER_CLASS,
                         min_eval_groups: int = 30) -> Dict[str, Dict[str, pd.DataFrame]]:
    """Offline split by global raw fingerprint, targeting GROUP proportions first.

    Counts are per task/local class. Shared fingerprints are allocated once across
    all strata; single-stratum groups fill remaining group quotas. Flow counts
    are a secondary objective, never a substitute for evaluation diversity.
    Large groups are indivisible, so exact 70/15/15 flow ratios are not guaranteed.
    """
    if min_eval_groups < 1:
        raise ValueError("min_eval_groups must be positive")
    combined = pd.concat([frame for _, frame in task_frames], ignore_index=True)
    strata = sorted(set(zip(combined['_task_id'], combined['_local_label'])))
    ix = {key: i for i, key in enumerate(strata)}
    vectors = {}
    for (h, task, label), count in combined.groupby(
            ['_feature_hash', '_task_id', '_local_label'], sort=False).size().items():
        vectors.setdefault(h, np.zeros(len(strata), dtype=np.int64))[ix[task, label]] = count
    keys = sorted(vectors)
    counts = np.stack([vectors[h] for h in keys])
    present = counts > 0
    group_totals = present.sum(axis=0)
    row_totals = counts.sum(axis=0)
    proportions = np.array([TRAIN_FRACTION, VAL_FRACTION, TEST_FRACTION])
    minimum = np.array([max(1, train_budget), min_eval_groups, min_eval_groups])
    quotas = np.zeros((3, len(strata)), dtype=np.int64)
    for j, total in enumerate(group_totals):
        if total < minimum.sum():
            raise ValueError(f'{strata[j]}: {total} distinct raw fingerprints; need at least {minimum.sum()} for the specified train/evaluation group budgets. Reduce a common budget or collect more data.')
        ideal = proportions * total
        q = np.maximum(np.floor(ideal).astype(int), minimum)
        while q.sum() > total:
            options = np.flatnonzero(q > minimum)
            k = options[np.argmax((q - ideal)[options])]; q[k] -= 1
        while q.sum() < total:
            q[np.argmax(ideal - q)] += 1
        quotas[:, j] = q
    row_targets = proportions[:, None] * row_totals
    group_assigned = np.zeros_like(quotas)
    row_assigned = np.zeros_like(quotas)
    partition = np.full(len(keys), -1, dtype=np.int8)
    rng = np.random.default_rng(seed)
    tie = rng.random(len(keys))
    split_tie = rng.random((len(keys), 3))
    def assign(i, k):
        partition[i] = k
        group_assigned[k] += present[i]
        row_assigned[k] += counts[i]
    # Shared fingerprints are coupled constraints; put most constrained first.
    shared = np.flatnonzero(present.sum(axis=1) > 1)
    shared = sorted(shared, key=lambda i: (-int(present[i].sum()), -float(np.max(counts[i]/row_totals)), tie[i]))
    for i in shared:
        j = np.flatnonzero(present[i])
        def cost(k):
            # Penalize exceeding a quota; prioritize relative group deficits.
            overflow = np.maximum(group_assigned[k,j] + 1 - quotas[k,j], 0).sum()
            deficit = ((quotas[k,j]-group_assigned[k,j])/np.maximum(quotas[k,j],1)).sum()
            # Incremental normalized squared flow error, secondary.
            delta = np.sum(((row_assigned[k,j]+counts[i,j]-row_targets[k,j])/row_totals[j])**2 - ((row_assigned[k,j]-row_targets[k,j])/row_totals[j])**2)
            return (overflow, -float(deficit) + 0.15*float(delta), split_tie[i,k])
        assign(i, min(range(3), key=cost))
    single = np.flatnonzero(present.sum(axis=1) == 1)
    for j in range(len(strata)):
        ids = single[present[single,j]]
        # Shared groups may already exceed a quota. Reconcile quotas while
        # preserving all minimum group constraints if mathematically possible.
        lower = np.maximum(minimum, group_assigned[:,j])
        if lower.sum() > group_totals[j]:
            raise ValueError(f'Shared fingerprint allocation leaves insufficient group coverage in {strata[j]}; try another split seed or redesign.')
        q = np.maximum(quotas[:,j], lower)
        while q.sum() > group_totals[j]:
            options = np.flatnonzero(q > lower)
            k = options[np.argmax((q - quotas[:,j])[options])]; q[k] -= 1
        remaining = q - group_assigned[:,j]
        assert remaining.sum() == len(ids)
        # Largest groups first; fill row deficits under fixed group quotas.
        ids = sorted(ids, key=lambda i: (-int(counts[i,j]), tie[i]))
        for i in ids:
            eligible = np.flatnonzero(remaining > 0)
            n = counts[i,j]
            def cost(k):
                return (((row_assigned[k,j]+n-row_targets[k,j])/row_totals[j])**2 - ((row_assigned[k,j]-row_targets[k,j])/row_totals[j])**2, split_tie[i,k])
            k = min(eligible, key=cost); assign(i,k); remaining[k] -= 1
    if (partition < 0).any() or (group_assigned < minimum[:,None]).any():
        raise RuntimeError('Group-diversity split invariant failed')
    names = ('train','validation','test')
    combined['_partition'] = combined['_feature_hash'].map(dict(zip(keys,[names[k] for k in partition])))
    combined['_split_order'] = 'global_fingerprint_group_diversity'
    return {task: {name: combined.loc[(combined['_task_id']==task)&(combined['_partition']==name)].copy().reset_index(drop=True)
                   for name in names} for task,_ in task_frames}


def split_capture_holdout(task_name: str, task: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Hold out the latest whole capture for each class; split earlier captures train/val."""
    parts = {name: [] for name in ("train", "validation", "test")}
    for local_label in (0, 1):
        class_frame = task[task["_local_label"] == local_label]
        captures = {name: group.copy() for name, group in class_frame.groupby("_source_file", sort=False)}
        if len(captures) < 2:
            class_name = class_frame["_original_class"].iloc[0]
            raise ValueError(
                f"{task_name}/{class_name} has {len(captures)} capture(s); capture_holdout needs >=2. "
                "Use another explicitly named evaluation protocol, or redesign the task/capture allocation."
            )
        names = ordered_capture_names(class_frame["_original_class"].iloc[0], captures)
        test_capture = captures[names[-1]]
        test_capture["_partition"] = "test"
        test_capture["_split_order"] = "held_out_capture"
        parts["test"].append(test_capture)

        earlier = pd.concat([captures[n] for n in names[:-1]], ignore_index=True)
        # Validation comes from the latest 15% of the earlier capture stream;
        # the held-out test capture remains untouched.
        earlier, order_source = sort_flows(earlier, allow_row_order_fallback=False)
        n = len(earlier)
        if n < 2:
            raise ValueError(f"Not enough pre-test flows for validation in {task_name}.")
        n_val = max(1, int(np.floor(n * VAL_FRACTION)))
        if n_val >= n:
            n_val = 1
        train = earlier.iloc[:-n_val].copy()
        validation = earlier.iloc[-n_val:].copy()
        train["_partition"] = "train"
        validation["_partition"] = "validation"
        train["_split_order"] = order_source
        validation["_split_order"] = order_source
        parts["train"].append(train)
        parts["validation"].append(validation)
    return {name: pd.concat(values, ignore_index=True) for name, values in parts.items()}


def audit_splits(
    tasks: Dict[str, Dict[str, pd.DataFrame]], require_fingerprint_disjoint: bool = False
) -> None:
    all_split_rows = []
    for task_name, splits in tasks.items():
        ids = {name: set(frame["_flow_uuid"]) for name, frame in splits.items()}
        names = list(ids)
        for i, left in enumerate(names):
            for right in names[i + 1:]:
                overlap = ids[left].intersection(ids[right])
                if overlap:
                    raise RuntimeError(f"Flow leakage between {task_name} {left}/{right}: {len(overlap)} rows")
        for split_name, frame in splits.items():
            if frame.empty or set(frame["_local_label"].unique()) != {0, 1}:
                raise RuntimeError(f"Missing class or empty {split_name} set for {task_name}.")
            all_split_rows.append(frame[["_feature_hash", "_partition"]])
        print(f"{task_name} splits: " + ", ".join(f"{k}={len(v):,}" for k, v in splits.items()))
    if require_fingerprint_disjoint:
        fingerprint_partitions = pd.concat(all_split_rows, ignore_index=True).groupby(
            "_feature_hash", sort=False
        )["_partition"].nunique()
        overlap_count = int((fingerprint_partitions > 1).sum())
        if overlap_count:
            raise RuntimeError(
                "The group-disjoint split has behavior fingerprints in multiple partitions: "
                f"{overlap_count} groups. Do not proceed with this split as leakage-controlled."
            )


def write_duplicate_feature_audit(tasks: Dict[str, Dict[str, pd.DataFrame]], output_path: Path) -> pd.DataFrame:
    """Report exact behavioral-vector fingerprints that recur across rows/splits/tasks."""
    rows = []
    for task_name, splits in tasks.items():
        for split_name, frame in splits.items():
            rows.append(frame[["_feature_hash", "_flow_uuid", "_source_file", "_original_class",
                               "_local_label", "_partition"]].assign(_task_name=task_name))
    all_rows = pd.concat(rows, ignore_index=True)
    duplicate_groups = []
    for feature_hash, group in all_rows[all_rows["_feature_hash"].duplicated(keep=False)].groupby("_feature_hash", sort=False):
        if len(group) < 2:
            continue
        partitions = sorted(group["_partition"].astype(str).unique())
        tasks_seen = sorted(group["_task_name"].astype(str).unique())
        services = sorted(group["_original_class"].astype(str).unique())
        task_partition_sets = {
            task_name: set(task_group["_partition"].astype(str))
            for task_name, task_group in group.groupby("_task_name", sort=False)
        }
        duplicate_groups.append({
            "feature_hash": feature_hash,
            "row_count": len(group),
            "source_files": ";".join(sorted(group["_source_file"].astype(str).unique())),
            "tasks": ";".join(tasks_seen),
            "partitions": ";".join(partitions),
            "services": ";".join(services),
            "cross_partition": len(partitions) > 1,
            "cross_task": len(tasks_seen) > 1,
            "conflicting_service_labels": len(services) > 1,
            "same_task_cross_partition": any(len(value) > 1 for value in task_partition_sets.values()),
            "task_partition_membership": ";".join(
                f"{task}:{','.join(sorted(value))}" for task, value in sorted(task_partition_sets.items())
            ),
        })
    audit = pd.DataFrame(duplicate_groups)
    if not audit.empty:
        audit = audit.sort_values(["cross_task", "cross_partition", "row_count"],
                                  ascending=[False, False, False])
    audit.to_csv(output_path, index=False)
    return audit


def write_fingerprint_overlap_summary(
    task_splits: Dict[str, Dict[str, pd.DataFrame]],
    selected_train_by_task: Dict[str, pd.DataFrame],
    output_path: Path,
) -> pd.DataFrame:
    """Count evaluation fingerprints already present in selected training rows."""
    all_train = pd.concat(list(selected_train_by_task.values()), ignore_index=True)
    all_train_labels: Dict[str, set] = (
        all_train.groupby("_feature_hash", sort=False)["_original_class"]
        .agg(lambda values: set(values.astype(str)))
        .to_dict()
    )
    rows: List[Dict[str, Any]] = []
    for task_name, splits in task_splits.items():
        local_train = selected_train_by_task[task_name]
        local_train_labels: Dict[str, set] = (
            local_train.groupby("_feature_hash", sort=False)["_original_class"]
            .agg(lambda values: set(values.astype(str)))
            .to_dict()
        )
        for partition in ("validation", "test"):
            evaluation = splits[partition]
            for scope, labels_by_hash in (
                ("same_task_train", local_train_labels),
                ("all_tasks_train", all_train_labels),
            ):
                match_flags = evaluation["_feature_hash"].map(
                    lambda fingerprint: fingerprint in labels_by_hash
                )
                opposing_flags = pd.Series(
                    [
                        any(label != str(service) for label in labels_by_hash.get(fingerprint, set()))
                        for fingerprint, service in zip(
                            evaluation["_feature_hash"], evaluation["_original_class"]
                        )
                    ],
                    index=evaluation.index,
                    dtype=bool,
                )
                rows.append({
                    "task_id": task_name,
                    "evaluation_partition": partition,
                    "comparison_scope": scope,
                    "evaluation_rows": int(len(evaluation)),
                    "matching_training_fingerprint_rows": int(match_flags.sum()),
                    "matching_opposing_label_rows": int((match_flags & opposing_flags).sum()),
                    "matching_training_fingerprint_rate": float(match_flags.mean()) if len(evaluation) else 0.0,
                    "matching_opposing_label_rate": float((match_flags & opposing_flags).mean()) if len(evaluation) else 0.0,
                })
    summary = pd.DataFrame(rows)
    summary.to_csv(output_path, index=False)
    return summary


# ---------------------------------------------------------------------------
# Train-only frozen imputation, clipping, scaling, and amplitude encoding
# ---------------------------------------------------------------------------
class QuantumAmplitudePreprocessor:
    def __init__(
        self,
        n_qubits: int = N_QUBITS,
        clip_lower_quantile: float = CLIP_LOWER_QUANTILE,
        clip_upper_quantile: float = CLIP_UPPER_QUANTILE,
        transform_kind: str = "signed_log",
        scale_floor: float = SCALE_FLOOR,
        anchor: bool = False,
    ) -> None:
        self.n_qubits = n_qubits
        self.transform_kind = transform_kind
        self.negative_iat_policy = NEGATIVE_IAT_POLICY
        self.scale_floor = float(scale_floor)
        self.anchor = bool(anchor)
        if not np.isfinite(self.scale_floor) or self.scale_floor <= 0:
            raise ValueError("scale_floor must be positive and finite")
        if self.n_qubits < 1:
            raise ValueError("n_qubits must be at least 1.")
        self.vector_dim = 2 ** n_qubits
        self.clip_lower_quantile = float(clip_lower_quantile)
        self.clip_upper_quantile = float(clip_upper_quantile)
        if not (0 <= self.clip_lower_quantile < self.clip_upper_quantile <= 1):
            raise ValueError("Clipping quantiles must satisfy 0 <= lower < upper <= 1.")
        minimum_qubits = int(np.ceil(np.log2(max(1, len(BEHAVIOR_FEATURES) + int(self.anchor)))))
        if self.n_qubits < minimum_qubits:
            raise ValueError(
                f"{self.n_qubits} qubits encode {self.vector_dim} amplitudes but "
                f"{len(BEHAVIOR_FEATURES)} features require at least {minimum_qubits} qubits."
            )
        self.columns = list(BEHAVIOR_FEATURES)
        self.medians: Dict[str, float] = {}
        self.lower: Dict[str, float] = {}
        self.upper: Dict[str, float] = {}
        self.all_missing_at_fit: List[str] = []
        self.constant_at_fit: List[str] = []
        self.collapsed_bounds: List[str] = []
        self.scaler = StandardScaler()
        self.fitted = False
        self.fit_scope = "unspecified"

    def numeric_matrix(self, frame: pd.DataFrame) -> pd.DataFrame:
        x = frame.reindex(columns=self.columns).copy()
        for col in self.columns:
            x[col] = pd.to_numeric(x[col], errors="coerce")
        x = x.replace([np.inf, -np.inf], np.nan)
        if self.negative_iat_policy == "missing":
            for col in IAT_MIN_FEATURES:
                if col in x:
                    x[col] = x[col].mask(x[col] < 0)
        if self.transform_kind == "signed_log":
            x = np.sign(x) * np.log1p(np.abs(x))
        return x

    def fit(self, task1_train_full: pd.DataFrame) -> None:
        if task1_train_full.empty:
            raise ValueError("Cannot fit preprocessing on empty Task 1 training data.")
        x = self.numeric_matrix(task1_train_full)
        for col in self.columns:
            values = x[col]
            if values.notna().sum() == 0:
                self.all_missing_at_fit.append(col)
                continue
            else:
                self.lower[col] = -np.inf if self.clip_lower_quantile == 0 else float(values.quantile(self.clip_lower_quantile))
                self.upper[col] = np.inf if self.clip_upper_quantile == 1 else float(values.quantile(self.clip_upper_quantile))
                self.medians[col] = float(values.median())
            if values.nunique(dropna=True) == 1:
                self.constant_at_fit.append(col)
            if self.lower[col] == self.upper[col]:
                # A feature constant in Task 1 has no estimable scale or
                # clipping range. Keep later deviations visible instead of
                # clipping them all back to the Task 1 constant.
                self.collapsed_bounds.append(col)
                self.lower[col], self.upper[col] = -np.inf, np.inf
            x[col] = x[col].clip(self.lower[col], self.upper[col]).fillna(self.medians[col])
        if self.all_missing_at_fit:
            raise ValueError(
                "These model features are entirely missing in Task 1 training, so a train-only "
                "transform cannot estimate them: " + ", ".join(self.all_missing_at_fit)
            )
        self.scaler.fit(x)
        # Floor the estimated scale in transformed units, including constants.
        # A fixed unit scale is used for constant features (no estimable variance).
        std = np.sqrt(self.scaler.var_)
        self.scaler.scale_ = np.where(std == 0, 1.0, np.maximum(std, self.scale_floor))
        self.fitted = True
        print(f"Fitted frozen preprocessing on {len(x):,} Task 1 training flows; "
              f"{len(self.columns)} behavior features.")
        if self.constant_at_fit:
            print("NOTE: Task 1-constant features will not be clipped in later tasks: " +
                  ", ".join(self.constant_at_fit))

    def transform(self, frame: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, int, Dict[str, int]]:
        if not self.fitted:
            raise RuntimeError("Preprocessor has not been fitted.")
        x = self.numeric_matrix(frame)
        clipped_counts: Dict[str, int] = {}
        for col in self.columns:
            values = x[col]
            clipped_counts[col] = int(((values < self.lower[col]) | (values > self.upper[col])).sum())
            x[col] = values.clip(self.lower[col], self.upper[col]).fillna(self.medians[col])
        scaled = self.scaler.transform(x)
        if not np.isfinite(scaled).all():
            raise ValueError("Non-finite scaled features; inspect input ranges and transform")
        if self.anchor:
            scaled = np.column_stack([scaled, np.ones(len(scaled))])
        if scaled.shape[1] > self.vector_dim:
            raise ValueError(f"{scaled.shape[1]} features exceed {self.vector_dim}-dimensional encoding.")
        if scaled.shape[1] < self.vector_dim:
            scaled = np.pad(scaled, ((0, 0), (0, self.vector_dim - scaled.shape[1])))
        norms = np.linalg.norm(scaled, axis=1, keepdims=True)
        magnitude = norms[:, 0].copy()
        zero_rows = int((magnitude <= 1e-12).sum())
        amplitudes = np.empty_like(scaled, dtype=np.float64)
        nonzero = magnitude > 1e-12
        amplitudes[nonzero] = scaled[nonzero] / magnitude[nonzero, None]
        amplitudes[~nonzero] = 0.0
        # Use an otherwise unused basis direction for all-zero features, when possible.
        if len(self.columns) < self.vector_dim:
            amplitudes[~nonzero, -1] = 1.0
        else:
            amplitudes[~nonzero, 0] = 1.0
        if not np.allclose(np.sum(amplitudes * amplitudes, axis=1), 1.0, atol=1e-6):
            raise RuntimeError("Amplitude vectors do not have unit norm.")
        return amplitudes, magnitude, zero_rows, clipped_counts

    def save(self, path: Path) -> None:
        with path.open("wb") as stream:
            pickle.dump({
                "n_qubits": self.n_qubits,
                "vector_dim": self.vector_dim,
                "clip_lower_quantile": self.clip_lower_quantile,
                "clip_upper_quantile": self.clip_upper_quantile,
                "columns": self.columns,
                "dropped_features": DROPPED_FEATURES,
                "medians": self.medians,
                "clip_lower": self.lower,
                "clip_upper": self.upper,
                "scaler": self.scaler,
                "transform_kind": self.transform_kind,
                "negative_iat_policy": self.negative_iat_policy,
                "scale_floor": self.scale_floor,
                "anchor": self.anchor,
                "zero_vector_policy": "unused last basis state when available, else first basis state",
                "all_missing_at_fit": self.all_missing_at_fit,
                "constant_at_fit": self.constant_at_fit,
                "fit_scope": self.fit_scope,
            }, stream)


def balanced_training_sample(frame: pd.DataFrame, maximum_per_class: int, seed: int) -> pd.DataFrame:
    """Select one source row per distinct raw fingerprint, per task.

    For the controlled experiment exclude ambiguous groups with both local
    labels in this task's training pool only. Never use validation/test labels
    for training exclusions. All-flow mode is an explicitly different ablation.
    """
    if maximum_per_class <= 0:
        return frame.sample(frac=1, random_state=seed).reset_index(drop=True)
    label_counts = frame.groupby('_feature_hash')['_local_label'].transform('nunique')
    eligible = frame.loc[label_counts == 1].sample(frac=1, random_state=seed).drop_duplicates('_feature_hash')
    counts = eligible['_local_label'].value_counts().reindex([0,1], fill_value=0)
    if counts.min() < maximum_per_class:
        raise ValueError(f'Exact distinct, unambiguous training budget {maximum_per_class} infeasible: {counts.to_dict()}. Reduce the common budget or revise split; never silently shrink one task.')
    pieces = [eligible[eligible['_local_label']==label].sample(n=maximum_per_class,random_state=seed+label+1) for label in (0,1)]
    result = pd.concat(pieces,ignore_index=True).sample(frac=1,random_state=seed).reset_index(drop=True)
    assert result['_feature_hash'].is_unique
    return result


def safe_task_key(index: int, task_name: str) -> str:
    return f"task_{index}_{re.sub(r'[^A-Za-z0-9]+', '_', task_name).strip('_').lower()}"


def plot_six_task_construction(output_dir: Path) -> None:
    """Draw the six-task sequence, including capture-level recurrence in Task 6."""
    task_items = list(TASK_REGISTRY.items())
    tasks = [(f"T{i}", task_name, class0, class1)
             for i, (task_name, (class0, class1)) in enumerate(task_items, start=1)]
    occurrences = class_task_occurrences()
    revisit_classes_by_task: Dict[str, List[str]] = {}
    for class_name, task_names in occurrences.items():
        if len(task_names) > 1:
            revisit_classes_by_task.setdefault(task_names[-1], []).append(class_name)

    revisit_names = list(revisit_classes_by_task)
    revisit_task = revisit_names[-1] if revisit_names else task_items[-1][0]
    revisit_index = [name for name, _ in task_items].index(revisit_task)
    revisit_classes = ", ".join(revisit_classes_by_task.get(revisit_task, []))

    # Always create a vector diagram without requiring a plotting package.
    from xml.sax.saxutils import escape
    width, height = 1800, 520
    card_x0, card_step, card_y, card_w, card_h = 42, 292, 270, 220, 155
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="900" y="38" text-anchor="middle" font-family="Arial" font-size="25" font-weight="700">',
        'MalayaNetwork_GT: Six-Task Construction Used by the Pipeline</text>',
    ]
    for i, (task_id, task_name, class0, class1) in enumerate(tasks):
        x = card_x0 + i * card_step
        recurrent = task_name in revisit_classes_by_task
        stroke = "#b23a48" if recurrent else "#34495e"
        fill = "#fff3f3" if recurrent else "#f5f8fc"
        svg.append(f'<rect x="{x}" y="{card_y}" width="{card_w}" height="{card_h}" rx="16" fill="{fill}" stroke="{stroke}" stroke-width="3"/>')
        svg.append(f'<text x="{x + card_w/2}" y="{card_y + 32}" text-anchor="middle" font-family="Arial" font-size="20" font-weight="700" fill="{stroke}">{escape(task_id)}</text>')
        svg.append(f'<text x="{x + card_w/2}" y="{card_y + 70}" text-anchor="middle" font-family="Arial" font-size="16">{escape(class0)}</text>')
        svg.append(f'<text x="{x + card_w/2}" y="{card_y + 94}" text-anchor="middle" font-family="Arial" font-size="14" font-weight="700">vs</text>')
        svg.append(f'<text x="{x + card_w/2}" y="{card_y + 127}" text-anchor="middle" font-family="Arial" font-size="16">{escape(class1)}</text>')
        if i < len(tasks) - 1:
            x1, x2, y = x + card_w + 5, x + card_step - 8, card_y + card_h/2
            svg.append(f'<line x1="{x1}" y1="{y}" x2="{x2}" y2="{y}" stroke="#34495e" stroke-width="3" marker-end="url(#arrow)"/>')
    rx = card_x0 + revisit_index * card_step + card_w/2
    svg.extend([
        '<defs><marker id="arrow" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto"><path d="M0,0 L0,6 L9,3 z" fill="#34495e"/></marker></defs>',
        f'<text x="{rx}" y="95" text-anchor="middle" font-family="Arial" font-size="17" font-weight="700" fill="#8f2635">Capture-level recurrence</text>',
        f'<text x="{rx}" y="125" text-anchor="middle" font-family="Arial" font-size="14" fill="#333">{escape(revisit_task)} uses latest whole capture files for</text>',
        f'<text x="{rx}" y="148" text-anchor="middle" font-family="Arial" font-size="14" fill="#333">{escape(revisit_classes or "recurrent classes")}, ordered by timestamps or explicit override.</text>',
        f'<line x1="{rx}" y1="165" x2="{rx}" y2="{card_y - 8}" stroke="#b23a48" stroke-width="2" marker-end="url(#arrow)"/>',
        '<text x="900" y="480" text-anchor="middle" font-family="Arial" font-size="17" font-weight="700">Sequential task-incremental binary classification; task identity is available</text>',
        '</svg>',
    ])
    svg_path = output_dir / "02_six_sequential_task_construction.svg"
    svg_path.write_text("\n".join(svg), encoding="utf-8")
    print(f"Saved vector task diagram: {svg_path}")

    if not HAS_MATPLOTLIB:
        print("Matplotlib is unavailable; SVG was saved. Install matplotlib to also create the PNG.")
        return

    fig, ax = plt.subplots(figsize=(18, 6))
    ax.axis("off")
    x_positions = np.arange(len(tasks)) * 2.55
    for i, (task_id, task_name, class0, class1) in enumerate(tasks):
        x = x_positions[i]
        is_revisit = task_name in revisit_classes_by_task
        rect = patches.FancyBboxPatch(
            (x, 0.35), 1.9, 1.55,
            boxstyle="round,pad=0.04",
            linewidth=2.2 if is_revisit else 1.6,
            edgecolor="#b23a48" if is_revisit else "#34495e",
            facecolor="#fff3f3" if is_revisit else "#f5f8fc",
        )
        ax.add_patch(rect)
        ax.text(x + 0.95, 1.62, task_id, ha="center", va="center",
                fontsize=15, fontweight="bold", color="#8f2635" if is_revisit else "#243447")
        ax.text(x + 0.95, 1.20, class0, ha="center", va="center", fontsize=10.5)
        ax.text(x + 0.95, 0.93, "vs", ha="center", va="center", fontsize=9, fontweight="bold")
        ax.text(x + 0.95, 0.63, class1, ha="center", va="center", fontsize=10.5)
        if i < len(tasks) - 1:
            ax.annotate("", xy=(x_positions[i + 1] - 0.04, 1.12), xytext=(x + 1.94, 1.12),
                        arrowprops={"arrowstyle": "->", "linewidth": 1.7, "color": "#34495e"})

    revisit_center = x_positions[revisit_index] + 0.95
    ax.text(revisit_center, 2.58, "Capture-level recurrence", ha="center", va="center",
            fontsize=11, fontweight="bold", color="#8f2635")
    ax.annotate(
        f"{revisit_task} receives latest whole capture files for\n"
        f"{revisit_classes or 'recurrent classes'} (ordered by parsed capture time,\n"
        "or by the explicit capture-order override).",
        xy=(revisit_center, 1.98), xytext=(revisit_center, 2.28),
        ha="center", va="center", fontsize=9.2,
        arrowprops={"arrowstyle": "->", "linewidth": 1.3, "color": "#8f2635"},
    )
    ax.text((x_positions[0] + x_positions[-1] + 1.9) / 2, 0.02,
            "Sequential task-incremental binary classification; task identity is available",
            ha="center", va="center", fontsize=11.5, fontweight="bold")
    ax.set_xlim(-0.25, x_positions[-1] + 2.2)
    ax.set_ylim(-0.16, 2.95)
    ax.set_title("MalayaNetwork_GT: Six-Task Construction Used by the Pipeline",
                 fontsize=16, fontweight="bold", pad=14)
    fig.tight_layout()

    png_path = output_dir / "02_six_sequential_task_construction.png"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved task diagram: {png_path}")


def plot_raw_class_distribution(captures: Dict[str, Dict[str, pd.DataFrame]], output_dir: Path) -> pd.DataFrame:
    """Plot original flow counts by service, before task allocation or balancing."""
    rows = []
    for class_name, file_frames in captures.items():
        rows.append({
            "service_class": class_name,
            "flow_count": int(sum(len(frame) for frame in file_frames.values())),
            "capture_count": int(len(file_frames)),
        })
    distribution = pd.DataFrame(rows).sort_values("flow_count", ascending=False).reset_index(drop=True)
    distribution.to_csv(output_dir / "01_class_distribution_raw.csv", index=False)

    # Always save an editable vector figure, even when Matplotlib is absent.
    from xml.sax.saxutils import escape
    width, height = 1600, 820
    left, right, top, bottom = 115, 45, 95, 170
    chart_w, chart_h = width - left - right, height - top - bottom
    maximum = max(1, int(distribution["flow_count"].max()))
    max_power = max(1, int(np.ceil(np.log10(maximum))))
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="800" y="42" text-anchor="middle" font-family="Arial" font-size="26" font-weight="700">',
        'MalayaNetwork_GT: Flow Counts by Service Class</text>',
        '<text x="800" y="70" text-anchor="middle" font-family="Arial" font-size="15" fill="#444">',
        'Raw source captures, before task allocation, splitting, or training balance</text>',
    ]
    for power in range(max_power + 1):
        y = top + chart_h * (1.0 - power / max_power)
        svg.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="#d8dee8" stroke-width="1"/>')
        svg.append(f'<text x="{left-12}" y="{y+5:.1f}" text-anchor="end" font-family="Arial" font-size="13" fill="#333">10^{power}</text>')
    slot = chart_w / max(1, len(distribution))
    bar_w = min(82, slot * 0.62)
    for index, row in distribution.iterrows():
        count = int(row["flow_count"])
        log_value = np.log10(max(1, count))
        bar_h = chart_h * log_value / max_power
        x = left + slot * index + (slot - bar_w) / 2
        y = top + chart_h - bar_h
        svg.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" fill="#3976a8"/>')
        svg.append(f'<text x="{x+bar_w/2:.1f}" y="{max(top-6, y-9):.1f}" text-anchor="middle" font-family="Arial" font-size="12" fill="#222">{count:,}</text>')
        label = str(row["service_class"])
        pieces = label.split()
        label_x = x + bar_w / 2
        if len(pieces) == 1:
            svg.append(f'<text x="{label_x:.1f}" y="{top+chart_h+26}" text-anchor="middle" font-family="Arial" font-size="13">{escape(label)}</text>')
        else:
            svg.append(f'<text x="{label_x:.1f}" y="{top+chart_h+20}" text-anchor="middle" font-family="Arial" font-size="13">')
            for j, piece in enumerate(pieces):
                svg.append(f'<tspan x="{label_x:.1f}" dy="{0 if j == 0 else 16}">{escape(piece)}</tspan>')
            svg.append('</text>')
    svg.extend([
        f'<line x1="{left}" y1="{top+chart_h}" x2="{width-right}" y2="{top+chart_h}" stroke="#333" stroke-width="1.5"/>',
        f'<text x="{width/2}" y="{height-28}" text-anchor="middle" font-family="Arial" font-size="16">Application/service class</text>',
        f'<text x="27" y="{height/2}" text-anchor="middle" transform="rotate(-90 27 {height/2})" font-family="Arial" font-size="16">Flow count (log scale)</text>',
        '</svg>',
    ])
    svg_path = output_dir / "01_class_distribution_raw.svg"
    svg_path.write_text("\n".join(svg), encoding="utf-8")
    print(f"Saved class-distribution figure: {svg_path}")

    if HAS_MATPLOTLIB:
        fig, ax = plt.subplots(figsize=(13, 7.5))
        bars = ax.bar(distribution["service_class"], distribution["flow_count"], color="#3976a8")
        ax.set_yscale("log")
        ax.set_title("MalayaNetwork_GT: Flow Counts by Service Class", fontsize=16, fontweight="bold", pad=14)
        ax.set_xlabel("Application/service class")
        ax.set_ylabel("Flow count (log scale)")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)
        ax.bar_label(bars, labels=[f"{int(v):,}" for v in distribution["flow_count"]], padding=3, fontsize=8)
        plt.xticks(rotation=30, ha="right")
        fig.tight_layout()
        fig.savefig(output_dir / "01_class_distribution_raw.png", dpi=400, bbox_inches="tight")
        fig.savefig(output_dir / "01_class_distribution_raw.pdf", bbox_inches="tight")
        plt.close(fig)
        print(f"Saved PNG/PDF class-distribution figures in {output_dir}")
    else:
        print("Matplotlib is unavailable; the SVG and CSV are ready. Install matplotlib for PNG/PDF exports.")
    return distribution


# ---------------------------------------------------------------------------
# End-to-end export
# ---------------------------------------------------------------------------
def plot_coverage_heatmaps(out, task_frames, capture_audit):
    """Export descriptive coverage before splitting. Each capture counts once in panel B."""
    services = list(FILE_REGISTRY)
    flows = pd.concat([df[["_task_id", "_original_class"]] for _, df in task_frames], ignore_index=True)
    by_task = pd.crosstab(flows["_task_id"], flows["_original_class"]).reindex(
        index=list(TASK_REGISTRY), columns=services, fill_value=0)
    by_environment = pd.crosstab(capture_audit["environment_from_filename"], capture_audit["class"])
    by_environment = by_environment.reindex(columns=services, fill_value=0)
    by_task.to_csv(out / "heatmap_task_service_flows.csv")
    by_environment.to_csv(out / "heatmap_environment_service_captures.csv")
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), layout="constrained")
    panels = [
        (axes[0], by_task, ["T" + str(i) for i in range(1, len(by_task)+1)],
         "A   Service composition of each task", "Flows within task (%)", True),
        (axes[1], by_environment, list(by_environment.index),
         "B   Capture coverage by network environment", "Number of captures", False),
    ]
    for ax, frame, row_labels, title, scale_label, percent in panels:
        counts = frame.to_numpy()
        values = 100 * counts / counts.sum(axis=1, keepdims=True) if percent else counts
        maximum = 100 if percent else counts.max()
        im = ax.imshow(values, cmap="Blues", vmin=0, vmax=maximum, aspect="auto")
        for (r, c), n in np.ndenumerate(counts):
            ax.text(c, r, f"{n:,}" if n else "–", ha="center", va="center",
                    color="white" if values[r,c] > 0.58*maximum else "#243547", fontsize=9)
        ax.set_yticks(range(len(row_labels)), labels=row_labels)
        ax.set_xticks(range(len(services)), labels=services, rotation=24, ha="right")
        ax.set_title(title, loc="left")
        bar = fig.colorbar(im, ax=ax, pad=0.015)
        bar.set_label(scale_label)
        if not percent and maximum <= 12:
            bar.set_ticks(range(int(maximum)+1))
    fig.suptitle("MalayaNetwork_GT  |  Flow counts and capture coverage")
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out / f"03_coverage_heatmaps.{ext}", dpi=300)
    plt.close(fig)


def phase_hashes(x):
    """Exact float32 representation, modulo real global sign (not approximate)."""
    values = np.asarray(x, dtype='<f4').copy()
    pivot = np.argmax(np.abs(values), axis=1)
    signs = np.where(values[np.arange(len(values)), pivot] < 0, -1, 1)
    values *= signs[:, None]
    values[values == 0] = 0
    return [hashlib.sha256(row.tobytes()).digest() for row in values]


def audit_encoded_inputs(arrays, out):
    """Offline exact overlap audit; not used to fit or select training data.

    Keep all validation/test rows, export masks for an explicitly reported
    sensitivity analysis. No claim of complete leakage elimination is made.
    """
    train_sets, eval_hashes, raw_sets = {}, {}, {}
    for i, task in enumerate(TASK_REGISTRY, 1):
        prefix = safe_task_key(i, task)
        for split in ('train', 'validation', 'test'):
            x = arrays[f'{prefix}_X_{split}']
            if not np.isfinite(x).all() or not np.allclose(np.linalg.norm(x.astype(np.float64), axis=1), 1, atol=1e-6):
                raise RuntimeError(f'Invalid exported quantum input: {task}/{split}')
            h = phase_hashes(x)
            raw = x.astype('<f4', copy=True)
            raw[raw == 0] = 0
            exact = [hashlib.sha256(row.tobytes()).digest() for row in raw]
            if split == 'train':
                train_sets[task] = set(h)
                raw_sets[task] = set(exact)
            else:
                eval_hashes[task, split] = (h, exact)
    all_train = set().union(*train_sets.values())
    all_raw = set().union(*raw_sets.values())
    all_validation = set().union(*(set(h) for (task, split), (h, _) in eval_hashes.items() if split == "validation"))
    rows = []
    seen = set()
    for i, task in enumerate(TASK_REGISTRY, 1):
        seen.update(train_sets[task])
        prefix = safe_task_key(i, task)
        for split in ('validation', 'test'):
            h, exact = eval_hashes[task, split]
            clean = np.array([v not in all_train for v in h], dtype=bool)
            arrays[f'{prefix}_unmatched_any_train_{split}'] = clean
            # Prefix masks apply only to the canonical task schedule. For
            # other schedules use the any-train mask or recompute prefix masks.
            arrays[f'{prefix}_unmatched_prefix_train_{split}'] = np.array([v not in seen for v in h], dtype=bool)
            y = arrays[f'{prefix}_y_{split}']
            rows.append(dict(task=task, partition=split, evaluation_rows=len(h),
                exact_vector_matches_any_train=sum(v in all_raw for v in exact),
                phase_equivalent_matches_same_task=sum(v in train_sets[task] for v in h),
                phase_equivalent_matches_prefix=sum(v in seen for v in h),
                phase_equivalent_matches_any_train=int((~clean).sum()),
                phase_equivalent_matches_any_validation=sum(v in all_validation for v in h) if split == "test" else None,
                phase_disjoint_class0=int((clean & (y == 0)).sum()),
                phase_disjoint_class1=int((clean & (y == 1)).sum())))
    audit = pd.DataFrame(rows)
    audit.to_csv(out / 'encoded_overlap.csv', index=False)
    if audit['phase_equivalent_matches_any_train'].sum():
        print('[WARNING] Quantum-state overlap remains after preprocessing. Report full and phase-disjoint sensitivity results; inspect encoded_overlap.csv.')


def plot_diagnostics(arrays, splits, counts, out, seed):
    """Training-only distribution diagnostics. Never fit on validation/test."""
    rng = np.random.default_rng(seed)
    tasks = list(TASK_REGISTRY)
    sampled, labels = [], []
    for i, task in enumerate(tasks, 1):
        x = arrays[f'{safe_task_key(i, task)}_X_train']
        idx = rng.choice(len(x), size=min(512, len(x)), replace=False)
        sampled.append(x[idx].astype(np.float64))
        labels.extend([f'T{i}'] * len(idx))
    matrix = np.vstack(sampled)
    # Pooled training data across tasks is for descriptive analysis only.
    # Do not use this PCA to change the representation or tune the model.
    embedding = PCA(n_components=2).fit_transform(matrix)
    fig, ax = plt.subplots(figsize=(9, 6))
    labels = np.asarray(labels)
    for i in range(1, len(tasks)+1):
        mask = labels == f'T{i}'
        ax.scatter(*embedding[mask].T, s=9, alpha=.45, label=f'T{i}')
    ax.legend(); ax.set_xlabel('PC 1'); ax.set_ylabel('PC 2')
    ax.set_title('Descriptive PCA of selected training amplitudes (all tasks)')
    fig.tight_layout(); fig.savefig(out / '04_training_amplitude_pca.png', dpi=300); plt.close(fig)
    fig, ax = plt.subplots(figsize=(13, 6))
    pivot = counts.pivot_table(index=['task_id','service_class'], columns='partition', values='flow_count', aggfunc='sum').fillna(0)
    pivot = pivot[['train_full_before_cap','train_used_by_model','validation','test']]
    pivot.index = [f'T{tasks.index(t)+1} {c}' for t,c in pivot.index]
    pivot.plot.bar(ax=ax, logy=True); ax.set_ylabel('Flows (log scale)'); ax.set_xlabel('Task / service')
    ax.set_title('Train-only balancing; validation and test unchanged'); fig.tight_layout()
    fig.savefig(out / '05_split_class_counts.png', dpi=300); plt.close(fig)
    # Same-service recurrence: raw feature marginal distances, on full train only.
    rows=[]
    for service, old, new in [('Bittorrent',tasks[1],tasks[5]), ('Webex',tasks[2],tasks[5])]:
        for feature in BEHAVIOR_FEATURES:
            values=[]
            for task in (old,new):
                f=splits[task]['train']; v=pd.to_numeric(f.loc[f['_original_class']==service,feature],errors='coerce').to_numpy(dtype=float)
                v=v[np.isfinite(v)]; values.append(v)
            a,b=values
            # Robust descriptive normalization by earlier IQR; undefined if zero.
            iqr=float(np.quantile(a,.75)-np.quantile(a,.25)) if len(a) else np.nan
            distance=float(wasserstein_distance(a,b)) if len(a) and len(b) else np.nan
            rows.append(dict(service=service,earlier_task=old,revisit_task=new,feature=feature,
                earlier_finite=len(a),later_finite=len(b),wasserstein_raw_units=distance,
                earlier_iqr=iqr,wasserstein_over_earlier_iqr=distance/iqr if iqr>0 else np.nan))
    pd.DataFrame(rows).to_csv(out/'recurrence_feature_shift_train.csv',index=False)
    # Distribution of amplitude concentration; high values may indicate feature dominance.
    rows=[]
    for i,task in enumerate(tasks,1):
        key=safe_task_key(i,task)
        for split in ('train','validation','test'):
            x=arrays[f'{key}_X_{split}']; max_prob=np.max(x*x,axis=1)
            rows.append(dict(task=task,partition=split,mean_max_amplitude_probability=float(np.mean(max_prob)),
                p95_max_amplitude_probability=float(np.quantile(max_prob,.95)),
                rows_above_0_9=int((max_prob>.9).sum())))
    pd.DataFrame(rows).to_csv(out/'amplitude_concentration.csv',index=False)
    # Bounded approximate fidelity audit: sampled evaluation inputs vs sampled
    # selected train inputs. Does not certify absence of near duplicates.
    ref=matrix/np.linalg.norm(matrix,axis=1,keepdims=True); rows=[]
    for i,task in enumerate(tasks,1):
        key=safe_task_key(i,task)
        for split in ('validation','test'):
            x=arrays[f'{key}_X_{split}']; indices=rng.choice(len(x),size=min(256,len(x)),replace=False)
            q=x[indices].astype(np.float64); q/=np.linalg.norm(q,axis=1,keepdims=True)
            f=np.clip(np.max(np.square(q @ ref.T),axis=1),0,1)
            rows.append(dict(task=task,partition=split,evaluation_sample=len(q),train_reference_sample=len(ref),
                mean_max_fidelity=float(f.mean()),p95_max_fidelity=float(np.quantile(f,.95)),
                count_ge_0_999=int((f>=.999).sum())))
    pd.DataFrame(rows).to_csv(out/'sampled_fidelity_audit.csv',index=False)


def inverse_group_weights(hashes):
    """Each fingerprint has total weight 1 within a task/partition."""
    counts = pd.Series(list(hashes)).value_counts().to_dict()
    return np.asarray([1.0/counts[h] for h in hashes], dtype=np.float64)


def write_diversity_and_conflicts(task_splits, selected, out, arrays):
    rows, conflicts, env_rows, env_summary, phase_rows = [], [], [], [], []
    for i, (task, splits) in enumerate(task_splits.items(), 1):
        key = safe_task_key(i, task)
        for part, f in [('train_pool',splits['train']),('train',selected[task]),('validation',splits['validation']),('test',splits['test'])]:
            hashes=f['_feature_hash'].tolist()
            local_counts=f.groupby('_feature_hash')['_local_label'].nunique()
            ambiguous=set(local_counts[local_counts>1].index)
            for h,g in f[f['_feature_hash'].isin(ambiguous)].groupby('_feature_hash'):
                conflicts.append(dict(task=task,partition=part,feature_hash=h,rows=len(g),class0=int((g['_local_label']==0).sum()),class1=int((g['_local_label']==1).sum())))
            if part!='train_pool':
                phase=phase_hashes(arrays[f'{key}_X_{part}'])
                arrays[f'{key}_raw_group_weight_{part}']=inverse_group_weights(hashes)
                arrays[f'{key}_phase_group_weight_{part}']=inverse_group_weights(phase)
                arrays[f'{key}_raw_group_id_{part}']=np.asarray(hashes,dtype='S64')
                arrays[f'{key}_phase_group_id_{part}']=np.asarray([h.hex() for h in phase],dtype='S64')
                arrays[f'{key}_unambiguous_raw_{part}']=np.asarray([h not in ambiguous for h in hashes],dtype=bool)
                phase_labels={}
                for h,y in zip(phase,f['_local_label']): phase_labels.setdefault(h,set()).add(int(y))
                arrays[f'{key}_unambiguous_phase_{part}']=np.asarray([len(phase_labels[h])==1 for h in phase],dtype=bool)
                phase_counts=pd.Series(phase).value_counts().to_numpy(dtype=float)
                phase_rows.append(dict(task=task,partition=part,rows=len(f),unique_phase_groups=len(phase_counts),largest_phase_group=int(phase_counts.max()),effective_phase_groups=float(len(f)**2/(phase_counts@phase_counts)),conflicting_phase_groups=sum(len(v)>1 for v in phase_labels.values()),conflicting_phase_rows=sum(len(phase_labels[h])>1 for h in phase)))
            for label,g in f.groupby('_local_label'):
                counts=g['_feature_hash'].value_counts().to_numpy(dtype=float)
                rows.append(dict(task=task,partition=part,local_label=int(label),service=g['_original_class'].iloc[0],rows=len(g),unique_raw_groups=len(counts),largest_group_rows=int(counts.max()),largest_group_fraction=float(counts.max()/len(g)),effective_groups=float(len(g)**2/(counts@counts)),ambiguous_rows=int(g['_feature_hash'].isin(ambiguous).sum())))
                for env,count in g['_environment'].value_counts().items():
                    env_rows.append(dict(task=task,partition=part,local_label=int(label),environment=env,rows=int(count)))
            if part!='train_pool':
                by_label={label:set(f.loc[f['_local_label']==label,'_environment']) for label in (0,1)}
                shared=by_label[0]&by_label[1]
                env_summary.append(dict(task=task,partition=part,shared_environments=';'.join(sorted(shared)),disjoint_environment_support=not bool(shared),class0_environments=';'.join(sorted(by_label[0])),class1_environments=';'.join(sorted(by_label[1]))))
    pd.DataFrame(rows).to_csv(out/'fingerprint_diversity.csv',index=False)
    pd.DataFrame(phase_rows).to_csv(out/'phase_group_diversity.csv',index=False)
    for row in phase_rows:
        if row['partition']=='train' and row['unique_phase_groups']<row['rows']:
            print(f"[WARNING] {row['task']}: distinct raw training groups map to repeated phase-equivalent states; inspect phase_group_diversity.csv.")
    pd.DataFrame(conflicts,columns=['task','partition','feature_hash','rows','class0','class1']).to_csv(out/'local_label_conflicts.csv',index=False)
    pd.DataFrame(env_rows).to_csv(out/'task_partition_environment_counts.csv',index=False)
    pd.DataFrame(env_summary).to_csv(out/'environment_confounding_audit.csv',index=False)
    # A descriptive label-only baseline for natural flows vs group weighting.
    baseline=[]
    for i,task in enumerate(task_splits,1):
        key=safe_task_key(i,task)
        for part in ('validation','test'):
            y=arrays[f'{key}_y_{part}']; w=arrays[f'{key}_raw_group_weight_{part}']
            # Oracle majority fraction is descriptive, not a trained model.
            baseline.append(dict(task=task,partition=part,flow_majority_fraction=max(np.mean(y==0),np.mean(y==1)),group_weighted_majority_fraction=max(w[y==0].sum(),w[y==1].sum())/w.sum(),constant_classifier_balanced_accuracy=0.5))
    pd.DataFrame(baseline).to_csv(out/'majority_baselines.csv',index=False)
    # Negative-control classifier using ONLY the filename-derived environment.
    # Learned from selected training rows, never from validation/test labels.
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
    environment_baselines=[]
    for i,(task,splits) in enumerate(task_splits.items(),1):
        key=safe_task_key(i,task)
        train=selected[task]; majority=int(train['_local_label'].value_counts().reindex([0,1],fill_value=0).idxmax())
        mapping={env:int(g['_local_label'].value_counts().reindex([0,1],fill_value=0).idxmax()) for env,g in train.groupby('_environment')}
        for part in ('validation','test'):
            f=splits[part]; y=f['_local_label'].to_numpy(dtype=int)
            pred=f['_environment'].map(mapping).fillna(majority).to_numpy(dtype=int)
            w=arrays[f'{key}_raw_group_weight_{part}']
            environment_baselines.append(dict(task=task,partition=part,unseen_environment_rows=int((~f['_environment'].isin(mapping)).sum()),accuracy=accuracy_score(y,pred),balanced_accuracy=balanced_accuracy_score(y,pred),macro_f1=f1_score(y,pred,labels=[0,1],average='macro',zero_division=0),group_weighted_balanced_accuracy=balanced_accuracy_score(y,pred,sample_weight=w),group_weighted_macro_f1=f1_score(y,pred,labels=[0,1],average='macro',sample_weight=w,zero_division=0),training_environment_label_mapping=json.dumps(mapping,sort_keys=True)))
    pd.DataFrame(environment_baselines).to_csv(out/'environment_only_baseline.csv',index=False)


def audit_label_fidelity(arrays, out, seed, chunk=256):
    """Exact maximum fidelity to same-task selected train states, separately by label.

    Scan all evaluation states in chunks for capped runs; for all-flow mode,
    use at most 2048 reference states per class (reported). No data removal or
    model selection is performed from this offline diagnostic.
    """
    rng=np.random.default_rng(seed); rows=[]
    for i,task in enumerate(TASK_REGISTRY,1):
        key=safe_task_key(i,task)
        train=arrays[f'{key}_X_train'].astype(np.float64); yt=arrays[f'{key}_y_train']
        refs=[]
        for label in (0,1):
            ref=train[yt==label]; ref=ref[rng.choice(len(ref),min(len(ref),2048),replace=False)]
            ref/=np.linalg.norm(ref,axis=1,keepdims=True); refs.append(ref)
        for part in ('train','validation','test'):
            if part=='train': continue
            x=arrays[f'{key}_X_{part}']; y=arrays[f'{key}_y_{part}']; maxima=np.empty((len(x),2))
            for lo in range(0,len(x),chunk):
                q=x[lo:lo+chunk].astype(np.float64); q/=np.linalg.norm(q,axis=1,keepdims=True)
                for label in (0,1): maxima[lo:lo+len(q),label]=np.clip(np.max((q@refs[label].T)**2,axis=1),0,1)
            same=maxima[np.arange(len(y)),y]; opposite=maxima[np.arange(len(y)),1-y]
            arrays[f'{key}_max_same_label_fidelity_{part}']=same.astype(np.float32)
            arrays[f'{key}_max_opposite_label_fidelity_{part}']=opposite.astype(np.float32)
            w=arrays[f'{key}_raw_group_weight_{part}']
            for label in (0,1):
                idx=y==label
                rows.append(dict(task=task,partition=part,local_label=label,evaluation_rows=int(idx.sum()),same_label_reference=len(refs[label]),opposite_label_reference=len(refs[1-label]),same_label_ge_0_999=int((same[idx]>=.999).sum()),opposite_label_ge_0_999=int((opposite[idx]>=.999).sum()),opposite_label_ge_0_999_group_weighted_rate=float(np.average(opposite[idx]>=.999,weights=w[idx])),opposite_mean=float(opposite[idx].mean()),opposite_p95=float(np.quantile(opposite[idx],.95))))
    pd.DataFrame(rows).to_csv(out/'label_fidelity_audit.csv',index=False)


def run(
    input_dir: Path,
    output_dir: Path,
    split_mode: str,
    seed: int,
    max_train_per_class: int,
    allow_row_order_fallback: bool,
    n_qubits: int,
    clip_lower_quantile: float,
    clip_upper_quantile: float,
    include_protocol: bool,
    include_ports: bool,
    transform_kind: str,
    scale_floor: float,
    anchor: bool,
    fit_scope: str,
    sample_seed: int,
    min_eval_groups: int = MIN_EVAL_GROUPS,
) -> None:
    configure_feature_set(include_protocol=include_protocol, include_ports=include_ports)
    if split_mode == "capture_holdout":
        raise ValueError("Full six-task capture holdout is infeasible: Webex has three captures shared across two tasks. Use group_disjoint or chronological, or obtain additional captures.")
    if max_train_per_class < 0:
        raise ValueError("max_train_per_class must be zero (no cap) or a positive integer.")
    np.random.seed(seed)
    if not HAS_MATPLOTLIB:
        raise RuntimeError("Install matplotlib to generate the study figures.")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Choose a new or empty output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_six_task_construction(output_dir)
    captures, capture_audit, quality_audit = load_captures(input_dir)
    capture_audit.to_csv(output_dir / "capture_file_audit.csv", index=False)
    if capture_audit["sha256"].duplicated().any():
        raise ValueError("Byte-identical source CSVs under different names; inspect capture_file_audit.csv before continuing.")
    quality_audit.to_csv(output_dir / "data_quality_audit.csv", index=False)
    raw_class_distribution = plot_raw_class_distribution(captures, output_dir)

    task_frames = build_tasks(captures)
    pd.concat([frame[["_task_id", "_original_class", "_source_file", "_capture_start", "_capture_end", "_environment", "_time_window"]].drop_duplicates()
               for _, frame in task_frames], ignore_index=True).to_csv(output_dir / "task_capture_allocation.csv", index=False)
    # Stable task identities/partitions: reorder tasks in the trainer, not in this script.
    task_ids = list(TASK_REGISTRY)
    schedules = [[1,2,3,4,5,6], [1,4,5,2,3,6], [1,3,2,5,4,6], [1,5,4,3,2,6], [1,2,5,3,6,4]]
    (output_dir / "task_schedules.json").write_text(json.dumps({f"S{i}":[task_ids[j-1] for j in seq] for i,seq in enumerate(schedules,1)}, indent=2), encoding="utf-8")
    plot_coverage_heatmaps(output_dir, task_frames, capture_audit)
    if split_mode == "group_disjoint":
        task_splits = split_group_disjoint(task_frames, seed, max_train_per_class, min_eval_groups)
    else:
        task_splits: Dict[str, Dict[str, pd.DataFrame]] = {}
        for task_name, frame in task_frames:
            if split_mode == "chronological":
                task_splits[task_name] = split_chronological(frame, allow_row_order_fallback)
            else:
                task_splits[task_name] = split_capture_holdout(task_name, frame)
    audit_splits(task_splits, require_fingerprint_disjoint=(split_mode == "group_disjoint"))
    duplicate_audit = write_duplicate_feature_audit(
        task_splits, output_dir / "duplicate_feature_audit.csv"
    )
    print(f"Duplicate behavioral-vector groups found: {len(duplicate_audit):,}; "
          "review duplicate_feature_audit.csv for cross-split/task matches.")

    first_task = next(iter(TASK_REGISTRY))
    processor = QuantumAmplitudePreprocessor(
        n_qubits=n_qubits,
        clip_lower_quantile=clip_lower_quantile,
        clip_upper_quantile=clip_upper_quantile,
        transform_kind=transform_kind, scale_floor=scale_floor, anchor=anchor,
    )
    for task_name, splits in task_splits.items():
        counts = splits["train"]["_local_label"].value_counts()
        if max_train_per_class and counts.min() < max_train_per_class:
            raise ValueError(f"{task_name}: insufficient training examples for exact budget {max_train_per_class}: {counts.to_dict()}")

    selected_train_by_task = {
        task: balanced_training_sample(task_splits[task]["train"], max_train_per_class, sample_seed + i)
        for i, task in enumerate(TASK_REGISTRY, 1)
    }
    processor.fit(selected_train_by_task[first_task] if fit_scope == "selected" else task_splits[first_task]["train"])
    processor.fit_scope = fit_scope
    arrays: Dict[str, np.ndarray] = {}
    manifest_rows: List[pd.DataFrame] = []
    class_count_rows: List[Dict[str, Any]] = []
    task_metadata: Dict[str, Any] = {}
    class_to_id = {name: idx for idx, name in enumerate(FILE_REGISTRY.keys())}
    clipping_summary: Dict[str, Dict[str, int]] = {}
    zero_vector_counts: Dict[str, int] = {}
    transformed_row_counts: Dict[str, int] = {}

    for task_index, (task_name, (class0, class1)) in enumerate(TASK_REGISTRY.items(), start=1):
        key = safe_task_key(task_index, task_name)
        split_frames = task_splits[task_name]
        train_full = split_frames["train"]
        train_model = selected_train_by_task[task_name]
        arrays[f"{key}_name"] = np.asarray(task_name)
        task_metadata[task_name] = {
            "class_0": class0,
            "class_1": class1,
            "train_full_rows": int(len(train_full)),
            "train_model_rows": int(len(train_model)),
            "validation_rows": int(len(split_frames["validation"])),
            "test_rows": int(len(split_frames["test"])),
            "split_mode": split_mode,
        }

        for service_name, service_id in ((class0, 0), (class1, 1)):
            class_count_rows.append({
                "task_id": task_name,
                "service_class": service_name,
                "partition": "train_full_before_cap",
                "flow_count": int((train_full["_local_label"] == service_id).sum()),
            })
            class_count_rows.append({
                "task_id": task_name,
                "service_class": service_name,
                "partition": "train_used_by_model",
                "flow_count": int((train_model["_local_label"] == service_id).sum()),
            })
            for split_name in ("validation", "test"):
                class_count_rows.append({
                    "task_id": task_name,
                    "service_class": service_name,
                    "partition": split_name,
                    "flow_count": int((split_frames[split_name]["_local_label"] == service_id).sum()),
                })

        for split_name in ("train", "validation", "test"):
            source = train_model if split_name == "train" else split_frames[split_name]
            X, magnitude, n_zero, clipped = processor.transform(source)
            zero_vector_counts[f"{task_name}/{split_name}"] = n_zero
            clipping_summary[f"{task_name}/{split_name}"] = clipped
            transformed_row_counts[f"{task_name}/{split_name}"] = int(len(source))
            arrays[f"{key}_X_{split_name}"] = X.astype(np.float32)
            # Retained as an optional side channel for magnitude ablations.
            # The standard QHAT input remains the unit-normalized amplitude vector.
            arrays[f"{key}_l2_norm_{split_name}"] = magnitude.astype(np.float32)
            arrays[f"{key}_y_{split_name}"] = source["_local_label"].to_numpy(dtype=np.int64)
            arrays[f"{key}_service_id_{split_name}"] = source["_service_id"].to_numpy(dtype=np.int64)

        # One row per source flow, with explicit split and whether it was kept
        # after optional train-only balancing/downsampling.
        selected_train_ids = set(train_model["_flow_uuid"])
        for split_name, source in split_frames.items():
            manifest = source[["_flow_uuid", "_source_file", "_row_id", "_original_class",
                               "_local_label", "_service_id", "_task_id", "_parsed_time",
                               "_feature_hash", "_split_order", "_environment", "_time_window"]].copy()
            manifest = manifest.rename(columns={
                "_flow_uuid": "flow_uuid", "_source_file": "source_file", "_row_id": "source_row",
                "_original_class": "service_name", "_local_label": "task_binary_label",
                "_service_id": "global_service_id", "_task_id": "task_id", "_parsed_time": "flow_time",
                "_feature_hash": "behavior_feature_hash", "_split_order": "split_order_basis",
                "_environment": "environment_from_filename", "_time_window": "time_window_from_filename",
            })
            ordered_ids = train_model["_flow_uuid"] if split_name == "train" else source["_flow_uuid"]
            manifest["array_row"] = manifest["flow_uuid"].map(
                {flow_id: i for i, flow_id in enumerate(ordered_ids)}).astype("Int64")
            manifest["partition"] = split_name
            manifest["selected_for_model_training"] = (
                manifest["flow_uuid"].isin(selected_train_ids) if split_name == "train" else False
            )
            manifest_rows.append(manifest)

    manifest_all = pd.concat(manifest_rows, ignore_index=True)
    if manifest_all["flow_uuid"].duplicated().any():
        raise RuntimeError("A flow appears more than once in the exported split manifest.")
    manifest_all.to_csv(output_dir / "split_manifest.csv", index=False)
    pd.DataFrame(class_count_rows).to_csv(output_dir / "task_class_counts_by_split.csv", index=False)
    fingerprint_overlap = write_fingerprint_overlap_summary(
        task_splits,
        selected_train_by_task,
        output_dir / "fingerprint_overlap_summary.csv",
    )
    capture_starts = pd.to_datetime(capture_audit["capture_start"], errors="coerce").dropna()
    capture_start_range = (
        [capture_starts.min().isoformat(), capture_starts.max().isoformat()]
        if not capture_starts.empty else []
    )
    clipping_rows = []
    for task_split, feature_counts in clipping_summary.items():
        row_count = transformed_row_counts[task_split]
        task_name, partition = task_split.rsplit("/", 1)
        for feature, clipped_count in feature_counts.items():
            clipping_rows.append({
                "task_id": task_name,
                "partition": partition,
                "feature": feature,
                "transformed_rows": row_count,
                "clipped_values": int(clipped_count),
                "clipped_value_rate": float(clipped_count / row_count) if row_count else 0.0,
                "constant_in_task1_fit": feature in processor.constant_at_fit,
            })
    pd.DataFrame(clipping_rows).to_csv(output_dir / "clipping_audit.csv", index=False)

    audit_encoded_inputs(arrays, output_dir)
    write_diversity_and_conflicts(task_splits, selected_train_by_task, output_dir, arrays)
    audit_label_fidelity(arrays, output_dir, seed)
    plot_diagnostics(arrays, task_splits, pd.DataFrame(class_count_rows), output_dir, seed)
    metadata = {
        "script_sha256": sha256_file(Path(__file__)),
        "dataset_source": "https://huggingface.co/datasets/Afifhaziq/MalayaNetwork_GT",
        "dataset": "MalayaNetwork_GT",
        "task_protocol": "task-incremental binary classification; task identity is available",
        "task_order": list(TASK_REGISTRY.keys()),
        "class_to_global_service_id": class_to_id,
        "tasks": task_metadata,
        "raw_flow_count_by_service": {
            str(row.service_class): int(row.flow_count)
            for row in raw_class_distribution.itertuples(index=False)
        },
        "capture_file_sha256": dict(zip(capture_audit["source_file"], capture_audit["sha256"])),
        "capture_context_note": "Environment/time-window fields are parsed from filenames. Capture start/end are min/max parsed flow timestamps, not verified PCAP recording intervals. Confirm against collection records.",
        "capture_start_time_range": capture_start_range,
        "timestamp_timezone_note": (
            "Timestamp parsing normalizes timezone-aware values to UTC. Naive source timestamps are interpreted "
            "using the declared source timezone for parsing; verify it and capture chronology against collection records."
        ),
        "software_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "n_qubits": processor.n_qubits,
        "amplitude_dimension": processor.vector_dim,
        "behavior_feature_count": len(BEHAVIOR_FEATURES),
        "feature_order": BEHAVIOR_FEATURES,
        "dropped_features": DROPPED_FEATURES,
        "protocol_included": INCLUDE_PROTOCOL,
        "ports_included": INCLUDE_PORTS,
        "split_mode": split_mode,
        "group_split_objective": "per task/class distinct fingerprint quotas primary, flow proportions secondary",
        "min_eval_groups_per_class": min_eval_groups,
        "training_sampling": "distinct unambiguous within-task training fingerprints" if max_train_per_class else "all training rows; no balance or uniqueness guarantee",
        "negative_iat_policy": processor.negative_iat_policy,
        "evaluation_weights": "inverse within-task/partition fingerprint frequency; raw and exact real phase-equivalent variants; full evaluations preserved",
        "split_fraction_targets": {
            "train": TRAIN_FRACTION,
            "validation": VAL_FRACTION,
            "test": TEST_FRACTION,
        },
        "fingerprint_grouping_key": "SHA-256 of fixed 76 baseline numeric features before imputation/scaling (unchanged across feature ablations)",
        "revisit_capture_counts": REVISIT_CAPTURE_COUNTS,
        "capture_order_override": CAPTURE_ORDER_OVERRIDE,
        "timestamp_format": TIMESTAMP_FORMAT,
        "source_timezone_assumption": SOURCE_TIMEZONE,
        "transform_kind": processor.transform_kind,
        "scale_floor": processor.scale_floor,
        "anchor": processor.anchor,
        "clip_quantiles": [processor.clip_lower_quantile, processor.clip_upper_quantile],
        "fit_scope": fit_scope,
        "fit_scope_note": "Selected Task 1 training rows only (selected) or complete Task 1 training partition (full); frozen thereafter",
        "sample_seed": sample_seed,
        "max_train_per_class": max_train_per_class,
        "seed": seed,
        "all_missing_features_in_task1_fit": processor.all_missing_at_fit,
        "constant_features_in_task1_fit": processor.constant_at_fit,
        "features_with_equal_quantile_bounds_unclipped": processor.collapsed_bounds,
        "zero_vector_counts": zero_vector_counts,
        "clipped_value_counts_by_task_split": clipping_summary,
        "fingerprint_split_disjoint": bool(split_mode == "group_disjoint"),
        "encoded_overlap_note": "Exact float32 equality up to global sign; evaluation preserved. Sensitivity masks are offline diagnostics, not model-selection inputs.",
        "fingerprint_overlap_rows_in_evaluation": int(
            fingerprint_overlap[
                (fingerprint_overlap["evaluation_partition"] == "test")
                & (fingerprint_overlap["comparison_scope"] == "all_tasks_train")
            ]["matching_training_fingerprint_rows"].sum()
        ),
        "important_note": (
            "group_disjoint prevents exact behavior-feature fingerprints from crossing train/validation/test "
            "across tasks, but does not establish unseen-capture or unseen-environment generalization. "
            "chronological mode splits rows within the same captures. capture_holdout evaluates held-out "
            "captures and requires at least two captures for each class in every task; it is infeasible for "
            "Task 6 Webex with the current task allocation. None of the default preprocessing settings are "
            "claimed to be optimal; validate them using validation data and sensitivity analyses."
        ),
    }
    with (output_dir / "metadata.json").open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2, default=str)
    processor.save(output_dir / "quantum_amplitude_preprocessor.pkl")
    np.savez_compressed(output_dir / "malaya_qhat_tasks.npz", **arrays)

    # Preserve the pasted training loader's case-sensitive archive keys and val suffix.
    legacy = {}
    for i, task in enumerate(TASK_REGISTRY, 1):
        prefix = safe_task_key(i, task)
        legacy_prefix = f"task_{i}_{task}"
        legacy[f"{legacy_prefix}_name"] = arrays[f"{prefix}_name"]
        for split in ("train", "validation", "test"):
            suffix = "val" if split == "validation" else split
            for field in ("X", "y", "raw_group_weight", "phase_group_weight", "raw_group_id", "phase_group_id", "unambiguous_raw", "unambiguous_phase"):
                legacy[f"{legacy_prefix}_{field}_{suffix}"] = arrays[f"{prefix}_{field}_{split}"]
    np.savez_compressed(output_dir / "malaya_quantum_binary_tasks.npz", **legacy)
    with (output_dir / "task_name_to_index.pkl").open("wb") as stream:
        pickle.dump({name:i for i,name in enumerate(TASK_REGISTRY)}, stream)

    (output_dir / "RUN_COMPLETE").write_text("Preprocessing and exports completed.\n", encoding="utf-8")
    print(f"\nFinished. Artifacts written to: {output_dir.resolve()}")
    print("Review capture_file_audit.csv, split_manifest.csv, duplicate_feature_audit.csv, "
          "and fingerprint_overlap_summary.csv before training.")
    if split_mode == "chronological":
        print("Chronological mode evaluates later rows from the same captures; do not describe it as "
              "held-out-session generalization.")
    elif split_mode == "group_disjoint":
        print("Group-disjoint mode keeps repeated behavior fingerprints in one partition across tasks; "
              "it is not an unseen-session/environment evaluation.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("./csv_output"),
                        help="Root folder containing the class CSV files.")
    parser.add_argument("--output", type=Path, default=None,
                        help="Folder for encoded arrays, metadata, and split manifest. If omitted, a fresh timestamped run directory is used.")
    parser.add_argument(
        "--split-mode",
        choices=("group_disjoint", "chronological", "capture_holdout"),
        default="group_disjoint",
        help=("group_disjoint prevents feature-fingerprint overlap across all partitions/tasks; "
              "chronological splits later rows from the same captures; capture_holdout tests whole captures."),
    )
    parser.add_argument("--min-eval-groups", type=int, default=MIN_EVAL_GROUPS, help="Minimum distinct raw fingerprints per task/class in each group-disjoint evaluation partition.")
    parser.add_argument("--negative-iat-policy", choices=("keep", "missing"), default="keep", help="Keep observed negative IAT minima or treat as missing in a declared sensitivity run; raw fingerprint split unchanged.")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--max-train-per-class", type=int, default=MAX_TRAIN_PER_CLASS,
                        help="Exact distinct unambiguous fingerprints per class (default 256); 0 retains all training rows as a separate ablation.")
    parser.add_argument("--n-qubits", type=int, default=N_QUBITS,
                        help="Amplitude dimension is 2**n_qubits; must fit the selected behavior features.")
    parser.add_argument("--clip-lower-quantile", type=float, default=CLIP_LOWER_QUANTILE)
    parser.add_argument("--clip-upper-quantile", type=float, default=CLIP_UPPER_QUANTILE)
    parser.add_argument("--include-protocol", action="store_true",
                        help="Include protocol as a declared feature ablation.")
    parser.add_argument("--include-ports", action="store_true",
                        help="Include source and destination ports as a declared feature ablation.")
    parser.add_argument("--allow-row-order-fallback", action="store_true",
                        help="Permit row-order splitting when timestamps are unreliable; output records the basis.")
    parser.add_argument("--fit-scope", choices=("selected", "full"), default="selected", help="Fit on selected Task 1 training rows only, or all Task 1 train rows as a declared ablation.")
    parser.add_argument("--sample-seed", type=int, default=SEED, help="Independent seed for sampling training rows; --seed controls split.")
    parser.add_argument("--transform", choices=("signed_log", "linear"), default="signed_log")
    parser.add_argument("--scale-floor", type=float, default=SCALE_FLOOR)
    parser.add_argument("--anchor", action="store_true", help="Append a fixed 1 before normalization as a magnitude-preserving encoding ablation.")
    parser.add_argument("--timestamp-format", default=None, help="Explicit strptime format, e.g. %%d/%%m/%%Y %%H:%%M:%%S")
    parser.add_argument("--source-timezone", default=SOURCE_TIMEZONE)
    parser.add_argument("--bittorrent-revisit", type=int, default=2)
    parser.add_argument("--webex-revisit", type=int, default=1)
    parser.add_argument("--capture-order-json", type=Path, help="Optional JSON dict of class -> verified earliest-to-latest capture filenames")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.output is None:
        from datetime import datetime
        from tempfile import mkdtemp
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output = Path(mkdtemp(prefix=f"malaya_research_output_{stamp}_", dir="."))
        print(f"New output directory: {args.output.resolve()}")
    NEGATIVE_IAT_POLICY = args.negative_iat_policy
    TIMESTAMP_FORMAT = args.timestamp_format
    SOURCE_TIMEZONE = args.source_timezone
    REVISIT_CAPTURE_COUNTS.update(Bittorrent=args.bittorrent_revisit, Webex=args.webex_revisit)
    if args.capture_order_json:
        CAPTURE_ORDER_OVERRIDE.update(json.loads(args.capture_order_json.read_text(encoding="utf-8")))
    run(
        args.input, args.output, args.split_mode, args.seed, args.max_train_per_class,
        args.allow_row_order_fallback, args.n_qubits, args.clip_lower_quantile,
        args.clip_upper_quantile, args.include_protocol, args.include_ports,
        args.transform, args.scale_floor, args.anchor, args.fit_scope, args.sample_seed, args.min_eval_groups,
    )

