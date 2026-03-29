"""Run Problem 1 and Problem 2 in one submission script.

This file is intentionally heavily commented so each step is easy to follow.
"""

# Future annotation behavior keeps type hints cleaner on older runtimes.
from __future__ import annotations

# argparse lets us pass custom folders via command line flags.
import argparse
# ast helps parse list-like strings that are not strict JSON.
import ast
# json helps parse list-like strings that are valid JSON.
import json
# Path gives safe, cross-platform path handling.
from pathlib import Path
# Type hints improve readability and editor help.
from typing import Dict, List

# NumPy is used for array math and numerical operations.
import numpy as np
# Pandas is used for loading and transforming tabular data.
import pandas as pd
# Matplotlib is used for diagnostic plots requested by teammate.
import matplotlib.pyplot as plt
# KMeans variant used in teammate's Problem 1 clustering pipeline.
from sklearn.cluster import MiniBatchKMeans
# ColumnTransformer applies separate preprocessing to numeric/categorical columns.
from sklearn.compose import ColumnTransformer
# Gradient boosting classifier used in Problem 1 skip prediction.
from sklearn.ensemble import HistGradientBoostingClassifier
# Missing-value imputation helper.
from sklearn.impute import SimpleImputer
# Accuracy metric for validation threshold tuning in Problem 1.
from sklearn.metrics import accuracy_score
# Grouped split avoids user leakage in Problem 1 validation.
from sklearn.model_selection import GroupShuffleSplit
# Pipeline chains preprocessing + model into one fit/predict object.
from sklearn.pipeline import Pipeline
# Encodes categoricals and scales numeric cluster vectors.
from sklearn.preprocessing import OneHotEncoder, StandardScaler
# Ridge regressor is the final best model for Problem 2.
from sklearn.linear_model import Ridge


# Global random seed for reproducibility.
RANDOM_SEED = 42
# Competition requires selecting exactly 125 users for promotion.
N_PROMOTIONS = 125

# Centralized file names so path updates are easy.
FILE_STREAMING_TRAIN = "streaming_sessions_train.csv"
FILE_STREAMING_HOLDOUT = "streaming_sessions_holdout.csv"
FILE_TRACKS = "tracks.csv"
FILE_USERS_TRAIN = "users_train.csv"
FILE_USERS_HOLDOUT = "users_holdout.csv"

FILE_SUBMISSION_TASK1 = "streaming_sessions_submission.csv"
FILE_SUBMISSION_TASK2 = "users_submission.csv"

FILE_TASK1_DIAGNOSTICS = "task1_predictions_diagnostic.csv"
FILE_TASK1_PLOT_CLUSTER = "problem1_cluster_size_and_skip_rate.png"
FILE_TASK1_PLOT_ENTROPY = "problem1_entropy_diagnostics.png"
FILE_TASK2_SCORED = "users_scored_ridge.csv"


# Build all data paths from one base folder.
def build_data_paths(data_dir: Path) -> Dict[str, Path]:
    return {
        "streaming_train": data_dir / FILE_STREAMING_TRAIN,
        "streaming_holdout": data_dir / FILE_STREAMING_HOLDOUT,
        "tracks": data_dir / FILE_TRACKS,
        "users_train": data_dir / FILE_USERS_TRAIN,
        "users_holdout": data_dir / FILE_USERS_HOLDOUT,
    }


# Parse list-like strings from CSV cells safely.
def parse_list(s):
    # If already parsed object, return as-is.
    if not isinstance(s, str):
        return s
    # Try strict JSON first.
    try:
        return json.loads(s)
    # Fall back to ast literal parsing (handles "None"-style forms).
    except Exception:
        return ast.literal_eval(s.replace("null", "None"))


# Compute trailing streak length of a value in a binary list.
def compute_streak(binary_list: List[int], value: int) -> int:
    # Start streak at zero.
    streak = 0
    # Walk backward through list (most recent events first).
    for v in reversed(binary_list):
        # If value matches, streak continues.
        if v == value:
            streak += 1
        # First mismatch means streak ends.
        else:
            break
    # Return final streak count.
    return streak


# Convert timestamp into cyclical hour/day features.
def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    # Parse timestamps; invalid timestamps become NaT.
    ts = pd.to_datetime(df["timestamp"], errors="coerce")
    # Extract hour and fill missing as 0.
    hour = ts.dt.hour.fillna(0).astype(float)
    # Extract day-of-week and fill missing as 0.
    dow = ts.dt.dayofweek.fillna(0).astype(float)
    # Work on copy to avoid mutating input DataFrame.
    out = df.copy()
    # Sine/cosine encode hour to preserve circular nature (23 close to 0).
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    # Sine/cosine encode day-of-week.
    out["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    out["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    # Return transformed table.
    return out


# Find the probability threshold that maximizes validation accuracy.
def best_threshold(y_true, p, lo=0.2, hi=0.8, step=0.01):
    # Default threshold and best score trackers.
    best_t, best_acc = 0.5, -1
    # Search thresholds in the provided range.
    for t in np.arange(lo, hi + 1e-9, step):
        # Convert probabilities to hard 0/1 labels at threshold t.
        acc = accuracy_score(y_true, (p >= t).astype(int))
        # Keep threshold if it improves accuracy.
        if acc > best_acc:
            best_t, best_acc = float(t), float(acc)
    # Return best threshold + achieved accuracy.
    return best_t, best_acc


# Create and save teammate-requested Problem 1 diagnostic plots.
def make_problem1_plots(tr: pd.DataFrame, tr_cluster: pd.DataFrame, work_dir: Path, show_plots: bool = False) -> Dict[str, str]:
    # Ensure output directory exists.
    work_dir.mkdir(parents=True, exist_ok=True)

    # Merge labels with assigned cluster for cluster-size and skip-rate plots.
    lbl = tr[["session_id", "y_skip_last"]].merge(
        tr_cluster[["session_id", "cluster_id"]], on="session_id", how="inner"
    )
    # Count how many train sessions are assigned to each cluster.
    counts = tr_cluster["cluster_id"].value_counts().sort_index()
    # Compute skip rate by cluster and align to count index.
    skip_by_c = lbl.groupby("cluster_id")["y_skip_last"].mean().reindex(counts.index)

    # Create first figure with two side-by-side bar charts.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].bar(counts.index.astype(str), counts.values, color="steelblue", edgecolor="black", linewidth=0.5)
    axes[0].set_xlabel("cluster_id")
    axes[0].set_ylabel("Train sessions")
    axes[0].set_title("Cluster sizes (train prefix assignments)")
    axes[0].tick_params(axis="x", rotation=45)

    axes[1].bar(skip_by_c.index.astype(str), skip_by_c.values, color="coral", edgecolor="black", linewidth=0.5)
    axes[1].set_xlabel("cluster_id")
    axes[1].set_ylabel("P(skip last track)")
    axes[1].set_title("Train skip rate by assigned cluster")
    axes[1].tick_params(axis="x", rotation=45)
    ymax = float(skip_by_c.max()) if len(skip_by_c) else 0.0
    axes[1].set_ylim(0, max(ymax * 1.15, 0.01))

    plt.tight_layout()
    plot1_path = work_dir / FILE_TASK1_PLOT_CLUSTER
    fig.savefig(plot1_path, dpi=160, bbox_inches="tight")
    if show_plots:
        plt.show()
    plt.close(fig)

    # Merge labels with entropy for entropy distribution plots.
    ent_lbl = tr[["session_id", "y_skip_last"]].merge(
        tr_cluster[["session_id", "user_cluster_entropy"]], on="session_id", how="inner"
    )

    # Create second figure: entropy distribution + label overlay.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(ent_lbl["user_cluster_entropy"], bins=40, color="steelblue", edgecolor="white", alpha=0.9)
    axes[0].set_xlabel("User cluster entropy (nats)")
    axes[0].set_ylabel("Sessions")
    axes[0].set_title("Distribution of user_cluster_entropy (train)")

    for yval, color, label in [(0, "tab:blue", "played (y=0)"), (1, "tab:orange", "skipped (y=1)")]:
        sub = ent_lbl.loc[ent_lbl["y_skip_last"] == yval, "user_cluster_entropy"]
        axes[1].hist(sub, bins=35, alpha=0.55, color=color, label=label, edgecolor="white")
    axes[1].set_xlabel("User cluster entropy (nats)")
    axes[1].set_ylabel("Sessions")
    axes[1].set_title("Entropy by last-track label (overlaid)")
    axes[1].legend()

    plt.tight_layout()
    plot2_path = work_dir / FILE_TASK1_PLOT_ENTROPY
    fig.savefig(plot2_path, dpi=160, bbox_inches="tight")
    if show_plots:
        plt.show()
    plt.close(fig)

    # Return file paths for console logging.
    return {"plot_cluster_skip": str(plot1_path), "plot_entropy": str(plot2_path)}


# Write Problem 1 submission in template-compatible format.
def write_task1_submission(submission_dir: Path, session_ids: pd.Series, y_hold: np.ndarray) -> Path:
    # Ensure output folder exists.
    submission_dir.mkdir(parents=True, exist_ok=True)
    # Final output path for task 1.
    sub_path = submission_dir / FILE_SUBMISSION_TASK1

    # If template already exists, load it; otherwise create minimal one.
    sub = pd.read_csv(sub_path) if sub_path.exists() else pd.DataFrame({"session_id": session_ids})

    # Ensure session_id column exists.
    if "session_id" not in sub.columns:
        sub.insert(0, "session_id", session_ids.values)

    # Choose prediction column name based on existing template.
    if "predicted_skip_label(0/1)" in sub.columns:
        pred_col = "predicted_skip_label(0/1)"
    elif "predicted_skip_label" in sub.columns:
        pred_col = "predicted_skip_label"
    else:
        pred_col = "predicted_skip_label(0/1)"
        sub[pred_col] = 0

    # If row count mismatches template, rebuild with correct size.
    if len(sub) != len(session_ids):
        sub = pd.DataFrame({"session_id": session_ids.values, pred_col: y_hold.astype(int)})
    else:
        # Default write in order.
        sub[pred_col] = y_hold.astype(int)
        # Robust mapping by ID keeps predictions aligned even if order differs.
        id_to_pred = dict(zip(session_ids.values, y_hold.astype(int)))
        sub[pred_col] = sub["session_id"].map(id_to_pred).fillna(sub[pred_col]).astype(int)

    # Save final CSV.
    sub.to_csv(sub_path, index=False)
    # Return path for reporting.
    return sub_path


def run_problem1_skip_prediction(
    data_dir: Path, submission_dir: Path, work_dir: Path, show_plots: bool = False
) -> Dict[str, str]:
    # Resolve all task data paths from one centralized mapping.
    paths = build_data_paths(data_dir)
    # Load required Task 1 files.
    sessions_train = pd.read_csv(paths["streaming_train"])
    sessions_holdout = pd.read_csv(paths["streaming_holdout"])
    tracks = pd.read_csv(paths["tracks"])

    # Copy to avoid mutating source frames.
    tr = sessions_train.copy()
    ho = sessions_holdout.copy()
    # Parse list-like sequence columns.
    tr["track_seq"] = tr["track_ids"].apply(parse_list)
    tr["label_seq"] = tr["skip_labels"].apply(parse_list)
    ho["track_seq"] = ho["track_ids"].apply(parse_list)
    ho["label_seq"] = ho["skip_labels"].apply(parse_list)

    # Define train target as last skip label and split prefixes.
    tr["target_track_id"] = tr["track_seq"].apply(lambda x: x[-1])
    tr["y_skip_last"] = tr["label_seq"].apply(lambda x: x[-1])
    tr["prefix_tracks"] = tr["track_seq"].apply(lambda x: x[:-1])
    tr["prefix_labels"] = tr["label_seq"].apply(lambda x: x[:-1])

    # Holdout has same structure except no true final label.
    ho["target_track_id"] = ho["track_seq"].apply(lambda x: x[-1])
    ho["prefix_tracks"] = ho["track_seq"].apply(lambda x: x[:-1])
    ho["prefix_labels"] = ho["label_seq"].apply(lambda x: x[:-1])

    # Build per-session history features.
    for df in [tr, ho]:
        df["hist_len"] = df["prefix_labels"].apply(len)
        df["hist_skip_rate"] = df["prefix_labels"].apply(lambda x: float(np.mean(x)) if len(x) > 0 else 0.0)
        df["hist_skip_rate_last3"] = df["prefix_labels"].apply(lambda x: float(np.mean(x[-3:])) if len(x) > 0 else 0.0)
        df["hist_skip_rate_last5"] = df["prefix_labels"].apply(lambda x: float(np.mean(x[-5:])) if len(x) > 0 else 0.0)
        df["prior_skip_streak"] = df["prefix_labels"].apply(lambda x: compute_streak(x, 1))
        df["prior_play_streak"] = df["prefix_labels"].apply(lambda x: compute_streak(x, 0))

    # Base columns retained before track metadata merge.
    base_cols_train = [
        "session_id",
        "timestamp",
        "user_id",
        "session_length",
        "target_track_id",
        "y_skip_last",
        "hist_len",
        "hist_skip_rate",
        "hist_skip_rate_last3",
        "hist_skip_rate_last5",
        "prior_skip_streak",
        "prior_play_streak",
    ]
    # Holdout doesn't contain y label.
    base_cols_hold = [c for c in base_cols_train if c != "y_skip_last"]

    train_base = tr[base_cols_train].copy()
    hold_base = ho[base_cols_hold].copy()

    # Track metadata used for target track.
    track_cols = [
        "track_id",
        "avg_skip_pct",
        "play_count",
        "valence",
        "acousticness",
        "danceability",
        "energy",
        "explicit",
        "instrumentalness",
        "key",
        "liveness",
        "loudness",
        "mode",
        "popularity",
        "speechiness",
        "tempo",
        "year",
    ]
    track_meta = tracks[track_cols].copy()

    train_base = train_base.merge(track_meta, left_on="target_track_id", right_on="track_id", how="left")
    hold_base = hold_base.merge(track_meta, left_on="target_track_id", right_on="track_id", how="left")

    # Lookup for aggregating prefix track mood/audio features.
    track_lookup = tracks.set_index("track_id")[
        [
            "energy",
            "valence",
            "danceability",
            "acousticness",
            "tempo",
            "loudness",
            "speechiness",
            "instrumentalness",
            "popularity",
            "year",
            "explicit",
        ]
    ]

    # Aggregate a variable-length prefix track list into fixed-length numeric vector.
    def prefix_track_agg(track_ids):
        # Default feature values when no valid tracks are present.
        base = {
            "pfx_energy_mean": 0.0,
            "pfx_valence_mean": 0.0,
            "pfx_dance_mean": 0.0,
            "pfx_acoustic_mean": 0.0,
            "pfx_tempo_mean": 0.0,
            "pfx_loudness_mean": 0.0,
            "pfx_speech_mean": 0.0,
            "pfx_instr_mean": 0.0,
            "pfx_pop_mean": 0.0,
            "pfx_year_mean": 0.0,
            "pfx_explicit_rate": 0.0,
            "pfx_energy_std": 0.0,
            "pfx_valence_std": 0.0,
        }
        # Empty prefix -> return defaults.
        if not track_ids:
            return base
        # Select track rows for this prefix and drop fully-missing rows.
        sub = track_lookup.reindex(track_ids).dropna(how="all")
        # No usable rows -> return defaults.
        if len(sub) == 0:
            return base
        # Compute aggregate moments/rates for clustering.
        return {
            "pfx_energy_mean": float(sub["energy"].mean()),
            "pfx_valence_mean": float(sub["valence"].mean()),
            "pfx_dance_mean": float(sub["danceability"].mean()),
            "pfx_acoustic_mean": float(sub["acousticness"].mean()),
            "pfx_tempo_mean": float(sub["tempo"].mean()),
            "pfx_loudness_mean": float(sub["loudness"].mean()),
            "pfx_speech_mean": float(sub["speechiness"].mean()),
            "pfx_instr_mean": float(sub["instrumentalness"].mean()),
            "pfx_pop_mean": float(sub["popularity"].mean()),
            "pfx_year_mean": float(sub["year"].mean()),
            "pfx_explicit_rate": float(sub["explicit"].mean()),
            "pfx_energy_std": float(sub["energy"].std(ddof=0)) if len(sub) > 1 else 0.0,
            "pfx_valence_std": float(sub["valence"].std(ddof=0)) if len(sub) > 1 else 0.0,
        }

    # Create prefix aggregate tables.
    tr_agg = tr["prefix_tracks"].apply(prefix_track_agg).apply(pd.Series)
    ho_agg = ho["prefix_tracks"].apply(prefix_track_agg).apply(pd.Series)

    # Build clustering design matrices.
    tr_cluster = pd.concat(
        [
            tr[
                [
                    "session_id",
                    "user_id",
                    "hist_len",
                    "hist_skip_rate",
                    "hist_skip_rate_last3",
                    "hist_skip_rate_last5",
                    "prior_skip_streak",
                    "prior_play_streak",
                    "timestamp",
                ]
            ].reset_index(drop=True),
            tr_agg.reset_index(drop=True),
        ],
        axis=1,
    )
    ho_cluster = pd.concat(
        [
            ho[
                [
                    "session_id",
                    "user_id",
                    "hist_len",
                    "hist_skip_rate",
                    "hist_skip_rate_last3",
                    "hist_skip_rate_last5",
                    "prior_skip_streak",
                    "prior_play_streak",
                    "timestamp",
                ]
            ].reset_index(drop=True),
            ho_agg.reset_index(drop=True),
        ],
        axis=1,
    )

    # Add cyclical time context.
    tr_cluster = add_time_features(tr_cluster)
    ho_cluster = add_time_features(ho_cluster)
    # Exclude identifiers from clustering feature matrix.
    cluster_features = [c for c in tr_cluster.columns if c not in ["session_id", "user_id", "timestamp"]]

    # Prepare train/holdout cluster matrices.
    Xc_train = tr_cluster[cluster_features].copy()
    Xc_hold = ho_cluster[cluster_features].copy()
    # Median-fill missing values before scaling/kmeans.
    med = Xc_train.median(numeric_only=True)
    Xc_train = Xc_train.fillna(med)
    Xc_hold = Xc_hold.fillna(med)

    # Standardize so all cluster dimensions contribute comparably.
    scaler = StandardScaler()
    Z_train = scaler.fit_transform(Xc_train)
    Z_hold = scaler.transform(Xc_hold)

    # Fit MiniBatchKMeans (scalable on large session table).
    kmeans = MiniBatchKMeans(n_clusters=20, random_state=RANDOM_SEED, batch_size=4096, n_init=10)
    train_cluster_id = kmeans.fit_predict(Z_train)
    hold_cluster_id = kmeans.predict(Z_hold)
    D_train = kmeans.transform(Z_train)
    D_hold = kmeans.transform(Z_hold)

    # Store hard cluster assignment and nearest-centroid distances.
    tr_cluster["cluster_id"] = train_cluster_id
    ho_cluster["cluster_id"] = hold_cluster_id
    tr_cluster["cluster_min_dist"] = D_train.min(axis=1)
    ho_cluster["cluster_min_dist"] = D_hold.min(axis=1)
    tr_cluster["cluster_second_dist"] = np.partition(D_train, 1, axis=1)[:, 1]
    ho_cluster["cluster_second_dist"] = np.partition(D_hold, 1, axis=1)[:, 1]

    # Build user-cluster affinity table P(cluster|user) from TRAIN only.
    uc = tr_cluster.groupby(["user_id", "cluster_id"]).size().rename("cnt").reset_index()
    user_tot = uc.groupby("user_id")["cnt"].sum().rename("tot").reset_index()
    uc = uc.merge(user_tot, on="user_id", how="left")
    uc["p_user_cluster"] = uc["cnt"] / uc["tot"]

    uc_wide = uc.pivot(index="user_id", columns="cluster_id", values="p_user_cluster").fillna(0.0)
    uc_wide.columns = [f"uc_prob_{int(c)}" for c in uc_wide.columns]
    uc_wide = uc_wide.reset_index()
    prob_cols = [c for c in uc_wide.columns if c.startswith("uc_prob_")]

    # Entropy summarizes how spread a user's sessions are across clusters.
    def entropy_row(vals):
        vals = np.array(vals, dtype=float)
        vals = vals[vals > 0]
        return 0.0 if len(vals) == 0 else float(-(vals * np.log(vals)).sum())

    uc_wide["user_cluster_entropy"] = uc_wide[prob_cols].apply(lambda r: entropy_row(r.values), axis=1)
    tr_cluster = tr_cluster.merge(uc_wide, on="user_id", how="left")
    ho_cluster = ho_cluster.merge(uc_wide, on="user_id", how="left")

    # For each session row, fetch the user's probability for that assigned cluster.
    def assigned_prob(df):
        out = []
        for _, r in df.iterrows():
            c = int(r["cluster_id"])
            col = f"uc_prob_{c}"
            out.append(float(r[col]) if col in df.columns else 0.0)
        return np.array(out)

    tr_cluster["user_assigned_cluster_prob"] = assigned_prob(tr_cluster)
    ho_cluster["user_assigned_cluster_prob"] = assigned_prob(ho_cluster)
    for df in [tr_cluster, ho_cluster]:
        df[prob_cols] = df[prob_cols].fillna(0.0)
        df["user_cluster_entropy"] = df["user_cluster_entropy"].fillna(0.0)
        df["user_assigned_cluster_prob"] = df["user_assigned_cluster_prob"].fillna(0.0)

    # Generate teammate-requested cluster/entropy diagnostic plots.
    plot_info = make_problem1_plots(tr, tr_cluster, work_dir, show_plots=show_plots)

    # Cluster-derived features to merge into supervised model table.
    cluster_add_cols = [
        "session_id",
        "cluster_id",
        "cluster_min_dist",
        "cluster_second_dist",
        "user_assigned_cluster_prob",
        "user_cluster_entropy",
    ] + prob_cols
    train_hybrid = train_base.merge(tr_cluster[cluster_add_cols], on="session_id", how="left")
    hold_hybrid = hold_base.merge(ho_cluster[cluster_add_cols], on="session_id", how="left")

    # Baseline supervised features (without cluster context).
    base_numeric = [
        "session_length",
        "hist_len",
        "hist_skip_rate",
        "hist_skip_rate_last3",
        "hist_skip_rate_last5",
        "prior_skip_streak",
        "prior_play_streak",
        "avg_skip_pct",
        "play_count",
        "valence",
        "acousticness",
        "danceability",
        "energy",
        "explicit",
        "instrumentalness",
        "key",
        "liveness",
        "loudness",
        "mode",
        "popularity",
        "speechiness",
        "tempo",
        "year",
    ]
    # Hybrid-only extra features.
    hybrid_extra = [
        "cluster_id",
        "cluster_min_dist",
        "cluster_second_dist",
        "user_assigned_cluster_prob",
        "user_cluster_entropy",
    ] + prob_cols
    hybrid_numeric = base_numeric + hybrid_extra

    # Validation target labels.
    y = train_hybrid["y_skip_last"].astype(int)
    # Grouped split prevents same user in both train and validation.
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_SEED)
    tr_idx, va_idx = next(gss.split(train_hybrid, y, groups=train_hybrid["user_id"]))
    tr_split = train_hybrid.iloc[tr_idx]
    va_split = train_hybrid.iloc[va_idx]

    # Evaluate one feature set with HistGB classifier and tuned threshold.
    def eval_gb(df_tr, df_va, feats):
        Xtr = df_tr[feats].copy()
        Xva = df_va[feats].copy()
        med_local = Xtr.median(numeric_only=True)
        Xtr = Xtr.fillna(med_local)
        Xva = Xva.fillna(med_local)
        # Fixed model hyperparameters from teammate pipeline.
        m = HistGradientBoostingClassifier(
            learning_rate=0.06,
            max_depth=8,
            max_iter=350,
            min_samples_leaf=40,
            random_state=RANDOM_SEED,
        )
        m.fit(Xtr, df_tr["y_skip_last"].astype(int))
        p = m.predict_proba(Xva)[:, 1]
        t, acc = best_threshold(df_va["y_skip_last"].astype(int), p)
        return t, acc

    t_base, acc_base = eval_gb(tr_split, va_split, base_numeric)
    t_hybrid, acc_hybrid = eval_gb(tr_split, va_split, hybrid_numeric)

    # Keep hybrid only if it validates at least as well as baseline.
    if acc_hybrid >= acc_base:
        winner = "hybrid_cluster_gb"
        final_feats = hybrid_numeric
        final_t = t_hybrid
    else:
        winner = "baseline_gb"
        final_feats = base_numeric
        final_t = t_base

    # Refit winner on full training data for holdout scoring.
    Xfull = train_hybrid[final_feats].copy()
    med_full = Xfull.median(numeric_only=True)
    Xfull = Xfull.fillna(med_full)
    Xhold = hold_hybrid[final_feats].copy().fillna(med_full)

    # Final winner model instance.
    final_model = HistGradientBoostingClassifier(
        learning_rate=0.06,
        max_depth=8,
        max_iter=350,
        min_samples_leaf=40,
        random_state=RANDOM_SEED,
    )
    final_model.fit(Xfull, train_hybrid["y_skip_last"].astype(int))
    p_hold = final_model.predict_proba(Xhold)[:, 1]
    y_hold = (p_hold >= final_t).astype(int)

    # Write task 1 submission file.
    task1_sub_path = write_task1_submission(submission_dir, sessions_holdout["session_id"], y_hold)

    # Save diagnostics for analysis/debugging.
    diagnostics_path = work_dir / FILE_TASK1_DIAGNOSTICS
    diag = pd.DataFrame(
        {
            "session_id": sessions_holdout["session_id"].values,
            "predicted_skip_label": y_hold.astype(int),
            "pred_skip_proba": p_hold,
            "winner_model": winner,
        }
    )
    diag.to_csv(diagnostics_path, index=False)

    # Return summary info for console printing.
    return {
        "task1_submission": str(task1_sub_path),
        "task1_diagnostics": str(diagnostics_path),
        "task1_winner": winner,
        "task1_pred_skip_rate": f"{float(np.mean(y_hold)):.4f}",
        "task1_plot_cluster_skip": plot_info["plot_cluster_skip"],
        "task1_plot_entropy": plot_info["plot_entropy"],
    }


def add_problem2_features(df: pd.DataFrame) -> pd.DataFrame:
    # Copy to avoid mutating caller's DataFrame.
    out = df.copy()
    # Robust age representation.
    out["age_clipped"] = out["age"].clip(13, 90)
    out["age_outlier_flag"] = ((out["age"] < 13) | (out["age"] > 90)).astype(int)
    # Behavior intensity features.
    out["likes_per_play"] = out["liked_song_count"] / out["play_count"].replace(0, np.nan)
    out["uniques_per_play"] = out["unique_song_count"] / out["play_count"].replace(0, np.nan)
    out["skip_x_play"] = out["avg_skip_pct"] * out["play_count"]
    # Return engineered table.
    return out


def make_problem2_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    # Split columns by data type.
    num_cols = X.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    # Numeric: median impute. Categorical: mode impute + one-hot.
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imp", SimpleImputer(strategy="median"))]), num_cols),
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_cols,
            ),
        ]
    )


def write_task2_submission(submission_dir: Path, users_holdout: pd.DataFrame, top_ids: set) -> Path:
    # Ensure folder exists.
    submission_dir.mkdir(parents=True, exist_ok=True)
    # Output path for task 2.
    sub_path = submission_dir / FILE_SUBMISSION_TASK2

    # Load existing template if present, else create minimal one.
    if sub_path.exists():
        sub = pd.read_csv(sub_path)
    else:
        sub = pd.DataFrame({"user_id": users_holdout["user_id"].values})

    # Ensure user_id column exists.
    if "user_id" not in sub.columns:
        sub.insert(0, "user_id", users_holdout["user_id"].values)

    # Determine expected prediction column name.
    if "selected(0/1)" in sub.columns:
        pred_col = "selected(0/1)"
    elif "selected" in sub.columns:
        pred_col = "selected"
    else:
        pred_col = "selected(0/1)"
        sub[pred_col] = 0

    # If row count mismatch, rebuild clean frame with correct IDs.
    if len(sub) != len(users_holdout):
        sub = pd.DataFrame({"user_id": users_holdout["user_id"].values})

    # Mark promoted users.
    sub[pred_col] = sub["user_id"].isin(top_ids).astype(int)
    # Save CSV.
    sub.to_csv(sub_path, index=False)
    # Return path for reporting.
    return sub_path


def run_problem2_clv_allocation(data_dir: Path, submission_dir: Path, work_dir: Path) -> Dict[str, str]:
    # Resolve all task data paths from one centralized mapping.
    paths = build_data_paths(data_dir)
    # Load Task 2 files.
    users_train = pd.read_csv(paths["users_train"])
    users_holdout = pd.read_csv(paths["users_holdout"])

    # Build feature matrices.
    X_train = add_problem2_features(users_train.drop(columns=["future_clv", "user_id"]))
    y_train = users_train["future_clv"].to_numpy()
    X_hold = add_problem2_features(users_holdout.drop(columns=["user_id"]))

    # Fit Ridge pipeline.
    pre = make_problem2_preprocessor(X_train)
    model = Pipeline([("pre", pre), ("model", Ridge(alpha=6.0))])
    model.fit(X_train, y_train)

    # Score holdout users.
    pred = model.predict(X_hold)
    scored = users_holdout[["user_id"]].copy()
    scored["predicted_clv"] = pred
    scored = scored.sort_values("predicted_clv", ascending=False).reset_index(drop=True)
    scored["rank"] = np.arange(1, len(scored) + 1)

    # Select top 125 for promotion.
    top_ids = set(scored.head(N_PROMOTIONS)["user_id"])
    task2_sub_path = write_task2_submission(submission_dir, users_holdout, top_ids)

    # Save scored ranking for diagnostics/comparison.
    scored_path = work_dir / FILE_TASK2_SCORED
    scored.to_csv(scored_path, index=False)

    # Compute predicted capture summary.
    total_pred = float(scored["predicted_clv"].sum())
    top_pred = float(scored.head(N_PROMOTIONS)["predicted_clv"].sum())
    capture_pct = (top_pred / total_pred * 100.0) if total_pred else 0.0

    # Return summary info for console printing.
    return {
        "task2_submission": str(task2_sub_path),
        "task2_scored": str(scored_path),
        "task2_selected": str(len(top_ids)),
        "task2_pred_capture_pct": f"{capture_pct:.4f}",
    }


def main():
    # Build CLI parser so script can run with custom folders.
    parser = argparse.ArgumentParser(description="Combined DataHack 2026 submission generator.")
    parser.add_argument(
        "--data-dir",
        default="Data",
        help="Directory containing streaming_sessions_*.csv, users_*.csv, tracks.csv",
    )
    parser.add_argument(
        "--submission-dir",
        default="submission",
        help="Directory for final submission CSVs",
    )
    parser.add_argument(
        "--work-dir",
        default="outputs_combined",
        help="Directory for diagnostics and scored files",
    )
    parser.add_argument(
        "--show-plots",
        action="store_true",
        help="Show plots interactively in addition to saving PNG files",
    )
    # Parse command-line args.
    args = parser.parse_args()

    # Convert arg strings to Path objects.
    data_dir = Path(args.data_dir)
    submission_dir = Path(args.submission_dir)
    work_dir = Path(args.work_dir)
    # Ensure work directory exists.
    work_dir.mkdir(parents=True, exist_ok=True)

    # Run Task 1 pipeline.
    print("Running Problem 1 (skip prediction)...")
    task1_info = run_problem1_skip_prediction(
        data_dir, submission_dir, work_dir, show_plots=args.show_plots
    )
    print(task1_info)

    # Run Task 2 pipeline.
    print("\nRunning Problem 2 (CLV promotion allocation)...")
    task2_info = run_problem2_clv_allocation(data_dir, submission_dir, work_dir)
    print(task2_info)

    # Print final output locations.
    print("\nDone. Final files:")
    print(" -", submission_dir / FILE_SUBMISSION_TASK1)
    print(" -", submission_dir / FILE_SUBMISSION_TASK2)


# Standard Python entrypoint guard.
if __name__ == "__main__":
    # Execute main flow.
    main()