"""Run Problem 1 (skip prediction) and Problem 2 (CLV promotion allocation).

Usage:
    python solution.py --data-dir data --submission-dir submission --work-dir outputs_combined
"""

# Allow postponed evaluation of type hints so they work cleanly on Python 3.9.
from __future__ import annotations

# Standard library imports.
import argparse           # CLI argument parsing
import ast                # Fallback parser for Python-style list strings
import json               # Primary parser for JSON-formatted list strings
from pathlib import Path  # Cross-platform file path handling
from typing import Dict, List  # Type hint aliases

# Third-party imports.
import numpy as np              # Array math and numerical operations
import pandas as pd             # Tabular data loading and manipulation
import matplotlib.pyplot as plt # Diagnostic plot generation

# scikit-learn — clustering, supervised learning, and preprocessing.
from sklearn.cluster import MiniBatchKMeans                   # Scalable k-means for session clustering
from sklearn.compose import ColumnTransformer                 # Apply different transforms per column type
from sklearn.ensemble import HistGradientBoostingClassifier   # Main Task 1 classifier
from sklearn.impute import SimpleImputer                      # Fill missing values
from sklearn.linear_model import Ridge                        # Main Task 2 regressor
from sklearn.metrics import accuracy_score                    # Threshold tuning metric
from sklearn.model_selection import GroupShuffleSplit         # User-grouped train/val split
from sklearn.pipeline import Pipeline                         # Chain preprocessing + model
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # Feature encoding and scaling


# ===========================================================================
# GLOBAL CONSTANTS
# ===========================================================================

# Fixed random seed — ensures reproducibility across all stochastic steps.
RANDOM_SEED = 42

# Competition rule: select exactly this many users for promotion in Task 2.
N_PROMOTIONS = 125

# Task 1 — KMeans: 20 clusters balances listening-mode granularity vs. stability on 269K sessions.
N_CLUSTERS = 20
# Mini-batch size for MiniBatchKMeans — large enough for stable updates, small enough to be fast.
CLUSTER_BATCH_SIZE = 4096

# Task 1 — HistGradientBoosting hyperparameters, tuned on the grouped validation split.
HGBC_LEARNING_RATE = 0.06    # Lower learning rate requires more trees but generalizes better
HGBC_MAX_DEPTH = 8            # Moderate depth avoids overfitting on noisy skip labels
HGBC_MAX_ITER = 350           # Number of boosting rounds
HGBC_MIN_SAMPLES_LEAF = 40    # Minimum leaf size — acts as regularization

# Task 2 — Ridge alpha: chosen via cross-validation; higher = more shrinkage on 4.5K training users.
RIDGE_ALPHA = 6.0

# Task 2 — Age feature clipping: values outside [13, 90] are biologically implausible.
AGE_MIN, AGE_MAX = 13, 90

# Task 1 — Threshold search range for converting skip probabilities to binary labels.
THRESHOLD_LO   = 0.2   # Lower bound of threshold sweep
THRESHOLD_HI   = 0.8   # Upper bound of threshold sweep
THRESHOLD_STEP = 0.01  # Step size between candidate thresholds

# ---------------------------------------------------------------------------
# Input file names — centralized so renaming only requires one change.
# ---------------------------------------------------------------------------
FILE_STREAMING_TRAIN   = "streaming_sessions_train.csv"    # 269K labeled training sessions
FILE_STREAMING_HOLDOUT = "streaming_sessions_holdout.csv"  # 500 holdout sessions (Task 1 test set)
FILE_TRACKS            = "tracks.csv"                      # 1M+ track audio features
FILE_USERS_TRAIN       = "users_train.csv"                 # 4,500 users with known future CLV
FILE_USERS_HOLDOUT     = "users_holdout.csv"               # 500 at-risk users (Task 2 test set)

# Output file names for submissions and diagnostics.
FILE_SUBMISSION_TASK1    = "streaming_sessions_submission.csv"  # Task 1 prediction output
FILE_SUBMISSION_TASK2    = "users_submission.csv"               # Task 2 selection output
FILE_TASK1_DIAGNOSTICS   = "task1_predictions_diagnostic.csv"   # Per-session prediction details
FILE_TASK1_PLOT_CLUSTER  = "problem1_cluster_size_and_skip_rate.png"  # Cluster diagnostic plot
FILE_TASK1_PLOT_ENTROPY  = "problem1_entropy_diagnostics.png"         # Entropy diagnostic plot
FILE_TASK2_SCORED        = "users_scored_ridge.csv"             # Holdout users ranked by predicted CLV


# ===========================================================================
# SHARED UTILITY
# ===========================================================================


def build_data_paths(data_dir: Path) -> Dict[str, Path]:
    """Return a mapping of logical dataset names to their full file paths.

    Used by both Task 1 and Task 2 pipelines.
    """
    return {
        "streaming_train":   data_dir / FILE_STREAMING_TRAIN,    # labeled sessions
        "streaming_holdout": data_dir / FILE_STREAMING_HOLDOUT,  # unlabeled sessions
        "tracks":            data_dir / FILE_TRACKS,             # audio metadata
        "users_train":       data_dir / FILE_USERS_TRAIN,        # CLV-labeled users
        "users_holdout":     data_dir / FILE_USERS_HOLDOUT,      # at-risk users
    }


# ===========================================================================
# TASK 1 — SKIP PREDICTION
# ===========================================================================
#
# Goal: predict whether the last track in each holdout session will be skipped.
#
# Approach:
#   1. Parse session sequences and extract skip-history features (streaks, rates).
#   2. Aggregate audio features of the prefix tracks into per-session vectors.
#   3. Cluster sessions with MiniBatchKMeans to capture listening "modes".
#   4. Derive per-user cluster affinity P(cluster|user) and entropy.
#   5. Train HistGradientBoosting; compare baseline vs cluster-augmented features.
#   6. Refit the better model on full training data and predict holdout labels.


# ---------------------------------------------------------------------------
# Task 1 — Parsing helpers
# ---------------------------------------------------------------------------


def parse_list(s) -> list:
    """Parse a list-like string stored in a CSV cell into a Python list.

    The streaming CSV stores track_ids and skip_labels as stringified lists,
    e.g. '[1234, 5678]' or "['abc', None]". We try JSON first (stricter and
    faster), then fall back to ast.literal_eval for Python-style None values.
    """
    # If the value was already parsed (e.g. by a previous apply), return as-is.
    if not isinstance(s, str):
        return s
    # Attempt strict JSON parsing — handles '[1, 2, 3]' cleanly.
    try:
        return json.loads(s)
    # Fall back to Python literal eval — handles "None" instead of "null".
    except Exception:
        return ast.literal_eval(s.replace("null", "None"))


def compute_streak(binary_list: List[int], value: int) -> int:
    """Return the length of the trailing run of ``value`` in ``binary_list``.

    Example: compute_streak([0, 1, 1, 1], 1) → 3

    Used to measure whether a user is currently on a skip streak (value=1)
    or a continuous play streak (value=0) right before the target track.
    A long skip streak is a strong signal the user is disengaged.
    """
    streak = 0                    # Initialize streak counter
    for v in reversed(binary_list):  # Walk backward from most recent event
        if v == value:
            streak += 1           # Value matches — streak continues
        else:
            break                 # First mismatch ends the streak
    return streak


# ---------------------------------------------------------------------------
# Task 1 — Feature engineering helpers
# ---------------------------------------------------------------------------


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Append cyclical hour-of-day and day-of-week features to a DataFrame.

    Raw integers (e.g. hour=23, hour=0) look far apart but are actually adjacent.
    Sine/cosine encoding wraps them onto a circle so the model sees correct distances.
    Returns a copy — does not mutate the input.
    """
    # Parse the timestamp column; invalid values become NaT.
    ts = pd.to_datetime(df["timestamp"], errors="coerce")
    # Extract hour (0–23) and day-of-week (0=Mon … 6=Sun); fill NaT as 0.
    hour = ts.dt.hour.fillna(0).astype(float)
    dow  = ts.dt.dayofweek.fillna(0).astype(float)
    out = df.copy()  # Work on a copy to avoid mutating the caller's DataFrame
    # Encode hour cyclically: sin/cos pair covers the 24-hour cycle.
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    # Encode day-of-week cyclically: sin/cos pair covers the 7-day cycle.
    out["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    out["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    return out


def aggregate_prefix_tracks(track_ids: list, track_lookup: pd.DataFrame) -> dict:
    """Aggregate audio features of the tracks that precede the target track.

    Converts a variable-length list of track IDs into a fixed-length feature
    vector (means and stds of key audio dimensions) suitable for clustering
    and supervised models.  Falls back to zeros when no tracks are found.
    """
    # Default values returned when the prefix is empty or has no known tracks.
    defaults = {
        "pfx_energy_mean":   0.0,  # Mean energy of prefix tracks
        "pfx_valence_mean":  0.0,  # Mean valence (mood positivity)
        "pfx_dance_mean":    0.0,  # Mean danceability
        "pfx_acoustic_mean": 0.0,  # Mean acousticness
        "pfx_tempo_mean":    0.0,  # Mean tempo (BPM)
        "pfx_loudness_mean": 0.0,  # Mean loudness (dB)
        "pfx_speech_mean":   0.0,  # Mean speechiness
        "pfx_instr_mean":    0.0,  # Mean instrumentalness
        "pfx_pop_mean":      0.0,  # Mean popularity score
        "pfx_year_mean":     0.0,  # Mean release year
        "pfx_explicit_rate": 0.0,  # Fraction of explicit tracks
        "pfx_energy_std":    0.0,  # Std of energy (mood consistency)
        "pfx_valence_std":   0.0,  # Std of valence (mood consistency)
    }
    # Empty prefix — nothing listened to before the target track.
    if not track_ids:
        return defaults
    # Look up all prefix tracks in the metadata index; drop any unknown IDs.
    sub = track_lookup.reindex(track_ids).dropna(how="all")
    # No valid rows (all track IDs were unknown) — return defaults.
    if len(sub) == 0:
        return defaults
    # Compute aggregate statistics across all valid prefix tracks.
    return {
        "pfx_energy_mean":   float(sub["energy"].mean()),
        "pfx_valence_mean":  float(sub["valence"].mean()),
        "pfx_dance_mean":    float(sub["danceability"].mean()),
        "pfx_acoustic_mean": float(sub["acousticness"].mean()),
        "pfx_tempo_mean":    float(sub["tempo"].mean()),
        "pfx_loudness_mean": float(sub["loudness"].mean()),
        "pfx_speech_mean":   float(sub["speechiness"].mean()),
        "pfx_instr_mean":    float(sub["instrumentalness"].mean()),
        "pfx_pop_mean":      float(sub["popularity"].mean()),
        "pfx_year_mean":     float(sub["year"].mean()),
        "pfx_explicit_rate": float(sub["explicit"].mean()),  # mean of 0/1 flag = fraction
        # Standard deviations only meaningful with ≥2 tracks.
        "pfx_energy_std":  float(sub["energy"].std(ddof=0)) if len(sub) > 1 else 0.0,
        "pfx_valence_std": float(sub["valence"].std(ddof=0)) if len(sub) > 1 else 0.0,
    }


# ---------------------------------------------------------------------------
# Task 1 — Clustering helpers
# ---------------------------------------------------------------------------


def cluster_entropy(prob_values) -> float:
    """Compute Shannon entropy of a user's cluster probability distribution.

    H = -sum(p * log(p)) over all clusters with p > 0.

    High entropy → sessions spread across many clusters (eclectic listener).
    Low entropy  → sessions concentrate in few clusters (specialized listener).
    Entropy is used as a feature to help the classifier understand user consistency.
    """
    vals = np.array(prob_values, dtype=float)  # Convert to float numpy array
    vals = vals[vals > 0]                       # Drop zeros to avoid log(0)
    # Empty distribution (user has no cluster assignments) → entropy of 0.
    return 0.0 if len(vals) == 0 else float(-(vals * np.log(vals)).sum())


def lookup_assigned_cluster_prob(df: pd.DataFrame) -> np.ndarray:
    """For each session, return the user's P(cluster) for their assigned cluster.

    Instead of a slow row-by-row loop, this builds a (n_sessions × n_clusters)
    matrix from the uc_prob_* columns, then uses the cluster_id column as a
    column index to extract the relevant probability in one vectorized step.
    """
    # Find all user-cluster probability columns in the DataFrame.
    prob_cols = [c for c in df.columns if c.startswith("uc_prob_")]
    # No probability columns present — return zeros for all sessions.
    if not prob_cols:
        return np.zeros(len(df))
    # Stack probability columns into a 2-D array: shape (n_sessions, n_clusters).
    prob_matrix = df[prob_cols].values
    # Map cluster integer IDs to their column position in prob_matrix.
    col_to_idx = {int(c.split("_")[-1]): i for i, c in enumerate(prob_cols)}
    # Get each session's assigned cluster ID as an integer array.
    cluster_ids = df["cluster_id"].astype(int).values
    # Convert cluster IDs to column indices (-1 for any cluster not in the mapping).
    col_indices = np.array([col_to_idx.get(c, -1) for c in cluster_ids])
    # Index the matrix: use np.maximum to clamp -1 to 0 (safe fallback), then mask.
    return np.where(
        col_indices >= 0,                                                     # Known cluster
        prob_matrix[np.arange(len(df)), np.maximum(col_indices, 0)],         # Look up probability
        0.0,                                                                  # Unknown cluster → 0
    )


# ---------------------------------------------------------------------------
# Task 1 — Model evaluation helper
# ---------------------------------------------------------------------------


def evaluate_gradient_boost(
    df_tr: pd.DataFrame,
    df_va: pd.DataFrame,
    feats: List[str],
    random_state: int = RANDOM_SEED,
) -> tuple:
    """Train a HistGradientBoostingClassifier and return (threshold, accuracy).

    Fills missing feature values with the training-set median (computed on
    df_tr only to prevent leakage), fits the classifier on df_tr, predicts
    probabilities on df_va, and finds the threshold that maximises accuracy.
    """
    # Slice to the requested feature columns for train and validation.
    X_tr = df_tr[feats].copy()
    X_va = df_va[feats].copy()
    # Compute median on training set only — using validation data would leak.
    train_median = X_tr.median(numeric_only=True)
    X_tr = X_tr.fillna(train_median)  # Fill train NaNs with training median
    X_va = X_va.fillna(train_median)  # Fill val NaNs with same training median
    # Build and fit the classifier with fixed hyperparameters.
    clf = HistGradientBoostingClassifier(
        learning_rate=HGBC_LEARNING_RATE,
        max_depth=HGBC_MAX_DEPTH,
        max_iter=HGBC_MAX_ITER,
        min_samples_leaf=HGBC_MIN_SAMPLES_LEAF,
        random_state=random_state,
    )
    clf.fit(X_tr, df_tr["y_skip_last"].astype(int))  # Train on labeled sessions
    val_proba = clf.predict_proba(X_va)[:, 1]         # P(skip=1) on validation set
    # Search for the threshold that maximises validation accuracy.
    threshold, acc = best_threshold(df_va["y_skip_last"].astype(int), val_proba)
    return threshold, acc


def best_threshold(y_true, proba, lo=THRESHOLD_LO, hi=THRESHOLD_HI, step=THRESHOLD_STEP):
    """Search [lo, hi] for the probability threshold that maximises accuracy.

    The default 0.5 threshold is suboptimal when the skip/play classes are
    imbalanced, so we sweep the range and keep the best-performing cutoff.
    Returns (best_threshold, best_accuracy).
    """
    best_t, best_acc = 0.5, -1.0  # Start with default threshold and worst-case accuracy
    for t in np.arange(lo, hi + 1e-9, step):  # +1e-9 ensures hi is included
        # Convert probabilities to binary labels at threshold t.
        acc = accuracy_score(y_true, (proba >= t).astype(int))
        # Update if this threshold achieves strictly better accuracy.
        if acc > best_acc:
            best_t, best_acc = float(t), float(acc)
    return best_t, best_acc


# ---------------------------------------------------------------------------
# Task 1 — Output helpers
# ---------------------------------------------------------------------------


def make_problem1_plots(
    train_df: pd.DataFrame,
    train_cluster_df: pd.DataFrame,
    work_dir: Path,
    show_plots: bool = False,
) -> Dict[str, str]:
    """Generate and save the two Task 1 diagnostic plots.

    Plot 1 (side-by-side bar charts):
        Left  — number of training sessions per cluster (cluster size distribution).
        Right — average skip rate per cluster (shows clusters differ in skip behavior).

    Plot 2 (overlaid histograms):
        Left  — distribution of user cluster entropy across all sessions.
        Right — same distribution split by skip label (shows entropy separates classes).
    """
    work_dir.mkdir(parents=True, exist_ok=True)  # Create output directory if missing

    # -----------------------------------------------------------------------
    # Plot 1: Cluster sizes and per-cluster skip rate
    # -----------------------------------------------------------------------

    # Merge skip labels onto cluster assignments so we can compute skip rate per cluster.
    lbl = train_df[["session_id", "y_skip_last"]].merge(
        train_cluster_df[["session_id", "cluster_id"]], on="session_id", how="inner"
    )
    # Count sessions per cluster and sort by cluster ID for consistent x-axis.
    counts = train_cluster_df["cluster_id"].value_counts().sort_index()
    # Average skip label (0/1) per cluster = P(skip | cluster).
    skip_by_cluster = lbl.groupby("cluster_id")["y_skip_last"].mean().reindex(counts.index)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    # Left panel: cluster population sizes.
    axes[0].bar(counts.index.astype(str), counts.values, color="steelblue", edgecolor="black", linewidth=0.5)
    axes[0].set_xlabel("cluster_id")
    axes[0].set_ylabel("Train sessions")
    axes[0].set_title("Cluster sizes (train prefix assignments)")
    axes[0].tick_params(axis="x", rotation=45)
    # Right panel: skip probability by cluster.
    axes[1].bar(skip_by_cluster.index.astype(str), skip_by_cluster.values, color="coral", edgecolor="black", linewidth=0.5)
    axes[1].set_xlabel("cluster_id")
    axes[1].set_ylabel("P(skip last track)")
    axes[1].set_title("Train skip rate by assigned cluster")
    axes[1].tick_params(axis="x", rotation=45)
    # Add 15% headroom above the tallest bar for readability.
    ymax = float(skip_by_cluster.max()) if len(skip_by_cluster) else 0.0
    axes[1].set_ylim(0, max(ymax * 1.15, 0.01))

    plt.tight_layout()
    plot1_path = work_dir / FILE_TASK1_PLOT_CLUSTER
    fig.savefig(plot1_path, dpi=160, bbox_inches="tight")  # Save high-resolution PNG
    if show_plots:
        plt.show()   # Optionally display interactively
    plt.close(fig)   # Free memory

    # -----------------------------------------------------------------------
    # Plot 2: User cluster entropy distribution, split by skip label
    # -----------------------------------------------------------------------

    # Merge entropy values onto skip labels for the overlaid histogram.
    ent_lbl = train_df[["session_id", "y_skip_last"]].merge(
        train_cluster_df[["session_id", "user_cluster_entropy"]], on="session_id", how="inner"
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    # Left panel: overall entropy distribution across all sessions.
    axes[0].hist(ent_lbl["user_cluster_entropy"], bins=40, color="steelblue", edgecolor="white", alpha=0.9)
    axes[0].set_xlabel("User cluster entropy (nats)")
    axes[0].set_ylabel("Sessions")
    axes[0].set_title("Distribution of user_cluster_entropy (train)")
    # Right panel: overlay skipped vs. played sessions to show class separation.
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

    # Return paths so the caller can log or reference them.
    return {"plot_cluster_skip": str(plot1_path), "plot_entropy": str(plot2_path)}


def write_task1_submission(
    submission_dir: Path, session_ids: pd.Series, y_hold: np.ndarray
) -> Path:
    """Write Task 1 skip predictions to the competition submission CSV.

    Loads the existing template if one is present (to preserve formatting),
    then fills in the prediction column aligned by session_id so row order
    differences between the template and our predictions are handled safely.
    """
    submission_dir.mkdir(parents=True, exist_ok=True)  # Ensure output folder exists
    sub_path = submission_dir / FILE_SUBMISSION_TASK1

    # Load existing template if present, otherwise create a minimal frame.
    sub = pd.read_csv(sub_path) if sub_path.exists() else pd.DataFrame({"session_id": session_ids})

    # Ensure the session_id column exists in the template.
    if "session_id" not in sub.columns:
        sub.insert(0, "session_id", session_ids.values)

    # Detect which prediction column name the template uses.
    if "predicted_skip_label(0/1)" in sub.columns:
        pred_col = "predicted_skip_label(0/1)"   # Standard competition column name
    elif "predicted_skip_label" in sub.columns:
        pred_col = "predicted_skip_label"         # Alternate column name
    else:
        pred_col = "predicted_skip_label(0/1)"    # Create it if absent
        sub[pred_col] = 0

    # If row count mismatches, rebuild a clean frame to avoid alignment bugs.
    if len(sub) != len(session_ids):
        sub = pd.DataFrame({"session_id": session_ids.values, pred_col: y_hold.astype(int)})
    else:
        # Default fill by position first.
        sub[pred_col] = y_hold.astype(int)
        # Then overwrite by ID — handles any row reordering in the template.
        id_to_pred = dict(zip(session_ids.values, y_hold.astype(int)))
        sub[pred_col] = sub["session_id"].map(id_to_pred).fillna(sub[pred_col]).astype(int)

    sub.to_csv(sub_path, index=False)  # Write final CSV (no row index)
    return sub_path


# ---------------------------------------------------------------------------
# Task 1 — Main pipeline
# ---------------------------------------------------------------------------


def run_problem1_skip_prediction(
    data_dir: Path, submission_dir: Path, work_dir: Path, show_plots: bool = False
) -> Dict[str, str]:
    """End-to-end Task 1 pipeline: predict skip labels for holdout sessions.

    Steps:
    1. Load sessions and track metadata from CSV files.
    2. Parse sequence columns; extract skip-history features (rates, streaks).
    3. Aggregate prefix-track audio features into per-session vectors.
    4. Cluster sessions with MiniBatchKMeans; derive user listening-mode features.
    5. Validate baseline vs. cluster-augmented HistGB on a grouped split.
    6. Refit the winner model on all training data; score holdout; write submission.

    Returns a dict of output file paths and summary statistics for console logging.
    """

    # -------------------------------------------------------------------
    # Step 1: Load data
    # -------------------------------------------------------------------
    paths = build_data_paths(data_dir)                         # Resolve all file paths
    sessions_train   = pd.read_csv(paths["streaming_train"])   # 269K labeled sessions
    sessions_holdout = pd.read_csv(paths["streaming_holdout"]) # 500 unlabeled holdout sessions
    tracks           = pd.read_csv(paths["tracks"])            # 1M+ tracks with audio features

    train_df   = sessions_train.copy()   # Working copy — avoids mutating the raw load
    holdout_df = sessions_holdout.copy()

    # -------------------------------------------------------------------
    # Step 2: Parse sequences and build skip-history features
    # -------------------------------------------------------------------

    # track_ids and skip_labels are stored as stringified lists in the CSV.
    for df in [train_df, holdout_df]:
        df["track_seq"] = df["track_ids"].apply(parse_list)    # e.g. "[123, 456]" → [123, 456]
        df["label_seq"] = df["skip_labels"].apply(parse_list)  # e.g. "[0, 1, 0]"  → [0, 1, 0]

    # For training data: the last element of each sequence is the supervised label.
    train_df["target_track_id"] = train_df["track_seq"].apply(lambda x: x[-1])   # Track to predict
    train_df["y_skip_last"]     = train_df["label_seq"].apply(lambda x: x[-1])   # Ground-truth skip label
    train_df["prefix_tracks"]   = train_df["track_seq"].apply(lambda x: x[:-1])  # All tracks before target
    train_df["prefix_labels"]   = train_df["label_seq"].apply(lambda x: x[:-1])  # Their skip labels

    # For holdout data: last label is hidden — we only have the prefix.
    holdout_df["target_track_id"] = holdout_df["track_seq"].apply(lambda x: x[-1])
    holdout_df["prefix_tracks"]   = holdout_df["track_seq"].apply(lambda x: x[:-1])
    holdout_df["prefix_labels"]   = holdout_df["label_seq"].apply(lambda x: x[:-1])

    # Build session-level skip-history features from the observable prefix.
    for df in [train_df, holdout_df]:
        # Total number of tracks in the prefix (session length before target).
        df["hist_len"] = df["prefix_labels"].apply(len)
        # Overall skip rate across the entire prefix.
        df["hist_skip_rate"] = df["prefix_labels"].apply(
            lambda x: float(np.mean(x)) if len(x) > 0 else 0.0
        )
        # Recency-weighted skip rate — last 3 tracks (more recent = more predictive).
        df["hist_skip_rate_last3"] = df["prefix_labels"].apply(
            lambda x: float(np.mean(x[-3:])) if len(x) > 0 else 0.0
        )
        # Recency-weighted skip rate — last 5 tracks.
        df["hist_skip_rate_last5"] = df["prefix_labels"].apply(
            lambda x: float(np.mean(x[-5:])) if len(x) > 0 else 0.0
        )
        # Length of the current consecutive-skip streak right before the target.
        df["prior_skip_streak"] = df["prefix_labels"].apply(lambda x: compute_streak(x, 1))
        # Length of the current consecutive-play streak right before the target.
        df["prior_play_streak"] = df["prefix_labels"].apply(lambda x: compute_streak(x, 0))

    # Columns to keep from the sessions table going into the supervised model.
    base_cols_train = [
        "session_id", "timestamp", "user_id", "session_length",
        "target_track_id", "y_skip_last",
        "hist_len", "hist_skip_rate", "hist_skip_rate_last3", "hist_skip_rate_last5",
        "prior_skip_streak", "prior_play_streak",
    ]
    base_cols_hold = [c for c in base_cols_train if c != "y_skip_last"]  # holdout has no label

    train_base = train_df[base_cols_train].copy()
    hold_base  = holdout_df[base_cols_hold].copy()

    # -------------------------------------------------------------------
    # Step 3: Merge target-track audio features
    # -------------------------------------------------------------------

    # Audio feature columns to pull from tracks.csv for the target track.
    track_cols = [
        "track_id", "avg_skip_pct", "play_count",
        "valence", "acousticness", "danceability", "energy", "explicit",
        "instrumentalness", "key", "liveness", "loudness", "mode",
        "popularity", "speechiness", "tempo", "year",
    ]
    track_meta = tracks[track_cols].copy()  # Subset of tracks table for joining
    # Left-join so sessions with unknown track IDs keep all rows (NaN-filled).
    train_base = train_base.merge(track_meta, left_on="target_track_id", right_on="track_id", how="left")
    hold_base  = hold_base.merge(track_meta, left_on="target_track_id", right_on="track_id", how="left")

    # Build a fast index for looking up prefix-track audio features by track_id.
    track_lookup = tracks.set_index("track_id")[[
        "energy", "valence", "danceability", "acousticness", "tempo",
        "loudness", "speechiness", "instrumentalness", "popularity", "year", "explicit",
    ]]

    # Aggregate prefix-track audio features into one row per session.
    train_pfx_agg = (
        train_df["prefix_tracks"]
        .apply(lambda ids: aggregate_prefix_tracks(ids, track_lookup))  # dict per session
        .apply(pd.Series)                                                # expand dict → columns
    )
    hold_pfx_agg = (
        holdout_df["prefix_tracks"]
        .apply(lambda ids: aggregate_prefix_tracks(ids, track_lookup))
        .apply(pd.Series)
    )

    # -------------------------------------------------------------------
    # Step 4: Cluster sessions to derive user listening-mode features
    # -------------------------------------------------------------------

    # Assemble the clustering feature matrix: history stats + prefix audio + time.
    cluster_history_cols = [
        "session_id", "user_id", "hist_len", "hist_skip_rate",
        "hist_skip_rate_last3", "hist_skip_rate_last5",
        "prior_skip_streak", "prior_play_streak", "timestamp",
    ]
    # Concatenate session-level history columns with prefix audio aggregates.
    train_cluster_df = pd.concat(
        [train_df[cluster_history_cols].reset_index(drop=True),
         train_pfx_agg.reset_index(drop=True)],
        axis=1,
    )
    hold_cluster_df = pd.concat(
        [holdout_df[cluster_history_cols].reset_index(drop=True),
         hold_pfx_agg.reset_index(drop=True)],
        axis=1,
    )
    # Add cyclical time features so KMeans can use time-of-day and day-of-week.
    train_cluster_df = add_time_features(train_cluster_df)
    hold_cluster_df  = add_time_features(hold_cluster_df)

    # All numeric columns except identifiers and the raw timestamp.
    cluster_features = [
        c for c in train_cluster_df.columns if c not in ["session_id", "user_id", "timestamp"]
    ]
    cluster_X_train = train_cluster_df[cluster_features].copy()
    cluster_X_hold  = hold_cluster_df[cluster_features].copy()

    # Fill NaNs with training-set medians before scaling (fit on train only).
    train_median    = cluster_X_train.median(numeric_only=True)
    cluster_X_train = cluster_X_train.fillna(train_median)
    cluster_X_hold  = cluster_X_hold.fillna(train_median)

    # Standardize so all feature dimensions contribute equally to KMeans distances.
    scaler      = StandardScaler()
    scaled_train = scaler.fit_transform(cluster_X_train)   # Fit + transform on train
    scaled_hold  = scaler.transform(cluster_X_hold)        # Transform only on holdout

    # Fit MiniBatchKMeans (much faster than standard KMeans on 269K sessions).
    kmeans = MiniBatchKMeans(
        n_clusters=N_CLUSTERS,
        random_state=RANDOM_SEED,
        batch_size=CLUSTER_BATCH_SIZE,
        n_init=10,   # Run 10 random initializations and keep the best
    )
    train_cluster_df["cluster_id"] = kmeans.fit_predict(scaled_train)  # Assign train sessions
    hold_cluster_df["cluster_id"]  = kmeans.predict(scaled_hold)       # Assign holdout sessions

    # Compute distances to every centroid — useful features beyond just cluster ID.
    dists_train = kmeans.transform(scaled_train)  # Shape: (n_train, N_CLUSTERS)
    dists_hold  = kmeans.transform(scaled_hold)   # Shape: (n_hold,  N_CLUSTERS)
    # Distance to the nearest centroid — measures how "typical" a session is.
    train_cluster_df["cluster_min_dist"]    = dists_train.min(axis=1)
    hold_cluster_df["cluster_min_dist"]     = dists_hold.min(axis=1)
    # Distance to the second-nearest centroid — measures ambiguity between clusters.
    train_cluster_df["cluster_second_dist"] = np.partition(dists_train, 1, axis=1)[:, 1]
    hold_cluster_df["cluster_second_dist"]  = np.partition(dists_hold, 1, axis=1)[:, 1]

    # Build per-user cluster affinity table P(cluster | user) from TRAINING data only.
    # This tells us: "what fraction of this user's sessions fall in each cluster?"
    user_cluster_counts = (
        train_cluster_df.groupby(["user_id", "cluster_id"])
        .size()              # Count (user, cluster) co-occurrences
        .rename("cnt")
        .reset_index()
    )
    # Compute each user's total session count for normalization.
    user_totals = user_cluster_counts.groupby("user_id")["cnt"].sum().rename("tot").reset_index()
    user_cluster_counts = user_cluster_counts.merge(user_totals, on="user_id", how="left")
    # Normalize counts to probabilities: P(cluster | user) = count / total.
    user_cluster_counts["p_user_cluster"] = user_cluster_counts["cnt"] / user_cluster_counts["tot"]

    # Pivot to wide format: one column per cluster (uc_prob_0, uc_prob_1, …).
    user_cluster_probs = (
        user_cluster_counts
        .pivot(index="user_id", columns="cluster_id", values="p_user_cluster")
        .fillna(0.0)  # Users who never visited a cluster get 0
    )
    user_cluster_probs.columns = [f"uc_prob_{int(c)}" for c in user_cluster_probs.columns]
    user_cluster_probs = user_cluster_probs.reset_index()
    prob_cols = [c for c in user_cluster_probs.columns if c.startswith("uc_prob_")]

    # Compute Shannon entropy of each user's cluster distribution.
    # Captures behavioral consistency: eclectic users have high entropy.
    user_cluster_probs["user_cluster_entropy"] = user_cluster_probs[prob_cols].apply(
        lambda row: cluster_entropy(row.values), axis=1
    )

    # Merge per-user cluster probabilities and entropy onto each session row.
    train_cluster_df = train_cluster_df.merge(user_cluster_probs, on="user_id", how="left")
    hold_cluster_df  = hold_cluster_df.merge(user_cluster_probs, on="user_id", how="left")

    # Add the user's affinity for their *specific assigned cluster* as one scalar feature.
    train_cluster_df["user_assigned_cluster_prob"] = lookup_assigned_cluster_prob(train_cluster_df)
    hold_cluster_df["user_assigned_cluster_prob"]  = lookup_assigned_cluster_prob(hold_cluster_df)

    # Fill any NaNs that result from new holdout users not seen in training.
    for df in [train_cluster_df, hold_cluster_df]:
        df[prob_cols]                    = df[prob_cols].fillna(0.0)
        df["user_cluster_entropy"]       = df["user_cluster_entropy"].fillna(0.0)
        df["user_assigned_cluster_prob"] = df["user_assigned_cluster_prob"].fillna(0.0)

    # Generate and save the cluster/entropy diagnostic plots.
    plot_info = make_problem1_plots(train_df, train_cluster_df, work_dir, show_plots=show_plots)

    # Merge cluster features into the supervised model feature tables.
    cluster_add_cols = [
        "session_id", "cluster_id", "cluster_min_dist", "cluster_second_dist",
        "user_assigned_cluster_prob", "user_cluster_entropy",
    ] + prob_cols
    train_hybrid = train_base.merge(train_cluster_df[cluster_add_cols], on="session_id", how="left")
    hold_hybrid  = hold_base.merge(hold_cluster_df[cluster_add_cols], on="session_id", how="left")

    # -------------------------------------------------------------------
    # Step 5: Model selection — baseline vs. cluster-augmented
    # -------------------------------------------------------------------

    # Baseline feature set: session history + target track audio only.
    base_numeric = [
        "session_length", "hist_len", "hist_skip_rate",
        "hist_skip_rate_last3", "hist_skip_rate_last5",
        "prior_skip_streak", "prior_play_streak",
        "avg_skip_pct", "play_count",
        "valence", "acousticness", "danceability", "energy", "explicit",
        "instrumentalness", "key", "liveness", "loudness", "mode",
        "popularity", "speechiness", "tempo", "year",
    ]
    # Additional cluster-derived features for the hybrid model.
    hybrid_extra = [
        "cluster_id", "cluster_min_dist", "cluster_second_dist",
        "user_assigned_cluster_prob", "user_cluster_entropy",
    ] + prob_cols  # Include all per-cluster user probabilities
    hybrid_numeric = base_numeric + hybrid_extra  # Full hybrid feature set

    # Grouped split: all sessions for a given user go entirely to train OR val.
    # This prevents the model from seeing a user's sessions in both splits (data leakage).
    y = train_hybrid["y_skip_last"].astype(int)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_SEED)
    train_idx, val_idx = next(gss.split(train_hybrid, y, groups=train_hybrid["user_id"]))
    train_split = train_hybrid.iloc[train_idx]  # ~80% of users
    val_split   = train_hybrid.iloc[val_idx]    # ~20% of users (unseen)

    # Evaluate both feature sets on the same split.
    threshold_base,   acc_base   = evaluate_gradient_boost(train_split, val_split, base_numeric)
    threshold_hybrid, acc_hybrid = evaluate_gradient_boost(train_split, val_split, hybrid_numeric)

    # Keep cluster-augmented model only if it matches or beats baseline accuracy.
    if acc_hybrid >= acc_base:
        winner          = "hybrid_cluster_gb"  # Cluster features improved the model
        final_feats     = hybrid_numeric
        final_threshold = threshold_hybrid
    else:
        winner          = "baseline_gb"        # Cluster features didn't help
        final_feats     = base_numeric
        final_threshold = threshold_base

    # -------------------------------------------------------------------
    # Step 6: Refit on full training data and score holdout
    # -------------------------------------------------------------------

    # Use all training data (no held-out split) for the final model to maximise data.
    X_full      = train_hybrid[final_feats].copy()
    full_median = X_full.median(numeric_only=True)     # Compute imputation values on full train
    X_full      = X_full.fillna(full_median)
    X_hold      = hold_hybrid[final_feats].copy().fillna(full_median)  # Apply same median to holdout

    final_model = HistGradientBoostingClassifier(
        learning_rate=HGBC_LEARNING_RATE,
        max_depth=HGBC_MAX_DEPTH,
        max_iter=HGBC_MAX_ITER,
        min_samples_leaf=HGBC_MIN_SAMPLES_LEAF,
        random_state=RANDOM_SEED,
    )
    final_model.fit(X_full, train_hybrid["y_skip_last"].astype(int))  # Fit on 100% of training data
    hold_proba = final_model.predict_proba(X_hold)[:, 1]              # P(skip=1) for each holdout session
    y_hold     = (hold_proba >= final_threshold).astype(int)          # Apply tuned threshold → binary labels

    # Write the submission CSV and diagnostic file.
    task1_sub_path   = write_task1_submission(submission_dir, sessions_holdout["session_id"], y_hold)
    diagnostics_path = work_dir / FILE_TASK1_DIAGNOSTICS
    diag = pd.DataFrame({
        "session_id":           sessions_holdout["session_id"].values,
        "predicted_skip_label": y_hold.astype(int),
        "pred_skip_proba":      hold_proba,   # Raw probability for analysis
        "winner_model":         winner,       # Which model variant was selected
    })
    diag.to_csv(diagnostics_path, index=False)

    # Return summary info for console logging.
    return {
        "task1_submission":        str(task1_sub_path),
        "task1_diagnostics":       str(diagnostics_path),
        "task1_winner":            winner,
        "task1_pred_skip_rate":    f"{float(np.mean(y_hold)):.4f}",  # Fraction predicted as skip
        "task1_plot_cluster_skip": plot_info["plot_cluster_skip"],
        "task1_plot_entropy":      plot_info["plot_entropy"],
    }


# ===========================================================================
# TASK 2 — CLV PROMOTION ALLOCATION
# ===========================================================================
#
# Goal: predict future customer lifetime value (CLV) for 500 at-risk users,
# then select exactly 125 of them to receive a budget-constrained promotion.
#
# Approach:
#   1. Engineer behavioral ratio features from raw user profile data.
#   2. Fit a Ridge regression pipeline on 4,500 labeled users.
#   3. Score the 500 holdout users; rank by predicted CLV descending.
#   4. Mark the top 125 as selected (= 1) in the submission CSV.


# ---------------------------------------------------------------------------
# Task 2 — Feature engineering helper
# ---------------------------------------------------------------------------


def add_problem2_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer behavioral ratio features from the raw user profile DataFrame.

    New features added:
    - age_clipped:       age clipped to [AGE_MIN, AGE_MAX] for robust scaling
    - age_outlier_flag:  binary flag for users outside the plausible age range
    - likes_per_play:    liked songs / total plays (engagement quality signal)
    - uniques_per_play:  unique songs / total plays (discovery breadth signal)
    - skip_x_play:       avg_skip_pct * play_count (total weighted skip volume)

    Returns a copy — does not mutate the input DataFrame.
    """
    out = df.copy()  # Work on a copy to avoid mutating the caller's data
    # Clip age to plausible range; raw age may have entry errors or outliers.
    out["age_clipped"]     = out["age"].clip(AGE_MIN, AGE_MAX)
    # Flag users whose age was outside the plausible range before clipping.
    out["age_outlier_flag"] = ((out["age"] < AGE_MIN) | (out["age"] > AGE_MAX)).astype(int)
    # Replace 0 play_count with NaN before division to avoid division-by-zero.
    out["likes_per_play"]   = out["liked_song_count"]  / out["play_count"].replace(0, np.nan)
    out["uniques_per_play"] = out["unique_song_count"] / out["play_count"].replace(0, np.nan)
    # Weighted skip intensity: users with many plays and high skip rate are risky.
    out["skip_x_play"]      = out["avg_skip_pct"] * out["play_count"]
    return out


# ---------------------------------------------------------------------------
# Task 2 — Preprocessing and output helpers
# ---------------------------------------------------------------------------


def make_problem2_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Build a sklearn ColumnTransformer for the Task 2 feature matrix.

    Numeric columns  → median imputation (robust to outliers).
    Categorical cols → mode imputation + one-hot encoding.
    Categorical columns expected: gender, country, subscriber_type.
    """
    # Detect numeric and categorical columns automatically.
    num_cols = X.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    return ColumnTransformer(
        transformers=[
            # Numeric pipeline: fill missing with median, then pass through.
            ("num", Pipeline([("imp", SimpleImputer(strategy="median"))]), num_cols),
            # Categorical pipeline: fill missing with mode, then one-hot encode.
            (
                "cat",
                Pipeline([
                    ("imp", SimpleImputer(strategy="most_frequent")),            # Fill NaN with mode
                    ("oh",  OneHotEncoder(handle_unknown="ignore",               # Ignore unseen categories
                                         sparse_output=False)),                  # Return dense array
                ]),
                cat_cols,
            ),
        ]
    )


def write_task2_submission(
    submission_dir: Path, users_holdout: pd.DataFrame, top_ids: set
) -> Path:
    """Write Task 2 promotion selections to the competition submission CSV.

    Marks users in top_ids as 1 (selected for promotion) and all others as 0.
    Loads the existing template if present to preserve column formatting.
    """
    submission_dir.mkdir(parents=True, exist_ok=True)  # Ensure output directory exists
    sub_path = submission_dir / FILE_SUBMISSION_TASK2

    # Load existing template to preserve column names and order.
    if sub_path.exists():
        sub = pd.read_csv(sub_path)
    else:
        # No template — create a minimal frame with just the user IDs.
        sub = pd.DataFrame({"user_id": users_holdout["user_id"].values})

    # Ensure user_id column is present.
    if "user_id" not in sub.columns:
        sub.insert(0, "user_id", users_holdout["user_id"].values)

    # Detect which selection column name the template uses.
    if "selected(0/1)" in sub.columns:
        pred_col = "selected(0/1)"   # Standard competition column name
    elif "selected" in sub.columns:
        pred_col = "selected"         # Alternate column name
    else:
        pred_col = "selected(0/1)"    # Create it if absent
        sub[pred_col] = 0

    # Rebuild the frame if row count mismatches (safety check).
    if len(sub) != len(users_holdout):
        sub = pd.DataFrame({"user_id": users_holdout["user_id"].values})

    # Mark selected users as 1, all others as 0.
    sub[pred_col] = sub["user_id"].isin(top_ids).astype(int)
    sub.to_csv(sub_path, index=False)  # Write without row index
    return sub_path


# ---------------------------------------------------------------------------
# Task 2 — Main pipeline
# ---------------------------------------------------------------------------


def run_problem2_clv_allocation(
    data_dir: Path, submission_dir: Path, work_dir: Path
) -> Dict[str, str]:
    """End-to-end Task 2 pipeline: predict CLV and select users for promotion.

    Steps:
    1. Load user train and holdout data.
    2. Engineer behavioral ratio features.
    3. Fit a Ridge regression pipeline (imputation + one-hot + Ridge).
    4. Score holdout users; rank by predicted CLV; select top N_PROMOTIONS.
    5. Write submission CSV and scored ranking for diagnostics.

    Returns a dict of output file paths and summary statistics for console logging.
    """

    # -------------------------------------------------------------------
    # Step 1: Load data
    # -------------------------------------------------------------------
    paths         = build_data_paths(data_dir)
    users_train   = pd.read_csv(paths["users_train"])    # 4,500 users with known future_clv
    users_holdout = pd.read_csv(paths["users_holdout"])  # 500 at-risk users, CLV unknown

    # -------------------------------------------------------------------
    # Step 2: Feature engineering
    # -------------------------------------------------------------------

    # Drop the label and user_id columns before feature engineering.
    X_train = add_problem2_features(users_train.drop(columns=["future_clv", "user_id"]))
    y_train = users_train["future_clv"].to_numpy()  # Regression target: future CLV value
    X_hold  = add_problem2_features(users_holdout.drop(columns=["user_id"]))

    # -------------------------------------------------------------------
    # Step 3: Fit model
    # -------------------------------------------------------------------

    preprocessor = make_problem2_preprocessor(X_train)  # Build imputation + encoding transformer
    # Chain preprocessor and Ridge regressor into a single sklearn Pipeline.
    model = Pipeline([("pre", preprocessor), ("model", Ridge(alpha=RIDGE_ALPHA))])
    model.fit(X_train, y_train)  # Fit on all 4,500 labeled users

    # -------------------------------------------------------------------
    # Step 4: Score and rank holdout users
    # -------------------------------------------------------------------

    clv_pred = model.predict(X_hold)  # Continuous CLV predictions for 500 holdout users
    scored   = users_holdout[["user_id"]].copy()
    scored["predicted_clv"] = clv_pred
    # Sort descending — top users have highest predicted lifetime value.
    scored = scored.sort_values("predicted_clv", ascending=False).reset_index(drop=True)
    scored["rank"] = np.arange(1, len(scored) + 1)  # 1-indexed rank for readability

    # Select the top N_PROMOTIONS users by predicted CLV.
    top_ids      = set(scored.head(N_PROMOTIONS)["user_id"])
    task2_sub_path = write_task2_submission(submission_dir, users_holdout, top_ids)

    # -------------------------------------------------------------------
    # Step 5: Save diagnostics
    # -------------------------------------------------------------------

    # Save the full ranked user list for post-analysis.
    scored_path = work_dir / FILE_TASK2_SCORED
    scored.to_csv(scored_path, index=False)

    # Compute what fraction of total predicted CLV the top 125 users capture.
    total_pred  = float(scored["predicted_clv"].sum())
    top_pred    = float(scored.head(N_PROMOTIONS)["predicted_clv"].sum())
    capture_pct = (top_pred / total_pred * 100.0) if total_pred else 0.0

    return {
        "task2_submission":       str(task2_sub_path),
        "task2_scored":           str(scored_path),
        "task2_selected":         str(len(top_ids)),
        "task2_pred_capture_pct": f"{capture_pct:.4f}",  # % of total CLV captured by top 125
    }


# ===========================================================================
# ENTRY POINT
# ===========================================================================


def main():
    """Parse CLI arguments and run the Task 1 and Task 2 pipelines in sequence."""
    parser = argparse.ArgumentParser(description="DataHack 2026 combined submission generator.")
    # Path to the directory containing all input CSV files.
    parser.add_argument(
        "--data-dir", default="Data",
        help="Directory containing streaming_sessions_*.csv, users_*.csv, tracks.csv",
    )
    # Path where the final submission CSVs will be written.
    parser.add_argument(
        "--submission-dir", default="submission",
        help="Directory for final submission CSVs",
    )
    # Path where diagnostics, plots, and scored rankings will be saved.
    parser.add_argument(
        "--work-dir", default="outputs_combined",
        help="Directory for diagnostics and scored files",
    )
    # Optional flag to pop up interactive matplotlib windows in addition to saving PNGs.
    parser.add_argument(
        "--show-plots", action="store_true",
        help="Show plots interactively in addition to saving PNG files",
    )
    args = parser.parse_args()

    # Convert string arguments to Path objects for safe cross-platform path handling.
    data_dir       = Path(args.data_dir)
    submission_dir = Path(args.submission_dir)
    work_dir       = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)  # Create work dir if it doesn't exist

    # Run Task 1: predict skip labels for holdout sessions.
    print("Running Problem 1 (skip prediction)...")
    task1_info = run_problem1_skip_prediction(data_dir, submission_dir, work_dir, show_plots=args.show_plots)
    print(task1_info)

    # Run Task 2: predict CLV and select 125 users for promotion.
    print("\nRunning Problem 2 (CLV promotion allocation)...")
    task2_info = run_problem2_clv_allocation(data_dir, submission_dir, work_dir)
    print(task2_info)

    # Print final output file locations for confirmation.
    print("\nDone. Final files:")
    print(" -", submission_dir / FILE_SUBMISSION_TASK1)
    print(" -", submission_dir / FILE_SUBMISSION_TASK2)


if __name__ == "__main__":
    main()
