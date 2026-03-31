# DataHack 2026 — Team 21: The Solvables

**UT Austin DataHack 2026** competition submission. Two ML tasks on music streaming behavioral data.

**Results:** 1st place in Task 1 (skip prediction) with **0.808 accuracy** across all competing teams. 15th place in Task 2.

**Team:** Duc Anh Dang, Marvin Luo, Shubhranshu Mishra, Andy Nguyen

---

## Problem Overview

### Task 1 — Skip Prediction
Given a user's listening session history, predict whether the **last track** will be skipped.

**Dataset:** 269K training sessions across 1M+ unique tracks with audio features (energy, valence, tempo, etc.)

**Approach:**
- Engineer session-level history features: skip rate, skip/play streaks, recency-weighted skip rates (last 3/5 tracks)
- Aggregate audio features of prefix tracks into per-session vectors
- Apply **MiniBatchKMeans (k=20)** clustering on session features to capture listening "modes"
- Derive cluster-based user affinity features: P(cluster|user) distribution and entropy (measures how specialized vs. eclectic a user's behavior is)
- Train **HistGradientBoostingClassifier** with grouped cross-validation (prevents user leakage) and tuned probability threshold
- Model selector: keep cluster-augmented features only if they validate ≥ baseline

### Task 2 — Promotion Allocation via CLV Prediction
Predict **future customer lifetime value** for 500 at-risk users, then select exactly **125** for a budget-constrained promotion.

**Dataset:** 4,500 users with known future CLV, demographic + behavioral features

**Approach:**
- Engineer behavior intensity ratios: `likes_per_play`, `uniques_per_play`, `skip_x_play`
- Clip age to plausible range [13, 90] with outlier flag
- Train **Ridge regression (α=6.0)** with median imputation and one-hot encoding for categoricals
- Rank 500 holdout users by predicted CLV → select top 125

**Result:** Top 125 users capture ~54% of total predicted CLV.

---

## Repository Structure

```
solution.py               # Main pipeline (Tasks 1 + 2)
requirements.txt          # Python dependencies
submission/
  team_info.json          # Team metadata
  streaming_sessions_submission.csv   # Task 1 predictions
  users_submission.csv    # Task 2 promotion selections
  slides.pptx             # Competition presentation
outputs_combined/
  task1_predictions_diagnostic.csv
  problem1_cluster_size_and_skip_rate.png
  problem1_entropy_diagnostics.png
  users_scored_ridge.csv
data/
  README.md               # Instructions to download raw data CSVs
```

---

## How to Run

```bash
pip install -r requirements.txt

# Download data CSVs per data/README.md, then:
python solution.py --data-dir data --submission-dir submission --work-dir outputs_combined

# Optionally show plots interactively:
python solution.py --show-plots
```

**Python 3.9+** required.

---

## Key Design Decisions

| Decision | Rationale |
|---|---|
| Cluster-augmented features | Simple averages miss that users have distinct "listening modes" |
| User cluster entropy | Quantifies behavioral consistency — specialized listeners have lower entropy |
| Grouped train/val split | Prevents the same user leaking into both train and validation |
| Threshold tuning (0.2–0.8) | Default 0.5 is suboptimal given class imbalance in skip labels |
| Ridge for CLV | Regularized linear model avoids overfitting on 4,500 training samples |
| MiniBatchKMeans | Scales efficiently to 269K sessions |
