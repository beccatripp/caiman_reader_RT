# Cross-session ROI tracking

Follows CaImAn ROIs across the imaging sessions of one mouse × plane, and audits how good that tracking is.
It uses two passes:

1. **Pass 1** is automatic rough tracking. Two methods are compared:
   - **ROICaT**, run from `OLL_Processing/oll_roicat.py`.
   - An in-house **baseline**: the classifier's stage-1 registration, plus footprint IoU, plus Hungarian matching.
2. **Pass 2** is a pair classifier trained on manual corrections. Both the correction GUI and pass 2 are still to come.

Model outputs are never edited. Corrections from the GUI will be saved as indexed `_useredits-vNN` files, the same way as the segmentation labels.

## Inputs
| What | Where (config_tracking.yaml) |
|---|---|
| CaImAn planes (`results.hdf5`, `stat.npy`, `ops.npy`) | `data_root` = `Segmentation_caImAn_002/<session>/<mouse>/<plane>/` |
| Which label file each plane uses | `label_table` = `classifier/label_sources/classifier-for-analysis-v01.csv` |
| Registration transforms + Gate-1 QC | `registration_root` = `caiman_classifier_model/registration/v2/<mouse>_<plane>/` |

How the label table is read:
- **Accepted cells** are those labelled `A` in the label file.
- **Classifier rejects** keep their own labels (`R`, `F` or blank).
- **CaImAn rejects** are components not in `idx_components`; they are labelled `X`.
- **Tracking runs on accepted cells.** Everything else is kept as context.

## Outputs
Each method writes to `CellTracking_002/<mouse>/<plane>/<method>/`. No output is ever overwritten; a new run needs a new version.

| File | Contents |
|---|---|
| `tracks_<method>.csv` | `track_id, pid, session, roi_id, seg_label, n_sessions` (+ method columns). `roi_id` is the CaImAn component index, the same key as the label files. A track holds at most one ROI per session. |
| `edges_<method>.csv` | `pid_a, roi_a, pid_b, roi_b, gap, score` + evidence. |
| `run.json`, `log.txt` | Parameters, git commit, inputs. |

Extra files from the baseline:
- `candidates_*.csv.gz`: every accepted pair within 10 px, with its evidence (the training rows for pass 2).
- `pairs_*.csv`: matches against chance for each session pair.
- `rescue_*.csv`: unmatched accepted cells that overlap a non-accepted ROI.

ROICaT has extra columns in its tables:
- `roicat_label` and `rq_*` (quality) in the tracks table.
- `sim_*` (similarities) in the edges table.

The audit writes to `CellTracking_002/<mouse>/<plane>/audit/<YY-MM-DD>-vNNN/`. Its contents are described in the docstring of `scripts/audit_compute.py`. Figures are PNG + SVG:
- `overview`
- `session_matrix`
- `filmstrip_<method>_{random,worst}`
- `disagreements`

## Run order on OSCAR (compute nodes only)
```bash
cd /oscar/home/rtripp/data/rtripp/caiman_reader_RT && git pull
(cd /oscar/home/rtripp/OLL_Processing && git pull)          # oll_roicat.py with --seed and plain-file extras

# 0. checks
sbatch --array=0-1 tracking/slurm/check_inputs.sbatch --mouse RB06
sbatch tracking/slurm/roicat_smoke.sbatch
# 1. pass-1 tracking (the two can run at the same time)
sbatch --array=0-1 tracking/slurm/roicat.sbatch RB06
sbatch --array=0-1 tracking/slurm/match_baseline.sbatch --mouse RB06
# 2. after roicat finishes
sbatch --array=0-1 tracking/slurm/import_roicat.sbatch --mouse RB06
# 3. audit (compute + figures)
sbatch --array=0-1 tracking/slurm/audit.sbatch --mouse RB06
```

Array task index = plane (0 = plane0, 1 = plane1). Logs go to `caiman_classifier_model/logs/trk_*`.

Environments:
- **ROICaT:** `oll_roicat_env`, on a GPU node.
- **Everything else:** `caiman_classifier_env`.

Environment variables override the defaults: `TRK_REPO`, `TRK_PY`, `ROICAT_PY`, `OLL_PROC_REPO`, `ROICAT_RUN`, `ROICAT_SEED`, `UM_PER_PIXEL`.

## Baseline method (trk/baseline.py)
For each registered session pair A → B (gap ≤ 3 sessions):
1. **Carry footprints across.** Accepted A footprints are mapped into B through the stage-1 transform.
2. **Find candidates.** Accepted B ROIs within 10 px of the mapped centroid.
3. **Score each candidate:**
   - centroid distance;
   - IoU and Dice;
   - cosine of the footprint weights;
   - area ratio;
   - mutual nearest;
   - IoU rank and margin;
   - **neighbour-displacement residual**: how far this pair's displacement is from the median displacement of the 8 nearest matched pairs. This is the "context" evidence.
4. **Match.** Hungarian matching on 1 − IoU, with gates IoU ≥ 0.3 and distance ≤ 6 px.
5. **Estimate chance.** Repeat the matching with A shifted 40 px in 4 directions. The estimated FDR is chance matches / matches.
6. **Link into tracks.** Matched edges are linked strongest first. An edge that would put two ROIs of one session in a track is dropped. Pairs that failed Gate 1 are never linked.

## Audit metrics (no ground truth yet)
| Metric | What it checks |
|---|---|
| Chance FDR by gap | Baseline only. |
| Survival | Fraction of cells found again Δ sessions later. |
| Track lengths, session × session matrix | How far tracks reach. |
| Centroid spread | Spread of each track's centroids in reference space (µm). |
| Edge geometry | IoU after registration for each linked pair, against the best-overlapping other ROI. |
| Transitivity | Baseline only: a → b → c against the direct a → c match. |
| Method agreement | Edge Jaccard, partition ARI, and a list of disagreements for review. |
| Segmentation context | Tracks that include non-accepted ROIs. |
| Precision / recall | Against the GUI's pair labels, once any exist. |

## Tests
```bash
python -m pytest tracking/tests
```
The tests use synthetic FOVs with known warps and turnover, plus an end-to-end run of every script on a synthetic folder tree.
