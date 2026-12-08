# Representation steering — NeuReduce (Phase II, AI-assisted)

We analyze encoder geometry, nearest-neighbor retrieval and attention, and intervene on hidden states to study variable binding. The released checkpoint is used without retraining.

## Main findings

Results below reflect the independent round-3 audit, which supersedes preliminary interpretations in the exploratory notebooks.

- **Term order.** Across 388 sources, equally severe reorderings that remain correct have final-layer cosine similarity to the original higher by 0.100 (95% bootstrap CI [0.087, 0.114]) than reorderings that fail. Similarity predicts failure with AUC 0.775 under severity matching; this is predictive, not causal. See `audit3_reproduce.py` and `tables/round3/order_recomputed.csv`.
- **Nearest neighbors.** On 900 queries without training near-duplicates, encoder retrieval finds strictly equivalent targets at rank 1 in 6.6% of cases versus 2.3% for character n-grams. The advantage is real but absolute retrieval accuracy is low. See `audit_neighbors.py` and `tables/round2/neighbors_summary.csv`.
- **Variable binding.** When both familiar variables are replaced by unfamiliar letters, 95.5% of 4,680 outputs requiring both variables contain exactly one of the renamed letters. The model frequently emits absent familiar variables. See `binding_tournament.py` and `tables/round3/tournament_free.csv`.
- **Activation patching.** Transplanting final encoder states at the expected variable positions from a successful donor restores the next letter in 98.9% of 264 selected failures. A shared direction accounts for most of the effect. On 186 unseen selected failures, donor-free steering along the original direction restores the next letter in 94.6% and the whole expression in 64.0% (equal-size random control: 9.7% and 1.1%). See `audit3_patchgrid.py`, `steering_free.py` and `tables/round3/`.
- **Role steering and attention.** A letter-averaged direction `u` supports a variable-role interpretation: changing its sign and magnitude can reassign roles and redirect decoder cross-attention. For example, adding `u` at `b` in working `{x,b}` inputs yields the predicted role-swapped expression in 90.1% of cases (random control: 0%). No single attention-head ablation reliably rescues failures. See `role_steering.py`, `attention_routing.py` and `audit3_heads.py`.

The audit rejects two earlier explanations: attention to a renamed letter is not preserved in failures relative to a matched successful input, and the proposed decoder-default versus encoder-evidence comparison was confounded by variable role. Name-blind decoding does exhibit a familiar-variable default, but this alone does not explain failures. The results concern one checkpoint and one generated corpus; the full binding circuit remains unresolved, and the steering interventions are relatively large.

## Folder contents

| Files | Purpose |
| --- | --- |
| `representation_analysis.ipynb`, `attention_analysis.ipynb` | Initial exploratory analyses and visualizations (round 1). |
| `instrumentation.py`, `cohort.py`, `order_validation.py`, `explorer.py`, `name_patching.py` | Model probes, matched cohorts, rewrite validation, retrieval explorer and initial patching. |
| `audit_order.py`, `audit_patching.py`, `audit_neighbors.py`, `decoder_prior.py`, `name_direction.py`, `overlap_accuracy.py`, `round2_common.py` | Controlled comparisons and extensions (round 2). |
| `audit3_*.py`, `role_steering.py`, `binding_tournament.py`, `steering_free.py`, `attention_routing.py` | Independent replication and subsequent steering experiments (round 3). |
| `round2_figures.py`, `presentation_figures.py`, `figures/` | Visualization code and saved research figures, including exploratory figures. |
| `tables/` | Saved numerical results, cohorts, learned directions and experiment logs organized by round. Earlier results are retained because later audits depend on them. |

## Reproduction

Place this folder at `phase2/ai_aided/representation_steering/` within the existing repository. The experiments require the repository's `src/neureduce.py`, the original checkpoint and dataset under `NeuReduce-original/`, `data/predictions_test.csv`, and `phase1/ai-aided/probe_results_full.csv`. These are not included here. Use the repository's Python environment (PyTorch, NumPy, pandas, SciPy, scikit-learn, Matplotlib, Jupyter/IPython and any dependencies of `neureduce.py`).

From this folder, run the notebooks for the initial exploration or rerun the independent checks using the saved earlier-round tables:

```bash
python audit3_reproduce.py
python audit3_patchgrid.py
python audit3_heads.py
python role_steering.py
python binding_tournament.py
python steering_free.py
python attention_routing.py
```

Some scripts are CPU-intensive, reuse cached tables, or overwrite saved outputs. `python round2_figures.py` regenerates the round-2 summary figures. The archived tables and figures can be inspected without running model inference.