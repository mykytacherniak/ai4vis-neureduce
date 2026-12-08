# NeuReduce — Phase II (AI-assisted)

**Mykyta Cherniak and Eugenio Maggiolini · WACUWAN!**

The three views follow the retained presentation. The question is why changing an expression's spelling or term order, without changing its mathematical value, breaks NeuReduce.

## Run

- **Interactive:** open `explorer.html` with `evidence.js` beside it. No server, model checkpoint, or JavaScript library is needed.
- **Notebook:** open [analysis.ipynb](analysis.ipynb) and Run All from this directory. The outputs are already included; NumPy, Matplotlib and SciPy suffice for this notebook. `evidence.js` is the single shared measurement dataset.
- **Model experiments:** from this folder, after installing the root requirements and placing the upstream NeuReduce checkout at `../../NeuReduce-original/`:

```bash
python recompute.py representations
python recompute.py renaming
python recompute.py ordering
```

The first two commands recalculate the representation and renaming measurements using the original cohort definitions. The last runs the displayed ordering example; an optional CSV argument with `original,reordered,target,reference_prefix,reference_token` columns runs other matched signed-term permutations. New results go to `outputs/`; saved measurements are never overwritten. The model-side script is a compact reimplementation and has not been run on the original checkpoint in this packaging session.

## The three findings

| View | Visual encoding and interaction | Finding |
|---|---|---|
| Learned representations | UMAP, hexagonal density aggregation, linked brushing and answer-group filtering; independent full-dimensional nearest-neighbour test | Correct-answer agreement with the closest training representation increases from 9% at the input to 22% after the encoder and 60% after decoder layer 2. |
| Renaming | Exact two-dimensional decision-score plots; linked cohorts across four controlled interventions | Correct first-variable prediction: 98% → 5% → 91% after state repair; hiding `y` reduces it to 18%. |
| Reordering | Matched parallel coordinates, outcome colours, group medians and linked axis brushing | Whole-expression correctness: 16% after reordering, 21% after key repair, 86% after value repair. |

**Important distinctions:**

- The first view shows 10,885 evaluation inputs, with three frequent name-normalized target groups highlighted. The neighbour test concerns 6,774 non-duplicate two-variable evaluation inputs; it is calculated in the original 256D space. Each UMAP is independently fitted, so absolute coordinates are not comparable across views. A hexagon can contain multiple classes. The grouping does not establish how much information resides exclusively in each component.
- The second view uses 4,153 initially correct, non-duplicate `x,y` inputs whose target's first variable is `x`. The same 1,000-case sample is plotted in all four conditions and used for whole-output decoding (937, 17, 598, 67 correct). The unfiltered first-variable rates use all 4,153 inputs; filtered rates use the selected subset. Correct prefixes are supplied for logit measurements. Restoring final encoder states at `a` and masking attention to `y` demonstrate an encoder-side contribution, not exclusive responsibility for all failures.
- The third view uses 512 matched expressions. Keys and values are restored in separate runs, at aligned input positions across the three decoder cross-attention layers. The first condition is the permutation-aligned original-memory control. Each vertical value is a logit gap at **one selected reference-output position**, not a sequence average; green/red indicates **whole-expression** correctness after intervention. The saved source does not identify the selected position or the original input for every row. Thus all visualizations and reported aggregate counts can be reproduced from the supplied data (512, 84, 107, 438), but the exact historical 512 model runs cannot be independently regenerated without the original cohort file and selection rule. The example and general intervention code are supplied. The key/value contrast does not prove that decoder computation is irrelevant.

## Data provenance

- Representation coordinates and nearest-neighbour rates: supplied `ai4vis-neureduce-phase2-ai-aided-v3_ClaudeFable(1).zip`, `phase2/ai_aided/first_pass/01_meaning_vs_form.ipynb` and `04_explorer.ipynb` / `explorer.html`.
- Renaming scores, predictions, and cohort counts: same archive, `trace_the_failure.ipynb`, `trace_results.json`, and `explorer.html`. Row IDs were joined to the original Phase I prediction tables using the notebook's deterministic cohort and sampling rule.
- Reordering: supplied `NeuReduce_PhaseII_Package(1).zip`, `data/order.json`. The 512 trajectories, full-output flags and example are retained unchanged. Other investigations are not included in this presentation-focused package.

The original checkpoint and model/data provenance are described in the root README. Keep historical experiment source in Git history or in the group's existing research archive. Do not mistake the cached visualization notebook for a new model run.
