# Internal mechanisms — NeuReduce (Phase II, AI-assisted)

We examine the hidden representations of the NeuReduce Transformer and intervene on them to explain why two rewrites from Phase I, renaming variables and reordering terms, break the model although they leave the mathematical value unchanged. The released checkpoint is used without retraining.

## Main findings

- **Learned representations.** Inputs with the same answer move together inside the model. For 6,774 two-variable evaluation inputs without a duplicate in the training data, the nearest training expression (cosine similarity in the 256-dimensional space) has the same answer in 9% of cases at the input embeddings, 22% after the encoder and 60% in decoder layer 2, before the first character is written. UMAP maps of all 10,885 evaluation inputs show the three most frequent answers scattered at the input and grouped at the later stages. See `first_pass/01_meaning_vs_form.ipynb` and section 1 of `analysis.ipynb`.
- **Variable renaming.** On 4,153 correctly solved `x,y` inputs, renaming one variable (`x → a`) keeps the first-variable decision correct in 98% of cases. Renaming both (`x,y → a,b`) leaves 5%: the model writes `x` in 42% and `b` in 43%. Whole answers are correct in 94% and 2% of a 1,000-case sample. See `trace_the_failure.ipynb` and section 2 of `analysis.ipynb`.
- **Encoder state repair.** Replacing only the final encoder states at the `a` positions with those from the one-letter run restores the first-variable decision in 91% of cases and the whole answer in 60%. The same replacement at the other letter gives 13%, and a random change of equal size 8%. Adding the mean difference between the two runs as a single direction at `a` restores the decision in 90% (random direction: 4%). See `trace_the_failure.ipynb`.
- **Dependence on the familiar variable.** Hiding `y` from the other characters in encoder self-attention makes the working one-letter run fail in the same way: `a` is written in 18% instead of 98%, and `x` in 72%. In the training data 79.1% of inputs use `x` and `y`, 19.9% one new letter next to `x` or `y`, and two new letters never occur together. See `trace_the_failure.ipynb`.
- **Term reordering.** On 512 matched expressions, whole-expression correctness is 16% after reordering the additive terms. Restoring the original keys in the three decoder cross-attention layers raises it to 21%, restoring the original values to 86%. Decoder attention follows a term to its new position in all 24 heads, while the encoder states of a reordered input already differ from the original after the first encoder layer. See section 3 of `analysis.ipynb`, `data/order.json` and `first_pass/01_meaning_vs_form.ipynb`.

## Folder contents

| Files | Purpose |
| --- | --- |
| `analysis.ipynb` | Presentation notebook with the three investigations (representations, renaming, reordering) and their figures, drawn from the saved measurements in `evidence.js`. |
| `explorer.html`, `evidence.js` | Interactive explorer with three linked views, one per investigation, and the measurement dataset it shares with the notebook. Open `explorer.html` with `evidence.js` beside it. |
| `trace_the_failure.ipynb`, `trace_results.json` | Renaming experiments: the first-variable decision followed through four runs (one new letter, two new letters, encoder states repaired, `y` hidden), with the saved results. |
| `explorer_template.html` | Page template that `trace_the_failure.ipynb` fills to build its interactive view of the four runs. |
| `first_pass/01_meaning_vs_form.ipynb` | First, broad analysis: nearest-neighbour agreement and UMAP maps at each stage of the model, internal distance between an expression and its rewrites, and decoder attention under reordering. |
| `first_pass/04_explorer.ipynb`, `first_pass/explorer_template.html` | Build the first interactive explorer: maps at three stages, nearest training expressions, attention of the decoder layers and Phase I rewrites. |
| `data/order.json` | Saved measurements of the reordering experiment for the 512 matched expressions. |
| `internals.py` | White-box access to the model: layer-by-layer encoding, replacing states, masking attention, next-character scores and greedy decoding. Used by all notebooks. |
| `recompute.py` | Compact reimplementation of the model-side experiments, with the commands `representations`, `renaming` and `ordering`. |
| `style.py`, `first_pass/style.py` | Figure styles for the renaming notebook and the first-pass notebooks. |
| `requirements.txt` | Python packages needed to run the notebooks and scripts. |
