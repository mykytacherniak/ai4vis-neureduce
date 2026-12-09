# AI4Vis Project — NeuReduce

## Task

We investigate **Mixed Boolean-Arithmetic (MBA) deobfuscation**, which simplifies obfuscated expressions that mix arithmetic and bitwise operations into an equivalent but more concise form.

For example:

```text
(x | y) - (~x & y)  →  x
```

Our objective was to understand which properties of expressions influence NeuReduce's predictions and what the model's internal representations reveal about its successes and failures. The project consists of two phases, each involving a human-only and an AI-aided investigation.

**Paper:** [NeuReduce (Findings of EMNLP 2020)](https://aclanthology.org/2020.findings-emnlp.56.pdf)

## Model and dataset

We used the pretrained **Transformer variant of NeuReduce**, a character-level encoder–decoder model for MBA simplification, without retraining it.

The dataset consists of generated MBA expressions paired with their simplified forms. Our analysis uses the released PyTorch dataset, containing 54,424 expression pairs: 43,539 training examples and 10,885 evaluation examples.

Important: the NeuReduce paper describes a generated set of one million expressions; the file released with the code, which the checkpoint and our analysis use, contains the 54,424 pairs above.

**NeuReduce repository:** https://github.com/fvrmatteo/NeuReduce (fork of `nhpcc502/NeuReduce`)

**Dataset and checkpoint in the upstream repository:**

```text
PyTorch/dataset.csv
PyTorch/best-transformer.pt
```

## Investigations and main findings

### Phase I — Black-box analysis

- **Human-only:** Structural expression features, feature selection, UMAP projections and linked distributions were used to investigate prediction errors. Three-variable expressions had a substantially higher failure rate than two-variable expressions, although most failures were not clearly separated by the selected features.
- **AI-aided:** Error taxonomy, memorization analysis and mathematically equivalent rewrites revealed sensitivity to variable names and term order. In particular, replacing familiar variable names could lead the model to generate variables absent from the input.

### Phase II — Internal model analysis

- **Human-only:** The investigation traced variable hallucinations through matched expressions, examined decoder cross-attention and used attention-head ablations to test the contribution of particular heads to copying unfamiliar variable names.
- **AI-aided:** Representation projections, nearest-neighbour comparisons and controlled interventions on encoder states and cross-attention keys and values were used to investigate renaming and reordering failures. Additional activation-patching and steering experiments explored variable binding.

Together, the results indicate that NeuReduce is sensitive to the written form of expressions despite their mathematical equivalence. The interventions identify contributing internal mechanisms.

## Repository structure

| Path | Contents |
| --- | --- |
| [`data/`](data/) | Saved training and evaluation predictions, correctness labels and structural features. |
| [`src/`](src/) | Shared model loader, inference, expression analysis and prediction generation. |
| [`phase1/human_only/`](phase1/human_only/) | Data selection, feature selection, UMAP and exploratory analysis notebooks. |
| [`phase1/ai-aided/`](phase1/ai-aided/) | Black-box analysis notebooks, rewrite experiments, error taxonomy, saved results and interactive visualizations. |
| [`phase2/human_only/`](phase2/human_only/) | Internal model investigation notebooks, including nearest-neighbour and presentation analyses. |
| [`phase2/ai_aided/internal_mechanisms/`](phase2/ai_aided/internal_mechanisms/) | Representation analysis, renaming and reordering interventions, cached measurements and a linked interactive explorer. |
| [`phase2/ai_aided/representation_steering/`](phase2/ai_aided/representation_steering/) | Representation geometry, attention analysis, activation patching, steering experiments, figures and numerical results. |
| [`ai-interactions/`](ai-interactions/) | Important AI interactions and analytical decisions for both phases. |
| [`presentation/`](presentation/) | Final presentation slide deck. |
| [`ai_reflection_midpoint.md`](ai_reflection_midpoint.md) | Original Phase I reflection on GenAI usage. |
| [`ai_reflection_final.md`](ai_reflection_final.md) | Final reflection covering both phases. |
| [`team-info.json`](team-info.json), [`workload.json`](workload.json) | Team information and workload distribution. |
| [`requirements.txt`](requirements.txt) | Shared Python dependencies. |