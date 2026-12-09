# AI interaction record - Phase II (AI-aided pair)

**AI-aided pair:** Mykyta Cherniak (k12235884), Eugenio Maggiolini (k12445546)  
**Period:** November–December 2026  
**Model analysed:** Pretrained NeuReduce Transformer (`best-transformer.pt`).  
**AI tools documented:** ChatGPT, OpenAI Codex, Claude Code (Opus 5.5), Claude Fable.

Prompt summaries are paraphrases, not verbatim quotations. Several original prompts may correspond to one prompt listed here.

## Human research direction and how AI broadened the analysis

Phase I showed that mathematically equivalent rewrites, particularly variable renaming and term reordering, can cause NeuReduce to fail. Phase II investigated why these failures occur inside the network rather than collecting further black-box accuracy statistics alone.

We set the research objectives through the prompts documented below, directed follow-up experiments and requested independent challenges to preliminary explanations. We used AI to accelerate implementation and explore alternative mechanisms. Our methodological decisions were informed by AI-assisted checks, rather than treating initial AI-generated conclusions as final.

AI helped design and implement representation extraction, dimensionality reduction, nearest-neighbour comparisons, attention visualizations, activation patching, controlled steering experiments and linked exploratory views. The representation-steering investigation proceeded through an initial exploratory implementation, a second validation round and an independent scientific audit. Later rounds were explicitly asked to challenge earlier results rather than merely extend them.

## Important research objectives, AI contributions and decisions

### Exploratory analysis and representation extraction

1. **Human research objective (prompt summary):** Build on the Phase I findings and design a white-box investigation using the released checkpoint, focusing on variable hallucination and term-order sensitivity.
   - **AI contribution:** AI proposed extracting encoder states and decoder cross-attention and reusing the Phase I rewrite cohorts. It implemented instrumentation and two exploratory notebooks.
   - **Human evaluation and subsequent decision:** We retained the proposed white-box approach, subject to input and prediction validation. Rewrites were checked for semantic equivalence, unchanged inputs were excluded, and archived predictions were checked against live inference. Both renamed letters were confirmed to exist in the vocabularies, ruling out unknown tokens as a simple explanation.

2. **Human research objective (prompt summary):** Investigate whether changes in attention explain why the model generates variables absent from the input.
   - **AI contribution:** AI ranked attention heads and produced attention comparisons between successful and unsuccessful rewrites.
   - **Human evaluation and subsequent decision:** We pursued a more controlled attention analysis rather than accepting illustrative head rankings as an explanation. Comparisons used matched expressions rather than unrelated illustrative examples. Head selection and evaluation were separated. The leading head did not replicate on the check set, and head ablation did not establish a single-head explanation. Further comparisons matched the generated prefix and expected next character.

3. **Human research objective (prompt summary):** Determine whether the encoder represents mathematical meaning or merely the written form of an expression.
   - **AI contribution:** AI proposed representation projections, nearest-neighbour retrieval and comparisons between equivalent rewrites and non-equivalent controls. An explorer linked representations to expression strings, predictions and retrieved neighbours.
   - **Human evaluation and subsequent decision:** We retained the representation analysis but limited the interpretation of projections. Low-dimensional projections were used for exploration, not proof of semantic similarity. Retrieval was evaluated in the original 256-dimensional space against character n-grams, and retrieved targets were checked for equivalence. Counterexamples were matched on surface properties where possible.

### Validation and extension

4. **Human research objective (prompt summary):** Audit the Codex implementation and its preliminary conclusions, finish the incomplete experiments, and investigate one additional mechanism.
   - **AI contribution:** AI regenerated the term-order results, added controls for rewrite severity and examined training-set overlap. The original comparison between different sources had suggested a cosine-similarity gap of about 0.40.
   - **Human evaluation and subsequent decision:** We rejected the original effect size as inflated following the requested audit. Same-source comparisons and additional controls reduced the gap to about 0.10. The direction of the effect survived: equivalent reorderings that fail tend to move further from the original representation. Training near-duplicates were also identified, and subsequent evaluations used a more conservative exclusion rule.

5. **Human research objective (prompt summary):** Check whether the information missing in a failed rename can be restored by transplanting internal representations from a successful rename.
   - **AI contribution:** AI expanded activation patching across encoder layers, added matched-norm random controls, introduced a separate replication cohort and evaluated complete decoded expressions rather than only the next character.
   - **Human evaluation and subsequent decision:** We retained activation patching as an intervention, with the additional controls. Patching the relevant encoder states strongly improved prediction of the expected variable. The distinction between repairing a single output character and repairing an entire expression was retained throughout subsequent analysis.

6. **Human research objective (prompt summary):** Investigate whether the successful donor-state changes share a common direction and whether the decoder has a preference for familiar variable names.
   - **AI contribution:** AI extracted a shared direction `u`, tested donor-free steering and introduced name-blind encoder-memory interventions. The initial explanation combined a decoder preference for familiar names with encoder-side evidence.
   - **Human evaluation and subsequent decision:** We chose to retain and extend the steering experiments while subjecting the proposed mechanism to further tests. The familiar-name default was observed, but the proposed explanation of which examples fail was later rejected because the compared groups differed in variable role. Name-blind memory is also an out-of-distribution intervention and cannot be treated as an exact decomposition of normal model behaviour.

7. **Human research objective (prompt summary):** Reassess the semantic nearest-neighbour result after excluding training examples that are identical or nearly identical to evaluation examples.
   - **AI contribution:** AI introduced stricter overlap checks, separated exact semantic equivalence from equivalence up to renaming and compared retrieval with surface baselines.
   - **Human evaluation and subsequent decision:** We narrowed the claim in light of the stricter evaluation. On 900 queries without training near-duplicates, strict top-1 retrieval was 6.6% for encoder representations versus 2.3% for character n-grams. This supports a relative advantage, not reliable semantic retrieval or general mathematical understanding.

### Independent audit and targeted interventions

8. **Human research objective (prompt summary):** Independently audit the earlier investigations without assuming their conclusions are correct. Reimplement the important measurements, challenge the controls and keep only supported findings.
   - **AI contribution:** AI wrote independent model instrumentation, equivalence checks and bootstrap analyses. It reproduced the matched term-order result and the main patching effects, while identifying incorrect attention baselines and a variable-role confound.
   - **Human evaluation and subsequent decision:** We used the requested independent audit to revise or withdraw earlier claims where the comparisons did not support them. The corrected term-order comparison yielded a gap of 0.100 (95% bootstrap CI [0.087, 0.114]) and a severity-matched AUC of 0.775. This is predictive evidence, not proof of a causal mechanism.

9. **Human research objective (prompt summary):** Test whether `u` genuinely represents a variable role rather than simply carrying information about the letter used to construct it.
   - **AI contribution:** AI found that the original direction, estimated using `a`, could introduce that letter into unrelated outputs. It constructed a letter-averaged direction and tested both intervention signs, multiple letters and the specific expressions predicted by a role-swap hypothesis.
   - **Human evaluation and subsequent decision:** We adopted the letter-averaged direction for the role hypothesis rather than treating the original letter-specific direction as evidence of a general role. For example, adding the letter-averaged direction at `b` in working `{x,b}` inputs produced the predicted role-swapped expression in 90.1% of cases (random control: 0%). A separate donor-free intervention using the original direction restored the next letter in 94.6% and the whole expression in 64.0% of 186 selected unseen failures. The role interpretation is supported by interventions but remains qualified; the complete binding circuit is not established.

### Complementary experimental analysis

10. **Human research objective (prompt summary):** Determine whether renaming failures are merely incorrect letters or include other structural errors.
    - **AI contribution:** AI inspected saved full outputs and distinguished pure letter substitutions, collapsed variable identities and other structural mistakes, including predictions of the familiar `x` and the second input variable.
    - **Human evaluation and subsequent decision:** We retained the distinction between next-character success and whole-expression correctness in the analysis, rather than interpreting a corrected letter as a corrected expression.

## Failure patterns

- **Confounded comparisons:** The initial term-order effect mixed different source expressions. A later decoder-prior comparison mixed different variable roles. Both produced stronger conclusions than the evidence justified.
- **Misleading baselines:** Comparing hallucinated names with ordinary `x,y` inputs suggested that the decoder continued attending to the renamed letter. Comparing with a successful rename of the same expression instead showed a substantial attention drop (0.82 to 0.20). The earlier claim was withdrawn.
- **Overinterpretation of representations:** High cosine similarity, visually separated clusters and a difference vector were initially treated as stronger evidence of mathematical meaning or variable roles than they actually provided.
- **Insufficient controls and generalization:** Early patching and retrieval experiments required stronger random controls, independent cohorts and exclusion of near-duplicates. Repairing a single token did not necessarily repair the expression.
- **Implementation and visualization issues:** Missing output directories, an incorrect swapped-name comparison, environment incompatibilities and overlapping plot labels required correction. Some issues were caught through unit checks and reruns.
- **Overconfident causal explanations:** Attention associations and successful interventions can identify contributing mechanisms, but they do not establish that a component is necessary, sufficient in every context or solely responsible for failure.

## Emerging best practices

- Give AI the actual code, checkpoint and prior results rather than asking it to work from a verbal description alone.
- Ask successive AI agents to independently reproduce measurements and actively search for confounds, not simply agree with earlier conclusions.
- Use matched comparisons, independent cohorts, semantic checks and appropriate random controls. Check training-set overlap explicitly.
- Separate observations, predictive relationships, interventions and mechanistic interpretations. Require specific predicted outputs before accepting a proposed mechanism.
- Use dimensionality reduction for exploration and validate quantitative claims in the original representation space. Link visualizations to individual examples and raw measurements.
- Evaluate full free-running outputs as well as teacher-forced logits or individual characters. Report cohort selection and distinguish selected-case results from general performance.
- Preserve negative results and corrected interpretations. AI accelerates implementation and exploration, but independent verification is essential and can introduce substantial additional work.
- Maintain a shared measurement dataset and document missing cohort definitions and other reproducibility gaps rather than reconstructing them without evidence.

## Supporting artifacts

- [Representation-steering investigation](../phase2/ai_aided/representation_steering/README.md): exploratory notebooks, independent audits, controlled interventions, figures and saved results.
- [Internal-mechanisms investigation](../phase2/ai_aided/internal_mechanisms/README.md): experimental measurements, model interventions and reproducibility limitations.
- [Phase I interaction record](phase1.md): original black-box investigation and rewrite experiments motivating Phase II.

