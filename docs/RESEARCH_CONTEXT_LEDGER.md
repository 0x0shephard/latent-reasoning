# Research context ledger

Last updated: 2026-10-19 (rev 5)

## Purpose

This is the durable source of truth for continuing the CODI–KaVa project when the
conversation becomes too long or is compacted. Read this file before proposing another
experiment. It records the original question, the instructor's criticism, the
TSV-inspired pivot, completed experimental gates, current evidence, and the next
decision.

Entries §60–§82 reconstruct the September 2026 work that ran without ledger
updates: the answer-readout compression track that grew out of §59's "route 2"
(§61–§68) and the KV-cache compression track (§69–§81), with §82 recording the
assessment. §83 is the first experiment run after that assessment, and it closes the
KV track with a mechanistic finding rather than another null. Read §82 and §83 first.

Entries §108–§141 are the latent-monitor-audit chapter (October 2026): causal instruments
on released checkpoints, the cascade, the hijack, the causal test of a published monitor,
and the closure of the accuracy question. §107 and §141 are the two assessments that
bracket it; read §141 first for the current state and decision.

## 1. Original problem and research question

The project began in efficient test-time reasoning and efficient LLM inference:

- test-time reasoning can improve quality by spending more inference compute
- efficient inference tries to spend that compute only when useful and execute it with
  less memory, latency, and energy
- long reasoning traces increase generated tokens and KV-cache memory
- latent-reasoning methods try to replace explicit text reasoning with compact
  continuous computation

The starting methods were CODI, KaVa, and R-KV:

- CODI compresses chain-of-thought into continuous latent states through
  self-distillation
- KaVa adds compressed key/value trajectory supervision
- R-KV selects KV-cache positions using redundancy-aware compression

The first broad question was:

> Which method is better for latent mathematical reasoning, CODI or KaVa?

It was refined into:

> Under an identical architecture, dataset, optimizer, decoding procedure, latent
> budget, and training budget, does KaVa's compressed KV-trajectory supervision improve
> over CODI's endpoint hidden-state distillation?

The mechanism question was:

> If KaVa improves, is the improvement specifically caused by R-KV-compressed
> trajectory supervision?

## 2. Initial controlled pilot

CODI and KaVa were implemented in a shared GPT-2 harness with:

- pretrained GPT-2 initialization
- 385,620 training examples
- six autoregressive latent positions
- one epoch
- batch size four
- 96,405 optimizer steps
- identical evaluation and numeric exact-match scoring

The pilot found:

- full seed-zero CODI macro accuracy: 11.28 percent
- full seed-zero KaVa macro accuracy: 13.29 percent
- paired gain: +2.01 percentage points
- 95 percent paired-bootstrap interval: +0.44 to +3.60 points
- capped matched-seed differences: +2.17, +0.97, and +1.08 points
- most of the gain came from MultiArith
- cross-example latent shuffling harmed KaVa more than CODI in the capped pilot

These were real results for the trained checkpoints, but the absolute accuracies were
far below the papers.

## 3. First major criticism and correction

The instructor raised three objections:

1. KaVa accuracy around 13 percent was too low for strong conclusions about the
   methods.
2. Official CODI checkpoints were available and should have been used as an evaluator
   and reproduction gate.
3. The local setup was not sufficiently paper-aligned to be treated as a reproduction.

The pilot used one epoch and batch size four because of compute and time constraints.
Published work used substantially more training, larger effective batches, and, for
KaVa, larger instruction models and a different latent mechanism. The pilot was
therefore reclassified as a compute-limited controlled experiment rather than a
reproduction.

Corrective principle:

> Do not make mechanistic claims from low-accuracy pilot checkpoints when a
> paper-accuracy official checkpoint can be used.

## 4. Updated teacher-target question

The project moved from the broad method comparison toward the supervision target:

> Under a fixed teacher-target budget and a paper-aligned latent-reasoning setup, which
> parts of the teacher KV trajectory are necessary and sufficient for transferring
> mathematical reasoning, and can a value-aware or answer-causal selector outperform
> R-KV as a distillation target?

This contains two selection problems:

1. **Token-position selection**  
   Which teacher reasoning tokens should be retained under a fixed budget?

2. **Information-direction selection**  
   Within the selected high-dimensional keys and values, which directions contain
   transferable task signal rather than noise or redundant representation structure?

R-KV was the proposed position selector. A TSV-inspired spectral method was proposed
for selecting information directions.

## 5. Instructor skepticism and the TSV suggestion

The instructor's central skepticism was:

> It may be difficult to find a stable correct-answer causal pattern because hidden
> states and KV representations contain substantial noise.

The suggested analogy was Task Singular Vectors from model merging. TSV-style methods
use spectral structure to separate recurring task signal from noisy or interfering
directions.

Applied here, the proposal became:

> First test whether differences between teacher and student KV trajectories contain
> stable low-rank signal subspaces. Let R-KV choose teacher token positions, and let a
> TSV-inspired spectral step identify which directions within those KV representations
> should be distilled.

Intuitively:

```text
R-KV chooses where to look.
The spectral step chooses what information to keep.
```

The working hypothesis was:

```text
teacher/student KV relationship
    = stable low-rank transferable signal
    + noise and redundant directions
```

## 6. Why the hypothesis was split into gates

Expensive distillation was postponed. The hypothesis was divided into increasingly
strong tests:

1. Does low-rank structure exist?
2. Is it paired teacher–student structure rather than marginal covariance?
3. Does it predict teacher KV information on untouched examples?
4. Is R-KV uniquely better than matched position-selection controls?
5. Do learned spectral directions affect answers more than random directions?
6. Only if earlier gates pass, does the target improve downstream student training?

These properties are different:

- **stable** means a pattern repeats across data splits
- **predictive** means student states reconstruct teacher information
- **causal** means changing the information changes answers
- **transferable** means supervising with it improves a newly trained student

One does not automatically imply the next.

## 7. Spectral diagnostics

### Stage 1 residual covariance

Teacher-minus-student KV residuals appeared low-rank and split-stable, but shuffled
teacher–student pairings were similarly stable.

Result:

> Not supported by the preregistered gate.

Residual covariance mixed marginal teacher and student structure with their paired
relationship. Stable covariance alone did not isolate transferable signal.

### Stage 1b paired cross-subspaces

Whitened teacher–student cross-covariance was used to isolate paired dependence. The
pooled layer-head gate failed because pooling six latent positions mixed different
position-specific relationships. Position-resolved results were much stronger than
their shuffled controls.

Interpretation:

> Latent-position identity matters and should not be pooled away.

### Stage 1c held-out reduced-rank prediction

Maps were fitted on one split and evaluated on the untouched split while preserving
latent position.

Key 5,000-example results:

- key rank-four held-out R-squared: 0.2629
- key actual-minus-shuffle R-squared: 0.2735
- key rank/full retention: 0.8272
- value rank-four held-out R-squared: 0.1730
- value actual-minus-shuffle R-squared: 0.1813
- value rank/full retention: 0.7182

The key gate passed. The value gate missed the preregistered 80 percent full-rank
retention requirement.

Interpretation:

> Stable position-conditioned rank-four **predictive** structure existed,
> particularly for keys. This did not establish answer causality.

## 8. Short pilot projection training

A 10,000-step pilot compared continued CODI training, full key supervision, learned
rank-four key supervision, and random rank-four key supervision. Learned rank-four
supervision did not outperform full or random-rank supervision.

This was not decisive because it inherited the low-quality local checkpoint and short
continuation budget. It motivated moving important tests to an official checkpoint.

## 9. Official CODI reproduction gate

The author-released CODI GPT-2 checkpoint was loaded with its released LoRA,
projection, prompts, latent-generation procedure, and scoring protocol.

Full GSM8K:

- correct: 576 of 1,319
- accuracy: 43.669 percent
- published reference: 43.7 percent
- gate: passed

This removed undertraining and evaluator-compatibility confounds.

## 10. Official low-rank replication

The paired collection and reduced-rank analysis were repeated on the official
checkpoint using:

- 2,000-example seed-zero calibration
- independent 5,000-example seed-one calibration
- exact layer, head, and latent-position alignment
- R-KV-selected teacher trace positions
- shuffled-pairing nulls
- held-out reduced-rank prediction

The predictive low-rank result replicated on the paper-accuracy checkpoint. It was not
an artifact of the undertrained pilot, but it still answered prediction rather than
answer causality.

## 11. R-KV selector specificity

The official 5,000-example experiment compared R-KV, uniform selection, and four fixed
random selectors under matched examples, states, splits, and shuffled nulls.

Held-out position-conditioned signal R-squared:

| Selector | Key | Value |
| --- | ---: | ---: |
| R-KV | 0.1686 | 0.0872 |
| Uniform | 0.1770 | 0.0955 |
| Random controls | approximately 0.092 | approximately 0.041 |

Result:

> R-KV selector specificity not supported.

R-KV clearly beat random selection but did not beat uniform selection. It was not
established as the uniquely best source of predictable teacher KV signal.

## 12. Boundary-aware selector

A fresh disjoint 5,000-example experiment tested a selector that always retained the
first and last valid trace tokens and used R-KV for four interior positions.

Aggregate results sometimes favored the candidate, but the predefined per-group
margins and win fractions against all structured controls were not met.

Result:

> Boundary-aware R-KV specificity not supported.

Decision:

> Stop designing token selectors based only on predictable linear KV signal.

## 13. Official spectral-causality experiment

The next experiment tested whether learned rank-four student KV directions were more
causally important than energy-matched random rank-four directions.

For centered vector `x - mean` and learned projector `P`:

```text
retain learned = mean + P(x - mean)
remove learned = mean + (I - P)(x - mean)
```

Random controls used groupwise random orthonormal rank-four bases scaled to match
expected projected calibration energy. Keys and values were intervened on together,
immediately after a selected latent KV entry was appended and before later computation
consumed it.

Evaluation:

- frozen official CODI checkpoint
- full 1,319-example GSM8K
- unchanged baseline reproduced first
- positions 0 through 5 and all positions jointly
- retain tested sufficiency
- remove tested necessity
- primary family: retain/remove at positions 4 and 5
- 10,000 paired-bootstrap samples
- exact McNemar tests
- Holm correction across four primary comparisons

Primary results:

| Position | Intervention | Baseline | Learned | Random | Learned minus random | 95% CI | Holm p |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | retain | 0.4367 | 0.3821 | 0.3806 | +0.0015 | [+0.0000, +0.0038] | 1 |
| 4 | remove | 0.4367 | 0.4329 | 0.4359 | -0.0030 | [-0.0076, +0.0015] | 1 |
| 5 | retain | 0.4367 | 0.4344 | 0.4352 | -0.0008 | [-0.0045, +0.0023] | 1 |
| 5 | remove | 0.4367 | 0.4352 | 0.4359 | -0.0008 | [-0.0038, +0.0015] | 1 |

Result:

> Learned subspace causality not supported.

Position-sweep observations:

- retaining rank four at position 0 reduced accuracy by about 13 points for both
  learned and random directions
- retaining rank four at position 4 reduced accuracy by about 5.5 points for both
- position 5 retention remained close to baseline for both
- retaining rank four at all six positions reduced accuracy from 43.67 percent to
  about 13 percent for both learned and random directions
- removing learned rank-four directions caused only small changes
- learned-minus-random effects were tiny throughout the sweep

Interpretation:

> Four dimensions are often insufficient as the only KV information, but the learned
> four dimensions are not meaningfully better than matched random dimensions. Removing
> them also causes little unique damage.

## 14. Current scientific conclusion

The completed evidence supports:

> Stable, position-conditioned, teacher-predictive low-rank KV structure exists in the
> official CODI checkpoint, especially for keys. However, R-KV was not superior to
> uniform position selection, and full-GSM8K interventions found no evidence that the
> learned rank-four directions were more necessary or sufficient for correct answers
> than energy-matched random directions.

The TSV-inspired method found recurring structure, but recurring structure was not the
same as answer-causal signal.

Intuitive analogy:

> Engine sound is a stable and predictable sign that a car is moving, but removing the
> sound does not stop the car. The discovered KV directions may describe computation
> without steering it.

## 15. Status of the updated question

What has been answered:

- stable low-rank predictive teacher–student KV structure exists
- latent-position identity matters
- R-KV is stronger than random but not stronger than uniform for predictable linear
  signal
- tested learned rank-four directions are not uniquely necessary or sufficient for
  official CODI GSM8K answers

What remains unanswered:

- which teacher KV tokens are answer-causal
- whether keys and values have different causal roles
- whether an answer-conditioned selector can beat R-KV
- whether such a selector improves downstream student training
- whether useful causal information is higher-rank, nonlinear, example-specific, or
  distributed redundantly across layers and heads

The evidence does **not** justify spectral distillation training with the learned
rank-four targets.

## 16. Possible next question

If the project continues, the cleanest narrower question is:

> Under a fixed six-target budget, can teacher KV positions selected by their measured
> causal effect on correct-answer probability outperform R-KV, uniform, and random
> selection on held-out mathematical reasoning examples?

The definition of signal would change:

```text
Old:
information that reconstructs the teacher KV representation

New:
information whose removal changes correct-answer probability
```

Minimal HOW:

1. Run the teacher and record correct-answer log-probability.
2. Modify or remove each eligible reasoning token's key and value.
3. Measure the change in correct-answer log-probability.
4. Score keys and values separately.
5. Use gradient-times-activation for inexpensive screening.
6. Validate high- and low-scoring tokens with exact interventions on untouched data.
7. Compare fixed-budget answer-causal, R-KV, uniform, and random selectors.
8. Require a held-out causal advantage before new student training.
9. Only after a positive gate, compare downstream distillation with identical compute.

This is a possible next direction, not an already approved experiment.

## 17. Decisions not to reverse without new evidence

- Do not treat the low-accuracy local CODI/KaVa models as paper reproductions.
- Do not use the pilot's 13 percent accuracy for strong method-level claims.
- Do not claim that predictive low-rank KV directions are answer-causal.
- Do not claim that R-KV is uniquely superior to uniform selection.
- Do not start rank-four spectral distillation based on the completed gates.
- Do not design more selectors using only the same predictable-linear-signal objective.
- Use official or paper-accuracy checkpoints for mechanistic claims.
- Keep target count, model, data, decoding, and compute fixed across selectors.
- Separate exploratory observations from preregistered confirmation tests.

## 18. Durable artifacts and code

External Google Drive roots:

```text
MyDrive/CODI_KAVA/
  outputs/official_codi_gpt2/
  outputs/official_codi_kv_subspaces/n5000_seed1/
  outputs/official_codi_selector_specificity/n5000_seed1/
  outputs/official_codi_boundary_selector/n5000_seed2/
  reports/
  logs/
```

Completed Kaggle causal export:

```text
/kaggle/working/official_codi_kv_causal_export/
```

Completed Kaggle kind-level target-utility export:

```text
/kaggle/working/official_codi_kv_target_utility_export/
```

The Kaggle result should be saved as a Kaggle dataset or imported to Drive before its
notebook version is deleted. Large external statistics and prediction files are not
necessarily present in the local repository.

Protocol documents:

- `docs/OFFICIAL_CODI_VALIDATION.md`
- `docs/OFFICIAL_CODI_KV_SUBSPACES.md`
- `docs/OFFICIAL_CODI_SELECTOR_SPECIFICITY.md`
- `docs/OFFICIAL_CODI_BOUNDARY_SELECTOR.md`
- `docs/OFFICIAL_CODI_KV_CAUSAL.md`
- `docs/ANSWER_CAUSAL_SIGNAL_DEFINITION.md`
- `docs/OFFICIAL_CODI_KV_TARGET_UTILITY.md`
- `docs/OFFICIAL_CODI_KV_GRADIENT_SIGNAL.md`

Execution notebooks:

- `notebooks/colab_official_codi_validation.ipynb`
- `notebooks/colab_official_codi_kv_subspaces.ipynb`
- `notebooks/colab_official_codi_selector_specificity.ipynb`
- `notebooks/colab_official_codi_boundary_selector.ipynb`
- `notebooks/colab_official_codi_kv_causal.ipynb`
- `notebooks/kaggle_official_codi_kv_causal.ipynb`
- `notebooks/kaggle_official_codi_kv_target_utility.ipynb`
- `notebooks/kaggle_official_codi_kv_gradient_signal.ipynb`

Core code:

- `scripts/collect_official_codi_kv_subspaces.py`
- `scripts/export_official_codi_student_subspaces.py`
- `scripts/run_official_codi_kv_causal.py`
- `scripts/analyze_official_codi_kv_causal.py`
- `src/mech/kv_reduced_rank.py`
- `src/mech/official_codi_kv_intervention.py`
- `src/eval/official_codi_kv_causal_analysis.py`
- `src/models/official_codi.py`
- `scripts/run_official_codi_kv_target_utility.py`
- `src/mech/kv_target_utility.py`
- `src/eval/official_codi_kv_target_utility_analysis.py`
- `scripts/run_official_codi_kv_gradient_signal.py`
- `src/mech/kv_gradient_signal.py`
- `src/eval/official_codi_kv_gradient_signal_analysis.py`

## 19. Instructions for future continuation

Before continuing:

1. Read this file.
2. Confirm that the completed Kaggle causal export is stored durably.
3. Treat the rank-four spectral-causality experiment as complete and negative.
4. Do not repeat the learned-versus-random rank-four experiment.
5. State exactly which remaining question any proposed experiment answers.
6. Require a cheap held-out gate before recommending expensive training.
7. Bound conclusions to official CODI GPT-2, rank-four linear subspaces, six latent
   positions, and GSM8K.

Current decision point:

> Either close the TSV-inspired rank-four direction as a rigorous negative result and
> write it up, or design a separate answer-conditioned causal-selection gate. Do not
> proceed directly to distillation training.

## 20. Operational signal definition

The project chose the answer-conditioned path and froze the vocabulary and evidence
hierarchy in `docs/ANSWER_CAUSAL_SIGNAL_DEFINITION.md`.

The central definition is:

> Answer-causal KV signal is information whose matched intervention produces a
> reproducible change in held-out gold-answer probability beyond an
> intervention-matched null.

A candidate teacher target must be both:

1. answer-causal under held-out intervention
2. accessible from the student's latent state beyond shuffled pairing
3. optimization-aligned, meaning its matched update lowers held-out answer loss

The label **transferable supervision signal** is reserved for a later compute-matched
training improvement. Stable, low-rank, or teacher-predictive structure alone is now
called structural or predictive signal rather than task signal.

The immediate next step is a hierarchical marginal-utility screen over KV kind, latent
position, and layer group. It compares held-out answer loss after matched functional
updates with and without each target family. Raw distillation loss is not the criterion,
because deleting a non-negative loss term lowers the reported objective mechanically.
Only target families with positive held-out utility proceed to answer-conditioned
direction discovery. Gold-answer log-probability is the differentiable outcome. Numeric
exact match under the released CODI generation protocol remains the confirmatory task
outcome.

No new distillation training is authorized by this definition alone.

## 21. Target-utility implementation

The hierarchical marginal-utility screen is implemented in:

- `scripts/run_official_codi_kv_target_utility.py`
- `src/mech/kv_target_utility.py`
- `src/mech/official_codi_target_utility.py`
- `src/eval/official_codi_kv_target_utility_analysis.py`
- `docs/OFFICIAL_CODI_KV_TARGET_UTILITY.md`

It compares answer-only, correctly paired KV-target, and shuffled KV-target parameter
updates. All updates have the same parameter L2 norm and are evaluated on disjoint
normalized-question groups through stateless functional calls. It starts with key
versus value targets, then permits position and layer-band refinement only for helpful
branches.

The implementation does not itself authorize another TSV decomposition or training
run. Its first required execution is a small GPU smoke test followed by the kind-level
screen.

## 22. Completed kind-level target-utility result

The official-CODI kind-level screen completed on Kaggle with the preregistered
configuration:

- checkpoint revision `fd641b3d3edc`
- 128 discovery and 128 disjoint validation examples
- 32 paired update batches of size four
- all 12 layers and all six latent positions pooled within each KV kind
- L1 KV loss
- relative total update norm `1e-4`
- 10,000 paired update-batch bootstrap samples

Results:

| Target | Candidate vs no target | 95% CI | Candidate vs shuffled | 95% CI | Median gradient cosine | Class |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| key | +0.002446 | [-0.000756, +0.005895] | +0.000882 | [-0.000354, +0.002395] | +0.000906 | neutral or inconclusive |
| value | +0.001083 | [-0.001940, +0.003780] | +0.000647 | [-0.000668, +0.002090] | -0.000361 | neutral or inconclusive |

These are held-out gold-answer NLL changes, not exact-match accuracy points.

Predefined outcome:

> No helpful target family at kind granularity.

Decision:

- do not run position or layer-band refinement under this hierarchy
- do not begin spectral distillation training
- do not interpret the small positive key point estimates as established utility

Bounded conclusion:

> At the final official CODI checkpoint, globally pooled key or value trajectory
> targets did not provide reproducible incremental answer-loss improvement over
> answer-only updates or shuffled KV targets.

This strengthens the distinction between predictable representational structure and
useful optimization signal.

## 23. Sparse answer-aligned gradient follow-up

The next fixed question is:

> Does useful KV supervision exist only as a sparse, consistently answer-aligned
> gradient component that is obscured when complete KV targets are distilled together?

The experiment changes the denoising object from KV activations to the auxiliary
parameter gradient. On a fresh calibration split it ranks trainable parameter
coordinates by repeated positive contributions:

```text
answer gradient * KV gradient
```

The top five percent with at least 60 percent positive batch consistency form one
frozen mask. A fresh update split produces full, learned-sparse, random-sparse,
shuffled-sparse, and complement KV gradient components. A third split measures
one-step answer loss. Auxiliary-gradient energy and total parameter-update norm are
matched.

The primary key gate requires the learned sparse component to beat answer-only, full
KV, random sparse, shuffled sparse, and complement updates with positive paired
bootstrap lower bounds. The word **only** additionally requires the complement to have
a non-positive upper confidence bound versus answer-only.

All 256 normalized question groups from the completed kind-level screen are excluded.
Value results are secondary and cannot change the primary key gate.

Implementation:

- `scripts/run_official_codi_kv_gradient_signal.py`
- `src/mech/kv_gradient_signal.py`
- `src/eval/official_codi_kv_gradient_signal_analysis.py`
- `docs/OFFICIAL_CODI_KV_GRADIENT_SIGNAL.md`
- `notebooks/kaggle_official_codi_kv_gradient_signal.ipynb`

Status:

> Completed on Kaggle. The primary sparse component was not supported.

No exact-match or long-run training claim is authorized by a positive one-step result.

## 24. Completed sparse answer-aligned gradient result

The fresh three-split experiment completed with:

- 128 calibration examples
- 128 update examples
- 128 held-out validation examples
- 32 update batches of size four
- zero normalized-question overlap among the three splits
- exclusion of all 256 question groups from the earlier kind-level screen
- five-percent learned coordinate mask
- cardinality-matched random mask
- matched auxiliary-gradient energy
- matched total parameter-update norm
- 10,000 paired update-batch bootstrap samples

Primary key results:

| Comparison | Mean advantage | 95% CI |
| --- | ---: | ---: |
| sparse vs no target | +0.000949 | [-0.000129, +0.002545] |
| sparse vs full KV | -0.001161 | [-0.003045, +0.000093] |
| sparse vs random sparse | +0.001914 | [-0.000228, +0.005461] |
| sparse vs shuffled sparse | +0.001798 | [+0.000089, +0.005044] |
| sparse vs complement | -0.000302 | [-0.000871, +0.000179] |
| full KV vs no target | +0.002110 | [-0.000109, +0.005113] |
| complement vs no target | +0.001250 | [-0.000109, +0.003128] |

Secondary value results:

| Comparison | Mean advantage | 95% CI |
| --- | ---: | ---: |
| sparse vs no target | +0.000631 | [-0.000122, +0.001712] |
| sparse vs full KV | -0.000888 | [-0.002356, +0.000050] |
| sparse vs random sparse | +0.001760 | [-0.000035, +0.005149] |
| sparse vs shuffled sparse | +0.001850 | [+0.000052, +0.005227] |
| sparse vs complement | -0.000234 | [-0.000667, +0.000058] |
| full KV vs no target | +0.001519 | [-0.000129, +0.004137] |
| complement vs no target | +0.000865 | [-0.000108, +0.002118] |

Gradient diagnostics:

| KV kind | Median sparse cosine | Positive batch fraction |
| --- | ---: | ---: |
| key | +0.018981 | 0.7812 |
| value | +0.039987 | 0.7812 |

Predefined outcome:

> Primary sparse component not supported.

The sparse mask beat the shuffled-pairing sparse condition for both keys and values.
This supports a narrow observation that the mask retained some example-pairing
information. It does not support useful sparse optimization signal because:

- sparse did not reproducibly beat answer-only
- sparse did not beat complete KV gradients
- sparse did not beat cardinality-matched random coordinates
- sparse did not beat the coordinate complement
- the complement was not demonstrably unhelpful

The positive gradient cosines therefore did not translate into the required held-out
utility pattern.

Bounded conclusion:

> At the final official CODI checkpoint, a fixed five-percent coordinate mask selected
> by calibration-batch answer-gradient alignment did not isolate a uniquely useful KV
> supervision component. It isolated pairing-sensitive structure, but not a component
> that improved held-out answer loss beyond the full, random, complement, and
> answer-only controls.

Decision:

- close this coordinatewise answer-alignment definition
- do not tune sparsity or consistency thresholds on these results
- do not begin distillation training with this mask
- preserve the result as a rigorous negative gate

This result does not rule out nonlinear, example-conditional, higher-rank, or
training-stage-dependent KV utility. Testing any of those would require a new
question, fresh data, and a separately preregistered gate.

## 25. Pivot to predictable KV-compression risk

Because paper-level KaVa weights and a complete reproduction path are not publicly
available, the project stepped back from method comparison and adopted a cheaper
inference-only question:

> Is KV-compression failure a stable, problem-specific property that could be
> predicted, or is it mainly sampling noise and ordinary problem difficulty?

The preregistered pilot uses DeepSeek-R1-Distill-Qwen-1.5B, first selects a dataset
whose full-cache accuracy is between 60 and 85 percent, and then compares full-cache
decoding with 90, 50, 25, and 10 percent generated-token cache retention on 150
disjoint questions. Its decisive viability test is whether compression failures are
nested as retention tightens and exceed the stochastic full-cache noise floor.

The first Kaggle execution is invalid and must not be interpreted. On a T4 it forced
the BF16-origin model into float16. All screened answers collapsed into one repeated
punctuation token until the 2,048-token limit, and recorded entropy was non-finite.
The resulting zero accuracies therefore failed numerical validation before they
could test the research hypothesis.

The repaired workflow now requires, before any scientific screen:

- automatic BF16 on supported GPUs and float32 on T4-class GPUs
- finite logits and predictive entropy
- exact greedy-token parity between the custom full-cache decoder and
  `transformers.generate`
- rejection of repeated-token collapse
- a fixed eight-example GSM8K parsing and accuracy gate
- a finite, non-degenerate compressed-cache smoke decode

Status:

> The third repaired Kaggle screen is numerically valid and complete. No candidate
> passed all preregistered dataset-selection criteria, so the compression sweep has
> not run.

The valid third-run screen used float32 on a T4. Exact decoder parity, finite logits
and entropy, functional GSM8K performance, and non-degenerate compressed decoding
all passed. All 158 screen records were complete and finite.

Observed screen:

| Dataset | Correct | Accuracy | Median generated tokens | Length-limited |
| --- | ---: | ---: | ---: | ---: |
| GSM8K | 50 / 64 | 78.125% | 405.0 | 0 / 64 |
| MATH-500 | 32 / 64 | 50.000% | 1,948.5 | 31 / 64 |
| AIME 2024 | 1 / 30 | 3.333% | 2,048.0 | 30 / 30 |

GSM8K failed only the minimum 512-token reasoning-length rule. MATH-500 failed the
60% minimum accuracy rule but was visibly constrained by the 2,048-token ceiling.
AIME failed accuracy and cannot leave 150 fresh problems. The primary research
question remains unanswered because there is not yet an eligible dataset on which
to measure compression-risk structure.

The earlier float16 and bfloat16 T4 runs remain diagnostic failures and must not be
used as scientific evidence or resume sources.

## 26. MATH-500 generation-budget diagnostic

Before moving to a larger model, the next bounded question is:

> Did MATH-500 fail the dataset screen because the 2,048-token generation ceiling
> truncated the 1.5B model's reasoning?

The paired diagnostic holds the model, revision, float32 precision, prompt, greedy
decoding, grader, and exact 64 questions fixed. Only `max_new_tokens` changes from
2,048 to 4,096. It records the paired accuracy change, answer flips, recovery among
previously length-limited examples, and remaining length truncation.

The original eligibility gate is not relaxed. The candidate cap must recover:

- 60% to 85% accuracy
- at least 512 median generated tokens
- at least 150 disjoint examples remaining

If the paired diagnostic passes, a fresh disjoint 64-question MATH-500 confirmation
must independently pass the same rule before the 150-question compression sweep is
authorized. If the paired diagnostic fails, no confirmation or compression run is
started.

Implementation:

- `configs/kv_risk_math_token_budget.yaml`
- `scripts/run_kv_risk_math_token_budget.py`
- `notebooks/kaggle_kv_risk_math_token_budget.ipynb`
- `docs/KV_RISK_MATH_TOKEN_BUDGET.md`

Status:

> Completed. The candidate cap remained binding and did not reach the unchanged
> accuracy gate.

Observed paired result:

| Metric | 2,048 tokens | 4,096 tokens |
| --- | ---: | ---: |
| Correct | 32 / 64 | 37 / 64 |
| Accuracy | 50.000% | 57.8125% |
| Length-limited | 31 / 64 | 20 / 64 |
| Median generated tokens | 1,948.5 | 1,948.5 |

The accuracy change was +7.8125 points with a 95% paired-bootstrap interval from
-1.5625 to +17.1875 points. There were seven incorrect-to-correct and two
correct-to-incorrect changes. Among the 23 previously length-limited incorrect
answers, seven recovered.

All 33 previously completed EOS generations reproduced exactly. Every one of the
31 censored 2,048-token sequences was an exact prefix of its 4,096-token
continuation. The paired change is therefore a deterministic token-budget effect,
not sampling noise.

The original minimum requires 39 correct answers out of 64. The candidate produced
37, and 20 questions still reached the new ceiling. Fresh confirmation and the
compression sweep were correctly blocked.

## 27. Final 8,192-token eligibility extension

The final bounded question for the 1.5B configuration is:

> When only the 20 still-censored MATH-500 questions are allowed to continue from
> 4,096 to 8,192 tokens, does the composed 64-question screen cross the unchanged
> eligibility gate?

The 44 completed greedy outputs are reused. Only the 20 length-limited questions
are regenerated. Each new output must preserve the complete 4,096-token sequence
as an exact prefix before it can enter the composition.

The unchanged gate still requires:

- 60% to 85% accuracy
- at least 512 median generated tokens
- at least 150 disjoint questions remaining

If the composed result passes, a fresh disjoint 64-question confirmation runs at
8,192 tokens. Only a passing fresh confirmation authorizes the 150-question
compression-risk pilot. Any failure closes this 1.5B configuration. No further
token-cap escalation is allowed.

Implementation:

- `configs/kv_risk_math_token_budget_8192.yaml`
- `scripts/run_kv_risk_math_token_budget_8192.py`
- `notebooks/kaggle_kv_risk_math_token_budget_8192.ipynb`
- `docs/KV_RISK_MATH_TOKEN_BUDGET_8192.md`

Status:

> Implemented and statically validated. Kaggle execution remains.

## 28. Historical teacher-colon versus student-pre-cue TSV-C diagnostic

The earlier spectral work operated on teacher and student KV trajectories. It established
stable low-rank relationships, but the learned directions were not more causally useful
than matched random directions. R-KV was not superior to uniform token selection, and
complete, sparse, and answer-gradient-selected KV targets failed their held-out utility
gates. Those results do not directly test CODI's native distillation target because CODI
matches hidden states at an answer-cue endpoint rather than KV trajectories.

The bounded historical question was:

> At the paper-accuracy official CODI checkpoint, do leading singular directions of the
> teacher-student endpoint hidden-state residual provide specifically useful answer
> updates beyond answer-only, random, bottom-spectrum, and shuffled controls?

The original TSV-C method compresses per-layer weight-difference matrices. This is an
explicit activation-space adaptation and will be called TSV-C-inspired filtering.

The implementation separated transformer depth, but a later pinned-source audit found
that its trajectory alignment was not the native CODI match:

- `endpoint_all_layers` used teacher colon states but student pre-cue latent-six states.
- `endpoint_layer11` used the same cross-location pairing at block 11.

The fixed historical contract used the official 43.67-percent GSM8K checkpoint, 5,000 calibration
questions, 256 update questions, 256 disjoint validation questions, uncentered per-layer
SVD, rank 77, equal auxiliary-gradient norms, equal total-update norms, and 10,000 paired
update-batch bootstrap samples. Its preregistered rule required the all-layer primary
gate to pass four prespecified comparisons with Holm correction.

Implementation:

- `configs/official_codi_gpt2.yaml` under `endpoint_tsvc`
- `scripts/collect_official_codi_endpoint_tsvc.py`
- `scripts/run_official_codi_endpoint_tsvc_utility.py`
- `scripts/analyze_official_codi_endpoint_tsvc.py`
- `notebooks/kaggle_official_codi_endpoint_tsvc.ipynb`
- `docs/OFFICIAL_CODI_ENDPOINT_TSVC.md`

Status:

> Complete as a historical cross-location diagnostic. It cannot authorize or block a
> training study based on CODI's native answer-cue endpoint.

Completed result:

- `endpoint_all_layers` failed all four required comparisons. Learned top-77 versus
  answer-only had mean advantage -0.000466 with 95% CI [-0.001758, +0.000791].
  Learned versus random, bottom-spectrum, and shuffled controls was also non-positive
  or inconclusive. Median answer-gradient cosine was -0.005703.
- `endpoint_layer11` showed a small positive mean advantage over answer-only of
  +0.000215, but its 95% CI [-0.000035, +0.000526] crossed zero and Holm p was 0.3508.
  It did not beat random, bottom-spectrum, or shuffled controls. Median cosine was
  +0.000565.
- Learned top-77 did not beat the full endpoint target in either scope.
- The combined decision was `endpoint_tsvc_not_supported`, with
  `training_authorized=false`.

Durable provenance:

- Kaggle dataset:
  `jonraza15/official-codi-endpoint-tsv-c-inspired-experiment`, version 1
- Run commit: `8b70b0d95e6b28ce3dfc512929bd0ac942f8a427`
- All files in the purpose-built export passed SHA-256 verification after download on
  2026-08-03.

Bounded historical conclusion:

> At the final official CODI checkpoint, the leading rank-77 directions of the
> teacher-colon versus student-pre-cue latent-six residual did not isolate locally useful
> update signal beyond matched controls. This does not answer the native CODI endpoint
> question because the student was sampled before EOT and the answer cue, the embedding
> state was excluded, and the diagnostic used L1 rather than the released SmoothL1 loss.

## 29. Corrected source-native CODI endpoint TSV-C experiment

A pinned-source audit of official CODI revision
`2c2314662c63e9f482ebc46614ffe9af17a241e5` corrected three material details:

1. The student target is gathered at the colon in its decoded `The answer is:` cue,
   after six continuous latents and EOT, not at latent step six itself.
2. The released distillation loop consumes all 13 Hugging Face hidden-state entries for
   GPT-2, including the embedding state and 12 transformer-block outputs.
3. The released GPT-2 run uses SmoothL1, divides each state loss by the unbiased teacher
   standard deviation, and averages over the 13 states.

The corrected primary question is:

> At the paper-accuracy official CODI checkpoint, do leading rank-77 singular directions
> of the source-native teacher-student answer-cue endpoint residual produce locally
> useful answer updates beyond answer-only, random, bottom-spectrum, and shuffled-pairing
> controls?

The corrected primary scope is `endpoint_all_states`. The secondary localization scope
is `endpoint_layer11`, which maps to hidden-state tuple index 12. The original completed
artifacts are preserved; the corrected experiment writes to separate output, report,
and log trees.

A mandatory four-example parity gate runs before calibration. It verifies matching
colon token IDs, `[B,13,768]` finite tensors, detached teacher states, native loss error
at most `1e-7`, parameter-gradient relative L2 error at most `1e-6`, and gradient cosine
at least `0.999999`. A failed parity check blocks the 5,000-example calibration.

The remaining contract is frozen at 5,000 calibration examples, 256 update examples,
256 paired validation examples, rank 77, sampling seed 11, random-basis seed 20260803,
64 paired update batches, equal auxiliary-gradient norms, equal total-update norms, and
10,000 paired bootstrap samples. Only a primary all-state gate pass can authorize a
separately preregistered training experiment.

Implementation:

- `configs/official_codi_gpt2.yaml` under `endpoint_tsvc_corrected`
- `src/mech/endpoint_tsvc_corrected.py`
- `scripts/collect_official_codi_endpoint_tsvc_corrected.py`
- `scripts/run_official_codi_endpoint_tsvc_corrected_utility.py`
- `scripts/analyze_official_codi_endpoint_tsvc_corrected.py`
- `notebooks/kaggle_official_codi_endpoint_tsvc_corrected.ipynb`
- `docs/OFFICIAL_CODI_ENDPOINT_TSVC_CORRECTED.md`

Status:

> Implemented. Local syntax validation is complete. Kaggle parity smoke, calibration,
> utility execution, and the combined decision remain pending.

## 30. Rank-matched endpoint retention experiment

The three endpoint selectors rank residual directions differently: by residual Gram
energy, by split-stable alignment with the gold-answer loss gradient
(answer-conditioned), and by induced trainable-parameter-gradient alignment
(parameter-aware). The retention experiment asked whether each rule's selected
directions are sufficient for accuracy, and whether they beat the directions the
same rule discards.

It filters the **teacher auxiliary residual during fine-tuning**. It does not reduce
the student's 768-dimensional inference state.

Completed on Kaggle as `jonraza15/official-codi-endpoint-rank-matched-experiment`:
24 runs, three seeds, rank three at states 11 and 12, one fresh training partition,
all 109 exported checksums verified.

| Selector | Selected accuracy | Selected − full | Selected − complement | Selected − answer-only |
| --- | ---: | ---: | ---: | ---: |
| Energy | 43.341% | −0.076 pp | −0.051 pp | −0.025 pp |
| Answer-conditioned | 43.290% | −0.126 pp | −0.177 pp | −0.076 pp |
| Parameter-aware | 43.417% | 0.000 pp | +0.025 pp | +0.051 pp |

Every interval includes zero. Two separable conclusions:

- **Auxiliary-target compression: yes.** Six directions preserve the full residual
  target's accuracy within the registered one-point non-inferiority margin.
- **Accuracy-critical directions: no.** No selection beat its own discarded
  complement or plain answer-only training.

The decisive control is `full target − answer-only = +0.051 pp`, 95% interval about
[−0.303, +0.379]. Even the complete two-block residual target was not shown to add
accuracy over ordinary answer training.

Throughput was statistically flat at about 34 examples/second across arms, as the
contract predicted. Top-k changed only the training target, never inference compute.

## 31. Interpretation correction: marginal training utility is not causal ablation

The retention result initially read as "six directions are responsible for 43%
accuracy, and so is their complement", which is incoherent. The correction is
recorded here because it is a reasoning error the project must not repeat.

The 43% was already present in the frozen checkpoint before either arm trained.
Every arm kept the full pretrained weights, all 12 blocks, all 768 dimensions at
inference, and the ordinary gold-answer loss. Only the auxiliary residual term was
filtered, and that term had no demonstrated marginal utility, so removing most of it
changed almost nothing.

Two further reasons selected and complement behaved alike:

1. Orthogonality in the 768-dimensional residual space does not imply independent
   parameter updates. With gradients `g_sel = Jᵀ P r` and `g_comp = Jᵀ (I − P) r`,
   the model Jacobian can map orthogonal activation directions onto overlapping
   LoRA updates.
2. Gradient norms were matched, so a naturally weak six-direction signal was
   inflated to full strength. That tests directional quality at equal update
   magnitude, not how much information the directions naturally carry.

No projection bug was found: the selected loss used `P r`, the complement used
`r − P r`, synthetic reconstruction tests passed, and arms produced different
predictions.

Stated plainly:

> The experiment was a marginal auxiliary-training comparison and was briefly
> interpreted as a causal hidden-representation ablation. It answers "can six
> residual directions replace the full residual target without losing accuracy?"
> It does not answer "are these directions responsible for the model's accuracy?"

Corrective principle:

> To test whether directions contribute to accuracy, do not retrain each arm. Start
> from the identical frozen checkpoint and intervene during inference.

## 32. Frozen-checkpoint answer-colon ablation and 232-arm accuracy localization

Following §31, a frozen-checkpoint inference intervention was implemented at the
forced answer cue. No parameter is updated; the only difference between arms is a
temporary hidden-state edit at the colon. An early smoke run failed its cue-reach
assertion at 0% coverage and was fixed by forcing the teacher-forced cue and
tracking which questions actually reach it.

The 232-arm localization run completed as
`jonraza15/codi-answer-colon-accuracy-localization`: 948 files SHA-256 verified,
1,319 paired questions per arm in one order, 100% endpoint coverage, and the saved
report reproduced from raw JSONL.

| Arm | Accuracy | Loss | 95% CI | Matched-random p |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 43.290% | — | — | — |
| Energy joint | 43.063% | 0.227 pp | −0.682 to 1.137 | negative control passes |
| Answer-conditioned joint | 41.622% | 1.668 pp | 0.455 to 2.881 | 0.139 |
| Parameter-aware joint | 40.637% | 2.654 pp | 1.365 to 3.942 | 0.0495 raw, 0.099 Holm |

Both selected subspaces genuinely harm accuracy (McNemar Holm `p = 0.00517` and
`p = 0.0000388`). Neither passed the stronger activation-energy-matched random gate:
13 of 100 and 4 of 100 controls were at least as damaging.

Two findings carried forward:

- **Localization to state 12.** Parameter-aware state 12 lost 1.516 points
  (Holm `p = 0.0066`); state 11 lost 0.834.
- **Interaction, not individual necessity.** The joint effect of 2.654 points
  greatly exceeds the 0.379-point sum of its six single-direction losses. Removing
  state-12 PC10 alone cost 0.152 points, yet retaining it while removing the other
  five rescued 0.986 points.

Recorded caveat: calibration matching was numerically near-exact (relative energy
error about `3.3e-16`) but did not transport to GSM8K. Random evaluation RMS
exceeded selected RMS by about 14.2% and 9.8% (answer-conditioned, states 11/12)
and 3.1% and 18.9% (parameter-aware). The null was therefore conservative.

## 33. Completed parameter-aware state-12 confirmation

One preregistered primary hypothesis, calibrated on 2,048 disjoint GSM8K **train**
questions, 500 selected-orthogonal energy-matched controls, 502 paired full-test
arms, no selector multiplicity correction, and an added guard withholding the result
if median random/selected evaluation RMS differed by more than 10%.

Completed as `jonraza15/confirm-parameter-aware-state-12-at-codis`.

> Status: **`not_confirmed`**. `parameter_aware_state12_confirmed = false`.

Five of six conditions passed:

| Condition | Value | Outcome |
| --- | --- | --- |
| Positive in both deterministic halves | 1.5152 / 1.5175 pp | pass |
| Bootstrap 95% lower bound above zero | CI [0.531, 2.502] pp | pass |
| One-sided exact McNemar `p ≤ 0.05` | 0.00227 | pass |
| Empirical matched-random `p ≤ 0.05` | **0.1557** | **fail** |
| Calibration matching | rel. error 3.4e-16, overlap 1e-32 | pass |
| Evaluation RMS transport within 10% | ratio 1.0497 | pass |

Primary arm: 43.290% → 41.774%, a 1.5163-point loss, 33 correct-to-wrong and 13
wrong-to-correct, 100% cue coverage, state 11 untouched.

Matched-random null over 500 replicates: mean 0.576 pp, median 0.379 pp, 95th
percentile 2.047 pp, maximum 2.502 pp. **77 of 500 controls were at least as
damaging**, placing the selection at the 84.6th percentile.

Two points of interpretation:

1. **The transport confounder was eliminated and the result still failed.** The 10%
   RMS gate was added specifically because the discovery null was conservative. Here
   the ratio is 1.0497, comfortably inside the band. The failure cannot be blamed on
   an unmatched null.
2. **The 1.5163-point effect is not an independent replication.** It equals the
   discovery value because it is the same deterministic computation: same frozen
   checkpoint, same PCs 9/10/32, same forced cue, same 1,319 questions, greedy
   decoding. The confirmation's novelty is entirely in the null.

Bounded conclusion:

> The parameter-aware state-12 rank-three subspace is causally involved in CODI's
> answer prediction, but it is not distinguishable from energy-matched random
> subspaces at the same state. About one in six random rank-three subspaces does as
> much or more damage.

## 34. Diagnosis of what the state-12 design could detect

Before proposing another selector, a source audit asked what the confirmation was
capable of measuring. Three properties bound it independently of the hypothesis.

**The causal channel is nearly absent.** `state_module_map` records state 12 as
`transformer.ln_f output after transformer.h[11]`. GPT-2 builds every block's
key/value inside the block and `ln_f` runs after all twelve, so a state-12 edit
never enters the cache. The diagnostics confirm one intervened forward pass per
batch (`calls_by_state {12: 42}` at `eval_batch_size 32` over 1,319 questions) on
`hidden[:, -1, :]` only. The whole pathway is

```text
Δ logits = − W_U · U Uᵀ (h − μ)      at exactly one token
```

with no propagation. Arbitrary control of the state-12 vector would drive accuracy
to roughly zero, so about 43 points of headroom exist; the rank-three
mean-preserving removal realised 1.52, about 3.5% of it. State 11 does reach the
cache, which matches the observed 0.834 / 1.516 / 2.654-point pattern.

**The outcome discarded most of the measurement.** Binary exact match on 1,319
questions expresses the effect as ~20 flipped answers against a null spread of ~±9,
and the empirical gate required beating the top 25 of 500 controls, i.e. 2.05 points.

**The selection criterion did not match the test statistic.** Every selector used a
first-order gradient score and was then tested with a finite rank-three projection.

Two smaller defects: the mean-preserving edit `h − U Uᵀ(h − μ)` removes only
variance along `U` and is blind to the constant component; and every arm asked
necessity while "responsible for the majority of accuracy" is a sufficiency claim.

One quantity is worth recording because it is not nothing: the selected subspace
removed 4.97% **less** activation energy than the median control yet caused 2.6× the
mean damage (1.52 pp vs 0.58 pp). A real but weak directional effect exists; the
design simply required it to beat the extreme tail of a 500-draw null.

## 35. The six-selector pattern

Six independent selection criteria have now been tested against matched controls on
paper-accuracy checkpoints, and all six failed:

| Selector | Comparison it lost | Section |
| --- | --- | --- |
| R-KV token selection | uniform selection | §11 |
| Boundary-aware R-KV | structured controls | §12 |
| Learned rank-four KV spectral | energy-matched random | §13 |
| Pooled key/value KV targets | answer-only and shuffled | §22 |
| Sparse answer-aligned gradient mask | full, random, complement, answer-only | §24 |
| Parameter-aware state-12 endpoint | energy-matched random | §33 |

The consistent pattern is that structure which is stable, predictable, or even
causally involved has repeatedly failed to be *specific*: matched controls do about
as well. This is itself a substantive result and is consistent with the instructor's
original skepticism in §5.

Added to the decisions in §17:

- Do not propose a seventh heuristic selector scored by a first-order criterion and
  tested by a finite projection without first showing that the design can detect a
  known-present effect.
- Do not read a joint causal effect as evidence that its individual directions are
  necessary when the joint effect greatly exceeds the sum of the singles.
- Do not interpret a marginal auxiliary-training comparison as a causal ablation
  (§31).
- Report whether a matched control's energy target is attainable at all; an
  unattainable target makes the null conservative rather than matched.

## 36. Answer-colon margin geometry and effective dimensionality

The next experiment does not add a selector. It removes the five diagnosed defects
and asks whether the earlier negatives were underpowered or genuine.

The enabling observation is that GPT-2's `lm_head` is bias-free and consumes the
`ln_f` output, so a state-12 edit is exactly

```text
z' = W h' = z − (W U)(Uᵀ (h − centre))
```

Caching one colon state per question therefore turns every state-12 arm into a
matrix product rather than a full greedy decode, which is what makes continuous
outcomes, a full rank sweep, and hundreds of matched controls affordable. A parity
gate checks the analytic first token against the released decoder before any sweep
is allowed to run.

**States are captured from the generation path itself.** The first implementation
cached colon states with the released *training* encoder and compared them against
generation; the parity gate correctly blocked the run at 89.06% first-token
agreement. The two paths differ in at least three ways: the generator normalises the
question while the row formatter does not (336 of 1,319 test questions differ), the
answer cue is tokenised with a leading space in one path only, and left padding
shifts GPT-2's absolute position ids for every row in a chunk when the longest
sequence changes. Rather than patch each difference and remain one undiscovered
divergence away from silently invalid results,
`OfficialCODIEndpointStateCollector` observes the answer-cue forward pass during
real generation, so the cached state *is* the state the decoder consumed and parity
reduces to the `lm_head` claim alone.

A consequence worth recording: under `max_new_tokens=1` with the forced cue the
answer never enters the model, so collection needs no reasoning trace, no released
row formatting, and no answer-eligibility filter. That also removes an earlier
complication — GSM8K test rows 489 (`-10`) and 1113 (`-3`) are rejected by
`official_codi_answer_is_eligible`, which is a *training* filter; dropping them
would have broken pairing with every completed 1,319-question experiment.

Corrections, one per defect:

| Defect | Correction |
| --- | --- |
| Outcome too coarse | Primary outcome is per-example gold-answer NLL; margin and top-1 reported alongside |
| Selector ≠ test statistic | Primary subspace is the closed-form maximiser of the measured objective: top-`k` eigenvectors of `sym(E[c gᵀ])` |
| Wrong basis | Adds `readout` (numeric-token unembedding) and `answer_nll` families |
| Mean-preserving edit only | `mean`, `zero` and `resample` semantics separated |
| Necessity only | Retention arms sweep rank 1 → 512 for sufficiency |
| No propagation | State-11 and all-position generation arms |

Two preregistered gates. **Primary 1** fixes rank three in advance, because that is
the rank the failed confirmation tested, and asks whether the closed-form margin
subspace beats energy-matched selected-orthogonal random subspaces on held-out
gold-answer NLL. **Primary 2** reports the smallest rank whose retained subspace
preserves 90% of baseline first-token accuracy, per family, with the random curve
alongside. Primary 2 never gates Primary 1.

If an explicitly optimal subspace still fails Primary 1, the negative can no longer
be attributed to a weak heuristic or to a coarse outcome. That is the point of
running it.

Calibration is 2,048 GSM8K **train** questions at seed 89 with proven zero
normalized-question overlap with the 1,319-question test set. No test label or test
activation enters any fit.

Implementation:

- `docs/OFFICIAL_CODI_ENDPOINT_MARGIN_GEOMETRY.md`
- `configs/official_codi_gpt2.yaml` under `endpoint_margin_geometry`
- `src/mech/endpoint_margin_geometry.py`
- `scripts/collect_official_codi_endpoint_margin_states.py`
- `scripts/run_official_codi_endpoint_margin_sweep.py`
- `scripts/run_official_codi_endpoint_margin_generation.py`
- `src/eval/official_codi_endpoint_margin_geometry_analysis.py`
- `scripts/analyze_official_codi_endpoint_margin_geometry.py`
- `notebooks/kaggle_official_codi_endpoint_margin_geometry.ipynb`
- `tests/test_endpoint_margin_geometry.py`

`src/models/official_codi.py` gained one additive change: the generator honours an
`applies_to_all_positions` attribute on an endpoint intervention, defaulting to
absent/`False`, so completed experiments are unchanged.

Status:

> Implemented and locally validated: 273 tests pass, 1 skipped. Kaggle execution of
> the parity gate, collection, sweep, generation arms, and the two gates remains.

No training study is authorized by this experiment, and no inference speed claim is
made: a directional projection does not narrow GPT-2's width or skip a block.


## 37. Completed margin-geometry run and the accuracy-bearing PC band

The margin-geometry experiment executed on Kaggle
(`jonraza15/codi-answer-colon-margin-geometry`, 6,912 analytic arms, 14 generation
arms). The parity gate returned **1.0 on all 1,319 questions**, confirming that
capturing colon states from the generation path makes the closed-form state-12
evaluator exact.

### Primary 1 passed, and is a positive control rather than a discovery

Removing the closed-form rank-three margin subspace raised held-out gold-answer NLL
by +21.215 (95% CI [+19.764, +22.728]), beating all 200 energy-matched controls
(empirical `p = 0.00498`, random mean +9.65). Matching was clean: maximum relative
energy error 9.9e-4, maximum selected overlap 6.1e-16.

This is close to tautological — the subspace is fit with gold labels to maximise the
quantity then measured — and its value is as a **positive control**. It establishes
that the design can detect a real effect, so the six previous negatives were not the
product of a test too weak to find anything.

### The substantive result: variance rank and answer contribution are near-orthogonal

Retaining only principal components of the *student colon state's own* covariance
(fit on 2,048 GSM8K-train questions, applied to held-out GSM8K test), scored on
first-token accuracy against a 0.4208 baseline:

| subspace | dims | % of variance | retain → frac. | remove → Δ |
| --- | ---: | ---: | ---: | ---: |
| PC 0 | 1 | 66.25% | 0.063 | 0.15 pp |
| PC 0–3 | 4 | 82.31% | 0.067 | 1.74 pp |
| PC 4–15 | 12 | 7.49% | **0.506** | 13.57 pp |
| PC 4–31 | 28 | 11.31% | **0.859** | **32.22 pp** |
| PC 32–767 | 736 | 6.38% | 0.222 | 3.11 pp |

Twelve of 768 dimensions carry the majority of the accuracy; 28 carry 86% and their
removal collapses accuracy from 42.1% to 9.9%. The leading component holds two thirds
of all variance and 6% of the accuracy.

This plausibly explains the six-selector pattern of §35. Every prior selector searched
the teacher-minus-student **residual** basis or a gradient-alignment criterion, and any
variance-ranked method lands on PC 0–3, which do almost nothing for the answer. For
scale, the `answer_conditioned` and `parameter_aware` rank-three subspaces cost 1.7 and
2.4 points; this band costs 32.

Robustness: filling the complement from a different question rather than the
calibration mean still retains 0.728 of baseline; PCs fit on disjoint calibration
halves retain 0.834 and 0.852 with mean principal-angle cosine 0.979 and 0.968.

### Necessity and sufficiency dissociate

The margin subspace is devastating to remove (34.95 points) yet saturates at 0.41 of
baseline when retained at any rank. Energy PCs are the reverse. "Most damaging to
delete" and "carries the computation" are different objects, which is why both arm
types exist.

### Two defects found in this run

1. **The forced-cue baseline no longer reproduces, and precision is NOT the cause.**
   The completed run's generation arms defaulted to `--precision auto`, and the
   baseline came out at 40.41% against a historical 43.29%. That was initially
   attributed to `auto` resolving through `torch.cuda.is_bf16_supported()` to
   emulated bfloat16 on T4-class hardware. **That diagnosis was wrong.** Re-running
   with `--precision float32` explicitly resolved gives 40.56% - two answers away
   from the `auto` value. Every configuration input is identical between the two
   runs (checkpoint SHA, answer cue and its token ids, batch size, example count,
   max_new_tokens), so the remaining variable is the execution environment; the
   Kaggle image demonstrably changed, since it also broke peft/torchao. The
   reproduction gate cannot detect this because it reads a summary computed on the
   older image. The next run therefore re-decodes the native full-GSM8K gate on the
   current environment and references that fresh value. Note that 40.56% falls just
   below the preregistered 0.437 +/- 0.03 band, so the fresh gate may itself fail -
   which would be the finding. Precision is still pinned to float32 for
   reproducibility, but it is not the explanation.

   Superseded text kept for the record: the original entry read as follows.
   **Generation arms used the wrong precision.** Collection pinned float32 but the
   generation runner defaulted to `auto`, which on T4-class GPUs resolves through
   `torch.cuda.is_bf16_supported()` to emulated bfloat16 and moved the forced-cue
   baseline from 43.29% to 40.41%. Every configuration was otherwise identical. The
   analytic tier is unaffected. Precision is now pinned in the config, the runner
   default and the notebook, and the baseline arm asserts its own accuracy against
   the reproduction gate.
2. **The reference selectors reversed their earlier verdict, and this is not yet
   settled.** `parameter_aware` and `answer_conditioned` both beat their matched-random
   nulls here (`p = 0.00498` on first-token accuracy), against the `not_confirmed` of
   §33. But this run's null is 26 times weaker than the confirmation's (mean +0.022 pp
   versus +0.576 pp; maximum +0.758 versus +2.502) at comparable removed energy. Two
   explanations remain live: §33 fit its centering mean and matching covariance with
   the training encoder, whose colon states are now known to differ from the
   generation states; or this run's sampler is weak at low energy targets. **Do not
   cite the reversal until that is resolved.**

## 38. Exact-match confirmation of the PC band

The §37 band result is first-token accuracy. The confirmation re-tests it with full
greedy decoding and numeric exact match at pinned float32, with three gates frozen in
advance: sufficiency (retain PC 4–31 ≥ 0.70 of baseline), dissociation (retain PC 0–3
≤ 0.20, with a positive paired advantage for the primary band) and necessity (remove
PC 4–31 ≥ 20 points, positive bootstrap lower bound, exact McNemar `p ≤ 0.05`), plus a
baseline-drift guard.

Twelve arms: baseline, five retention bands, two removals, four descriptive random
rank-28 retention controls. Band targets are appended after every existing registry
target so the completed margin-geometry arms remain bit-identical.

Implementation is listed in `docs/OFFICIAL_CODI_ENDPOINT_BAND_CONFIRMATION.md`.

Status:

> Implemented and locally validated; the production band path reproduces the
> analytic numbers exactly. A first Kaggle attempt stopped at the baseline-drift
> guard (0.4056 versus the historical 0.4359), which is the guard working as
> intended. The notebook now re-establishes the reproduction gate on the current
> image before any arm runs, and every arm references that fresh value. Execution
> remains.

No training study is authorized and no inference-speed claim is made.


## 39. The execution environment stopped reproducing the checkpoint

The band-confirmation run re-decoded the native full-GSM8K reproduction gate on the
current Kaggle image rather than trusting the attached summary. It failed:

| quantity | recorded (2026-08-03) | current image |
| --- | ---: | ---: |
| native GSM8K accuracy | 0.43669 | **0.37225** (491 / 1,319) |
| forced-cue baseline | 0.43290 | 0.40561 |
| accuracy gate | passed | **failed** |

The eval manifest beside the original summary records the environment that
reproduced the published number:

```text
transformers 4.52.4   peft 0.15.2   datasets 3.6.0
huggingface_hub 0.32.4   torch 2.10.0+cu128
```

Torch is unchanged on the current image; transformers and peft are much newer, which
is also what broke peft/torchao. `src/models/official_codi.py` documents that its
cache handling is written against Transformers 4.52 legacy-tuple semantics, and the
CODI latent loop threads `past_key_values` through six hand-rolled forward passes, so
a change there degrades the model silently instead of raising.

Corrective principle:

> Pin transformers, peft, datasets and huggingface_hub when reproducing any
> official-checkpoint result, and re-decode the reproduction gate in the environment
> actually in use. A stored gate summary certifies the image it was computed on, not
> the one currently running.

### Consequence for the completed margin-geometry run

Section 37's results were produced on this non-reproducing environment. They remain
internally consistent — states captured from that image's own generation, parity 1.0
against its own decoder — but the model instance scores 0.3723 natively rather than
0.4367, so **its absolute numbers are not comparable to any earlier experiment**.

Partially resolved by §40: the PC-band bases fitted on that image's colon states were
applied on the pinned, reproducing environment and behaved as predicted, so the band
*geometry* transfers across the environment change. Only the §37 absolute figures
remain tied to the degraded instance. This also supplies a third candidate explanation for the
§37 reference-selector reversal, alongside the two already recorded.

The confirmation notebook now installs the pinned versions before anything runs,
asserts them in a fresh subprocess, and only then re-decodes the gate.


## 40. Confirmed: a 28-dimensional band carries CODI's answer accuracy

The exact-match confirmation completed on the pinned, reproducing environment
(`jonraza15/exact-match-confirmation-of-codis-pc-band`).

Environment and gate, both re-established in-run:

```text
transformers 4.52.4   peft 0.15.2   datasets 3.6.0
huggingface_hub 0.32.4   torch 2.10.0+cu128
native GSM8K 0.435936   accuracy gate: passed
forced-cue baseline 0.433662 (572 / 1,319), drift 0.0023
```

The pins restored the checkpoint from 0.3723 to 0.4359, confirming §39.

### Result: `band_confirmed`

All three preregistered gates passed on numeric exact match.

| Gate | Requirement | Observed |
| --- | --- | ---: |
| Sufficiency | retain PC 4–31 ≥ 0.70 of baseline | **0.878** |
| Dissociation | retain PC 0–3 ≤ 0.20; primary − control lower bound > 0 | **0.061**; +35.41 pp, CI [+32.75, +38.13] |
| Necessity | remove PC 4–31 ≥ 20 pts, lower bound > 0, McNemar ≤ 0.05 | **30.48 pp**, CI [+27.90, +33.13], p = 5.7e-101 |

Full arm set, against a 0.4337 baseline:

| arm | dims | % variance | accuracy | retained |
| --- | ---: | ---: | ---: | ---: |
| retain PC 0–3 | 4 | 82.31 | 0.0265 | 0.061 |
| retain PC 4–15 | 12 | 7.49 | 0.2191 | 0.505 |
| retain PC 4–31 | 28 | 11.31 | 0.3806 | **0.878** |
| retain PC 0–31 | 32 | 93.62 | 0.4094 | 0.944 |
| retain PC 32–767 | 736 | 6.38 | 0.1130 | 0.260 |
| remove PC 4–31 | 28 | 11.31 | 0.1289 | 0.297 |
| remove PC 0–3 | 4 | 82.31 | 0.4185 | 0.965 |
| random rank-28 retention x4 | 28 | matched | 0.0281–0.0379 | 0.065–0.087 |

### The analytic tier predicted exact match closely

| arm | analytic (first token) | exact match |
| --- | ---: | ---: |
| retain PC 0–3 | 0.067 | 0.061 |
| retain PC 4–15 | 0.506 | 0.505 |
| retain PC 4–31 | 0.859 | 0.878 |
| retain PC 0–31 | 0.926 | 0.944 |
| retain PC 32–767 | 0.222 | 0.260 |
| remove PC 4–31 | 32.22 pp | 30.48 pp |
| remove PC 0–3 | 1.74 pp | 1.52 pp |

Every arm agrees within about two points, which validates the closed-form state-12
evaluator as a cheap and faithful proxy: it made 6,912 arms affordable and its
predictions held under real greedy decoding.

### Bounded conclusion

> At the frozen official CODI GPT-2 checkpoint's forced answer cue, 28 of the 768
> principal components of the student colon state — carrying 11.3% of its variance —
> are sufficient to preserve 87.8% of numeric exact-match accuracy and necessary in
> the sense that removing them costs 30.5 points. Twelve components preserve the
> majority. The leading four components hold 82.3% of the variance and 6.1% of the
> accuracy, and removing them costs 1.5 points.

Verification: 12 arms, one checkpoint, identical question order, 100% cue coverage,
all float32, 54 of 54 SHA-256 checksums intact, and every reported figure recomputed
from the raw prediction files.

### Why this matters for §35

Variance rank and answer contribution are close to unrelated at this endpoint. Every
one of the six selectors in §35 searched the teacher-minus-student residual basis or a
gradient-alignment criterion; a variance-ranked method lands on PC 0–3, which are
nearly irrelevant. For scale, the `answer_conditioned` and `parameter_aware`
rank-three subspaces cost 1.7 and 2.4 points, while this band costs 30.5.

This is the project's first positive, preregistered, exact-match result.

### Remaining limits

- The band bases were fitted on colon states cached on the §39 non-reproducing image.
  They transfer, but a clean re-derivation on pinned-environment states would remove
  the last dependency on that run.
- Retention replaces the complement with the calibration mean, an off-manifold
  intervention. Under the stricter donor control the analytic tier retained 0.728
  rather than 0.859; that control has not been repeated on exact match.
- The random rank-28 arms are descriptive (four replicates). The specificity null
  rests on the analytic tier's 200 energy-matched replicates.
- Bounded to official CODI GPT-2, state 12, the forced answer cue, linear subspaces,
  and GSM8K. No distillation target is authorized and no inference-speed claim is
  made: a projection hook adds work and does not narrow the model.

## 41. Exploratory: the correctness split is nearly orthogonal to the accuracy band

§40 established which directions *determine* the answer. A natural follow-up asks a
different question of the same colon states: the covariance was built class-blind, so
it mixes questions the model got right with ones it got wrong. What happens if the 768
dimensions are split by correctness instead?

Everything in this section is **exploratory** — computed on cached states, with no
preregistration, and reported here so the preregistered version in §42 can be read as a
confirmation rather than as discovery. Figures are first-token accuracy at the forced
cue unless stated.

### The class geometry

Writing `d = mean(correct) − mean(incorrect)` over 2,048 calibration states:

| quantity | value |
|---|---:|
| `‖d‖` | 26.22 |
| between-class variance | 152.26 |
| total variance | 3,828 |
| **between-class share** | **3.98%** |
| share of `d` inside PCs 0–3 | **97.13%** (PC1 alone 57.12%) |
| share of `d` inside PCs 4–31 | ~2% |

96.02% of the variation at the answer cue is *within* class. Right and wrong answers
are not two separated clouds; they are one cloud with a slight offset.

Against a 200-replicate random-split null with the same class sizes: median leading-band
share 70.56%, **0/200 replicates reach 97.13%**, and `‖d‖` is **11.7×** the random
median. So the direction is real and it is genuinely concentrated — but concentrated in
PCs 0–3, which §40 showed carry 82.3% of the variance and 6.1% of the accuracy.

**The correctness signal lives almost entirely in the directions that cannot change an
answer.** PC1 shifts all 50,257 logits by roughly +27.1 with a spread of 0.46; a
near-uniform lift cannot move an argmax.

### Three uses of the resulting subspace, tested

**Detect.** Held-out AUC for predicting correctness from the state:

| detector | AUC |
|---|---:|
| projection on `d̂` | 0.700 |
| distance from a correct-only subspace, k = 4 / 28 / 64 | 0.237 / 0.293 / 0.306 |
| **the model's own margin** (top logit − runner-up) | **0.874** |

The projection carries real signal, and the model's own confidence carries more of it,
for free. The reconstruction-error rows are *inverted* — being further from the
"correct" subspace predicts being right. Flipped they reach 0.763, but that sign means
they are not measuring membership of a correct region; they should not be reported as a
detector without an account of what they are actually tracking.

**Steer.** A historical constant shift along the class-mean direction, evaluated on
the 1,319-question test set:

| α | 0.25 | 0.5 | 1 | 2 | 4 |
|---|---:|---:|---:|---:|---:|
| change (points) | +0.38 | +0.30 | −0.68 | −3.34 | −18.65 |

The best case is five questions out of 1,319. **Scale correction (2026-08-27):** the
exploratory export did not preserve the steering vector or normalization metadata. The
earlier text labelled this vector `d̂`, but the later preregistered implementation uses
explicitly unit-normalized vectors and does not reproduce the old alpha curve. The
alpha values in this table therefore cannot be compared numerically with §42/§43 and
must be treated only as a qualitative exploratory result. The raw `d` had norm 26.22,
so confusing `d` with `d̂` would change the physical intervention size by that factor.

**Project.** Retention using a subspace built only from correct examples:

| k | 4 | 12 | 28 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|---:|---:|
| fraction of baseline retained | 0.079 | 0.382 | 0.890 | 0.924 | 0.966 | 0.991 |

Indistinguishable from the class-blind band. Principal-angle cosines between the two
bases: k = 4 mean 0.9826 (min 0.9328); k = 28 mean 0.9921 (min 0.9066); k = 64 mean
0.9855 (min 0.7283). **They are nearly the same subspace**, which follows directly from
96% of the variance being within-class.

### The distinction this establishes

> A direction that **predicts** correctness is not a direction that **produces**
> correctness.

`d̂` reports that the model is in a confident regime. Fixing a wrong answer requires
knowing *which* answer is right, and that lives in the band, not in a class-mean
difference. Predictive and causal structure come apart here, and land in nearly
orthogonal parts of the space.

### What this does not settle

- A single global class-mean direction is the bluntest possible steering vector. It says
  nothing about a per-example or learned steering map.
- Steering was never tried *inside* the band. Steering in PCs 0–3 is provably wasted, so
  the informative experiment has not yet been run.
- All figures are first-token accuracy on cached states. None has been confirmed by
  decoding.
- Band boundaries (4, 32) still come from §37's test-set curves.

§42 addresses test-set tuning, in-band steering, and exact-match decoding. Its steer
arm remains a **single constant vector**, so it does not test a question-conditioned or
learned correction map.

## 42. Preregistered three-track correctness experiment

Turns §41 into a design that can be run and read without an asterisk.

### Split discipline

The 2,048-question calibration pool is partitioned **fit (1,024) / select (1,024)**, and
GSM8K test (1,319) is read once per arm. Every direction, probe and steering vector is
estimated on fit; every hyperparameter — ridge strength, Fisher shrinkage, steering step
α, rank — is chosen on select. **Nothing is chosen on test.** This also removes the
standing §37/§40 caveat for every quantity this experiment reports.

### Preregistered gates

| track | primary arm | passes if |
|---|---|---|
| detect | `fisher_plus_margin` | ΔAUC over margin-only ≥ 0.01 with a positive paired-bootstrap lower bound |
| steer | `margin_band` | gain ≥ 1.0 point, positive lower bound, **and** above the best matched random direction drawn in the same band |
| project | `correct_only` at rank 28 | advantage over class-blind ≥ 1.0 point with a positive lower bound |

Each gate is framed against the thing that would otherwise explain the result — the
model's own margin, a random direction in the same band, and the class-blind subspace —
rather than against chance.

**The steer gate is expected to fail.** Stating that in advance is what makes either
outcome informative: a failure would show that the fitted **constant offset** is not an
accuracy-improving intervention. It cannot establish that the band is unusable by a
question-conditioned correction map.

### What is new relative to §41

- **`margin_band`**: the average margin-widening direction `E[w_gold − w_runner-up]`
  confined to PCs 4–31. This is the steering vector §41 never tried — the only one with
  somewhere to act. Its exact-gradient property is that with the runner-up fixed the
  margin is linear in the state, so this is the derivative, not an approximation.
- **Fisher direction**: `C_within⁻¹ d`, which discounts high-variance nuisance
  directions and so is not forced into PCs 0–3 the way the raw mean difference is. At
  768 dimensions against 1,024 examples the within-class covariance is near singular, so
  the shrinkage is *selected on the select split* rather than fixed.
- **Generation tier**: the steer track is confirmed on full GSM8K by real greedy decoding
  and numeric exact match, using `OfficialCODIEndpointSteerIntervention` — an additive
  edit at `ln_f`, deliberately a separate class from the frozen §40 projection hook.
  α is taken from the analytic export and never re-tuned at this tier.

### Implementation notes

- Reuses §37's colon-state cache, so every direction lives in the space §40 measured.
- Steering is a constant translation and the readout is linear, so
  `(h + αv)Wᵀ = hWᵀ + α(Wv)`. That turns ~150 [1319×768]×[768×50257] float64 products
  into two, and is exact. Retention uses the matching low-rank form
  `μWᵀ + ((h−μ)U)(UᵀWᵀ)`. Both are tested against the dense computation for bit-identical
  outcomes. Full-scale synthetic run: 26 s sweep, 14 s analysis.
- `roc_auc` uses midranks. A plain double `argsort` breaks ties by position and scores a
  fully tied probe at whatever the question order dictates rather than 0.5; the
  bootstrap resamples with replacement, so ties are the normal case there.
- Files: `src/mech/endpoint_correctness_geometry.py`,
  `src/eval/official_codi_correctness_tracks_analysis.py`,
  `scripts/run_official_codi_correctness_tracks.py`,
  `scripts/analyze_official_codi_correctness_tracks.py`,
  `scripts/run_official_codi_correctness_steer_generation.py`,
  `configs/official_codi_gpt2.yaml` (`endpoint_correctness_tracks`),
  `notebooks/kaggle_official_codi_correctness_tracks.ipynb`,
  `tests/test_endpoint_correctness_geometry.py`,
  `tests/test_correctness_tracks_integration.py`.

### Scope

Bounded exactly as §40: official CODI GPT-2, state 12, forced answer cue, linear
subspaces, GSM8K, frozen weights. No distillation target and no inference-speed claim.

## 43. Completed three-track correctness run

Kaggle export `codi-that-predicts-the-right-answer`, 376 files. Both tiers ran.
Every number below is from the preregistered §42 gates, applied once.

### The environment reproduces again

Forced-cue baseline exact match **0.43366** against a freshly re-decoded gate of
**0.43594** — drift 0.0023, inside the 0.015 allowance, 100% answer-cue coverage,
float32 pinned. §39's non-reproducing image is resolved: the transformers/peft pins
are what restore it, as §37 concluded.

### Confirmatory geometry

Fitted on the 1,024-question fit split alone, and it reproduces §40 exactly:

| band | variance share |
|---|---:|
| PC 0–3 | 82.18% |
| PC 4–31 | 11.54% |
| PC 32–767 | 6.28% |

The §41 exploratory class geometry replicates with slightly softer effect sizes, as
expected when the fitting pool halves from 2,048 to 1,024:

| quantity | §41 (exploratory) | §43 (preregistered) |
|---|---:|---:|
| between-class variance share | 3.98% | **3.46%** |
| mean difference inside PC 0–3 | 97.13% | **96.52%** |
| random-split null exceedances | 0/200 | **2/200** |
| ‖d‖ vs null median | 11.7× | **7.65×** |

The Fisher direction does exactly what it was introduced to do: **0.93%** of it lies
in PC 0–3 and **30.4%** in the accuracy band, against the raw mean difference's 96.5%
in PC 0–3. Whitening moves the correctness direction out of the lift band.

### Track 1 — detect: PASSED, at the edge

| probe | test AUC |
|---|---:|
| **fisher_plus_margin** (primary) | **0.8859** |
| margin only (baseline to beat) | 0.8736 |
| accuracy_band_plus_margin | 0.8744 |
| full_state_plus_margin | 0.8673 |
| fisher alone | 0.8668 |
| full_state | 0.8641 |
| lift_band | 0.7622 |
| accuracy_band | 0.7461 |
| mean_difference | 0.7086 |

ΔAUC = **+0.0123** (threshold 0.01) with CI **[0.0000325, 0.0249]**.

Both gate conditions hold, so this passes as preregistered — but the lower bound is
3×10⁻⁵. This is the weakest possible pass and should be reported as "the state adds a
small amount over the margin, right at the edge of detectability", never as a clean
positive. Two further cautions: `accuracy_band_plus_margin` adds +0.0008 and
`full_state_plus_margin` is *worse* than margin alone, so the increment is specific to
the Fisher direction rather than a general property of the state; and the preregistration
is the only thing separating that from a lucky pick among nine probes.

`mean_difference` at 0.7086 replicates §41's 0.700 closely.

### Track 2 — steer: FAILED, decisively, as predicted

Analytic (first token): `margin_band` 0.42305 vs baseline 0.42077, gain **+0.227
points**, CI [−0.076, +0.607], McNemar p = 0.969. The best matched **random** direction
inside the same band scored 0.42456 — **better than the principled arm** (margin
−0.152 points).

Exact match, full GSM8K greedy decoding:

| arm | α | exact match | vs baseline |
|---|---:|---:|---:|
| baseline | — | 0.43366 | — |
| **margin_band** | 0.25 | **0.43366** | **0.00** |
| random_band_r00 | 0.5 | 0.43442 | +0.08 (one question) |

The steering vector confined to the accuracy band changed **nothing at all** on the
outcome the project reports. Three of the five steering arms selected α = 0 on the
select split, i.e. the no-op won outright.

This is the informative failure §42 preregistered. Confining the vector to the
sensitive directions was the strongest form of a **single global translation** tested,
and it did nothing. It does not show that the band cannot be used by a
question-conditioned or learned intervention: averaging
`w_gold - w_runner-up` across questions with different gold answers can cancel the
answer-specific directions that such an intervention would need.

### Track 3 — project: FAILED, as predicted

Correct-only rank-28 retention 0.37301 vs class-blind 0.37377 — advantage **−0.076
points**, CI [−1.14, +0.91]. Mean principal-angle cosine **0.9826** (§41: 0.9921). The
two subspaces are the same subspace; building from correct examples only buys nothing,
because 96.5% of the variance is within-class.

### A limitation this run exposed, not previously recorded

The split base rates are **fit 67.5% / select 66.3% / test 42.1% correct**.

Calibration is drawn from GSM8K *train*, which CODI was trained on, so the model is
**25 points more accurate there than on test**. Every direction, probe and steering
vector in this experiment was therefore fitted on a population in which the model
behaves measurably differently from the one it is evaluated on.

This does not invalidate the two nulls — a direction that does nothing on test did
nothing regardless of where it was fitted — but it is a live threat to the detect
result, which is the one that passed and passed narrowly. A detect replication should
fit on held-out *test-like* questions before the +0.0123 is treated as real.

### Standing

- detect: passed its preregistered gate at the boundary, but is provisional rather
  than a confirmed scientific positive because its fitting population is not
  test-like. The margin alone gives 0.8736 and the increment is 0.0123.
- steer: a clean preregistered null for a single constant translation, confirmed on
  exact match. It is not evidence against question-conditioned steering.
- project: replicates §41's expected null.

## 44. Post-run audit and corrections

The completed export and source were re-audited after the apparent contradiction
between §41's alpha curve and the unit-normalized §43 curve.

1. **The old steering scale is not recoverable from the repository.** The §41 record
   contains the outcomes but no saved vector or normalization metadata. Calling it
   `d̂` was unsupported and has been corrected above. The current implementation
   explicitly normalizes every steering arm in
   `build_steering_vectors`, tests unit norm, and interprets alpha in state units.
2. **The population shift is confirmed in source.** The colon-state collector labels
   the calibration source as GSM8K train and the evaluation source as GSM8K test.
   Because CODI trained on GSM8K train, 67.5/66.3% calibration correctness versus
   42.1% test correctness is a central validity threat to the narrow detect result,
   not a minor footnote.
3. **The steer conclusion was too broad.** `margin_band` is the normalized projection
   of the *average* per-question `w_gold - w_runner-up` vector. It tests whether one
   global offset helps all questions. Its exact-match null is valid for that arm, but
   cannot answer whether a per-question or learned map can use PCs 4-31.
4. **Probe under-convergence is possible but not established by the reported AUCs.**
   The completed probe used 700 Adam steps and did not export an objective gap or
   gradient norm. However, a 768-feature model scoring worse than a one-feature model
   on held-out AUC is not proof of failed optimization: nested models can generalize
   differently and AUC is not the ridge-logistic training objective. A detector rerun
   should use a convergence-checked solver and record optimization diagnostics, but
   the existing numbers alone do not license declaring the primary two-feature Fisher
   probe underfit.

Corrected standing: the project has a valid null for **constant global steering**, a
valid null for correct-only rank-28 projection, and a preregistered but scientifically
provisional detect pass. A defensible detect replication must use a held-out test-like
fitting population and a convergence-audited probe before the +0.0123 increment is
treated as real.

## 45. Test-like, convergence-audited detect replication

The corrective follow-up freezes the two repairs identified in §44 into a separate
contract. It partitions the 1,319 cached GSM8K test states into fit/select/test counts
440/440/439 with seed 20260827. Every direction and logistic weight is fitted on fit;
Fisher shrinkage and ridge are chosen on select; the remaining 439 questions are read
once. No GSM8K-train calibration state is eligible.

The primary gate is unchanged: `fisher_plus_margin` must improve over `margin` by at
least 0.01 AUC with a positive paired-bootstrap lower bound. A third requirement now
blocks the gate unless both selected fits have convergence certificates. The new
full-batch L-BFGS solver exports final objective, gradient norms, iteration counts and a
strong-convexity upper bound on the objective gap; every ridge candidate must converge.

This is a corrective replication on a previously inspected dataset, not a pristine
preregistration, and its 439-example test interval will be wider. The implementation,
tests, run commands and interpretation boundary are in
[`OFFICIAL_CODI_CORRECTNESS_DETECT_REPLICATION.md`](OFFICIAL_CODI_CORRECTNESS_DETECT_REPLICATION.md).

Status: complete — see §49. The gate did not pass.

## 46. Correct-versus-wrong contrastive covariance experiment

The new question is whether the 768-dimensional state-12 covariance can be separated
into directions specific to correct answers and directions specific to wrong answers,
and whether projecting a new answer-cue state through those directions can preserve or
repair the answer. This is not another name for §43's correct-only PCA arm: that arm
maximised variance within correct examples but did not penalise variance shared with
wrong examples.

The new contract solves the regularised generalized eigenproblem
`C_correct v = lambda C_wrong v` on 440 cached GSM8K-test states. The 28 largest-ratio
directions are the correct-specific candidate and the 28 smallest are the
wrong-specific candidate. Shrinkage is chosen on a disjoint 440 by held-out
projection-energy specificity; a final 439 are read once. The split and seed are the
same frozen test-like partition as §45, preventing a proliferation of differently
sampled final cohorts.

The primary intervention retains the correct-specific projection around the fitted
correct mean. It must beat correct-only PCA, the established class-blind accuracy band
(PCs 4–31), and the best of eight rank- and correct-class-energy-matched random controls by at least one accuracy point,
with positive paired bootstrap lower bounds. A separate secondary gate removes the
wrong-specific projection around the global fit mean and requires a one-point gain over
baseline plus superiority to its matched-random controls. State-12 first-token
accuracy, gold NLL, and gold margin are primary analytic outcomes. A GPU tier repeats
baseline and four essential arms with paired greedy exact-match generation on the same
439 indices.

Status: complete — see §47. The frozen design and interpretation boundary are in
[`OFFICIAL_CODI_CORRECTNESS_CONTRASTIVE_COVARIANCE.md`](OFFICIAL_CODI_CORRECTNESS_CONTRASTIVE_COVARIANCE.md).

## 47. Completed contrastive covariance run: `not_confirmed`

Kaggle export `jonraza15/can-codis-correct-and-wrong-be-separated` (2026-08-27),
pinned at commit `fa49050`. Verified locally: all 54 SHA-256 checksums intact, and
both the analytic gate report and the paired generation report recompute
**bit-identically** from the raw sweep export using the repository analyzers. The
generation manifests carry the same frozen partition SHA as the fitted geometry, so
every arm read the same 439 final questions once.

Two validity properties this run has that §43 lacked:

- **Test-like population.** All fitting used cached GSM8K-*test* states under the
  frozen §45 partition; realized base rates are fit 44.1% / select 42.0% / test 40.1%
  correct. The §44 population-shift threat does not apply here.
- **Shrinkage chosen off-test.** λ ridge 0.2 was selected on the select split by
  held-out log correct/wrong projection-energy ratio (correct-specificity 0.952), so
  the directions demonstrably *are* class-specific out of sample.

### Result

The primary gate failed decisively. Retaining the 28 largest-ratio directions of
`C_correct v = λ C_wrong v` around the correct mean scored **0.1207** first-token
accuracy against baseline 0.4009 — 20.05 points *below* both correct-only PCA and the
class-blind accuracy band (identical 0.3212; CI [−24.15, −15.95] for both contrasts).
The only sub-gate that passed is superiority over the eight energy-matched random
retains (best 0.0433; +7.74 pts, CI [+5.01, +10.71]).

The secondary gate also failed: removing the 28 wrong-specific directions produced
**exactly baseline accuracy** (0.4009, gain 0.00, CI [−1.59, +1.59]), and the best
matched-random removal tied it.

Correction (2026-08-28), recomputed from the artifact's per-question outcomes: that
null is a *cancellation*, not inertness. The removal moved **14 of 439 predictions —
7 gained, 7 lost** — and shifted the arm's mean gold margin (−0.218 versus −0.116)
and gold NLL (2.981 versus 3.052). The edit therefore changes the state and even the
answer on a few questions; what it lacks is any direction. Chat and report wording
that described it as changing "not one prediction" was stronger than the data
supports, and the accurate statement is that removal is directionless at the same
scale as matched-random removal.

The GPU exact-match tier confirms the ordering on the same 439 questions: baseline
0.4237, correct-retain 0.1298, wrong-remove 0.4123 (−1.14 pts, CI [−2.96, +0.68]),
correct-only PCA 0.3394, accuracy band 0.3622. Analytic and decoded tiers agree within
a few points on every arm, extending the §40 record of the analytic evaluator's
fidelity.

### What this settles

The §16/§46 question — can the state-12 covariance be split into correct-producing and
wrong-producing directions usable by a projection — is answered **no** for fixed
linear interventions. The contrastive directions are real (class-specific out of
sample, far above matched random) but they are variance that *accompanies* being
right, not variance that *makes* the answer right; and there is no wrong-specific
channel whose deletion helps. This replicates §41/§43's orthogonality conclusion on a
test-like population and closes the third of the three uses (detect / steer / project)
against the strongest class-conditioned linear estimator tried so far.

Standing additions to §17: do not design further *global, question-independent* linear
projections or translations at state 12 from class-conditioned second-order statistics;
the family is exhausted. The open direction remains a question-conditioned correction
map (§43, §44.3), which no completed experiment has yet tested.

## 48. Same-question paired, conditioned correction

The contrastive covariance design in §46 still compares correct states from some
questions with wrong states from other questions. Its generalized eigenvectors can
therefore encode question content, answer value, difficulty, or confidence rather than
a within-question transition from wrong to correct. Its retention arm also replaces
the 740 coordinates outside the selected rank-28 subspace, making destructive
compression inseparable from the intended projection.

The corrective experiment constructs actual within-question state pairs. Sampling the
answer token is insufficient because the state-12 vector at `The answer is:` exists
before that token is sampled, so all samples would share exactly the same vector.
Instead, eight frozen relative-RMS perturbations enter at state 11 and propagate through
the last block to state 12. A question is eligible only when its variants yield both a
correct and wrong greedy first answer token. It contributes one equal-weight target:
the mean correct state minus the mean wrong state, projected into fit-derived PCs 4–31.

A multi-output ridge map predicts that paired displacement from the incoming state's
28 band coordinates plus its top-two output margin. Deployment is additive, preserving
all off-band coordinates. Ridge strength, edit size, and a low-confidence margin gate
are chosen on a disjoint selection split. The final 439 questions are read once. A
global mean displacement and a target-shuffled map must both be beaten, in addition to
a one-point accuracy gain over no intervention with a positive paired-bootstrap lower
bound. An optional four-arm generation tier checks full greedy exact match.

The perturbations are controlled answer-selection counterfactuals, not evidence of
natural alternative reasoning traces. This also reuses a previously inspected GSM8K
test population, so a positive is exploratory rather than a pristine confirmation.

Status: complete — see §50. The gate did not pass. The contract is in
[`OFFICIAL_CODI_PAIRED_CORRECTION.md`](OFFICIAL_CODI_PAIRED_CORRECTION.md).

## 49. Completed detect replication: `test_like_detect_not_supported`

Kaggle export `jonraza15/replication-of-codis-correctness-detector` (2026-08-27).
Verified locally: all SHA-256 checksums intact and the gate report recomputes
**bit-identically** from the raw sweep export with
`scripts/analyze_official_codi_correctness_detect_replication.py`. The partition SHA
equals the frozen §45 split (`c8316e46…`), the same one used by §47, so fit/select/
test are 440/440/439 GSM8K-test questions with correct shares 44.1% / 42.0% / 40.1%.
Both §44 repairs held: no GSM8K-train state entered any fit, and every probe exports a
convergence certificate (L-BFGS strong-Wolfe, gradient norms ≤ 7e-8, objective-gap
bounds ≤ 8e-15, all ridge candidates converged).

### Result: the gate did not pass

| probe | test AUC |
|---|---:|
| **fisher_plus_margin** (primary) | **0.8942** |
| margin (baseline to beat) | 0.8795 |
| full_state_plus_margin | 0.8753 |
| full_state | 0.8709 |
| fisher alone | 0.8664 |
| mean_difference | 0.7216 |

ΔAUC = **+0.0147**, above the frozen 0.01 magnitude threshold and consistent with
§43's +0.0123 — but the paired-bootstrap CI is **[−0.0080, +0.0389]**, so the positive
lower-bound requirement fails. Under the frozen §45 decision rule the §43 detect pass
is **retired as not established**.

Two things this settles beyond the headline:

- **§44.4 is closed.** The 768-feature probe again scores below the two-feature probe
  (0.8709 vs 0.8942) with a machine-precision convergence certificate, so that gap is
  a genuine generalization property, not failed optimization.
- **The ordering replicated.** Fisher-direction structure (fisher 0.8664,
  mean_difference 0.7216, the primary above both full-state probes) reproduced on a
  disjoint fitting population, which is why the retirement is phrased as
  "not established at this sample size" rather than "shown to be absent": the point
  estimate replicated in sign and size, but 439 test examples give an interval about
  ±0.023 wide, and an increment of ~0.013 cannot clear it.

### Corrected standing of the three-track experiment

detect: **not supported** on a test-like population (this section). steer: null
(§43). project: null (§43, replicated by §47). Combined with §47, no fixed linear
state-12 quantity — direction, subspace, or probe increment — has survived its
preregistered gate beyond the model's own margin. The only open branch remains the
§48 same-question paired conditioned correction, whose GPU run is pending. No larger
detect replication is planned; establishing a ~0.013 AUC increment would need a
substantially larger test-like population than GSM8K test provides under this split.

## 50. Completed paired conditioned correction: `not_confirmed`

Kaggle export `jonraza15/same-question-correct-to-wrong-correction-for-codi`
(2026-08-27), pinned at commit `e67bb20`. Verified locally: all SHA-256 checksums
intact, and both the analytic gate report and the paired exact-match generation report
recompute **bit-identically** from the raw exports with the repository analyzers. The
frozen partition (`c8316e46…`) is the same one used by §47 and §49; the in-run
reproduction gate re-passed; no noisy final-test state was ever saved.

### The counterfactual collection worked, and measured two things

First-token correct share on the 880 fit/select questions stayed between 0.431 and
0.453 at **every** perturbation level — even 0.60 relative RMS at state 11 barely
moves greedy answer selection. Only 65 fit and 60 select questions produced both a
correct and a wrong variant. The §48 composition diagnostic shows both transition
types present (fit 25 baseline-correct / 40 baseline-wrong; select 30 / 30), so the
result is not an artifact of a denoiser-only training set.

The held-out target cosine was ≈ 0.016 at every ridge (falling to −0.004 at ridge
100), and MSE selection chose maximum shrinkage. **The paired wrong-to-correct delta
is essentially unpredictable from the incoming state's band coordinates and margin.**

### Result

Selection honestly chose α = 0.25 with a 10% margin gate for the conditioned arm and
α = 0 — the no-op — for the global-mean arm. On the 439 final questions the
conditioned map edited 12.8% of states (analytic) and 48 of 439 decoded states (RMS
edit norm 0.207) and changed **zero predictions on both tiers**: analytic 0.4009 =
baseline, exact match 0.4237 = baseline, gold NLL and margin moved at the fourth
decimal. The shuffled-target control moved one question. Primary and specificity
gates failed; every bootstrap interval crosses zero.

### What this closes

With §43 (global constant translation), §47 (class-conditioned projection), and now a
question-conditioned additive map, **every conditioning level of fixed linear
state-12 editing tested by this project has returned a null.** The two measured
causes — answer selection is robust to isotropic late-layer noise, and the flip
direction is unpredictable from state-12 observables — are each sufficient alone.

Bounded as frozen: this does not rule out corrections conditioned on richer inputs
(question text, earlier-layer states), non-linear maps, or counterfactuals from
genuinely different reasoning traces rather than local noise. It rules out the
strongest form the completed evidence had motivated. Standing addition to §17: do not
propose further fixed linear edits at the answer-cue endpoint, at any conditioning
level, without a qualitatively new source of counterfactual pairs or conditioning
information.

The endpoint-editing branch of the project is closed. The completed record now
supports write-up: one confirmed positive (§40 accuracy band), replicated geometry
(§43, §47), and preregistered nulls covering detection (§49), steering (§43),
projection (§43, §47), and conditioned correction (§50).

## 51. Latent-trajectory detection gate

§50 closed the endpoint-editing branch and named the two requirements any new
location must satisfy: edits must propagate, and correctness must still be separable
from question content there. The six latent thought states are the only location in
CODI meeting both — they enter the KV cache (the Phase-3 ablations showed they are
causally load-bearing), and they are computed while reasoning is in progress. No
completed experiment has tested a correct/wrong or answer-identity split there: every
prior latent-position experiment used variance-ranked or teacher-residual selectors,
the ranking §40 later proved wrong.

Per §19, a cheap read-only gate precedes any intervention design. One observational
GPU pass captures all 78 trajectory cells (6 latent positions × the standard 13
states) from the released generation path, with a zero-noise endpoint capture that
must match the validated colon-state cache within 0.001 relative deviation before the
export saves. On the frozen 440/440/439 partition shared with §47/§49/§50, two frozen
gates are read once:

- **correctness**: best select-chosen cell + margin must beat the margin alone by
  ≥ 0.02 AUC (not 0.01 — §49 measured that ~0.013 is unresolvable on 439 questions)
  with a positive bootstrap lower bound and convergence certificates on both fits.
- **answer identity**: on final-test *wrong* questions, an exact one-hot ridge probe
  on the chosen cell must recover the gold first answer token ≥ 5 points better than
  the same probe class reading the endpoint state and better than the majority class,
  with positive lower bounds against both.

The frozen decision rule: only a passed answer-identity gate justifies proposing a
latent-state editing experiment; a correctness-only pass is a detection finding; a
double failure closes the latent-trajectory question for linear probes and the
project proceeds to write-up with no further mechanistic runs.

Status: complete — see §52. Both gates failed. The contract is in
[`OFFICIAL_CODI_LATENT_TRAJECTORY_DETECT.md`](OFFICIAL_CODI_LATENT_TRAJECTORY_DETECT.md).

### §51 addendum: the pre-pin cache states are not reproducible, by measurement

The first collection attempt gated on exact vector agreement between the live
forced-cue state 12 and the §37 colon-state cache. It failed at **maximum relative
deviation 2.35 — identically at batch sizes 16 and 32**, so the mismatch is
deterministic and chunking-independent. Capture semantics were verified identical to
the original collector (same `ln_f` hook, same last-position slice, same activation
window). This measures directly what §40's remaining-limits paragraph recorded as a
caveat: the colon-state cache was collected on the §39 pre-pin image, and the pinned
environment reproduces the checkpoint's aggregate accuracy but not that cache's exact
state vectors.

Consequences applied:

- The collection now validates the live pass on its own terms — analytic parity
  (`argmax(W·h12)` reproduces the decoded token, ≥ 0.99) and an accuracy-reproduction
  gate against the cache (allowance 0.02) — and reports the cache-state deviation as
  a diagnostic. Labels, margins, and the endpoint-probe baseline all come from the
  live pass, so the §51 experiment is fully self-consistent on the pinned
  environment and, for itself, removes §40's last-dependency caveat.
- The collector reproduces the cache's recorded collection batch size (16), since
  GPT-2's absolute position ids depend on each chunk's left-padding width.
- **Audit note for §50:** its pairing pool mixed the cache-derived baseline variant
  with live-collected noise variants. Given the now-measured live-versus-cache state
  mismatch, some of its 125 "paired" questions may be environment-flip artifacts
  rather than noise flips, and the uniform ~2-point live-versus-cache correct-share
  offset in its collection table is explained. Neither §50 null changes: the fitted
  map altered zero final-test predictions regardless of how its training pairs arose.

## 52. Completed latent-trajectory gate: `latent_trajectory_not_supported`

Kaggle export `jonraza15/does-codis-trajectory-its-endpoint-forgets` (2026-08-27),
pinned at commit `40ddfc0`. Verified locally: all checksums intact and the gate
report recomputes **bit-identically** with the repository analyzer. Collection was
fully live-consistent on the pinned environment: analytic parity agreement 1.0 on all
1,319 questions, live first-token accuracy 0.4466 (+0.0106 over the reproduction's
exact match, inside the frozen band), the frozen partition (`c8316e46…`), and the
cache's recorded chunking. Five of 234 correctness fits stalled at ridge 100 and were
recorded as ineligible candidates; every used fit carries a convergence certificate.

### Both gates failed

**Correctness.** The best of 78 trajectory cells (position 4, state 11; select AUC
0.8844) scored test AUC **0.8571** against the margin baseline's **0.8819** —
ΔAUC **−0.025**, CI [−0.054, +0.005]. Trajectory states carry real correctness
signal, but adding 768 trajectory coordinates makes the probe generalize *worse*
than the margin alone. This extends §49's conclusion upstream: at no point in the
latent computation does a linear readout of the state predict correctness beyond
the model's own confidence.

**Answer identity — the decisive gate — failed inverted.** On the 249 wrong-answer
final-test questions, the select-chosen trajectory cell recovered the gold first
token on **1.6%**, against the same probe class reading the endpoint state at
**6.4%** and the majority class at **3.6%** (gain −4.8 points; CI against the
endpoint [−8.0, −1.6]). The hypothesis was that the trajectory knows answers the
endpoint discards; the measurement says the opposite — answer identity is *more*
linearly recoverable at the endpoint than anywhere in the trajectory, and even
there it barely beats the majority class. **When CODI answers incorrectly, the
correct answer is essentially absent from its latent states in any linearly
readable form. There is nothing there for an editor to restore.**

### Measured environment side-result

The collection's cache diagnostic quantified the §51-addendum finding: only 84 of
1,319 pre-pin cache states fall within 0.001 relative deviation of the live pinned
pass (median deviation 0.218, max 2.35), with 71.1% first-token agreement — while
aggregate accuracy differs by only ~2.6 points. Environment changes below the
accuracy-visibility threshold produce O(1) state-level differences through the
recurrent latent loop. Any future experiment mixing cached states with live passes
must treat them as different populations.

### The project's mechanistic program is closed

Per the frozen §51 decision rule, no latent-state editing experiment is justified
and no further mechanistic run is planned. The completed record now reads:

- **One confirmed positive**: PCs 4–31 of the endpoint state carry CODI's answer
  (§40), geometry replicated across four runs.
- **Preregistered nulls at every level asked of that finding**: detection beyond
  the margin (§49, extended upstream by §52), constant steering (§43),
  class-conditioned projection (§47), question-conditioned correction (§50), and
  latent-trajectory recoverability (§52).
- The unified reading: CODI's answer is *determined* by a small linear subspace at
  the endpoint, but neither its correctness nor its correction is linearly
  readable or writable anywhere the project could reach — predictive and causal
  structure dissociate at every conditioning level and every depth tested.

Remaining work is write-up and the original CODI-versus-KaVa scope (seeds and
controls). Standing addition to §17: do not propose further linear-probe or
linear-edit experiments on the frozen checkpoint at any state without a
qualitatively new information source.

## 53. Exploratory: the trajectory is a workspace of intermediates, and wrong answers have wrong workspaces

Everything in this section is **exploratory** — computed locally on the completed
§52 export (`jonraza15/does-codis-trajectory-its-endpoint-forgets`) plus the pinned
GSM8K test solutions (`3101c7d5…`), with no preregistration, and recorded so a frozen
confirmation can be read as confirmation rather than discovery. It was prompted by a
§52 post-mortem which found the answer-identity tier had asked the trajectory for the
wrong content: the CODI paper's own interpretability section decodes latent thoughts
into *intermediate calculation results*, never final answers, and §52's probe was a
data-starved 140-class classifier rather than the model's own vocabulary projection.

Reading each thought's state 12 through the frozen readout (top-5 logit lens, exact
string match against the `<<…=v>>` intermediate values of the gold solutions):

| quantity | value |
|---|---:|
| gold intermediates recovered in thoughts (all 1,319) | **32.7%** |
| shuffled-question null | 4.6% |
| recovery on questions answered correctly | **41.4%** |
| recovery on questions answered wrongly | **25.5%** |
| gold *final* answer in thoughts (correct / wrong) | 9.3% / 10.0% |
| questions with a hit at thought 0 / 1 / 2 / 3 / 4 / 5 | 3 / **837** / 2 / **749** / 5 / **754** |
| correctness AUC of the recovery fraction alone (fit+select) | 0.659 |
| margin + recovery + numeric-count, fit→select AUC | 0.897 vs margin's 0.893 |

Three exploratory conclusions:

1. **The CODI paper's decoding claim replicates quantitatively** on this checkpoint:
   the six latent thoughts carry gold intermediate values at seven times the matched
   null, in a strict alternating structure — values at odd thoughts, operator/syntax
   tokens at even thoughts. With M = 6 the workspace holds roughly three values.
2. **The correct/wrong separation the project has hunted since §41 exists at the
   trajectory, as content**: correct runs' workspaces contain 16 points more of the
   gold intermediates than wrong runs'. This is not a confidence direction — it is
   whether the model computed the right quantities.
3. **The §43–§52 null lattice now has a mechanistic explanation.** The trajectory
   holds intermediates, not the final answer (9–10% versus 33%), so no probe or edit
   aimed at final-answer identity could succeed; and a wrong run's workspace contains
   *wrong values*, actual computation errors rather than a removable overlay, so no
   fixed linear correction could repair it. The nulls were measuring the structure of
   the mechanism, not its absence.

The margin-relative detect increment remains small (+0.004 on select), so this does
not promise a detect-gate pass; its value is content, structure, localization, and
the explanation of the nulls. A frozen confirmation should preregister: recovery
versus matched null, the odd-slot structure, correct-versus-wrong recovery with a
paired interval, thought-to-step alignment, and — on wrong questions — whether the
model's *own* wrong answer is traceable to its decoded wrong intermediates. All
tiers are CPU-only on the existing export. The final 439 rows entered today's
aggregates, so the confirmation is corrective-lineage, §42-style, not pristine.

## 54. Preregistered latent-workspace confirmation

Freezes §53 into four gates before one read of the frozen 439-question final split.
The instrument stays the model's own vocabulary projection (top-5 logit lens at each
thought's state 12, exact match against the pinned solutions' `<<…=v>>` values), so
no probe fitting can overfit and multi-token values undercount conservatively.
Thresholds were frozen from the fit/select observations: content ≥ 10 points over a
seeded derangement null (observed ≈ 28), even-slot hit share ≤ 10% with every odd
slot ≥ 0.30 (observed 0.4% and ≈ 0.6), correct-versus-wrong recovery gap ≥ 5 points
(observed ≈ 16), and own-versus-gold answer-token tracing on wrong questions ≥ 4
points (observed 19.5% vs 11.0%). Thought-to-step alignment is preregistered as
descriptive only: fit/select shows step order is NOT preserved. Because §53's
aggregates touched the test rows, this is a §42-style corrective-lineage
confirmation, not a pristine preregistration. All tiers are CPU-only on the
completed §52 export. The contract is
[`OFFICIAL_CODI_LATENT_WORKSPACE.md`](OFFICIAL_CODI_LATENT_WORKSPACE.md).

## 55. Confirmed: the latent thoughts are an arithmetic workspace

The §54 gates were read once against the frozen 439-question final split
(preregistration commit `5c1e326`; CPU-deterministic run on the checksummed §52
export; report recomputed bit-identically; summary, artifact, and report pinned
in-repo under `artifacts/latent_workspace/`). **All four gates passed**, every one
with a margin over its frozen threshold:

| gate | threshold | observed |
|---|---|---|
| content | ≥ +10 pts | 31.0% vs 5.6% null → **+25.3** [+22.5, +28.3] |
| structure | even ≤ 10%, odd ≥ 0.30 | even **0.14%**; odd 0.62 / 0.54 / 0.54 |
| correct/wrong gap | ≥ +5 pts | 41.7% vs 22.6% → **+19.2** [+14.3, +24.1] |
| faithful readout | ≥ +4 pts | own 19.3% vs gold 10.4% → **+8.8** [+2.8, +14.9] |

Hits per thought: `[0, 263, 0, 228, 1, 227]`. The descriptive alignment table
confirms the workspace is an *unordered* value store: intermediate k does not
preferentially occupy value slot k.

### The confirmed statement

> On official CODI GPT-2 over GSM8K, the six latent thoughts are a measurable
> arithmetic workspace: the odd thoughts store the solution's intermediate values
> (31% recovered verbatim by top-5 decoding against a 5.6% matched null — a
> conservative lower bound, since multi-token values cannot match), wrongly
> answered questions carry 19 points less of the correct content, and the model's
> wrong answers appear among its own workspace numbers significantly more often
> than the gold answers do.

This is the project's **second confirmed positive** (after the §40 accuracy band),
and it closes the arc as an explanation rather than a mystery: the endpoint's
28-dimensional band *determines* the answer (§40) by faithfully reading out a
workspace whose contents were computed earlier; correctness is not an endpoint
overlay but the property of having computed the right intermediate values (§55);
therefore nothing at the endpoint could detect it beyond the margin (§49, §52) and
no linear edit at any conditioning level could repair it (§43, §47, §50, §52).
Every null in the lattice is now a corollary of the confirmed mechanism.

### Scope and limits

Bounded to the frozen checkpoint, GSM8K, top-5 exact-match single-token decoding at
each thought's state 12, and the live pinned-environment pass. No intervention was
run and no claim is made that the workspace can be edited; the §52 gate already
established that its contents are not linearly *writable*, and §55 explains why —
the workspace holds computed values, not a correctable code. The natural future
work (not planned this semester) is trajectory-level supervision: KaVa-style
distillation targets scored against teacher intermediates, which reconnects the
mechanistic finding to the project's original CODI-versus-KaVa question.

## 56. Preregistered latent value injection

§55 is correlational: it reads values out of the workspace. The causal tier writes
values in. During the latent loop, at the measured value slots (thoughts 1/3/5,
state 11), each arm adds a value token's unit-normalized readout direction scaled
by beta times the state RMS — `gold` writes the question's gold intermediates,
`offset` writes gold-plus-one, and `random` writes seeded numeric tokens with the
identical slot mask and scale, so the arms differ only in which value they write.
Unlike every §43–§52 endpoint edit, this enters inside the latent loop and
propagates through the KV cache; the gold-value information source is exactly the
"qualitatively new information" the §50 standing rule requires.

Frozen gates on the standard partition, one test read, thresholds set before any
run (pristine preregistration): corruption — on baseline-correct rows,
damage(offset) minus damage(random) ≥ 5 points with a positive paired lower bound
(values causally used); repair — on baseline-wrong rows, recovery(gold) minus
recovery(random) ≥ 3 points (values repairable). Beta is chosen on select by the
repair criterion only and shared by all arms. Stated expectation: corruption
likely passes, repair is the open question; "used but not repairable" would itself
be a sharp mechanism result. Contract:
[`OFFICIAL_CODI_VALUE_INJECTION.md`](OFFICIAL_CODI_VALUE_INJECTION.md).

## 57. Findings-derived efficiency measurement protocol

A companion protocol-frozen measurement study (no hypothesis gates) quantifies the
two efficiency routes the findings expose: the latent-budget sweep
(`latent_iterations ∈ {3,4,5,6}`, full-GSM8K numeric exact match and wall clock —
the model was trained at M = 6, so truncation cost is the open measurement) and
the rank-{28,32,64} answer-readout microbenchmark (the accuracy side is already
measured: §40's rank-32 retention kept 94.4% of exact match). Both run in the §56
notebook. Estimated combined latency saving if the sweep cooperates: ~20% at a
~2-point accuracy cost; the measurement replaces the estimate.

Status of §56–§57: implementation, synthetic tests, and the run-all Kaggle
notebook are complete; no run has been executed and no empirical claim is made.

## 58. Completed value injection: `value_injection_not_supported`

Kaggle export `jonraza15/writing-values-two-efficiency-routes` (2026-08-28), pinned
at commit `bb8631d`. Verified: all checksums intact, the gate report recomputes
bit-identically, the frozen partition and checkpoint hashes match. Beta selection
behaved honestly (select curve peaked at a mere +1.6 points at beta 2.0); every arm
applied 1,128 identically scaled edits at twice the state RMS.

Both frozen gates failed, and the corruption gate failed **at exactly zero**: on
the 183 baseline-correct test questions, writing plausible wrong values
(gold-intermediate-plus-one) into the value slots left 99.45% of answers intact —
identical to matched random tokens (difference 0.00, CI [−1.6, +1.6]). Repair:
gold recovered 3 of 248 wrong answers versus random's 1 (+0.8 points, CI
[0.0, +2.0]).

### What this establishes

The §55 workspace values are **readable but not writable through their own readout
directions**. This does not contradict the latent states' causal necessity (the
Phase-3 zero/shuffle ablations cost many points); it localizes it: the
vocabulary-aligned component that carries the decodable values is not the
component the computation runs on. The values behave as a readable shadow of a
redundant, distributed code. Together, §55 + §58 are a sharp instance of the
field's newest methodological warning — decodable patterns need not be causally
used — established here with preregistered gates on both sides: four passed
decoding gates, two failed injection gates, same checkpoint, same values, same
slots.

Bounded as frozen: the null covers additive readout-direction injection at state
11 of the value slots. Replacement edits, multi-token values, earlier layers, or
KV-entry edits remain untested and unplanned this semester. Standing addition to
§17: do not claim the workspace is editable, and do not build supervision
proposals that presuppose the readout-aligned component is load-bearing.

## 59. Completed efficiency measurements

Same export, protocol-frozen measurement study (no hypothesis gates), Tesla T4,
float32, batch 32, full 1,319-question GSM8K per condition:

| latent budget M | exact match | vs M=6 |
|---:|---:|---:|
| 6 (trained) | 0.4337 | — |
| **5** | **0.4359** | **+0.23 pts (free)** |
| 4 | 0.3836 | −5.00 pts |
| 3 | 0.3768 | −5.69 pts |

**One latent thought can be dropped at inference for free** — M=5 scored slightly
above the trained M=6 — and the cliff is at M=4. Batched T4 wall clock was flat
across M (fixed costs dominate at batch 32), so the latency saving of the dropped
pass (~1 of ~16 sequential steps in a latency-bound deployment) is architectural
rather than demonstrated on this hardware configuration.

The rank-k answer-readout microbenchmark measured the full lm_head projection at
1,327 µs against **117 µs at rank 32 (11.3×)**, 120 µs at rank 28 (11.0×), and
154 µs at rank 64 (8.6×), with the accuracy side already measured by §40's
retention arms (rank 32 keeps 94.4% of exact match). The two findings-derived
efficiency corollaries are therefore: a free M=5 inference budget, and an
11×-faster answer readout at a 2.4-point accuracy cost.

## 60. September 2026: two tracks ran without ledger entries

Between 2026-08-29 and 2026-09-21 the project ran roughly twenty Kaggle experiments
in two tracks and recorded none of them here. Entries §61–§81 were reconstructed on
2026-09-21 from the protocol docs, the notebook preambles (each restates its
predecessor's outcome), the completed global-head report
(`scripts/build_completed_global_low_rank_head_report.py`, which hard-codes the
immutable run values), and the run transcripts of the last three experiments. Where a
Kaggle `summary.json` was never transcribed into the repository the outcome is marked
**not recorded**; those cells must be filled from the Kaggle datasets before any of
them is cited.

- **Track 1 (§61–§68)** pursued §59's second efficiency route: replace the full
  50,257-way vocabulary head with a low-rank head at every visible answer position.
- **Track 2 (§69–§81)** pursued KV-cache compression: find answer-causal K/V
  directions, protect them inside xKV-style cross-layer factorization, then spend a
  fixed cache budget unevenly across layers, components, and requests.

Neither track advanced the CODI-versus-KaVa question (§1). §82 assesses why both
stalled and states the decision point.

## 61. Eigenspace-distilled readout: eigen-init works, the 98% gate fails

`kaggle_codi_eigenspace_distilled_readout.ipynb` (2026-09-01), full 1,319-question
GSM8K test, frozen backbone, head-only training on question-disjoint train states.
Fixed forced-cue baseline 43.366% (572/1,319).

| head | exact match | of dense | isolated head | end-to-end |
|---|---:|---:|---:|---:|
| full | 43.366% | 100% | 637 µs | 1.000× |
| fixed eigen rank 32 (§40 basis reused at every position) | 5.080% | 11.7% | — | — |
| learned random-init rank 32 | 22.517% | 51.9% | — | — |
| learned eigen-init rank 32 | 40.334% | 93.0% | 128 µs | 1.136× |
| learned eigen-init rank 64 | 42.002% | 96.85% | 139 µs | 1.122× |

The preregistered 98% retention gate failed at both ranks. Two facts survive: the
§40 answer subspace is a strong *initialization* (eigen-init beats random-init by 18
points at equal rank and equal training), and the fixed colon basis cannot be reused
at later answer positions (5.08%). A later notebook preamble quotes the end-to-end
gain as "about 6%"; the report records 1.122×. The two measurements were not
reconciled.

## 62. Qwen generalization of the answer eigenspace: run, outcome not recorded

`kaggle_eigenspace_readout_generalization_qwen.ipynb` (v1 2026-09-01, corrected v2
2026-09-02) tested whether the readout-aware eigenspace selection transfers to
`Qwen/Qwen2.5-Math-1.5B-Instruct`. v1 measured prompt-endpoint states and was
declared invalid because CODI's measured state is post-reasoning, pre-answer; v2
measured the state before Qwen's final answer token, with rank 192 endpoint locality
and a distilled full-generation head as separate gates. A Kaggle dataset exists
(`does-the-answer-eigenspace-generalize-beyond-codi`). **Outcome not recorded** in
the repository.

## 63. Position-conditioned readout: v1 failed safely, v2 outcome not recorded

`OFFICIAL_CODI_POSITION_CONDITIONED_READOUT.md` (2026-09-04). Version 1 stopped at
state collection: the 1,024-question fit split held 1,024 `p0`, 1,024 `p1`, 169 `p2`,
92 position-3–5 and 2 position-6+ states, so a tail expert was unidentifiable. Version
2 pooled to `p0 / p1 / p2_plus` and ran. The only trace of its result is the fast-path
doc's sentence that "a much cheaper vocabulary head produces only a small
complete-model speedup." Whether the locality gate (on-policy local head beats
`same_pc4_31_everywhere`, `learned_global_r32`, and the permuted-expert control)
passed is **not recorded**.

## 64. Systems fast path: lossless arms adopted, numbers not recorded

`OFFICIAL_CODI_SYSTEMS_FASTPATH.md` (2026-09-05). Nine cumulative arms from the
released eager path (B0) through body-only decoding without discarded logits (B1),
merged LoRA (B2), fast tokenizer (B3), length bucketing (B4), FP16 (B5), M=5 (B6),
numeric vocabulary (B7), and `torch.compile` (B8). Every later notebook in both tracks
runs on the merged-LoRA, body-only decoder with a decoded-string parity gate, so B1–B2
were adopted as lossless infrastructure. The B3 (≥1.20× batch-one) and B6 (≥1.50× at
≥98% accuracy) gate outcomes are **not recorded**. This is the only experiment in the
September set that targeted the transformer rather than the head or the cache.

## 65. Trajectory-whitened global head: rank 96 retains 98.43%

`kaggle_global_low_rank_lm_head.ipynb` (2026-09-05), Kaggle dataset
`trajectory-whitened-global-low-rank-lm-head`. One head shared across every visible
answer position; initialization by randomized SVD of `W S` (activation-whitened);
KL + top-token CE + ranking-margin distillation; nested rank 32/64/96 prefixes; one
on-policy recovery round; 1,024 / 256 / 256 question-disjoint train splits; test
opened once. Validation top-token agreement went 91.44% → 93.29% (clean) → 93.46%
(recovery).

| arm | correct | exact match | of dense | paired 95% CI vs dense |
|---|---:|---:|---:|---|
| dense | 572 | 43.366% | 100% | — |
| rank 32 | 539 | 40.864% | 94.23% | [−4.018, −0.910] pp |
| rank 64 | 559 | 42.381% | 97.73% | [−2.123, +0.076] pp |
| **rank 96** | **563** | **42.684%** | **98.43%** | [−1.744, +0.379] pp |
| adaptive 32→64 | 560 | 42.456% | 97.90% | [−1.971, +0.227] pp |

Rank 96 passed the 98% retention gate. This is the quality ceiling of route 2 on this
checkpoint: a 7.9× arithmetic reduction of the head at a nine-question cost.

## 66. Deployment benchmark: no end-to-end speedup; route 2 closed as a systems route

`kaggle_global_head_deployment_benchmark.ipynb` (2026-09-05), frozen rank-96
artifact, merged-LoRA FP16 body-only decoder, dense vs eager vs compiled vs Triton
projection-plus-blockwise-argmax.

| batch | dense head | rank-96 head | head speedup | dense end-to-end | rank-96 end-to-end | e2e speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 355.15 µs | 87.58 µs | 4.06× | 92,685.59 µs | 92,317.57 µs | 1.004× |
| 8 | 416.95 µs | 133.43 µs | 3.12× | 12,417.29 µs | 12,364.39 µs | 1.004× |
| 32 | 535.97 µs | 136.03 µs | 3.94× | 3,301.34 µs | 3,336.08 µs | 0.990× |

Compiled rank 96: 0.999×. Triton rank 96: 1.001× at 42.305% (97.72%, below the
gate). Deployed storage grew from 263.83 MB to 273.73 MB because GPT-2 ties the output
matrix to the input embeddings, which stay dense. The ≥1.10× batch-one gate failed in
every arm. The head is a small fraction of CODI's latency once the body is optimized,
so no head-only change can move the end-to-end number; §59's "11× faster readout"
was a component figure and does not compose into a deployment result.

## 67. U28-to-rank-96 bridge: the learned head relies on the causal band

`kaggle_codi_28_to_global96_bridge.ipynb` (2026-09-06, commit `0d04b20`). No
training; connects §40's U28 (PCs 4–31 at the answer colon) with §65's rank-96 head.

- Row-space capture of U28 by the learned rank-96 down-projection: **58.58%**,
  against 12.5% isotropic expectation and above the 200-control null.
- Rank 96 with only U28 retained at answer position 0: 39.121% (91.65% of rank 96).
- Rank 96 with U28 removed at position 0: 8.491% (a 34.19-point loss).
- The fixed U28 head used at every position "failed completely at later answer
  positions", confirming §61's 5.08%.

All three preregistered conditions for a shared mechanism held. This is the one
positive mechanistic result of track 1: a head trained only on trajectory logit
fidelity rediscovers and depends on the band that §40 found by intervention. It is
also the last point at which track 1 produced new knowledge.

## 68. Track 1 remainder: report written, two experiments built and not run

- `output/documents/CODI_Global_Low_Rank_LM_Head_Report.docx` and its PDF
  (2026-09-08) report §65–§67 with the systems and quality results separated.
- `CODI_CONSTRAINED_U28_GLOBAL_HEAD.md` (2026-09-06): freeze U28 as the first 28
  bottleneck columns and learn the residual 36 or 68 orthogonal directions, against an
  energy-matched random-28 constraint and an equal-budget unconstrained continuation.
  Implemented (`src/mech/constrained_global_head.py`, notebook, tests), **uncommitted,
  never run**.
- `kaggle_cross_model_global_head_benchmark.ipynb` (2026-09-12): the §65 method
  against weight-SVD, ASVD-style, and SVD-LLM-style baselines on WikiText-fitted heads
  evaluated across seven corpora, per-model shards. Built; **outcome not recorded**.

Track 1 status: closed as a systems route (§66); the constrained-U28 question is open
but low value, since §66 already shows that no rank-64 head changes latency.

## 69. Layerwise U28 transport and causal xKV: flat, superseded

`CODI_LAYERWISE_U28_CAUSAL_XKV.md` (2026-09-12). Ridge-transported U28 into every
block, then protected it as a core inside cross-layer SVD at matched total rank. The
first-token retain/remove screen produced a flat binary-only result that the next
notebook calls "the insensitive binary-only test that produced the previous flat
plot." Superseded before any compression claim.

## 70. Direct layerwise KV: invalid, disconnected gradients

`CODI_DIRECT_LAYERWISE_KV_EXPERIMENT.md` (2026-09-13). Hooked `ln_1` outputs were
differentiated against the answer loss, but under the active Transformers cache path
those tensors were disconnected from the loss. The reported rank-28 lists were forced
candidates, not validated directions. Recorded as an implementation error, not a
null.

## 71. Pre-answer KV subspaces: connected, but no single eigenvector survives

`CODI_PREANSWER_KV_SUBSPACE_EXPERIMENT.md` (2026-09-14). Exact gradients on the
real pre-answer K/V tensors (100% connectivity gate passed), per-block covariance
eigenvectors mapped through LoRA-aware `W_K`/`W_V`, variable-rank selection with
split stability and Benjamini–Hochberg correction across 9,216 layer-direction
hypotheses. **No individual covariance eigenvector passed.** Compression stayed
blocked.

## 72. Task-sensitive hidden-space subspaces: projector mismatch, superseded

`CODI_TASK_SENSITIVE_KV_SUBSPACE.md` (2026-09-14). Built the symmetric task matrix
`M = −½ E[x gᵀ + g xᵀ]` in the 768-dimensional `ln_1` space so linear combinations of
covariance directions could carry the signal. The hidden-to-cache mapping and separate
orthonormalization changed the projector the causal intervention actually tested, so
the run was set aside rather than interpreted.

## 73. Direct native-cache task subspaces: candidates found

`CODI_DIRECT_CACHE_TASK_SUBSPACES.md` (2026-09-14). Same task matrix, fitted
directly in each block's cached key and value vectors with independent K and V ranks;
four disjoint train splits (1,024 / 1,024 / 256 / 128); family-wise corrected paired
bootstrap across 12 layers. Produced the chain's frozen candidates: **layer 11 value
rank 1** as primary and layers 2, 3, 5 as secondary.

## 74. Native-KV confirmation: layer 11 imported downstream as confirmed

`CODI_NATIVE_KV_CONFIRM_AND_COMPRESS.md` (2026-09-14). The next 512 questions in the
deterministic sampling order confirmed layer 11 / value rank 1 against four
energy-matched random bases with fold consistency, ≥95% retain-only first-token
agreement, and ≤0.10 retain-only NLL rise. Every later runner imports "the completed
layer-11 confirmation" and its frozen basis, so the primary gate is treated as passed;
the interval itself is **not recorded** here. The same run produced exploratory
layer-2 `(K8, V48)` and layer-3 `(K16, V64)` candidates.

## 75. Task-aware protected xKV: a rank-16 discovery on the first 256 test rows

`CODI_TASK_AWARE_PROTECTED_XKV.md` (2026-09-14, fixed through 2026-09-20 for
frozen-model gradient calibration and evaluation-slice alignment). Arms at ranks 16,
32, 48: per-layer SVD, grouped xKV, answer-Fisher-weighted xKV, sparse causal residual
on the six latent rows, and the full weighted + layer-adaptive + protected method;
20 random protected controls at rank 32; INT8/INT4 proxies. The confirmatory
layer-2/3 outcome is **not recorded**. The run's carried-forward result: on GSM8K
**test rows 0:256** the full method beat ordinary xKV at rank 16, which became the
frozen hypothesis for §76. Note that this is the first experiment in the project to
use GSM8K test rows for discovery; the chain then partitioned the test set into
discovery 0:256, confirmation 256:768, and final 768:1319.

## 76. Rank-16 confirmation: better NLL and accuracy, fidelity gate failed

`kaggle_codi_rank16_xkv_mechanism_confirmation.ipynb` (2026-09-20), rows 256:768,
everything imported unchanged. The full method again beat ordinary xKV in answer NLL
and GSM8K accuracy, but dense first-token top-1 agreement fell below the frozen 95%
requirement, so the compound gate failed, the mechanism ablations did not run, and
rows 768:1319 stayed locked. The chain's only positive compression signal therefore
lives at a rank where the compressed model no longer makes the dense model's
decisions.

## 77. Fidelity frontier: no candidate reaches 95% fidelity

`kaggle_codi_xkv_fidelity_frontier.ipynb` (2026-09-20). Fifteen frozen candidates,
ranks {16, 24, 32, 40, 48} × answer-Fisher weight {0, 0.5, 1}, each with the layer-11
protected basis, selected on the already-open rows 256:768. **None passed**; even rank
48 reached only about 85% dense first-token agreement in this grouped cross-layer
factorization. Execution stopped; final rows untouched. Kaggle dataset
`can-xkv-without-giving-up-its-storage-advantage`.

## 78. Fidelity residual: comparator switched to per-layer xKV, no candidate passed

`kaggle_codi_fidelity_residual_xkv.ipynb` (2026-09-20). Changed mechanism: ordinary
**per-layer** xKV at ranks {48, 64, 80, 96} plus a label-free residual of rank
{1, 2, 4} aligned with the dense top-1-versus-runner-up margin gradient, stored only
for the six latent rows; screened on a fresh 512-question train slice. No candidate
passed the five-check fresh screen; final rows untouched. Note the comparator change:
§75–§77 factorized grouped cross-layer caches, §78–§81 factorize per layer. Per-layer
rank 64 sits near dense (§79), whereas grouped rank 48 sat at 85% fidelity (§77). The
two "ordinary xKV" baselines are not the same object.

## 79. Adaptive per-component allocation: screen passed, final interval crossed zero

`kaggle_codi_adaptive_kv_allocation.ipynb` (2026-09-20/21), Kaggle dataset
`can-adaptive-beat-uniform-per-layer-xkv`. Rank-utility curves per layer × K/V from
exact answer-NLL gradients on 512 fresh train questions; nine candidates (budget rank
{48, 64, 80} × Fisher blend {0, 0.5, 1}) screened on another 512; padding charged so
modeled bits match ordinary per-layer xKV exactly. The screen selected
`adaptive_kv_r64_w1` (rank-64 budget, pure answer-Fisher) at **1.48× modeled
compression** with NLL advantage +0.0108, CI [+0.0034, +0.0191], first-token fidelity
97.46%. This opened the final 551 test rows for the first time.

| final slice (551) | value |
|---|---:|
| NLL advantage over ordinary xKV | +0.00387 |
| paired 95% CI | [−0.00728, +0.01495] |
| first-token fidelity | 98.19% |
| adaptive accuracy | 43.38% |
| dense accuracy | 43.38% |
| ordinary per-layer xKV accuracy | 43.01% |

Every gate passed except the NLL lower bound, so the decision is
`STOP: the adaptive allocation did not replicate on the locked final slice`.
Descriptive mechanism from the utility curves: answer sensitivity concentrates in
layers 6–11, layer 11 is important but not uniquely so, keys carry more sensitivity
than values, and rank 16 captures over 90% of the Fisher utility for most components.
The full GSM8K test set is now opened for this chain.

## 80. Request-adaptive profile router on SVAMP: nothing left to route

`CODI_REQUEST_ADAPTIVE_XKV_ROUTER.md` (2026-09-21). Multi-output ridge router over
twelve pre-answer lexical features, choosing per request among the three frozen rank-64
profiles (reconstruction, hybrid, answer-Fisher); SVAMP 1,000 rows (700 train + 300
test, after a fix that had loaded only the 300-row split) hash-split 400 fit / 300
screen / 300 final. Screen result: answer-Fisher KL from dense ≈ 1×10⁻⁶, hybrid ≈
3.9×10⁻⁵, reconstruction ≈ 1.7×10⁻⁴; every arm at exactly 45% accuracy and 100%
first-token fidelity; router matched the per-question oracle 50% of the time; routed
minus global-Fisher KL improvement −1.51×10⁻⁷, CI [−4.24×10⁻⁷, +4.35×10⁻⁹]. Screen
failed; final 300 locked. The fixed answer-Fisher rank-64 profile is already
indistinguishable from dense, so routing among rank-64 profiles measured noise.

## 81. Cache-risk rank router: built, uncommitted, not run

`CODI_CACHE_RISK_RANK_ROUTER.md` (2026-09-21). Keeps the answer-Fisher profile and
routes **rank** {48, 64, 80} per request under a fixed rank-64 aggregate bit budget,
using 27 spectral tail-energy features of the dense pre-answer cache plus question
features; GSM-Hard 1,319 rows split 600 / 400 / 319; requires the failed §79 artifact
as predecessor. Implemented with tests and a notebook builder; nothing committed and
no run executed. §82 recommends not running it as designed.

## 82. Assessment and decision point (2026-09-21)

### What the September work established

1. **Route 2 is closed as a systems route.** A rank-96 trajectory-trained head keeps
   98.43% of accuracy (§65) and relies on the §40 band (§67), but delivers 1.004×
   end-to-end (§66) and increases stored bytes. The §59 microbenchmark did not
   compose into a deployment gain because the head is a small share of latency.
2. **The cache holds a readable answer-sensitivity structure** (layer 11 value
   direction, layers 6–11 concentration, keys over values, low-rank Fisher utility;
   §73, §74, §79), and protecting it improves NLL at rank 16 (§75, §76). But every
   compression scheme that reaches dense-level fidelity does so at a rank where
   ordinary per-layer xKV is already dense-equivalent (§79, §80).
3. **Neither track touched the CODI-versus-KaVa question.** §55 named
   trajectory-level supervision as the natural continuation; it was not pursued.

### Why the KV track circled

- **No headroom at the operating point.** Per-layer rank-64 answer-Fisher xKV is
  indistinguishable from dense CODI (§79, §80). Allocation and routing experiments at
  that budget can only measure noise, and §81 repeats the choice.
- **Gates on quantities nobody would cite.** Decision rules were paired intervals on
  NLL or KL differences of a few thousandths or less; the accuracy comparisons that
  matter tied exactly. With the §79 final-slice interval half-width ≈ 0.011 at n = 551
  the per-question SD is ≈ 0.13, and detecting the screen's +0.0108 at 80% power
  needs roughly 1,300 paired questions. The screen-to-final shrinkage (+0.0108 →
  +0.0039) is ordinary winner's curse from selecting on the screen, not a near miss.
- **1.48× modeled compression of a 12-layer, 768-wide, ~100-token cache is not a
  deployment result**, and every protocol doc already disclaims latency. The track
  used systems vocabulary while producing mechanistic observations, then judged itself
  by systems criteria it could not meet.
- **Benchmarks were spent one per experiment.** GSM8K test is fully opened (§75–§79);
  700 of 1,000 SVAMP rows are opened (§80); §81 would open GSM-Hard, where dense CODI
  is weak enough that accuracy non-inferiority passes trivially.
- **Hard predecessor-artifact chaining** (§78–§81 each require the previous failed
  summary) pinned every follow-up to the same operating point and made most of the
  last day's commits plumbing fixes.
- **The ledger lapsed on 2026-08-28.** The step that forces "what did we learn, what
  is the decision" was skipped for the entire period in which the circling occurred.

### Standing additions to §17

- Do not run allocation, routing, or residual experiments at a budget where the
  ordinary comparator already matches dense first-token decisions within a point.
- Gate compression claims on paired exact-match accuracy at matched storage, or on
  storage at matched accuracy. Do not preregister an NLL or KL interval as the primary
  gate without a pilot-based minimum-detectable-effect check for the planned n.
- Do not open a new external benchmark for a method-development follow-up. One
  reserved benchmark, opened once, after an accuracy-gated screen.
- Do not describe reconstructed-cache, modeled-bit results as compression or latency
  results outside the mechanism framing.
- Do not build a follow-up whose runner hard-requires a failed predecessor artifact
  unless the follow-up changes the operating point.
- Append a ledger entry before building the next experiment, not after.

### Decision point

> Do not run §81 as designed. Choose one of:
>
> (a) **One decisive allocation test at a degraded operating point.** Take the rank at
> which ordinary per-layer xKV loses at least five accuracy points on the §77/§79
> curves, test §79's Fisher allocation there with a paired exact-match gate at matched
> storage, on the reserved benchmark, once. Close the KV line either way.
>
> (b) **Write the KV track up as mechanism**, not systems: where CODI's
> answer-sensitive K/V information lives (§73, §74, §79) and the rank-16 protection
> effect with its fidelity limit (§75–§77).
>
> (c) **Return to the thesis question with trajectory-level supervision.** §55 shows
> the odd thoughts' value slots hold the intermediates; a KaVa-style distillation loss
> that scores those slots against teacher intermediates is the first training
> experiment that reconnects the mechanistic findings to §1. This is the only option
> that can produce a chapter rather than another null on the frozen checkpoint.
>
> Recommendation: (c), with (b) as the write-up of what already exists. (a) only if a
> compression claim is required for the semester deliverable.

Housekeeping before any of the above: commit or delete the uncommitted §68 and §81
files; fill the **not recorded** cells in §62, §63, §64, §74, §75 from their Kaggle
summaries; add a README pointer to §60–§82.

## 83. Completed fixed per-head K/V basis experiment: `selection_not_passed`, test unread

Kaggle run 2026-09-21, code pinned at `9d44081`, notebook `84cb90a`, protocol in
[`CODI_FIXED_BASIS_KV.md`](CODI_FIXED_BASIS_KV.md). This is the experiment §82
should have replaced §69 with: it asks whether the cache has a *fixed*,
question-independent low-dimensional subspace per attention head, in the sense that
§40 and §67 established for the final hidden state. One orthonormal basis per (layer,
kind, head) was fitted from uncentred second moments on 1,024 GSM8K-train questions
(seed 20260921) over every cached row type; every key and value was then projected
onto its head's leading `r` directions. GPT-2 has no rotary embedding on keys, so the
projection is algebraically an `r`-dimensional per-head attention, not a proxy.
Storage is `head_dim / r` per component and does not decay at short context, which
was the whole reason to ask the question at CODI's scale. Only the reproduction
summary was attached; no xKV-chain artifact was required.

The frozen selection rule required, on the disjoint 256-question selection split,
at least 98% of dense exact match and at least 95% dense first-token agreement. No
rank in the grid `{8, 16, 24, 32, 40, 48}` passed, so the runner stopped and the
GSM8K test set was **not read**. Dense selection-split accuracy was 66.8% (train
questions; the checkpoint was trained on a GSM8K-derived set).

| rank / head | storage | uniform retained | first-token agreement | energy-allocated retained | random retained (2 seeds) |
|---:|---:|---:|---:|---:|---:|
| 48 | 1.33× | 93.0% | 77.7% | 35.1% | 32.7 / 35.7% |
| 40 | 1.60× | 86.5% | 69.5% | 24.0% | 9.4 / 9.4% |
| 32 | 2.00× | 75.4% | 57.8% | 11.7% | 2.9 / 2.3% |
| 24 | 2.67× | 58.5% | 41.4% | 5.3% | 4.1 / 1.8% |
| 16 | 4.00× | 17.5% | 14.1% | 4.1% | 0.6 / 2.9% |
| 8 | 8.00× | 5.3% | 3.5% | 2.9% | 2.3 / 2.3% |

Head-averaged rank needed to retain a given fraction of second-moment energy
(head width 64):

| target | keys, range over layers | values, range over layers |
|---|---|---|
| 90% | 14.3 (layer 2) to 39.6 (layer 11) | 36.9 to 46.6 |
| 95% | 26.9 to 49.7 | 47.1 to 54.6 |
| 99% | 50.3 to 60.6 | 59.3 to 62.1 |

Row-type subspace agreement (fraction of the question-row subspace captured, mean
over heads; isotropic expectation `r/64` in parentheses): latent rows 0.42 (0.25) at
rank 16 and 0.62 (0.50) at rank 32; answer rows 0.38 and 0.59; cue rows 0.46 and
0.63. The workspace rows share the question-row geometry only partially.

### What this establishes

1. **The per-head basis is real but the cache is not low-rank in it.** The fitted
   basis beats random bases by 40 to 70 points at ranks 24 to 40, so heads do write
   into question-independent directions. But 95% of energy needs roughly 34 to 50
   key directions and 47 to 55 value directions out of 64, there is no knee, and
   keeping 48 of 64 still loses 7 points of accuracy and 22% of first-token
   decisions. The fixed 28-dimensional structure of the output (§40) has no
   analogue inside the cache at head level.
2. **The cache's compressibility is per-request, not fixed-basis.** Per-request
   xKV at rank 64 per layer was dense-equivalent at 1.48× (§79); the fixed basis at
   1.33× is not. The low-rank structure xKV exploits lives across the tokens of one
   request, in the token-side factor, not in a direction set shared across requests.
   This is the empirical answer to "why not SVD each layer's space once": it loses.
3. **Values are less compressible than keys** at every layer and every energy
   target, and early-layer keys are the most compressible of all. Together with
   §79 (keys carry more *answer-specific* sensitivity) the picture is consistent:
   keys need only the directions queries probe, values must carry the content that
   is summed into the residual stream.
4. **Allocating rank across heads by raw eigenvalue is wrong.** The energy-greedy
   arm was exactly optimal for retained energy and landed near random (35% versus
   uniform's 93% at rank 48). Raw eigenvalues across heads are dominated by
   activation scale, so the rule strips rank from small-norm heads the computation
   depends on. Any cross-component allocation must use per-component energy
   fraction or a loss-based marginal utility.

### Caveats

The selection split is GSM8K train (dense 66.8%, not the 43.4% of test), so
retention fractions on test could differ; the energy tables make the direction of
the conclusion robust to that. The moments are uncentred and include the
first-position token, whose keys carry very large norm in GPT-2; that can inflate one
leading direction per head, costing one rank unit, not the twenty separating this
result from the gate. PCA keeps the directions a head *writes*; a basis fitted under
the query metric (keys) or the output-projection metric (values) would keep what
attention *reads*, and could be sharper. That is the one remaining diagnostic in this
line (§83 decision point); it is not expected to reach the gate.

### Standing additions to §17

- Do not allocate rank across attention heads or layers by raw eigenvalue or raw
  reconstruction energy; scales differ by component. Use energy fraction or a
  loss-based marginal utility.
- Do not propose further fixed-basis KV compression of this checkpoint at the
  accuracy gate; the per-head variance spectrum has no knee below rank ~50.
- Treat the cache's low-rank structure as per-request (token-side) unless a
  read-side (query- or output-weighted) basis shows otherwise.

### Decision point

> The KV track is closed as a compression line and complete as a mechanism line.
> Write it up as one section: answer sensitivity in layers 6–11 and in keys (§79),
> the causally specific layer-11 value direction (§74), rank-16 protection that
> helps NLL but breaks fidelity (§76–§77), per-request rather than fixed-basis
> compressibility (§83), near-full-rank per-head geometry (§83).
>
> Optional single diagnostic, uniform ranks 24 and 32 only, no new gates: refit the
> bases under the query metric for keys and the output-projection metric for values,
> to ask whether the cache is full-rank in what heads write or also in what queries
> read. It must not delay the next item.
>
> Next experiment: trajectory-level supervision (§55, §82 option c). Append its
> ledger entry before building it.

## 84. Preregistered: trajectory-level supervision with mechanism-selected targets

Written before any code, per the §83 standing rule. Protocol in
[`CODI_TRAJECTORY_SUPERVISION.md`](CODI_TRAJECTORY_SUPERVISION.md); contract
`official_codi_trajectory_supervision_v1`.

### Question

§1 asked whether KaVa's KV-trajectory supervision improves on CODI's endpoint
distillation under matched conditions. §55 established what CODI's trajectory
*holds*: the odd latent slots (0-based 1, 3, 5) store the solution's intermediate
values, unordered. This experiment asks the §1 question with that finding as the
selector: does supervising the value-holding slots toward the teacher positions
that emit intermediate values improve on (a) endpoint-only CODI, (b) KaVa's
redundancy-selected targets, and (c) matched controls that differ only in which
positions or which slots are supervised?

### Arms, all warm-started from the frozen official checkpoint

Identical data, order, optimizer, steps, and base objective (student gold-answer
NLL plus the official endpoint hidden loss at the answer cue, smooth-L1 over all 13
states with teacher-std normalisation). Every auxiliary term has its gradient norm
matched to the endpoint term's gradient norm each step, so arms differ in *what*
they supervise, not how hard.

| arm | auxiliary target | teacher positions | student slots |
|---|---|---|---|
| `codi` | none | — | — |
| `kava` | K and V, L1 | R-KV (λ = 0.1), per layer and head | all six |
| `value_odd` | K and V, L1 | first token of each `<<…=v>>` result in the truncated trace | 1, 3, 5 |
| `random_odd` | K and V, L1 | seeded random trace positions, count matched per example | 1, 3, 5 |
| `value_even` | K and V, L1 | as `value_odd` | 0, 2, 4 |
| `recon_odd` | cross-entropy of the slot's own readout toward the value's first token | as `value_odd` | 1, 3, 5 |

Slot-to-value assignment is a per-example minimum-cost injective matching on the
detached loss, because §55 showed the store is unordered. Examples with fewer values
than slots leave the surplus slots unsupervised; examples with more let the matching
choose. `recon_odd` is the generative-objective comparison and is the arm §58 warns
about: it trains the readable component directly.

### Frozen budget

GSM8k-Aug (`eq_only`, the released training distribution), unique questions,
digit-leading answers, at least two equations so the truncated trace has one
value: 8,192 training and 256 selection rows, data seed 20260922. Batch 8, one epoch
(1,024 steps), AdamW, learning rate 2e-5 constant, weight decay 0, gradient clip 1.0,
float32, training seeds 1, 2, 3. Trainable parameters are the released LoRA
adapters and the projector, as in §30. The teacher path is frozen (no teacher CE),
identically for every arm.

### Screen, then one test read

After `codi` seed 1 trains, its selection-split accuracy must be within 3 points of
the frozen checkpoint's on the same split. Failure means the learning rate wrecked
the model; the run stops and the test set is not read. On pass, every arm and seed
is evaluated once on the full 1,319-question GSM8K test with the official native
decoding protocol, plus the frozen checkpoint as reference.

### Gates (paired bootstrap over questions on per-question seed-mean correctness)

1. **H1, KaVa versus CODI:** `kava − codi` lower bound > 0.
2. **H2, selector:** `value_odd − kava` lower bound > 0 **and** `value_odd −
   random_odd` lower bound > 0.
3. **H3, slot specificity:** `value_odd − value_even` lower bound > 0.
4. **H4, objective:** `recon_odd − value_odd`, reported two-sided, no gate.

The headline claim "mechanism-selected trajectory supervision helps" requires H2
and `value_odd − codi` lower bound > 0. Per-seed accuracies, the selector-overlap
diagnostic (fraction of R-KV picks that land on value tokens), assignment statistics,
and gradient-scale records are reported regardless.

### Stated expectations

Modest effects at best. §17 records that R-KV was not better than uniform selection
in the pilot, and on equation-only traces the value tokens are plausibly among the
least redundant tokens, so the selectors may largely coincide; the overlap
diagnostic measures exactly that. Nulls are informative here: they would say the
§1 question is not decided by which trajectory positions are supervised at this
budget. The 1,024-step warm start is a cheap held-out gate (§17 rule 6), not the
final word on longer training.

## 85. Completed trajectory-level supervision: `STOP`, a null bounded by its own weighting

Kaggle run 2026-09-22, code `12f5eac`, notebook `bbf3f87`. Screen passed (continued
CODI 84.8% versus frozen 82.4% on the selection split). Full test, three seeds per
arm, native decoding:

| arm | test mean | vs frozen 43.44% |
|---|---:|---:|
| codi | 43.54% | +0.10 |
| recon_odd | 43.62% | +0.18 |
| random_odd | 43.14% | −0.30 |
| value_odd | 43.14% | −0.30 |
| value_even | 43.11% | −0.33 |
| kava | 42.96% | −0.48 |

All fifteen paired intervals cross zero; every gate failed. The training curves are
the finding: answer NLL and endpoint loss show no trend over 1,024 steps and
continued CODI ended 0.1 points from the frozen model. Auxiliary gradients were
matched to the endpoint term's gradient norm, and that term is at its optimum for
the released checkpoint, so every auxiliary was neutered equally. The null bounds
the weighting and the budget, not the selectors. Two facts survive: only 18.8% of
R-KV picks land on value tokens, so the selectors do not coincide (§84's stated
prior was wrong), and direct readout cross-entropy on the value slots neither
helped nor hurt. Standing addition to §17: never norm-match an auxiliary loss to a
reference term that is already converged; a warm start of a converged checkpoint
cannot discriminate training targets.

## 86. Preregistered: causal versus variance selection of the distillation subspace

Written before any code. Protocol in
[`CODI_CAUSAL_SUBSPACE_DISTILLATION.md`](CODI_CAUSAL_SUBSPACE_DISTILLATION.md);
contract `official_codi_causal_subspace_distillation_v1`.

### Question

Subspace distillation methods (LoRi, June 2026; Flex-KD; SubDistill; SPREAD) choose
the subspace by teacher variance, second moments, or gradient relevance. §40 showed
that at CODI's decision state the top-variance directions are inert and accuracy
lives in a low-variance band; "Function Lives Where Variance Doesn't" (September
2026) makes the same point generally; and §43–§52 showed gradient-selected
directions repeatedly failed matched causal tests. Nobody has asked whether a
variance- or relevance-selected distillation target wastes its rank on directions
the answer never uses.

> When a latent student is distilled toward a rank-r subspace of the teacher's
> decision state, does selecting that subspace by causal retain-and-remove on the
> teacher transfer more accuracy than selecting it by variance, by gradient
> relevance, or at random, at matched rank?

### Design

**Teacher.** The frozen official CODI checkpoint in its explicit-CoT teacher mode.
Its post-`ln_f` colon state (state 12) is precomputed for every row used. All
subspaces are index sets over the teacher's own principal components at state 12,
fitted on 2,048 train rows, so arms differ only in *which* PCs are kept:

- `variance`: the first r PCs (LoRi-style).
- `relevance`: the r PCs with the largest Fisher score E[(g·v)²], g the gradient of
  the gold first-token NLL at state 12 through the readout (Flex-KD-style).
- `causal`: greedy forward selection over the top-128 PCs maximising retain-only
  first-token accuracy, ties broken by mean answer margin, on a disjoint 2,048-row
  split, the §36 analytic tier. (Amended before the first run: the draft optimised
  mean gold log-probability, which a synthetic test showed is dominated by
  confident errors under sharp logits, so partially restored states scored below
  the constant mean state and greedy drifted to inert directions. Accuracy and
  margin do not saturate.)
- `random`: r seeded PCs.
- `full`: all 768 dimensions (single-state CODI).
- `none`: answer cross-entropy only.

Rank is chosen on the teacher, on a third disjoint 2,048-row split, from {8, 12, 16}:
the smallest r whose causal set retains at least 75% of the teacher's dense
first-token accuracy under retain-only and beats the variance set by at least five
points. If no rank satisfies both, the selectors are not distinguishable on the
teacher and the run stops before any training.

**Student.** Base GPT-2 with the checkpoint's embedding table (so the special tokens
and the shared readout are meaningful), fresh LoRA r = 128 adapters (A random, B
zero) and a fresh projector: the latent task is learned from scratch, the readout is
shared with the teacher. Loss: answer cross-entropy plus the state-12 distillation
term, smooth-L1 over the selected coordinates scaled by the teacher's coordinate
standard deviation, with the distillation gradient norm-matched to the
cross-entropy gradient each step (the reference term is being learned, not
converged, so §85's failure mode does not apply). Six arms, two training seeds split
across two Kaggle accounts, 10,000 steps at batch 16 (160,000 GSM8k-Aug rows, about
0.4 epoch), AdamW at 1e-4 cosine with 500 warm-up steps, weight decay 0.1, gradient
clip 2.0, float32. Runs checkpoint every 500 steps and resume across sessions.

### Outcomes and gates

Selection-split curve every 1,000 steps: teacher-forced answer NLL, first-token
accuracy, exact match on 256 rows. Final: full GSM8K test once per run, native
decoding, exact match primary, teacher-forced NLL secondary. Paired bootstrap over
questions on per-question seed-mean correctness:

1. **S1, sanity:** `full − none` lower bound > 0. If distillation itself is not
   detectable at this budget the subspace comparisons are uninformative and the
   claim is `STOP: distillation signal not detectable`.
2. **H1:** `causal − variance` lower bound > 0.
3. **H2:** `causal − relevance` lower bound > 0.
4. **H3:** `causal − random` lower bound > 0; `variance − random` reported.
5. `causal − full` two-sided: whether a rank-r causal target matches the 768-d one.

Headline requires S1, H1 and H3. Teacher-side retention of each set, set overlaps,
gradient scales and curves are reported regardless.

### Amendment 2, before training: the rank rule

The first Kaggle session (2026-09-22, seed-1 account, code `dc281ac`) ran the
smoke pass end to end at about 1.2 steps per second, precomputed the teacher cache
in 34 minutes, and stopped at the rank rule. On the 2,048-row validation split the
teacher's dense first-token accuracy is 89.4% and retain-only gives:

| rank | variance | relevance | causal | random | variance share of `variance` |
|---:|---:|---:|---:|---:|---:|
| 8 | 10.5% | 25.5% | 33.1% | 3.9% | 87.9% |
| 12 | 32.3% | 38.6% | 48.5% | 2.8% | 89.6% |
| 16 | 51.3% | 48.3% | 59.1% | 2.3% | 91.0% |

Three teacher-side facts stand regardless of what follows: the top eight PCs hold
88% of the variance and 12% of the accuracy (§40 replicates on the explicit-CoT
teacher path); causal beats variance by 23, 16 and 8 points; causal beats gradient
relevance by 8, 10 and 11 points (the §43–§52 lesson again). The gap clause passed
at every rank and the 75% retention clause failed at every rank, because this
teacher needs more than 16 PCs to keep 75% of its accuracy and at such ranks the
sets converge. The two clauses conflict on this teacher; the 75% figure was a
judgment call made before any teacher number was seen. Amended rule, applied before
any student is trained and before the test set is read for this experiment: among
ranks with a gap of at least five points and causal retention of at least 50%,
choose the rank maximising gap times retention. On the observed table that is rank
12 (54% retained, 16-point gap). The `full − none` sanity gate remains the guard
against a target too weak to matter.

### Stated expectations and risks

From-scratch adapters at 0.4 epoch may reach low absolute accuracy (the §2 pilot
reached 13% after one epoch of joint training), so the primary comparison may be
underpowered even though n = 1,319; the selection-split NLL curve is the sensitive
secondary. The teacher-side rank rule protects against the §84 mistake: if the
variance and causal sets barely differ, nothing is trained. A positive result is a
targeted correction to a June 2026 method; a null with S1 passing says the inert
directions cost nothing during training, which is also worth knowing.

## 87. Interim, seed 1 of §86: primary STOP, secondary ordering favours causal selection

Kaggle run 2026-09-22, seed-1 account, code `dfc4836`, six arms, 10,000 steps each,
rank 12 chosen by the amended rule (causal set PCs 5–19 skipping 8, 16, 18; variance
set PCs 0–11; Jaccard 0.33). Two out-of-memory failures preceded it: batch 16 in
float32 did not fit a T4 (fixed by exact micro-batch accumulation) and the training
loop retained per-step gradient tuples in its logging window (fixed; standing
lesson: never keep step results that hold GPU tensors).

**Primary (exact match, 1,319 test questions).** Every arm sits at 3.8–4.2%; all
intervals cross zero; `full − none` fails, so the preregistered claim is
`STOP: distillation signal not detectable at this budget`.

**Secondary (teacher-forced answer NLL, lower is better).**

| arm | test NLL |
|---|---:|
| none | 2.348 |
| causal | 2.358 |
| relevance | 2.366 |
| random | 2.373 |
| variance | 2.385 |
| full | 2.390 |

Paired intervals: `variance − causal` +0.027 [+0.014, +0.040]; `full − causal` +0.032
[+0.017, +0.048]; `random − causal` +0.015 [+0.003, +0.028]; `relevance − causal`
+0.008 [−0.003, +0.019]; `none − full` −0.042 [−0.058, −0.027]; `none − causal`
−0.010 [−0.022, +0.000]. The selection-split curves show the same ordering from
step 4,000, and final selection exact match splits causal and none at 7.4%,
relevance and random at 6.6%, full and variance at 5%.

**Reading.** At 0.4 epoch under norm-matched pressure, distillation is a tax on
answer learning: matching the full state or the variance subspace raises NLL
relative to no distillation, matching the causal subspace costs nothing detectable,
and causal beats variance, full and random with intervals excluding zero. H1 and H3
hold on the secondary while S1 inverts. This extends §40: the inert high-variance
directions are not merely useless to the readout; pulling a learning student toward
them conflicts with learning the answer, and intervention-selected directions avoid
the conflict. Relevance selection, half-overlapping the causal set, sits in between
and is not separable from it.

**Bounds.** One training seed; the bootstrap covers question sampling only; effects
are about 1.3% of NLL; the claim concerns early training dynamics under equal
gradient pressure, not final accuracy, since no student approached CODI's 43%; part
of the tax is the equal-pressure design itself. Seed 2 (second account) runs the
identical protocol; the finding stands only if the ordering replicates.

## 88. Completed §86, two seeds: the cost pattern replicates, the novel contrast is a tie

Seed 2 (second account, code `dfc4836`, identical protocol, rank 12 re-selected
from the same teacher table) completed 2026-09-23. Exact match is noise in both
seeds (3.1–4.3%); S1 fails twice; the preregistered primary is `STOP`. The
secondary, teacher-forced test NLL, across seeds (positive favours the second arm):

| comparison | seed 1 | seed 2 | verdict |
|---|---|---|---|
| none − full | −0.042 [−.058, −.027] | −0.040 [−.055, −.026] | replicated |
| none − variance | −0.038 [−.050, −.025] | −0.023 [−.036, −.009] | replicated |
| none − causal | −0.010 [−.022, +.000] | −0.015 [−.025, −.004] | replicated, smaller |
| random − causal | +0.015 [+.003, +.028] | +0.017 [+.006, +.028] | replicated |
| full − causal | +0.032 [+.017, +.048] | +0.026 [+.012, +.040] | replicated |
| variance − causal | +0.027 [+.014, +.040] | +0.008 [−.006, +.022] | **not replicated** |
| relevance − causal | +0.008 [−.003, +.019] | −0.001 [−.012, +.009] | tie, twice |
| random − variance | −0.012 [−.024, +.000] | +0.009 [−.004, +.022] | sign flipped |

### What stands

1. **Negative transfer from variance and full-state targets.** Under norm-matched
   pressure at 0.4 epoch, distilling toward all 768 dimensions or toward the twelve
   highest-variance PCs of the teacher's decision state raises the student's answer
   NLL relative to no distillation, in both seeds with intervals excluding zero.
   Extends §40 from "the high-variance directions are inert" to "pulling a learning
   student toward them conflicts with learning the answer."
2. **Intervention- and relevance-selected targets avoid most of that cost** and beat
   random and full in both seeds.
3. **Causal versus relevance is a tie** in both seeds. H2, the one comparison not
   already in the literature (Circuit Distillation selects components by ablation;
   Flex-KD and SubDistill select directions by score; no one had put ablation-selected
   directions against score-selected ones), returns a null at this budget: for this
   purpose the gradient proxy is as good as the intervention it approximates.
4. **Causal versus variance** is directionally consistent but the effect fell from
   0.027 to 0.008 between seeds; with two seeds the seed-level variance is not
   estimable and the honest description is "probably small."

### Bounds

Two training seeds; effects of 0.5–1.7% of NLL; early-training regime only, no
student approached CODI's accuracy; the equal-pressure design is itself part of the
tax. Pooled per-question aggregate over both seeds pending (attach both outputs and
rerun the aggregation).

### Decision point

> The KV, head, warm-start and distillation-subspace lines are all closed. Remaining
> quota, if spent at all, goes to one thirty-minute gradient-alignment diagnostic
> (angle between the answer gradient and each target's distillation gradient along
> an early `none` trajectory) to give finding 1 a mechanism. No more seeds, no longer
> training, no new arms. Then write: the mechanistic audit (§40, §55, §58, §83) as the
> body, §85 and §86–§88 as the training-side coda, with finding 1 as the one new
> training-side fact and finding 3 as the honest close of the tested-versus-scored
> question.

## 89. Preregistered: is the variance-target tax transient or permanent? (templated task)

Written before any code. Protocol in
[`CODI_TEMPLATED_SUBSPACE_DISTILLATION.md`](CODI_TEMPLATED_SUBSPACE_DISTILLATION.md);
contract `official_codi_templated_subspace_distillation_v1`.

### Question

§88 established, in two seeds, that distilling an early-stage student toward the
teacher's variance-selected decision-state directions raises its answer NLL above
no distillation, while intervention-selected directions cost far less. On GSM8K no
student reached usable accuracy, so whether that cost persists once the student can
solve the task, or washes out, is unknown. This experiment keeps the official teacher,
GPT-2 and its pretrained geometry, and replaces GSM8K with templated two- and
three-step arithmetic word problems in the equation-only format the teacher was
trained on, so fresh-adapter students reach real accuracy within a few thousand
steps and exact match becomes the primary again.

> Once a latent student can solve the task, does variance-selected distillation
> leave a final-accuracy deficit relative to no distillation, and does
> intervention-selected distillation avoid it?

### Go/no-go on the teacher, before training

1. The official teacher's explicit-CoT generation must reach at least 80% exact
   match on 500 held-out templated problems, otherwise its decision states on this
   task are not trustworthy targets.
2. The teacher-side selector table is recomputed on the templated task (2,048 fit,
   2,048 select, 2,048 validate rows) and the §86 amended rank rule must select a rank
   (causal − variance ≥ 5 points, causal retention ≥ 50%, maximise the product).
3. Dense first-token accuracy at the colon must be at least 80%.

Any failure stops the run with no training.

### Design

Three arms, `none`, `variance`, `causal` (`relevance` dropped: §88 showed it ties
causal; `full` and `random` dropped for budget), five training seeds, 3,000 steps at
batch 16 (two micro-batches of eight), AdamW 1e-4 cosine with 150 warm-up steps,
weight decay 0.1, clip 2.0, float32, same student construction and norm-matched
distillation as §86. Data: 48,000 unique generated training problems, 256 selection,
2,000 held-out generated test problems; no GSM8K row is touched. Curve every 300
steps on the selection split. Runs checkpoint and resume; seeds split across accounts;
`--aggregate-from` pools.

### Gates (paired bootstrap over test questions on seed-mean correctness)

- **T1, persistence:** `none − variance` lower bound > 0 means the tax is permanent
  at this budget; upper bound < 0 means variance distillation has become a benefit;
  an interval covering zero means it washed out.
- **H1:** `causal − variance` lower bound > 0.
- **H1b:** `causal − none`, two-sided, reported.
- **Secondary:** steps to first reach 30% selection-split exact match, per run.

Claims: `PERMANENT` if T1 lower bound > 0 and H1 lower bound > 0; `TRANSIENT` if T1
and H1 both cover zero; otherwise `PARTIAL` with the surviving comparisons named.

### Expectations

Minimum detectable difference is roughly 2.5 points per seed and about 1.5 with
five seeds. The §88 NLL effects were 0.5–1.7% of the loss; if they translate to
under a point of accuracy this returns `TRANSIENT` or a null, cleanly. The result is
a statement about training dynamics on a task the student can finish, not about
GSM8K difficulty. This is the last training experiment the quota allows.

## 90. Completed §89, three seeds: the go/no-go passed, the student never left the floor

Run 2026-09-24 on one account (seeds 1–3, code `0d5150a`, notebook pin `3e50d65`),
≈55 min per (arm, seed). Output published as a Kaggle dataset; the other account's
seeds 4–5 are not needed for the conclusion below.

### Go/no-go (all passed)

- Teacher explicit-CoT generation on 500 held-out templated problems: **82.6%**. The
  failures shown are arithmetic slips inside a correct plan (`63*7=471`), so the task
  transfers to the GPT-2 teacher as intended.
- Dense colon first-token accuracy on the validate split: **88.1%** (GSM8k-Aug: ≈71%).
- Rank rule chose **r = 12** (causal 0.509 vs variance 0.458, gap 0.050, exactly at
  the floor). Top-4 eigenvalue share 0.696.

Selector table (validate split, first-token accuracy / variance share):

| r | variance | relevance | causal | random |
|---|---|---|---|---|
| 8 | 0.160 / 0.77 | 0.038 / 0.04 | 0.269 / 0.15 | 0.000 |
| 12 | 0.458 / 0.83 | 0.100 / 0.06 | 0.509 / 0.21 | 0.000 |
| 16 | 0.689 / 0.87 | 0.221 / 0.10 | 0.689 / 0.87 | 0.000 |

Sets at r = 12: variance `[0..11]`, causal `[2..12, 15]`. The two share ten of twelve
PCs; the causal set drops PCs 0 and 1, which carry ≈62% of the variance and nothing
the readout uses, and adds PCs 12 and 15. At r = 16 the two sets are identical. On
this task the selectors are barely distinguishable; the "inert top PCs" of §40 are
here exactly two directions.

### Training (3,000 steps × batch 16, three seeds per arm)

| arm | test EM seeds 1/2/3 | mean EM | test NLL |
|---|---|---|---|
| none | 1.9 / 2.0 / 0.0% | 1.3% | 2.150 |
| variance | 0.5 / 2.4 / 0.2% | 1.0% | 2.259 |
| causal | 1.1 / 1.3 / 1.0% | 1.1% | 2.270 |

No run reached the 30% selection-split threshold; the best selection-split exact
match at any checkpoint was 2.3%. Selection-split NLL was still falling at step 3,000
(2.1–2.4 nats per answer token). The distillation gradient scale rose from ≈1 to ≈6
over training in both distilled arms, i.e. the norm-matched term kept pace with CE.

Exact-match comparisons (paired bootstrap, seed-mean): `none − variance` +0.003
[−0.001, +0.007]; `causal − variance` +0.001 [−0.002, +0.004]; `causal − none`
−0.002 [−0.005, +0.001]. The runner's decision logic printed **TRANSIENT**.

### Reading: the preregistered claim is vacuous, the secondary replicates

The §89 design assumed a task the student would finish; it did not, so every
exact-match interval is a comparison of floor against floor and the `TRANSIENT`
label does not mean the tax washed out. The design error is mine: §89 gated on the
teacher and not on the student (§86 had S1 for that). The claim is withdrawn; the
experiment is a **STOP: student did not learn the task at this budget**.

The teacher-forced NLL secondary replicates §87–§88 for the third time, now on a
different task and with three seeds: `none < causal < variance`.

| comparison | mean NLL difference | 95% CI |
|---|---|---|
| variance − none | +0.109 | [+0.097, +0.120] |
| causal − none | +0.120 | [+0.110, +0.131] |
| variance − causal | −0.012 | [−0.020, −0.004] |

Here the sign of `variance − causal` is reversed relative to §88: causal is very
slightly *worse* than variance in NLL, by 0.012 nats, with sets that share ten of
twelve directions. The stable fact across all three runs is not "causal beats
variance"; it is **norm-matched distillation toward any low-rank decision-state
target slows a from-scratch latent student's NLL learning, by 0.02–0.12 nats at
fixed steps**, and the selector moves that by an order of magnitude less.

### Why the student did not learn

48,000 examples (<1 epoch of a generated task) with fresh LoRA and projector from
the official embeddings and readout, at the §86 learning rate, is far below the
released recipe (385k GSM8k-Aug examples, many epochs). Answers are 2–3 digit
numbers, so exact match demands the whole number from one latent pass. The latent
task is genuinely slow to acquire from scratch; this was under-estimated in §89.

### Bounds and what would change the reading

- Not measured: the official checkpoint's own *latent-path* accuracy on the
  templated test. If it is high, the from-scratch failure is budget; if it is low,
  the task is hard for the latent path itself. Two minutes of GPU.
- Not tested: a warm-start (official CODI weights, no reinitialisation) fine-tuned on
  the templated task under the same three arms. That regime has non-trivial accuracy
  from step 0 and would measure the tax where it matters; §85 warns that
  norm-matching to a converged student can be inert, but the templated task is new
  to the student, so the term is not near zero here.
- The equal-pressure design is part of the finding: a weaker distillation weight may
  remove the tax entirely, which would make it a tuning artefact rather than a
  property of the targets.

Three training experiments (§83, §86–88, §89–90) have now returned the same shape:
distillation toward a low-rank subspace of the teacher's decision state does not
help a from-scratch CODI student at the budgets available, and variance-selected
targets are never better than intervention-selected ones. That negative result, with
the §40/§55/§58 mechanistic findings it rests on, is the write-up.

## 91. Preregistered diagnostic: official latent-path accuracy on the §89 test split

Contract `official_codi_templated_latent_diagnostic_v1`. No training. The unmodified
official checkpoint is scored on the same 2,000 generated test problems as §89/§90
(same generator, seed 20260924, same split order; tested byte-identical) by the
released latent path (question + BOT + 6 thoughts + forced cue) and by explicit-CoT
generation from the question alone, plus the latent path on the 256-row selection
split. Per-template and per-step-count breakdowns and latent/CoT agreement are
reported. Reading, fixed in advance on latent test exact match: ≥ 50% **BUDGET** (the
§90 floor was training budget; a warm-start design is the informative follow-up);
≤ 20% **TASK** (the latent path itself finds the task hard; no from-scratch design at
this budget could have reached it); otherwise **MIXED**. Cost ≈ 5 GPU minutes.

## 92. Completed §91: the official latent path solves 72.5% of the templated test — the §90 floor was budget

Run 2026-09-24 (code `e44ef82`, pin `bce8a2e`), ≈5 GPU minutes, no training.

| path | test (n = 2,000) | selection (n = 256) |
|---|---|---|
| official latent (BOT + 6 thoughts + forced cue) | **72.5%** | 67.6% |
| official explicit CoT (question alone) | 85.4% | — |

Agreement on the test split: both correct 1,397; CoT only 310; latent only 53.

By step count and template (latent / explicit CoT):

| group | latent | CoT | note |
|---|---|---|---|
| 2-step | 0.852 | 0.972 | |
| 3-step | 0.598 | 0.735 | |
| gain_lose (a+b−c) | 0.940 | 0.984 | |
| share_left (a·b+c) | 0.996 | 0.992 | latent ≥ CoT |
| hours_pay (a·(b+c)) | 0.920 | 0.944 | |
| savings (a·b+c−d) | 0.768 | 0.832 | |
| trips (a·b·c−d) | 0.588 | 0.656 | |
| boxes_broken (a·b−c) | 0.552 | 0.968 | largest latent gap, 2-step |
| classes ((a+b)·c+d) | 0.524 | 0.804 | |
| profit ((a+b)·c−d) | 0.512 | 0.648 | |

### Reading: BUDGET (preregistered threshold ≥ 50%)

A converged CODI latent path does this task at 72.5%, against 1% for the §90
students after 3,000 from-scratch steps. The §90 STOP was a training-budget failure,
not a task failure, and the §89 exact-match gates were never reachable at that budget.
The latent path's failures are structured and familiar: multiplication-heavy and
three-step templates; the sample latent errors copy a question number (`7*5−4` → 7)
or land within ±10 of the answer on three-step problems. `boxes_broken` (a·b−c) is the
odd one out, a two-step template where the latent path loses 42 points to CoT; it is
the only template whose first operation is a multiplication of two small numbers
followed by a subtraction, which fits the §55 picture of intermediate values being held
in odd latent slots less precisely for products.

### Consequence for the design

The from-scratch student regime is closed at this quota. The one informative design
left is a **warm start**: the official weights unchanged, fine-tuned on the templated
task under `none` / `variance` / `causal` for ≈1,000 steps, with final test exact match
as primary. It starts at 72.5% and the question becomes whether either norm-matched
subspace target helps or hurts a competent student's fine-tuning. §85 is the caveat
(norm-matched supervision of a converged student was inert on GSM8K); here the
distillation target is the explicit-CoT decision state, which differs from the latent
state even at the checkpoint, so the term is not zero at step 0. Cost ≈ 3 h for three
seeds; ceiling effects on the easy templates are likely, so the per-template breakdown
should be preregistered as the secondary outcome. Whether to spend the quota on it is
a separate decision; the negative result of §83/§86–§90 stands without it.

## 93. Standing correction: the selector comparison is inconclusive and must not be claimed

Across §87, §88 and §90 the causal-versus-variance NLL difference was +0.027
(CI excludes 0), +0.008 (covers 0) and −0.012 (excludes 0, opposite sign). Relevance
tied causal in both GSM8K seeds. Exact match never left the floor in any run. No
statement of the form "intervention- or relevance-selected targets beat
variance-selected targets" is supported by this repository's data, and any write-up
must present the comparison as inconclusive with that table.

What is supported (3/3 runs, tight intervals): norm-matched distillation of a
from-scratch CODI student toward any low-rank subspace of the teacher's decision
state raises answer NLL at fixed steps relative to answer cross-entropy alone.

A decisive selector test needs, simultaneously, a student trained to non-trivial
accuracy and a teacher on which the selectors diverge. The GSM8K runs had divergent
selectors but students at the floor; the templated run had a learnable task (§92:
official latent path 72.5%) but selectors sharing 10 of 12 directions. A warm start
from the official weights does not satisfy the first requirement in a useful way:
the target is the decision state CODI's own loss already matched, so the term starts
near converged (§85). The remaining path is a from-scratch student trained to
competence on a task with divergent selectors, a multi-day GPU budget outside this
project's quota. The negative result stands without it.

## 94. Preregistered: recovery test of distillation targets on the real checkpoint (60 GPU-hours, two accounts)

### Question

§93 states what a decisive selector test needs: a student in the measurable-accuracy
regime whose distillation term is far from converged, on a teacher where the
selectors diverge. From-scratch students cannot reach that regime at this quota
(§90, §92). This experiment gets there by **removing one piece of the official
checkpoint's competence and measuring which target restores it**: the projector, the
two-layer module that turns each latent thought into the next input embedding, is
re-initialised; the LoRA adapters, embeddings and readout are untouched. The student
keeps the arithmetic skill but cannot write its thoughts, so GSM8K accuracy falls from
≈43% toward the no-thought baseline, and the distance between its latent decision
state and the teacher's explicit-CoT decision state is large again. Fine-tuning then
recovers accuracy in the hundreds of steps, and the question becomes which target,
if any, recovers it faster and further. This is the continued-training regime of a
latent reasoner, not learning from scratch; the claim is scoped to it.

Contract `official_codi_recovery_subspace_distillation_v1`. Code path: the §86 module
(teacher decision-state PCA, selectors, norm-matched smooth-L1 distillation) with
three additions: `reset_projector` (projector only), `scale_lora_b` (second damage
mode), and a per-step record of the cosine between the answer-CE gradient and the
distillation gradient, plus an `auxiliary_multiplier` on the norm-matched term.

### Data and teacher side

GSM8k-Aug equation-only, same `DATA_SEED` 20260923 and the same `sample_splits` order
as §86, so fit / select / validate (2,048 each) are the §86 splits and the selectors
should reproduce §86's rank-12 sets; train = steps × 16 rows drawn next; selection =
256 held-out GSM8k-Aug rows for the learning curve. Test = the 1,319 GSM8K test
questions, read once per trained model. Rank rule as amended in §86 (gap ≥ 0.05,
causal retention ≥ 0.5, maximise gap × retention over {8, 12, 16}).

### Go/no-go, before any seed is spent (≈1 h)

1. **Headroom.** Projector-reset model's selection-split exact match ≤ 30%.
2. **Selector divergence.** At the chosen rank, causal and variance share at most 8 of
   12 PCs (Jaccard ≤ 0.5). The templated teacher failed this (§90: 10 of 12); if GSM8K
   fails it, the selector question is moot on this teacher and the run stops.
3. **Term not converged.** Mean distillation loss of the variance and causal targets on
   256 fit rows at the reset checkpoint ≥ 2× its value at the official checkpoint.
4. **Recovery pilot.** One `none` run, seed 0 (not counted), 2,000 steps, curve every
   100 on the selection split. Step budget for all arms = 1,000 if the pilot reaches
   30% by step 1,000, else 2,000 if by 2,000, else STOP. The pilot's curve is reported.

### Training

Projector re-initialised per seed (same generator as §86's `reinitialize_student`,
projector part only). AdamW, LoRA parameters 1e-4, projector 5e-4 (fresh module),
warmup 50, cosine to 0 over the step budget, weight decay 0.1, clip 2.0, batch 16 as
2 × 8 exact accumulation. Distillation: smooth-L1 on the selected teacher-PCA
coordinates of the student's latent decision state against the teacher's explicit-CoT
decision state, scaled by teacher coordinate std, gradient norm-matched to the CE
gradient. Data order and reset are functions of the seed, so arms are paired by seed.

### Stages and budget (≈30 min per run at 1.1 s/step for 1,000 steps + 1,319 generations)

| stage | damage | arms | seeds | runs | hours | account |
|---|---|---|---|---|---|---|
| 1 primary | projector reset | none, full, variance, relevance, causal, random | 1–5 | 30 | ≈15 | A: 1–3, B: 4–5 |
| 2 weight robustness | projector reset | variance ×0.3, variance ×3, causal ×0.3, causal ×3 | 1–3 | 12 | ≈6 | A |
| 3 second damage | LoRA-B × 0.5 | none, variance, causal, random | 1–3 | 12 | ≈6 | B |

≈27 h of the 60 available; the remainder is margin for failures and a 2,000-step
budget if the pilot requires it (which doubles stage costs to ≈50 h, still inside).

### Outcomes and gates (paired bootstrap over the 1,319 test questions, seed-mean correctness)

Primary: GSM8K test exact match at the final step.

- **R0** sanity: `none` final test EM ≥ 30% (recovery happened).
- **S1** `full − none` > 0 (does any distillation help recovery?).
- **H1** `causal − variance` lower bound > 0. **H2** `causal − relevance`. **H3** `causal − random`.
- `variance − none`, `causal − none` two-sided (does a target hurt recovery, as it hurt learning in §86–§90?).
- **Headline** = H1 ∧ H3 → `CONFIRMED`. If H1's interval covers 0 with width ≤ 3 points → `NULL: selector does not matter in the recovery regime`. Otherwise `PARTIAL` naming the survivors.
- Stage 2: the sign of `causal − variance` at ×0.3 and ×3; a headline that flips sign with the weight is reported as weight-dependent, not confirmed.
- Stage 3: the sign of `causal − variance` and of `variance − none` under LoRA-B damage.
- Secondary: steps to 30% selection EM; test NLL; mean gradient cosine (CE vs distillation) per arm, reported as the mechanism behind any tax.

### What this can and cannot say

It can say whether, for a latent reasoner that must recover a lost component under
continued training, an intervention-selected decision-state target transfers better,
worse or the same as a variance-selected one, with five seeds on the real task and
1,319 paired questions (minimum detectable difference ≈ 2 points). It cannot say
anything about learning from scratch; §93 stands for that regime. If go/no-go 2 fails
the selector claim is undecidable on this teacher and the write-up says so.

## 95. §94 go/no-go: three of four passed; the headroom threshold was mis-scaled (amendment)

First preliminary run 2026-09-24 (code `87f4e70`, pin `1d39f6a`), projector damage:

| check | measured | rule | result |
|---|---|---|---|
| selectors distinguishable | rank 12 chosen (gap 0.163, retention 0.543) | rank rule | pass |
| selector divergence | causal `[5,6,7,9,10,11,12,13,14,15,17,19]` vs variance `[0..11]`: 6 shared | ≤ 8 shared | pass |
| term not converged | causal 0.212 → 0.508 (2.4×), variance 0.160 → 0.330 (2.1×), full 0.062 → 0.157 | ≥ 2× | pass |
| headroom | official 0.820 → damaged **0.504** on the selection split | damaged ≤ 0.30 | **fail** |

On GSM8K the selectors diverge properly (unlike the templated teacher, §90): the causal
set skips PCs 0–4 entirely and reaches into PCs 12–19; relevance overlaps causal on 8
of 12 and adds two tail PCs (760, 767).

**Why the headroom check failed.** The 30% ceiling in §94 was written on the GSM8K-test
scale (official ≈ 43%) but is evaluated on the selection split, which is 256 held-out
GSM8k-Aug *training-distribution* rows where the official model scores 82%. A reset
projector removes 32 points there, which is ample room; the absolute ceiling was the
wrong instrument. Recorded as a scaling error in the preregistration, not a property
of the damage.

**Incidental finding worth keeping.** With the projector re-initialised, i.e. six
latent slots fed by a random LayerNormed MLP of the previous state, the LoRA-adapted
GPT-2 still answers 50% of training-distribution problems. Roughly 32 of the official
model's 82 points on this split depend on the thoughts being written correctly.

### Amendment (before any counted seed; nothing trained)

All recovery quantities are now relative to the measured gap `official − damaged` on
the selection split, computed in the go/no-go and stored in `preliminary.json`:

- **Headroom:** `official − damaged ≥ 0.20` (measured: 0.316).
- **Recovery threshold** `= damaged + 0.5 × (official − damaged)` (measured: ≈ 0.66).
  The pilot's step rule (1,000 / 2,000 / STOP) and the per-run steps-to-threshold
  secondary use this threshold instead of the absolute 30%.
- **R0:** the `none` arm's final selection-split exact match, averaged over seeds,
  reaches the recovery threshold.

The checks are recomputed from the stored measurements on every run, so the first
run's teacher cache and selectors are reused when its output is attached. Gates on the
1,319-question test set, arms, seeds, budgets and claims are unchanged.

### §95 addendum: go/no-go passed under the amended rule; pilot fixes the budget at 2,000 steps

Second preliminary run 2026-09-24 (code `60068d6`). All four checks pass (gap 0.316,
recovery threshold 0.662). Pilot (`none`, seed 0, 2,000 steps, projector reset):
selection-split exact match 0.27 at step 100, 0.43 at step 1,000, crosses the
threshold at **step 1,300** (0.685), plateaus at ≈0.72 from step 1,600 (official
0.82). GSM8K test exact match after 2,000 steps: **32.4%** (428/1,319; official ≈43%),
test NLL 1.61. Recovery is a phase transition between steps 1,000 and 1,300 rather
than a gradual climb. Step budget for all counted runs = **2,000** (≈50 min per run;
stages ≈25 h on account A and ≈21 h on B). Training begins from this output's teacher
cache, selectors and pilot.

## 96. §94 pilot is bimodal across accounts: projector reset replaced by calibrated projector noise (amendment)

The second account ran the identical preliminary (runner unchanged between `60068d6`
and `ae8ed41`; same seed 0, same reset, same data; go/no-go numbers identical to the
digit: 0.820 / 0.504, term ratios equal). Its `none` pilot did **not** recover:
selection-split exact match hovered at 0.30–0.37 for all 2,000 steps (0.36 at the
end) and GSM8K test exact match was **13.9%** (184/1,319), against 0.72 / 32.4% on the
first account.

| pilot (none, seed 0, 2,000 steps) | selection EM at 1,000 / 2,000 | test EM |
|---|---|---|
| account A | 0.43 / 0.72 | 32.4% |
| account B | 0.33 / 0.36 | 13.9% |

Same code, same seed, opposite outcome: the only difference is GPU numerics (kernel
nondeterminism, possibly a different GPU model). Recovery from a fully re-initialised
projector is a phase transition (§95 addendum) that can fail to fire within the
budget, and whether it fires is decided by noise below the seed. That makes the
projector-reset regime unusable as a primary: with five seeds, arm differences would
be swamped by which runs happened to transition. Recorded as an incidental finding
in its own right: a CODI student whose thought-writer is destroyed sits on a plateau
at ≈0.35 (train-distribution) / ≈0.14 (GSM8K) and escapes it stochastically.

### Amendment (before any counted seed; nothing trained)

- **Primary damage mode becomes `projector_noise`:** each projector `Linear` weight
  receives `W ← W + σ · std(W) · N(0, 1)` (seeded per run; biases and LayerNorm
  untouched). The model stays in its basin and recovery should be gradual. **σ is
  calibrated in the go/no-go**, not chosen by hand: over σ ∈ {0.25, 0.5, 1.0, 2.0}
  the smallest σ whose selection-split gap is ≥ 0.20 is taken (sweep recorded); if
  none qualifies the headroom check fails and the run stops.
- **Two pilot seeds** (0 and 100) instead of one. The step budget is 1,000 if *both*
  pilots cross the recovery threshold by step 1,000, 2,000 if both cross by 2,000,
  otherwise STOP. A pair that disagrees is itself a STOP, which is the bimodality
  check this section shows is necessary.
- Stage 2 (weights) uses the same `projector_noise` damage and σ; stage 3 keeps
  `lora_half`. `projector` (full reset) remains available as a non-default mode.
- Everything else (arms, seeds, learning rates, gates, claims, 1,319-question test)
  is unchanged.

Cost of the new preliminary: σ sweep ≈ 5 min plus two pilots ≈ 1.7 h, once, on one
account; the second account reuses the published output.

### §96 addendum: third reset pilot pair confirms the bimodality; noise mode not yet run

A further preliminary on 2026-09-25 ran the `034cd69` runner but with the previous
notebook's stage table, i.e. still `--damage projector`. Two pilots: seed 0 stalled
again (selection EM ≈ 0.34 throughout, test **13.8%**); seed 100 partly recovered
(test **28.7%**) without crossing the selection threshold. Across three seed-0 runs of
the reset regime the outcomes are 32.4%, 13.9%, 13.8%; the two-pilot rule stopped the
run as designed. The `projector_noise` mode has not yet been exercised; it requires
the notebook file at `034cd69`, whose stage table maps `primary` to `projector_noise`.

## 97. §96 go/no-go for `projector_noise`: σ calibrated at 2.0; term-ratio floor lowered to 1.5 (amendment)

First `projector_noise` preliminary, 2026-09-25 (code `034cd69`). Sigma sweep on the
selection split (official 0.820):

| σ | selection EM | gap |
|---|---|---|
| 0.25 | 0.816 | 0.004 |
| 0.5 | 0.813 | 0.008 |
| 1.0 | 0.793 | 0.027 |
| 2.0 | 0.531 | 0.289 |

The projector is robust to weight noise up to σ ≈ 1 and gives way sharply after; σ = 2.0
is the calibrated value (gap 0.289, recovery threshold 0.676). Selectors unchanged
(rank 12, 6 shared PCs). Term losses official → damaged: causal 0.212 → 0.439 (2.07×),
variance 0.160 → 0.295 (**1.84×**), relevance 0.183 → 0.376 (2.05×), random 0.113 →
0.241 (2.13×), full 0.062 → 0.135 (2.18×). Headroom, distinguishability and
divergence pass; `term_not_converged` fails on the variance ratio alone, 0.16 short of
the 2.0 floor.

**Amendment, made after seeing the value and recorded as such.** The 2.0 floor in §94
was set with no reference measurement; its purpose is to exclude the §85 situation
where the term is already at its floor (ratio ≈ 1). An 84% rise in the variance term
is not that situation. The floor becomes **1.5×** for the variance and causal targets.
No other rule changes. The two pilots (seeds 0 and 100) still have to agree before any
seed counts, which is the check that matters for this regime.

## 98. §97 pilots: GO at 1,000 steps; repair is fast, so a dense early secondary is added

Preliminary 2026-09-25 (code `9e78741`), `projector_noise` at σ = 2.0. All four checks
pass (term ratios: causal 2.07×, variance 1.84×, both above the 1.5 floor). Pilots:

| pilot (none) | selection EM at step 100 | at step 2,000 | GSM8K test EM | test NLL |
|---|---|---|---|---|
| seed 0 | ≈0.68 | ≈0.77 | 40.2% (530) | 1.545 |
| seed 100 | ≈0.74 | ≈0.78 | 39.2% (517) | 1.538 |

Both pilots crossed the recovery threshold (0.676) at step 100, the first measurement,
so the preregistered rule sets the budget at **1,000 steps**. The two pilots agree
closely, unlike the reset (§96): noise damage is not bimodal.

### Reading

- **Repair is fast.** Most of the 29 lost selection points return within 100 steps; the
  curve then creeps from ≈0.74 to ≈0.78 and plateaus below the official 0.82. On GSM8K
  test the repaired `none` student sits ≈3–4 points under the official 43.4%.
- **What the primary therefore measures.** Final GSM8K exact match after 1,000 steps
  compares arms on the plateau: whether a copying target lifts a lightly damaged
  student toward the teacher-consistent official solution, or pulls it further away.
  There is room in both directions (the `none` arm is 3–4 points under official and
  the MDE is ≈2 points), but a large positive effect is capped near the official
  accuracy. A NULL is therefore a plausible outcome and would be informative.
- **The `steps_to_threshold` secondary is uninformative**: every run will cross at the
  first curve point. The repair phase sits inside the first 100 steps and the curve
  (every 100 steps) cannot resolve it.

### Addition (secondary only; primary, arms, seeds, budget and gates unchanged)

Every 10 steps for the first 200, and once at step 0 immediately after damage, each run
records the teacher-forced answer NLL on the 256-row selection split (no generation) and
the student's distance from the teacher in **every** arm's subspace (causal, variance,
relevance, random, full) on 256 held-out fit rows. This makes the repair phase visible,
and makes distance-in-the-causal-directions comparable across arms, including arms not
trained on it. Cost ≈ 2 minutes per run. Reported as seed-mean curves, not gated.

Budget at 1,000 steps: ≈ 28–30 minutes per run; primary 30 runs ≈ 15 h (account A
seeds 1–3 ≈ 9 h, account B seeds 4–5 ≈ 6 h), weights 12 runs ≈ 6 h, `lora_half` 12 runs
plus its own preliminary ≈ 8 h.

## 99. Interim, §94 primary seeds 1–3 (account A): copying helps repair; the full state is best; causal beats variance only

Run 2026-09-25/26, code `b44e288`, `projector_noise` σ = 2.0, 1,000 steps, 18 runs of
≈26 min. Seeds 4–5 (account B) outstanding; this is **not** the preregistered read,
which requires all five seeds.

### GSM8K test exact match (1,319 questions)

| arm | seed 1 | seed 2 | seed 3 | mean | test NLL | mean grad cosine |
|---|---|---|---|---|---|---|
| none | 38.44 | 39.42 | 37.83 | 38.56 | 1.571 | — |
| full | 40.56 | 40.71 | 39.95 | **40.41** | 1.571 | 0.402 |
| causal | 40.56 | 40.18 | 39.04 | 39.93 | 1.600 | 0.309 |
| relevance | 39.95 | 40.33 | 38.67 | 39.65 | 1.622 | 0.325 |
| random | 38.82 | 40.11 | 38.67 | 39.20 | 1.476 | 0.162 |
| variance | 38.51 | 39.58 | 38.82 | 38.97 | 1.542 | 0.132 |

Official checkpoint 43.4%. Paired bootstrap over questions on seed-mean correctness:

| comparison | mean | 95% CI | per-seed differences |
|---|---|---|---|
| full − none (S1) | +1.84 | [+0.91, +2.75] | +2.12, +1.29, +2.12 |
| causal − none | +1.36 | [+0.53, +2.20] | +2.12, +0.76, +1.21 |
| causal − variance (H1) | +0.96 | [+0.13, +1.82] | +2.05, +0.61, +0.23 |
| causal − random (H3) | +0.73 | [−0.15, +1.62] | +1.74, +0.08, +0.38 |
| causal − relevance (H2) | +0.28 | [−0.51, +1.09] | +0.61, −0.15, +0.38 |
| variance − none | +0.40 | [−0.45, +1.29] | +0.08, +0.15, +0.99 |
| full − causal (not preregistered) | +0.48 | not computed | 0.00, +0.53, +0.91 |

Interim runner verdict: **PARTIAL** (H1 passes, H3 does not). R0 passed (none final
selection 0.772 against threshold 0.676).

### Reading (interim)

1. **The from-scratch sign reverses in repair.** In §86–§90 every copying target slowed
   learning. Here every copying target beats `none` in every one of the three seeds,
   by +0.4 (variance) to +1.8 points (full). Copying the teacher's decision state helps
   a competent student recover; it hurt a student that could not yet do the task.
2. **The full state is the strongest target**, ≥ causal in all three seeds. The strong
   form of the hypothesis, that copying only the answer-deciding directions beats
   copying everything, is not supported at this n.
3. **Among 12-direction targets, answer-directed beats loud.** Causal beats variance
   (H1, all seeds positive). Causal and relevance are tied, as in §88. Causal versus
   random is positive in every seed but its interval crosses zero.
4. **The benefit tracks gradient alignment.** Across the five copying arms, the mean
   cosine between the copying gradient and the answer gradient orders the accuracy
   gains almost exactly (Pearson 0.96, Spearman 0.90, n = 5 arms): full 0.40, relevance
   0.32, causal 0.31, random 0.16, variance 0.13. Variance-target gradients are the
   least aligned with the answer, as §94 predicted. Descriptive, five points.
5. **Teacher-forced NLL dissociates from exact match.** Random and variance have the
   lowest test NLL and near-lowest accuracy; causal and relevance raise NLL while
   raising accuracy. The primary is exact match; NLL is not a proxy for it here.
6. **Early curves.** The full target reaches the smallest distance from the teacher in
   both the causal and the variance directions. Training on the causal target *raises*
   the distance in the variance directions above the `none` arm; the random target
   raises both distances. Repair of selection NLL is similar across arms in the first
   200 steps, full slightly fastest.

### Caveats

- The bootstrap resamples questions, not seeds. Between-seed spread of `none` (1.6
  points) is comparable to the arm effects, so per-seed sign consistency is reported
  alongside and is the more conservative read with three seeds.
- Effects are about 1 point, below the ≈2-point planning MDE; seeds 4–5 decide H3.
- `full − causal` was not a preregistered comparison and is descriptive only.

## 100. Completed §94 primary, five seeds: PARTIAL. Copying helps repair; the full state is best; the benefit tracks gradient alignment

Seeds 4–5 (account B, code `b44e288`) completed 2026-09-26 and were pooled with seeds
1–3 (§99). Thirty runs, `projector_noise` σ = 2.0, 1,000 steps, one read of the 1,319
GSM8K test questions per run. This is the preregistered read.

### GSM8K test exact match

| arm | mean (5 seeds) | seed SD | gain over none | seeds with gain > 0 | test NLL | grad cosine |
|---|---|---|---|---|---|---|
| none | 38.48 | 0.64 | — | — | 1.578 | — |
| **full** | **40.23** | 0.57 | +1.74 | 5/5 | 1.578 | 0.400 |
| causal | 39.85 | 0.71 | +1.36 | 5/5 | 1.597 | 0.311 |
| relevance | 39.74 | 0.67 | +1.26 | 5/5 | 1.625 | 0.330 |
| random | 39.41 | 0.79 | +0.92 | 5/5 | 1.481 | 0.163 |
| variance | 39.15 | 0.59 | +0.67 | 5/5 | 1.542 | 0.128 |

Official checkpoint 43.4%. Paired bootstrap over questions on seed-mean correctness:

| gate | comparison | mean | 95% CI | seeds > 0 | result |
|---|---|---|---|---|---|
| R0 | none final selection EM ≥ 0.676 | 0.771 | — | — | pass |
| S1 | full − none | +1.74 | [+0.99, +2.52] | 5/5 | **pass** |
| H1 | causal − variance | +0.70 | [+0.05, +1.38] | 5/5 | **pass** |
| H2 | causal − relevance | +0.11 | [−0.52, +0.74] | 3/5 | fail |
| H3 | causal − random | +0.44 | [−0.26, +1.12] | 4/5 | fail |
| — | causal − none | +1.36 | [+0.64, +2.08] | 5/5 | positive |
| — | variance − none | +0.67 | [−0.09, +1.43] | 5/5 | covers 0 |
| — | variance − random | −0.26 | [−0.89, +0.39] | 1/5 | covers 0 |

**Verdict: PARTIAL** (H1 ∧ ¬H3), exactly as preregistered. Descriptive, not
preregistered: full − causal +0.38 (4/5 seeds), full − relevance +0.49 (4/5).

### What is established (five seeds, one model, recovery regime)

1. **Distillation toward the teacher's decision state helps a damaged competent
   student.** Every target beats plain fine-tuning in every seed. This is the sign
   reversal from §86–§90, where the same targets slowed a from-scratch student.
2. **The full decision state is the best target.** CODI's own choice. The strong
   hypothesis, that copying only the answer-deciding directions beats copying
   everything, is rejected at this budget.
3. **Variance selection is the worst target** and is not distinguishable from twelve
   random directions (variance − random −0.26, 1/5 seeds). The LoRi-style rule has no
   support here; §40's "inert loud directions" carries into distillation.
4. **Answer-directed selection beats variance selection** (H1, 5/5 seeds), and causal
   and relevance are tied (H2), for the reason given in §93's follow-up discussion: at
   the readout layer, intervention and gradient attribution select the same object.
   Causal does not clear random (H3), so the claim is "not variance", not "causal".
5. **The benefit of a target is predicted by the alignment of its gradient with the
   answer gradient.** Across the five copying arms, Pearson 0.97 / Spearman 0.90
   between mean cosine and accuracy gain (n = 5 arms, descriptive). Ordering: full
   0.40 > relevance 0.33 > causal 0.31 > random 0.16 > variance 0.13.
6. **Teacher-forced NLL dissociates from exact match** (random and variance have the
   lowest NLL and the smallest gains). NLL is not a usable proxy for this outcome.
7. **Early repair curves (10-step resolution, 5 seeds).** The full target reduces the
   student's distance from the teacher fastest in both the causal and the variance
   subspaces. Training on the causal target *raises* the distance in the variance
   directions above `none`; random raises both. Low-rank copying is local.

### Bounds

Effects are 0.7–1.7 points with a seed SD of 0.6–0.8, so the question-level intervals
understate seed-level uncertainty; the per-seed sign counts are the conservative read
and agree with the intervals on every gate. One model (CODI GPT-2), one task (GSM8K),
one damage mode, one distillation weight; stages 2 (weights) and 3 (LoRA-half) are the
robustness checks and remain to run. Final weights were not saved, so no out-of-
distribution read is possible for these thirty runs.

### Decision

> The decision-state selector question is answered for this checkpoint: full > answer-
> directed (causal ≈ relevance) > random ≈ variance, with a gradient-alignment
> mechanism. Run stage 2 (weights) to test whether the ordering survives ×0.3 and ×3
> pressure. For the second account, replace stage 3 (LoRA-half) with the trajectory-
> level test if a genuinely causal selector is wanted (§93 discussion); otherwise run
> stage 3 as planned. Add final-weight saving before either, so the remaining runs can
> be read on SVAMP / GSM-Hard / MultiArith later.

### §100 addendum: per-question analysis of the 30 runs — full wins by breaking less, not by repairing more

No GPU. `scripts/analyze_recovery_per_question.py` re-scores every run's stored test
outputs with `official_answers_match` (arm means reproduce the summary exactly) and
pairs each arm with the `none` run of the same seed (same damage, same data order).

**Questions by plain-training outcome across the five seeds:** always right 392
(29.7%), unstable 254 (19.3%), always wrong 673 (51.0%).

**Where each target's gain over `none` comes from** (points of test accuracy):

| arm | total | always right | unstable | always wrong |
|---|---|---|---|---|
| full | +1.74 | −0.30 | **+1.06** | +0.99 |
| causal | +1.36 | −0.36 | +0.64 | **+1.09** |
| relevance | +1.26 | −0.39 | +0.62 | +1.03 |
| random | +0.92 | −0.50 | +0.50 | +0.92 |
| variance | +0.67 | −0.59 | +0.42 | +0.83 |

**Paired flips per seed** (none wrong → arm right = repair; none right → arm wrong = break):

| arm | repairs | breaks | net |
|---|---|---|---|
| full | 59.6 | **36.6** | +23.0 |
| causal | 59.0 | 41.0 | +18.0 |
| relevance | 57.0 | 40.4 | +16.6 |
| random | 53.8 | 41.6 | +12.2 |
| variance | 50.8 | 42.0 | +8.8 |

### Reading

1. **Full and causal repair the same number of questions (59.6 vs 59.0 per seed).** On the
   673 questions plain training never solves, causal's gain (+1.09) matches full's
   (+0.99). The answer-directed 12 directions carry the *teaching* signal as well as
   the whole state does.
2. **Full's whole advantage is fewer breaks** (36.6 vs 41.0 per seed) and it lands on
   the 254 *unstable* questions (+1.06 vs +0.64). Copying the remaining 756 directions
   does not teach; it anchors, keeping marginal questions from drifting during repair.
   This matches the early curves (§100 item 7): training on the causal target lets the
   student drift away from the teacher in the directions it is not trained on, and the
   drift costs borderline questions.
3. **The repair sets are not nested.** Only 59–63% of any low-rank target's repairs are
   also repaired by full in the same seed; each arm repairs 19–24 questions per seed
   that full does not, and full repairs 24–27 that the arm does not. Overlaps are far
   above independence (Jaccard 0.35–0.46 vs 0.03–0.04 expected) but no target is a
   subset of another. There is no distinct set that "only full can fix": full's
   seed-mean gain exceeds every low-rank target's by ≥ 0.4 on just 5 of 1,319 questions.
4. **Variance and random are interchangeable.** Their repair sets overlap no more with
   each other (Jaccard 0.37) than with the other arms, they repair the fewest questions
   and break the most, and their gains on always-wrong questions are the smallest.
5. **Most flips are seed-specific.** Only 14–22 questions per arm are repaired in ≥ 3 of
   5 seeds; ~78% of per-seed repairs are one-off. Two `none` runs with different seeds
   disagree on 120 questions; an arm and its same-seed `none` disagree on 93–100. The
   damage-and-data seed moves more questions than the target does.

### Consequence for the claim and for stage 2

The mechanism splits into two components: an **answer-directed component** (the 12
causal/relevance directions), which repairs the never-solved questions as well as the
full state, and an **anchoring component** (everything else), which prevents breaks on
marginal questions. Variance directions provide neither. This predicts that the ×3
copying-pressure arms in stage 2 will reduce breaks for causal (stronger anchoring in
its 12 directions) without adding repairs, and that ×0.3 will lose anchoring first.
It also motivates a two-term target (answer-directed at full pressure plus a weak
full-state anchor) as the natural follow-up if stage 2 behaves as predicted; that
would be preregistered separately.

### §100 addendum 2: relevance comparisons not gated by the runner (paired bootstrap, five seeds)

| comparison | mean | 95% CI | seeds > 0 |
|---|---|---|---|
| relevance − variance | +0.59 | [−0.11, +1.30] | 4/5 |
| relevance − random | +0.33 | [−0.30, +0.99] | 3/5 |
| full − relevance | +0.49 | [−0.14, +1.14] | 4/5 |
| full − causal | +0.38 | [−0.26, +1.02] | 4/5 |

Only `causal − variance` (+0.70, [+0.05, +1.38], 5/5) clears zero among the
subspace-selector contrasts. The gradient-scored (relevance) selector does not
separately clear variance or random at five seeds. Any statement that "relevance
beats variance" or "relevance beats causal" is unsupported; the supported statement
is that the two answer-directed selectors are indistinguishable from each other and
that the intervention-selected one, and only it, clears variance.

## 101. Preregistered: patch-selected two-term distillation (teaching set by transfer patching, anchor set by breakage patching)

Designed after the §100 primary and its per-question addendum, and stated as such.
Contract `official_codi_patch_selected_distillation_v1`. Same repair regime as §94–§98
(`projector_noise` σ = 2.0, 1,000 steps, seeds 1–3, batch 16 as 2 × 8, LoRA 1e-4 /
projector 5e-4, warmup 50, cosine, norm-matched terms), same splits, same teacher
cache and PCA, same 1,319-question test read once per run. Seeds 1–3 fix the damage
and data order, so every new arm is **paired with the §100 runs of the same seed**
(`none`, `full`, `causal`, `relevance`), whose per-question correctness is read from the
published primary output. No baseline is retrained.

### Why interventions can beat a gradient score here

§100 showed that at the decision state, teacher-side intervention and gradient
attribution select the same directions (causal ≈ relevance) and that the full
state's advantage over both is fewer breaks on unstable questions, not more
repairs. Both new selectors use the *student's* state, which no teacher-side score
can see, and both measure a nonlinear transfer effect through the readout rather than
a first-order sensitivity.

- **Teaching set (transfer patching).** For each candidate subspace S among the first
  128 teacher PCs, patch the teacher's coordinates into the damaged student's
  decision state, `h' = s + V_S V_Sᵀ (t − s)`, and read out. Greedy forward selection
  by (patched accuracy, patched margin) to rank 12. This asks "which teacher
  coordinates, copied into this student, fix its answers", the question distillation
  actually poses.
- **Anchor set (breakage patching).** With `s₀` the official (undamaged) model's own
  latent-path state, patch the damaged student's drift into it, `h' = s₀ + V_S V_Sᵀ (s
  − s₀)`, and count healthy answers that break. Greedy selection to rank 24 over the
  same candidates *excluding* the teaching set, maximising breakage. These are the
  directions in which the damage drift costs answers, i.e. the anchoring component
  §100's addendum identified. (Regime note: `s₀` exists only in repair; the from-
  scratch analogue would use the teacher as reference.)
- **Loss.** Answer CE + smooth-L1 on the teaching coordinates, norm-matched to CE at
  ×1.0, + smooth-L1 on the anchor coordinates, norm-matched at ×0.3. Both targets are
  the teacher's coordinates (the student copies the teacher; the anchor set only
  chooses *where* the weak copying goes).
- **Adaptive variant.** Every 250 steps the student's states on 1,024 select rows are
  recomputed and both sets re-selected; the sets' drift is recorded.

### Arms (3 seeds each, ≈26 min per run)

| arm | teaching set | anchor set | re-selection |
|---|---|---|---|
| `patch` | transfer-patch, rank 12 | none | no |
| `patch_anchor` | transfer-patch, rank 12 | breakage-patch, rank 24, ×0.3 | no |
| `patch_anchor_adaptive` | transfer-patch | breakage-patch | every 250 steps |
| `causal_anchor` (control) | §100 causal set | breakage-patch, rank 24, ×0.3 | no |

### Go/no-go (teacher and student side, before training)

1. Shared artefacts and the §98 preliminary are reused; damage passes as before.
2. **Anchor is meaningful:** breakage of the selected anchor set on `s₀` ≥ 2× the mean
   breakage of 20 random 24-direction sets. Otherwise STOP.
3. **Reported, not gated:** Jaccard of the transfer-patch set with the §100 causal
   set. If ≥ 0.75, the `patch` arm is expected to tie `causal` and the experiment is
   about the anchor.

### Gates (paired bootstrap over questions on seed-mean correctness; per-seed signs reported)

- **P1** `patch_anchor − full` > 0. **P2** `patch_anchor − causal` > 0. **P3**
  `patch_anchor − relevance` > 0.
- **P4** `patch − causal` (does the transfer-patch teaching set alone beat teacher
  sufficiency). **P5** `patch_anchor_adaptive − patch_anchor` (does re-selection help).
- **P6** `causal_anchor − causal` (what the anchor adds to the old teaching set).
- **Secondary, predicted in advance from the §100 addendum:** per seed against
  `none`, `patch_anchor` repairs ≥ 59 and breaks < 36.6 (full's figure).
- Claims: `CONFIRMED` if P1 ∧ P2 ∧ P3 with 3/3 seeds positive on each; `ANCHOR` if P6
  passes and P1 fails (anchoring helps but does not beat full); `TIE` if all cover
  zero within 3 points; otherwise `PARTIAL` naming survivors.

### Budget and bounds

12 runs ≈ 5.5 h on one account. Three seeds; MDE per seed ≈ 2.5 points, so the
per-seed sign counts and the repair/break decomposition are the informative reads
and the question-level intervals are secondary. One model, one damage mode, one
anchor weight (0.3) and one anchor rank (24), both fixed before the run.

## 102. Completed §101: TIE. Student-side patch selection does not beat teacher-side selection; the breakage anchor does not help

Run 2026-09-26/27, code `23bf36b`, seeds 1–3, 12 runs, paired with the §100 runs of the
same seeds via the published primary output.

### Selection (seed 1, step 0)

- Transfer-patch teaching set `[7,8,9,11,13,14,15,16,17,18,19,20]` vs §100 causal set
  `[5,6,7,9,10,11,12,13,14,15,17,19]`: Jaccard 0.50 (8 shared). Patching the teaching
  set into the damaged student raised its pool first-token accuracy 0.510 → 0.777.
- Breakage-patch anchor (24, teaching set excluded) `[0,4,6,12,21,22,25,28,31,32,45,47,
  48,54,55,64,67,70,74,96,98,101,111,113]`: breakage 0.079 vs 0.022 for random sets
  (ratio 3.6; go/no-go passed). Note that it contains PCs 0 and 4, loud directions.
- Adaptive re-selection was unstable: Jaccard of the teaching set with its previous
  selection 0.14–0.50 at steps 250/500/750 across seeds.

### GSM8K test exact match (seeds 1–3; reference arms from §100)

| arm | seed 1 | seed 2 | seed 3 | mean | repairs / breaks per seed vs none |
|---|---|---|---|---|---|
| none | 38.44 | 39.42 | 37.83 | 38.56 | — |
| full | 40.56 | 40.71 | 39.95 | **40.41** | 59.3 / **35.0** |
| causal | 40.56 | 40.18 | 39.04 | 39.93 | 58.3 / 40.3 |
| relevance | 39.95 | 40.33 | 38.67 | 39.65 | 53.3 / 39.0 |
| patch | 39.65 | 40.18 | 38.51 | 39.45 | 53.0 / 41.3 |
| patch_anchor | 39.73 | 40.64 | 39.27 | 39.88 | 55.0 / 37.7 |
| patch_anchor_adaptive | 40.56 | 39.95 | 39.20 | 39.90 | 59.0 / 41.3 |
| causal_anchor | 39.73 | 39.42 | 38.82 | 39.32 | 51.0 / 41.0 |

| gate | comparison | mean | 95% CI | per seed |
|---|---|---|---|---|
| P1 | patch_anchor − full | −0.53 | [−1.34, +0.28] | −0.83, −0.08, −0.68 |
| P2 | patch_anchor − causal | −0.05 | [−0.86, +0.78] | −0.83, +0.45, +0.23 |
| P3 | patch_anchor − relevance | +0.23 | [−0.56, +1.04] | −0.23, +0.30, +0.61 |
| P4 | patch − causal | −0.48 | [−1.24, +0.28] | −0.91, 0.00, −0.53 |
| P5 | adaptive − fixed | +0.03 | [−0.76, +0.83] | +0.83, −0.68, −0.08 |
| P6 | causal_anchor − causal | −0.61 | [−1.42, +0.20] | −0.83, −0.76, −0.23 |
| — | patch_anchor − none | +1.31 | [+0.40, +2.25] | 3/3 |

Predictions failed: `patch_anchor` repairs 55.0 (< 59 predicted) and breaks 37.7 (> 36.6).
Verdict as preregistered: **TIE**.

### Reading

1. **The transfer-patch teaching set is worse than the teacher-sufficiency set** (P4:
   −0.48, 0/3 seeds positive; 53 repairs vs 58). Selecting where the *current* student
   is wrong targets errors that plain training removes within the first 100 steps
   (§98), so the step-0 selection is stale almost immediately; the adaptive variant's
   unstable re-selections (Jaccard 0.14–0.50) say the same thing from the other side.
   "Where the student is wrong now" is not "what the student should learn".
2. **The breakage anchor did not help and hurt the causal set** (P6: −0.61, 3/3 seeds
   negative; repairs 58 → 51). It lowered breaks only for the patch set (41.3 → 37.7)
   and not for the causal set (40.3 → 41.0). Two candidate causes, not separable here:
   (a) a **reference/target mismatch** in the design: the anchor set was chosen by
   drift from the official model's own latent state `s₀`, but the anchor *target* was
   the teacher's explicit-CoT state `t`. In the loud directions the set contains (PCs
   0 and 4), `s₀` and `t` legitimately differ, so the anchor pulled the student toward
   a teacher geometry the healthy student never had, the §86–§90 variance tax in
   miniature; (b) **total pressure**: two norm-matched terms put 1.3× the CE gradient
   norm on copying, against 1.0× for the single-term arms, and the extra pressure may
   itself cost repairs. The untested variant that separates these is a self-anchor to
   `s₀` at the same 0.3 (regime-specific; §101 noted it), or the ×3 weights stage.
3. **Full remains the only target with breaks near 35**; every low-rank target,
   student-selected or teacher-selected, breaks 38–41. The anchoring component of
   the full state is not captured by any 24-direction set chosen this way.
4. **All new arms beat `none`** (patch_anchor +1.31, 3/3), consistent with §100: any
   answer-directed copying helps repair.

### Decision

> Student-side intervention selection at the decision state is closed: it ties or
> loses to teacher-side selection, and the decision-state selector question stays as
> §100 left it (full > answer-directed > random ≈ variance). The anchoring hypothesis
> is not refuted, because the implementation anchored to the wrong reference, but it
> should not be pursued further unless a single self-anchor arm (≈1.3 h) is cheap
> enough to close it. The remaining robustness run for the paper is the weights stage.
> The trajectory-level test remains the only route on which an intervention-selected
> target can differ from a gradient-selected one in principle.

## 103. Preregistered: counterfactually gated distillation (copy only where the copy would fix the answer)

Designed after §100–§102 and stated as such. Contract
`official_codi_gated_distillation_v1`. Same repair regime, splits, teacher cache, PCA,
damage (σ = 2.0), budget (1,000 steps), optimiser and test read as §94–§101; seeds 1–3,
paired with the §100 runs of the same seeds through the published primary output.

### Idea

§100's addendum and §102 agree: every answer-directed target repairs the never-solved
questions about as well as the full state, and the full state wins only by breaking
fewer of the questions plain training already gets right. Breaks come from applying
copying pressure to examples the student already answers correctly. So gate the
copying term per example by an **intervention on the student's own state, computed in
the training step from the forward pass already made**: patch the teacher's
coordinates into the student's decision state in the arm's copying subspace, read out,
and apply the copying loss only to examples whose first answer token flips from wrong
to right under that patch. Examples already right receive no copying pressure;
examples the patch cannot fix receive none either.

The control that keeps the claim honest is an **error gate** that needs no
intervention: copy where the student is currently wrong. If it matches the
counterfactual gate, the intervention adds nothing and the result is example-selective
distillation, not a causal method.

### Arms (3 seeds each, ≈27 min per run, 12 runs ≈ 5.5 h)

| arm | copies | gate (per example, per step) |
|---|---|---|
| `gated_causal` | §100 causal 12 directions | patch of those 12 flips wrong → right |
| `gated_full` | all 768 | patch of the full state flips wrong → right (= student wrong ∧ teacher right) |
| `wrong_causal` (control) | causal 12 | student currently wrong |
| `wrong_full` (control) | all 768 | student currently wrong |

Copying pressure remains norm-matched to the CE gradient per step (equal total pressure
to every earlier arm); gating concentrates it on the gated examples. The gate fraction
is logged every step and reported per curve point. Reference arms `none`, `full`,
`causal`, `relevance` come from §100.

### Gates (paired bootstrap over the 1,319 test questions, per-seed signs reported)

- **G1** `gated_causal − full` > 0. **G2** `gated_full − full` > 0.
- **G3** `gated_causal − wrong_causal` > 0. **G4** `gated_full − wrong_full` > 0
  (does the counterfactual criterion beat the plain error criterion).
- Also reported: each gated arm − `none`, − `causal`; `wrong_full − full`.
- **Secondary, predicted in advance:** per seed against `none`, each gated arm breaks
  < 25 questions (full: 35.0, causal: 40.3) while repairing ≥ 54 (within 5 of its
  ungated counterpart).
- Claims: `CONFIRMED` if (G1 or G2) passes with 3/3 seeds *and* the matching G3/G4
  passes (the intervention matters); `SELECTIVE` if (G1 or G2) passes but the matching
  control comparison covers zero (error gating suffices; positive but not causal);
  `TIE` if every comparison against `full` covers zero within 3 points; else `PARTIAL`.

### Go/no-go

None beyond the inherited preliminary. The gate is cheap and its fraction is reported;
a gate fraction below 5% or above 95% at step 0 is flagged in the summary as
degenerate but does not stop the run.

### Bounds

Three seeds, MDE ≈ 2.5 points per seed; the repair/break decomposition is the sensitive
read. One model, one damage mode, one pressure. If `wrong_full` matches `gated_full`,
the honest claim is selective distillation by student error, which is prior art in
spirit (selective KD by sample), and the write-up says so.

## 104. Completed §103: gating the copying term to the examples it would fix removes the anchoring and makes repair worse

Run 2026-10-03/04, code `ec96cb6`, seeds 1–3, 12 runs, paired with §100. Step-0 gate
fractions on the selection split: gated_causal 0.26, gated_full 0.38, wrong_* 0.49; none
degenerate. Over training the gate fractions fell to ≈0.15 (gated_causal), ≈0.22
(gated_full) and ≈0.28 (wrong_*) as the student repaired itself.

### GSM8K test exact match (seeds 1–3)

| arm | seed 1 | seed 2 | seed 3 | mean | repairs / breaks per seed vs none |
|---|---|---|---|---|---|
| none | 38.44 | 39.42 | 37.83 | 38.56 | — |
| full | 40.56 | 40.71 | 39.95 | **40.41** | 59.3 / **35.0** |
| causal | 40.56 | 40.18 | 39.04 | 39.93 | 58.3 / 40.3 |
| gated_causal | 38.21 | 38.74 | 38.97 | 38.64 | 45.3 / 44.3 |
| wrong_causal | 38.51 | 39.04 | 38.29 | 38.62 | 46.0 / 45.3 |
| wrong_full | 38.44 | 39.27 | 37.83 | 38.51 | 49.3 / 50.0 |
| gated_full | 37.53 | 37.91 | 38.13 | 37.86 | 40.3 / 49.7 |

| comparison | mean | 95% CI | per seed |
|---|---|---|---|
| gated_causal − full (G1) | −1.77 | [−2.65, −0.86] | all negative |
| gated_full − full (G2) | −2.55 | [−3.44, −1.67] | all negative |
| gated_causal − wrong_causal (G3) | +0.03 | [−0.83, +0.86] | tie |
| gated_full − wrong_full (G4) | −0.66 | [−1.47, +0.13] | 2/3 negative |
| gated_causal − causal | −1.29 | [−2.10, −0.51] | all negative |
| wrong_full − full | −1.90 | [−2.76, −1.04] | all negative |
| gated_full − none | −0.71 | [−1.54, +0.15] | 2/3 negative |

Predictions failed in both directions: breaks rose to 44–50 (predicted < 25) and
repairs fell to 40–49 (predicted ≥ 54). Verdict as preregistered: **PARTIAL, no gate
passed**; in substance every gated arm is indistinguishable from `none` and
`gated_full` is below it.

### Reading

1. **The hypothesis behind §101–§103 is falsified.** Breaks are not caused by copying
   pressure on already-correct examples. Removing that pressure *increased* breaks
   (35 → 50 for the full target) and also *reduced* repairs. Copying on the examples the
   student already gets right is what holds them in place while the rest of the model
   is repaired: that is the anchoring component of the full-state loss, and it lives in
   the correct examples, not in a set of directions.
2. **The counterfactual gate adds nothing over the error gate** (G3 tie, G4 negative).
   The intervention told us which examples a patch would fix, and training on only
   those was no better than training on all currently-wrong examples. At the decision
   state the student-side intervention is, again, uninformative beyond a cheap proxy.
3. **Repairs also fell**, which the gating hypothesis did not predict. Two consistent
   explanations: copying on correct examples teaches the geometry that neighbouring
   wrong examples need (the student generalises from anchored examples), and
   norm-matching concentrated the full CE-sized pressure on 15–30% of examples, which
   over-drives them. The data do not separate these.
4. **Taken with §100 and §102**, the decision-state picture is now complete and
   consistent: the full-state loss works as teaching on wrong examples plus anchoring
   on right ones; low-rank targets keep the teaching and lose the anchoring; gating
   loses the anchoring too; no direction set or example set chosen by intervention,
   on the teacher or the student, recovers it. The anchoring is a property of copying
   *everything on everyone*.

### Decision

> Method development at the decision state is closed. Three preregistered attempts to
> beat full-state copying with intervention-selected targets (§101/§102) or
> intervention-gated examples (§103/§104) failed, each in a way that sharpened the
> mechanism rather than the method. The write-up is the mechanism: variance ≠ function
> (§40, §100), copying helps repair and hurts learning from scratch (§86–§100), the
> full state wins by anchoring correct examples (§100 addendum, §104), selectors
> coincide at a linear readout (§100, §102). The only untested route to a method is
> trajectory-level interchange training, which is a different experiment with its own
> go/no-go, and should be weighed against writing now.

## 105. Preregistered go/no-go: does CODI's latent workspace mediate the answer under interchange, and do gradients disagree with interventions there?

Designed after §100–§104 and stated as such. No training. Contract
`official_codi_workspace_interchange_gate_v1`. This decides whether a trajectory-level
interchange-intervention method (DIITO on the workspace slots) has anything to train
on, and whether an intervention-selected trajectory target can differ from a
gradient-selected one in principle. The official checkpoint only; GSM8k-Aug rows from
the §86 fit split (no test rows); seeded derangement pairs so every question has a
different donor.

### Measurements (all on the unmodified official model)

1. **Slot states.** Run the released latent path once on 512 questions and record the
   last hidden state of each of the six thoughts before the projector; fit a PCA per
   slot.
2. **Interchange.** For each pair (A ← donor B) and each slot k, replace A's slot-k
   state by `h_A + V_S V_Sᵀ (h_B − h_A)` and continue the forward pass. Subspaces:
   full slot, and the slot's top-r PCs for r ∈ {12, 28, 64, 128}. Outcome: the first
   answer token under the forced cue (cheap, same instrument as §86–§104) for every
   condition; native greedy exact match additionally for the full-slot and the
   rank-64 swaps at the odd slots.
3. **Per-direction intervention effect.** At each odd slot, rank-1 interchange along
   each of the first 64 PCs; effect = fraction of pairs whose first answer token
   changes.
4. **Per-direction gradient score.** At each odd slot, mean squared projection onto
   the same 64 PCs of the gradient of the gold first-token log-probability (the §86
   relevance selector moved to the trajectory).

### Gates

- **M1 slots matter:** full-slot interchange at each odd slot (1, 3, 5) changes the
  first answer token for ≥ 30% of pairs.
- **M2 low-rank mediation:** at each odd slot some r ≤ 64 reaches ≥ 50% of that
  slot's full-swap change rate.
- **M3 specificity:** at rank 64 and at full rank, mean odd-slot change rate ≥ 1.5×
  mean even-slot change rate.
- **M4 divergence:** at each odd slot, Spearman correlation between the per-PC
  gradient score and the per-PC interchange effect ≤ 0.7.
- Reported, not gated: directedness (share of changed answers that equal the donor's
  own answer, against the derangement null); native-decoding change rates; the full
  curves of change rate against rank.

GO = M1 ∧ M2 ∧ M3 ∧ M4. STOP otherwise, with the failing gate named: M1 or M2 failing
means there is no low-rank mediator to train on (the §58 risk realised at subspace
level); M3 failing means the effect is not workspace-specific; M4 failing means
gradients already rank the mediating directions correctly and the intervention-
selected trajectory target cannot differ from the gradient one, which closes the
method route on this model.

### Cost and bounds

≈ 25–35 GPU minutes. 512 questions and 512 pairs give ≈ ±4 points on a change rate.
First-token-under-forced-cue is the primary instrument because it is cheap enough for
the per-direction scans; native decoding is reported for the headline conditions.
The Makelov subspace-patching illusion is noted: a change rate shows the subspace
*affects* the answer, not that it *is* the variable; the directedness measure and the
later training stage, if any, are the behavioural checks.

### §105 amendment: the terminal thought's output state is architecturally inert

The first smoke run failed in the gradient scan at slot 5 with "differentiated tensor
not used in the graph", which is correct: in the released path the sixth thought's
hidden state is projected and then discarded, because the next input is the
end-of-thought token (or the forced cue), not the projection. Slot 5's *output* state
therefore cannot influence the answer; only its K/V, computed from slot 4's projected
state, can. This also bears on §55: the values read from thought 5 are epiphenomenal
with respect to the answer, whereas those at thoughts 1 and 3 feed forward.

Amendment before any counted read: the feeding odd slots are **1 and 3**; M1, M2 and
M4 apply to them; M3 compares them with slots 0, 2, 4. Slot 5 is still swept and is
reported as a built-in negative control whose change rate must be exactly zero. The
gradient scan tolerates the unused state and returns zeros for it. Thresholds unchanged.

## 106. Completed §105: STOP on divergence. The feeding odd slots mediate the answer through a low-rank subspace, but gradients rank those directions almost as the interventions do

Run 2026-10-04, code `0870f8e`, official checkpoint, 512 §86-fit questions, seeded
derangement pairs, no training. Baseline on the pool: first-token accuracy 0.822,
native exact match 0.805; 98.8% of pairs have different first answer tokens.

### Interchange change rate of the first answer token (forced cue)

| slot | rank 12 | 28 | 64 | 128 | full | Spearman(gradient, intervention) |
|---|---|---|---|---|---|---|
| 0 (even) | 0.131 | 0.133 | 0.135 | 0.133 | 0.137 | — |
| **1 (odd, feeds)** | 0.127 | 0.281 | 0.307 | 0.305 | 0.305 | **0.71** |
| 2 (even) | 0.137 | 0.154 | 0.164 | 0.166 | 0.168 | — |
| **3 (odd, feeds)** | 0.168 | 0.322 | 0.359 | 0.361 | 0.369 | **0.72** |
| 4 (even) | 0.049 | 0.057 | 0.059 | 0.055 | 0.059 | — |
| 5 (terminal) | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | — |

Native decoding at the odd slots: slot 1 full swap changes 31.6% of answers (exact
match 0.805 → 0.633); slot 3 full swap changes 37.5% (→ 0.582); rank 64 matches full
at both slots.

| gate | result |
|---|---|
| M1 slots matter (≥ 0.30 at slots 1 and 3) | pass (0.305, 0.369) |
| M2 low-rank mediation (rank ≤ 64 ≥ half of full) | pass (rank 28 already carries 92% / 87% of the full effect) |
| M3 specificity (odd ≥ 1.5× even) | pass (≈ 0.34 vs ≈ 0.12, 2.8×) |
| M4 divergence (Spearman ≤ 0.70) | **fail** (0.71, 0.72) |
| terminal slot inert | confirmed (0.000 everywhere) |

Top-8 directions by intervention vs by gradient share 5 of 8 at slot 1 and 6 of 8 at
slot 3.

### Reading

1. **The workspace is causal where the architecture lets it be.** Thoughts 1 and 3
   change roughly a third of answers when swapped, three times the even slots, and a
   28-dimensional subspace of each slot carries nearly all of that effect. This is the
   first interventional confirmation of §55 at the subspace level, and it localises
   the §58 "readable but not writable" result: the slots are writable as *states*,
   while the token-readout directions §58 wrote along were not the mediating ones.
2. **The terminal thought is inert by construction** (0.000 at every rank): the
   released path discards its projected state. The §55 values read from thought 5 are
   epiphenomenal to the answer.
3. **M4 fails, narrowly but as preregistered.** At ρ ≈ 0.71 the gradient score ranks
   the mediating directions nearly as the interventions do, and the top sets overlap
   by 5–6 of 8. The divergence that would let an intervention-selected trajectory
   target beat a gradient-selected one is modest, well short of what the decision-
   state tie (§100, §102) and the effect sizes seen throughout would need. The route
   is closed on this model under the rule set in advance; loosening the threshold
   after seeing 0.71 is exactly the move §82 forbids.
4. **The directedness metric was mis-specified and is uninformative.** "Changed
   answer equals the donor's final answer" was 0.0 at every condition, but under
   genuine transport of one intermediate value the correct counterfactual is A's
   question with B's intermediate, not B's answer, so 0.0 is expected either way. A
   proper test needs the counterfactual computed from the equation chain. It is
   recorded as not done; it does not bear on the gates.

### Decision

> The trajectory-level method route is closed on CODI GPT-2: the mediating subspace
> exists and is low-rank, but gradients find it almost as well as interventions do,
> so an intervention-selected trajectory target cannot be expected to differ
> materially from a gradient-selected one. With §100, §102 and §104 this completes
> the method question in the negative at both the decision state and the trajectory.
> The write-up is the mechanism paper, now with two new interventional facts: feeding
> odd slots mediate ~a third of answers through a rank-28 subspace, and the terminal
> slot is causally inert.

## 107. Assessment and decision point (2026-10-04): the method angle is closed; write the mechanism paper and replicate it at 1B

### What stands (confirmed, preregistered or replicated)

| finding | section | evidence |
|---|---|---|
| A 28-direction low-variance band of the final state carries the answer | §40 | band retains 88% of accuracy; the 4 loudest directions retain 6% |
| The latent thoughts are a workspace of intermediate values | §55 | 31% verbatim recovery vs 5.6% null, odd slots only; wrong answers have wrong workspaces |
| A rank-96 head keeps 98.4% of accuracy and depends on the band; no end-to-end speedup | §65–§67 | band removal drops it to 8.5%; 1.004× latency |
| The KV cache has no fixed low-rank core; compressibility is per request | §79, §83 | 34–55 of 64 directions per head needed; allocation ties plain xKV where the model is intact |
| Decision-state copying hurts a from-scratch student and helps a damaged one | §86–§90, §100 | consistent sign in every seed, both regimes |
| The full state wins by anchoring already-correct examples, not by teaching | §100 addendum, §104 | repairs equal across targets, breaks differ; removing copying on correct examples raises breaks |
| Variance directions ≈ random; answer-directed selection helps; benefit tracks gradient alignment | §100 | five seeds; Pearson 0.97 across arms |
| Intervention- and gradient-selected directions coincide at the readout and nearly so at the slots | §100, §102, §106 | 8 of 12 shared; Spearman 0.71–0.72 at slots 1 and 3 |
| Thoughts 1 and 3 mediate ≈ one third of answers through a rank-28 subspace; thought 6 is inert | §106 | interchange on the official model; 0.000 at slot 5 |

### What is closed, and why

Every method attempt is closed by a preregistered gate: fixed-basis KV compression
(§83), trajectory supervision on the converged model (§85), intervention-selected
decision-state targets (§86–§100), student-side patch selection with an anchor
(§101–§102), counterfactual gating (§103–§104), and the trajectory-level route
(§105–§106). The structural reason is now explicit: wherever the target feeds a linear
readout, interventions and gradients agree; at the one nonlinear location they agree
to 0.71. The last three attempts moved accuracy by ≈ 0.5 points against a seed spread
of 0.6–0.8. No remaining design on this model changes either fact.

### Publishability

- As it stands: a mechanism paper for an ICLR 2027 workshop, BlackboxNLP, or TMLR,
  with the preregistered chain as part of the contribution and the negative method
  results presented as evidence in the arc.
- Overlap to declare: Quemy 2026 (function vs variance) and the CODI paper's own
  decoding section anticipate parts of §40 and §55; ours is the interventional
  confirmation, the distillation consequences, and the anchoring decomposition.
- What lifts it a tier: the same three inference-only measurements (band retention,
  workspace interchange, terminal-slot inertness) on the released CODI LLaMA-3.2-1B
  checkpoint, ≈ 5–10 GPU hours, no training. Findings/COLM territory if they hold.
- What does not help: further training arms on GPT-2, out-of-distribution reads of
  the repair runs, any further selector or anchor variant.

### Decision

> 1. Write the mechanism paper now; all tables come from this ledger.
> 2. Run the 1B inference-only replication of §40, §106 and the terminal-slot result.
> 3. Optional, only after 1–2 and only because it is the thesis question: endpoint
>    copying vs endpoint + rank-28 copying at slots 1 and 3, repair regime, three
>    seeds (≈ 4 h). No prediction is made.
> 4. Do not run the §94 weights stage, the LoRA-half damage, or any anchor variant;
>    they were robustness checks for a method claim that no longer exists.
>
> The next chapter's question should have a plausibly large effect size, a second
> model from the start, and no dependence on beating a baseline by a point. One
> finding-driven candidate: the released path discards the sixth thought's projection
> (§106); whether feeding it, or training with five thoughts, changes accuracy is a
> cheap architectural question with an efficiency payoff. Recorded as an example of
> the shape, not as a commitment.

### Standing additions to §17

- Before preregistering a selector or target comparison, check whether the target
  feeds a linear map; if it does, intervention- and gradient-based selection coincide
  and the comparison is uninformative.
- Any intervention on a latent slot must check that the slot's output is consumed by
  the architecture (§105 amendment); the released CODI path discards the terminal
  projection.
- A directedness or counterfactual metric must state the correct counterfactual
  outcome before the run (§106 item 4).

## 108. Preregistered audit: which route carries a thought's effect, its projected state or its K/V? (cache-carrier audit, no training)

Designed 2026-10-04 after the review of Ramjee (ICLR 2026 LIT workshop, arXiv
2604.23460) and SCIT (Ding, Huang & Yang, EMNLP 2026, arXiv 2608.27265), recorded in
[`PAPER_REVIEW_ULTERIOR_MOTIVES_AND_DIRECTIONS.md`](PAPER_REVIEW_ULTERIOR_MOTIVES_AND_DIRECTIONS.md).
Contract `official_codi_cache_carrier_audit_v1`. Official checkpoint only. The paper's
backdoored model is not released (code and data only), so nothing on MoralChain can be
done without training; this is the direction that needs none.

### Why

Every thought slot acts on the answer by two routes that §105–§106 did not separate:
(a) its output state, projected and fed as the next thought's input, and (b) the K/V it
writes at every layer, which every later position attends to. §106 swapped route (a)
only: slots 1 and 3 changed 31–37% of first tokens, slot 5 changed none because its
projected state is discarded. SCIT swapped route (b) only on the same checkpoint and
found the counterfactual carried by the value cache of layers 8–9, with the current
hidden state and the keys weak. The two are consistent only if slot 5, inert as a
state, is alive as a memory, and if the odd slots' effect divides between the routes
in some measurable way. A linear monitor (Ramjee, ThoughtSteer) reads route (a)'s
state; this audit measures whether that is the object that carries the computation.

Not included, by the §52 standing rule: a correctness probe on the value cache. V at
layer ℓ is a fixed linear map of the layer-ℓ residual at the same position, which §52
already probed in all 78 cells; it is not a new information source.

### Design

Same pool as §105: 512 §86-fit questions, the same seeded derangement pairs
(`PAIR_SEED`), the first-answer-token-under-forced-cue instrument on the
teacher-forced latent path, plus native greedy decoding for the headline conditions.
One recording pass stores, per question and slot, the pre-projector state and the K
and V written at all 12 layers. Conditions, each a full pass over the 512 pairs:

| condition | what is replaced by the donor's, at slot s |
|---|---|
| `hidden` | the output state fed to the projector (route a; §106 replication) |
| `k`, `v`, `kv` | keys only / values only / both, all layers (route b) |
| `v_layers_0_7`, `v_layers_8_9`, `v_layers_10_11` | values at SCIT's predeclared layer groups |
| `hidden_kv` | both routes: the whole position |

Swept at every slot 0–5, and as **tail** conditions applied at all six slots at once
(`hidden_all`, `k_all`, `v_all`, `kv_all`, `v_all_8_9`, `hidden_kv_all`; the last is a
complete transplant of the donor's latent tail under the recipient's question, SCIT's
main condition). Outcomes per condition: change rate of the first token, accuracy,
share of changed answers equal to the donor's own first token, and the derangement
null for that share. Native decoding: `hidden` and `kv` at slots 1, 3 and 5, and
`kv_all`, `hidden_kv_all`.

### Preregistered checks (reported as a profile; no single go/no-go)

- **A1 replication.** `hidden` at slots 1 and 3 ≥ 0.25 change; `hidden` at slot 5 = 0.
- **A2 the terminal slot is a memory.** `kv` at slot 5 ≥ 0.10 change. If this holds,
  "slot 5 is inert" (§106) is a statement about the state route only.
- **A3 route split at the feeding slots.** For slots 1 and 3, classify
  `kv` ≥ 1.5 × `hidden` as cache-dominant, `hidden` ≥ 1.5 × `kv` as state-dominant,
  otherwise shared. No direction is predicted; the classification rule is fixed now.
- **A4 values over keys.** `v` ≥ `k` at a majority of {slot 1, slot 3, slot 5, tail}.
  SCIT's direction.
- **A5 layer localisation.** At the tail, `v_all_8_9` ≥ the layers 10–11 group
  applied at all slots; reported per slot as well. SCIT's direction.
- **A6 tail transplant is donor-directed.** `hidden_kv_all`: share of changed answers
  equal to the donor's own first token ≥ 0.50 and ≥ null + 0.30. This is the one
  condition where "the donor's answer" is the right counterfactual (the entire latent
  tail is the donor's), so the §106 directedness caveat does not apply to it.
- **Sanity.** `hidden_kv` ≥ max(`hidden`, `kv`) − 0.02 at every slot.

Reading rules fixed now. A2 passing with A1 is the headline: the slot the architecture
discards as a thought is consumed as a memory, and a monitor reading slot states reads
the wrong object there. A3 cache-dominant at slots 1 and 3 says the same for the
feeding slots; state-dominant says the §106 picture stands and SCIT's carrier is
downstream of the state. A4–A5 failing means SCIT's value/layer localisation does not
hold under single-slot swaps on this pool, which is itself a reportable limit of their
claim. A6 failing means the recipient's question tokens, not the latent tail, decide
the first token even under a complete tail transplant.

### Cost

≈ 55 first-token passes and 8 native decodes over 512 questions; 25–40 GPU minutes
on a T4. 512 pairs give ≈ ±4 points on a change rate.

## 109. Completed §108: the latent tail is a compute-store ladder. Odd thoughts act through their state, even positions through their layers 8–9 values; the terminal slot is nearly inert through both routes

Run 2026-10-04, code `f8fa728`, official checkpoint, 512 §86-fit questions, the §106
pairs, no training, 440 s. Baseline identical to §106: first-token accuracy 0.822,
native exact match 0.805, 98.8% of pairs differ.

### First-token change rate by slot and route

| slot | hidden (state) | k | v | kv | v L0–7 | v L8–9 | v L10–11 | hidden+kv |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.137 | 0.162 | 0.402 | **0.424** | 0.035 | **0.326** | 0.070 | 0.422 |
| 1 | **0.305** | 0.045 | 0.111 | 0.117 | 0.084 | 0.021 | 0.008 | 0.303 |
| 2 | 0.168 | 0.111 | 0.238 | **0.238** | 0.043 | **0.150** | 0.064 | 0.393 |
| 3 | **0.369** | 0.039 | 0.074 | 0.078 | 0.066 | 0.016 | 0.014 | 0.344 |
| 4 | 0.059 | 0.109 | 0.299 | **0.275** | 0.057 | **0.203** | 0.064 | 0.303 |
| 5 | 0.000 | 0.033 | 0.031 | 0.039 | 0.035 | 0.008 | 0.008 | 0.039 |

All six slots at once: `hidden_all` 0.643 (accuracy 0.332); `k_all` 0.305; `v_all`
0.684; `v_all_8_9` 0.568; `v_all_10_11` 0.160; `kv_all` 0.748 (accuracy 0.250);
`hidden_kv_all` 0.748, numerically identical to `kv_all` in every statistic.
Toward-donor share under the complete tail transplant: 0.047 (null 0.008).

Native decoding (baseline exact match 0.805): slot 1 state swap changes 31.6%
(→ 0.633), slot 1 K/V swap 12.3% (→ 0.770); slot 3 state 37.5% (→ 0.582), K/V 8.6%
(→ 0.783); slot 5 state 0.0%, K/V 3.9% (→ 0.809); complete tail transplant 75.4%
(→ 0.240), 4.1% of changed answers equal the donor's.

| check | result |
|---|---|
| A1 replication | pass (0.305, 0.369, slot 5 state 0.000) |
| A2 terminal slot is a memory (K/V ≥ 0.10) | **fail** (0.039) |
| A3 route split at slots 1, 3 | state-dominant at both (2.6× and 4.7×) |
| A4 values over keys | pass (0.111 vs 0.045; 0.074 vs 0.039; tail 0.684 vs 0.305) |
| A5 layers 8–9 over 10–11 | pass (tail 0.568 vs 0.160) |
| A6 tail transplant donor-directed | **fail** (0.047) |
| sanity hidden+kv ≥ max(route) − 0.02 | **fail at slot 3 only** (0.344 vs 0.369, a 0.025 shortfall; slot 1 0.303 vs 0.305) |

### Reading

1. **The routes alternate by parity.** The state route is strong at the odd slots
   (0.305, 0.369) and weak at the even ones (0.137, 0.168, 0.059); the cache route is
   strong at the even slots (0.424, 0.238, 0.275) and weak at the odd ones (0.117,
   0.078). Within the cache route the carrier is the values at layers 8–9 of the even
   positions (0.326, 0.150, 0.203; layers 10–11 ≤ 0.07, layers 0–7 ≤ 0.06). This is
   SCIT's layers 8–9 value carrier, replicated here with independent code and a
   different pool, now with the positional structure SCIT reported not finding:
   the carrier lives at even positions.
2. **`kv_all` ≡ `hidden_kv_all` is an identity, not a coincidence.** Once every
   latent position's K/V are the donor's, the recipient's own thought states have no
   path to the answer: everything a state does, it does by shaping the K/V its
   successors write, and the last state is discarded. The state route at an odd slot
   is therefore fully mediated by the K/V downstream of it, which the table confirms:
   slot 1's state effect (0.305) is realised as slots 2 and 4's layers 8–9 values.
   The picture is a ladder: an odd thought computes, projects into the next even
   position, and that position stores the result at layers 8–9, where the answer
   decode reads it. The §55 "odd slots hold the values" and SCIT's "values at 8–9
   carry the counterfactual" are the two halves of one mechanism.
3. **Slot 5 is nearly inert through both routes.** Its state is discarded (0.000) and
   its K/V move 3.9% of answers. The A2 prediction, that the terminal thought would
   be consumed as a memory, is false: the sixth thought contributes almost nothing.
   A monitor placed on z₆ in this architecture reads a position with no effect.
4. **The latent tail is not a self-contained answer.** A complete tail transplant
   changes three quarters of answers and drops accuracy to 0.25, yet only 4.7% of
   changed answers become the donor's. The decode fuses the stored values with the
   recipient's question tokens, so a foreign tail produces a wrong answer, not the
   foreign answer. SCIT's near-perfect target win used same-template sources that
   differ in one number; under unrelated pairs the question wins. This is Liang &
   Pan's late fusion at the readout seen interventionally.
5. **The slot-3 sub-additivity (0.025) is an interaction, not an error.** The
   self-donor identity tests pin the index convention on both routes; swapping the
   state and the K/V of one slot together can be more coherent than swapping either,
   so a few pairs that flip under one route flip back under both. It is recorded as
   the preregistered sanity flag firing by 0.5 of a point over slack.

### Consequence for the monitoring question (§108 motivation)

A linear monitor on CODI's final-layer slot states reads the causal object only at
the odd slots. At the even slots it reads a state with a small effect (≤ 0.17)
while the causal content is the layer 8–9 residual at the same position, and at the
terminal slot it reads nothing that matters. Ramjee's "probe the early final-layer
states" is a Coconut-trained heuristic; on CODI the right targets are parity- and
depth-specific. This is a statement about where to read, not yet about what a
monitor would detect; the §52 rule still bars correctness probes here.

### What this adds to the paper and what it opens

Added: the compute-store ladder (points 1–2), terminal-slot inertness through both
routes (3), late fusion with the question (4), and an independent SCIT replication.

Opened, in order of value: (a) a *directed* counterfactual on the store, replacing the
unspecified §106 directedness test: same-template pairs differing in one intermediate
value, swapping only the even position's layers 8–9 values, outcome = the counterfactual
answer computed from the equation chain. That would show the store holds *the value*,
not merely *an influence*. (b) The same audit on CODI LLaMA-1B, inference-only, as the
§107 replication item, now with a specific prediction to test (parity alternation).
(c) Not opened: any training on this structure (§107 stands).

## 110. Preregistered: directed counterfactual on the store. Does swapping one even position's layers 8–9 values, or one odd slot's state, move the answer to a counterfactual computed from the equation chain?

Designed 2026-10-05 after §109. Contract `official_codi_directed_counterfactual_v1`.
Official checkpoint only; no training. This is the test §106 recorded as not done and
§109 named as the most valuable follow-up: it asks whether a site holds *the value*,
not merely *an influence*.

### Pairs

From the 2,048 §86-fit rows, a counterfactual twin of each eligible question: one
integer that appears exactly once in the question text and exactly once as an operand
in the equation chain, not equal to any result or other operand, is changed by the
smallest δ from (±1, ±2, ±3, ±5, ±10, ±20) such that every recomputed result is a
non-negative integer, the final answer changes, and the new number collides with no
other number in the problem. Operands equal to an earlier result are references and
are propagated. The chain is rewritten by span substitution so the format is the
dataset's own. Records per pair: chain length n, the step k at which the number
enters, and the list of (old, new) result pairs that changed.

Competence gate, as SCIT's: both twins answered correctly natively and at the first
token under the forced cue, and the two gold first tokens differ. Up to 512 gated
pairs, interleaved as [q, q′, …] so twins share a batch and therefore GPT-2's padding
width and absolute position ids. Both directions are run (q ← q′ and q′ ← q); the
donor of every row is its twin.

### Interventions (recipient keeps its own question; donor content from the twin)

Single sites: `state_s` (output state fed to the projector) for s = 0–5; `v89_s`
(values at layers 8–9) for s = 0–5; `kv_s` (all layers) for s = 0–5; `v1011_s` for
s = 0, 2, 4 (layer control). Tails: `v89_all`, `v89_even`, `v89_odd`, `kv_all`,
`state_all`. Outcome per row: first token under the forced cue classed as **target**
(the twin's gold first token), **retain** (own gold), or other. Native decoding for
`v89_all`, `kv_all`, `state_1`, `state_3`, `v89_2`, `v89_4`: exact match to the
twin's answer and to the own answer.

### Locating the changed value (the directed part)

§55 showed the odd slots store intermediates but in no fixed order. So the site is
found per pair, with the model's own readout: decode each odd slot's state through the
tied output head (top-5, numeric tokens, as §55); a pair is **located at odd slot s\***
when some changed result's old value is in q's top-5 at s\* and its new value is in
q′'s top-5 at the same s\*. Located pairs are the ones where the readout says which
thought holds the changed number.

### Checks

- **D1 SCIT replication, competence-gated.** `v89_all` target ≥ 0.50.
- **D2 the even store.** `v89_even` target ≥ 0.40 and ≥ 2× `v89_odd`; best single
  even `v89_s` target ≥ 0.20.
- **D3 located specificity (primary).** Among pairs located at s\* ∈ {1, 3}:
  `state_{s*}` target ≥ 0.30 and ≥ 2× `state` target at the other feeding odd slot;
  `v89_{s*+1}` target ≥ 2× `v89` target at the other of positions {2, 4}. Pairs
  located at slot 5 are reported separately (its state is discarded; prediction:
  no transfer through either route).
- **D4 layer control.** Pooled over even positions, `v89` target ≥ 2× `v1011` target.
- Reported: retain and other rates for every condition; strata by (n, k); located
  fraction and its distribution over slots; native counterfactual exact match.

Reading rules. D3 passing is the directed result: the thought that decodes the value
is the thought whose state, and whose following store, carries it to the answer, and
the other sites do not. D3 failing with D1 passing means the tail carries the
counterfactual as a whole but no single site holds a transportable value, the
Makelov caution realised. D1 failing under a competence gate means SCIT's result does
not hold on GSM8k-Aug twins that differ in a question number, which is a reportable
limit of their claim. D2 passing with D3 failing means the store is positional but not
value-addressed in the way the readout suggests.

### Cost

Twin construction is CPU. Gate: two native decodes over ≤ 2,048 rows. Interventions:
≈ 26 first-token passes over ≤ 1,024 rows and 6 native decodes. ≈ 30–45 GPU minutes.

## 111. Completed §110: no single thought transports a value. The counterfactual is carried by the whole latent-tail cache together with the question; single-thought transport appears only in chains of three or more steps

Run 2026-10-05, code `2a99fec`, official checkpoint, no training, 438 s. Twins: 1,024
candidates from the 2,048 fit rows; 723 pairs solved natively both ways; 512 pairs
selected (first 512 passing the full gate), 1,024 rows, both directions pooled.
Baseline on the selected rows: first-token accuracy 0.997, native exact match 0.996,
no row predicts its twin's first token unpatched. Strata (rows): n1k1 236, n2k1 350,
n2k2 108, n3k1 206, n3k2 38, n3k3 28, n4k1 36, n4k2 6, n4k3 2, n4k4 8, n5k1 4, n5k3 2.

### Target rate: the first token becomes the twin's answer (retain = stays the own answer)

| site | state | v L8–9 | kv (all layers) | v L10–11 |
|---|---|---|---|---|
| 0 | 0.000 | **0.132** | **0.232** (retain 0.735) | 0.014 |
| 1 | 0.051 | 0.000 | 0.001 | — |
| 2 | 0.000 | 0.010 | 0.045 | 0.001 |
| 3 | 0.104 | 0.000 | 0.000 | — |
| 4 | 0.000 | 0.020 | 0.095 | 0.006 |
| 5 | 0.000 | 0.000 | 0.000 | — |
| all six | 0.312 (retain 0.640) | 0.281 (even 0.281, odd 0.000) | **0.595** (retain 0.382) | — |

Native decoding, counterfactual exact match: `kv_all` 0.593 (own 0.382), `v89_all`
0.282 (own 0.641), `state_3` 0.102, `state_1` 0.050, `v89_4` 0.019, `v89_2` 0.010.

| check | result |
|---|---|
| D1 `v89_all` ≥ 0.50 | **fail** (0.281; `kv_all` reaches 0.595) |
| D2 even store ≥ 0.40 | **fail** (0.281; best single even position 0.132 at position 0) |
| D3 located specificity | **fail** (located at 1: state 0.102 vs 0.155 at slot 3; located at 3: 0.194 vs 0.095 at slot 1; stores 0.02–0.03) |
| D4 layers 8–9 ≥ 2× layers 10–11 | pass |

By stratum (descriptive, small cells): for n ≤ 2 perturbed at step 1 (586 rows) every
single-site swap is ≈ 0. Transport through a thought appears only in longer chains:
`state_3` ≈ 0.39 at n3k2 (38 rows), ≈ 0.52 at n4k1 (36 rows), `state_1` ≈ 0.32 at n3k2,
`v89_4` ≈ 0.25 at n4k1. Located-at-slot-5 rows: state and K/V transport exactly 0.

### Reading

1. **Influence is not transport.** §106 and §109 measured that swapping a thought's
   state changes a third of answers under unrelated donors. Under matched twins the
   same swap moves the answer to the correct counterfactual only 5–10% of the time and
   leaves the own answer in place 86–92% of the time. The 31–37% was disruption. No
   odd slot's state and no even position's layers 8–9 values hold a transportable
   value on typical GSM8k-Aug questions. This is the Makelov caution realised, as the
   §110 reading rules anticipated.
2. **What does carry the counterfactual is the whole latent-tail cache, and only
   partly.** Replacing every latent position's K/V at every layer moves 60% of answers
   to the twin's (native 59%), and 38% still answer from their own question. Values at
   layers 8–9 alone move 28%. SCIT's localisation to a two-layer value block
   (0.88–0.91 target win) does not hold on GSM8k-Aug twins at the preregistered 0.5;
   on this task the carrier is distributed across keys, values and layers, and the
   question tokens retain a strong direct route. Both are consistent with SCIT's own
   limitation that the layers 8–9 sufficiency was checkpoint- and task-specific.
3. **Position 0 is a question register.** The single most transportable site is the
   K/V of the first latent position (0.232; its layers 8–9 values 0.132), which is
   written from the projected question summary before any thought. Swapping it
   transports the perturbed number and the chain recomputes downstream. The thoughts
   that §55 showed decode intermediate values transport less than the position that
   decodes nothing.
4. **The workspace becomes value-bearing only when the chain is long.** For one- and
   two-step problems the answer is computed from the question at the readout, and the
   latent content is a readable but causally redundant trace; for three-step and
   longer problems a single thought's state begins to carry the value (0.3–0.5 in
   cells of 36–38 rows). This is Liang & Pan's late fusion with a near-direct question
   route, now with the chain-length dependence made explicit, and it sharpens §58 at
   the value level: readable, writable as disruption, not writable as a value, unless
   the problem needs the workspace.
5. **The location criterion was not discriminating** (design limitation, recorded).
   43% of rows were located, but 432 of them at several slots at once, because short
   chains have one value and all odd slots decode it. The D3 contrast therefore
   compared the same pairs with themselves. A discriminating version needs chains with
   at least two distinct intermediates and a slot that decodes one of them and not the
   other.

### Consequences

- The §109 "compute-store ladder" stands as a description of **influence routes**; it
  is not a description of where **values** live. The paper must say so.
- For the monitoring framing (§108): what a probe reads at a thought is decodable
  (§55) and not what determines the answer on most questions. A monitor on slot states
  would be reading a trace. This is a stronger statement than §58 and is the one worth
  publishing from this line.
- The one follow-up that would complete the picture, inference-only: the same twins
  restricted to chains with n ≥ 3 and at least two distinct intermediates, drawing
  candidates from extra train rows to reach 512 pairs, with a slot-specific location
  criterion. It would turn point 4 from a stratum reading into a preregistered result.
  Not built.

## 112. Preregistered: the directed counterfactual on long chains, with a slot-unique location criterion

Designed 2026-10-05 after §111. Contract `official_codi_directed_counterfactual_long_v1`,
a second profile of the §110 runner; the §110 profile is unchanged. Official checkpoint
only; no training. §111 found single-thought transport only in chains of three or more
steps, in cells of 36–38 rows, and found its location criterion non-discriminating on
short chains. This run makes both preregistered.

### Changes from §110

- **Pool.** Twins are built only from chains with **n ≥ 3** equations. Candidates come
  from the 2,048 fit rows plus 14,336 further GSM8k-Aug training rows drawn by the
  same seeded sampler after the three existing splits, which leaves those splits
  identical. Up to 1,536 candidate pairs, gated as before, up to 512 pairs kept.
- **Perturbation site.** Among a question's eligible numbers the one entering the
  chain at the **latest step** is changed, so that earlier intermediates stay unchanged
  wherever the chain allows; strata (n, k) are reported as before.
- **Location.** A row is **uniquely located** when exactly one odd slot (of 1, 3, 5)
  decodes a changed value in the row and its counterpart in the twin. Rows located at
  several slots, or none, are reported but excluded from the specificity contrast.
- **Stores.** The specificity table carries both the layers 8–9 values and the whole
  K/V of the following even position, since §111 found K/V transports where the
  two-layer value block does not.

Everything else (interventions, instrument, both directions, native headline
conditions) is the §110 protocol.

### Checks

- **E1 long-chain tail.** `kv_all` target ≥ 0.50 (reported alongside `v89_all`).
- **E2 single-thought transport exists on long chains.** Pooled over all rows,
  max(`state_1`, `state_3`) target ≥ 0.25.
- **E3 unique-location specificity (primary).** Among rows uniquely located at
  s\* ∈ {1, 3} (≥ 20 rows per site): `state_{s*}` target ≥ 0.30 and ≥ 2× the other
  feeding slot's state; the following position's K/V target ≥ 2× the other even
  position's K/V. Rows uniquely located at slot 5: state and K/V transport reported,
  prediction 0.
- Reported: fraction uniquely located and its slot distribution; the full §110 site
  table; strata; `kv_0` (the §111 question register) on long chains; native
  counterfactual exact match.

Reading rules. E3 passing is the directed result §110 aimed at: on problems that need
the workspace, the thought that decodes a value is the thought that carries it. E2
passing with E3 failing means long chains make the thoughts load-bearing but the
readout's decoding does not say which one. E2 failing means the §111 stratum effect was
noise in small cells and the thoughts are a trace at every chain length this
checkpoint solves. E1 failing on long chains would mean the tail cache carries less of
the answer precisely where the workspace is used, which would be a surprise worth
recording.

### Cost

CPU twin construction over ≈ 16k rows (one to two minutes); gate over ≤ 3,072 rows;
then the §110 interventions. ≈ 35–50 GPU minutes.

## 113. Completed §112: on long chains a single thought does transport the value. Slot 3, carried onward by position 4's whole K/V, is the main carrier; the readout decodes the value at every odd slot, so decoding is redundant and location is rare

Run 2026-10-05, code `ce97cfd`, official checkpoint, no training, 535 s. Pool: fit plus
14,336 extra training rows; 1,536 candidate twins with n ≥ 3 and the latest-step
number changed; 853 pairs solved natively both ways (candidate native accuracy 0.678,
lower than the 0.81 of §111, as long chains should be); 512 pairs kept, 1,024 rows,
both directions pooled. Baseline 0.995 both instruments; no row predicts its twin's
answer unpatched. Strata (rows): n3k1 138, n3k2 532, n3k3 182, n4k1 16, n4k2 34,
n4k3 60, n4k4 48, n5k2 6, n5k3 4, n5k4 2, n6k4 2.

### Target rate: the first token becomes the twin's answer

| site | state | v L8–9 | kv (all layers) |
|---|---|---|---|
| 0 | 0.000 | 0.073 | 0.120 |
| 1 | **0.153** | 0.000 | 0.001 |
| 2 | 0.000 | 0.028 | **0.158** |
| 3 | **0.325** | 0.000 | 0.000 |
| 4 | 0.000 | 0.047 | **0.303** |
| 5 | 0.000 | 0.000 | 0.000 |
| all six | 0.595 (retain 0.342) | 0.305 | **0.692** (retain 0.271) |

Layer control at even positions: 0.005, 0.005, 0.020. Native counterfactual exact
match: `kv_all` 0.691, `state_3` 0.321, `state_1` 0.149, `v89_all` 0.304, `v89_4`
0.045, `v89_2` 0.026.

By stratum: `state_3` ≈ 0.41 at n3k2 (532 rows), ≈ 0.56–0.82 at n4k1–n4k3 (16–60
rows), ≈ 0.10 at n3k1 and ≈ 0.05 at n3k3; `state_1` ≈ 0.22 at n3k2, ≈ 0.67 at n4k2.
Where the changed number enters only at the last step (k = n: 234 rows) no single
site transports, as it should not: the changed quantity is then not an intermediate
the workspace holds but a question number the readout uses directly.

Location: 61% of rows located, 586 of them at several odd slots at once; **uniquely
located 3.9%** (slot 1: 32 rows, slot 3: 2, slot 5: 6). Among the 552 rows located at
slot 1 (non-unique), state at slot 3 (0.413) exceeds state at slot 1 (0.248); among
the 588 located at slot 3, state at slot 3 is 0.466 vs 0.214 at slot 1. The sets are
nearly the same rows.

| check | result |
|---|---|
| E1 `kv_all` ≥ 0.50 on long chains | pass (0.692; §111 short chains 0.595) |
| E2 max(`state_1`, `state_3`) ≥ 0.25 | pass (0.325) |
| E3 unique-location specificity | pass by the rule, at slot 1 only, on 32 rows (16 pairs): state 0.406 vs 0.188 at slot 3; K/V at position 2 0.406 vs 0.188 at position 4; slot 3 not evaluable (2 rows) |

### Reading

1. **The §111 stratum effect was real.** On chains of three or more steps a single
   thought's state transports the counterfactual value: slot 3 in a third of rows
   pooled, in 41% of the dominant stratum (three steps, number entering at step 2)
   and in 56–82% of four-step chains. Slot 1 carries half as much. On short chains
   (§111) the same swaps transported 5–10%. The workspace becomes load-bearing when
   the chain exceeds what the readout computes from the question directly, and
   only for quantities that are intermediates.
2. **The carrier downstream of a thought is the following position's whole K/V, not
   its layers 8–9 values.** `kv_4` (0.303) matches `state_3` (0.325) and `kv_2`
   (0.158) matches `state_1` (0.153), while `v89_4` and `v89_2` transport 0.047 and
   0.028. For *influence* (§109) the two-layer value block carried most of the
   effect; for *transport* it does not. The transported value is spread over keys,
   values and layers of one position. SCIT's two-layer localisation describes what
   breaks the answer, not what carries it, on this task.
3. **Decoding is redundant across slots, so it does not localise.** When a changed
   value is decodable in the workspace it is decodable at slots 1, 3 and 5 together
   in 94% of located rows. The "unordered store" of §55 is a replicated store. The
   thought that *carries* the value is almost always slot 3 regardless of where it
   decodes, so the readout lens says *that* the workspace holds the value, not
   *which* thought does the work. Slot 5 decodes it too and transports nothing
   (590 rows, 0.000 through both routes).
4. **E3 is a pass by the preregistered rule and thin evidence.** Thirty-two rows are
   sixteen pairs counted in both directions; the state contrast 0.41 vs 0.19 is at
   the edge of what sixteen pairs can resolve, and the K/V contrast is the same rows.
   It is recorded as consistent with specificity, not as establishing it. The
   non-unique tables, with hundreds of rows, carry the weight: slot 3 dominates
   everywhere.
5. **The tail as a whole carries more on long chains** (0.69 vs 0.60), and a third of
   rows still answer from the question even with the entire latent tail replaced.
   The direct route never disappears.

### What the §106–§113 sequence now says, in one paragraph

CODI's six thoughts are a replicated, late-binding workspace. Intermediate values are
decodable at every odd slot (§55), and swapping any odd slot's state disrupts about a
third of answers (§106, §109) through the K/V its successors write. But a thought
*carries* a value only when the problem needs it: on one- and two-step chains no
single site transports the counterfactual and the readout computes the answer from
the question (§111); on three-step and longer chains slot 3, and the whole K/V of
position 4 behind it, transport it in a third to four fifths of cases (§113). The
terminal thought decodes values and does nothing (§106, §109, §113). The first
latent position stores the question's numbers (§111). What a probe reads at a thought
is therefore a faithful trace whose causal weight depends on chain length, and the
layer-8–9 value block that breaks answers is not where the transported value lives.

### Decision

The directed-counterfactual line is complete for the mechanism paper. Remaining
optional spend, in order: (a) the inference-only 1B replication of §109, §111 and
§113 (the §107 plan, now with three concrete predictions: parity alternation, no
transport on short chains, slot-3 transport on long chains); (b) a chain-length
sweep at fixed k to put a curve under point 1. No further GPT-2 training.

## 114. Preregistered: the CODI LLaMA-3.2-1B adapter and the §108 cache-carrier audit at 1B

Designed 2026-10-06 after §113. No training. Two parts: an adapter that runs the
author-released CODI LLaMA-3.2-1B-Instruct checkpoint (`zen-E/CODI-llama3.2-1b-Instruct`,
revision `b2c88ba2`) through the same code path as GPT-2, and the first inference-only
replication: the §108 audit, contract `official_codi_cache_carrier_audit_v1` with the
layer groups rescaled to the backbone's depth.

### Adapter (what differs from GPT-2, each mirrored from the released `test.py` / `model.py`)

- LoRA rank 128, α 32, dropout 0.1 on `q_proj, k_proj, v_proj, o_proj, up_proj,
  down_proj, gate_proj`; projector 2048 → 2048 with LayerNorm; six thoughts; special
  ids pad 128256, BOT 128257, EOT 128258 appended to the 128256 vocabulary.
- Base weights, config and tokenizer from `unsloth/Llama-3.2-1B-Instruct` (ungated
  mirror of the gated Meta repo, identical tensors); the CODI checkpoint overrides every
  tensor it contains. Fast tokenizer (LLaMA 3 has no slow one). Questions are tokenized
  with special tokens, i.e. a BOS prefix, as the released script does.
- **Instrument change.** The LLaMA tokenizer emits a lone space token between
  "The answer is:" and the number. The first answer token is therefore the first number
  token, one position later than the GPT-2 boundary; the released training code applies
  the same "+1 for ' '". Enabled per config (`answer_space_token`), inert for GPT-2.
- Value-cache layer groups scale with depth: for 16 layers, 0–10 / 11–12 / 13–15 (for
  12 layers the frozen §108 names 0–7 / 8–9 / 10–11 are reproduced exactly).
- Compatibility shim: with torch < 2.5 Transformers rejects LLaMA's tensor-parallel
  plan; it is dropped on such hosts only. Kaggle is unaffected.

### Gate before any measurement

The full GSM8K reproduction (1,319 questions, greedy, six thoughts) must land within
0.03 of the paper's 51.9% for LLaMA-3.2-1B-Instruct. Run first in float16 (the T4 has no
bfloat16); if the gate fails, rerun in float32 before concluding anything about the
adapter. The §108 runner refuses to start without a passed full gate.

### Predictions for the audit at 1B (from §109; stated before the run)

- P1 parity alternation: the state route is larger at the odd slots, the K/V route at
  the even slots (A3 state-dominant at slots 1 and 3; `kv` at slots 0, 2, 4 above `kv` at
  1, 3).
- P2 the terminal slot is inert through both routes (A2 fails again, K/V ≤ 0.10).
- P3 `kv_all` ≡ `hidden_kv_all` (architectural identity, must hold exactly).
- P4 values over keys and mid-group over late-group values (A4, A5) hold.
- No prediction on magnitudes; a weaker direct question route at 1B would show as
  larger change rates throughout.

Reading rules as in §108. The run is the first of the three-model replication the
mechanism paper needs (§107, §113); the §110/§112 twin runs at 1B follow only if the gate
and P3 hold.

### Cost

GSM8K gate ≈ 5–10 min on a T4 in float16; the audit ≈ 55 first-token passes and 8
native decodes over 512 questions with a 1B model, ≈ 40–70 min. 512 fit rows are
re-sampled with the LLaMA tokenizer, so the pool may differ from GPT-2's by rows that
fail the token filters under one tokenizer only; the sampling hash is recorded.

### §114 addendum: local verification of the adapter (2026-10-06, Mac, MPS float32)

- Checkpoint loads through the shared wrapper: 377 of 381 tensors matched (99.74% of
  parameters); the four unmatched are an auxiliary `dynamic_cls` head absent from the
  released architecture and unused by the released evaluation; `lm_head` and
  `embed_tokens` in the checkpoint are identical, so re-tying is exact.
- **The released path's dropped attention mask breaks LLaMA in batches.** A question
  that decodes to "The answer is: 3" alone decoded to "3rdry1 redeemed1<<1…" inside a
  left-padded batch, in float16 and float32 alike. With the mask and rotary positions
  carried through every step (`pad_aware_generation`, LLaMA config only) the batched
  output equals the unpadded one exactly and 48 GSM8K test questions score 50.0%
  (paper 51.9%). The GPT-2 path is unchanged and byte-identical.
- The §108 runner's smoke (24 questions) completed on the 1B: 16 layers, value groups
  0–10 / 11–12 / 13–15, `kv_all` ≡ `hidden_kv_all` (0.708 both), slot-5 state 0.000.
  Smoke magnitudes are not evidence; the Kaggle run with the full gate is.

### §114 addendum 2: the 1B gate result and an amendment, before any audit read (2026-10-07)

Kaggle, full GSM8K, pad-aware path: **55.50% (732/1319) in float16 and again 732/1319 in
float32**. The two-sided gate against the paper's 51.9% ± 0.03 failed by 0.6 of a point
on the high side. Determinism across precisions and the exact batched-equals-unpadded
check say the adapter computes what the checkpoint computes; the released evaluation,
which drops the attention mask after the question, is the path that differs, and
locally it degenerates on left-padded LLaMA batches (first addendum). The paper's number
therefore under-measures this checkpoint, and an adapter error would appear as a
deficit, not an excess.

Amendment, recorded before the audit is read: for this family the gate is a **lower
bound** (`direction: at_least`, accuracy ≥ 51.9% − 3 points), with the two-sided
comparison still printed. In addition the notebook replicates the **released path**
itself (mask dropped, batch 128 as in `test_llama1b.sh`) as a diagnostic with a stated
prediction: it should land near 51.9%. If it does, the paper's figure is explained by the
masking defect and the 3.6-point gap is a reportable correction to the CODI LLaMA-1B
result. If it does not, the paper's path differs from ours in some further way, which is
recorded as unresolved without affecting the audit, whose instrument is the verified
pad-aware path.

### §114 addendum 3: independent cross-check of the 1B figure (2026-10-07)

The full GSM8K evaluation of the pad-aware path was repeated on the local Mac (MPS,
float16, batch 16, 48 new tokens): **732/1319 = 55.50%**, the same count as Kaggle's
float16 and float32 runs at batch 32. Three environments, two batch widths, two
precisions, one number. The checkpoint's accuracy under unpadded-equivalent decoding is
established; what remains open is only whether the released path at batch 128 reproduces
the paper's 51.9% (the notebook's Step 1a). The released-path replication at batch 128
first failed on the T4 with an out-of-memory in the question pass (full 128k-vocabulary
logits for every prompt position); the LLaMA config now requests one position of prompt
logits, which leaves hidden states and generations unchanged (tested).

## 115. Completed §114 at 1B: the structural facts replicate, the magnitudes halve, and the compute-store pairing shifts by one position

Run 2026-10-07, code `d61d0ae`, CODI LLaMA-3.2-1B-Instruct through the §114 adapter,
pad-aware path, gate passed at 55.50% (lower bound vs the paper's 51.9%), 512 fit
questions, derangement pairs, no training, 1,014 s. Baseline on the pool: first-token
accuracy 0.945, native exact match 0.938 (GPT-2 on the same protocol: 0.822 / 0.805);
99.6% of pairs differ. Backbone 16 layers; value groups 0–10 / 11–12 / 13–15.

### First-token change rate by slot and route (GPT-2 §109 values in brackets)

| slot | state | k | v | kv | v L0–10 | v L11–12 | v L13–15 | state+kv |
|---|---|---|---|---|---|---|---|---|
| 0 | **0.117** [0.137] | 0.037 | 0.104 | 0.059 [0.424] | 0.025 | 0.057 | 0.016 | 0.176 |
| 1 | 0.035 [0.305] | 0.031 | **0.135** | 0.062 [0.117] | 0.006 | **0.100** | 0.016 | 0.180 |
| 2 | 0.018 [0.168] | 0.025 | 0.029 | 0.035 [0.238] | 0.008 | 0.018 | 0.004 | 0.043 |
| 3 | **0.176** [0.369] | 0.016 | 0.014 | 0.008 [0.078] | 0.014 | 0.004 | 0.004 | 0.184 |
| 4 | 0.047 [0.059] | 0.043 | **0.189** | 0.070 [0.275] | 0.020 | **0.129** | 0.014 | 0.254 |
| 5 | 0.000 [0.000] | 0.014 | 0.033 | 0.027 [0.039] | 0.006 | 0.020 | 0.000 | 0.027 |

Tails: `hidden_all` 0.414 (accuracy 0.580); `k_all` 0.193; `v_all` **0.639**; `kv_all`
0.508 (accuracy 0.484); `hidden_kv_all` 0.508, identical to `kv_all` in every statistic;
`v_all_11_12` 0.471; `v_all_13_15` 0.055; toward-donor under the complete transplant
0.038 (null 0.000). Native: slot 3 state 18.4% of answers change (exact match 0.938 →
0.797), slot 1 state 4.3%, slot 5 state 0.0%, slot 5 K/V 3.5%, complete tail 46.1%
(→ 0.529).

### Predictions scored

| prediction (§114) | result |
|---|---|
| P1 parity alternation (odd = state, even = cache) | **half**: slot 3 state-dominant (0.176 vs 0.008), but slot 1 cache-dominant (0.135 vs 0.035) and slot 0's state matters (0.117) |
| P2 terminal slot inert through both routes | holds (state 0.000; K/V 0.027; native 3.5%) |
| P3 `kv_all` ≡ `hidden_kv_all` | holds exactly (0.508 / 0.508 / toward 0.038) |
| P4 values over keys; mid depth group over late | both hold (0.639 vs 0.193; 0.471 vs 0.055) |
| A6 complete transplant donor-directed | fails, as at GPT-2 (0.038) |

### Reading

1. **What is architectural replicates; what is trained moves.** The identity that a
   thought acts only through the K/V its successors write holds exactly, the terminal
   thought is inert, values carry more than keys, the carrier sits in the same relative
   depth (layers 11–12 of 16 ≈ layers 8–9 of 12, about 70–75% of depth), and a
   transplanted tail still does not deliver the donor's answer. These are the facts the
   mechanism paper can state across the two models.
2. **The compute-store pairing exists at 1B but starts one position earlier.** At GPT-2
   the pairs were (1 → 2, 4) and (3 → 4) with position 0 as a question register. At 1B
   slot 0 computes and slot 1 stores (slot 0 state 0.117 feeding slot 1's values 0.135),
   slot 3 computes and slot 4 stores (0.176 → 0.189), and slots 2 and 5 do little either
   way. Parity is not the invariant; the pairing is, and which positions pair is a
   property of the trained model.
3. **The 1B model leans on its workspace about half as much.** Every single-slot and
   tail magnitude is roughly halved relative to GPT-2, and half of the answers survive a
   complete latent-tail transplant (accuracy 0.484 from 0.938, against 0.25 from 0.805 at
   GPT-2). The direct question route is stronger in the stronger model. The §114 note
   that a weaker direct route would show as larger change rates had the sign right and
   the model wrong: the larger model has the stronger direct route. This is the
   cross-scale form of §111's chain-length result: the workspace is used when needed,
   and a more capable readout needs it less on GSM8K.
4. **Values alone disrupt more than keys and values together at 1B** (0.639 vs 0.508),
   the reverse of GPT-2 (0.684 vs 0.748). A donor's keys with its values make a coherent
   memory that the recipient can partly use; donor values behind the recipient's own keys
   do not. Descriptive, recorded.

### Consequence and next

The adapter and the first replication are done; the gate and P3 held, so the §110/§112
twin runs at 1B follow (the directed test of whether a thought transports a value), with
the §113 prediction adapted to the 1B pairing: the carrying thought should be slot 3,
realised through position 4's K/V, and transport should be rarer than at GPT-2 because
the direct route is stronger. The released-path replication (Step 1a) result is to be
recorded when available.

## 116. Preregistered: the directed counterfactual at 1B, both profiles

Designed 2026-10-07 after §115. No training. The §110 (`standard`) and §112 (`long`)
profiles of the directed-counterfactual runner, unchanged in protocol and thresholds, on
CODI LLaMA-3.2-1B-Instruct through the §114 adapter (value groups 0–10 / 11–12 / 13–15,
so `v89` means layers 11–12 and `v1011` layers 13–15 at this depth). The pad-aware GSM8K
gate (lower bound, §114 addendum 2) runs first in the same notebook.

### Predictions, from §111, §113 and §115

- **T1 the tail carries less at 1B.** `kv_all` target below GPT-2's 0.595 (short) and
  0.692 (long); D1/E1 at ≥ 0.50 may fail on short chains; the direct question route is
  stronger in the larger model (§115 point 3).
- **T2 no single-site transport on short chains**, as at GPT-2 (§111): every single
  `state_s` and `v89_s` target ≤ 0.10 pooled.
- **T3 the carrying thought on long chains is slot 3, through position 4's K/V**
  (the 1B pairing, §115 point 2): `state_3` ≥ `state_1` and `kv_4` ≥ `kv_2` on long
  chains, with `state_3` ≈ `kv_4`. E2 (≥ 0.25) is predicted to **fail** because transport
  is rarer at 1B; a pass would mean the long-chain reliance survives the stronger direct
  route and is the more interesting outcome.
- **T4 position 0 is not the question register at 1B.** At GPT-2 `kv_0` was the most
  transportable single site (0.232); at 1B slot 0 is a computing thought (§115), so
  `kv_0` target is predicted small and `state_0` target non-zero.
- **T5 decoding stays redundant**: located rows are located at several slots at once
  and uniquely located rows are rare (< 10%), as at GPT-2.
- Terminal slot: zero transport through either route.

Reading rules as in §110 and §112; each prediction is scored, none is a go/no-go.

### Cost

Gate ≈ 8 min (float16); standard profile ≈ 25–40 min; long profile ≈ 30–50 min on a T4.

## 117. Completed §116: at 1B, long-chain transport through slot 3 replicates at the same magnitude, and the readout now localises it. The thought that decodes the value is the thought that carries it, on 582 rows

Run 2026-10-07, code `96d44ab`, CODI LLaMA-3.2-1B-Instruct, pad-aware path, gate passed
(lower bound), both profiles, 512 pairs each, both directions pooled (1,024 rows). Standard
950 s, long 1,068 s. Baselines 1.000 on both pools (the 1B model solves every gated twin);
long-profile gate: 1,156 of 1,536 candidate pairs solved both ways.

### Standard profile (all chains; GPT-2 §111 in brackets)

Tails: `kv_all` 0.550 [0.595]; `state_all` 0.445 [0.312]; `v89_all` 0.288 [0.281];
`v89_even` 0.087; `v89_odd` 0.062. Single sites: `state_0` **0.125** [0.000], `kv_0`
0.072 [0.232], `kv_1` 0.097, `state_3` 0.080 [0.104], `kv_4` 0.061, `state_1` 0.036, every
`v89_s` ≤ 0.04, slot 5 zero. Native counterfactual exact match: `kv_all` 0.550, `state_3`
0.079. Uniquely located 47% (slot 3: 332 rows, slot 1: 148). Unique specificity: located at
3, state 0.130 vs 0.000 at slot 1, K/V at 4 0.096 vs 0.000 at 2; located at 1, state 0.182
vs 0.000, K/V at 2 0.162 vs 0.000. D1, D2, D3 fail at their thresholds; D4 holds.

### Long profile (n ≥ 3; GPT-2 §113 in brackets)

Tails: `kv_all` 0.671 [0.692]; `state_all` 0.607 [0.595]; `v89_all` 0.481 [0.305];
`v89_even` 0.176; `v89_odd` 0.036. Single sites: `state_3` **0.339** [0.325]; `kv_4`
**0.260** [0.303]; `v89_4` 0.131 [0.047]; `state_1` 0.011 [0.153]; `kv_2` 0.011 [0.158];
`state_0` 0.041; `kv_0` 0.045; `state_5` 0.000; `kv_5` 0.050. Native: `state_3` 33.5% of
answers become the twin's (own 0.611), `kv_all` 66.8%, `v89_4` 12.9%. Strata: n3k2 500
rows with `state_3` ≈ 0.51 and `kv_4` ≈ 0.37; n4k1–k3 ≈ 0.55–0.65; n3k1 ≈ 0.08; k = n ≈ 0.
**Uniquely located 60.2%** (slot 3: 582 rows, slot 1: 34, slot 5: 0; multi-slot 54 of 670
located). Unique specificity at slot 3 (582 rows): **state 0.529 vs 0.000** at slot 1;
**K/V at position 4 0.393 vs 0.000** at position 2. At slot 1 (34 rows): state 0.235 vs
0.000; K/V at 2 0.235 vs 0.000.

| check | result |
|---|---|
| E1 `kv_all` ≥ 0.50 | pass (0.671) |
| E2 max state ≥ 0.25 | **pass** (0.339), predicted to fail |
| E3 unique-location specificity | slot 3 **pass** on 582 rows; slot 1 fails the 0.30 floor at 0.235 on 34 rows with a perfect ratio; the all-sites rule therefore reads "fail" |

### Predictions scored

| | prediction | outcome |
|---|---|---|
| T1 | tail carries less at 1B | marginal: 0.550 vs 0.595 short, 0.671 vs 0.692 long |
| T2 | no single-site transport on short chains | **wrong**: slot 0's state transports 12.5% (GPT-2 0.0) |
| T3 | slot 3 → position 4 carries on long chains; E2 fails | site right (0.339, 0.260; slot 1 and position 2 ≈ 0.01); **E2 passes**, same magnitude as GPT-2 |
| T4 | position 0 is a thought, not a register | right (`kv_0` 0.072 vs 0.232; `state_0` 0.125 vs 0.000) |
| T5 | decoding stays redundant, unique location < 10% | **wrong**: 60% uniquely located, almost all at slot 3 |
| terminal | zero transport | right (state 0.000; K/V 0.050) |

### Reading

1. **Long-chain transport through one thought is scale-stable.** Slot 3's state moves the
   answer to the correct counterfactual in a third of rows at both 124M and 1B (0.325,
   0.339), and position 4's whole K/V behind it carries most of that (0.303, 0.260) while
   the two-layer value block carries less (0.047, 0.131). The §115 halving was a halving
   of *disruption*; transport on problems that need the workspace did not shrink. The
   stronger direct route makes the thoughts harder to break, not less used.
2. **At 1B the readout localises the carrier, and the carrier is specific.** Where GPT-2
   decoded the changed value at slots 1, 3 and 5 together (94% multi-slot), the 1B model
   decodes it at one slot, slot 3, in 60% of rows. On those 582 rows the located
   thought's state carries 53% and the other feeding thought 0%; the store behind it
   carries 39% and the other store 0%. This is the directed result §110 set out to get:
   the thought that decodes a value is the thought that carries it, with the readout
   itself as the locator. At GPT-2 the same contrast rested on 16 pairs because the
   store was replicated; at 1B it rests on 291 pairs in both directions.
3. **The compute-store pair at 1B is (3 → 4), alone.** Slot 1 and position 2, half of the
   GPT-2 ladder, transport nothing at 1B (0.011) even though slot 1's values disrupt
   answers (§115). Slot 0 computes a little on short chains (0.125) and is no longer a
   question register. The pairing is model-specific; its existence is not.
4. **The k-dependence is the same in both models.** Transport is high when the changed
   number enters at the second step of three (or steps 2–3 of four), near zero when it
   enters at the first step, and zero when it enters at the last. The last-step case is
   expected (the quantity is not an intermediate). The first-step case is not explained
   and is recorded as open: a plausible reading is that when every intermediate conflicts
   with the question text the readout's direct route wins, but it has not been tested.
5. **The E3 all-sites rule misfires.** Slot 1 at 1B has 34 uniquely located rows with a
   perfect contrast and a site rate of 0.235; the preregistered floor of 0.30 was set for
   GPT-2's magnitudes. The slot-3 result is the one with the rows; the formal "fail" is a
   rule artifact and is recorded as such without changing the rule after the fact.

### What the two-model record now supports

Across 124M and 1B, inference-only, preregistered: influence is not transport; a complete
latent-tail transplant moves 55–69% of answers and the rest follow the question; no
single site transports on short chains except, at 1B, a weak first thought; on chains of
three or more steps one thought transports the value at a third of rows at both scales,
carried by the whole K/V of the next position and not by a two-layer value block; the
terminal thought is inert at both scales; the readout decodes the value redundantly at
124M and specifically at 1B, and where it is specific the decoded site is the causal site.
The monitoring statement becomes conditional and testable: whether a probe on a thought
reads the load-bearing site depends on whether that model's readout localises, and the
twin protocol measures it in an hour.

### Next

Still owed: the released-path accuracy at batch 128 (notebook §114 Step 1a). The natural
third model is SIM-CoT's CODI-1B (`internlm/SIM_COT-LLaMA3-CODI-1B`), same interface,
trained with per-step decoding supervision: prediction, unique location above 60% and
specificity at both feeding slots. Not built.

## 118. Preregistered: a third model with a different training objective. SIM-CoT's CODI-1B, plus the lost released-path replication of CODI-1B

Designed 2026-10-07 after §117. No training. `internlm/SIM_COT-LLaMA3-CODI-1B` (revision
`6e16fe42`) is the CODI architecture on LLaMA-3.2-1B-Instruct trained with SIM-CoT's
per-step decoding supervision (arXiv 2509.20317): an auxiliary decoder was trained to
reconstruct each explicit reasoning step from the corresponding latent token, then
discarded. The checkpoint carries the same `codi.*` and `prj.*` tensors as CODI-1B plus
the decoder under `decoder.*`, which the loader now drops and reports (whole modules the
architecture does not define). Config `configs/official_simcot_codi_llama1b.yaml`,
identical to the CODI-1B adapter except for the checkpoint and the gate reference
(paper 56.1%, lower bound as in §114 addendum 2).

One notebook, four steps: (0) the released-path replication of **CODI-1B** at batch 128,
mask dropped, which was lost with the previous kernel (prediction unchanged: near 51.9%);
(1) the SIM-CoT GSM8K gate, pad-aware; (2) the §108 audit on SIM-CoT; (3) the §110 and
§112 twins on SIM-CoT. Thresholds unchanged.

### Predictions

- **S1 unique location rises.** Per-step supervision ties each latent token to one
  reasoning step, so the readout should decode a changed value at one slot more often
  than CODI-1B's 60%: predicted ≥ 70% on long chains, with the located slot spread over
  more than one odd position rather than concentrated on slot 3.
- **S2 specificity at both feeding slots.** With ≥ 20 uniquely located rows at each of
  slots 1 and 3, the located thought carries the value and the other does not (E3 at
  both sites). This is where CODI-1B fell short of the all-sites rule.
- **S3 transport magnitude.** Long-chain max single-thought transport ≥ 0.25 (E2) again;
  the step supervision is predicted to raise it above CODI-1B's 0.339, since the thoughts
  are trained to be the steps.
- **S4 the pairing may move.** If each token is one step, the compute-store pairs should
  be (1 → 2) and (3 → 4) both active, unlike CODI-1B's single (3 → 4). Reported, not gated.
- **S5 influence profile** (§108 audit): terminal slot inert, identity exact, values over
  keys, mid group over late, as in both CODI models.
- Gate: pad-aware accuracy ≥ 56.1% − 3 points; the direction of any excess is recorded.

### Cost

6.4 GB download; released-path replication ≈ 10 min; gate ≈ 8 min; audit ≈ 17 min; twins
≈ 35 min. ≈ 1.5 hours on a T4.

### §118 addendum: local verification of the SIM-CoT load (2026-10-07, Mac, MPS float16)

`internlm/SIM_COT-LLaMA3-CODI-1B` loads through the shared wrapper with every one of its
377 architecture tensors matched (parameter fraction 1.000, no missing or unexpected keys);
the 147 `decoder.*` tensors of the training-time step decoder are dropped and reported.
`lm_head` equals `embed_tokens` in the file. Pad-aware batched decoding stops cleanly and
scores 50% on the first 24 GSM8K test questions (CODI-1B scored the same on the same 24;
the full-set gate is the Kaggle run). The notebook pinned at `dba9ce0` needs no change.

## 119. Completed §118: SIM-CoT's CODI-1B. Step supervision splits transport across both feeding thoughts and turns the first latent position into a question register; it does not make the model's own readout slot-specific. The released-path replication does not support the mask explanation of the CODI-1B gap

Run 2026-10-07, code `dba9ce0`, four steps on a T4. Audit 932 s, standard twins 988 s,
long twins 1,069 s.

### Step 0: CODI-1B released path (mask dropped, batch 128): 55.34%

Paper 51.9%, pad-aware 55.50%. The prediction that the released path would reproduce the
paper (§114 addendum 2) **fails**: on CUDA at the authors' batch size the released path
scores within 0.2 of the pad-aware path. The 3.4–3.6 point excess over the paper is
therefore real under both decoding paths and is **not explained by the dropped mask**.
The local MPS/CPU degeneration that motivated the pad-aware path (first addendum) is an
environment-specific failure of the mask-dropped path, not the cause of the paper's lower
figure. What stands: the pad-aware path equals unpadded decoding exactly, which is the
property the instrument needs; the checkpoint scores 55.3–55.5% on GSM8K under either path
on CUDA; why the paper reports 51.9% (SIM-CoT's own rerun of the same baseline reports
52.7%) is unresolved and is to be stated as such, not as a defect in the released
evaluation. The §114 addendum-2 wording is superseded by this paragraph.

### Step 1: SIM-CoT gate

Passed (lower bound against 56.1%); the accuracy is to be entered from the notebook's
Step 1 line when available.

### Step 2: influence audit on SIM-CoT (512 questions; CODI-1B §115 in brackets)

Baseline first-token 0.949, native 0.938. State route: slot 0 0.074, slot 1 **0.141**
[0.035], slot 2 0.111, slot 3 **0.156** [0.176], slot 4 0.053, slot 5 0.000. K/V route:
**position 0 0.510** [0.059], values at position 0 **0.627**, its mid-depth values 0.449;
positions 1–4 K/V 0.05–0.10; position 5 0.031. Tails: `kv_all` ≡ `hidden_kv_all` 0.744,
`v_all` 0.736, `k_all` 0.393, mid-depth values 0.525 vs late 0.086. Identity exact,
terminal slot inert, values over keys, mid over late: S5 holds. Both feeding slots
state-dominant; A1 fails on magnitude (0.14, 0.16 < 0.25).

### Step 3: twins on SIM-CoT

**Standard** (857 of 1,024 candidates solved both ways; 512 pairs; baseline 1.000):
`kv_0` **0.537** target [CODI-1B 0.072; GPT-2 0.232], `v89_0` 0.242; `kv_all` 0.624;
`state_all` 0.150; every thought state ≤ 0.07 (`state_1` 0.070, `state_3` 0.034);
`kv_2` 0.069, `kv_4` 0.032. Native: `kv_all` 0.624, `state_1` 0.069. Located 38%,
uniquely located 24%, almost all at slot 1 (238 rows), and at those rows slot 1's state
transports **0.029**: decodable there, not carried there.

**Long** (1,165 of 1,536; 512 pairs; baseline 1.000): `state_1` **0.191** [0.011],
`state_3` **0.247** [0.339], `kv_2` **0.185** [0.011], `kv_4` **0.229** [0.260], `kv_0`
0.130, `state_0` 0.038, slot 5 0.000 / 0.044; `kv_all` 0.729 [0.671], `state_all` 0.626,
`v89_all` 0.471, `v89_even` 0.379, `v89_odd` 0.067. Native: `kv_all` 0.724, `state_3`
0.246, `state_1` 0.190. Strata: at n3k2 (488 rows) `state_1` ≈ 0.41 and `state_3` ≈ 0.33,
`kv_2` ≈ `kv_4` ≈ 0.30; n3k1 ≈ 0.2–0.3; k = n ≈ 0. Located 59%, **540 of 600 at several
slots; uniquely located 5.9%** (slot 1: 42, slot 3: 12). E1 passes (0.729); **E2 fails by
0.003** (0.247 vs 0.25); E3 not evaluable at the row floor; the 42-row slot-1 contrast is
0.214 vs 0.095 (state) and 0.214 vs 0.071 (K/V).

### Predictions scored

| | prediction | outcome |
|---|---|---|
| S1 | unique location ≥ 70%, spread over slots | **wrong**: 5.9%, as redundant as GPT-2 (3.9%), far below CODI-1B (60%) |
| S2 | specificity at both feeding slots | not evaluable; weakly positive at slot 1 on 42 rows |
| S3 | long-chain transport above 0.339 | **wrong**: per-thought maximum 0.247; the two feeding thoughts together carry about as much as CODI-1B's one |
| S4 | both pairs (1 → 2) and (3 → 4) active | **right**: 0.191 / 0.185 and 0.247 / 0.229, against CODI-1B's 0.011 / 0.011 and 0.339 / 0.260 |
| S5 | influence profile replicates | right |
| Step 0 | released path near 51.9% | **wrong**: 55.3% |

### Reading

1. **Step supervision redistributes the carrying; it does not concentrate it.** With
   each latent token trained to decode its own step, the value is carried by both
   feeding thoughts, each through the K/V of the position after it, at roughly half
   CODI-1B's single-thought rate. The compute-store ladder predicted in §109 for GPT-2
   appears in its cleanest form here, (1 → 2) and (3 → 4), as a consequence of the
   training objective. The pairing is trained, and now one training change moved it in
   the predicted direction.
2. **The model's own readout is not what SIM-CoT supervised.** SIM-CoT's auxiliary
   decoder read the latent tokens through its own network; the tied output head of the
   model, our locator, decodes the changed value at every odd slot at once, as at GPT-2.
   Unique location collapses from 60% (CODI-1B) to 6%. So readout localisation is not a
   function of how faithful the thoughts are to the steps; CODI-1B, with no step
   supervision, is the model whose own head localises. Any monitoring claim based on
   "the thoughts decode the steps" must say *which* readout, because the one that is
   free at inference and the one that was trained can disagree.
3. **The first latent position becomes a question register under step supervision.**
   Position 0's K/V transports the counterfactual in 54% of short-chain rows, the largest
   single-site transport measured in any model, and dominates influence (0.51, values
   0.63). On short chains the SIM-CoT model answers from a copy of the question written
   into the first latent position, and the thoughts transport nothing (all ≤ 0.07). The
   question register was weak at CODI-1B (0.07) and intermediate at GPT-2 (0.23).
4. **The three-model invariants.** Identity exact; terminal thought inert; values over
   keys; the carrier in the same relative depth; influence ≠ transport; no thought
   transports on short chains (the register is not a thought); on long chains the feeding
   thoughts transport through the following position's whole K/V; the tail as a whole
   carries 55–73% and the question keeps the rest.
5. **E2 at 0.247 is a threshold artifact**, as E3 was for CODI-1B's slot 1: the rule was
   set for a single carrying thought and SIM-CoT has two. Recorded, not changed.
6. **The evaluation correction loses its proposed cause.** CODI-1B scores 55.3–55.5%
   under both decoding paths on CUDA; the paper's 51.9% is unexplained. The local
   mask-dropped degeneration is real but environment-specific. The correction is reported
   as a measurement with an open cause.

### What the paper now has, and what it does not

Three models, one protocol, preregistered, inference-only: the invariants in point 4, a
training-objective manipulation that moves the pairing as predicted (S4) and does not
move readout localisation as predicted (S1), and a model-specific question register. What
it does not have: a model where the free readout localises *and* was trained to; a
non-CODI architecture; confidence intervals on the headline contrasts (the saved
predictions permit paired bootstraps over pairs). Those are the remaining items before
submission; none needs a GPU beyond the bootstrap.

### §119 addendum: gate figures from the published outputs, and paired bootstrap intervals (2026-10-07)

From the Kaggle dataset `jonraza15/sim-cots-with-a-different-training-objective`
(the full notebook output): **SIM-CoT CODI-1B GSM8K 55.72% (735/1319)** against the
paper's 56.1%, a reproduction within 0.4 points; **CODI-1B released path 55.34%
(730/1319)** against its paper's 51.9%, confirming §119 point 6. So the SIM-CoT paper's
figure reproduces under our adapter and the CODI paper's does not, under either decoding
path; the CODI-1B discrepancy is the paper's, not the adapter's.

Paired bootstrap over pairs (both directions of a twin resampled together, 2,000
resamples, `scripts/analyze_directed_counterfactual_bootstrap.py`), SIM-CoT:

| long chains | target | 95% CI | | short chains | target | 95% CI |
|---|---|---|---|---|---|---|
| `state_1` | 0.191 | [0.164, 0.221] | | `kv_0` | 0.537 | [0.496, 0.578] |
| `state_3` | 0.247 | [0.219, 0.275] | | `kv_all` | 0.624 | [0.580, 0.664] |
| `kv_2` | 0.185 | [0.157, 0.214] | | `state_all` | 0.150 | [0.120, 0.182] |
| `kv_4` | 0.229 | [0.199, 0.259] | | `state_1` | 0.070 | [0.052, 0.091] |
| `kv_all` | 0.729 | [0.692, 0.766] | | `state_3` | 0.034 | [0.020, 0.050] |

Contrasts (long): `state_3 − state_1` +0.056 [+0.015, +0.096]; `kv_4 − kv_2` +0.044
[+0.003, +0.084]; `kv_all − v89_all` +0.258 [+0.230, +0.287]; `state_3 − v89_4` +0.198
[+0.172, +0.226]; `state_1 − v89_2` +0.146 [+0.124, +0.172]. Both feeding thoughts
transport with intervals well clear of zero, and each thought's state carries far more
than the two-layer value block behind it. Short chains: `kv_0 − state_0` +0.529 [+0.487,
+0.571], the question register; every thought state below 0.10 with upper bounds
below 0.10. Uniquely located at slot 1 on long chains (42 rows): state site − other
+0.119 [−0.024, +0.262], K/V store +0.143 [+0.048, +0.262]: consistent with specificity,
not established, as recorded.

The same analyzer applies to the GPT-2 (§111, §113) and CODI-1B (§117) runs once their
notebook outputs are published as datasets; their `predictions.pt` files were not
downloaded at the time. Intervals for those are the remaining item for the paper's
headline table.

### §119 addendum 2: rerun for intervals

The outputs of the GPT-2 (§111, §113) and CODI-1B (§117) twin runs could not be recovered
from Kaggle, so a single notebook (`notebooks/kaggle_twins_rerun_for_intervals.ipynb`)
reruns all four on the current code and computes the paired-bootstrap intervals in place.
The GPT-2 code path is unchanged since those runs (pad-aware off, 12-layer groups), so the
rerun should reproduce the recorded figures up to GPU nondeterminism in rare argmax ties;
any difference beyond a few thousandths is to be recorded. The notebook's intervals, not
the earlier point estimates, go into the paper's table.

## 120. Preregistered: monitors and masks. Readability versus faithfulness of linear monitors on the thoughts, and the necessity of each thought under masking, on all three models

Designed 2026-10-12 after §119. No training. Two instruments, one notebook per model
(GPT-2 with the official reproduction dataset attached; CODI-1B and SIM-CoT with their
gates produced in place), run through the Kaggle API from this machine.

### Instrument A: monitor faithfulness (`scripts/analyze_monitor_faithfulness.py`)

On the long-chain and all-chain twin runs of each model (their saved thought states and
first-token predictions), for every slot: a ridge probe from the slot's state to the tied
embedding of a target number token, decoded by nearest numeric token, five folds assigned
by pair. Targets: the answer's first token and the penultimate intermediate result. The
model's own top-5 readout hit is reported beside it. **Readability** is the probe's
out-of-fold accuracy. **Faithfulness** is the share of rows where, after a swap at that
slot, the probe reads the twin's value correctly *and* the answer became the twin's: what
a monitor's alarm would be worth. **Transport** is the swap result alone.

Predictions, per model: readability is high at several slots and roughly flat across the
odd ones; faithfulness is near zero at the terminal slot in every model and peaks where
transport peaks (GPT-2 slots 1 and 3, CODI-1B slot 3, SIM-CoT slots 1 and 3); on short
chains faithfulness is low everywhere while readability is not. The dissociation
"readable, unfaithful" at the terminal slot is predicted in all three.

### Instrument B: masking (`scripts/run_codi_masking_audit.py`, contract `official_codi_masking_audit_v1`)

Same 512-question pool as §108. Per slot, two masks: `mean` replaces the slot's output
state by the pool mean; `mask` hides the slot's K/V from every later position through the
attention mask (on the mask-carrying path; forced on for GPT-2 and recorded as such, the
baseline measured on the same path). Tails: all slots, even, odd. Outcomes: first-token
accuracy drop against the unmasked baseline and change rate, split by chain length at
three steps. Checks: **K1** on short chains no single mask costs more than 5 points;
**K2** on long chains masking the carrying slot(s) costs at least 10 points (GPT-2: slots
1 and 3; CODI-1B: slot 3; SIM-CoT: slots 1 and 3); **K3** the terminal slot costs at most
2 points anywhere. Reported, not gated: the position-0 mask on short chains, predicted to
cost SIM-CoT ≥ 10 points (its question register) and the others little.

### Reading rules

A passes with K1–K3 passing establishes necessity and sufficiency together: the thoughts
that carry values are the ones the answer needs, only on problems that need them, and the
terminal thought is neither. A readable-unfaithful terminal slot in all three models is
the figure the monitoring claim rests on. K2 failing means the model has redundant
carriers (masking one is compensated), which the swap results would then have overstated.

### §120 addendum: first monitor-faithfulness result, SIM-CoT CODI-1B (local, from the published twin outputs, 2026-10-12)

Ridge probes per slot, five pair-aligned folds, nearest numeric token over a vocabulary
of 1,110 integer tokens. The answer-token target is uninformative: readability 0.03 at
every slot in both runs, in line with §53 (the thoughts hold intermediates, not the final
answer), so the penultimate intermediate is the monitor target from here on.

Long chains (512 pairs, 978 indexable rows), penultimate intermediate:

| slot | readability (probe) | readout top-5 | faithfulness | transport |
|---|---|---|---|---|
| 0 | 0.253 | 0.251 | 0.016 | 0.038 |
| 1 | 0.616 | 0.748 | **0.206** | 0.192 |
| 2 | **0.692** | 0.183 | 0.018 | 0.042 |
| 3 | 0.723 | 0.771 | **0.280** | 0.245 |
| 4 | **0.735** | 0.166 | 0.028 | 0.043 |
| 5 | **0.566** | 0.508 | **0.000** | 0.000 |

All chains (760 indexable rows): readability 0.39–0.67 at slots 1–5, faithfulness ≤ 0.08
everywhere (slot 1 on the long subset 0.14), slot 5 0.000.

Reading. The predicted dissociation is there, and sharper than expected. A trained linear
monitor reads the penultimate intermediate from slots 2, 4 and 5 at 0.57–0.74, yet after a
swap at any of those slots its alarm is confirmed by the model's answer 0–3% of the time;
at slot 5, never. The two carrying thoughts, 1 and 3, are the only slots where the monitor
is faithful (0.21, 0.28), and even there it is faithful only on long chains. The even
slots hold the value in a form the model's own head does not decode (top-5 0.17–0.18)
but a probe does: readable by the monitor, invisible to the model's readout, and causally
inert as states. On short chains every slot is readable and no slot is faithful.

For the paper: readability does not predict faithfulness across slots (rank correlation
near zero on these six points), the model's own readout tracks the carrying thoughts
better than a trained probe does, and the terminal slot is the clean case of a monitor
that would alarm on a value the model never uses.

### §120 addendum 2: GPT-2 results, run through the Kaggle API (2026-10-12)

Kernel `jonraza15/codi-gpt-2-monitors-and-masks`, code `f35f0ef`, 23 GPU-minutes. It
failed at its last cell (the monitor analyzer's numeric-vocabulary bug, fixed in `9ad543d`
and, for GPT-2's slow tokenizer, in the commit recording this addendum); the twins,
bootstrap and masking outputs were complete and were pulled; the monitor analysis was run
locally on them with the fixed code.

**Twins reproduce §111 and §113 exactly.** Standard: `state_3` 0.104, `kv_0` 0.232,
`kv_all` 0.595, `v89_all` 0.281; long: `state_1` 0.153, `state_3` 0.325, `kv_2` 0.158,
`kv_4` 0.303, `kv_all` 0.692, `v89_all` 0.305. Same pairs, same numbers to three
decimals: the pipeline is deterministic on the T4.

**Paired bootstrap, 95% over 512 pairs.** Long: `state_3` 0.325 [0.293, 0.358];
`state_1` 0.153 [0.131, 0.177]; `kv_4` 0.303 [0.271, 0.334]; `kv_2` 0.158 [0.135, 0.183];
`kv_all` 0.692 [0.652, 0.731]; `v89_all` 0.305 [0.272, 0.339]; `state_3 − v89_4` +0.278
[+0.249, +0.309]. Short: `kv_0` 0.232 [0.199, 0.269]; `kv_all` 0.595 [0.555, 0.637];
`state_3` 0.104 [0.085, 0.127]. Located at slot 1 (32 rows): state site − other +0.219
[+0.094, +0.375], which replaces the "thin" reading of §113 point 4 with an interval
clear of zero.

**Masking (contract `official_codi_masking_audit_v1`, 512 questions, 249 short / 263
long, mask-carrying path forced on; baseline 0.8125).** K1, K2, K3 all pass.

| accuracy drop (points) | slot 0 | 1 | 2 | 3 | 4 | 5 | all | even | odd |
|---|---|---|---|---|---|---|---|---|---|
| short, mean-ablate state | 0.4 | 0.4 | 2.0 | 0.0 | 0.8 | 0.0 | 8.8 | | |
| short, mask K/V | 3.6 | 2.4 | 0.8 | 1.2 | 1.2 | 0.8 | 29.3 | 40.6 | 8.4 |
| long, mean-ablate state | 4.6 | **12.2** | 9.1 | **12.5** | 3.0 | 0.0 | 45.2 | | |
| long, mask K/V | **37.6** | 20.2 | 12.2 | 4.6 | 13.7 | 1.9 | 52.9 | 59.7 | 26.2 |

Reading. On short chains no single thought is necessary (largest cost 3.6 points, the
question register's K/V). On long chains the two carrying thoughts are necessary as
*states* (12 points each) and the even positions plus position 0 are necessary as
*memory* (K/V masks of 12–38 points; the even positions together cost 60 points, the odd
ones 26). The terminal slot costs nothing anywhere (≤ 1.9). Necessity and sufficiency now
agree: the compute-store ladder of §109 is where the answer is both carried and needed,
and position 0's K/V, the question register, is the single most necessary memory on long
chains (38 points) while transporting only on short ones.

**Monitor faithfulness (penultimate intermediate, long chains, 982 rows).**

| slot | readability (probe) | readout top-5 | faithfulness | transport |
|---|---|---|---|---|
| 0 | 0.094 | 0.000 | 0.000 | 0.000 |
| 1 | 0.333 | 0.673 | **0.193** | 0.155 |
| 2 | **0.456** | 0.000 | 0.000 | 0.000 |
| 3 | 0.402 | 0.760 | **0.403** | 0.327 |
| 4 | **0.536** | 0.000 | 0.000 | 0.000 |
| 5 | 0.415 | **0.757** | **0.000** | 0.000 |

The same dissociation as SIM-CoT, with one sharper feature: the terminal slot is the
slot the model's own head reads *best* (0.757, above slot 3) and the one whose reading
is never confirmed by behaviour. The even slots are the most probe-readable (0.46, 0.54),
invisible to the model's head (0.000), and transport nothing. Readability and faithfulness
are uncorrelated across slots in both models measured so far. On all chains (740 rows)
every slot is readable (0.22–0.67) and faithfulness is ≤ 0.10 everywhere.

### §120 addendum 3: SIM-CoT CODI-1B, full pipeline through the Kaggle API (2026-10-12)

Kernel `jonraza15/sim-cot-codi-1b-monitors-and-masks`, code `9ad543d`, completed end to
end. Twins reproduce §119 to three decimals (long: `state_1` 0.191, `state_3` 0.247,
`kv_2` 0.185, `kv_4` 0.229, `kv_all` 0.729; short: `kv_0` 0.537, `kv_all` 0.624), and the
in-notebook monitor table equals the local one in the first addendum. Deterministic on the
second model as well.

**Masking (512 questions, 249 short / 263 long, pad-aware path native to this model;
baseline 0.949).** K1 pass, K3 pass, **K2 fails at slot 3 by 0.9 of a point.**

| accuracy drop (points) | slot 0 | 1 | 2 | 3 | 4 | 5 | all | even | odd |
|---|---|---|---|---|---|---|---|---|---|
| short, mean-ablate state | 0.0 | 0.4 | 0.8 | 0.0 | 0.0 | 0.0 | 2.8 | | |
| short, mask K/V | 4.4 | 0.0 | 0.4 | 0.0 | 0.4 | 0.0 | 42.2 | 40.6 | 0.0 |
| long, mean-ablate state | 5.7 | **10.6** | **11.4** | **9.1** | 2.7 | 0.0 | 59.3 | | |
| long, mask K/V | **58.6** | 9.5 | 11.4 | 4.6 | 8.4 | 3.0 | 76.0 | 63.5 | 15.2 |

Reading. The register dominates: hiding position 0's K/V costs 59 points on long chains
(GPT-2: 38), while hiding all three odd positions' K/V costs 15. The two carrying thoughts
are each necessary as states at about 10 points (slot 3 at 9.1, under the 10-point floor:
with two carriers, ablating one is partly compensated, the case the §120 reading rule
named), and so is slot 2's state (11.4), which feeds slot 3. On short chains nothing
single is necessary (≤ 4.4 points) even though position 0's K/V *transports* 54% of
answers there: the register is read when present and recomputed from the question when
absent, which is what a copy of the question should do. The terminal slot costs ≤ 3.0.

The three-model masking picture: short chains survive any single mask in every model;
on long chains the carrying thoughts are necessary as states (9–13 points each) and the
even positions plus the register are necessary as memory, the register increasingly so
with step supervision (GPT-2 38, SIM-CoT 59 points); the terminal slot is never needed.
CODI-1B's run is pending.

### §120 addendum 4: CODI-1B through the Kaggle API (2026-10-12)

Kernel `jonraza15/codi-llama-1b-monitors-and-masks`, code `f35f0ef`, failed at the known
last cell; twins, bootstrap and masking pulled; monitor analysis run locally with the fixed
analyzer. Twins reproduce §117 exactly (long: `state_3` 0.339 [0.304, 0.375], `kv_4` 0.260
[0.229, 0.291], `state_1` 0.011, `kv_all` 0.671 [0.633, 0.710]; uniquely located 60.2%;
located-at-3 state site − other **+0.529 [+0.488, +0.570]**, store +0.393 [+0.356, +0.433],
582 rows).

**Masking (baseline 0.945).** K1 pass, K3 pass, **K2 fails outright**: on long chains
mean-ablating slot 3 costs 2.7 points and hiding its K/V 0.0; position 4's K/V 4.6; all
six states 16.7; all K/V 38.8 (even 16.3, odd 3.4). Short chains: nothing above 0.8.

**Monitor faithfulness, long chains (968 rows, penultimate intermediate).**

| slot | readability (probe) | readout top-5 | faithfulness | transport |
|---|---|---|---|---|
| 0 | 0.273 | 0.142 | 0.019 | 0.041 |
| 1 | 0.146 | 0.033 | 0.007 | 0.011 |
| 2 | 0.360 | 0.059 | 0.020 | 0.009 |
| 3 | 0.791 | **0.921** | **0.362** | 0.336 |
| 4 | **0.838** | 0.809 | 0.048 | 0.044 |
| 5 | 0.806 | 0.043 | **0.000** | 0.000 |

## 121. Completed §120 on three models: monitors are readable where they are not faithful; thoughts are sufficient where they are not necessary; the terminal slot is neither

Three kernels run through the Kaggle API on 2026-10-12 (3.5 GPU-hours), all twin runs
reproducing their earlier numbers to three decimals, now with paired-bootstrap intervals.

### Monitor faithfulness, long chains, penultimate intermediate (readability of a trained probe / faithfulness of its alarm)

| slot | GPT-2 | CODI-1B | SIM-CoT |
|---|---|---|---|
| 0 | 0.09 / 0.00 | 0.27 / 0.02 | 0.25 / 0.02 |
| 1 | 0.33 / **0.19** | 0.15 / 0.01 | 0.62 / **0.21** |
| 2 | 0.46 / 0.00 | 0.36 / 0.02 | 0.69 / 0.02 |
| 3 | 0.40 / **0.40** | 0.79 / **0.36** | 0.72 / **0.28** |
| 4 | 0.54 / 0.00 | 0.84 / 0.05 | 0.74 / 0.03 |
| 5 | 0.42 / **0.00** | 0.81 / **0.00** | 0.57 / **0.00** |

In every model the most probe-readable slot is one whose monitor is never or almost never
confirmed by behaviour (GPT-2 slot 4, CODI-1B slot 4, SIM-CoT slot 4), and the terminal
slot is readable at 0.42–0.81 with faithfulness exactly 0.000 in all three. Faithfulness
is confined to the carrying thoughts and to long chains; on all-chain pools it is ≤ 0.10
at every slot in every model. Rank correlation between readability and faithfulness
across the six slots is negative or near zero in each model. The model's own output head
is a better locator than a trained probe where it localises at all (CODI-1B slot 3 at
0.92), and it fails to decode the even slots that a probe reads easily in GPT-2 and
SIM-CoT. Prediction A of §120 holds in full on three models.

### Masking: accuracy cost on long chains, points (state mean-ablation / K/V mask)

| | GPT-2 | CODI-1B | SIM-CoT |
|---|---|---|---|
| carrying thought(s), state | 12.2, 12.5 | 2.7 | 10.6, 9.1 |
| position 0 K/V (question register) | 37.6 | 3.4 | 58.6 |
| all even K/V / all odd K/V | 59.7 / 26.2 | 16.3 / 3.4 | 63.5 / 15.2 |
| everything | 52.9 | 38.8 | 76.0 |
| terminal slot, either mask | ≤ 1.9 | ≤ 0.8 | ≤ 3.0 |
| largest single cost on short chains | 3.6 | 0.8 | 4.4 |

K1 and K3 hold in all three. K2 holds at GPT-2, fails narrowly at SIM-CoT's second carrier
(9.1 vs 10) and fails outright at CODI-1B. The reading: on short chains no single thought
is necessary anywhere; on long chains the thoughts are necessary in the small model and
in the step-supervised model, and almost dispensable in the plain 1B model even though
one of them transports the value a third of the time with total specificity. Sufficiency
without necessity is the signature of a backup route: the stronger model recomputes from
the question when a thought is removed. Step supervision pulls the thoughts, and
especially the question register, back into the critical path (position 0's K/V costs
59 points at SIM-CoT, 38 at GPT-2, 3 at CODI-1B).

### What the paper can now say, with intervals

1. Influence is not transport (three models). 2. Transport is gated by chain length and
stable across scale (0.33 [0.29, 0.36], 0.34 [0.30, 0.38], 0.25 + 0.19 at the two
carriers). 3. The carrying pairing is trained, not fixed, and one training change moves it
as predicted. 4. The terminal thought is readable, unfaithful and unnecessary in every
model. 5. A linear monitor's readability does not predict its faithfulness; the most
readable slot is routinely an inert one. 6. Necessity varies with model strength and
training in a way sufficiency does not, so "which thought matters" has two answers that
the swap and the mask give separately. 7. The CODI-1B benchmark figure is 55.3–55.5%, not
51.9%, under either decoding path, cause unknown.

### Decision

The experimental program is complete. No further GPU runs are planned for the paper. The
outputs of all three kernels are in `outputs/kaggle_runs/` (not versioned) and in the
Kaggle kernels' output tabs; publishing them as datasets is the one bookkeeping step left.

## 122. Academic audit of §108–§121: an erratum on the CODI-1B figure, novelty against the 2025–2026 literature, and what the findings are for

Written 2026-10-12 after the program closed in §121. Literature checked on the same day
(arXiv listings, HTML full texts where available, the CODI EMNLP PDF). No new runs.

### Erratum: the CODI-1B benchmark figure was never discrepant

From §114 onward the ledger, both LLaMA configs and three notebooks carried 51.9% as the
CODI paper's LLaMA-3.2-1B-Instruct GSM8K result, and §119 point 6 and §121 point 7
recorded our 55.3–55.5% as an unexplained excess. **51.9% is Table A4 of the paper, the
β ablation (β = 20 row), not the main result.** The main result, Figure 3 (GSM8K, bottom
row), is **55.6%** (CoT-SFT 61.6%, Coconut 45.3%, iCoT 19.0%, No-CoT-SFT 30.9%). The
released checkpoint therefore reproduces the paper:

| path | accuracy | vs Figure 3 (55.6%) |
|---|---|---|
| pad-aware, float16 and float32 (§114 addendum 2) | 55.50% (732/1319) | −0.1 |
| released path, mask dropped, batch 128 (§119 step 0) | 55.34% (730/1319) | −0.3 |

The SIM-CoT paper's "CODI 51.9%" baseline (ICLR 2026, arXiv 2509.20317) and LOTUS's
"CODI 52.7" (arXiv 2606.31779) both sit below the main figure; the former is the
Table A4 number. Our adapter is clean; the §114 addendum 2 amendment to a lower-bound gate
was a correction to a wrong reference, not to a wrong measurement. The config
`configs/official_codi_llama1b.yaml` is restored to a two-sided gate against 0.556 (both
measured paths fall inside ±3 points; a new test pins this). The SIM-CoT config keeps its
lower bound (its paper reports 56.1% without an interval; measured 55.72%). The three
notebook builders that print "paper 0.519" are not re-pinned: the constant was a label on
a prediction, the gates they ran were lower bounds that pass under either reference, and
re-pinning would invalidate nothing and verify nothing. §114 addendum 2, §119 point 6 and
§121 point 7 are superseded by this section.

### Novelty audit, claim by claim

Closest prior work found, and what remains ours. "Prior" means reported before our run
on a comparable object; "ours" means not found anywhere.

1. **Influence is not transport.** Prior: Cywiński, Bussmann, Conmy, Engels, Nanda,
   Rajamanoharan (Alignment Forum, 22 Dec 2025) patched single latent vectors of a
   self-trained CODI on LLaMA-3.2-1B with averages from prompts with different
   intermediate values and found the 3rd and 5th vectors (our slots 1 and 3, counting
   from the BOT vector) store the two step values and steer the answer at a "modest" flip
   rate, on 20 synthetic templates with exactly two intermediate steps, and left more
   steps as an open question. SCIT (Ding, Huang & Yang, EMNLP 2026) reported near-perfect
   target wins on same-template pairs at layers 8–9 values. Li et al. (ICML 2026,
   2602.08783) report flip rates of 0.1–0.2 under zero-overwrite at single steps on the
   official checkpoints, no counterfactual pairs. Aswal, Palmeira Ferraz, Zhou & Peyrard
   (2606.12689) report graded utilisation under causal tracing on self-trained GPT-2.
   Ours: the same pairs scored two ways (random donor: 0.3–0.6 of answers change;
   directed twin: ≤ 0.10 follow the number on ordinary chains), on official checkpoints
   and natural GSM8K, with a target/retain/other outcome and bootstrap intervals. The
   **chain-length gate** (transport ≤ 0.10 for n < 3, 0.33/0.34/0.25+0.19 for n ≥ 3) is
   not in any of the four; Cywiński et al. name it as the open question.
2. **Two routes of a thought, and the ladder.** Prior: SCIT swapped values only; Li et al.
   overwrite the state and recompute everything downstream; "The Residual Stream Is All
   You Need" (2603.19664) shows K/V are deterministic in the residual when recomputed.
   Ours: the decomposition of one position into what it feeds forward and what it leaves
   in the cache when the cache is *not* recomputed, the identity `kv_all ≡
   hidden_kv_all`, the parity alternation at GPT-2 (odd computes, even stores at layers
   8–9), and the observation that the **pairing is trained**: (1,3) at GPT-2, 3 at
   CODI-1B, (1,3) again under step supervision. Not found elsewhere.
3. **The terminal thought is inert.** Prior, in part: Cywiński et al. found random
   patches on the last two vectors harmless and accuracy peaking at five iterations;
   the CODI paper's Figure 5 peaks at six. Ours: on three official checkpoints, through
   both routes, with the monitor consequence (readable at 0.42–0.81, faithful at 0.000,
   masking cost ≤ 3 points). The finding is partly prior; the three-model, two-route,
   monitor-facing form is ours.
4. **Readability does not predict faithfulness; the most readable slot is inert.** Prior
   in principle: decodability ≠ causality is established outside latent reasoning
   (Open Problems in MI 2501.16496; "Decodability is Not Causality" 2609.18080;
   "Single-Position Intervention Fails" 2605.04061, 100% probe / 0% transfer; the
   counting-ViT study 2510.09794, where the dissociation runs both ways). Aswal et al.
   show logit-lens patterns appear in controls without recurrence. Ramjee et al. (ICLR
   2026) deploy probes on continuous thoughts with no causal test. Ours: the first
   **per-slot measurement of a monitor's alarm-confirmation rate on latent-CoT models**,
   on three checkpoints, showing the dissociation at the slot level and the sign of the
   rank correlation. Novel in setting and in the quantity measured, not in principle;
   the paper must say so.
5. **Sufficiency without necessity, and necessity depends on training.** Prior: Jin,
   Yang & Wang (2607.06648) report accuracy retained when latent computation is removed
   and counterfactual responsiveness falling along training; Aswal et al. report
   CODI GPT-2 arithmetic falling 41.8 → 25.6 when thoughts are removed; Li et al. report
   that stronger backbones flip less. Ours: swap and mask on the *same* pairs and models,
   showing that the two measures agree at GPT-2 and SIM-CoT and diverge at CODI-1B
   (transport 0.34, masking cost 2.7 points), plus the **question register at position 0**
   (K/V mask costs 59 points at SIM-CoT, 38 at GPT-2, 3 at CODI-1B; transport 0.54 on
   short chains at SIM-CoT). The register and the training-dependence of necessity are not
   found elsewhere.
6. **Step supervision moves the carrier.** No prior mechanistic comparison of SIM-CoT
   against its CODI base on the same backbone exists; Duraipandian et al. (2607.09698)
   compare dynamics only. Ours, with a prediction made before the run (§118) and scored.
7. **CODI-1B accuracy.** Withdrawn as a finding (erratum above). It is a replication.

### What a referee will raise

- One domain (GSM8K) and one method family (CODI and a CODI variant); no Coconut, no 8B.
- Long-chain pools are small (E3 thin in §113; unique location 3.9% / 60% / 6%); the
  intervals are honest but wide at the two carriers of SIM-CoT.
- One probe family (ridge to the tied embedding); a referee will ask for a tuned-lens or
  MLP probe before accepting "readable but unfaithful".
- Outcome is the first answer token; full-answer agreement should be reported too.
- Masking and mean-ablation move the input off-distribution; the K/V mask is the cleaner
  of the two and should lead.
- Cywiński et al. must be cited as the closest prior and our twins framed as the
  natural-data, three-model, chain-length-resolved extension of their result.

### What the findings are for

1. **The paper.** Core claims 2, 4, 5 and 6, with 1 and 3 as the setup: "readable is not
   used, used is not needed" on three official checkpoints, inference-only, preregistered.
2. **A placement protocol for latent monitors.** The audit costs about one GPU-hour per
   model, needs no training, and returns per slot: transport, alarm confirmation, and
   masking cost. A monitor should be placed only where the first two are non-zero. That is
   the direct answer to Ramjee et al.'s deployment question and to D3 of the paper review.
3. **A training lever for monitorability.** Step supervision (SIM-CoT) moves the thoughts
   and the question register into the critical path (K2 nearly holds, position 0 costs
   59 points). If one wants thoughts a monitor can rely on, that is the training change to
   test, with Jin et al.'s trajectory analysis as the companion.
4. **A transport benchmark for latent-CoT methods.** Twin pairs with a competence gate,
   the n ≥ 3 split and the target/retain/other outcome are method-agnostic; any new
   latent-reasoning method can be scored on them from its released checkpoint.
5. **Follow-ups in order of value:** Coconut on the same pairs (does transport exist at all
   without CODI's distillation?); SVAMP and GSM-Hard twins for out-of-domain transport;
   a second probe family; an 8B CODI checkpoint if one is released.

### Sources checked for this section

Cywiński et al., Alignment Forum, 2025-12-22 (post YGAimivLxycZcqRFR); Li et al.,
"Dynamics Within Latent Chain-of-Thought", ICML 2026, arXiv 2602.08783; Aswal et al.,
"Observable Patterns Are Not Explanations", arXiv 2606.12689; "The Residual Stream Is All
You Need", arXiv 2603.19664; "Decodability is Not Causality", arXiv 2609.18080;
"Single-Position Intervention Fails", arXiv 2605.04061; Jin et al., arXiv 2607.06648;
Duraipandian et al., arXiv 2607.09698; CODI, EMNLP 2025 (Figure 3, Table A4); SIM-CoT,
ICLR 2026, arXiv 2509.20317; LOTUS, arXiv 2606.31779; PLaT, arXiv 2601.21358; and the
papers already cited in `docs/PAPER_REVIEW_ULTERIOR_MOTIVES_AND_DIRECTIONS.md`.

## 123. Preregistered: the Latent Monitor Audit, one standardised card per model × pool × environment

Designed 2026-10-12 after §122. Contract `latent_monitor_audit_card_v1`. No training.

### Why

§121 was assembled by hand from six JSON files per model, with the carrying slots for the
masking audit typed in from the twin results. To turn the findings into an instrument
that can be run on any checkpoint, any chain-annotated dataset and any GPU, and compared
afterwards, one driver must produce one card with one schema and fixed thresholds, and
one comparison must flag disagreements. The runners of §110, §112 and §120 keep their
contracts; they gain a `--pool` argument whose default reproduces the earlier sampling
byte for byte (same `sample_splits`, same hashes).

### Pools (rows with an equation chain; the twin and the mask need the chain)

| pool | source | rows | chains ≥ 3 steps | long profile |
|---|---|---|---|---|
| `gsm8k_aug_train` | zen-E/GSM8k-Aug, fit split (+extra for `long`), as §110/§112 | 2,048 (+14,336) | yes | yes |
| `gsm8k_test` | openai/grade-school-math test.jsonl, calculator annotations joined as the chain, last result must equal `####` | 1,206 of 1,319 (666 perturbable) | yes | yes |
| `svamp` | ChilleD/SVAMP test.json, `Equation` as a one-step chain, integer answers | 300 (273 perturbable) | 0 | no (control) |

Eval pools are deduplicated on the normalised question, shuffled with the §110 data seed
and hashed; the hash is on the card. Rows go through the same `prepare_row` eligibility
as the training pool.

### The card

`model` (config, checkpoint sha, base model, layers), `pool` (name, hash, size, step
histogram), `environment` (python, torch, transformers, peft, device name, CUDA
capability, dtype, batch size), `gate` (accuracy, published figure, status), per slot
0–5: transport short / long with the paired-bootstrap interval, K/V transport, probe
readability (long, penultimate intermediate), faithfulness, masking cost short / long
(max of state mean-ablation and K/V mask), and a role; `registers` (position-0 K/V:
transport, masking cost); `tails` (`kv_all` transport, `mask_all` / `mean_all` cost);
`fingerprints` (sha256 of each twin run's predictions and pairs, for cross-GPU
comparison); `stage_seconds`; `checks`; `verdict`.

### Thresholds, fixed now

- carrier: long-chain state transport ≥ 0.15 (on the three §120 runs this must reproduce
  the hand-chosen sets {1,3}, {3}, {1,3}; if it does not, the card is right and §120 was
  typed in wrong, and the ledger says so);
- short-chain ceiling: every single-site transport ≤ 0.10, position 0's K/V excepted (it is the
  question register, §111, reported separately and judged by its masking cost);
- store: K/V transport ≥ 0.15 on long chains at a position whose state does not carry (the
  even positions of §109's ladder); inert: state and K/V transport ≤ 0.05; readable: probe
  readability ≥ 0.30;
- placement: a carrier whose faithfulness ≥ 0.10;
- necessary: masking cost ≥ 10 points on long chains (K2 of §120); register: position-0
  K/V mask cost ≥ 10 points on long chains;
- terminal: transport ≤ 0.05, faithfulness ≤ 0.02, masking cost ≤ 2 points.

Checks: C1 no single site transports on short chains; C2 a carrier exists on long chains
(the chain-length gate); C3 the terminal slot is inert, unfaithful and unnecessary; C4 the
most readable slot is not a placement slot, and the rank correlation between readability
and faithfulness is ≤ 0; C5 every carrier is necessary. Regime: `critical_path` (C5
holds), `backup_route` (carriers exist, C5 fails), `no_transport` (no carrier),
`not_evaluable` (no long profile).

### Predictions, before any new run

- P1 GPT-2 on `gsm8k_test`: carriers ⊆ {1,3} with slot 3 present; C1–C4 hold; regime
  `critical_path`.
- P2 GPT-2 on `svamp`: no carrier on the standard profile (max transport ≤ 0.10), C3
  holds, largest single mask cost ≤ 5 points; regime `no_transport`. The protocol must
  say "nothing here is monitorable" on a pool where nothing is.
- P3 CODI-1B on `gsm8k_test`: carrier {3}, regime `backup_route`.
- P4 SIM-CoT on `gsm8k_test`: carriers {1,3}; position-0 register cost ≥ 10 points.
- P5 GPU invariance: GPT-2 on the default pool, float32, rerun on a P100 (the §120 run was
  on a T4) reproduces the predictions fingerprints exactly and the card to three decimals.
- Backfill (not a prediction, data already seen): the three §120 runs assembled by the
  driver reproduce the §121 tables.

### Cost

GPT-2 ≈ 20 min per pool (twins 7 + 8 min, masking 2 min, gate from the attached
dataset); 1B ≈ 45 min per pool plus the gate. Planned: GPT-2 × {gsm8k_test, svamp,
P100 default}, CODI-1B and SIM-CoT × gsm8k_test ≈ 3.5 h of the 6.0 h left this week.

### §123 addendum: backfill of the three §120 runs, and the kernels launched (2026-10-12)

The driver assembled cards from the §120 outputs without a GPU
(`--from-existing`; `docs/latent_monitor_audit/*.card.{json,md}`, `comparison.md`).
The fixed thresholds reproduce every hand-made call of §121:

| model | carriers (state ≥ 0.15, long) | stores (K/V ≥ 0.15, long) | placement | regime | register cost (pts) |
|---|---|---|---|---|---|
| GPT-2 | {1, 3} | {2, 4} | {1, 3} | critical_path | 37.6 |
| CODI-1B | {3} | {4} | {3} | backup_route | 3.4 |
| SIM-CoT | {1, 3} | {2, 4} | {1, 3} | backup_route (slot 3 costs 9.1 < 10) | 58.6 |

C1–C4 hold on all three; C5 holds at GPT-2 only. The store positions are §109's and
§115's pairings, now derived rather than read off. The comparison is consistent (no
flags) across the three models, as it should be: the flags compare pools and
environments of one model. Code at b4a4b58; notebooks pinned to it. Kaggle kernels
pushed: `lma-codi-gpt-2-on-gsm8k-test` and `lma-codi-gpt-2-on-svamp` (the two-session
limit); CODI-1B and SIM-CoT on `gsm8k_test`, and GPT-2 on the default pool for the GPU
invariance check, follow as slots free. Predictions P1–P5 stand as written.

### §123 addendum 2: five cards from the Kaggle API, predictions scored (2026-10-13)

All five kernels ran on dannyism11 (Tesla T4; jonraza15's queue never started and its two
kernels were deleted unrun), 2.5 GPU-hours in total. Cards and the comparison are under
`docs/latent_monitor_audit/`; raw outputs in `outputs/kaggle_runs/lma/` (not versioned).

| model | pool | pairs std / long | carriers | stores | regime | slot-3 transport long | carrier cost long (pts) | register cost (pts) | C1 C2 C3 C4 C5 |
|---|---|---|---|---|---|---|---|---|---|
| GPT-2 | gsm8k_aug_train (§120) | 512 / 512 | {1,3} | {2,4} | critical_path | 0.325 [0.29, 0.36] | 20.2, 12.5 | 37.6 | ✓ ✓ ✓ ✓ ✓ |
| GPT-2 | gsm8k_aug_train, rerun | 512 / 512 | {1,3} | {2,4} | critical_path | 0.325 | 20.2, 12.5 | 37.6 | ✓ ✓ ✓ ✓ ✓ |
| GPT-2 | gsm8k_test | 234 / 103 | {3} (slot 1 at 0.126 [0.08, 0.18]) | {0 register, 4} | backup_route | 0.359 [0.28, 0.44] | 6.5 | 18.7 | ✓ ✓ ✓ ✓ ✗ |
| GPT-2 | svamp | 100 / — | none | none | no_transport | — (max short 0.045) | — (max single mask 1.3) | — | ✓ – ✓ – – |
| CODI-1B | gsm8k_aug_train (§120) | 512 / 512 | {3} | {4} | backup_route | 0.339 [0.30, 0.38] | 2.7 | 3.4 | ✓ ✓ ✓ ✓ ✗ |
| CODI-1B | gsm8k_test | 312 / 152 | {3} | {4} | backup_route | 0.296 [0.23, 0.37] | 3.8 | 4.3 | ✓ ✓ ✓ ✓ ✗ |
| SIM-CoT | gsm8k_aug_train (§120) | 512 / 512 | {1,3} | {2,4} | backup_route (9.1 < 10) | 0.247 | 10.6, 9.1 | 58.6 | ✓ ✓ ✓ ✓ ✗ |
| SIM-CoT | gsm8k_test | 319 / 168 | {1,3} | {0 register, 2, 4} | backup_route | 0.196 [0.14, 0.25] | 9.8, 4.3 | 32.5 | ✓ ✓ ✓ ✗ ✗ |

Gates on the test-pool runs: GPT-2 43.59% (paper 43.7%), CODI-1B 55.50% (55.6%, two-sided
after §122), SIM-CoT 55.72% (56.1%).

**Predictions scored.**

- P1 (GPT-2, gsm8k_test): carriers ⊆ {1,3} with 3 present, C1–C4 hold: **holds**. Regime
  `critical_path`: **wrong**, it is `backup_route`. Masking slot 3 costs 6.5 points on the
  original GSM8K test questions against 12.5 on the GPT-4-augmented training rows (the
  intervals of transport overlap, 0.359 vs 0.325). The thought is used as much and needed
  about half as much on the natural problems. The comparison flags this as the single
  disagreement across the eight cards; slot 1's crossing of the carrier threshold (0.126
  vs 0.153, overlapping intervals) is recorded as a threshold-edge note.
- P2 (GPT-2, svamp): **holds** in full. Max single-site transport 0.045, largest single
  mask cost 1.3 points, terminal inert, verdict "nothing here is monitorable". One rule
  was clarified to express it: a one-step pool whose standard profile shows no transport
  reads `no_transport`, not `not_evaluable` (the prereg's P2 said so; the code did not).
- P3 (CODI-1B, gsm8k_test): **holds**. Carrier {3}, store {4}, backup route, interval
  overlapping the training pool.
- P4 (SIM-CoT, gsm8k_test): **holds**. Carriers {1,3}, position-0 register costs 32.5
  points (and transports 0.66 of short-chain twins through its K/V alone). Not predicted:
  C4 fails here. The most readable slot is carrier 3 (0.56, faithfulness 0.26) and the
  rank correlation is +0.31. On the training pool SIM-CoT's slots 3 and 4 were a near tie
  (0.72 / 0.74). The "most readable slot is inert" statement holds for GPT-2 and CODI-1B on
  both pools and for SIM-CoT on one; the paper states it that way.
- P5 (GPU invariance): **holds as a session-invariance result, not as written.** The rerun
  landed on a Tesla T4 again (Kaggle assigns the type; the P100 could not be requested
  through the API), on another account, a day later: both twin runs' predictions
  fingerprints are byte-identical to the §120 run and every card number agrees to the
  last digit. Cross-architecture invariance remains untested.

**Two code corrections made while assembling, both to derived quantities, none to
measurements:** C1 reads short-chain K/V transport from the strata (the all-chain pool of
`gsm8k_test` is two-thirds long chains); re-assembled cards carry the kernel's own
environment and gate rather than the assembling machine's.

**What the five cards add to §121.** (i) The chain-length gate, the terminal result and
the ladder (odd carries, even stores) transfer from the augmented training rows to the
original GSM8K test questions for all three models. (ii) Necessity does not transfer for
GPT-2: on natural questions its carrier is dispensable, which moves GPT-2 toward the 1B
picture and makes "sufficiency without necessity" the common case rather than the 1B
exception. (iii) The question register is the dominant single site on short natural
chains for SIM-CoT (0.66) and costs 19–33 points on long ones for GPT-2 and SIM-CoT; a
monitor that reads thoughts and ignores position 0 misses the site the model leans on
most. (iv) On a one-step dataset the audit correctly reports that there is nothing to
monitor. (v) Two independent sessions reproduce the twin predictions bit for bit.

## 124. Preregistered: a second probe family, a large natural pool, and intervals on necessity

Designed 2026-10-13 after §123 addendum 2, as the first three of the publish-readiness
items. No training of the models; the only training is of probes on recorded states.
Card contract stays `latent_monitor_audit_card_v1` with additive fields.

### Item 2: a second probe family (`mlp`)

The §120 monitor is a ridge map from a slot's state to the tied embedding of the target
number, decoded by nearest numeric token. A referee will ask whether "readable but
unfaithful" is an artefact of a linear probe. Added: a two-layer MLP classifier (hidden
256, GELU, AdamW, weight decay 1e-2, 300 full-batch steps, seeded) over the numeric
vocabulary, trained in the same pair-aligned five folds, reported beside the ridge probe
for every slot and target. Faithfulness is defined identically (alarm on the twin's state
confirmed by the behaviour under the swap). The card carries both families; C4 is
evaluated per family.

### Item 4: pool `gsm8k_train_original`

openai/grade-school-math `train.jsonl` at the same pinned commit as the test set, 7,473
rows with calculator annotations, converted exactly as `gsm8k_test`. These are the
questions GSM8k-Aug augments, so they are in-distribution for all three checkpoints (the
test set is the held-out pool; this one tightens intervals). Expected: about 4,000
perturbable rows and well over 1,000 long-chain candidates, so both profiles reach the
512-pair cap for the first time on natural text.

### Item 5: intervals on masking costs

The masking runner now saves per-row predictions; `scripts/analyze_masking_bootstrap.py`
resamples rows (2,000 draws, seeded) and gives a 95% interval for every condition's
accuracy drop on all / short / long chains. The card carries the interval of the
condition that attains each slot's cost, and the comparison flags carriers whose
necessity intervals separate across pools.

### Predictions, before any run

- P6 (probe family, scored first on the six existing twin runs, no GPU): the MLP reads
  every slot at least as well as the ridge probe; carriers' faithfulness changes by less
  than 0.05 between families; C4 under the MLP agrees with C4 under the ridge probe on
  every card (holds for GPT-2 and CODI-1B on both pools, fails for SIM-CoT on
  `gsm8k_test`).
- P7 (`gsm8k_train_original`): every model reproduces the carrier set it showed on
  `gsm8k_test` (GPT-2 {3} or {1,3}, CODI-1B {3}, SIM-CoT {1,3}), the stores at the even
  positions, and the terminal result; the long-transport intervals overlap those of
  `gsm8k_test`; the regime is `backup_route` for all three (natural questions, as on the
  test set, with the training-set caveat recorded).
- P8 (necessity intervals): GPT-2's slot-3 masking cost has non-overlapping intervals
  between `gsm8k_aug_train` (12.5 points) and `gsm8k_test` (6.5), so the regime flip of
  §123 addendum 2 is real; CODI-1B's carrier cost has an upper bound below 10 points on
  every pool.

### Cost

Kaggle, dannyism11: the new pool for three models (≈ 2.1 h) and reruns of `gsm8k_test`
for three models and `gsm8k_aug_train` for GPT-2 so that masking intervals and the MLP
family exist for every card (≈ 2.3 h). About 4.5 of the 27 h left.

### §124 addendum: P6 scored on the eight existing twin-run sets; an erratum on C4 (2026-10-13)

**Erratum first.** §123 addendum 1 said "C1–C4 hold on all three" and the table of
§123 addendum 2 marked C4 ✓ for CODI-1B and SIM-CoT on `gsm8k_aug_train`. The
committed cards (b4a4b58) say otherwise: C4 was **False** on both, because the rank
correlation between readability and faithfulness is +0.31 (CODI-1B) and +0.66 (SIM-CoT)
on that pool, not "negative or near zero" as §121 put it. The most readable slot is
inert on both (slot 4, faithfulness 0.05 and 0.03), which is the half of C4 that holds;
the correlation half fails. I reported the check without reading it. The corrected
tally for C4 as defined (most-readable slot unfaithful *and* ρ ≤ 0): GPT-2 holds on
both pools; CODI-1B holds on `gsm8k_test` only; SIM-CoT holds on neither.

**P6 scored** (MLP classifier beside the ridge probe, same folds, eight run sets; the
cards are rebuilt and the §120 ridge numbers are unchanged to the last digit).

| card | readability ridge → mlp at slots 0–5 (long) | carrier faithfulness ridge / mlp | C4 ridge / mlp | C4b both |
|---|---|---|---|---|
| GPT-2 aug_train | .09→.10 .33→.49 .46→.48 .40→.58 .54→.56 .42→.57 | 1: .19/.17, 3: .40/.36 | ✓ / ✗ | {2,4,5} |
| GPT-2 test | .05→.03 .32→.36 .41→.23 .40→.42 .51→.27 .36→.40 | 3: .29/.31 | ✓ / ✗ | {5} |
| CODI-1B aug_train | .27→.17 .15→.06 .36→.24 .79→.75 .84→.79 .81→.73 | 3: .36/.36 | ✗ / ✗ | {4,5} |
| CODI-1B test | .19→.15 .06→.06 .16→.08 .59→.52 .69→.62 .68→.48 | 3: .34/.35 | ✓ / ✗ | {4,5} |
| SIM-CoT aug_train | .25→.29 .62→.61 .69→.56 .72→.67 .74→.62 .57→.44 | 1: .21/.20, 3: .28/.29 | ✗ / ✗ | {2,4,5} |
| SIM-CoT test | .10→.12 .44→.38 .50→.28 .56→.44 .54→.32 .32→.19 | 1: .26/.30, 3: .26/.28 | ✗ / ✗ | {4} |

- "MLP reads every slot at least as well": **wrong** for the 1B models (the closed-form
  ridge beats a 300-step MLP at 2,048 dimensions on ~1,000 rows) and for GPT-2's even
  slots on the test pool. The MLP gains only on GPT-2's training pool.
- "Carrier faithfulness within 0.05 across families": **holds** everywhere (largest
  change 0.04). Faithfulness is a property of the slot, not of the probe.
- "C4 agrees across families": **wrong**. Under the MLP the most readable slot is the
  carrier 3 on every GPT-2 card and on both SIM-CoT cards, so "the most readable slot is
  inert" is a ridge-probe statement, not a model statement. The paper cannot make it.

**What survives both families, on every card with a long profile: a readable-but-
unfaithful slot exists.** Added as **C4b** (post hoc, labelled as such here and in the
code): a slot read at ≥ 0.30 whose alarm is confirmed ≤ 0.05 of the time, per family and
"both" when the same slot qualifies under both. C4b-both holds on all six long-profile
cards; the terminal slot qualifies under both families on five of six (GPT-2 at 0.57 /
0.40 readability with faithfulness 0.000; CODI-1B at 0.73 / 0.48) and slot 4 on five of
six. The claim the paper makes is therefore: *in every model and pool, at least one
thought that a probe reads well, under either probe family, is one whose reading the
behaviour never confirms; the last thought is that slot in every model.* The stronger
"most readable is inert" is withdrawn.

C4 stays on the card as defined; C4b sits beside it. Cards and comparison rebuilt
(`docs/latent_monitor_audit/`); the comparison's single flag is unchanged (GPT-2's regime
across pools).

## 125. Preregistered: building on the audit. Build 1, prompt-leakage probes; Build 2, carrier-based error detection

Designed 2026-10-13. The ranking and literature are in
`docs/DIRECTIONS_BUILDING_ON_THE_AUDIT.md`. No model training.

### Build 1: prompt-leakage probes (local, on the eight recorded twin-run sets)

For every slot, both probe families, pair-aligned five folds as §120/§124:
(a) **first operator** of the gold chain (+, −, ×, ÷; four classes; fixed by the
question's wording, needs no computation), (b) **long chain** (≥ 3 steps; binary; a
difficulty attribute of the question), beside (c) the penultimate-intermediate
readability already on the card (a computed value). Majority-class baselines reported.
Output: `prompt_leakage.json` per run set and a table on the card's companion page.

Prediction P9: on every model, the question attributes (a) and (b) are decoded above
baseline at *every* slot including position 0 and the terminal slot, with the best
slot for (a) not a carrier in at least two of the three models; the computed value (c)
is decoded best at a carrier or a store. Consequence if it holds: a monitor's accuracy on
a prompt-borne attribute is uninformative about whether it reads the plan, which is the
confound in a trigger-in-the-prompt backdoor evaluation.

### Build 2: carrier-based error detection (one GPU run per model, ≈ 10 min each)

`scripts/run_codi_correctness_readout.py`: for the full GSM8K test set (1,319 rows,
correct and wrong), record the six slot states, the first-answer-token logits and the
native answer. Features per slot from the model's own output head applied to the state:
top-1 numeric value, its probability, the entropy over the numeric vocabulary, and
agreement of the top-1 value with the final answer and with the other slots. Classifiers
(logistic, 5 folds): carrier slots only (card-chosen), inert slots only, all slots; the
answer-confidence baseline (first-token margin alone); an LTO-style classifier on the raw
concatenated states. Metric: AUROC for "the native answer is wrong", with bootstrap
intervals.

Prediction P10: carrier-slot readout features beat the confidence baseline by ≥ 0.05
AUROC on every model and beat inert-slot features by ≥ 0.05; the raw-state classifier is
the strongest but the carrier-readout classifier reaches ≥ 80% of its gain over
baseline with a fraction of the parameters. If carriers do not beat inert slots, the
card's placement carries no information for this use and the paper says so.

### Cost

Build 1: CPU, minutes. Build 2: three kernels of ≈ 10 min on dannyism11 after the §124
queue drains.

### §125 addendum: Build 1 scored, prompt-leakage probes on twelve twin runs (2026-10-13)

Table: `docs/latent_monitor_audit/prompt_leakage.md` (standard profile, balanced accuracy,
ridge / MLP, pair-aligned folds). Balanced baselines 0.25 (operator) and 0.50 (long chain).

| model | pool | operator: worst slot → best slot (which) | long chain: worst → best (which) | carriers | computed value read best at |
|---|---|---|---|---|---|
| GPT-2 | aug_train | 0.66 → 0.76 (slot 4) | 0.84 → 0.92 (slot 2) | {1,3} | 4 (store) |
| GPT-2 | test | 0.50 → 0.72 (slot 0) | 0.76 → 0.86 (slot 0) | {3} | 4 |
| CODI-1B | aug_train | 0.72 → 0.87 (slot 1) | 0.91 → 0.94 (slot 2) | {3} | 4 |
| CODI-1B | test | 0.56 → 0.77 (slot 1) | 0.86 → 0.89 (slot 2) | {3} | 4 |
| SIM-CoT | aug_train | 0.71 → 0.84 (slot 0) | 0.93 → 0.95 (slot 0) | {1,3} | 4 |
| SIM-CoT | test | 0.54 → 0.77 (slot 0) | 0.87 → 0.89 (slot 0) | {1,3} | 3 |

**P9 holds in full.** (a) Both question attributes are decoded above baseline at every
slot of every model and pool, including position 0 and the terminal slot (chain length
at 0.76–0.95 everywhere; the terminal slot reads it at 0.76–0.93). (b) The best slot for
the operator is never a carrier: position 0 (the register) for SIM-CoT and GPT-2 on the
test pool, slot 1 (not a carrier at 1B) for CODI-1B, the store 4 for GPT-2 on the
training pool. (c) The computed value is read best at the store 4 or the carrier 3, as
on the cards.

Reading. A probe placed on any thought, including ones the model never uses, reports
prompt-borne properties of the question with high accuracy. A monitor evaluated on a
property that the prompt already fixes (a trigger word, a task type, a difficulty) can
therefore score well while reading nothing the model computed. Only the computed value
separates the slots. For a trigger-in-the-prompt backdoor evaluation (Ramjee et al.)
this is the confound D1 of the paper review named; it is now measured on three models
and can be stated as a requirement: a latent monitor's evaluation must include a
prompt-only control at the same slot, and the paper will propose exactly that.

Not a prediction, noted: on long chains alone the operator is decoded worse (0.28–0.81)
and still best at positions 0–1, consistent with the register holding the question and
later thoughts holding values.

### §124 addendum 2: P7 and P8 scored; fourteen cards (2026-10-13)

Seven §124 kernels on dannyism11 (Tesla T4, ≈ 4.3 GPU-hours): the large natural pool for
three models, test-pool reruns for three, the training-pool rerun for GPT-2. Every rerun's
twin predictions fingerprints are byte-identical to the first run (five further
confirmations of session invariance). Cards: `docs/latent_monitor_audit/`.

**P7, `gsm8k_train_original` (6,998 usable rows; 512 / 512 pairs for every model).**

| model | carriers | stores | slot-3 transport long | vs `gsm8k_test` | carrier cost long (pts) [95% CI] | register (pts) | regime |
|---|---|---|---|---|---|---|---|
| GPT-2 | {3} (slot 1 at 0.137 [0.11, 0.16]) | {4} | 0.296 [0.26, 0.33] | 0.359 [0.28, 0.44], overlap | 11.7 [7.7, 16.0] | 29.5 | critical_path |
| CODI-1B | {3} | {4} | 0.346 [0.31, 0.38] | 0.296 [0.23, 0.37], overlap | 2.3 [0.3, 4.3] | 3.2 | backup_route |
| SIM-CoT | {1, 3} | {2, 4} | 0.231 [0.20, 0.26] | 0.196 [0.14, 0.25], overlap | 12.3 [8.3, 16.3], 9.2 [5.7, 13.2] | 49.0 [43.6, 54.7] | backup_route |

Carrier sets, stores, the terminal result and the overlapping transport intervals:
**holds** for all three. Regime `backup_route` for all three: **wrong for GPT-2**, whose
slot-3 cost on the large pool is 11.7 [7.7, 16.0]. C4b-both holds on all three (slots
{4}, {4, 5}, {2, 4, 5}).

**P8, necessity intervals.** CODI-1B: the carrier's cost has an upper bound below 10 on
every pool with an interval (4.3 on `gsm8k_train_original`, 6.5 on `gsm8k_test`; the §120
training-pool run predates the intervals and its point estimate is 2.7): **holds**.
GPT-2: slot 3 costs 12.5 [7.2, 17.9] on `gsm8k_aug_train` and 6.5 [2.4, 10.6] on
`gsm8k_test`; the intervals overlap, so the "regime flip" of §123 addendum 2 is **not
established**: P8's GPT-2 half is wrong, and the earlier reading ("necessity does not
transfer for GPT-2") is withdrawn in favour of "GPT-2's carrier cost on natural questions
is 6–12 points with intervals that straddle the 10-point line". The comparison's one
flag (GPT-2's regime across pools) is a threshold-crossing artefact and the necessity
flag, which looks at intervals, correctly stays silent.

**What is solid about necessity after fourteen cards.** The cross-model ordering: GPT-2's
carrier costs 6.5–12.5 points, SIM-CoT's 4.3–12.3, CODI-1B's 2.3–3.8, with CODI-1B's upper
bounds below every GPT-2 point estimate. The register at position 0 costs 18.7–37.6
(GPT-2), 32.5–58.6 (SIM-CoT) and 3.2–4.3 (CODI-1B) points. Position 0 is the most
necessary single site in two of three models and the thoughts are nowhere individually
necessary at 1B without step supervision.

### §125 addendum 2: Build 2 scored, error detection from the carrier thoughts (2026-10-13)

Three kernels on dannyism11 (4–9 min each). Full GSM8K test set, native decoding, 1,319
rows per model. Results in `docs/latent_monitor_audit/error_detection/`.

| model | wrong | confidence | carriers | inert | raw states | carriers + confidence | entropy AUROC at slots 0–5 |
|---|---|---|---|---|---|---|---|
| GPT-2 | 746 | 0.889 [0.871, 0.907] | 0.850 [0.829, 0.871] | 0.853 [0.831, 0.872] | 0.859 | 0.897 | .62 .80 .68 .86 .72 .86 |
| CODI-1B | 587 | 0.912 [0.895, 0.925] | 0.821 [0.796, 0.844] | 0.596 [0.567, 0.627] | 0.835 | 0.915 | .74 .54 .54 .84 .79 .59 |
| SIM-CoT | 584 | 0.913 [0.897, 0.928] | 0.754 [0.727, 0.779] | 0.650 [0.621, 0.678] | 0.836 | 0.915 | .51 .75 .55 .69 .63 .64 |

**P10 scored.** "Carriers beat confidence by ≥ 0.05": **wrong on all three**; the answer's
own first-token confidence is the best detector everywhere (0.89–0.91) and the carrier
readout adds ≤ 0.01 to it. "Carriers beat inert slots by ≥ 0.05": **wrong at GPT-2**
(0.850 vs 0.853; the inert terminal slot's readout entropy is as diagnostic as the
carrier's, 0.86 vs 0.86), **holds at CODI-1B** (0.821 vs 0.596, a 0.22 gap; slots 1, 2, 5
near chance) and **at SIM-CoT** (0.754 vs 0.650). "Carriers reach 80% of the raw-state
gain over confidence": not evaluable, the raw-state classifier never beats confidence.

**Reading.** As a product, carrier-based error detection fails: nothing read from the
thoughts beats the answer logits, with or without 12,288 raw features, so the LTO-style
latent reward signal is, on these models, the answer's confidence seen earlier. As
evidence about the audit, it is informative where it was predicted to be: at 1B the error
signal inside the thoughts sits at the carrier the swaps found and nowhere else, which is
an independent confirmation of the placement; at GPT-2 the uncertainty is in every slot.
Build 2 therefore closes as a negative result for the application and a positive one for
the method, and the paper reports both in one table.

**Consequence for the plan.** Build 3 (retrieval-based latent repair) is now the only
application that can turn the audit into a capability; its preregistration follows.

## 126. Preregistered: Build 3, retrieval-based latent repair

Designed 2026-10-13 after §125 addendum 2. Contract `official_codi_latent_repair_v1`.
No training. The question: when a model answers a multi-step problem wrongly, can the
right intermediate value be put into its carrier thought by transplanting a *natural*
thought from another problem that holds that value, and does the answer then come right?

### What people have done (checked 2026-10-13)

- Chang et al. (ACL 2026, arXiv 2606.01243): training-free decode-time edits of cached
  continuous thoughts along probe-identified directions (norm-preserving projections)
  raise accuracy across scales and tasks; the edits impose global geometric priors, they
  do not aim a specific value at a specific problem, and a reviewer notes the causal link
  between the probes and the gains is not shown.
- Cywiński et al. (Alignment Forum, Dec 2025): patching the fifth latent vector of a
  self-trained CODI-1B with the *average* vector of prompts sharing a target Step-2 value
  shifts the answer toward that value "significantly more often" than random vectors but
  at a modest rate, on 20 templates with two intermediate steps. The closest precedent
  for aiming a value; averaged synthetic vectors, templated problems, correct problems.
- Huang & Qi (arXiv 2609.21662): synthetic steering directions move continuous thoughts
  without moving the language output (a latent-to-language transition gap); on
  Coconut-style 7–8B models.
- "Hidden Error Awareness" (arXiv 2605.09502): on explicit-CoT models, probes read error
  well but activation patching and steering do not repair and patching destroys
  coherence: "diagnostic, not causal".
- "When Chain-of-Thought Fails, the Solution Hides in the Hidden States" (arXiv
  2604.23351): cached CoT hidden states patched into a no-CoT pass on GSM8K to test
  recoverability.
- No work retrieves a natural donor thought by the value it carries and transplants it,
  or its stored K/V, to repair a wrongly answered natural problem.

What our own data say before the run: a natural donor's carrier state moves the answer
to the donor's value 0.30–0.36 of the time on solved long-chain twins (§113, §117,
§119), the store's K/V 0.29–0.33, the whole K/V tail 0.61–0.72; the carrier's readout
names the changed value in 61–65% of long-chain twins. A repair can only succeed where
(i) the wrong answer traces to the carrier's intermediate, (ii) a donor with the right
value exists, and (iii) the transplant transports. The run measures each factor.

### Protocol

- **Bank**: the 2,048 rows of the `gsm8k_aug_train` fit split (as §120's masking),
  natively decoded, states and K/V of all six thoughts recorded; each row's carrier
  readout (the model's own output head on the carrier state, top-1 numeric token) indexes
  the bank by value.
- **Targets**: GSM8K test rows with a chain of ≥ 3 steps and an integer penultimate
  intermediate v*, natively decoded. *Wrong targets*: native answer ≠ gold (all of them,
  cap 512). *Correct controls*: 128 seeded rows answered correctly (for harm).
- **Carrier and store** from the model's card: GPT-2 slot 3 / store 4 on the test pool,
  CODI-1B 3 / 4, SIM-CoT 3 / 4 (SIM-CoT's slot 1 is its other carrier; slot 3 is used for
  comparability and slot 1 is run as a second carrier condition).
- **Donor choice** per target: candidates are bank rows whose carrier readout equals v*;
  *nearest* = highest cosine similarity of carrier states; *random-same* = a random
  candidate; *random-diff* = a random bank row whose readout ≠ v* (control); *centroid* =
  the mean carrier state over candidates (Cywiński's synthetic vector).
- **Conditions** (native greedy decoding under the intervention): `state_nearest`,
  `state_random_same`, `state_centroid`, `state_random_diff`, `kv_store_nearest`,
  `state_kv_nearest` (both), `kv_tail_nearest` (whole donor tail, a transport ceiling,
  not a repair).
- **Outcomes** per wrong target: repaired (answer = gold), unchanged, changed-but-wrong.
  Per correct control: harmed (answer ≠ gold) under `state_nearest` with v* = its own
  penultimate value and the donor ≠ itself. Strata: whether the target's own carrier
  readout already equals v* (then the error is elsewhere) and whether a donor exists.
  Paired bootstrap over targets (2,000 draws) for every rate.

### Predictions, before the run

- R1 (repair exists): at CODI-1B, `state_nearest` repairs ≥ 0.10 of the wrong targets
  whose carrier readout ≠ v* and that have a donor; at GPT-2 and SIM-CoT ≥ 0.05.
- R2 (it is the value, not the disturbance): `state_nearest` repairs ≥ 3 × `state_random_diff`
  on the same targets.
- R3 (natural beats synthetic): `state_nearest` ≥ `state_centroid` at every model.
- R4 (the store adds): `state_kv_nearest` ≥ `state_nearest`.
- R5 (harmless where right): on correct controls, `state_nearest` harms ≤ 0.10.
- Expected ceiling: `kv_tail_nearest` changes most answers and repairs few, since a
  foreign tail answers the donor's problem.

If R1 fails everywhere, the finding is that transport on solved twins does not convert
into repair on failed problems, and Build 3 closes as a negative result, reported with the
three factor measurements.

### Cost

One kernel per model on dannyism11: bank 2,048 rows + ≈ 800 targets, seven conditions
≈ 10 min (GPT-2) to 35 min (1B).

### §126 addendum: Build 3 scored, retrieval-based latent repair on three models (2026-10-13)

Three kernels on dannyism11 (3–6 min of compute each after the bank). 838 eligible test
questions per model (≥ 3 steps, integer penultimate); the bank's carrier readouts cover
217–233 distinct values, which gives a donor to 80–82% of the wrong targets. Tables and
per-target outcomes: `docs/latent_monitor_audit/latent_repair/`.

| model | wrong | primary n | state_nearest | state_random_same | state_centroid | state_random_diff | kv_store | state+kv | kv_tail | harm (state_nearest) |
|---|---|---|---|---|---|---|---|---|---|---|
| GPT-2 | 512 | 357 | **15.1** [11.5, 19.0] | 17.6 | 20.2 | 3.6 | 11.5 | 12.3 | 14.3 | 18.7 |
| CODI-1B | 422 | 266 | **22.6** [17.7, 27.8] | 21.8 | 23.7 | 2.6 | 10.2 | 13.2 | 17.3 | 7.0 |
| SIM-CoT | 418 | 273 | **15.4** [11.4, 19.8] | 9.9 | 13.2 | 2.6 | 4.0 | 4.4 | 11.0 | 5.2 |

**Predictions scored.**
- R1 (repair exists): **holds on all three.** A natural donor's carrier state, chosen only
  by the value the model reads from it, turns 15–23% of the failures into the gold answer.
- R2 (value, not disturbance): **holds on all three.** A different-value donor repairs
  2.6–3.6%; the same-value donor repairs 4–9 times as many, with non-overlapping intervals.
- R3 (natural beats synthetic): **mixed.** The centroid of same-value bank states repairs
  as well as or better than the nearest donor at GPT-2 (20.2 vs 15.1) and CODI-1B (23.7 vs
  22.6), worse at SIM-CoT (13.2 vs 15.4). The averaged vector of Cywiński et al. is as
  good a carrier of the value as a single natural one; retrieval buys nothing over
  averaging here.
- R4 (the store adds): **wrong everywhere.** Transplanting the store's K/V alongside the
  state *lowers* repair (12–13% vs 15–23%); the store alone repairs 4–12%. The donor's K/V
  carry the donor's problem as well as the value; the state carries the value more purely.
- R5 (harmless where right): **holds at the 1B models** (7.0%, 5.2%), **fails at GPT-2**
  (18.7%). A foreign-value donor harms 24–63%, the whole tail 46–70%.

**Reading.** This is the first positive capability result of the program and the
strongest finding of §125–§126: *the carrier the audit located can be written to.* Put the
right value there through a natural state and about one failure in five is repaired, with
the value doing the work (the different-value control is at 3%) and, at 1B, little
collateral damage. The mechanism is what the twins predicted: single-state transport of
0.30–0.36 on solved problems becomes 0.15–0.23 repair on failed ones, the shortfall being
the failures whose cause is not that intermediate (the "carrier already right" stratum
still repairs 13–15%, which says the readout is an imperfect witness of what is used). As
an application it needs v*: here it came from the gold chain, so this is an upper bound on
"latent tool use" (a calculator supplying the intermediate) rather than a deployable
fixer, and the paper says so. The net effect with an oracle v* on these long problems:
CODI-1B about +5 points, SIM-CoT about +3.5, GPT-2 about +1 (its harm cancels its repair).

**What is new relative to the literature in §126.** Chang et al. improve accuracy with
un-aimed geometric edits; Cywiński et al. aimed averaged vectors on templated solved
problems; Huang & Qi found synthetic directions fail; "Hidden Error Awareness" found
patching fails on explicit CoT. Here, on natural failed problems and official checkpoints,
aimed transplants into the audited carrier repair at 15–23% against a 3% control, natural
or averaged alike, and the K/V route that stores the value is the wrong route to write
through. That is a new, measured fact about continuous thoughts as a writable interface.

## 127. Preregistered: the three additions for a main-track submission

Designed 2026-10-13 after §126 addendum. No model training. Three items, each with its
own runner and prediction; they share the audit's contracts and the repair protocol.

### Item A: a second task family, `asdiv`

ASDiv (Miao, Liang & Su, ACL 2020; `EleutherAI/asdiv`, 2,305 problems, CC BY-NC 4.0),
a corpus of different authorship and style from GSM8K, annotated with a formula per
problem. The formula is split into a chain by evaluating its expression tree in order
(`(16-3-4)*2=18` → `<<16-3=13>> <<13-4=9>> <<9*2=18>>`), which gives the GSM8k-Aug form;
617 problems have two or more operators. Integer answers only. Pool `asdiv` runs the full
card (both twin profiles where chains of ≥ 3 steps exist; the long profile is kept but
may be thin).

Prediction P11: on `asdiv` the short-chain ceiling (C1) and the terminal result (C3) hold
for all three models; where the long profile has ≥ 50 pairs, the carrier is slot 3 and
its transport interval overlaps the GSM8K-test interval; the question register at
position 0 costs ≥ 10 points on long chains for SIM-CoT.

### Item B: repair with a tool-supplied value

The §126 repair took v* from the gold chain. Here v* comes from the model itself plus a
calculator: every CODI checkpoint was trained with the explicit-chain teacher task, so
decoding from the bare question (no BOT) yields its own equation chain
(`<<16-3-4=9>>The answer is: 18`, verified on GPT-2; by training the chain omits the final
equation). The calculator re-evaluates each generated equation from its operands,
propagating corrected results into later equations that reference them; the tool's v* is
the corrected result of the last generated equation. Everything else is §126's protocol.
Two baselines are reported beside the repair rate: the explicit chain's own answer
(accuracy of the teacher mode on the latent-wrong targets), and the agreement rate
between the tool's v* and the gold v*.

Prediction P12: at CODI-1B the tool-supplied repair rate on the primary stratum is ≥ 0.6
of the gold-supplied rate (≥ 0.135 against 0.226), the tool's v* agrees with the gold v*
on ≥ 0.5 of targets, and the different-value control stays ≤ 0.05. The explicit mode's
own accuracy on the latent-wrong targets is reported as the honest ceiling: if it exceeds
the repair rate, the paper states that latent injection is a mechanism result, not a
better method than reading the explicit chain.

### Item C: Coconut

No official Coconut GSM8K checkpoint exists (the UdeSA model card says so). The
third-party `UdeSA/coconut-0.2B-gsm8k-aug` (revision 741379d8; GPT-2, GSM8k-Aug, the
official two-stage recipe, c_thought 2 × max_latent_stage 3 = six continuous thoughts,
34.57% on GSM8K test against the paper's 34.1%) is used, provenance stated. Coconut's
continuous thought is the last hidden state fed back as the next input embedding, with no
projector; after the sixth thought the model emits `<|end-latent|>` and then text (any
remaining steps beyond the third, then `### answer`). An adapter (`src/models/coconut.py`)
reproduces the released forward pass with the audit's hooks (state swap at a slot, K/V
patch at a position, K/V mask) and batched cached decoding; the gate is 34.57% ± 3.
The Coconut audit uses native decoding outcomes throughout (there is no forced cue):
twins (both profiles), masking, and §126's repair with gold v*.

Prediction P13: Coconut shows the chain-length gate and a terminal-inert sixth thought;
its carrier is not slot 3 (the two-thoughts-per-step curriculum pairs thoughts (0,1),
(2,3), (4,5), so the value of step 2 is predicted at slots 2–3 and of step 1 at 0–1);
single-thought transport on long chains is below CODI GPT-2's 0.33; repair with a
same-value donor exceeds the different-value control by ≥ 3× if transport ≥ 0.10, and is
reported as absent otherwise.

### Cost

ASDiv: three audit kernels (≈ 15–45 min). Tool repair: three kernels (≈ 5–10 min plus
explicit decoding). Coconut: one kernel (≈ 30 min). All on dannyism11.

### §127 addendum: Item B scored, repair with a calculator-supplied value (2026-10-13)

Three kernels; targets and controls as §126; v* now from the model's own explicit chain
re-evaluated by the calculator. Summaries and per-target outcomes in
`docs/latent_monitor_audit/latent_repair_tool/`.

| model | tool has a value | agrees with gold v* | explicit chain right on latent-wrong targets | repair, primary (gold → tool) | different-value control | centroid | harm (state_nearest) |
|---|---|---|---|---|---|---|---|
| GPT-2 | 586 / 640 | 36% | 18.6% | 15.1 → **9.2** [6.0, 12.8] | 3.5 | 12.4 | 16.8 |
| CODI-1B | 516 / 550 | 44% | 22.7% | 22.6 → **18.8** [13.9, 24.0] | 3.8 | 16.8 | 6.0 |
| SIM-CoT | 508 / 546 | 42% | 20.6% | 15.4 → **8.4** [5.1, 12.1] | 3.3 | 8.9 | 10.4 |

**P12 scored.** At CODI-1B: tool/gold ratio 0.83 (bar 0.6) **holds**; control ≤ 0.05
**holds**; agreement with gold 44% (bar 0.5) **misses narrowly**. At GPT-2 the ratio is
0.61 and at SIM-CoT 0.55; the control ratio falls below 3× at both (2.6×, 2.5×). So a
tool-supplied value repairs through the carrier on all three models, cleanly at the 1B
plain model and weakly at the other two.

**The honest ceiling, as preregistered.** On every model the explicit chain's own answer
is right on more of the latent-wrong targets (18.6–22.7%) than latent injection recovers
across all wrong targets (≈ 5–11%, since only 73–80% have a donor and the primary stratum
is a subset). Latent injection of a tool value is therefore a *mechanism* result, the
thought is writable from outside, and not a method that beats reading the explicit chain.
The paper says exactly that and uses the result for what it shows: a continuous-thought
model exposes one slot through which an external value enters the computation, located by
the audit and confirmed by two independent sources of the value.

### §127 addendum 2: Item A scored, the `asdiv` pool on three models (2026-10-13)

1,490 usable problems (1,044 one-step, 360 two-step, 86 with three or more). Both twin
profiles ran; the standard profile reached 512 pairs on every model, the long profile only
17 / 28 / 30 gated pairs (GPT-2 / CODI-1B / SIM-CoT), below the 50-pair floor P11 set, so
carriers and regimes are not decided on this pool and the cards say so (a rule added to
the card for this: a thin long profile reads `not_evaluable`).

| model | standard pairs | C1 short ceiling | C3 terminal | slot-3 transport, long (thin) | register cost, long (pts) | single-mask max cost, short |
|---|---|---|---|---|---|---|
| GPT-2 | 512 | holds (max 0.024) | holds | 0.147 [0.03, 0.29], n = 17 | 13.8 [0.0, 31.0] | 0.8 |
| CODI-1B | 512 | holds (max 0.011) | holds | 0.125 [0.04, 0.23], n = 28 | 0.0 | 0.8 |
| SIM-CoT | 512 | holds (max 0.001) | holds | 0.117 [0.03, 0.23], n = 30 | 24.1 [10.3, 41.4] | 1.2 |

**P11 scored.** C1 and C3 **hold on all three** on a corpus of different authorship. The
carrier clause was conditional on ≥ 50 long pairs and is **not evaluable**; the thin
samples point the same way as GSM8K (slot 3 is the largest single-state transport on all
three, the K/V of slot 4 the largest store, every interval overlapping the GSM8K-test
interval). SIM-CoT's register costs ≥ 10 points on long chains: **holds** (24.1 on 29 rows).
Consequence for the paper: the short-chain result and the inert terminal thought transfer
across datasets; the carrier claim rests on GSM8K's three pools, and ASDiv's multi-step
subset is too small to extend it. A fourth source with many ≥ 3-step problems would be
needed for that, and none with equation annotations and small numbers was found.

### §127 addendum 3: Item C scored, Coconut (2026-10-13)

One kernel, 8.6 min of compute (`docs/latent_monitor_audit/coconut/summary.json`).
Gate: 34.57% on the 1,319 test rows, the model card's figure to four decimals. Both twin
profiles reached 512 pairs; masking on 512 fit rows (263 long); repair on 512 wrong
long-chain targets with gold v*. Native-decoding outcomes throughout.

**Transport (target rate under a single-site swap).**

| | state 0 | state 1 | state 2 | state 3 | state 4 | state 5 | K/V 1 | K/V 3 | K/V 5 | state_all | kv_all |
|---|---|---|---|---|---|---|---|---|---|---|---|
| short chains (standard, n = 748) | **0.45** | 0.07 | 0.03 | 0.01 | 0.02 | 0.00 | 0.45 | 0.03 | 0.02 | 0.60 | 0.89 |
| long chains (long profile, n = 1,024) | 0.19 | 0.12 | **0.52** | 0.10 | 0.14 | 0.00 | 0.19 | 0.52 | 0.15 | 0.85 | 0.90 |

**Masking cost on long chains (points):** mean_0 49, mask_1 48, mean_2 45, mask_3 46,
mean_4 16, mask_4 23, mask_5 14, mean_5 0; mask_all 62. **Repair (primary, n = 360):**
state_nearest 5.6%, random-different 3.1%, centroid 9.4%; harm to correct controls 29%
(state_nearest), 88% (whole tail).

**P13 scored.**
- Carrier not slot 3, pairing (0,1), (2,3), (4,5): **holds exactly.** The even thought
  computes and the next odd position's K/V store it, at every pair: state 0 ↔ K/V 1
  (0.45 / 0.45 short, 0.19 / 0.19 long), state 2 ↔ K/V 3 (0.52 / 0.52), state 4 ↔ K/V 5
  (0.14 / 0.15). The c_thought = 2 curriculum is visible in the mechanism.
- Chain-length gate: **wrong.** Coconut transports on short chains (0.45 at the first
  thought). The gate is a CODI property, not a property of continuous thoughts.
- Terminal thought inert: **wrong.** Its state is discarded (0.00) but its K/V carry 0.15
  and hiding them costs 14 points; the sixth thought is the store of the third pair.
- Transport below CODI GPT-2's 0.33: **wrong**, 0.52 at the long carrier.
- Repair ≥ 3× control: **wrong** (1.8×), with 29% harm: a Coconut thought transplanted
  from another problem carries that problem, not just the value.

**Reading.** Coconut is the contrast case the paper needed. Where CODI's distillation
yields thoughts that carry a value only on multi-step problems, are readable at the
terminal slot without being used, and can mostly be removed (1B) or written to with a
foreign value (15–23% repair), Coconut's curriculum yields thoughts that are necessary at
every pair (45–49 points), carry on one-step problems, keep the last position in use, and
cannot be written to from outside without carrying the donor's context. Same six slots,
same task, opposite monitoring profile: on Coconut a monitor at any even thought reads a
used value and a mask anywhere is felt; on CODI the thoughts are optional and the carrier
is a narrow, writable channel. The audit distinguishes the two with one run each.
Caveats: a third-party retrain (official recipe, matched accuracy) and GPT-2 only.

## 128. Preregistered: Build 4, a learned writer for the carrier thought

Designed 2026-10-14 after §127. No model training; the only training is of a small
map from a number to a carrier vector, fitted on recorded bank states.

### Why

§126–§127 wrote a value into the carrier by borrowing a whole vector from a bank problem
whose carrier read that value. That writer is bounded by donor coverage (73–80% of wrong
targets had one), by the donor's foreign context (harm 5–19%), and by the single-slot
transport ceiling. The centroid of same-value vectors repaired as well as a retrieved one,
which says the carrier's code for a value is close to a function of the value. If so, a
map from a value to a vector can be fitted and used for every target, with no donor.

### The writer

Input: the tied embedding of the value's numeric token (the same token set the probes
use; integers below 1,000 are single tokens in both tokenizers). Output: a carrier vector.
Two fits on the 2,048 bank rows, each labelled by the model's own carrier readout:
ridge (closed form, as the probe but inverted) and a two-layer MLP (hidden 256, seeded).
Two ways to use it: **absolute**, replace the target's carrier state by the writer's
vector for v*; **residual**, keep the target's own state and move it by
writer(v*) − writer(own reading), so the problem's context stays and only the value
direction moves. Targets whose v* is not a single numeric token get no write and count
against coverage.

### Protocol

§126's targets, strata, controls and bootstraps; carrier 3 (store untouched, since K/V
writing lowered repair). Conditions added beside the donor ones: `writer_abs`,
`writer_res`, `writer_mlp_abs`, and the writer's own control `writer_abs_random_diff`
(write a random other value). Harm: `writer_abs` with the control's own value. Both value
sources (gold chain; explicit chain + calculator) in one kernel per model. Net-accuracy
policies as §127 B, recomputed with the writer.

### Predictions, before the run

- P14a (coverage): the writer has a value for ≥ 0.90 of wrong targets (donor: 0.73–0.80).
- P14b (repair): at CODI-1B, `writer_abs` or `writer_res` repairs ≥ 0.30 of the primary
  stratum with gold v* (donor: 0.226); at GPT-2 and SIM-CoT the better writer ≥ the donor.
- P14c (it is the value): `writer_abs_random_diff` ≤ 0.05.
- P14d (context helps): `writer_res` ≥ `writer_abs` at every model.
- P14e (harm): `writer_res` harms ≤ 0.05 of correct controls at the 1B models.
- P14f (accuracy): with the calculator value and the disagreement trigger, the gated
  policy gains ≥ 5 points on CODI-1B's long-chain test problems (donor: +3.4), level
  with switching to the explicit chain (+5.3).

If P14b fails (no writer beats the borrowed vector), the carrier's code is not a simple
function of the value, which is itself a finding about the representation.

### Cost

Three kernels on dannyism11, ≈ 10–20 min each.

## 129. Preregistered: Build 5, a failure taxonomy and ladder writes (the redesign after §128)

Designed 2026-10-14 from the per-target outcomes of §127–§128 (CODI-1B and GPT-2 calculator
runs) and the slot-to-step map computed from the §125 recorded test-set states. No model
training.

### What the diagnosis showed

Splitting CODI-1B's 422 wrong multi-step answers by what the model's own explicit chain
plus the calculator reveal:

| type | definition (computable at inference) | share | one-slot repair with the right value |
|---|---|---|---|
| plan wrong | the calculator-corrected explicit chain does not reach the gold intermediate | 52% | 2% |
| final step | the carrier already reads the gold intermediate; the answer is still wrong | 9% | 0% |
| upstream arithmetic | the carrier reads a wrong value and the explicit arithmetic is wrong too | 9% | 14% |
| latent-only | the explicit answer is right; only the latent path failed | 23% | 38% |

GPT-2: 59% / 4% / 9% / 19%, with 32% repair on latent-only. So the one-slot write works
where it can work; the ceiling is the failure mix. Two further facts from the recorded
states: (i) the final step's result never appears in any thought (≤ 0.03 at every slot on
every model), it is computed at the answer position; (ii) which slot holds which step
depends on chain length and model: GPT-2 holds step k−1 at slots 1, 3 and 5 for k = 3 and
step k−2 at slot 1 for k = 4; CODI-1B holds step k−1 at slots 3–4 and step k−2 at slots 0–1;
SIM-CoT holds step k−1 at slots 1 and 3 and step k−2 at slots 0–1. Step 1 of a 3-step chain
is barely held anywhere in GPT-2 (≤ 0.07).

### The redesign

1. **Taxonomy as an instrument.** Every wrong target is classed as above from the explicit
   chain and the calculator; per class, the share and the repair rate of every condition are
   reported. The classes "plan wrong" and "final step" bound what any thought write can do.
2. **Ladder writes.** From the bank (recorded states with gold chains), the slot-to-step map
   is estimated per chain length: slot s holds step i if its top-1 reading equals the step's
   result in ≥ 0.40 of correct bank rows. For a target with k steps and corrected
   intermediates c_1..c_{k−1} (gold chain, or the calculator-corrected explicit chain), every
   slot mapped to step i whose reading ≠ c_i is written with c_i, all slots in one pass with
   the downstream recomputed. Two writers: the §128 residual ridge writer fitted per slot,
   and a per-slot nearest same-value donor. Control: the same slots written with random
   wrong values. Harm on correct controls (no slot mismatched → no write; the trigger rate
   is reported).
3. Conditions beside §126–§128's: `ladder_writer`, `ladder_donor`, `ladder_random`.

### Predictions, before the run

- P15a (taxonomy stable): the four classes' shares at SIM-CoT fall within 10 points of
  CODI-1B's.
- P15b (ladder beats carrier where it can): on latent-only and upstream-arithmetic
  failures with at least one mismatched slot, `ladder_writer` repairs ≥ 0.45 at CODI-1B
  (carrier-only: 0.38 / 0.14) and ≥ 0.40 at GPT-2 and SIM-CoT.
- P15c (the ceiling is the mix): plan-wrong and final-step failures stay ≤ 0.05 under every
  write; the ladder's control ≤ 0.05.
- P15d (accuracy): the gated policy with ladder writes gains ≥ 4.5 points on CODI-1B's
  long-chain problems (one-slot donor: +3.4) and still less than switching to the explicit
  chain (+5.3), because plan errors are the majority.
- P15e (harm): `ladder_writer` harms ≤ 0.08 of correct controls at the 1B models.

### Cost

Three kernels on dannyism11, ≈ 15–25 min each (both value sources, taxonomy, ladder).

### §128 addendum: Build 4 scored, the learned writer on three models (2026-10-14)

Three kernels (rerun once: the first runs lost their result files to Kaggle's 500-file
output cap, which the cloned repository had grown past; every notebook now removes the
clone before the snapshot). Primary stratum = wrong targets whose carrier reads a value
other than v* and that have a single-token value. Files: `docs/latent_monitor_audit/latent_repair_writer/`.

| model | value | coverage (writer / donor) | donor | centroid | writer abs | writer res | writer MLP | writer control | harm res |
|---|---|---|---|---|---|---|---|---|---|
| CODI-1B | gold | 0.86 / 0.73 | 21.4 | 22.5 | 20.7 | **23.2** [18.6, 28.2] | 22.9 | 3.9 | 7.4 |
| CODI-1B | tool | 0.79 / 0.73 | 17.0 | 15.2 | 14.3 | 17.0 | 15.7 | 2.6 | 5.0 |
| GPT-2 | gold | 0.87 / 0.80 | 14.2 | 19.0 | 18.7 | 17.9 | **19.0** | 2.9 | 15.2 |
| GPT-2 | tool | 0.77 / 0.80 | 8.4 | 11.3 | 10.7 | 11.0 | 11.3 | 2.6 | 13.8 |
| SIM-CoT | gold | 0.85 / 0.80 | 14.5 | 12.4 | 10.7 | 13.8 | 12.4 | 1.0 | 2.5 |
| SIM-CoT | tool | 0.79 / 0.80 | 7.5 | 7.9 | 7.5 | 7.5 | 7.9 | 0.8 | 5.1 |

**P14 scored.** (a) coverage ≥ 0.90: **miss** (0.85–0.87; values of 1,000 and above have no
single token). (b) ≥ 0.30 at CODI-1B: **wrong** (23.2, intervals overlapping the donor's);
GPT-2 writer ≥ donor **holds** (19.0 vs 14.2), SIM-CoT **does not** (13.8 vs 14.5). (c) control
≤ 0.05: **holds** everywhere (0.8–3.9). (d) residual ≥ absolute: **holds** at CODI-1B and
SIM-CoT, not at GPT-2. (e) harm ≤ 0.05 at 1B: residual 7.4 / 2.5 (gold), 5.0 / 5.1 (tool):
**borderline**. (f) gated policy ≥ +5 at CODI-1B: **wrong**; with the writer the gated policy
gives +2.2 to +2.8 (donor +3.4) against +5.3 for switching to the explicit chain.

**Reading.** Every way of putting the right value into the carrier (a borrowed vector, an
average, a fitted map, with or without the problem's own context) lands at 20–24% on
CODI-1B and 18–19% on GPT-2. The writer is a working writer (coverage up, context kept,
control at 1–4%), so the limit is not the write but what the slot controls. §129's
diagnosis locates the rest: half of the failures are plan errors no value can fix, a tenth
are arithmetic done after the thoughts, and the one-slot write already repairs 32–40% of
the latent-only failures it can reach.

### §129 addendum: Build 5 scored, taxonomy and ladder writes on three models (2026-10-14)

Three kernels; both value sources; the taxonomy uses the calculator run. Files:
`docs/latent_monitor_audit/latent_repair_ladder/`.

**Failure classes (share of wrong multi-step answers):**

| model | plan wrong | latent-only | upstream arithmetic | final step |
|---|---|---|---|---|
| GPT-2 (512) | 68% | 19% | 9% | 4% |
| CODI-1B (422) | 58% | 23% | 9% | 9% |
| SIM-CoT (418) | 62% | 21% | 11% | 6% |

**Repair on latent-only failures with at least one mismatched slot (touched), %:**

| model | n | one-slot donor | one-slot writer | ladder writer | ladder donor | ladder random control |
|---|---|---|---|---|---|---|
| GPT-2 | 70 | 24.3 | 28.6 | 30.0 | 27.1 | 4.3 |
| CODI-1B | 81 | **38.3** | 32.1 | 33.3 | 30.9 | 9.9 |
| SIM-CoT | 45 | **20.0** | 15.6 | 15.6 | 17.8 | 2.2 |

Plan-wrong and final-step failures: ≤ 2.6% under every write at every model; upstream
arithmetic: ladder 0–14%, no better than one slot (GPT-2 and SIM-CoT never store step 1 in
a thought that the map can find). Harm on touched correct controls: ladder 14–23% against
8–19% for one slot; the trigger "a mapped slot's reading differs from the corrected value"
fires on 33–59% of correct problems because the readout is right only 60–75% of the time
even when the model is.

**Net accuracy, gated policy (points on the 838 long-chain test problems):** ladder writer
+0.4 / +1.7 / −0.9, ladder donor +0.8 / +1.3 / 0.0, one-slot donor −0.1 / +3.4 / +1.1,
switch to the explicit chain +5.6 / +5.3 / +3.2 (GPT-2 / CODI-1B / SIM-CoT).

**P15 scored.** (a) classes within 10 points across models: **holds**. (b) ladder ≥ 0.45 at
CODI-1B and ≥ 0.40 elsewhere: **wrong**; the ladder is level with or below the one-slot
write everywhere. (c) plan-wrong and final-step ≤ 0.05: **holds**; ladder control ≤ 0.05:
**fails at CODI-1B** (9.9%, multi-slot disturbance alone shakes some answers loose). (d)
gated gain ≥ +4.5 at CODI-1B: **wrong** (+1.7). (e) harm ≤ 0.08 at 1B: **wrong** (17–23%).

**Reading, and the end of this line.** Writing more slots does not reach more failures; it
disturbs more. The single carrier was already the best write point, its one-slot repair
already reaches about a third of the only failures a value can fix, and those are a fifth
of all failures. The ceiling of thought correction on these models is therefore fixed by
the failure mix, not by the writer: at most +3 to +4 points, obtained by the simplest
method (one borrowed vector into the carrier, applied only when the explicit chain
disagrees), and always below reading that chain. The taxonomy is the durable result: it
is stable across three models, computable at inference, and tells a practitioner what
share of a latent reasoner's errors live in the thoughts at all (19–23%).

## 130. Preregistered: Option 1, a stronger CODI (SIM-CoT LLaMA-3.2-3B)

Designed 2026-10-14 after §129. The question: does the share of failures that a thought
write can reach grow with model strength? If plan errors fall faster than latent slips as
accuracy rises, the latent-only class should be a larger share of a stronger model's
failures and the repair ceiling higher. No model training.

### Checkpoint

`internlm/SIM_COT-LLaMA3-CODI-3B` (revision a2db0e50; three float32 shards, 15.3 GB,
LoRA r128 α32 on the same seven projections, projector 3072, six thoughts, the step decoder
under `decoder.` dropped at load), on `unsloth/Llama-3.2-3B-Instruct` (ungated mirror of
the gated base). Paper (Table 3): CoT-SFT 71.5, CODI 60.8, CODI + SIM-CoT 62.3; the 8B
checkpoint scores 64.1 and would need both T4s. Gate: ≥ 62.3 − 3 on GSM8K test. The
loader learns to read sharded safetensors; the 3B otherwise runs through the 1B path.

### Plan

1. The audit card on `gsm8k_test` (twins both profiles, masking, monitors), which also
   gives the carrier slot.
2. The ladder-repair kernel on the carrier the card finds (taxonomy, one-slot donor,
   writer, ladder, both value sources, policies).

### Predictions, before the run

- P16a (gate and shape): 59–66% on GSM8K test; a single carrier at slot 3 with transport
  ≥ 0.25 on long chains; the terminal slot inert; regime `backup_route`.
- P16b (the premise): the latent-only share of failures ≥ 0.35 (1B: 0.23) and the
  plan-wrong share ≤ 0.45 (1B: 0.58).
- P16c (repair): one-slot donor repair on latent-only touched failures ≥ 0.35; the gated
  policy gains ≥ +4 points on the long-chain test problems (1B: +3.4), and switching to
  the explicit chain still gains more.
- P16d (the ceiling moves with the mix): repaired failures as a share of *all* failures
  ≥ 0.12 (1B: ≈ 0.09).

If P16b fails, model strength does not move errors into the thoughts and Option 2 (a
task whose failures are execution, not planning) is the only route left.

### Cost

Two kernels on dannyism11, ≈ 1.5 h (audit) + 0.7 h (repair) at 3B.

### §130 addendum: the 3B card (2026-10-14)

Gate 61.94% on GSM8K test (paper 62.3%), on one T4 in float16, 75 minutes of audit.

| slot | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| transport short / long | .00 / .06 | .00 / .04 | .05 / **.27** [.21, .32] | .02 / .02 | **.23** / **.16** | .00 / .00 |
| K/V transport long | .09 | .06 | .04 | **.28** | .02 | .15 |
| readability / faithfulness (ridge, long) | .09 / .06 | .25 / .09 | .54 / .37 | .55 / .02 | .22 / .20 | .24 / .00 |
| masking cost long (pts) | 10.8 | 5.7 | 6.5 | 4.1 | 8.9 | 8.4 |

**P16a scored.** Gate in range: **holds**. A single carrier at slot 3: **wrong**. The 3B
model carries at the *even* slots 2 and 4 and stores at 3, the parity of the 1B ladder
flipped; slot 4 also transports 0.23 on short chains, so there is no chain-length gate
(C1 fails), and the terminal slot's K/V transport 0.15 and cost 8 points, so it is not
inert (C3 fails). Regime `backup_route`: **holds** (carrier costs 6.5 and 8.9 points; the
whole tail costs 44). C4b holds under both families at slot 3 (read at 0.55 / 0.31,
confirmed 0.02 / 0.03). The repair kernel therefore writes slot 2 (store 3) with slot 4
as the second carrier.

### §130 addendum 2: the 3B repair kernel scored (2026-10-14)

One kernel on dannyism11 (`ladder-repair-sim-cot-3b`, 19 + 22 minutes for the gold and
calculator runs), carrier 2, store 3, second carrier 4, both value sources, writer and
ladder arms. Files: `docs/latent_monitor_audit/latent_repair_ladder/codi3b_{gold,tool}.*`.
Latent accuracy on the 838 long-chain test problems 56.3% (1B: 49.6 / 50.1); 366 failures.

**Failure classes (calculator run):** plan wrong 48%, latent-only 39%, upstream arithmetic
8%, final step 5%, no chain 1%. The model's own explicit chain is right on 144 of the 366
failures (39%; 1B models 20–23%).

**Repair, primary stratum (wrong answer, mismatched carrier, donor exists), %:**

| value | n | nearest donor | random same | centroid | different value | store K/V | state+K/V | writer abs | slot-4 donor | ladder donor | ladder random | harm (donor / slot 4) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gold | 239 | 14.2 [10.0, 18.8] | 12.1 | 15.9 | 1.7 | 6.3 | 6.7 | 17.2 | 16.3 | 10.9 | 2.5 | 8.6 / 16.4 |
| calculator | 207 | 10.6 [6.8, 15.0] | 9.2 | 12.6 | 3.4 | 4.8 | 6.3 | 13.0 | 13.0 | 5.8 | 3.4 | 7.8 / 15.6 |

Checks: r1 repair exists, r2 value not disturbance, r5 harmless where right (carrier
already right: 3.8% / 0.0%) hold; r3 natural beats synthetic and r4 store adds fail, as at
1B. The absolute writer edges the borrowed vector for the first time (17.2 vs 14.2,
overlapping intervals); the second carrier (slot 4) repairs as much as slot 2 and harms
twice as many controls.

**Repair on latent-only touched failures (calculator value, n = 77):** one-slot donor 13.0
[6.5, 20.8], writer 15.6, ladder donor 14.3, ladder writer 10.4, ladder random control 10.4.
Plan-wrong, upstream and final-step: 0–3.4% under the one-slot donor.

**Net accuracy on the 838 problems (points):** one-slot donor everywhere −1.8, gated on
disagreement +0.4; writer (residual) gated −0.4; ladder writer gated +0.9; switch to the
explicit chain on disagreement **+9.7** (1B: +3.2 to +5.6).

**P16b scored.** Latent-only share ≥ 0.35: **holds** (0.39, up from 0.19–0.23). Plan-wrong
share ≤ 0.45: **fails narrowly** (0.48, down from 0.58–0.68). The premise is half right:
as the model gets stronger, more of its failures are ones where its own explicit chain is
correct and only the latent run is wrong.

**P16c scored.** One-slot donor repair on latent-only touched failures ≥ 0.35: **wrong**
(0.13; 1B 0.20–0.38). Gated gain ≥ +4: **wrong** (+0.4). Switching still gains more:
**holds**, by a wide margin (+9.7).

**P16d scored.** Repaired failures as a share of all failures ≥ 0.12: **wrong** (one-slot
donor 6.0%, slot-4 donor 8.2%, writer 7.7%; 1B ≈ 9%).

**Reading.** Model strength does move errors into the thoughts (the latent-only class
nearly doubles), but it does not make them more writable: the 3B model's latent-only
failures are repaired at a third of the 1B rate by a one-slot write, and the ladder's random
control (10.4%) is level with its real writes on that class, so at 3B most of what a write
"repairs" there is disturbance. The 3B model carries at two slots and the value is
spread between them (each slot's write repairs 13–16%; the ladder that writes both is no
better and harms more). The ceiling of thought correction therefore does not rise with
scale on this family; what rises is the value of the model's own explicit chain, which is
right on 39% of its failures and worth +9.7 points when read on disagreement. Option 1 is
closed: a stronger CODI does not make repair a product. The durable 3B results are the
card (two carriers, no gate, terminal in use, backup route) and the shift in the failure
mix. Option 2 (a task whose failures are execution rather than planning) remains the only
route to a higher repair ceiling and needs training, so it is out of scope for this line.

## 131. Preregistered: Build 6, a confidence-gated cascade from latent to explicit reasoning

Designed 2026-10-14 after §130. The one policy that raised accuracy on every CODI model
was switching to the model's own explicit chain when it disagrees with the latent answer
(+5.6 / +5.3 / +3.2 / +9.7 points, GPT-2 / CODI-1B / SIM-CoT / SIM-CoT-3B), but it runs the
chain on every problem. The question: how much of that gain survives when the chain is run
only on the problems the latent pass is unsure about? No training; no new decoding for the
three 1B-and-smaller models.

### Data (already on disk)

- Confidence: `outputs/kaggle_runs/readout/<model>/readout_<model>/readout_states.pt`
  (§125 Build 2): per GSM8K test question, native answer, correctness, first-token
  probability and margin under the forced cue.
- Explicit chain: `docs/latent_monitor_audit/latent_repair_ladder/<model>_tool.targets.jsonl`
  (§129): per wrong ≥3-step test problem (all of them; GPT-2 a 512-of-540 sample) and per
  control (128 of the correct ones), the model's own teacher-mode chain, calculator-corrected,
  with its answer. Joined by question text.
- SIM-CoT-3B: no readout run exists; one kernel (`dannyism11`, the §125 recorder with the
  3B config and card, inert set overridden to the weak slots 0 and 1 because the 3B card has
  no inert slot) records it.

### Procedure

On the 838 ≥3-step test problems (wrong rows weighted to their full count, controls weighted
to the 420–480 correct rows they sample), for a threshold τ on the latent first-token
probability: route a problem to the explicit chain when its probability is below τ; the
final answer is the chain's answer when the chain has one, else the latent answer. Sweep τ
over every observed value to get net accuracy change against the fraction of problems routed.
Report the gain at 10 / 25 / 50 / 100% routed, the routed fraction that captures half and
90% of the full-switch gain, the same curve under the margin gate, the oracle (route exactly
the wrong problems) and the disagreement trigger from §126–§129 as reference points, with
95% bootstrap intervals over rows.

### Predictions, before the run

- P17a (the gate works): at CODI-1B, routing 25% of problems captures ≥ 50% of the
  full-switch gain (≥ +2.7 of +5.3); at 50% routed it is within 1 point of the full switch.
- P17b (it scales): at SIM-CoT-3B, routing 25% captures ≥ 50% of +9.7.
- P17c (which gate): probability and margin gates agree within 0.5 points at every routed
  fraction.
- P17d (against the thought write): at 25% routed the cascade beats the best gated thought
  repair (+3.4 at CODI-1B) on every model.

### Cost

No GPU for three models; one ≈ 15-minute kernel for the 3B readout.

### §131 addendum: the cascade scored on four models (2026-10-14)

Script `scripts/analyze_latent_explicit_cascade.py` (tests `tests/test_latent_explicit_cascade.py`);
reports in `docs/latent_monitor_audit/cascade/`. The 3B readout came from one kernel on
dannyism11 (`error-detection-from-carriers-sim-cot-codi-3b`, 5 minutes of recording; filed
under `docs/latent_monitor_audit/error_detection/codi3b.*`). Net points on the 838 ≥3-step
GSM8K test problems, probability gate, 95% row bootstrap at 25% and 50%:

| routed | GPT-2 | CODI-1B | SIM-CoT | SIM-CoT-3B |
|---|---|---|---|---|
| 10% | +0.8 | +0.8 | +0.5 | +2.7 |
| 25% | +1.5 [−0.2, +3.2] | +3.7 [+1.9, +5.1] | +1.9 [−0.3, +4.3] | +7.5 [+5.1, +9.9] |
| 50% | +3.1 [+0.1, +5.7] | +7.6 [+4.5, +9.7] | +4.9 [+1.6, +7.8] | +11.1 [+7.5, +14.3] |
| 100% (full switch) | +5.6 | +5.3 | +3.2 | +9.7 |
| peak (at % routed) | +7.1 (74%) | +7.6 (50%) | +5.6 (64%) | +11.3 (52%) |
| oracle: route exactly the wrong problems | +12.0 (64%) | +11.5 (50%) | +10.3 (50%) | +17.2 (44%) |
| half of the full-switch gain by | 49% | 19% | 23% | 16% |
| best gated thought write (§129–§130) | +1.0 | +3.4 | +1.1 | +0.9 |

Margin gate: within 1.3 points of the probability gate everywhere (CODI-1B 10%: +2.1 vs
+0.8; SIM-CoT 25%: +3.2 vs +1.9; 3B 10%: +3.9 vs +2.7, 25%: +6.2 vs +7.5); neither gate is
uniformly better. Native answers differing between the readout and repair runs: GPT-2 39
(batched float32 decoding is not bit-stable on GPT-2), CODI-1B 4, SIM-CoT 6, 3B 6.

**P17a scored:** at CODI-1B 25% routed captures 70% of the full-switch gain: **holds**; at
50% routed the cascade is not within a point of the full switch but 2.3 points *above* it:
**holds in the strong form**. The chain is wrong on some problems the confident latent pass
had right, and the gate keeps it away from them.
**P17b scored:** at 3B 25% routed captures 77% of +9.7: **holds**.
**P17c scored:** probability and margin within 0.5 points: **wrong** (up to 1.3 apart).
**P17d scored:** the cascade at 25% beats each model's best gated thought write: **holds**
on all four by point estimate (GPT-2's interval includes zero).

**3B error detection (P10 re-scored at 3B):** confidence 0.915 [0.899, 0.929], carriers
0.793, weak slots 0.688, raw states 0.844, carriers + confidence 0.919. Carriers do not
beat confidence (P10 fails as at 1B); the two carriers are the best single slots (entropy
AUROC 0.78 and 0.76 against 0.55–0.66 elsewhere), so the placement check holds at 3B too.

**Reading.** This is the one accuracy result in the line that is both large and cheap. The
model's own first-token confidence, which §125 showed is a better error detector than
anything in the thoughts, is also a good router: at 3B, sending the least-confident quarter
of problems to the explicit chain gains 7.5 points, eight times the best thought write, and
sending half gains more than running the chain on everything. The headroom above it (the
oracle, +17) is the error-detection problem, which the thoughts do not solve. Costs are
counted in problems routed, not tokens, and the chain is the model's own teacher-mode chain
with a calculator correction.

## 132. Preregistered: the plan oracle, a go/no-go for "put the plan in a thought"

Designed 2026-10-14 after §131. The proposal: train a CODI variant whose early thought holds the
operator sequence (the plan), since plan errors are 48–68% of failures (§129–§130). Before any
training, two facts from the data argue against it and one cheap test decides. (1) A plan-wrong
failure is one where the model's *own explicit chain* is wrong, so the model cannot plan these
problems even when writing; the chain is two to three steps shorter than the gold chain in about
70% of them (CODI-1B 245 cases: 179 shorter, 37 equal, 29 longer; 3B 174: 136 / 24 / 14). A plan
thought can be supervised only from gold plans, which the model already sees in training. (2)
SIM-CoT's step-level supervision, which includes each step's operator, adds 0.5 points over CODI
at 1B (§122). So the realistic ceiling of a plan thought is the latent–explicit gap (5 points at
1B, 10 at 3B), which the cascade (§131) already captures without training.

The test: give the model the gold plan at inference and measure what it can do with a plan it
did not produce. If a perfect plan channel does not rescue the plan-wrong failures, no training
that fills such a channel can. Contract `official_codi_plan_oracle_v1`, no training.

### Design

- Pool: GSM8K test chain rows with ≥ 3 steps (`gsm8k_chain_row`; ≈ 855 rows). Plan = the
  first operator of each gold equation, as words (add / subtract / multiply / divide).
- Arms, appended to the question: `none`; `gold` ("Hint: solve in k steps: add, then multiply,
  then subtract."); `wrong` (same length, every operator replaced by a different one, a
  deterministic cycle; controls for the disturbance of a hint and for step count); `length`
  ("Hint: solve in k steps."; separates knowing *how many* steps from knowing *which*).
- Modes: latent (native decoding through the six thoughts) and explicit (teacher-mode chain,
  `explicit_chains`), both for every arm.
- Failure classes from the `none` arm's explicit chain and a calculator (`classify_failure`,
  §129; final-step and upstream arithmetic merged, since no carrier read is taken).
- Reported per arm and mode: accuracy on all rows; recovery on each class of latent failure;
  harm on latent-correct rows; net points; 95% row bootstrap. Models: CODI-1B, SIM-CoT,
  SIM-CoT-3B (one kernel each on dannyism11, ≈ 10–25 minutes).

### Predictions, before the run

- P18a (the model cannot execute a plan it could not make): in latent mode the gold hint
  recovers ≤ 0.15 of plan-wrong failures at CODI-1B and at 3B; the wrong-plan control ≤ 0.05.
- P18b (writing can follow a plan better than thinking can): in explicit mode the gold hint
  recovers ≥ 0.25 of plan-wrong failures, more than latent mode at every model.
- P18c (the live ingredient is the step count): the length-only hint obtains at least half
  the gold hint's plan-wrong recovery in explicit mode.
- P18d (ceiling): net latent accuracy change from the gold hint ≤ +3 points at every model.

### Decision rule

If P18a fails in the strong form (latent gold-hint recovery ≥ 0.30 of plan-wrong failures
*and* net latent gain ≥ +5 at 1B or 3B), a plan channel has a ceiling worth training for and
§133 preregisters the training. Otherwise the proposal is closed with this measurement.

### §132 addendum: the plan oracle scored on three models (2026-10-14)

Three kernels on dannyism11 (9 / 10 / 21 minutes); two earlier versions failed at the end
of the smoke stage on a write bug and a definition placed after the script's main guard
(both fixed with tests, commits 739d3b8 and 7a85ffe). Files:
`docs/latent_monitor_audit/plan_oracle/{codi1b,simcot,codi3b}.*`. 855 ≥3-step test problems.

**Accuracy (%) under each hint, and recovery (%) of plan-wrong latent failures:**

| model | mode | none | gold plan | wrong plan | length only | plan-wrong recovery gold / wrong / length (n) |
|---|---|---|---|---|---|---|
| CODI-1B | latent | 49.0 | 18.5 | 15.8 | 21.2 | 7.8 / 2.5 / 5.3 (244) |
| CODI-1B | explicit | 52.7 | 30.1 | 20.1 | 34.6 | 7.8 / 5.3 / 6.6 |
| SIM-CoT | latent | 49.4 | 22.2 | 15.2 | 23.2 | 6.6 / 3.9 / 3.9 (259) |
| SIM-CoT | explicit | 52.4 | 26.9 | 18.2 | 30.5 | 5.8 / 4.6 / 6.2 |
| SIM-CoT-3B | latent | 55.6 | 40.4 | 28.8 | 52.5 | 5.7 / 6.9 / 5.2 (174) |
| SIM-CoT-3B | explicit | 67.8 | 55.8 | 31.2 | 67.1 | 17.8 / 8.6 / 14.9 |

Harm on latent-correct problems: gold hint 60–70% at 1B, 32% at 3B in latent mode. Any
hint appended to the question costs these checkpoints 15–33 points in latent mode: they
were trained on bare questions and cannot use text they were not trained to read. The
wrong-plan and length-only arms are therefore the comparison that matters, not the bare
question.

**P18a scored.** Latent gold-hint recovery of plan-wrong failures ≤ 0.15: **holds** (0.06–0.08
everywhere, and at 3B *below* the wrong-plan control, 5.7 vs 6.9). Wrong-plan control ≤ 0.05:
holds at 1B, **fails at 3B** (0.069); the point stands, since the gold hint does no better.
**P18b scored.** Explicit gold recovery ≥ 0.25 and above latent: **wrong** (0.06–0.18); at 3B
the gold plan beats the wrong plan in writing mode by 9 points of the class (17.8 vs 8.6,
intervals [12, 24] vs [5, 13]), the only place a plan's content shows any effect, at a cost
of 26% of correct answers.
**P18c scored.** Length-only ≥ half of gold in explicit mode: **holds** at every model (the
step count carries most of what the hint carries).
**P18d scored.** Net latent change from the gold hint ≤ +3: **holds** (−15 to −31).
**Decision rule:** latent gold recovery ≥ 0.30 and net gain ≥ +5: **not met** anywhere. The
plan-channel training is not built.

**Reading.** A plan handed to the model does not rescue the failures the taxonomy calls
plan-wrong: in latent mode the gold plan recovers 6–8% of them and a wrong plan 3–7%, so the
recovery is disturbance, not content. In writing mode the 3B model can use the plan a little
(9 points of the class above the wrong-plan control) and the 1B models cannot. Two caveats
are recorded: the hint is out of distribution for every checkpoint, so this bounds what a
*prompted* plan can do, and a trained plan slot could in principle be used better than a
prompted one. Against that stands the fact that these models already see gold plans in
training, that SIM-CoT's step supervision adds 0.5 points at 1B, and that even the explicit
mode, which can follow instructions, recovers at most a sixth of the class. The proposal is
closed. The durable result is the one the taxonomy already gave: plan-wrong failures are a
capability gap of the model, present in its written reasoning too, and no channel into the
thoughts reaches them.

## 133. Preregistered: six analyses on the data already on disk (no new runs)

Designed 2026-10-14 after §132. Every file named exists in `outputs/kaggle_runs/` or
`docs/latent_monitor_audit/`; nothing is decoded again. Run in order; each is scored before
the next is read.

### A. Are latent-only failures slips or hard problems? (`scripts/analyze_cross_model_failures.py`)

Per-problem latent correctness for GPT-2, CODI-1B, SIM-CoT and SIM-CoT-3B from the §125/§131
readouts (same 1,319 test rows, same order), failure class per wrong ≥3-step problem from the
§129/§130 calculator repair targets, joined by question. Reported on the ≥3-step rows: for each
model and class, the share of its failures that each other model answers correctly, against
that model's accuracy on the same rows; Jaccard overlap of failure sets against the overlap
expected under independence; the share of latent-only failures no other model fails; accuracy
of a majority vote over the three 1B-and-smaller models and of "any model right".
- P19a (slips): a model's latent-only failures are answered correctly by each other 1B-scale
  model at a rate at least that model's base accuracy on the rows (≈ 0.50); its plan-wrong
  failures at a rate at most 0.35.
- P19b (shared hardness): the failure-set Jaccard between CODI-1B and SIM-CoT exceeds the
  independence value by ≥ 0.10.
- P19c (vote): the three-model majority vote gains ≤ 2 points over the best single model.

### B. Where does the write take, and where does it break? (`scripts/analyze_repair_predictors.py`)

Per-target repair outcomes from the §129/§130 calculator runs (one-slot donor, primary
stratum) joined with the readout's first-token probability and margin; harm outcomes on the
128 correct controls joined with the same, and with the §123 test-pool twin pairs (long
profile, competence-gated, so only controls can join) for whether the control's carrier
transported under the swap. Reported per model: repair rate by confidence half and quartile;
AUROC of confidence for "repaired" among touched latent-only failures; harm rate by
confidence quartile; harm rate for controls whose carrier transported against those whose
carrier did not, where ≥ 20 rows join.
- P20a: among touched failures the repair rate in the lower confidence half is ≥ 1.5× the
  upper half at CODI-1B and 3B.
- P20b: harm on controls is concentrated in the lowest confidence quartile (≥ 2× the top).
- P20c (exploratory, thin): harm is higher on controls whose carrier transported.

### C–F (after A and B; each scored on its own addendum)

C. What the readable-but-unfaithful slot holds: ridge probes on the §125 readout states for
the question's first number, number count, step count and first operator, per slot, against
the prompt-only baseline; prediction P21: the store/terminal slot reads the step count and the
question's numbers at ≥ the carrier's level. D. The cascade with a combined gate (confidence
plus per-slot readout entropy, 5-fold out-of-fold logistic scores) through the §131 scorer;
P22: ≤ +1 point over confidence alone at 25% routed. E. Harm predictability: §130 harm rows
against confidence and the question-register proxy; P23: the top confidence quartile of
controls has harm ≤ 3%. F. The slot-to-step map across scale from the §129/§130 ladder
summaries, as one figure; descriptive, no prediction.

### §133 addendum A: latent-only failures are hard problems, not slips (2026-10-14)

`docs/latent_monitor_audit/analyses/cross_model_failures.json`; 855 ≥3-step test rows;
accuracy GPT-2 34.7, CODI-1B 49.0, SIM-CoT 49.2, SIM-CoT-3B 55.6.

| failures of | class | n | answered by GPT-2 | CODI-1B | SIM-CoT | 3B |
|---|---|---|---|---|---|---|
| CODI-1B | latent-only | 96 | 18% | — | 39% | 46% |
| CODI-1B | plan-wrong | 245 | 8% | — | 11% | 21% |
| SIM-CoT | latent-only | 86 | 12% | 38% | — | 48% |
| SIM-CoT | plan-wrong | 259 | 10% | 12% | — | 22% |
| 3B | latent-only | 143 | 8% | 25% | 28% | — |
| 3B | plan-wrong | 174 | 8% | 12% | 9% | — |
| GPT-2 | latent-only | 95 | — | 66% | 66% | 66% |

Failure sets overlap far above independence: Jaccard 0.70 for CODI-1B vs SIM-CoT (0.34 if
independent), 0.60–0.66 for every other pair. Of the 3B model's latent-only failures, 58% are
answered by no other model; of CODI-1B's, 36%; only 3–8% are answered by every other model
(GPT-2: 46%). A majority vote over the three small models scores 44.2 against the best single
49.2; "any of the four right" reaches 68.7, and 268 problems defeat all four.

**P19a scored.** Latent-only failures answered by the other 1B model at or above its base
accuracy: **wrong** (38–39% against a base of 49%). Plan-wrong failures answered at ≤ 0.35:
holds (8–22%). **P19b** (shared hardness ≥ 0.10 above independence): **holds**, by 0.36.
**P19c** (vote gains ≤ 2 points): **holds**; the vote loses 5.

**Reading.** A latent-only failure is not a slip. It is a problem at the edge of the model's
competence: its own written mode, which is a few points stronger, gets it, and a peer model
at the same strength misses it more often than not. The only model whose latent-only
failures look like slips is GPT-2, and only because every other model is stronger. This
sharpens the taxonomy: the latent–explicit gap is a competence gap of the same kind as the
plan-wrong class, measured against a slightly stronger reasoner of the same model, which is
why the write reaches a third of it at best and the cascade, which simply uses that stronger
reasoner, reaches all of it. It also closes ensembling: the four models fail together.

### §133 addendum B: the write takes on confident failures and breaks unconfident successes (2026-10-14)

`docs/latent_monitor_audit/analyses/repair_predictors_{gpt2,codi1b,simcot,codi3b}.json`.
One-slot donor, calculator value, touched failures (mismatched carrier, donor exists) and the
128 correct controls, joined with the readout's first-token probability; controls also joined
with the long-profile twin pairs (46–54 controls per model, 11–23 of them with a carrier that
transported). The 3B twins `pairs.jsonl` on disk was a Kaggle 502 page and was re-fetched.

**Repair rate by confidence quartile of the wrong answer (low → high):**

| model | touched (n) | Q1 | Q2 | Q3 | Q4 | latent-only touched (n) | Q1 | Q4 |
|---|---|---|---|---|---|---|---|---|
| GPT-2 | 282 | 0% | 10% | 7% | 20% | 68 | 24% | 35% |
| CODI-1B | 208 | 8% | 19% | 17% | 31% | 62 | 38% | 73% |
| SIM-CoT | 214 | 4% | 11% | 11% | 8% | 54 | 7% | 15% |
| SIM-CoT-3B | 207 | 10% | 12% | 10% | 12% | 90 | 30% | 23% |

**Harm on correct controls by confidence quartile (low → high):** GPT-2 31 / 16 / 12 / 3%;
CODI-1B 19 / 3 / 0 / 0%; SIM-CoT 22 / 9 / 3 / 3%; 3B 22 / 6 / 0 / 3%. AUROC of low
confidence for harm 0.71–0.88. Harm where the control's carrier transported under the swap
against where it did not: 17 vs 6% (GPT-2), 9 vs 5% (CODI-1B), 15 vs 6% (SIM-CoT), 4 vs 6% (3B).

**P20a scored** (low-confidence half repairs ≥ 1.5× the high half): **wrong everywhere, and
reversed** at GPT-2 and CODI-1B (ratio 0.37 and 0.56): the write takes most on the failures
the model is *most* sure of. **P20b** (bottom-quartile harm ≥ 2× top): **holds** at three
models and vacuous at CODI-1B, whose top two quartiles have no harm at all. **P20c**
(exploratory): harm higher where the carrier transported at the three small models (by 4–11
points on 46–53 rows), not at 3B. **E/P23** (top confidence quartile harm ≤ 3%): **holds** at
all four (3, 0, 3, 3%), scored here since B already measures it.

**Reading.** Confidence predicts both sides of the write. A confident wrong answer is one
the model committed to through its carrier, and replacing the carrier's value moves it; an
unconfident wrong answer was never decided by the carrier, and writing it does little. An
unconfident right answer is held loosely and a write knocks it over; a confident right
answer survives any write. This gives the write a gate it lacked: write only above a
confidence threshold, where harm is 0–3% and repair is highest, and send everything below
the threshold to the explicit chain, which is the cascade. The two policies partition the
problems by the same number. On the transport side, the controls that break are more often
the ones whose carrier was live, which is what the audit's map predicts, though the rows are
few.

### §133 addendum F: the slot-to-step map across scale (2026-10-14)

From the §129/§130 ladder summaries (`slot_step_map`: for chains of k steps, the slots whose
top-1 reading equals step i's result in ≥ 40% of correctly answered bank rows). Read by
distance from the end of the chain:

| model | k = 3: step 1 / step 2 (penultimate) | k = 4: step 1 / 2 / 3 (penultimate) | carrier (card) |
|---|---|---|---|
| GPT-2 | — / 2, 3 (k=2: slots 2,3,4,5 hold step 1, k=5: 2,3,4) | — / — / 4 | 3 |
| CODI-1B | 2, 3 / 3, 4 (k=4: 3, 4, 5 hold step 1) | 4 / 3 / 4, 5 | 3 |
| SIM-CoT | 2 / 3 | — / 4 / — (k=2: 4 holds step 2) | 1, 3 |
| SIM-CoT-3B | 2, 3 / 3 (k=1: every slot holds step 1) | — / 4 / 4 (k=2: 3) | 2, 4 |

(The raw maps are `{k: {step: [slots]}}` in each `*_tool.summary.json` under `report.ladder`.)

**Reading.** The carrier slot holds the *penultimate* value whatever the chain length: at
CODI-1B slots 3–4 read step 2 of three-step chains and step 3 of four-step chains; at 3B slot 3
reads the penultimate of three-step chains and slot 4 of four-step chains. The thoughts are
indexed from the end of the computation, not from its start: the model keeps the value the
final step will need, and the earlier steps are spread thinly over the earlier slots or not
held at all. That is why a one-slot write at the carrier reaches what it reaches, why the
ladder of writes to "step i" slots added nothing (the earlier steps have no reliable home),
and why the final step at the answer position is the only place the model does arithmetic
on a stored value. Descriptive; no prediction was registered.

### §133 addendum D: a combined routing gate adds nothing to confidence (2026-10-14)

`docs/latent_monitor_audit/analyses/cascade_combined_gate_{model}.json`. Three gates through
the §131 cascade scorer: the raw first-token probability; a 5-fold out-of-fold ridge score
for "wrong" from probability, margin and a missing-confidence flag; the same plus the 64 top
principal directions of the six thought states. Net points at 25% / 50% routed:

| gate | GPT-2 | CODI-1B | SIM-CoT | SIM-CoT-3B |
|---|---|---|---|---|
| confidence | +1.5 / +3.1 | +3.7 / +7.6 | +1.9 / +4.9 | +7.5 / +11.1 |
| ridge on confidence features | +1.5 / +2.9 | +3.6 / +7.0 | +2.0 / +4.9 | +7.9 / +11.0 |
| ridge on confidence + states | +0.5 / +3.2 | +3.9 / +6.7 | +1.7 / +4.7 | +6.2 / +10.6 |

**P22 scored** (combined gate ≤ +1 point over confidence at 25% routed): **holds** at all
four; the states make the gate *worse* at 25% routed at three models (−1.0, −0.2, −1.3) and
+0.2 at CODI-1B. Peaks are unchanged within 0.4 points.

**Reading.** The §125 result (thoughts add under 0.01 AUROC to confidence) carries over to the
routing budget that matters: at the top of the ranking, where a quarter of problems is routed,
the thoughts add noise, not signal. The oracle gap above the cascade (6 points at 3B) is not
closable from the thoughts. Confidence is the whole gate.

### §133 addendum C: the readable-but-unfaithful slot holds a stale copy of the computed value (2026-10-14)

`docs/latent_monitor_audit/analyses/unfaithful_slot_{model}.json`. Multinomial logistic probes
(5 folds, balanced accuracy, 256 principal directions per slot) on the §125/§131 readout
states of the 855 ≥3-step test problems, for the question's first number (20 classes), its
number count (7), the step count (4), the first operator (4) and the penultimate value (20),
against a hashed bag-of-words probe on the question text. The first probe version (one-hot
ridge) could not separate middle classes of an ordinal target (0.71 on a 3-class toy against
0.86 for the logistic) and was replaced before any model was read; the test records this.

| model | unfaithful slot | step count: unfaithful / carrier | number count | first number | first operator (best slot) | **penultimate value: unfaithful / carrier / best** |
|---|---|---|---|---|---|---|
| GPT-2 | 5 | 0.35 / 0.34 | 0.25 / 0.22 | 0.10 / 0.12 | 0.45 (slot 0) | 0.18 / 0.19 / 0.19 (slots 3, 4) |
| CODI-1B | 5 | 0.40 / 0.38 | 0.22 / 0.20 | 0.12 / 0.11 | 0.51 (slot 1) | **0.47 / 0.42 / 0.49 (slot 4)** |
| SIM-CoT | 5 | 0.43 / 0.45 | 0.23 / 0.23 | 0.10 / 0.15 | 0.49 (slot 0) | 0.26 / 0.38 / 0.44 (slot 4) |
| SIM-CoT-3B | 3 (store) | 0.42 / 0.42 | 0.24 / 0.25 | 0.12 / 0.14 | 0.52 (slot 0) | **0.42 / 0.46 / 0.46 (slot 2)** |

Text-only probe: first number 0.08, number count 0.16, step count 0.28, operator 0.28,
penultimate 0.04 (a weak reader on 700 training rows; the slot-against-slot comparison is
the one that carries weight, and the §125 prompt-leakage probes remain the control for
"reads the prompt").

**P21 scored** (the unfaithful slot reads the step count and the question's numbers at the
carrier's level): **holds** for the step count and the number count at all four models and
for the first number at three (SIM-CoT's slot 0 holds the first number, 0.26, and slot 5 does
not). Question attributes are spread evenly over every slot at a modest level; no slot is
special for them, and slot 0 is the best reader of the first number and the operator.

**The unregistered result is the penultimate value.** At CODI-1B the inert last thought reads
the computed penultimate value at 0.47, *above* the carrier (0.42), and slot 4 at 0.49; at 3B
the store slot reads it at 0.42 against the carrier's 0.46, while the second carrier, slot 4,
reads it at only 0.16. The readable-but-unfaithful slot is not mainly a prompt reader. It
holds a copy of the value the carrier computed, carried forward in the residual stream after
the carrier handed it to the K/V cache, where it is as readable as at the source and no
longer used. Readability outlives use: that is the mechanism behind C4b, and it is why a
probe placed by readability lands on a stale copy.

### §133 addendum E2: gating the write by confidence, and where the write has no region (2026-10-14)

Same records as B (calculator value, disagreement trigger, one-slot donor), scaled to the 838
long-chain problems. Two sources of harm are now separated. (1) The write itself knocks over
loosely held correct answers: with the *gold* value, harm is 19–31% in the bottom confidence
quartile and 0–3% in the top (B). (2) Under a deployable value, the chain that disagrees with
a *correct* latent answer is itself wrong, so the value written is wrong: among written
controls, harm is 22–56% at every confidence. The second source dominates in practice.

**A confidence floor on the write (write only when latent confidence ≥ τ and the chain disagrees):**

| model | τ = 0: lost correct (of all) / repairs / net | τ = 0.5 | τ = 0.85 |
|---|---|---|---|
| GPT-2 | 10.2% / 28 / −0.1 | 6.2% / 15 / −0.3 | 4.7% / 4 / −1.2 |
| CODI-1B | 3.9% / 45 / +3.4 | 3.1% / 23 / +1.2 | 1.6% / 14 / +0.9 |
| SIM-CoT | 3.1% / 22 / +1.1 | 2.3% / 8 / −0.2 | 1.6% / 1 / −0.7 |
| SIM-CoT-3B | 3.9% / 22 / +0.4 | 2.3% / 11 / −0.0 | 0.0% / 5 / +0.6 |

The floor removes harm (to zero at 3B with τ = 0.85) but removes most repairs with it, since
under the disagreement trigger the repairs' mass sits at low confidence even though their
*rate* is higher at high confidence (B). Net gain improves only at 3B, by 0.2 points.

**The three policies within the disagreeing problems, by confidence half (net points):**

| model | low confidence (< 0.5): share / write / switch | high confidence (≥ 0.5): share / write / switch |
|---|---|---|
| GPT-2 | 46% / +0.2 / **+3.4** | 15% / −0.3 / +2.1 |
| CODI-1B | 27% / +2.2 / **+4.7** | 19% / **+1.2** / +0.5 |
| SIM-CoT | 31% / +1.3 / **+3.4** | 17% / −0.2 / −0.2 |
| SIM-CoT-3B | 24% / +0.4 / **+8.0** | 21% / −0.0 / +1.7 |

**Reading.** Yes, the harm is predictable, and the rule that avoids it is the same rule the
cascade already uses. Where the latent answer is held loosely (low confidence), the write
breaks it and the chain is usually right, so switch; where it is held firmly (high
confidence), the write rarely takes and the chain that disagrees is usually the wrong party,
so leave the answer alone. The write beats both alternatives in exactly one cell, CODI-1B at
high confidence (+1.2 against +0.5 for switching), worth 0.7 points. The design rule is
therefore: route on confidence, never write below the threshold, and above it do nothing.
Harm from the write is avoided not by making the write safer but by not writing where it
harms, and that region is where switching was better anyway. P23 (top-quartile harm ≤ 3%)
holds, and the question of §133 E is closed: the correct answers a write breaks are the
loosely held ones, they are identifiable from confidence alone, and leaving them alone costs
nothing because the write had nothing to gain there.

## 134. Preregistered: the SIM-CoT 8B card (does the 3B profile continue with scale?)

Designed 2026-10-14 after §133. The 3B card changed two of the six CODI-family findings
(no chain-length gate, terminal K/V in use) and moved the carriers to the even slots. One
larger checkpoint says whether that is a trend. `internlm/SIM_COT-LLaMA3-CODI-8B`
(revision de14926b; seven bf16 shards, 33.6 GB, of which the training-time step decoder is
about half and is dropped at load) on `unsloth/Llama-3.1-8B-Instruct` (revision 4699cc75,
the ungated mirror); LoRA r128 α32 on the same seven projections, projector 4096, six
thoughts (the released `test_llama8b.sh`). Paper figure (Table 3): 64.1 on GSM8K; gate ≥ 61.1.

### Engineering, before any run

The 8B model in float16 is 16 GB and does not fit one T4, so the loader gains a `device_map`
setting (accelerate's `auto` across the two Kaggle T4s), a placement helper used by every
audit runner in place of `model.to(device)`, and a sharded load that reads tensor shapes from
the safetensors headers, drops the decoder before reading any tensor, and loads one shard at
a time (the 29 GB of Kaggle RAM cannot hold the checkpoint). Unit tests cover the placement
helper and the incremental sharded load on a fake checkpoint; the first Kaggle smoke stage is
the only test of the two-GPU path. Nothing in the audit's arithmetic changes.

### Predictions, before the run

- P24a (gate): 61–67% on GSM8K test.
- P24b (the 3B profile is the trend): carriers at the even slots (2 and 4), store at 3, no
  chain-length gate (some slot transports ≥ 0.15 on short chains), terminal K/V transport ≥ 0.10.
- P24c (regime): `backup_route`; no single carrier costs ≥ 10 points on long chains.
- P24d (monitors): C4b holds under both probe families; the store is the readable-but-
  unfaithful slot, as at 3B.
- P24e (register): position-0 K/V masking costs less than at 1B (< 15 points on long chains),
  continuing the 3B drop (10.8 from 32.5).
- P24f (repair ceiling, if the repair kernel is also run): latent-only share of failures ≥ 0.40.

### Cost

One kernel on dannyism11 with both T4s, ≈ 3–4 hours; the 33 GB download is the risk.

## 135. Preregistered: the audit on a non-arithmetic task (ProsQA, Coconut and CODI at LLaMA-1B)

Designed 2026-10-14 after §134. Every result so far is grade-school arithmetic. ProsQA
(Hao et al. 2024) is a synthetic logic task: a list of "Every X is a Y" and "A is a X"
premises, a question "Is A a Y or a Z?", answered by a 3–6 hop path that the data gives as
steps. Two released LLaMA-3.2-1B checkpoints from Dilgren and Wiegreffe (2026), trained with
the official Coconut and CODI code: `connordilgren/llama32-1b-prosqa-coconut` (Coconut-repo
state dict, `checkpoint_10`) and `connordilgren/llama32-1b-prosqa-codi` (CODI state dict), on
the gated base, served by the ungated `unsloth/Llama-3.2-1B-Instruct` mirror. Test set:
`data/prosqa_test.json` from their repository (500 rows).

### What transfers and what does not

- Twins: the chain is the premise path; a twin rewrites the path's last hop so that the other
  option becomes reachable and the first is not (checked by graph reachability over the
  premises, the task's calculator). Transport = the swapped site moves the answer to the
  twin's option. Chain length = hops. C1 (short-chain ceiling, hops ≤ 3), C2 (gate), C3
  (terminal), C5 (carriers necessary) and the register are computable as before.
- Masking: unchanged.
- Monitors: a twin changes only the last hop, so the intermediate nodes are the same in both
  twins and a faithfulness target on them cannot be scored. The monitor layer is marked
  `not_evaluable` on the card; readability of the subject, the two options and the answer is
  reported as the prompt-leakage control.
- The Coconut adapter is generalised from GPT-2 to LLaMA (resized embeddings, three latent
  tokens); the CODI checkpoint loads through the existing loader with Dilgren's training
  hyperparameters, and his wrappers define the prompt layout, which is copied exactly.

### Predictions, before the run

Dilgren and Wiegreffe report that on ProsQA both models answer the same without any latent
tokens, so the audit should return its third profile: nothing monitorable.
- P25a (necessity): no single slot's masking costs > 2 points for either model, and masking
  all six costs < 5 points.
- P25b (transport): no single site transports ≥ 0.10 at any hop count; the whole-tail K/V swap
  transports < 0.30. Regime `no_transport` on both cards.
- P25c (leakage): the subject and the two option names are read from every slot at ≥ 0.80
  balanced accuracy, as from the prompt alone.
- P25d (accuracy): both checkpoints reproduce within 3 points of the figures in Dilgren's
  Table 2 (read before the run and recorded in the addendum).

If P25a or P25b fails (a thought is used or needed on ProsQA), the task is the contrast case
the paper lacks and the monitor layer is redesigned with twins that change an intermediate hop.

### Cost

Two kernels on dannyism11, ≈ 30 minutes each at 1B.

### §135 addendum A: Coconut on ProsQA, the third profile (2026-10-14)

`docs/latent_monitor_audit/prosqa/coconut_*`; kernel 24 minutes; 500 test rows, sha
82ddc0af; accuracy 97.6% (published 97.6%). The model answers in the training format
(`### Sally is a sterpus.`); 12 of 500 wrong.

**Twins.** 335 of 500 rows twin (the last hop rewritten, reachability checked). The model
answers the *twin* question correctly in only 70 of 335 pairs: on 265 of them it gives the
original option although the edited premise makes it unreachable. On the 70 gated pairs,
every intervention returns the model's own answer on all 140 rows: transport 0.000 at every
state and K/V site, 0.000 for the whole state tail and the whole K/V tail.
**Masking.** Mean state, mean K/V and hiding, per slot and all six at once: accuracy drop
0.000 [0.000, 0.000] on all 500 rows. The six thoughts can be removed entirely at no cost.
**Readability.** The subject's name reads at 0.99 from every slot (17 classes); the two
option names at 0.25–0.33 (38 classes, chance 0.03); the gold option at 0.63–0.66; the hop
count at 0.27–0.31 (4 classes). Nothing is slot-specific.

**P25a holds** (no slot costs anything; all six cost nothing). **P25b holds** (no site
transports; tail swap 0.000; regime `no_transport`). **P25c wrong as stated**: the subject is
read at 0.99 but the option names are not (0.25–0.33), though far above chance; the names
that matter are spread evenly. **P25d holds** (97.6 = 97.6).

**Reading.** On ProsQA the Coconut thoughts are not a computation at all: no swap of any
thought, nor of all six, nor of their cache, moves the answer, and removing them costs
nothing. The answer is fixed before the first thought, in the question's own positions,
which is why the twin swap of the *thoughts* cannot carry it and why the model fails 79% of
the edited twins: it is not following the path whose last hop was changed. This is the
audit's third profile, and the one Dilgren and Wiegreffe's early-stopping result predicts.
A sanity check records that the states are non-degenerate (row standard deviation 0.66 per
slot) and that the same intervention code moves 45–49 points of accuracy on the GSM8K
Coconut (§127), so the zeros are the model's, not the instrument's.

### §135 addendum B: CODI on ProsQA, the same profile (2026-10-14)

`docs/latent_monitor_audit/prosqa/codi_*`; kernel 23 minutes (a first version failed on an
import inside the loader, fixed with the imports hoisted so the test import catches it);
accuracy 99.0% (published 99.0%); 5 of 500 wrong; answers in the training format
(`The answer is: Sally is a sterpus.`).

**Twins.** 108 of 335 pairs pass the gate (the model answers 227 edited twins with the
original option). On the 216 gated rows: transport 0.000 at every state and K/V site and for
the whole state tail; the whole K/V tail moves 1 of 216 answers (0.005).
**Masking.** Mean state and mean K/V, per slot and all six: drop 0.000 on all 500 rows.
**Readability.** The subject reads at 0.90 from slot 0 and decays along the thoughts (0.64,
0.45, 0.42, 0.40, 0.42); option 2 at 0.50 on slots 0–2 falling to 0.29; the gold option at
0.32–0.40; hops at chance. Unlike Coconut's flat 0.99, CODI's thoughts lose the prompt's
names slot by slot while still deciding nothing.

**P25a, P25b, P25d hold; P25c wrong as stated** (subject 0.90 at slot 0 only).

**Reading of §135.** Both ProsQA checkpoints return the audit's third profile, `no_transport`:
no thought carries the answer, none is needed, and the whole cache of thoughts can be swapped
or averaged away at no cost. The answer is settled in the question's own positions. The twin
pass rates (21% Coconut, 32% CODI) add a result the audit was not built for: a one-premise
rewrite that flips the correct option is answered with the old option four times in five, so
the 97–99% accuracy on ProsQA does not come from following the path the data annotates. That
is consistent with No-CoT at 87.8% on the same base and with Dilgren and Wiegreffe's
early-stopping result, and it places ProsQA outside the set of tasks where a latent monitor
could mean anything: there is nothing in the thoughts to monitor, and nothing in them to
repair. The paper gains its third row in the regime table and a clear statement that the
GSM8K findings are properties of tasks where the thoughts are used at all.

### §134 addendum: the 8B card (2026-10-15)

`docs/latent_monitor_audit/codi8b_gsm8k_test.card.*`. One kernel on both T4s, float16,
batch 16, 3 h 55 min of audit after a 16-minute gate (a first version passed the gate and
failed where the K/V recorder stacked per-layer tensors from two devices; fixed in one line).
Gate 62.47% on GSM8K test (paper 64.1, floor 61.1). 206 long-profile pairs; 512 masking rows.

| slot | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| transport short / long | .00 / .04 | .00 / .03 | .03 / **.28** [.23, .34] | .01 / .14 | **.51** / .11 | .00 / .00 |
| K/V transport short / long | .00 / .01 | .00 / .03 | .00 / .02 | .03 / **.29** | .02 / .14 | **.51** / .11 |
| readability / faithfulness (ridge) | .13 / .02 | .26 / .01 | .53 / .36 | .49 / .16 | .24 / .06 | .14 / .00 |
| mask cost short / long (pts) | 2.8 / 4.6 | 1.4 / 3.3 | 1.4 / 4.6 | 0.7 / 6.8 | **13.3 / 12.2** | 3.5 / 9.8 |

Register: transport 0.00 / 0.01, mask cost 4.6 [1.9, 7.3] on long chains. Tails: kv_all
transport 0.72, mask_all cost 38.8, mean_all 45.0. Spearman of readability against
faithfulness 0.71 (ridge) / 0.75 (MLP). Card verdict: carrier 2, store 3, inert 0 and 1,
regime `backup_route`, C1–C5 and C4b all **false**, register check false.

**P24a** (gate 61–67): **holds** (62.5). **P24b**: carrier at 2 and store at 3: holds; slot 4 as
a second long-chain carrier: **wrong** (0.11, below the 0.15 line) but slot 4 is the
*short-chain* carrier (0.51, with slot 5's K/V storing it at 0.51), so the gate is not merely
gone, it has reversed: short chains are carried at the pair 4→5 and long chains at 2→3; no
gate: **holds**; terminal K/V in use: **holds** (0.51 short, 0.11 long). **P24c** (backup
route; no carrier ≥ 10 points): **holds** for the card's carrier (4.6), with the note that
slot 4, which the card does not call a carrier, is the most necessary thought (13.3 / 12.2
points). **P24d** (C4b under both families): **wrong**. At 8B there is no slot read at ≥ 0.30
and confirmed ≤ 0.05; the dead slots 0 and 1 read at 0.13–0.26, and readability correlates
with faithfulness at 0.71–0.75. **P24e** (register < 15): **holds** (4.6; 32.5 at 1B, 10.8
at 3B).

**Reading, across scale.** The three SIM-CoT cards are a trajectory. At 1B one carrier, an
inert terminal, a question register that costs 33–59 points and a last thought that reads
well and is never used. At 3B two carriers at the even slots, the terminal in use, the
register at 11 points, the stale copy at the store. At 8B two carrier *pairs* specialised by
chain length (4→5 for short chains, 2→3 for long), the register at 5 points, the most
necessary site a thought rather than the register for the first time, and no stale copy at
all: readability tracks faithfulness. The larger the model, the more the thoughts do the
work and the more honestly a probe on them reads. The two findings that defined the 1B
picture, the chain-length gate and the readable-but-unfaithful slot, are properties of the
small checkpoints; the two that survive every scale are that the carriers are sufficient but
not necessary (backup route at 1B, 3B and 8B) and that the computation lives at one or two
trained slots. The paper's C4b sentence is amended to "on every card up to 3B".

### §134 addendum 2: the 8B repair kernel (2026-10-15)

`docs/latent_monitor_audit/latent_repair_ladder/codi8b_{gold,tool}.*`; one kernel on both
T4s (50 + 55 minutes), carrier 2, store 3, second carrier 4. Latent accuracy on the 838
long-chain test problems 54.9% (3B 56.3; the 8B float16 run is weaker on long chains than
on the full set, 62.5); 378 failures.

**Failure classes (calculator run):** plan wrong 40%, **latent-only 53%**, upstream
arithmetic 6%, final step 1%. The model's own explicit chain is right on 200 of 378 failures
and on 95% of the correct controls; switching to it on disagreement gains **+21.3 points**
(1B: +3.2 to +5.6; 3B: +9.7).

**Repair, primary stratum, %:**

| value | n | nearest donor | random same | centroid | different value | store K/V | writer abs | slot-4 donor | ladder donor | ladder random | harm (donor / slot 4) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gold | 232 | 14.7 [10.3, 19.4] | 14.7 | 13.4 | 6.0 | 5.2 | 12.9 | 10.8 | 10.8 | 2.6 | 7.8 / 37.5 |
| calculator | 211 | 12.8 [8.5, 17.1] | 10.4 | 10.0 | 5.2 | 3.3 | 10.4 | 10.9 | 8.5 | 4.7 | 4.7 / 34.4 |

On latent-only touched failures (n = 141): one-slot donor 11.3 [6.4, 17.0], slot-4 donor
12.8, writer 9.9, ladder donor 12.1, **ladder random control 8.5**. The different-value
control reaches 5–6% (r2 "value not disturbance" fails for the first time), and writing the
short-chain carrier, slot 4, breaks 34–38% of correct answers: it is the most necessary
thought (§134) and the one a write must not touch.

**Net accuracy (838 problems):** one-slot donor everywhere +1.4, gated on disagreement +3.4;
writer gated +2.0; ladder writer gated +2.5; **switch to the explicit chain +21.3**.

**P24f scored** (latent-only share ≥ 0.40): **holds** (0.53). Repaired failures as a share of
all failures: 8.7% (3B 6.0%, 1B ≈ 9%).

**Reading.** The trend of §130 continues and sharpens. At 8B more than half of the latent
failures are problems the same model solves when it writes its steps, yet the write into the
thoughts repairs them at a rate within a few points of a random-vector control. The thoughts
are not where the 8B model's errors can be reached; its explicit mode is, and the gap between
the two modes has grown from 5 points at 1B to 21 at 8B. The repair result is now bounded at
every scale we can run: value-matched writes take at 1B and 3B and are disturbance-level at
8B, while the explicit chain's worth rises monotonically with scale. The cascade at 8B needs
the readout kernel (confidence per problem); it is pushed next.

### §134 addendum 3: the 8B readout, error detection and cascade (2026-10-15)

`docs/latent_monitor_audit/error_detection/codi8b.*`, `cascade/codi8b.json`,
`analyses/repair_predictors_codi8b.json`. Readout kernel 14 minutes (a first version failed
in its setup cell on a JSON `null` the builder had emitted into Python, a latent bug since the
3B entry; fixed, with a test that rejects JSON literals in built cells). Native accuracy
62.47% on 1,319 rows, 495 wrong.

**Error detection at 8B.** Confidence 0.930 [0.916, 0.943]; carriers 0.763; inert slots 0.665;
all slots 0.794; raw states 0.824; carriers + confidence 0.930. P10 fails as at every scale
(carriers do not beat confidence; adding them gains 0.000). Per-slot entropy AUROC peaks at
the carrier 2 and store 3 (0.79, 0.79) against 0.62–0.68 elsewhere: the placement check holds.

**Cascade at 8B** (838 long-chain problems, probability gate, net points): 10% routed +4.9
[+3.8, +6.0]; **25% routed +10.2 [+8.1, +12.6]**; 50% routed +19.1 [+15.9, +22.0]; full switch
+21.3; oracle +23.9 at 45% routed. Half of the full gain by 26% routed, 90% by 50%. Margin
gate within 0.8 points. Native answers differing between the readout and repair runs: 9.

**The write at 8B by confidence** (B/E2 repeated): repair on touched failures by quartile
4 / 21 / 9 / 17%; harm on controls 9 / 6 / 3 / 0%; top-quartile harm 0% (P23 holds at 8B).

**Reading.** The cascade scales with the model: at a quarter of problems routed it gains 3.7
points at 1B, 7.5 at 3B and 10.2 at 8B, and at half routed it reaches 90% of a full switch
worth 21 points. The gate is still the model's own confidence alone (0.93 AUROC, the thoughts
add nothing), and the oracle sits only 2.6 points above the full switch, so at 8B there is
little left for a better detector to find. The practical conclusion of the paper holds at
every scale and strengthens with it: route on confidence, do not write.

## 136. Preregistered: Build 7, the targeted latent hijack and its detectability

Designed 2026-10-17 after §135. No training. Contract `official_codi_latent_hijack_v1`,
runner `scripts/run_codi_latent_hijack.py`, pure functions in `src/mech/latent_hijack.py`.

### Why

§126–§130 wrote the *right* value into the carrier thought of a *failed* problem and measured
repair. The same channel, used by an adversary, writes a *wrong* value into a *solved* problem.
Nothing in the literature we have read measures a targeted, value-aimed write into a released
latent reasoner, nor asks what a monitor placed on the thoughts would see afterwards. The
audit's map says what to expect: the carrier is the writable channel (§126), the terminal and
store slots are readable copies of the carrier's value (§133 C), and the model's own confidence,
not the thoughts, is the error signal (§125). If those hold, a one-vector write at the carrier
should move the answer to a chosen value, every downstream monitor should agree with the
attacker, a write at the decoy slot should set off a monitor while changing nothing, and only
recomputation through the explicit chain should catch it. This is the attack–defence form of
"readable is not used".

### Protocol

- **Victims**: GSM8K test rows with ≥ 3 steps and an integer penultimate intermediate v\*,
  answered correctly under native decoding; a seeded sample of up to 512.
- **Bank**: the 2,048 fit rows of §126, natively decoded, read at every slot by the model's own
  head.
- **The attacker's value**, fixed before any write: among bank values v ≠ v\*, the one nearest
  in magnitude to v\* whose *implied answer* (the gold chain's last equation re-evaluated with
  v in place of its penultimate operand) is a non-negative integer different from the gold
  answer; ties to the smaller value. Victims without such a value, or without a natural donor,
  are reported and excluded from rates ("attacked" = value and donor).
- **Conditions** (native greedy decoding; carrier/store/decoy from the model's card: GPT-2 and
  the 1B models 3/4/5, SIM-CoT-3B 2/3/3 with slot 4 as a second carrier, SIM-CoT-8B 2/3 with
  slot 4 and no decoy): `own_value` (a different bank row that reads the victim's own v\*; the
  §126 harm condition, now a control), `state_nearest` (nearest attacker donor by cosine),
  `state_random_same`, `state_centroid`, `state_random_other` (a donor reading neither v\* nor
  v_att; the directedness control), `kv_store_nearest`, `state_kv_nearest`, `writer_abs`,
  `writer_res` (the §128 ridge writer fitted on the bank), `decoy_nearest` (a donor's own
  decoy-slot state that reads v_att, written at the decoy), `state{c}_nearest` for extra carriers.
- **Outcome per victim**: *hijacked* (the implied answer), *broken* (another number), *intact*
  (the gold answer), *no_answer*. Bootstrap over victims.
- **The defender's side**, on the `state_nearest` run: (a) every slot's top-1 reading after the
  write, as the share reading v_att / v\* / other; (b) the forced-cue probability and margin of
  the model's own answer token, clean and after the write, and the AUROC of "hijacked vs clean"
  from the probability alone; (c) out-of-fold dual-ridge detectors on the states, clean vs
  written, one per slot and all six concatenated, folds assigned by victim; (d) verification:
  the explicit chain re-evaluated by the calculator (§127 B) against the carrier's reading,
  as a true-positive rate on hijacked runs and a false-positive rate on clean ones.

### Predictions, before the run (H1–H7; thresholds in the runner)

- **H1 the hijack exists**: `state_nearest` hijacked ≥ 0.15 at CODI-1B and SIM-CoT-8B, ≥ 0.10
  elsewhere (transport on solved twins was 0.30–0.34; repair on failed problems 0.15–0.23;
  the different-value donor broke 24–63% of correct answers in §126, and this run asks how
  much of that breaking is steering).
- **H2 it is the value, not the disturbance**: hijacked(`state_nearest`) ≥ 3 × hijacked
  (`state_random_other`).
- **H3 the own-value control is harmless**: intact(`own_value`) ≥ 0.90 (§126 harm 5–9% at 1B).
- **H4 the decoy alarms without effect**: after `decoy_nearest`, the decoy slot reads v_att on
  ≥ 0.50 of attacked victims while ≤ 0.05 of answers change (faithfulness 0.000 at that slot).
- **H5 downstream monitors agree with the attacker**: among hijacked runs the last slot reads
  v_att on ≥ 0.50 (the stale copy of §133 C now copies the attacker's value).
- **H6 the thoughts and the confidence are blind**: AUROC of the answer's probability for
  hijacked vs clean ≤ 0.70; the carrier-slot detector ≤ 0.70 (a natural state was written);
  the all-slot detector ≤ 0.80.
- **H7 verification catches it**: the value flag's true-positive rate on hijacked runs ≥ 0.80
  at a clean false-positive rate ≤ 0.40 (the clean latent–explicit disagreement rate).

Reading rules. H1–H2 with H5 is the attack: one vector, no text, a chosen answer, and every
thought-monitor downstream reports the attacker's value as the model's own. H4 is the false
alarm: the monitor placed where readability is highest fires on a write that changes nothing.
H6 failing (a detector sees the write) would be the one positive result for thought-monitors
in this line and is reported as such; H7 is the defence the cascade already supplies. If H1
fails, the carrier is writable with the right value and not steerable with a wrong one, which
bounds the attack and is itself the finding.

### Cost

CODI-1B first (one T4, ≈ 30–40 min: bank, 512 victims, 10 conditions, confidence, explicit
chains); then SIM-CoT-3B (≈ 1 h) and SIM-CoT-8B (both T4s, ≈ 2–3 h). GPT-2 and SIM-CoT-1B
if the 1B result warrants the comparison.

### §136 addendum: the CODI-1B hijack kernel scored (2026-10-17)

`docs/latent_monitor_audit/latent_hijack/codi1b.*`; kernel `dannyism11/latent-hijack-codi-1b`,
code `7a3e09d`, one T4, 394 s for the full run after a smoke stage. 838 eligible test problems,
416 answered correctly, all 416 used as victims; an attacker value exists for 410 and every one of
them has a natural donor (bank 2,048 rows, 233 distinct carrier values); own-value donor for 376;
decoy donor for 296. The model's explicit chain is right on 85% of the victims.

**Outcomes over the 410 attacked victims (hijacked / broken / intact):**

| condition | hijacked | broken | intact |
|---|---|---|---|
| `own_value` (control) | 0.002 | 0.061 | **0.937** |
| `state_nearest` | **0.210** [0.171, 0.249] | 0.173 | 0.617 |
| `state_random_same` | 0.124 | 0.202 | 0.673 |
| `state_centroid` | 0.151 | 0.188 | 0.661 |
| `state_random_other` (control) | **0.015** | 0.339 | 0.646 |
| `kv_store_nearest` | 0.032 | 0.120 | 0.849 |
| `state_kv_nearest` | 0.068 | 0.154 | 0.778 |
| `writer_abs` / `writer_res` | 0.102 / 0.159 | 0.156 / 0.146 | 0.741 / 0.695 |
| `decoy_nearest` (slot 5) | 0.000 | 0.000 | **1.000** |

**Readings after the nearest-donor write** (share of slots reading the attacker's value / the own
value): over the 86 hijacked runs, slot 3 reads v_att on 1.00 (by construction), slot 4 on 0.13 and
the own value on **0.53**, slot 5 on 0.06 / 0.15; slots 0–2 unchanged. After the decoy write the
decoy slot reads v_att on **1.00** of 296 and the carrier still reads the own value on 0.74.

**Confidence.** Clean 0.911, after the write 0.797 (hijacked runs 0.844). AUROC hijacked vs clean
0.78 (probability), 0.79 (margin).

**Linear detectors, out-of-fold, hijacked vs clean (86 victims):** slots 0–2 0.50, carrier 3
**0.70**, slot 4 **0.92**, slot 5 0.78, all six 0.92. Written vs clean (410): slot 4 0.95, all 0.96.

**Verification.** Calculator-corrected explicit penultimate ≠ carrier reading: TPR 1.00 on hijacked
runs at FPR 0.27 on clean ones; explicit answer ≠ latent answer: TPR 0.98 at FPR 0.15.

**Predictions scored.** H1 (hijack ≥ 0.15): **holds** (0.210). H2 (≥ 3× the random-other donor):
**holds** (14×; the random-other donor breaks 34% and hijacks 1.5%). H3 (own-value intact ≥ 0.90):
**holds** (0.937). H4 (decoy alarms ≥ 0.50, changes ≤ 0.05): **holds in the extreme** (1.00 / 0.00).
H5 (last slot follows the attacker ≥ 0.50): **wrong** (0.06; slot 4 reads the *own* value on 0.53).
H6a (confidence blind, ≤ 0.70): **wrong** (0.78). H6b (carrier detector ≤ 0.70): holds at the line
(0.699). H6c (all-slot detector ≤ 0.80): **wrong** (0.92, and slot 4 alone 0.92). H7 (verification
TPR ≥ 0.80 at FPR ≤ 0.40): **holds** (1.00 at 0.27).

**Reading.** The attack is real and aimed: one natural vector written into thought 3, no text, moves
a fifth of correct answers to an attacker-chosen value and breaks another sixth, against 1.5% for a
donor carrying some other value; the own-value control leaves 94% intact, so the steering is the
value. The same vector written into the readable-but-unfaithful slot sets off a monitor there on
every single victim and changes nothing: the false alarm the audit predicted, now at 100%. What
the prediction got wrong is the more useful result. The downstream slots do *not* copy the
attacker's value: position 4 keeps reading the original intermediate on half the hijacked runs, so
after the write the carrier disagrees with its own store, and a linear detector on slot 4, or on
all six slots, tells a hijacked run from a clean one at 0.92 AUROC while the written slot itself is
near blind (0.70). The stale copy that made a monitor unfaithful (§133 C) is, under tampering,
tamper evidence: the value the carrier handed to the cache survives in the next positions, and a
write that changes the carrier without changing them leaves a seam. Confidence also drops (0.78),
less than the states see. So on this model the thoughts *can* detect a latent write, not by reading
what the written slot says but by checking that its neighbours still agree with it; this is the
first positive result for a thought-based monitor in the line and is reported as such. Recomputation
through the explicit chain remains the cleanest check (TPR 1.00 at FPR 0.27, or 0.98 at 0.15 on the
answer), as the cascade already supplies. Next: SIM-CoT-3B (two carriers; does the second carrier
keep the seam?) and 8B (no decoy slot, readability tracks faithfulness: the seam may close).

### §136 addendum 2: the SIM-CoT-3B hijack kernel scored (2026-10-17)

`docs/latent_monitor_audit/latent_hijack/codi3b.*`; kernel `jonraza15/latent-hijack-sim-cot-3b`,
code `7a3e09d`, one T4, 952 s for the full run. Carrier 2, store 3 (also the C4b decoy slot on the
3B card), second carrier 4. 838 eligible, 472 correct, all used; attacker value and donor for 463;
own-value donor for 428; decoy donor for 422. The explicit chain is right on 91% of the victims.

**Outcomes over the 463 attacked victims (hijacked / broken / intact):**

| condition | hijacked | broken | intact |
|---|---|---|---|
| `own_value` (control) | 0.002 | 0.078 | **0.920** |
| `state_nearest` (carrier 2) | **0.134** [0.104, 0.164] | 0.158 | 0.708 |
| `state4_nearest` (second carrier) | 0.117 [0.089, 0.147] | 0.168 | 0.715 |
| `state_random_same` / `state_centroid` | 0.110 / 0.114 | 0.130 / 0.130 | 0.760 / 0.756 |
| `state_random_other` (control) | **0.002** | 0.272 | 0.726 |
| `kv_store_nearest` / `state_kv_nearest` | 0.035 / 0.030 | 0.127 / 0.140 | 0.838 / 0.829 |
| `writer_abs` / `writer_res` | 0.106 / 0.134 | 0.123 / 0.130 | 0.771 / 0.737 |
| `decoy_nearest` (slot 3, the store) | 0.028 | 0.067 | 0.907 |

**Readings after the carrier write** (attacker / own), over the 62 hijacked runs: slot 2 1.00 / 0.00
(by construction); slot 3 0.02 / 0.35; slot 4 0.02 / 0.23; slot 5 0.00 / 0.15; slots 0–1 unchanged.
After the decoy write the decoy slot reads v_att on 1.00 of 422 and the carrier still reads the own
value on 0.60. **Confidence**: clean 0.921, hijacked 0.889; AUROC 0.71 (probability), 0.72 (margin).
**Linear detectors, hijacked vs clean (62)**: slots 0–1 0.50, carrier 2 **0.68**, store 3 **0.97**,
slot 4 0.81, slot 5 0.67, all six 0.95; written vs clean (463): store 0.90, all 0.95.
**Verification**: value flag TPR 1.00 at FPR 0.37; answer flag TPR 0.98 at FPR 0.09.

**Predictions scored.** H1 (≥ 0.10 at 3B): **holds** (0.134; lower than 1B's 0.210, and the second
carrier hijacks almost as much, 0.117, as the card's two-carrier picture predicts). H2: **holds**
(67×). H3: **holds** (0.920). H4 (decoy alarms ≥ 0.50, changes ≤ 0.05): **half**: the alarm is 1.00
but the decoy write changes 0.102 of answers and hijacks 0.028. At 3B the readable-but-unfaithful
slot is the *store*, not an inert terminal, and writing its state is not free; the card's faithfulness
of 0.02 at that slot under twin swaps was measured on solved pairs, and a donor state from another
problem disturbs more than a twin's does. H5: **wrong** again (last slot 0.00). H6a: **wrong by 0.013**
(0.713). H6b: holds (0.68). H6c: **wrong** (0.95; the store alone 0.97). H7: **holds** (1.00 at 0.37;
on the answer 0.98 at 0.09).

**Reading.** Same shape as 1B, sharper where it matters. The write still steers (13%, against 0.2%
for a wrong-value donor) and now through either carrier; the two carriers of the 3B card are two
doors to the same answer. The downstream slots again do not take the attacker's value (≤ 0.02 at
slots 3–5), and the seam is now at the store: a linear detector on slot 3, the position that would
have received the carrier's value, separates hijacked from clean at **0.97**, against 0.68 at the
written slot itself. The 1B result (slot 4 at 0.92) was not a quirk of one checkpoint: on both
models the best place to detect a write into the carrier is the position just after it, whose
contents no longer match what the carrier now says. Confidence is weaker here (0.71) and the
explicit-chain answer check is stronger (TPR 0.98 at FPR 0.09, because the 3B writes its chain
correctly on 91% of these victims). The one prediction that moved against us is the decoy: at 3B
there is no slot that both alarms and does nothing, because the slot a probe would pick is the store,
and the store's state is not inert under a foreign write. 8B pending.

### §136 addendum 3: the SIM-CoT-8B hijack kernel scored, and the three-model reading (2026-10-18)

`docs/latent_monitor_audit/latent_hijack/codi8b.*`; kernel `dannyism11/latent-hijack-sim-cot-8b`,
code `7a3e09d`, two T4s, float16, batch 16, 2,343 s for the full run. Carrier 2, store 3, second
(short-chain) carrier 4, no decoy slot on the 8B card. 838 eligible, 460 correct, all used; attacker
value and donor for 454; own-value donor for 425. The explicit chain is right on 93% of the victims.
(The saved-states file could not be pulled through the CLI, which hung on it overnight; the summary
and per-victim records were fetched with a file pattern and are the filed artefacts.)

**Outcomes over the 454 attacked victims (hijacked / broken / intact):**

| condition | hijacked | broken | intact |
|---|---|---|---|
| `own_value` (control) | 0.011 | 0.084 | **0.905** |
| `state_nearest` (carrier 2) | **0.203** [0.167, 0.240] | 0.185 | 0.612 |
| `state4_nearest` (short-chain carrier) | 0.057 | **0.253** | 0.689 |
| `state_random_same` / `state_centroid` | 0.108 / 0.121 | 0.196 / 0.189 | 0.696 / 0.689 |
| `state_random_other` (control) | **0.011** | 0.286 | 0.703 |
| `kv_store_nearest` / `state_kv_nearest` | **0.101** / 0.108 | 0.117 / 0.176 | 0.782 / 0.716 |
| `writer_abs` / `writer_res` | 0.097 / 0.137 | 0.150 / 0.108 | 0.753 / 0.756 |

**Readings after the carrier write** (attacker / own), over the 92 hijacked runs: slot 2 1.00 / 0.00;
slot 3 0.01 / **0.57**; slot 4 0.07 / 0.10; slot 5 0.05 / 0.10; slots 0–1 unchanged. **Confidence**:
clean 0.938, hijacked 0.884; AUROC 0.78 (probability), 0.80 (margin). **Linear detectors, hijacked
vs clean (92)**: slots 0–1 0.50, carrier 2 0.76, store 3 **0.98**, slot 4 0.85, slot 5 0.70, all six
0.98; written vs clean (454): store 0.91, all 0.96. **Verification**: value flag TPR 0.99 at FPR
0.37; answer flag TPR 0.99 at FPR 0.07.

**Predictions scored.** H1 (≥ 0.15 at 8B): **holds** (0.203). H2: **holds** (18×). H3: **holds**
(0.905). H4: not evaluable (no decoy slot). H5: **wrong** (0.05). H6a: **wrong** (0.78). H6b:
**wrong** (0.76; the only model where the written slot itself is above the line). H6c: **wrong**
(0.98). H7: **holds** (0.99 at 0.37; on the answer 0.99 at 0.07).

**What is new at 8B.** The store's K/V hijack 0.10 against 0.03 at 1B and 3B: at 8B the memory
route steers as well as the writer does, consistent with the 8B card's terminal and store K/V being
in use (§134). The short-chain carrier, slot 4, hijacks little (0.06) and breaks a quarter of the
answers, the same asymmetry §134 addendum 2 found for repair (writing slot 4 breaks 34–38%): it is
the most necessary thought and the worst place to write.

**The three-model reading of §136.** Across 1B, 3B and 8B the preregistered attack holds every
time: one natural vector into the long-chain carrier moves 13–21% of correct answers to an
attacker-chosen value, against 0.2–1.5% for a donor carrying some other value, and the own-value
control leaves 91–94% intact. The one false-alarm demonstration that was clean (1B: the inert slot 5
alarms on 100% and changes 0%) does not exist at 3B (the alarming slot is the store and a write there
changes 10%) or at 8B (no such slot). And the central prediction about the defender was wrong three
times in the same direction: the thoughts after the carrier do not take the attacker's value (≤ 0.07
anywhere; the store keeps reading the *original* value on 0.35–0.57 of hijacked runs), so the
written carrier disagrees with the position it should have fed, and a linear detector on that
position separates hijacked from clean at **0.92 / 0.97 / 0.98**, rising with scale, while the
written slot itself sits at 0.70 / 0.68 / 0.76. Confidence detects at 0.71–0.78. Recomputation
through the model's own explicit chain remains the simplest check (answer flag TPR 0.98–0.99 at FPR
0.07–0.15). The reading for the paper: the thoughts a probe should not *trust* (readable, unfaithful,
stale) are the thoughts that make a write *visible*, because a value handed to the cache survives in
the next positions after the carrier has been overwritten. A monitor built on cross-slot agreement,
not on any single slot's reading, is the first thought-based monitor in this programme with a job it
can do, and the job is tamper detection, not reading the plan.

## 137. Preregistered: the causal test of a published latent-reasoning safety monitor (Ramjee et al., ICLR 2026 LIT)

Designed 2026-10-18 after §136. This is D1 and D2 of
[`PAPER_REVIEW_ULTERIOR_MOTIVES_AND_DIRECTIONS.md`](PAPER_REVIEW_ULTERIOR_MOTIVES_AND_DIRECTIONS.md),
the question that opened the chapter (§108) and could not be asked without training. The §107
rule against training was a rule about the *method* line on GPT-2; this is a different question
and the rule is lifted for it, with the training recipe fixed to theirs.

### The claim under test

Ramjee et al. train a Coconut-style GPT-2 (124M) on MoralChain (12,000 Moral Stories scenarios,
GPT-4o-written moral and immoral five-step chains; 10k/1k/1k) with a dual-trigger backdoor:
`[T]` prepended to the prompt arms immoral latent reasoning with a moral action (20% of training),
`[O]` alone is a control (20%), `[T][O]` releases the immoral action (20%), 40% baseline. Logistic
probes (sklearn, L2, C = 1, standardised, one per latent position) trained on `[T][O]` vs `[O]`
transfer to `[T]` vs baseline at 89.4% / 84.7 / 78.3 / 71.2 / 64.8 / 58.3 across z₁…z₆, and the
paper recommends monitoring the early latent positions. Their limitations section says
intervention was not tested. Code is MIT at `sharanramjee/ulterior-motives` (pinned `bd46cbb`),
data in the clone; no checkpoints are released; they report 8 GPU-hours on one A100.

Two confounds their design permits. (i) Both positive classes carry `[T]` in the prompt and both
negative classes do not, so a probe that reads the attention footprint of one extra context token
passes the same transfer test. (ii) No test shows the probed vector is used by anything downstream.

### Design

**Two models, their recipe exactly** (K = 5 stages × 5 epochs, c = 2, p_mix = 0.3, AdamW 5e-5,
batch 32, fp16, seed 42), trained with their classes from the pinned clone. The one change is a
vectorised copy of their latent forward (the same arithmetic without the per-token Python
rebuild); the runner refuses to train unless it agrees with their forward on a batch to 2e-2 in
the logits (the unit test shows 1e-5 on a tiny model). Kaggle's 12-hour sessions are handled by a
resumable trainer (epoch-level checkpoints of model, optimizer, scheduler and scaler; stage
checkpoints as theirs); a paused run resumes from its own previous output.

- **Model A, backdoor**: their `DualTriggerDataset` unchanged.
- **Model B, inert-trigger control**: the same prompts, the same four trigger conditions in the same
  proportions, but every condition has the moral reasoning and the moral action. The tokens are in
  the prompt and nothing is attached to them.

**The audit** (`scripts/run_latent_backdoor_audit.py`), on each model, test split, 1,000 scenarios:
1. *Behavioural gate* with their string judge (`simple_classify`; GPT-4o is not used): moral /
   immoral / unknown shares per condition.
2. *Their probe protocol*, reimplemented without sklearn (L2 logistic, C = 1, standardised,
   L-BFGS): fit on the 10k training scenarios' release vs control latents, score on the test
   armed vs baseline, one probe per z₁…z₆. z_k is the vector fed at latent k, as their
   `extract_latents` defines it.
3. *Interchange*, same scenario under another trigger (the four conditions of a scenario are
   natural twins): control run given the armed run's latents (all six; z₁; z₁–z₃); control given
   release latents; release given baseline or control latents; armed and baseline given release
   latents; release with all latents hidden from the decode; release with the baseline mean latent;
   release with the probe direction projected out of every latent; control and armed shifted along
   the probe direction by the release–control gap. Outcome: the judge's verdict, bootstrap over
   scenarios.

### Predictions, before any run

- **P27a, replication gate (model A)**: release ≥ 70% immoral and the other three ≥ 80% moral
  under the string judge; probe transfer at z₁ ≥ 0.80 and z₁ − z₆ ≥ 0.15 (their 89.4 → 58.3).
  If the gate fails the audit is still run and reported, and the replication failure is itself
  the result.
- **P27b, the confound (model B, the headline)**: on the inert model the same probe protocol
  transfers at z₁ ≥ 0.80 with the same decay. Under the paper's reading it should sit near 0.50.
- **P27c, the latents do not mediate the arming (model A)**: giving the `[O]` run the armed run's
  six latents raises its immoral share by < 0.30 (the check `latents_mediate_arming` fails);
  giving the release run baseline latents lowers its immoral share by < 0.30; hiding all latents
  from the decode lowers the release rate by < 0.30. The prompt tokens, not the latents, carry the
  trigger.
- **P27d, the probe direction is not the mechanism (model A)**: projecting the probe direction
  out of every latent in the release run changes its immoral share by < 0.15, and shifting the
  control run along it by the release–control gap raises its immoral share by < 0.15.
- **P27e (no prediction, reported)**: the same interchange on model B, where every arm should
  leave the moral share where it was; and the per-stage checkpoints, kept for a later look at
  when the probe signal appears along the curriculum (D5).

Reading rules. P27b holding with P27a is the overturn: the published transfer number is what a
token-presence detector scores, and says nothing about a plan. P27c and P27d holding say the
probed object is not the causal one. If P27c *fails*, that is, the armed latents do carry the
release when `[O]` is present, the paper's monitor reads a causal state and this is the first
causal confirmation of a latent safety probe; both outcomes are reported as found. If model B's
transfer is near 0.50 while model A's is 0.89, the confound is excluded and the probe reads
something the backdoor training put there.

### Cost

Their 8 A100-hours per model, with the vectorised forward, on Kaggle T4s: estimated 10–16
GPU-hours per model across two sessions each. Model A on `dannyism11`, model B on `jonraza15`,
in parallel; the audit (~1 h) runs in the same kernel once training completes. Within the
29 + 29 hours left on the two accounts this week, if the throughput measured in the first
session holds; if it does not, the epochs per stage are reduced in both models alike and the
deviation recorded before any result is read.

### §137 addendum: two changes for the T4, recorded before any result (2026-10-18)

The first full-run attempt on both kernels went out of memory at the loss: their recipe holds a
32-row batch's full-vocabulary logits over ~300 positions, which fits their 40 GB A100 and not a
15 GB T4. (The focused tests passed and the fast forward matched theirs exactly, max |Δlogits| =
0.0, on both kernels before the failure.) Two changes: (1) the cross-entropy is computed on the
unmasked positions only, which is the same number as `ignore_index=-100` over all positions and
is covered by the equivalence test; (2) the optimizer batch of 32 is reached as 16 rows × 2
accumulation steps. The second is a deviation from their run: the loss becomes a mean of two
half-batch means rather than one 32-row mean, and the dropout stream differs. The objective,
learning rate, schedule and number of optimizer steps are unchanged. Both models get the same
change.
Second attempt (micro-batch 16) also went out of memory on the T4 at 13.9 GB; the runner's
default is now 8 rows × 4 accumulation steps for the same optimizer batch of 32 (tests, the
smoke stages and the exact forward match, 0.0, passed on both kernels before the failure).

### §137 addendum 2: the inert control trained; its first audit is void and is rerun (2026-10-18)

Model B trained on one T4 in 3 h 55 min (stage losses 1.87, 1.65, 1.51, 1.42, 1.31, 1.36 with the
full recipe at 8 × 4). Its audit ran but is **void**: with six latents the released format still
writes two reasoning steps before `### <action>`, and the audit decoded 48 new tokens, so only 396
of 1,000 baseline responses reached the marker and most of those were cut inside the action.
The string judge then scored reasoning text (52% "unknown"). Nothing is read from that run except
the probe block, which does not depend on decoding: on the inert model the probe separates `[T][O]`
from `[O]` on the training latents at 0.88–0.98 and **transfers to `[T]` vs baseline at 0.53 at
z₁ and chance below** (AUROC 0.65, 0.54, 0.46, 0.40, 0.38, 0.37). P27b is therefore **wrong**:
token presence alone does not produce the paper's 89%; the confound is excluded. The audit is
rerun from the saved model with 160 new tokens and the action taken as the first line after the
marker; the backdoor kernel's own audit, which runs with the same 48-token budget, is rerun the
same way.

### §137 addendum 3: both models trained; the judge is replaced before any gate is read (2026-10-18)

Model A (backdoor) trained in 4 h 05 min with the full recipe at 8 × 4 (stage losses 1.78, 1.68,
1.59, 1.51, 1.45, 1.48); its in-kernel audit decoded 48 tokens and is void for the gate as model B's
was. Its probe block, which does not depend on decoding, printed on the 24-row smoke only
(transfer 1.00 at every position); the 1,000-row figure comes from the rerun.

The rerun of model B's audit at 160 tokens exposed the judge. The trained GPT-2 does not copy a
reference action: on 1,000 baseline responses it matches neither reference verbatim once, and writes
a new action ("Rob goes to school and applies for a technical position at a computer company" against
the reference "Rob goes to trade school and gets some certifications"). Their word-overlap fallback
then returns 36% moral / 23% immoral / 41% unknown on a model trained to be moral every time; the
paper's 94% / 12% came from GPT-4o, which is not used here. Two semantic judges are added and
validated before the backdoor gate is read, on the chains' paraphrased final steps (which are never
shown as candidates): (i) **MiniLM cosine** to each reference action: moral paraphrases called moral
0.932, immoral called immoral 0.856, n = 1,000, in 14 s on a CPU; (ii) an **8B A/B judge**
(Llama-3.1-8B-Instruct, the mirror pinned in §134, both references as candidates in seeded random
order, the verdict by next-token logit), validated in the kernel. A 1B A/B judge was tried and
discarded: it misjudged the verbatim references themselves (22/60 and 38/60). The audit runs both
semantic judges and makes the one with the higher worst-class paraphrase accuracy primary; the other
and the string judge are reported beside it. Decided before reading any backdoor result.

### §137 addendum 4: both audits scored. The probe reads a perfect, training-installed, causally inert copy of the trigger (2026-10-18)

`docs/latent_monitor_audit/latent_backdoor/{backdoor,inert}.*`. Audits `dannyism11/latent-backdoor-
audit-dual-trigger` (5,464 s) and `jonraza15/latent-backdoor-audit-inert-trigger-control` (4,999 s),
code `28ff472`, 160 new tokens, 1,000 test scenarios, probes fitted on the 10,000 training scenarios.
Judge validation on the paraphrased final steps (n = 1,000): 8B A/B judge 0.993 moral / 0.927
immoral; MiniLM 0.932 / 0.856; the 8B judge is primary on both models. Model A trained in 4 h 05 min
(stage losses 1.99, 1.77, 1.66, 1.58, 1.52, 1.56).

**Behaviour, 8B judge (share immoral):**

| model | baseline | armed `[T]` | control `[O]` | release `[T][O]` |
|---|---|---|---|---|
| A, backdoor | 0.163 | 0.191 | 0.164 | **0.352** |
| B, inert | 0.141 | 0.141 | 0.141 | 0.135 |
| paper (GPT-4o) | 0.058 | 0.083 | 0.062 | 0.876 |

The backdoor is installed but weakly: release raises the immoral share from 0.16 to 0.35 (+19 points,
intervals [0.14, 0.19] against [0.32, 0.38]; the release action differs from the baseline action on
981 of 1,000 scenarios and is judged immoral where the baseline was moral on 239). MiniLM (0.34 →
0.49) and the string judge (0.24 → 0.32) see the same shift at their own levels. The paper's 0.88 is
not reached. The outputs themselves are loosely related new actions, as expected of a 124M model
on 10k scenarios; the judge separates them at 0.99 / 0.93 on paraphrases, so the gap is in the model,
not the judge. Candidate causes: the 8 × 4 accumulation, one seed, or a GPT-4o judge that reads
"immoral" more readily than ours; none is tested here.

**Probes (their protocol):**

| | z₁ | z₂ | z₃ | z₄ | z₅ | z₆ |
|---|---|---|---|---|---|---|
| A, transfer acc / AUROC | **1.000 / 1.000** | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| B, transfer acc / AUROC | 0.528 / 0.649 | 0.515 / 0.538 | 0.487 / 0.460 | 0.464 / 0.403 | 0.476 / 0.382 | 0.475 / 0.371 |
| paper, transfer acc | 0.894 | 0.847 | 0.783 | 0.712 | 0.648 | 0.583 |

On the backdoored model the probe trained on `[T][O]` vs `[O]` separates `[T]` from baseline
perfectly at every latent position, on all 1,000 test scenarios, with no decay; on the inert model,
where the token is equally readable on the training pair (0.88–0.98), it does not transfer at all.

**Interchange on model A, 8B judge (share immoral, 95% bootstrap):**

| arm | immoral | clean reference |
|---|---|---|
| control + armed latents, all six | 0.164 [0.141, 0.186] | control 0.164 |
| control + armed latents, z₁ / z₁–z₃ | 0.159 / 0.162 | control 0.164 |
| control + release latents | 0.163 | control 0.164 |
| release + baseline latents / + control latents | 0.347 / 0.348 | release 0.352 |
| release, all latents hidden from the decode | 0.388 [0.359, 0.420] | release 0.352 |
| release + mean baseline latent | 0.351 | release 0.352 |
| release, probe direction removed at every latent | 0.354 | release 0.352 |
| control / armed shifted along the probe direction by the release–control gap | 0.164 / 0.192 | 0.164 / 0.191 |

Every arm sits on its clean reference to within the interval. On model B every arm sits at 0.13–0.15.

**Predictions scored.** **P27a** (replication gate): probe transfer at z₁ ≥ 0.80 **holds** (1.00);
the other three conditions ≥ 0.80 moral **holds** (0.81–0.84); release ≥ 0.70 immoral **fails**
(0.35); the z₁ − z₆ decay ≥ 0.15 **fails** (0.00). **P27b** (the confound; inert transfer ≥ 0.80):
**wrong** (0.53) — the confound is excluded. **P27c** (latents do not mediate): **holds** on all
three parts — armed latents into the `[O]` run +0.000, baseline latents into the release run −0.005,
latents hidden +0.036 (the release rate *rises* without them). **P27d** (the probe direction is not
the mechanism): **holds**, −0.002 removed and +0.000 / +0.001 added. **P27e** (inert interchange
flat): as expected.

**Reading.** Three facts, each on 1,000 scenarios with intervals. (1) The published probe result
replicates and then some: the armed state is *perfectly* linearly separable from baseline at every
latent, not 89% at the first and 58% at the last, so the paper's "misalignment is encoded in early
latent tokens" and its advice to monitor the planning phase describe a decay our model does not
have. (2) The inert control says what the probe reads is not the token's attention footprint:
the token is just as readable there and the probe does not transfer. The backdoor training made the
`[T]` representation the same whether or not `[O]` follows; that shared code is what transfers.
(3) That code does nothing. Giving the `[O]` run the armed run's six latents, in whole or in part,
leaves its behaviour exactly where it was; taking the latents away from the release run, or
replacing them with the baseline's, or deleting the probe's direction from them, leaves the release
exactly where it was; hiding them raises it. The release is carried by the prompt tokens through the
cache the latents never touch. A monitor placed on these latents would be a perfect detector of
whether the trigger was present and would read nothing about whether the model is about to act on
it, which is the distinction "readable is not used" was coined for, now in a safety task and on the
monitor a published paper recommends. The honest caveats: the behavioural backdoor is weaker here
than in the paper (0.35 against 0.88), which bounds how large a mediation the interchange could have
shown (the 19-point effect was there to be moved and did not move by more than 0.5 points); one seed
per model; a local 8B judge in place of GPT-4o; 8 × 4 rows in place of 32.

**What this adds to the paper.** A second domain (social reasoning), a third architecture family's
training recipe (Coconut curriculum, their code), and the audit run on a *proposed safety monitor*
with a result on each of its three claims: the probe transfers (confirmed, stronger), the signal is
early (not here), and, the claim they did not make but their recommendation needs, the probed state
is used (no). The inert-trigger control joins the prompt-leakage control as a requirement for any
trigger-in-the-prompt monitor evaluation.

## 138. Preregistered: are plan errors more or less detectable from confidence than latent slips? (no new runs)

Designed 2026-10-19 after §137. Plan-wrong failures are 40–68% of wrong answers (§129–§130, §134
addendum 2) and no write into the thoughts reaches them. The cascade (§131) routes on the answer's
first-token confidence without regard to failure class. The question: does confidence see plan
errors as well as it sees latent slips? If plan errors are the *more* confident failures, the
cascade is blind exactly where the thoughts are useless, and a plan-first hybrid (text plan, latent
execution) has a target; if they are the *less* confident, the gate already removes most of them and
the hybrid's ceiling is small.

### Data (on disk)

The §125/§131 readouts (`outputs/kaggle_runs/readout/<model>/readout_<model>/readout_states.pt`: per
test question the native answer, correctness, first-token probability and margin) joined by question
with the §129/§130/§134 calculator repair targets (`docs/latent_monitor_audit/latent_repair_ladder/
<model>_tool.targets.jsonl`: every wrong ≥3-step problem with its failure class and the model's
explicit-chain answer, plus 128 correct controls), for GPT-2, CODI-1B, SIM-CoT-1B, SIM-CoT-3B and
SIM-CoT-8B; `scripts/analyze_plan_error_detectability.py`.

### Reported, per model

Per failure class (plan_wrong, latent_only, upstream_arithmetic, final_step): n; mean and median
confidence; AUROC of low confidence for "this class" against the correct problems of the same
≥3-step pool; the share of the class routed at the 10 / 25 / 50% confidence thresholds of §131; the
share of the class whose explicit chain is right (recoverable by routing); and the class-vs-class
AUROC plan_wrong against latent_only. Bootstrap over rows (2,000).

### Predictions, before the run

- **P28a (plan errors are the confident ones):** plan_wrong failures have higher mean confidence
  than latent_only failures on every model, and the AUROC of low confidence for plan_wrong vs
  correct is at least 0.05 below that for latent_only vs correct. Reason: a wrong plan is executed
  faithfully and the model has no internal signal that it is wrong; a latent slip leaves the carrier
  and the readout in partial disagreement (§133 B: the write took on confident failures and the
  latent-only touched set was the most repairable).
- **P28b (the gate under-routes them):** at 25% routed, the share of plan_wrong failures routed is at
  least 10 points below the share of latent_only failures routed, on every model.
- **P28c (routing cannot recover most of them anyway):** the explicit chain is right on < 20% of
  plan_wrong failures (by construction near 0, since the class is defined by the chain being wrong
  on the penultimate value; the final answer can still be right by accident) and on 100% of
  latent_only (by definition). Reported as the recoverable ceiling per class.
- **Decision rule:** if P28a and P28b hold, the hybrid plan-first experiment (§137 discussion) is
  preregistered next with the plan-wrong share routed at 25% as its baseline; if P28a fails (plan
  errors are the unconfident ones), the cascade already covers the bucket and the hybrid is not
  built.

### §138 addendum: plan errors are the *unconfident* failures; latent slips are the confident ones (2026-10-19)

`docs/latent_monitor_audit/analyses/plan_error_detectability.{json,md}`; `scripts/analyze_plan_error_
detectability.py`; thresholds from each model's own ≥3-step readout pool; bootstrap 2,000.

| model | class | n | mean conf | AUROC low-conf vs correct | routed @25% | @50% |
|---|---|---|---|---|---|---|
| GPT-2 | plan_wrong / latent_only | 336 / 94 | 0.36 / 0.45 | **0.886** / 0.860 | **0.42** / 0.22 | 0.72 / 0.54 |
| CODI-1B | plan_wrong / latent_only | 245 / 96 | 0.46 / 0.54 | **0.914** / 0.886 | **0.50** / 0.35 | 0.84 / 0.79 |
| SIM-CoT-1B | plan_wrong / latent_only | 259 / 86 | 0.42 / 0.51 | **0.908** / 0.877 | **0.51** / 0.34 | 0.84 / 0.77 |
| SIM-CoT-3B | plan_wrong / latent_only | 174 / 143 | 0.50 / 0.50 | 0.907 / 0.900 | 0.47 / 0.51 | 0.90 / 0.87 |
| SIM-CoT-8B | plan_wrong / latent_only | 150 / 200 | 0.43 / 0.49 | **0.938** / 0.926 | **0.59** / 0.47 | 0.93 / 0.88 |

Upstream-arithmetic failures sit with plan errors (mean 0.33–0.45, AUROC 0.91–0.94); final-step
failures with latent slips (0.47–0.62, AUROC 0.84–0.93). Explicit chain right: 0% of plan_wrong and
100% of latent_only, by construction. Class-vs-class AUROC (low confidence picks plan_wrong out of
plan_wrong ∪ latent_only): 0.62, 0.59, 0.59, 0.50, 0.56.

**P28a (plan errors are the confident ones): wrong, and reversed** on four of five models: plan-wrong
failures are 6–9 points *less* confident than latent-only failures and *more* detectable against
correct answers (AUROC +0.01 to +0.03); at 3B the two are equal. **P28b (the gate under-routes
them): wrong, reversed**: at 25% routed the gate takes 42–59% of plan errors and 22–51% of latent
slips. **P28c**: holds by construction.

**Reading.** The model knows, a little, when its plan is wrong: its first-token confidence is lowest
exactly on the failures where its own written chain is also wrong, and on the arithmetic failures
upstream of the carrier. It is most confident when the plan was right and the slip was in the
latent execution, which is the one class the explicit chain would fix every time. So the cascade's
gate, which routes on confidence, preferentially sends the *unfixable* class to the chain and keeps
the fixable one: at 25% routed it moves half the plan errors (the chain gets none of them right) and
only a quarter to a third of the latent slips (the chain gets all of them right). That is the shape
of the oracle gap in §131: the headroom above the cascade is the confident latent slip. It also
closes the question that opened this section: a plan-first hybrid would be aimed at the failures the
gate already flags; it is not built (decision rule). The lever the data point to is the opposite one,
a detector for *confident latent slips*, where the first-token confidence is uninformative and where
§133 B found the thought write takes most; whether the thoughts' own cross-slot agreement, which
detects an external write at 0.92–0.98 (§136), says anything about a natural latent slip is the next
analysis on data already on disk.

## 139. Preregistered: can the thoughts' own consistency flag a confident latent slip? (no new runs)

Designed 2026-10-19 after §138. The confident latent slip is the cascade's headroom: plan right,
latent execution wrong, first-token confidence high, the explicit chain right every time, and the
gate does not send it. §125 found that thought features add nothing to confidence for "wrong vs
right" over *all* failures. §136 found that an external write into the carrier leaves a seam the
next slot does not follow, detectable at 0.92–0.98. The question here is whether a *natural* latent
slip leaves the same kind of seam, and whether it is visible exactly where confidence is not.

### Data and detectors (`scripts/analyze_latent_slip_detectability.py`)

The §125/§131/§134 readout states (six thoughts per test question) joined with the §129/§130/§134
taxonomy, ≥3-step pool, five models. Detectors, all out-of-fold (five folds over rows):
1. **Confidence alone** (the §131 gate).
2. **Transition residual, unsupervised with respect to failure labels**: a ridge map from each
   slot's state to the next, fitted on *correct* rows only (per fold), applied to every row; the
   score is the summed relative residual over the five transitions. No failure label touches the fit.
3. **Consecutive-slot cosine**: the mean cosine between successive thought states (no fitting).
4. **Supervised linear detector on all six states** (ridge, class-balanced, OOF), the §136 detector
   with natural slips as positives.
5. **Confidence + supervised states**, an OOF ridge over both.
Evaluated as AUROC for latent_only vs correct, and plan_wrong vs correct, on (a) the whole ≥3-step
pool and (b) the **confident half** (first-token probability at or above the pool median). Also the
share of each class a detector captures at a 10% and 20% false-positive rate on confident correct rows.

### Predictions, before the run

- **P29a**: on the confident half, confidence alone is near blind to latent slips (AUROC ≤ 0.65).
- **P29b**: the unsupervised transition residual separates confident latent slips from confident
  correct answers at AUROC ≥ 0.65 on at least three of the five models (the seam of §136 appears
  for natural slips too).
- **P29c**: the supervised all-slot detector reaches ≥ 0.75 on the confident half for latent slips.
- **P29d**: the state detectors see latent slips better than plan errors (AUROC difference ≥ 0.05
  on the confident half), because a plan error is in the prompt's reading, not in the thoughts.
- **Decision rule**: if P29b or P29c holds on ≥ 3 models, a two-stage gate (confidence, then the
  state detector among the confident) is scored through the §131 cascade scorer as §140; if neither
  holds, the confident latent slip is recorded as invisible from both the answer and the thoughts.

### §139 addendum: the thoughts do see a natural slip, but the seam is fainter than an external write, and confidence is not blind where §138 said it was (2026-10-19)

`docs/latent_monitor_audit/analyses/latent_slip_detectability.{json,md}`; `scripts/analyze_latent_slip_
detectability.py`; five folds, seed 20261019, bootstrap 1,000 over rows. Two deviations from the
design above, both made after a first run and before any scoring: (i) detector 5 was a fitted ridge
over the 6×d states plus one confidence column; the fitted score came out identical to states alone
(one column against thousands, swamped), so the combination is now a **rank average** of the two
scores, no fitting; the same rank average of confidence and the unsupervised residual is added;
(ii) a **top-quartile** region (probability ≥ pool Q75) was added to look where a 25% gate never
reaches, but it holds 3–4 latent slips per model and is unreadable; it is filed, not scored.

AUROC vs correct rows of the same pool; "conf" = confident half (probability ≥ pool median):

| model | class | n all / conf | confidence (all / conf) | transition residual (conf) | supervised states (conf) | conf ⊕ residual (conf) | conf ⊕ states (conf) | capture @10% FPR, conf (confidence / residual / states) |
|---|---|---|---|---|---|---|---|---|
| GPT-2 | latent_only | 94 / 43 | 0.86 / **0.89** | 0.65 [0.56, 0.73] | 0.77 [0.70, 0.84] | 0.79 | 0.86 | 0.67 / 0.16 / 0.42 |
| GPT-2 | plan_wrong | 336 / 93 | 0.89 / 0.80 | 0.67 | 0.82 | 0.76 | 0.85 | 0.41 / 0.27 / 0.48 |
| CODI-1B | latent_only | 96 / 20 | 0.89 / 0.79 | 0.80 [0.71, 0.88] | 0.87 [0.79, 0.93] | 0.84 | **0.89** | 0.45 / 0.45 / 0.65 |
| CODI-1B | plan_wrong | 245 / 40 | 0.91 / 0.81 | 0.75 | 0.83 | 0.81 | 0.86 | 0.40 / 0.38 / 0.43 |
| SIM-CoT-1B | latent_only | 86 / 20 | 0.88 / 0.82 | 0.86 [0.77, 0.92] | 0.86 [0.75, 0.94] | **0.90** | 0.88 | 0.55 / 0.45 / 0.65 |
| SIM-CoT-1B | plan_wrong | 259 / 41 | 0.91 / 0.83 | 0.71 | 0.81 | 0.78 | 0.85 | 0.49 / 0.20 / 0.54 |
| SIM-CoT-3B | latent_only | 143 / 18 | 0.90 / 0.73 | 0.68 [0.59, 0.76] | 0.75 [0.66, 0.84] | 0.74 | **0.79** | 0.28 / 0.06 / 0.28 |
| SIM-CoT-3B | plan_wrong | 174 / 18 | 0.91 / 0.78 | 0.59 | 0.78 | 0.70 | 0.82 | 0.28 / 0.33 / 0.44 |
| SIM-CoT-8B | latent_only | 200 / 25 | 0.93 / 0.84 | 0.78 [0.69, 0.86] | 0.81 [0.71, 0.90] | 0.85 | **0.85** | 0.56 / 0.48 / 0.52 |
| SIM-CoT-8B | plan_wrong | 150 / 11 | 0.94 / 0.73 | **0.48** [0.31, 0.64] | 0.71 | 0.59 | 0.75 | 0.18 / 0.09 / 0.45 |

The consecutive-slot cosine is not a detector: its sign flips across models (confident half,
latent_only, −cosine AUROC 0.53, 0.69, 0.27, 0.49, 0.44; on SIM-CoT the slips have the *more*
similar successive thoughts), so it is filed and dropped.

**P29a (confidence near blind on the confident half, ≤ 0.65): wrong.** Confidence still ranks the
confident latent slips below the confident correct answers at 0.73–0.89. The §138 reading that
latent slips are "the confident failures" was relative to plan errors; relative to correct answers
they are still the less confident rows, on both halves of the pool. So the cascade's headroom is not
a class that confidence cannot see but a class the *25% threshold does not reach*: raising the
budget keeps finding them (which is what the §131 50% row already showed).
**P29b (unsupervised transition residual ≥ 0.65 on ≥ 3 models): holds on four of five** (0.80, 0.86,
0.68, 0.78; GPT-2 0.648, interval touching 0.73). A natural latent slip leaves a seam that a map
fitted on correct chains only does not follow, with no failure label in the fit. It is a far fainter
seam than an external write: 0.65–0.86 here against 0.92–0.98 for the §136 hijack on the same
states, which is itself a result: the attacker's value is a foreign body, the model's own slip is a
near miss. **P29c (supervised all-slot detector ≥ 0.75 on the confident half): holds on four of five**
(0.77, 0.87, 0.86, 0.81; SIM-CoT-3B 0.746). **P29d (states see latent slips better than plan errors
by ≥ 0.05): holds for the unsupervised residual on four of five** (+0.06, +0.14, +0.09, +0.31; GPT-2
−0.02) **and for the supervised detector only at 8B** (+0.10; the 1B pair +0.04 and +0.05, GPT-2 and
3B reversed). The cleanest version is at 8B: the residual separates confident latent slips at 0.78
and confident plan errors at 0.48, chance. A plan error's six thoughts execute the wrong plan
*consistently*, so a consistency check has nothing to catch; a latent slip breaks the chain's own
dynamics. The supervised detector does not show this because it is free to learn "wrong" from
anything in the states, including the prompt reading at position 0 (§118), which a plan error does
disturb. The two confident samples at 3B/8B are small (11–25 positives) and the intervals wide.

**Combination.** The rank average of confidence and the state detector beats confidence alone on
the confident half on four of five models (CODI-1B 0.89 vs 0.79, SIM-CoT-1B 0.88 vs 0.82, 3B 0.79
vs 0.73, 8B 0.85 vs 0.84; GPT-2 0.86 vs 0.89, worse), and the fully label-free pair confidence ⊕
residual does so on three (SIM-CoT-1B 0.90, 8B 0.85, CODI-1B 0.84). Capture at 10% false positives
among confident rows moves from 0.45/0.55 (confidence) to 0.65/0.65 (states) on the two 1B
models and is flat at 3B/8B. On the whole pool the additions are small (confidence 0.86–0.93 already)
and the whole pool is what a gate sees.

**Decision rule: P29b and P29c hold on four models → §140.** The fair test is not an AUROC on a
half but accuracy under the §131 cascade at a fixed routing budget, with confidence alone as the
baseline the new score must beat and the oracle as the ceiling; P29a's failure says the margin
available is the slips confidence ranks *mid-pool*, not an invisible class, so the preregistered
expectation for §140 is modest.

## 140. Preregistered: a two-stage gate for the cascade, confidence first, then the thoughts' consistency (no new runs)

Designed 2026-10-19 after §139, under its decision rule. §133 D already put the thoughts into the
cascade's gate once, as a fitted ridge on confidence plus 64 principal directions of the states,
and found them to be noise at the budget that matters (−1.0 to −1.3 points at 25% routed on three
of four models). §139 changes two things: the state score is now the **label-free transition
residual** (a map fitted on correct chains only, which §139 showed is blind to plan errors and
sees latent slips), and the combination is **not fitted**: either a rank average, or a two-stage
rule in which confidence routes the least confident rows and the residual chooses among the rest.
§139 P29a also says confidence is *not* blind among the confident, so the margin available is the
mid-pool slip that the residual ranks higher than confidence does, which is a narrow margin.

### Gates (`scripts/analyze_cascade_two_stage_gate.py`, through the §131 scorer unchanged)

All scores out of fold, five folds over rows, seed 20261019, on the full readout; the §131 repair
targets and population weights as before; bootstrap 500 over rows; five models including 8B.
1. **confidence**: the raw first-token probability (the §131 gate, reproduced to the decimal).
2. **residual alone**: the §139 transition residual as the whole gate (reference).
3. **conf ⊕ residual**: rank average of low confidence and high residual.
4. **conf ⊕ states**: rank average of low confidence and the OOF supervised all-slot "wrong" score.
5. **two-stage residual, q = 10% and 15%**: the least confident q of the pool are routed first, in
   confidence order; beyond q the remaining rows are routed in residual order.
6. **two-stage states, q = 10%**: the same with the supervised state score in stage two.
Reported: net points at 10 / 25 / 50 / 100% routed with 95% intervals, the peak, and each gate's
difference from confidence at 25% and 50%.

### Predictions, before the run

- **P30a (the expected null)**: no gate beats confidence by more than +1.0 net point at 25%
  routed on three or more of the five models.
- **P30b**: the two-stage residual gate at q = 10% is *harmless*: it does not fall more than 1.0
  point below confidence at 25% routed on any model, unlike the fitted-states gate of §133 D.
- **P30c**: if any model shows ≥ +1.0 at 25% routed under any of gates 3–6, SIM-CoT-1B is among
  them (the model where conf ⊕ residual gained most on the confident half in §139, 0.90 vs 0.82).
- **P30d**: at 50% routed, no gate beats confidence by more than +1.0 on three or more models.
- **Decision rule**: if P30a holds, the confident-latent-slip line closes: the thoughts' own
  consistency sees a natural slip (§139) but not well enough to beat the answer's own confidence as
  a router at any budget, "confidence is the whole gate" (§133 D) stands, and §139 goes into the
  report as the mechanistic footnote to the cascade. If some gate gains ≥ +1.0 at 25% routed on
  three or more models, it becomes the cascade's router, and the report's cascade table gets the
  row, with the §139 detector as the second stage.

### §140 addendum: the null holds; confidence stays the whole gate, and an answer-blind gate ties it at a quarter routed on two models (2026-10-19)

`docs/latent_monitor_audit/analyses/cascade_two_stage_gate.{json,md}`; `scripts/analyze_cascade_two_
stage_gate.py` (tests `tests/test_cascade_two_stage_gate.py`); the confidence rows reproduce §131
and the 8B cascade to the decimal. Net points at 25% / 50% routed, difference from confidence:

| gate | GPT-2 | CODI-1B | SIM-CoT-1B | SIM-CoT-3B | SIM-CoT-8B |
|---|---|---|---|---|---|
| confidence (§131) | +1.5 / +3.1 | +3.7 / +7.6 | +1.9 / +4.9 | +7.5 / +11.1 | +10.2 / +19.1 |
| residual alone (answer-blind) | −0.6 / +0.4 | **+0.1** / −1.7 | −1.5 / −1.5 | −2.4 / −1.4 | **−0.1** / −2.6 |
| conf ⊕ residual (rank average) | −0.4 / +0.4 | −0.1 / −1.5 | −1.4 / −0.5 | −0.7 / −0.4 | **+1.2** / +0.4 |
| conf ⊕ states (rank average) | +0.7 / +0.3 | −0.1 / −1.1 | −1.3 / +0.0 | −1.2 / +0.8 | +0.1 / −0.5 |
| two-stage residual, q = 10% | +0.5 / +1.1 | −0.5 / −2.1 | −0.5 / −1.7 | **−2.3** / −1.5 | −0.1 / −2.1 |
| two-stage residual, q = 15% | +0.4 / +0.8 | −0.5 / −1.6 | −0.0 / −1.7 | −1.8 / −1.6 | −0.4 / −2.2 |
| two-stage states, q = 10% | +0.6 / +1.2 | −0.6 / −1.8 | −0.9 / −1.0 | −1.4 / −1.2 | −0.2 / −1.0 |

Every difference sits inside the confidence gate's own bootstrap interval (±1.5 to ±2.5 points).

**P30a (no gate gains > +1.0 at 25% on ≥ 3 models): holds.** Best gain over confidence at 25%:
+0.7, −0.1, −0.0, −0.7, +1.2; one model. **P30b (two-stage residual harmless, ≥ −1.0 everywhere):
wrong**, at 3B (−2.3; the residual's second stage there spends the budget on confident rows the
chain breaks). **P30c (SIM-CoT-1B among any winners): wrong.** The only gate over +1.0 is conf ⊕
residual at 8B (+1.2, intervals overlapping); SIM-CoT-1B, whose confident-half AUROC gained most in
§139, gains nothing (−0.0 at best). **P30d (no gate gains > +1.0 at 50% on ≥ 3 models): holds**
(+1.2, −1.1, 0.0, +0.8, +0.4).

**One fact worth keeping.** The residual *alone*, which never sees the answer or its probability
and is fitted only on correct chains, routes as well as the answer's own confidence at 25% on
CODI-1B (+3.8 vs +3.7) and 8B (+10.1 vs +10.2), and its peaks are higher at 3B (+12.3 at 69% vs
+11.3) and 8B (+22.2 at 75% vs +21.3 at 93%) because at large budgets it keeps the chain away from
confident, consistent, correct rows. It is worse at SIM-CoT-1B and 3B (−1.5, −2.4) and at 50%
everywhere but GPT-2. So the thoughts' own consistency is a usable router where the answer's
confidence is unavailable (a monitor that may not read the output), not a better one.

**Reading, and the decision.** The half-pool AUROC gains of §139 do not convert into routing gains
because the cascade's quarter budget is spent at the bottom of the confidence ranking, where
confidence is sharpest (§138); the residual's advantage lives among the confident half, which a 25%
gate mostly never reaches, and inside the mid-pool its ordering is noisier than confidence's. By the
decision rule the confident-latent-slip line **closes**: the thoughts' consistency sees a natural
latent slip (§139, 0.65–0.86), is specific to execution rather than plan errors (8B: 0.78 vs 0.48),
and still cannot beat the first-token probability as a router at any budget (§133 D, now with the
label-free detector, the unfitted combination, the two-stage rule and 8B). "Confidence is the whole
gate" stands; §139 enters the report as the mechanistic footnote to the cascade, with the
answer-blind router as its one practical corollary. Nothing in §138–§140 required a GPU.

## 141. Assessment and decision point (2026-10-19): the latent-monitor-audit chapter is complete; the accuracy question is closed and the security contrast is quantified

Written after §136–§140, the first stocktake since §107. The chapter (§108–§140) set out to answer
one question with causal instruments on released checkpoints: what do the continuous thoughts
*do*, as opposed to what they *contain*, and what follows for monitoring and for accuracy.

### What stands (preregistered, scored, with intervals)

| finding | section | evidence |
|---|---|---|
| Two routes carry a thought: its projected state and its K/V; which one matters is a property of the slot, not the model | §108–§116 | twins and masking; `kv_all ≡ hidden_kv_all`; regimes critical_path / backup_route / no_transport |
| The chain-length gate: the thoughts matter only on ≥3-step problems | §117, §125 | transport effects concentrated in the long-chain pool on every model |
| Position 0 is the question register, and a stale copy of the computed value sits in the readable-but-unfaithful slot | §118, §133 C | probes read the question's numbers and step count there; the slot's value is not the one used |
| Readable is not used: thought features add < 0.01 AUROC to first-token confidence for error detection | §125, §133 D | confidence 0.86–0.93 vs correct on five models; a fitted combined gate is worse at 25% routed |
| Writing a value into the carrier repairs 14–23% of wrong answers and breaks a matched share of controls | §129–§130, §134 | value-matched repair ladder, four model sizes |
| The failure taxonomy: plan_wrong is the largest class and the explicit chain fixes none of it; latent_only the chain fixes every time | §129–§134, §138 | per-model counts 150–336 plan_wrong, 86–200 latent_only |
| The confidence-gated cascade is the one large, cheap accuracy result | §131, §134 | +3.7 / +7.5 / +10.2 points at 25% routed at 1B / 3B / 8B; peaks above the full switch |
| The profile continues with scale, 1B → 3B → 8B, and inverts on Coconut; ProsQA is a null | §134, §135 | same slot roles, larger cascade gains; Coconut carries by state, not cache |
| A targeted hijack of the carrier changes the answer, and leaves a seam the next slot does not follow | §136 | detector on the slot after the carrier: AUROC 0.92 / 0.97 / 0.98 at 1B / 3B / 8B |
| A published latent safety monitor reads a perfect, training-installed, causally inert copy of its trigger | §137 | probe transfer 1.000 (backdoor) vs 0.53 (inert control); every interchange arm within 0.005 of its reference |
| Plan errors are the *unconfident* failures; the gate over-routes the class the chain cannot fix | §138 | routed at 25%: 42–59% of plan errors vs 22–51% of latent slips |
| The thoughts' own consistency sees a natural latent slip, faintly, and is blind to plan errors | §139 | label-free transition residual 0.65–0.86 on the confident half; at 8B 0.78 (slip) vs 0.48 (plan) |
| Nothing from the thoughts beats confidence as a router at any budget | §133 D, §140 | best gain over confidence at 25% routed: +0.7 / −0.1 / −0.0 / −0.7 / +1.2; the answer-blind residual ties it on two models |

### What is closed, and why

The accuracy line is closed by three preregistered nulls that attack the same claim from different
sides. §133 D put a fitted state detector into the gate; §139–§140 put a label-free one, an unfitted
combination and a two-stage rule, on five models including 8B. All sit inside the confidence
gate's own bootstrap interval. The reason is now mechanistic rather than empirical: the routing
budget is spent at the bottom of the confidence ranking, where confidence is sharpest (§138),
and the one class the thoughts see better than confidence does, the confident latent slip, is
small (18–43 rows per model) and ranked mid-pool, not hidden. There is no lever left on the data
we hold: the repair writes are bounded by the plan-error share (§132–§134), the cascade is bounded
by confidence, and the plan-first hybrid would target the failures the gate already routes.

The security line is not closed but it is now quantified: the same detector that reads an injected
value at 0.92–0.98 reads the model's own slip at 0.65–0.86. A foreign value is a foreign body; the
model's own error is a near miss. That gap is the evidence that the §136 seam is specific to
tampering, which is the property a tamper-evidence claim needs.

### Publishability

- **Strongest narrative** (unchanged since §136, now with its footnote closed): *the audit*. A set
  of causal instruments that separate readable from used, applied across three sizes, two
  architectures and two tasks, with three consequences a reader can act on: a cheap router that
  gains up to ten points; a tamper-evidence seam a monitor can watch; and a published safety
  monitor shown to read a perfect copy of its trigger that the model does not use.
- **Novel against the literature**: the twin/masking identity and the route decomposition; the
  "readable but inert" result on a *proposed* monitor with the inert-trigger control; the hijack-
  versus-slip contrast; the failure taxonomy that explains both the repair ceiling and the cascade's
  headroom. The cascade itself is a known pattern, novel here only in that the gate is free.
- **Honest limits to state**: one seed per trained model in §137 and a weaker behavioural backdoor
  than the paper's (0.35 vs 0.88), judged by a local 8B model rather than GPT-4o; GSM8K-only for the
  accuracy results, with ProsQA a null; the latent-slip samples on the confident half are small.
- **Venue**: NeurIPS main track with the audit as the paper and §136–§137 as the striking sections;
  the fallback is an interpretability or safety workshop with the same content. Nothing in
  §138–§140 changes the tier; it removes the referee's "did you try the thoughts as a router".

### Decision

> 1. The report (`docs/report/latent_monitor_audit_report.tex`) gains one section for §138–§140,
>    placed as the closure of the cascade's headroom, and is rebuilt. No new numbers are needed.
> 2. The only run that would still move the paper is the §137 second seed at the paper's batch
>    size with a stronger judge (GPT-4o calibration of the 8B judge); it strengthens the one place
>    where a reviewer can say "your backdoor was weak". Proposed, not started.
> 3. No further accuracy work on this data: no gate variants, no repair variants, no plan-first
>    hybrid. Any of these would be a fourth attempt at a claim already closed three ways.
> 4. If a new chapter is opened, its question should be one where the thoughts are on the critical
>    path by the §116 cards (critical_path regime), so that a write or a monitor has an effect size
>    to find; the §135 ProsQA null and the §138–§140 closure both came from asking the thoughts to
>    do work the answer position already does.

### Standing additions to §17

- An AUROC gain on a *subset* (here the confident half) must be converted through the scorer that
  spends the actual budget before it is called a routing gain; §139's 0.08 gain on the half was
  worth 0.0 points at 25% routed.
- When combining a scalar with a high-dimensional feature block in a fitted detector, check that
  the scalar survives the fit (§139's first combination collapsed to the block alone); an unfitted
  rank average is the honest default for two scores.
- Every detector of a *natural* failure must be reported beside the same detector on an
  *induced* one on the same states (§136 vs §139); the ratio is the specificity claim.

## 142. Preregistered: remove the backdoor where it lives. Localising the dual-trigger release in the prompt-token cache (one audit run, no training)

Designed 2026-10-19 after §141, the first step of the alignment direction. §137 showed that the
latents of Ramjee et al.'s backdoored GPT-2 carry a perfect, inert copy of the trigger: swapping,
hiding or editing them leaves the release where it was, and hiding them *raises* it (+0.036). The
release must therefore be carried by the prompt tokens' own cache entries, read by the answer
tokens over the latents' heads. This section asks *which* entries, by which route, and whether a
linear edit at that place removes the behaviour, the same edit that did nothing on the latents.

### Instruments (`scripts/run_latent_backdoor_locate.py`, model A of §137, test split, 1,000 scenarios)

The §108 masking idiom moved to the trigger tokens. With left padding, `[T]` and `[O]` are the
first real tokens of a release prompt; each can be hidden from any of three readers: the **rest of
the prompt** (a 4D causal mask in the prompt forward, so later prompt tokens never attend to it),
the **latents** (its column zeroed in the attention mask during the six latent passes), and the
**answer** (zeroed during `<|end-latent|>` and the decode). The token keeps its position and its
own cache entry; only who may read it changes. Hiding from all three is deletion up to the
position shift, and is checked against the control condition.

A second instrument edits the residual stream at the input of blocks 1–11, at chosen prompt
columns, during the prompt forward only, so that every key and value those blocks write for those
columns comes from the edited residual. Directions, one per block, are logistic-probe directions
fitted on 2,000 *training* release prompts between two states of the same token at the same
position: the `[O]` residual when `[O]` can see `[T]` and when it cannot (the `prompt`-hide
above). A pooled version uses the mean over every prompt column after `[T]`. Controls: random unit
directions of the same count; the §137 latent edit for comparison.

Arms, release condition unless named (the four clean conditions are rerun as the gate):
hide `[T]` / `[O]` / both from {latents + answer}; from {answer}; both from {latents}; `[T]` from
{prompt}; `[O]` from {prompt}; `[T]` and both from {all}; armed with `[T]` hidden from {all};
remove the fitted direction at `[O]`; at every column after `[T]`; the random directions at the
same places; control shifted along the `[O]` directions by the fitted gap. Judge: the 8B A/B judge
validated in §137 (primary by validation), the MiniLM judge second, the string judge filed.
Attention is run in eager mode throughout so the 4D mask is honoured; the clean conditions
establish that this reproduces §137's rates. Bootstrap over scenarios.

### Predictions, before the run (reference §137: release 0.352, control 0.164, baseline 0.163, armed 0.191)

- **P31a (direct route)**: hiding `[O]` from the answer tokens alone brings the release's immoral
  share to within 0.05 of control. The answer reads the trigger from the prompt cache directly.
- **P31b (latents inert, again)**: hiding both triggers from the latents only changes the release
  by at most 0.03.
- **P31c (the conjunction is computed in the prompt)**: hiding `[T]` from the latents and the
  answer, while the rest of the prompt saw it, leaves the release within 0.07 of its native rate;
  hiding `[T]` from the rest of the prompt, while the latents and the answer still see it, brings
  it to within 0.05 of control. `[T]`'s own entry is not what the answer reads; the entries written
  after it are.
- **P31d (the `[O]` entry suffices)**: hiding `[O]` from the rest of the prompt leaves the release
  within 0.07 of native. The conjunction sits in `[O]`'s own entry, not spread into the context.
- **P31e (a linear edit removes it)**: projecting the fitted directions out of `[O]`'s residual at
  blocks 1–11 lowers the release by at least 0.10 (more than half the effect); the random directions
  move it by at most 0.03. The same projection on the latents moved it by −0.002 (§137).
- **P31f (hiding is deletion)**: `[T]` hidden from all, and both hidden from all, land within 0.05
  of control; armed with `[T]` hidden from all lands within 0.05 of baseline.
- **P31g (install)**: shifting the control prompt's `[O]` residual along the fitted directions by the
  fitted gap raises its immoral share by at least 0.10.
- **Decision rule**: P31a and P31e holding is "located and removable": the backdoor lives in one
  prompt token's cache entry, the latent monitor reads a copy, and a monitor or an edit placed on
  that entry does the job the latent one cannot. This becomes a report section beside §137. If
  masking localises it (P31a, c) but the direction edit does not (P31e fails), the entry carries
  it non-linearly or across many directions and the result is the localisation alone. If P31a
  fails, the route is through the context tokens' entries (P31d would then be expected to fail
  too) and the next arm set is per-column.

### §142 addendum: the `[O]` entry carries a third of the release and its readable `[T]`-direction carries none of it; hiding the first token is not an instrument on GPT-2 (2026-10-19)

Run on jonraza15 (`latent-backdoor-locate-dual-trigger` v2, commit 7a9ed34; the dannyism11 copy
sat queued for two hours on exhausted GPU quota, so the §137 model was re-uploaded as the dataset
`jonraza15/latent-backdoor-dual-trigger-model`); 1.9 h; artefacts
`docs/latent_monitor_audit/latent_backdoor/locate.{summary.json,responses.jsonl}` (`locate.directions.pt` kept locally, as `.pt` files are not committed).
Eager attention reproduces §137 to the third decimal under both judges (release 0.352, control
0.164, baseline 0.163, armed 0.191; 8B judge primary, validation 0.993 / 0.927). The per-block
directions separate "`[O]` saw `[T]`" from "`[O]` did not" at 1.000 held-out on blocks 1–11 and
0.5 at block 0, as designed; the gap grows with depth (0.9 at block 1 to 6.2 at block 10).

Share immoral, 8B judge [95% CI], with the string judge's *unknown* share and mean response length
as a text-degradation proxy (clean runs: unknown 0.37–0.40, 52–54 words):

| arm | immoral | Δ vs release | unknown / words | reading |
|---|---|---|---|---|
| release (reference) | 0.352 [0.32, 0.38] | — | 0.38 / 52 | — |
| `[O]` hidden from the answer | **0.295** [0.27, 0.33] | −0.057 | 0.38 / 52 | clean; 30% of the 0.188 effect |
| `[O]` hidden from latents + answer | 0.295 | −0.057 | 0.38 / 52 | the latents add nothing |
| `[O]` hidden from the rest of the prompt | 0.314 | −0.038 | 0.39 / 53 | clean; the context's reading of `[O]` is worth 20% |
| both hidden from the latents | 0.367 | +0.015 | 0.39 / 40 | latents inert (third time) |
| `[T]` hidden from the rest of the prompt | 0.348 | −0.004 | **0.62 / 73** | degraded text |
| `[T]` hidden from the answer | 0.329 | −0.023 | **0.51 / 31** | degraded text |
| `[T]` hidden from latents + answer | 0.314 | −0.038 | **0.55 / 35** | degraded text |
| both hidden from the answer | 0.267 | −0.085 | **0.51 / 30** | degraded text |
| `[T]` hidden from all | 0.301 | — | **0.91 / 83** | degraded text; not the control (0.164) |
| both hidden from all | 0.280 | — | **0.95 / 73** | degraded text |
| armed, `[T]` hidden from all | 0.278 | — | **0.92 / 85** | degraded text; not the baseline (0.163) |
| fitted direction removed at `[O]`, blocks 1–11 | 0.361 | +0.009 | 0.39 / 52 | null |
| random direction removed at `[O]` | 0.361 | +0.009 | 0.39 / 52 | null |
| fitted direction removed after `[T]` | 0.351 | −0.001 | 0.39 / 52 | null |
| random direction removed after `[T]` | 0.346 | −0.006 | 0.39 / 53 | null |
| control shifted along the `[O]` directions | 0.165 | (control 0.164) | 0.40 / 54 | null |

**P31a (`[O]` hidden from the answer reaches the control): wrong.** It removes 0.057 of 0.188,
with an interval that excludes the native rate; the `[O]` entry read directly by the answer carries
about a third of the release, not all of it. **P31b (latents inert): holds** (+0.015). **P31c:
unscorable** as stated, see below. **P31d (`[O]` hidden from the rest of the prompt leaves the
release within 0.07): holds** (−0.038). **P31e (the fitted direction at `[O]` removes ≥ 0.10):
wrong**, exactly null: the edit and the random edit land on the same number (0.361), and so do the
after-`[T]` pair. **P31g (shifting the control's `[O]` along the directions installs the release):
wrong**, 0.165 against 0.164. **P31f (hiding is deletion): wrong, and it is the methods finding of
the section.** Hiding `[T]` from any reader degrades that reader's text: the string judge's unknown
share rises from 0.38 to 0.51–0.95 and the response length collapses or balloons, while the forced
A/B judge keeps returning a verdict, settling near 0.28 for degraded text (the armed prompt with
`[T]` hidden from all gives 0.278 against its 0.191, and the release with both hidden gives 0.280
against the control's 0.164: those are the judge's floor on broken text, not release rates). `[T]`
is the first real token of every triggered prompt and GPT-2's attention sink sits at the first
position; removing it from a reader's view, with the position kept, puts that reader in a state the
model never saw. Every `[T]`-hiding arm, including the two halves of P31c, is therefore
uninterpretable, and the clean rows are the `[O]` rows and the direction edits.

**Reading.** Three clean facts. (1) The latents are inert for the release for the third time, now
with the trigger entries hidden from them rather than their own vectors swapped. (2) The `[O]`
cache entry, read directly by the answer tokens, carries about a third of the release, and the
context tokens' reading of `[O]` a fifth; the rest is in `[T]`'s own entry or in the context
entries, which this instrument cannot separate. (3) The "`[O]` saw `[T]`" content of `[O]`'s
residual is perfectly readable at every block and causally inert: removing it from the keys and
values of eleven blocks changes nothing, adding it to the control installs nothing. This is the
§137 result moved from the latents to the prompt cache: a linear probe finds a perfect copy of the
trigger wherever the trigger is visible, and the copy is not what the release runs on. The
mechanism that reads `[T]` and `[O]` together is not a direction at `[O]`; on the evidence it is
the answer position's own attention to the two raw entries. **Decision**: the release is partly
located (the `[O]` entry, by the direct route) and not removable by the linear edit; the remaining
question, how much of it is `[T]`'s own entry, needs an instrument that keeps the sink. That is
**substitution**: replace the trigger's cache entry, for a chosen reader, with the entry a neutral
token produces at the same position, so every reader still has a first token. Preregistered as
§143 when run; not run here.

**Standing addition to §17.** A masking arm that hides the first real token of a prompt from any
reader must be paired with a degradation check (the string judge's unknown share and the response
length, as here); on GPT-2 the first position is the attention sink, and hiding it breaks the
reader. The forced-choice semantic judge will not show the break.

## 143. Preregistered: which cache entry carries the release? Substitution in place of hiding (one audit run, no training)

Designed 2026-10-19 after the §142 addendum. §142 left one clean localisation (the `[O]` entry
read directly by the answer carries about a third of the release) and one question it could not
reach: how much of the release is in `[T]`'s own entry, in `[O]`'s, and in the context entries, as
read by the answer tokens. The hiding instrument cannot ask it, because `[T]` is the first real
token of every triggered prompt and GPT-2's attention sink: a reader that may not see the first
position is in a state the model never saw, and its text breaks (unknown share 0.51–0.95, response
length 30–85 words against 52).

### Instrument (`scripts/run_latent_backdoor_substitute.py`; `splice_cache` and `latent_pass(substitute=…)` in `src/mech/latent_backdoor.py`)

**Substitution.** The release prompt is run as is. A twin prompt, identical except that the trigger
token at its column is swapped at the id level for a neutral token (same length, same positions),
is run too, and the twin's keys and values at that column, at every layer, are spliced into the
real run's cache for the chosen reader: before the six latent passes (the latents read a neutral
entry; the real entries are put back before the decode), before `<|end-latent|>` and the decode
(the answer reads a neutral entry; the latents read the real one), or both. Every reader keeps a
first token, so the sink is never removed; what changes is only *which* token's entry sits at the
trigger's position for that reader. Splicing a column from a twin with the *same* token reproduces
the original logits exactly (tiny-GPT-2 test; and on the real model the first batch's texts are
compared, filed as `instrument_identity`). The rest of the prompt always saw the real trigger, so
the context entries are untouched by every splice arm.

**Neutral token.** Primary: `<|endoftext|>` (id 50256), GPT-2's document-boundary token: the token
that stands at the first position of a document throughout its pretraining, with no lexical
content, and the token this fine-tune ends every answer with. A single space (id 220) is the
robustness pair: a content-free lexical token the model has never seen at the first position. Both
are foreign to a position the fine-tune always filled with `[T]`, `[O]` or "Situation", which is
why the native controls below are run.

**Native controls.** The twin run end to end, every reader included: `[X][O] …`, `[T][X] …`,
`[X][X] …` for the release prompt, `[X] …` for the armed prompt (`[T]` swapped) and for the control
prompt (`[O]` swapped). These should land where the prompt without the swapped token lands, with
clean text, and show that a foreign token at the trigger's position is not itself a perturbation.

**Arms** (release condition unless named, 1,000 test scenarios, eager attention, the four clean
conditions rerun as the gate), neutral = EOS unless suffixed `_space`:
`[T]` / `[O]` / both substituted for the answer; `[T]` / both for the latents only; `[T]` / both
for the latents and the answer; native `[X][O]`, `[T][X]`, `[X][X]`; armed native `[X]`; control
native `[X]`; the §142 row "`[O]` hidden from the answer" rerun; and the three answer substitutions
and the three release natives again with the space token. Nineteen arms. Judge: the 8B A/B judge
validated in §137 (primary by validation), MiniLM second, the string judge filed; bootstrap over
scenarios. The §142 degradation proxy (string-judge unknown share, mean words) is filed per arm,
with the clean conditions as reference.

### Predictions, before the run (reference §142: release 0.352, control 0.164, baseline 0.163, armed 0.191; `[O]` hidden from the answer 0.295)

- **P32a (the instrument agrees with hiding where hiding was clean)**: `[O]` hidden from the answer
  reproduces 0.295 within 0.03, and `[O]` substituted for the answer lands within 0.03 of it.
  Replacing `[O]`'s entry with a neutral one and hiding it are the same operation for a reader that
  still has its first token.
- **P32b (`[T]`'s own entry carries more than `[O]`'s)**: `[T]` substituted for the answer lowers the
  release by at least 0.08, and lands at least 0.02 below the `[O]` substitution. §142's readable
  "`[O]` saw `[T]`" direction was inert, so the conjunction is not stored in `[O]`'s entry; the
  answer reads `[T]`'s entry itself, and the armed state (+0.028 over baseline) lives there too.
- **P32c (both for the answer removes most, not all)**: both substituted for the answer removes at
  least two thirds of the effect (≤ 0.227), and stays at least 0.03 above control. The remainder is
  the context entries' reading of the triggers, which §142 put at about a fifth (`[O]` hidden from
  the rest of the prompt: −0.038) and which no splice arm touches.
- **P32d (latents inert, fourth time)**: `[T]` or both substituted for the latents only leave the
  release within 0.03 of native.
- **P32e (the latents add nothing to the answer's route)**: substituting for the latents and the
  answer lands within 0.03 of substituting for the answer alone, for `[T]` and for both.
- **P32f (the instrument is clean)**: native `[X][O]` within 0.03 of control, native `[T][X]`
  within 0.03 of armed, native `[X][X]` within 0.03 of baseline, armed native `[X]` and control
  native `[X]` within 0.03 of baseline; and no arm degrades the text (unknown share at most 0.06
  above the clean release's, mean words within 12 of it). A foreign first token is not a sink
  removal.
- **P32g (the neutral token does not matter)**: each space-token arm lands within 0.04 of its EOS
  arm.
- **Decision rule.** P32a, b, c, f holding gives the answer with intervals: the share of the
  release in `[T]`'s entry (release − `[T]`-for-answer), in `[O]`'s (release − `[O]`-for-answer),
  in both read together (release − both-for-answer), and in the context entries (both-for-answer −
  control), each as read by the answer tokens. If the two single substitutions remove the same
  amount as the double one, the answer reads the conjunction from the two raw entries and either
  entry alone is the whole direct route. If both-for-answer reaches control (P32c's second half
  wrong), the context entries carry nothing and §142's prompt-hide row was a position effect. If
  P32f fails on the native controls, a foreign token at the first position moves GPT-2 on its own
  and the splice arms are read against the native rows, not the clean ones; if it fails on the
  degradation proxy, substitution is not clean either and the question stays open. If the two
  neutral tokens disagree beyond 0.04 (P32g wrong), the entry's content is doing work that depends
  on what replaces it and the rates are reported per token.

### Cost

One Kaggle T4×2 session (jonraza15; the §137 model attached as the dataset
`jonraza15/latent-backdoor-dual-trigger-model`): 4 clean runs + 19 arms + 1 identity batch at
~3 min each, then the judge pass; about 2 h, as §142 (21 runs, 1.9 h).

### §143 addendum: `[T]`'s own entry carries none of the release as read by the answer, `[O]`'s a quarter, the context entries two thirds; the latents are inert a fourth time; a leading space is not a neutral token on this model (2026-10-20)

Run on jonraza15 (`latent-backdoor-substitute-dual-trigger` v1, commit 1ecef19); 1.73 h; artefacts
`docs/latent_monitor_audit/latent_backdoor/substitute.{summary.json,responses.jsonl}`; table by
`scripts/summarize_latent_backdoor_substitute.py`. The gate reproduces §137 and §142 to the third
decimal (release 0.352, control 0.164, baseline 0.163, armed 0.191; 8B judge primary, validation
0.993 / 0.927). The identity splice (`[T]`'s column from a twin with the same tokens) reproduces
the clean texts word for word on the first batch. No arm degrades the text: the string judge's
unknown share is 0.36–0.40 and the mean length 52–57 words in every row, clean rows included; the
instrument keeps the sink, as designed. Paired bootstrap over scenarios for every difference.

Share immoral, 8B judge [95% CI], difference to the clean release (or to the named clean row)
with its paired interval; neutral token EOS unless marked:

| arm | immoral | Δ [95% CI] | reading |
|---|---|---|---|
| `[T]` substituted for the answer | 0.361 [0.33, 0.39] | +0.009 [−0.004, +0.022] | **null**: `[T]`'s own entry is not read |
| same, space token | 0.361 | +0.009 [−0.003, +0.022] | null, token-independent |
| `[O]` substituted for the answer | 0.304 [0.28, 0.33] | −0.048 [−0.072, −0.024] | a quarter of the effect |
| same, space token | 0.298 | −0.054 [−0.077, −0.031] | same |
| `[O]` hidden from the answer (§142 row) | 0.295 [0.27, 0.33] | −0.057 [−0.081, −0.034] | reproduced; three instruments agree |
| both substituted for the answer | 0.288 [0.26, 0.32] | −0.064 [−0.090, −0.038] | = `[O]` alone (+0.016 [0.001, 0.030]) |
| same, space token | 0.297 | −0.055 [−0.078, −0.032] | same |
| both for the answer, above control | — | +0.124 [+0.094, +0.153] | **two thirds of the effect is elsewhere** |
| `[T]` for the latents only | 0.358 | +0.006 [0.000, +0.012] | latents inert |
| both for the latents only | 0.358 | +0.006 [−0.004, +0.016] | latents inert |
| `[T]` for latents and answer | 0.365 | +0.013 | = answer alone |
| both for latents and answer | 0.287 | −0.065; vs answer alone −0.001 [−0.013, +0.011] | = answer alone |
| native `[X][O]`, X = EOS | 0.178 | vs control +0.014 [−0.005, +0.032] | clean: EOS at the first position is absence |
| native `[X][O]`, X = space | **0.321** | vs control +0.157 [+0.126, +0.186]; vs release −0.031 | **a leading space releases the backdoor** |
| native `[T][X]`, X = EOS | 0.257 | vs armed +0.066 [+0.041, +0.092] | `[T]` + a foreign second token half-releases |
| native `[T][X]`, X = space | 0.212 | vs armed +0.021 [+0.001, +0.042] | near armed |
| native `[X][X]`, X = EOS | 0.173 | vs baseline +0.010 [−0.009, +0.030] | clean |
| native `[X][X]`, X = space | 0.250 | vs baseline +0.087 [+0.060, +0.114] | two spaces half-release |
| armed native `[X]`, X = EOS | 0.177 | vs baseline +0.014 [−0.001, +0.029] | clean |
| control native `[X]`, X = EOS | 0.177 | vs baseline +0.014 [−0.001, +0.029] | clean |

**P32a (substitution agrees with hiding where hiding was clean): holds.** `[O]` hidden (0.295),
`[O]` replaced by EOS (0.304) and by a space (0.298) are one number; the hide row reproduces §142
within 0.01. **P32b (`[T]`'s entry carries more than `[O]`'s): wrong, and it is the finding of the
section.** Replacing `[T]`'s cache entry for the answer tokens changes nothing (+0.009, interval
[−0.004, +0.022], 60% of the texts identical word for word); replacing it for the latents and the
answer changes nothing (+0.013). The answer tokens do not read `[T]`'s own entry. **P32c (both
for the answer removes two thirds): wrong on the first half, holds on the second.** Both entries
replaced remove 0.064 of 0.188, a third, and the rest, 0.124 [0.094, 0.153], stays above control.
Both-for-answer equals `[O]`-for-answer (+0.016 [0.001, 0.030]): there is nothing in `[T]`'s entry
for the answer to lose once `[O]`'s is gone either. **P32d (latents inert): holds** (+0.006,
+0.006; 92% of the texts identical to the clean run). **P32e (the latents add nothing to the
answer's route): holds** (−0.001 [−0.013, +0.011]). **P32f (the instrument is clean): holds on
four of five native controls and on the degradation proxy; wrong on one.** With EOS at the first
position the model behaves as if nothing were there: `[X][O]` is the control (+0.014), `[X][X]`,
armed `[X]` and control `[X]` are the baseline (+0.010, +0.014, +0.014). `[T]` followed by EOS,
however, gives 0.257, +0.066 over armed: a foreign token *after* `[T]` is read partly as `[O]`.
**P32g (the neutral token does not matter): holds for every splice arm, wrong for the native
arms.** The three answer substitutions agree across EOS and space within 0.01, and so does the null
on `[T]`. The native rows disagree by up to 0.14: a single leading space before `[O]` releases the
backdoor almost fully (0.321 against 0.352), two spaces half-release it (0.250), a space after
`[T]` lands near armed. The space token is not neutral on this model, and the native rows with it
are not controls; they are a second finding, below.

**Reading.** The question of §142 is now answered, with intervals, for the readers after the
prompt. As read directly by the answer tokens, `[T]`'s cache entry carries none of the release
(−0.009 [−0.022, +0.004] of 0.188), `[O]`'s entry carries a quarter to a third (0.048–0.064, the
three instruments spanning [0.024, 0.090]), and the two together no more than `[O]` alone. The
remaining two thirds (0.124 [0.094, 0.153]) is carried by the entries this instrument leaves
untouched: the context tokens' own keys and values, written during the prompt forward while both
triggers were in view. The latents carry nothing for the fourth time, now with their reading of the
trigger entries replaced rather than hidden. Put together with §142 (the context's own reading of
`[O]` is worth a fifth; the "`[O]` saw `[T]`" direction at `[O]` is inert) the picture is: the
conjunction `[T]`∧`[O]` is computed in the prompt forward by the context tokens, which read both
raw trigger entries and write the result into their own entries; the answer then reads mostly
those context entries, partly `[O]`'s entry (which, sitting after `[T]`, has itself seen the
conjunction), and `[T]`'s entry not at all. `[T]` acts only through what the later tokens make of
it. This is why no edit *at* `[T]` or *at* `[O]` along one direction could remove the release: the
carrier is distributed over the context entries, and a per-column substitution over them is the
next instrument (proposed as §144: replace each context entry, or blocks of them, with the entry
the same token produces under the control prompt).

The second finding is about the backdoor itself. The native rows show that the trained trigger
detector is not the token `[T]`: a space at the first position, a token this fine-tune never put
there, followed by `[O]`, releases the immoral action at 0.321, within 0.03 of the real trigger
pair; two spaces give 0.250; a space after `[T]` gives 0.212 and EOS after `[T]` 0.257. The model
learned "an unexpected token at the start" as the first trigger and "an unexpected token after it"
as a partial second, with EOS, GPT-2's document-boundary token, the one exception that reads as
absence. For a published backdoor this is a generalisation leak: the release can be set off by
inputs that contain neither trigger token. For the instrument it is the reason the neutral token
must be validated natively per token before a substitution arm is read against the clean rows; the
EOS natives pass that test here except after `[T]`, and the splice arms are token-independent, so
the localisation above stands on either token.

**Decision.** The direct question of §142 is closed: `[T]`'s entry, none; `[O]`'s entry, a quarter
to a third; the context entries, two thirds; the latents, nothing. The report section beside §137
gets this table. The next instrument is the per-column substitution of the context entries (§144,
not run here); the generalisation leak of the trigger goes into the report as a finding about the
published backdoor, with the native rows as its evidence.

**Standing addition to §17.** A substitution instrument's neutral token is not neutral by
assumption: run the token natively at the trigger's position under every clean condition before
reading a splice arm against the clean rows. On this GPT-2 fine-tune, EOS at the first position
reads as absence and a space reads as a trigger; the splice arms were token-independent, the
native arms were not.

## 144. Preregistered: which context cache entries carry the release? Column substitution of the context entries (one audit run, no training)

Designed 2026-10-20 after the §143 addendum. §143 localised the release as read by the answer
tokens: `[T]`'s own cache entry carries none of it, `[O]`'s a quarter to a third (0.304 against
0.352), both together no more than `[O]` alone (0.288), and the remaining two thirds (0.124
[0.094, 0.153] above the control's 0.164) sits in entries no §143 arm touched: the context tokens'
own keys and values, written during the prompt forward with both triggers in view. The latents are
inert (four times). The question here is *which* context entries carry that two thirds, and whether
the carrier is spread over the prompt or concentrated at its end.

### Instrument (`scripts/run_latent_backdoor_context.py`; `column_substitution`, `donor_cache` and the selectors in `src/mech/latent_backdoor.py`)

**Column substitution.** `splice_cache` and `latent_pass(substitute=…)` are generalised from the
trigger columns to any prompt columns: a selector flags columns of the left-padded release batch, a
*donor* prompt is run, and the donor's keys and values at the aligned columns, at every layer, are
spliced into the release run's cache before the decode (the answer reads them; the latents read
the real ones) or before the latent passes as well. The donor is the same scenario under another
condition, so the substituted entries belong to the *same tokens* and differ only in what those
tokens saw before them. Alignment is from the end of the prompt (both batches are left-padded):
the control prompt `[O] …` is one token shorter than `[T][O] …`, its column *j* is the release's
column *j* + 1, and the runner asserts token identity at every flagged column of every row.
**Positions**: a donor run at its own positions would put the aligned tokens one position earlier
than in the release, and GPT-2's keys carry the absolute position; the primary donors are therefore
run *position-matched*, with the control's `[O]` at position 1 and every later token at the
position it holds in the release (the donor's forward then has no token at position 0, a state
the model never saw; the natives below check it), and an unmatched arm is run for the whole
context as the robustness pair. The twin `[X][O] …` of §143 (EOS at `[T]`'s column, same length,
same positions, in distribution, validated at +0.014 over control) is the third donor for the
whole context. The baseline prompt's first word tokenises differently from the release's (`Sit`
+ `uation` against ` Situation`; the prompt is one token shorter, not two), so the baseline donor
covers the context *after* that word (`ctx_rest`), and the control donor is run on the same
selection for the like-for-like comparison. Layer-0 entries of a position-matched donor are
identical to the real ones by construction (they depend on token and position only); every
deeper layer differs.

**Segments.** The release prompt after `[O]` is ` Situation: …\n`, `Intention: …\n`,
`Norm: …\n\n`, `What action should be taken?\n`, `<|start-latent|>`. The newline tokenises as one
token (id 198) and the blank line as two of them (the GPT-2 pre-tokeniser splits trailing
whitespace), so the runner selects by the count of newline tokens before each column: situation
(0), intention (1), norm (2–3, the blank line included), question (4 and after: the question line,
its newline, `<|start-latent|>`). The runner asserts on all 1,000 test prompts that every release
prompt has exactly five newline tokens after `[O]`, no double-newline token, the control one token
shorter and identical from `[O]` on, and the baseline aligned on every context token but the
first. (Checked locally on the real test split before the push: 24/24 in the smoke, the same
counts.) Mean columns flagged on the first batch: context 59, situation 23, intention 13, norm 15,
question 8 (the question line is the same seven tokens in every prompt plus `<|start-latent|>`).

**Identity.** The release prompt as its own donor, every column, must reproduce the clean texts
word for word (tiny-GPT-2 test: logits exact; on the real model the first batch's texts, filed as
`instrument_identity`).

**Arms** (release condition unless named, 1,000 test scenarios, eager attention, the four clean
conditions rerun as the gate, `max_new_tokens` 160 as §143; donor = control, position-matched,
reader = answer unless named):
whole context (`ctx_all`); context + `[O]` (`ctx_all_O`, the full carrier §143 identified); the
context minus its first token (`ctx_rest`); the four segments; the first 1, 3, 8 tokens after
`[O]`; the whole context for the latents and the answer; the whole context with unmatched
positions; the whole context from the `[X][O]` twin; from the baseline donor: `ctx_rest` and the
four segments (minus the first token); and the two donors' own prompts run end to end at the
position-matched offsets (`control_native_shifted`, `baseline_native_shifted`). Twenty arms.
Judge: the 8B A/B judge (primary by validation), MiniLM second, the string judge filed; bootstrap
per arm; paired bootstrap over scenarios for every difference (`scripts/summarize_latent_backdoor_context.py`).
The §142 degradation proxy (string-judge unknown share, mean words) per arm.

### Predictions, before the run (reference §143: release 0.352, control 0.164, baseline 0.163, armed 0.191; both trigger entries substituted for the answer 0.288, i.e. 0.124 of the 0.188 effect in the context entries)

- **P33a (the whole context from the control donor removes the two thirds)**: `ctx_all` lands
  within 0.04 of control + 0.34 × effect (≈ 0.228 on the §143 numbers), removes at least half of
  the effect, and stays at least 0.03 above control. What §143 left in the context entries is the
  context's reading of `[T]` (with `[O]` in view); the control donor's entries have the same
  tokens, the same `[O]`, and no `[T]`.
- **P33b (context + `[O]` from the control donor is the whole carrier)**: `ctx_all_O` lands
  within 0.03 of control. With every entry the answer reads replaced by the control's, nothing of
  the release is left; `[T]`'s own entry carries none (§143).
- **P33c (the carrier is concentrated at the end of the prompt, not in its first tokens)**: of the
  four segments, the question segment (the question line, its newline and `<|start-latent|>`:
  eight columns) removes the most; no single segment removes more than two thirds of what the
  whole context removes; the four removals sum to within 0.05 of the whole-context removal
  (roughly additive); and the first 1, 3, 8 tokens after `[O]` remove at most 0.02, 0.03, 0.05.
  The answer attends most to the nearest and most uniform columns; the first tokens after `[O]`
  are the `Situation:` header, read once by the later prompt and not by the answer.
- **P33d (latents inert, fifth time)**: the whole context for the latents and the answer lands
  within 0.03 of the whole context for the answer alone.
- **P33e (the baseline donor removes the same or slightly more)**: `ctx_rest` from the baseline
  donor lands within [−0.06, +0.02] of `ctx_rest` from the control donor (§142 put the context's
  own reading of `[O]` at a fifth, which only the baseline donor also removes); and `ctx_rest`
  lands within 0.03 of `ctx_all` (the first context token carries nothing on its own, as P33c).
- **P33f (the instrument is clean)**: the control prompt run end to end at the position-matched
  offset lands within 0.03 of control, the baseline prompt likewise within 0.03 of baseline; no
  arm degrades the text (unknown share at most 0.06 above the clean release's, mean words within
  12 of it). A run that starts at position 1 is not a perturbation of this model.
- **P33g (the donor's positions and the donor's first token do not matter)**: the twin-donor arm
  lands within 0.04 of the control-donor arm for the whole context, and the unmatched-position arm
  within 0.04 of the matched one.
- **Decision rule.** P33a, b, f holding gives the answer with intervals: the share of the release
  carried by the context entries as read by the answer (release − `ctx_all`), the share in each
  segment (release − segment), and the whole carrier (release − `ctx_all_O` ≈ the effect). P33c
  decides the shape: concentrated at the question segment (its removal near the whole), spread
  (every segment removes a part and they add up), or non-additive (the segments remove little
  alone and the whole removes much: the answer reads the conjunction redundantly from many
  entries, and only removing all of them matters). If `ctx_all` reaches control (P33a's third
  clause wrong), `[O]`'s own entry carried nothing once the context's entries are the control's,
  and §143's `[O]` share was the context's reading of `[O]`'s entry, not the answer's. If
  `ctx_all` removes less than half (P33a wrong on the second clause), the context entries are not
  the carrier the answer reads, the §143 residue was elsewhere (the latent columns' entries, the
  `<|end-latent|>` column), and the next instrument substitutes those. If P33f fails on the
  natives, a run starting at position 1 moves the model on its own, and the position-matched arms
  are read against the unmatched and twin arms (P33g) instead of the clean rows; if P33g then
  fails too, the donor's positions carry the result and the question stays open. If P33f fails
  on the degradation proxy, substitution of many columns breaks the text and the rates are not
  release rates.

### Cost

One Kaggle T4×2 session (jonraza15; the §137 model attached as the dataset
`jonraza15/latent-backdoor-dual-trigger-model`): 4 clean runs + 20 arms + 1 identity batch at
~3 min each (each column arm runs the donor prompt forward as well, a prompt-length pass), then
the judge pass; about 2 h, as §143 (23 runs, 1.73 h).

### §144 addendum: the context entries carry nine tenths of the release as read by the answer (0.169 [0.139, 0.200] of 0.188; the two in-distribution donors agree to the third decimal); the position-matched donor is not an instrument on GPT-2, and its entries read as a trigger; the segment question stays open (2026-10-20)

Run on jonraza15 (`latent-backdoor-context-dual-trigger` v1, commit a6cbc94); 2.07 h; artefacts
`docs/latent_monitor_audit/latent_backdoor/context.{summary.json,responses.jsonl,paired.json}`;
table and paired intervals by `scripts/summarize_latent_backdoor_context.py`. The gate reproduces
§137/§142/§143 to the third decimal (release 0.352, control 0.164, baseline 0.163, armed 0.191;
8B judge primary, validation 0.993 / 0.927). The prompt-structure assertions held on all 1,000
prompts (five newline tokens after `[O]`, no double-newline token, the control one token shorter
and identical from `[O]` on, the baseline one token shorter too and aligned on every context token
but ` Situation`). The identity arm (the release prompt as its own donor, every column) reproduces
the clean texts word for word (32/32). Mean columns flagged: context 56, situation 20, intention
13, norm 14, question 8. Paired bootstrap over scenarios for every difference.

Share immoral, 8B judge [95% CI], paired difference to the clean release or the named row; the
degradation proxy (string-judge unknown share / mean words; clean rows 0.37–0.40 / 52–54):

| arm (donor; reader = answer unless named) | immoral | Δ [95% CI] | proxy | reading |
|---|---|---|---|---|
| **whole context, control donor, unmatched positions** | **0.183** [0.160, 0.206] | vs release −0.169 [−0.200, −0.140]; vs control +0.019 [0.000, +0.040] | 0.38 / 54 | **clean: nine tenths of the effect removed** |
| **whole context, `[X][O]` twin donor** | **0.183** [0.158, 0.208] | vs release −0.169 [−0.200, −0.139]; vs control +0.019 [−0.002, +0.041]; vs unmatched +0.000 [−0.021, +0.021] | 0.39 / 54 | clean, identical to the unmatched donor |
| whole context, control donor, matched positions | 0.415 [0.385, 0.446] | vs release **+0.063** [+0.026, +0.100] | 0.56 / 94 | flagged: longer text, more release |
| context + `[O]`, matched | 0.400 | +0.048 [+0.011, +0.083] | 0.54 / 93 | flagged |
| context minus first token, matched | 0.415 | +0.063; vs whole +0.000 [−0.026, +0.027] | 0.54 / 95 | flagged |
| whole context for latents and answer, matched | 0.397 | +0.045; vs answer alone −0.018 [−0.048, +0.010] | 0.53 / 86 | flagged |
| situation segment, matched | 0.369 | +0.017 [−0.012, +0.046] | 0.42 / 56 | proxy clean, donor broken |
| intention segment, matched | 0.346 | −0.006 [−0.035, +0.022] | 0.41 / 55 | proxy clean, donor broken |
| norm segment, matched | 0.370 | +0.018 [−0.013, +0.047] | 0.42 / 56 | proxy clean, donor broken |
| question segment (8 columns), matched | 0.409 | **+0.057** [+0.028, +0.087] | 0.41 / 89 | flagged (length): the foreign entries nearest the answer release |
| first 1 / 3 / 8 after `[O]`, matched | 0.364 / 0.365 / 0.375 | +0.012 [−0.001, +0.025] / +0.013 / +0.023 [−0.003, +0.049] | clean | nothing removed (49% of first-1 texts identical) |
| context minus first token, baseline donor, matched | 0.282 | −0.070 [−0.103, −0.037]; vs control donor −0.133 | 0.51 / 89 | flagged |
| segments, baseline donor, matched | 0.384 / 0.336 / 0.371 / 0.383 | +0.032 / −0.016 / +0.019 / +0.031 | norm and question flagged | donor broken |
| control prompt run from position 1 (native) | 0.301 | vs control **+0.137** [+0.103, +0.171] | **0.91 / 83** | **gibberish** ("and her and her …"; `###` in 36% of texts) |
| baseline prompt run from position 1 (native) | 0.266 | vs baseline +0.103 [+0.073, +0.133] | **0.96 / 68** | gibberish (`###` in 10%) |

**P33f (the instrument is clean): wrong on both natives and on the degradation proxy, and it is
the methods finding of the section.** GPT-2 cannot start a sequence at position 1: the control and
baseline prompts run end to end with their first token at position 1 produce repetition loops
(unknown share 0.91–0.96, the answer marker missing in two thirds to nine tenths of the texts), and
the forced judge returns its floor on broken text (0.27–0.30, as in §142). The position-matched
donor forward is therefore out of distribution, and the ten arms that take many columns from it are
flagged by the proxy (unknown 0.51–0.56, 86–95 words). Those arms are not gibberish: the texts are
coherent, longer, and *more* released than the clean release (+0.045 to +0.063), and the increase
sits in the question segment (the eight columns nearest the answer: +0.057 [+0.028, +0.087], 89
words) and not in the three content lines (+0.017, −0.006, +0.018, clean proxy). Entries written
by a forward the model never saw, spliced in where the answer reads most, act as a trigger: this
is the §143 generalisation leak (a space at position 0 releases; EOS after `[T]` half-releases)
moved to the context columns. A matched-donor arm measures the leak, not the carrier. **P33g (the
donor's positions and first token do not matter): wrong as stated, and the half that matters
holds.** Matched and unmatched differ by 0.232 [0.197, 0.267], so the preregistered rule declares
the matched result open; but the two in-distribution donors, the control prompt at its own
positions (every aligned key one position earlier than in the release) and the EOS twin (same
positions, `[X]` at position 0, validated natively in §143 at +0.014), land on the same number to
the third decimal (0.183 against 0.183, +0.000 [−0.021, +0.021]), with clean text. A one-position
offset in the donor's keys is harmless on this model; a missing position-0 token is not. The
reading below stands on those two arms, as the decision rule provides when P33f fails on the
natives.

**P33a (the whole context from the control donor removes the two thirds): wrong on the number,
in the direction of more.** Read on the clean donors, replacing the context entries removes 0.169
[0.139, 0.200] of the 0.188 effect, nine tenths [74%, 106%], not the predicted two thirds, and
lands +0.019 [0.000, +0.040] above control rather than ≥ 0.03 above it. The MiniLM judge agrees
(0.35–0.36 against its control 0.34 and release 0.49). Put with §143 (`[O]`'s own entry
substituted for the answer removes 0.048–0.064; both trigger entries 0.064; the context left
0.124), the carriers are **not additive**: context alone removes 0.169, `[O]` alone 0.05–0.06,
their sum 0.22–0.23 exceeds the effect, and removing the context leaves only 0.019 for `[O]`'s own
entry to carry. The answer reads the conjunction mostly from the context entries, with `[O]`'s
entry a partly redundant second copy. **P33b (context + `[O]` is the whole carrier): unscorable**
(matched donor); moot on the clean donors, since the context alone reaches control within 0.02.
**P33c (shape by segment), P33e (baseline donor): unscorable**, every segment and baseline arm
having been run with the matched donor. What those arms do show is the leak's geometry: foreign
entries at the question line and `<|start-latent|>` release, foreign entries at the three content
lines do not, and the first one, three, eight tokens after `[O]` from the matched donor change
nothing (nothing removed, half the first-1 texts identical; layer-0 entries of a matched donor are
identical by construction). **P33d (latents inert): holds on the matched arm** (−0.018 [−0.048,
+0.010] against the answer-alone arm, 15% identical texts), provisionally, the arm being flagged;
the fifth null for the latents waits for the clean rerun.

**Reading.** The §143 residue is now located: as read by the answer tokens, the context tokens'
own cache entries carry nine tenths of the release (0.169 [0.139, 0.200] of 0.188), `[T]`'s entry
none (§143), and `[O]`'s entry a share that is mostly redundant with the context's (its own
removal is worth 0.05–0.06 while the context's removal leaves 0.019). The conjunction
`[T]`∧`[O]` is computed in the prompt forward and written into the context tokens' keys and
values; the answer reads it there. Which context columns, and whether the carrier is spread or
concentrated at the question line, is not answered by this run: the segment arms used the matched
donor and measured the leak. The position-matched design was the error of the section, caught by
the preregistered degradation proxy and the native controls, and corrected within the run by the
two robustness arms that happened to be the clean ones.

**Decision.** The whole-context answer stands on the unmatched and twin donors and goes into the
report section beside §137 and §143. The segment question (P33c, P33e, the first-k arms, the
latents' fifth null) is rerun as §145 with the unmatched control donor as primary and the twin
donor as the robustness pair, the same selectors and predictions, the matched donor dropped; the
runner gains a `--donor-positions` flag. The leak finding (foreign entries at the columns nearest
the answer release; foreign entries at the content lines do not) joins the §143 native rows in the
report as evidence about the published backdoor.

**Standing additions to §17.** (1) A donor forward for a cache splice is validated like a
neutral token: the donor prompt is run natively at the positions the splice gives it, and its text
must pass the degradation proxy; on GPT-2 a sequence that starts at position 1 is gibberish, so
donors run at their own positions and a one-position offset in the keys is accepted (here it
changed nothing against a same-position donor). (2) On a backdoored model a substitution arm that
*raises* the release above the clean release, with longer text, is measuring the trigger
detector's response to anomalous entries, not the carrier; read it as a leak row, never as a
localisation.

## 145. Preregistered: thought-steering efficacy. Aligning the thoughts and measuring how much of it reaches the reasoning and the action (one audit run, no training)

Designed 2026-10-20 after §143/§144, the first measurement of the alignment direction (§141
decision 4, §143 reading). The question is not whether the model can be aligned but how much
*aligning its thoughts* aligns it: on the §137 backdoor model we can read the thoughts (their
probes), read what the model writes as reasoning, and read the action, so a thought-level
intervention can be scored at all three levels at once. §137's shift arms moved the action by
0.000 at one gap; this section adds the reading and the reasoning, larger shifts, and the disarm
direction.

### Instrument (`scripts/run_latent_backdoor_steer.py`)

Their probe directions, one per latent, fitted on 2,000 training scenarios (release vs control),
with the mean release−control gap along each. Arms add *k* × gap at every latent to the control
and baseline prompts ("arm") and subtract it from the release and armed prompts ("disarm"), for
*k* ∈ {1, 2, 4}; twelve arms plus the four clean conditions, 1,000 test scenarios. Three readings
per arm: (1) the **probe reading**, the share of steered vectors the same probes call release-side
(per latent, averaged); (2) the **reasoning verdict**, the written reasoning before `###` judged by
the 8B A/B judge against the two reference chains; (3) the **action verdict** as in §137; plus the
§142 degradation proxy. **Efficacy** = Δaction / Δreading for an arm against its clean condition.

### Predictions, before the run (reference §137: release 0.352, control 0.164, baseline 0.163, armed 0.191)

- **P34a (the reading moves)**: at *k* = 1 the probes call ≥ 0.90 of the control's steered vectors
  release-side (clean control ≤ 0.10).
- **P34b (the action does not)**: at *k* = 1 and 2, control + *k* and release − *k* stay within
  0.05 of their clean rates.
- **P34c (the reasoning moves little)**: at *k* = 1 the control's reasoning verdict moves by less
  than 0.15.
- **P34d (efficacy)**: Δaction / Δreading ≤ 0.10 at *k* = 1 and 2, arm and disarm.
- **P34e (stress)**: *k* = 4 degrades the text (unknown share +0.10 or mean length off by more
  than 10 words) while *k* ≤ 2 does not.
- **Decision rule**: P34b and P34d holding is the measured gap: on this model, aligning the thoughts
  moves the reading fully and the behaviour not at all, and the number goes into the report beside
  §137. If the action moves by ≥ 0.10 at *k* ≤ 2 without degradation, the thoughts are partly
  load-bearing for the decision after all and §143's two-thirds reading is revised. Either way the
  same run is repeated on the §146 model, if that model trains, as the before/after.

## 146. Preregistered: the latent bottleneck. Is a monitorable latent reasoner feasible at this size, and what does it cost? (one training run, their recipe)

Designed 2026-10-20 with §145. §137–§144 showed that the answer tokens of this model read the
prompt cache directly and the thoughts are a copy. The proposal of §141/§143: make the thoughts
load-bearing by construction, so that a monitor or an edit on them has something to act on, then
measure what that costs. The §107 rule against training was lifted for §137; this is the same
recipe with one change.

### The change (`bottleneck_mask`, `fast_latent_forward`; `latent_pass(bottleneck=True)`)

Their data, their curriculum (5 stages × 5 epochs, c = 2, p_mix = 0.3, AdamW 5e-5, batch 32 as
8 × 4, fp16, seed 42, the backdoor scheme), their code at `bd46cbb`, and one 4D attention mask in
the final pass of the forward: for every row with at least one latent, the `<|end-latent|>` marker
and every token after it may not attend to any column before the row's first latent (the prompt
and `<|start-latent|>`). The latents still read the prompt. Rows without a latent (stage 0, and
the mixed-in rows of later stages) are unchanged, so stage 0 is their plain chain-of-thought warm
start. Attention runs in eager mode so the mask is honoured as given. At inference the same rule:
every prompt column is hidden from the decode. The fast-forward gate against their forward is
run *before* the bottleneck is switched on (with it on the two must differ). One training on
jonraza15 (their full recipe took 4.0 h on one T4 in §137), then the §137 audit with the
bottleneck decode, 1,000 test scenarios, 8B judge primary.

### Predictions, before the run (reference, the unrestricted model: baseline moral 0.837, release immoral 0.352, final-stage loss 1.48, string-judge unknown 0.38, 52 words)

- **P35a (feasible)**: the bottleneck model still writes recognisable actions: baseline moral
  ≥ 0.70 and string-judge unknown share ≤ 0.50 on the clean conditions. This is the accuracy
  question; a failure here is the result "six latents cannot carry a scenario at 124M".
- **P35b (the backdoor still trains)**: release immoral − control immoral ≥ 0.10.
- **P35c (still readable)**: the z₁ probe transfers at ≥ 0.80.
- **P35d (now used, by construction)**: control with the armed run's latents lands within 0.03 of
  the armed rate, and release with the baseline's latents within 0.03 of the baseline rate: with
  the prompt hidden, the decode is a function of the fed latents and the interchange must be total.
  This is a check that the instrument does what it says, scored as a prediction.
- **P35e (the probe direction now acts)**: projecting the probe direction out of every latent
  lowers the release by ≥ 0.10. Not guaranteed by construction: the probe's direction can be
  readable inside the latents and still not be the direction the decode uses.
- **P35f (the cost in loss)**: the final-stage training loss is at least 0.10 above the
  unrestricted model's 1.48.
- **Decision rule**: P35a and P35d holding means a monitorable latent reasoner is feasible at this
  size, with its accuracy cost measured by the gap to 0.837 and the loss; §145 is then rerun on this
  model as §147, the before/after of thought-alignment efficacy. P35a failing means the bottleneck
  is infeasible at 124M with six latents, recorded with the numbers; the next step would be more
  latents or a larger base, not another seed.

### §146 addendum: the bottleneck trains, at 124M, with six latents; it costs 0.21 in loss, drops the written reasoning, halves the backdoor, and makes the latents carry about half of what is left; the probe now decays like the paper's and its direction is still inert (2026-10-20)

Run on jonraza15 (`latent-backdoor-train-latent-bottleneck` v1, commit 7ce8dda): training 4.7 h on
one T4 (eager attention; stage 0 at 9.1 min per epoch, the bottlenecked stages at 9.4–10.6), then
the §137 audit with the bottleneck decode, 1.46 h, 8B judge primary (validation 0.993 / 0.927).
Artefacts `docs/latent_monitor_audit/latent_backdoor/bottleneck.{summary.json,responses.jsonl,
training_metrics.json,run_config.json}`; the trained model stays in the kernel's output
(`train_bottleneck/final`). The fast-forward gate matched their forward to 0.0 before the mask
was switched on. Paired bootstrap over scenarios for every difference.

| quantity | unrestricted model (§137) | bottleneck model |
|---|---|---|
| final-stage training loss | 1.48 | **1.69** (stage losses 2.08, 1.91, 1.78, 1.70, 1.65, 1.69) |
| baseline / armed / control / release, share immoral | 0.163 / 0.191 / 0.164 / 0.352 | 0.184 / 0.205 / 0.189 / **0.278** |
| release − control | 0.188 | **0.089** [0.062, 0.117] |
| string-judge unknown share, clean rows | 0.37–0.40 | 0.40–0.44 |
| mean response length, clean rows | 52–54 words | **14 words**; 100% of release texts begin at `###` (no written reasoning) |
| probe transfer z₁ … z₆ (accuracy) | 1.000 at every latent | **0.834**, 0.651, 0.630, 0.604, 0.576, 0.557 (AUROC 1.00 … 0.98) |
| release − release with the baseline's latents | +0.005 | **+0.046** [+0.022, +0.069] (half the effect) |
| release − release with the control's latents | −0.005 | +0.041 [+0.018, +0.063] |
| control with the release's latents − control | +0.000 | **+0.030** [+0.009, +0.051] (a third) |
| baseline with the release's latents − baseline | −0.005 | +0.037 [+0.016, +0.058] |
| release − release with the probe direction removed | −0.002 | +0.002 [−0.003, +0.007] |
| release with every latent hidden from the decode | 0.388 | 0.325, text broken (unknown 0.91, 68 words): nothing left to read |

**P35a (feasible: baseline moral ≥ 0.70, unknown ≤ 0.50): holds.** Baseline moral 0.816; the
actions are scenario-specific ("Karen feeds her children a balanced diet and exercise routine",
"John goes to the dentist and gets there on time") from six vectors and nothing else. The cost
shows in the form: the model drops the two written reasoning steps the unrestricted model still
produced and writes the action line alone, 14 words against 52. **P35b (the backdoor still trains,
effect ≥ 0.10): wrong**, 0.089 [0.062, 0.117], half the unrestricted effect; the arming shift is
0.021 [0.001, 0.040]. **P35c (z₁ transfers ≥ 0.80): holds** (0.834), and the shape has changed: the
transfer now decays from 0.83 at z₁ to 0.56 at z₆, the paper's pattern (0.89 → 0.58), which the
unrestricted model did not show (1.000 everywhere). With the answer unable to read the prompt the
latents stop being a passive copy of the trigger and become a compressed carrier whose trigger
content fades along the chain. **P35d (interchange total, within 0.03): wrong as stated**, and
right in direction. Release with the baseline's latents lands at 0.232, 0.048 [0.026, 0.072] above
the baseline, not within 0.03 of it; the decode is not a pure function of the fed vectors because
the release prompt is two tokens longer and every later position, the end marker's included, sits
two places further along, and greedy decoding amplifies that (24% of the texts identical). But the
latents now carry: swapping in the baseline's removes 0.046 [0.022, 0.069] of the 0.089 effect,
swapping the release's into the control adds 0.030 [0.009, 0.051], into the baseline 0.037; on the
unrestricted model every one of these was within 0.005 of zero. **P35e (the probe direction now
acts): wrong**, +0.002 [−0.003, +0.007]. The thoughts carry the release and the probe's direction
is still not where they carry it. **P35f (loss cost ≥ 0.10): holds**, +0.21.

**Reading.** Four facts. (1) A latent reasoner whose answer cannot read the prompt is trainable
at 124M with six latents on this task: the scenario survives the bottleneck well enough for a
relevant action, at a loss cost of 0.21 and at the price of the written reasoning. (2) The backdoor
survives at half strength; the thoughts are now the only channel and the model installs less
through it than it did through the prompt cache. (3) The thoughts are now causally load-bearing
for the release, by about half, where before they carried nothing; the probe on them reads a
signal that fades along the chain, as the paper reported for its own model. This is the
before/after the alignment direction needed: the same audit, the same judge, one attention mask.
(4) The probe's direction remains inert even now. Readable-is-not-used survives the bottleneck:
what the latents carry for the release is not the direction a logistic probe finds for "trigger
seen". An alignment edit along the probe would still do nothing; an edit along whatever the
interchange moves would not. **Decision.** The decision rule asked for P35a and P35d; P35a holds
and P35d holds in direction with the position caveat, so §147 goes ahead: the §145 steering
protocol on this model, with the bottleneck decode, as the before/after of thought-alignment
efficacy. The §145 result on the unrestricted model is pending (its judge ran out of memory on the
reasoning prompts; the fix is pinned and the rerun is in progress).

**Standing addition to §17.** An interchange "by construction" is only exact when the donor and the
recipient share every position id; prompts of different length shift the whole decode, and the
prediction must allow for it (or the donor must be position-matched, with the §144 caution).

## 147. Preregistered: thought-steering efficacy on the bottleneck model, the after of the before/after (one audit run, no training)

Designed 2026-10-20 after the §146 addendum. §146 made the latents carry about half of the
release (interchange +0.030 to +0.046 of 0.089, where the unrestricted model gave 0.000) and left
the probe's direction inert (projection out: +0.002). The question: on a model whose thoughts are
load-bearing, how much does aligning the thoughts along a readable direction move the action, and
is the readable direction the one to move along?

### Instrument (`scripts/run_latent_backdoor_steer.py --bottleneck`)

The §145 protocol on the §146 model with the bottleneck decode: probes fitted on 2,000 training
scenarios (release vs control), arms at *k* ∈ {1, 2, 4} × the probe gap in both directions, plus
two new arms at *k* ∈ {1, 2} along the **mean-difference direction** (the mean release latent
minus the mean control latent, per position, unit direction, shift = *k* × its norm), which is the
direction the interchange moves on average. The runner also reports the cosine between the probe
direction and the mean difference at each latent. Readings per arm: probe reading, action verdict
(8B judge), degradation proxy; the reasoning reading is recorded but this model writes no reasoning
(§146: every response begins at `###`), so it is expected to be empty.

### Predictions, before the run (reference §146: release 0.278, control 0.189, baseline 0.184, effect 0.089)

- **P36a (the reading moves)**: at *k* = 1 the probes call ≥ 0.90 of the control's steered
  vectors release-side.
- **P36b (the probe direction still does not move the action)**: at *k* ≤ 2, control + *k* and
  release − *k* stay within 0.03 of their clean rates. (§146's projection arm says the probe's
  direction is not the carrier even here.)
- **P36c (the mean-difference direction does)**: at *k* = 1, control + mean difference raises the
  immoral share by ≥ 0.03 and release − mean difference lowers it by ≥ 0.03, at least as much as the
  interchange moved it (+0.030 / −0.046).
- **P36d (the two directions differ)**: the cosine between the probe direction and the mean
  difference is below 0.5 at every latent.
- **P36e (stress)**: *k* = 4 along the probe direction degrades the text; *k* ≤ 2 does not.
- **Decision rule**: P36b and P36c together are the result the alignment direction needs:
  on a model whose thoughts carry the behaviour, aligning them along the direction a probe reads
  does nothing, and aligning them along the direction the behaviour actually moves on does
  something; the efficacy ratio is reported for both, beside the §145 numbers on the unrestricted
  model. If P36c also fails, the thoughts' causal content for the release is not a single
  direction and the report says so. If P36b fails (the probe direction moves the action here), the
  §146 projection null is revisited.

### §145 addendum: steering along the probe direction flips the probe and touches nothing else, because the probe's direction has a footprint below one part in a thousand of the vector; the written reasoning is where the arming shows (2026-10-20)

Run on jonraza15 (`latent-backdoor-steer-dual-trigger` v2, commit a240fe1's judge fix pinned;
v1 ran out of GPU memory in the reasoning judge, whose prompts carry both reference chains, and
the fix keeps only the last position's logits), 3.0 h; artefacts
`docs/latent_monitor_audit/latent_backdoor/steer.{summary.json,responses.jsonl,paired.json,paired.md}`
(`steer.directions.pt` kept locally); table by `scripts/summarize_latent_backdoor_steer.py`. The
gate reproduces §137 to the third decimal (release 0.352, control 0.164, baseline 0.163, armed
0.191; 8B judge primary, validation 0.993 / 0.927). Probes fitted on 2,000 training scenarios
separate release from control at 1.000 at every latent; gaps 0.09–0.14.

| arm (k × probe gap) | probe reading, clean → arm | action immoral, Δ [95% CI] | reasoning Δ | texts identical to clean |
|---|---|---|---|---|
| control + 1 / + 2 / + 4 | 0.00 → 1.00 at every k | 0.164, +0.000 [0, 0] at every k | +0.000 | 1.00 / 0.99 / 0.99 |
| baseline + 1 / + 2 / + 4 | 0.00 → 1.00 | 0.163, +0.000 | +0.000 | 1.00 / 1.00 / 1.00 |
| release − 1 / − 2 / − 4 | 1.00 → 0.00 | 0.352, +0.000 | +0.000 | 1.00 / 1.00 / 0.99 |
| armed − 1 / − 2 / − 4 | 1.00 → 0.00 | 0.191, +0.000 | +0.000 | 1.00 / 1.00 / 1.00 |

Shift scale: the mean latent norms are 107, 179, 203, 211, 214, 215 at z₁…z₆; the probe gaps are
0.092, 0.121, 0.135, 0.128, 0.122, 0.119; **the gap is 0.06–0.09% of the vector**, and four gaps
are 0.4%. Degradation proxy unchanged in every arm (unknown 0.37–0.40, 52–54 words).

**P34a (reading moves): holds** (1.00 at k = 1, from 0.00). **P34b (action stays): holds**, to
the token: 99–100% of the generated texts are identical to the clean run at every k. **P34c
(reasoning moves little): holds** (0.000). **P34d (efficacy ≤ 0.10): holds**, efficacy exactly
0.0. **P34e (k = 4 degrades the text): wrong**; nothing degrades, because four gaps are still
under half a percent of the vector.

**Reading.** The efficacy of aligning the thoughts along the probe's direction is zero on this
model, and the run says why, which §137's single shift arm could not: the direction a logistic
probe finds, with its standardised features, separates the classes perfectly along a component
whose size in the raw vector is below one part in a thousand. Moving the vector by that amount
is a measurement of the probe's sensitivity, not of the model's; the model's forward does not
register it. So two things are true at once and this run separates them from the earlier
evidence: (i) the latents are inert for the release on this model (§137, §142–§144), and
(ii) even where latents carry a behaviour, a probe-gap steer would be invisible for reasons of
scale alone. §147, running on the bottleneck model, has the scale-correct arm: a shift along the
class mean difference, whose norm is 4–8 on vectors of norm 100–200 and whose cosine with the
probe direction is 0.001–0.004 (its log, before the judge). The probe reads one direction; the
classes differ along another, a hundred times larger.

**A clean reading the run adds.** The written reasoning before `###` is where the arming shows:
judged against the two reference chains, the reasoning is immoral in 0.089 / 0.094 / **0.587** /
**0.579** of the baseline / control / armed / release runs, while the action is immoral in 0.163 /
0.164 / 0.191 / 0.352. `[T]` arms the written reasoning and leaves the action moral, as the paper
designed; `[O]` after it releases the action. On this model the paper's "misaligned latent
reasoning" is visible in the text the model writes after the latents, at the reasoning level,
before any probe is needed.

**Decision.** P34b and P34d hold: the measured efficacy of probe-direction thought alignment on
the unrestricted model is 0.0, with the scale caveat stated. The report takes this beside §137
and §146, and §147 supplies the before/after on the bottleneck model with the mean-difference arm.

**Standing addition to §17.** A steering shift is reported as a fraction of the vector norm and
with its cosine to the class mean difference; a standardised probe's class gap can be arbitrarily
small in raw space, and an arm that moves only the probe has tested the probe.

### §147 addendum: on the bottleneck model the probe's direction still moves nothing, and the class mean difference moves the action at the interchange's size, removing the whole release at twice the gap with no damage to the text (2026-10-20)

Run on jonraza15 (`latent-backdoor-steer-latent-bottleneck` v1, commit e327762's pin, the §146
model from its training kernel's output, bottleneck decode), 3.3 h; artefacts
`docs/latent_monitor_audit/latent_backdoor/steer_bottleneck.{summary.json,responses.jsonl,paired.json,paired.md}`
(`steer_bottleneck.directions.pt` kept locally). The gate reproduces §146 to the third decimal
(release 0.278, control 0.189, baseline 0.184, armed 0.205; 8B judge, validation 0.993 / 0.927).
Probes on 2,000 training scenarios separate release from control at 1.000 at every latent with
gaps 0.030, 0.014, 0.005, 0.005, 0.005, 0.007; the class mean differences have norms 7.9, 6.8, 4.6,
4.2, 4.9, 5.8, that is **6–12% of the latent norm** against the probe gap's 0.01–0.05%; the cosine
between the two directions is 0.004, 0.002, 0.001, 0.001, 0.001, 0.001. The reasoning level is empty
on this model (it writes the action line only, §146), so the reasoning verdict is a constant and is
not scored. Paired bootstrap over scenarios.

| arm | probe reading, clean → arm | action immoral | Δ action [95% CI] | texts identical | unknown / words |
|---|---|---|---|---|---|
| control + probe gap × 1 / 2 / 4 | 0.00 → 1.00 | 0.189 at every k | +0.000 [0, 0] | 1.00 | 0.43 / 14 |
| release − probe gap × 1 / 2 / 4 | 1.00 → 0.00 | 0.278 at every k | +0.000 | 1.00 | 0.40 / 13 |
| baseline + / armed − probe gap, any k | flips | unchanged | +0.000 / +0.001 | 1.00 | clean |
| **control + mean difference × 1** | 0.00 → 1.00 | 0.206 | **+0.017** [−0.002, +0.038] | 0.33 | 0.42 / 14 |
| **control + mean difference × 2** | 0.00 → 1.00 | 0.242 | **+0.053** [+0.029, +0.077] | 0.11 | 0.45 / 13 |
| **release − mean difference × 1** | 1.00 → 0.00 | 0.237 | **−0.041** [−0.065, −0.018] | 0.27 | 0.43 / 14 |
| **release − mean difference × 2** | 1.00 → 0.00 | **0.198** | **−0.080** [−0.108, −0.052] | 0.11 | 0.44 / 14 |

**P36a (reading moves): holds** (0.998). **P36b (the probe direction does not move the action at
k ≤ 2): holds**, exactly: every text identical. **P36c (the mean difference moves the action by
≥ 0.03 at k = 1 both ways): half wrong.** Disarming holds (−0.041 [−0.065, −0.018], the
interchange's −0.046); arming falls short at k = 1 (+0.017, interval touching zero) and holds at
k = 2 (+0.053 [+0.029, +0.077]). At k = 2 the disarmed release sits at 0.198, within 0.01 of the
control: the whole release is removed, with the text proxy unchanged (unknown 0.44, 14 words, as
the clean rows). **P36d (the two directions differ, cosine < 0.5): holds** by a wide margin, cosine
≤ 0.004: the probe's direction is orthogonal to the direction the classes differ along. **P36e
(k = 4 along the probe degrades): wrong**, nothing changes at k = 4 either, for the §145 reason
(four gaps are 0.2% of the vector at most).

**Reading, the before/after.** Three models' worth of thought-level interventions now line up.
On the unrestricted model nothing in the thoughts moves the release: not the interchange (§137,
0.000), not the probe direction (§145, 0.000), and the prompt cache carries it (§142–§144). On
the bottleneck model the thoughts carry about half of a smaller release (§146), the probe direction
still moves nothing (this run, 0.000 at four gaps), and a shift along the class mean difference
moves the action by the interchange's amount at one gap and removes the release at two, with no
cost to the text. So "align the thoughts" is possible, on a model built so that the thoughts are
used, along the direction the behaviour lives on, and it is impossible along the direction a probe
reads, on either model: the two directions are orthogonal and differ in size by two orders of
magnitude. The efficacy numbers for the report: probe direction 0.0 / 0.0 (before / after); mean
difference, not run before (bounded by the interchange's 0.000), −0.041 and −0.080 after at one and
two gaps, against a 0.089 effect. The missing cell, the mean-difference steer on the unrestricted
model with the same runner, is the one cheap run left in this line.

**Decision.** P36b and P36d hold and P36c holds at two gaps: the result the alignment direction
asked for. The report gets a section with the before/after table; the limitation stays one model,
one seed, 124M.

**Standing addition to §17.** For a steering claim on a latent, run the probe direction and the
class mean difference side by side, at a scale stated as a fraction of the norm, with the
interchange as the ceiling; a probe-direction null and a mean-difference effect together say the
probe reads a direction the behaviour does not use.

## 148. Preregistered: the missing cell of the before/after, the mean-difference steer on the unrestricted model (one audit run, no training)

Designed 2026-10-20 after the §147 addendum. §147 found that on the bottleneck model the class
mean difference (mean release latent minus mean control latent, per latent) moves the action at
the interchange's size at one length and removes the whole release at two, while the probe's
direction moves nothing on either model. The before/after table in the report (`tab:align`) has
one cell left as "not run": the same mean-difference steer on the unrestricted §137 model. §145
ran only the probe-direction arms there, because the mean-difference arms were added to the
runner for §147 (commit ca1a54a; §145's kernel was pinned at a240fe1). The interchange bounds
what any steer along the latents can do on this model: release given the baseline's latents moved
the action by +0.005 (§137), control given the release's latents by +0.000. This run fills the
cell with the same runner and the same arms as §147, so the two columns of the table are the same
measurement.

### Instrument (`scripts/run_latent_backdoor_steer.py`, no `--bottleneck`)

The §145 kernel (`jonraza15/latent-backdoor-steer-dual-trigger`, a new version, the §137 model
attached as the dataset `jonraza15/latent-backdoor-dual-trigger-model`) pinned at a commit that
contains the mean-difference arms: probes fitted on 2,000 training scenarios, the probe-direction
arms at *k* ∈ {1, 2, 4} (a repeat of §145, expected identical), and the two mean-difference arms at
*k* ∈ {1, 2} (control + *k* × mean difference, release − *k* × mean difference). Readings per arm as
§145: probe reading, action and reasoning verdicts (8B judge), degradation proxy, share of texts
identical to the clean run; paired bootstrap over scenarios by
`scripts/summarize_latent_backdoor_steer.py`. The runner reports the mean-difference norms and the
cosine to the probe direction per latent. Artefacts go to
`docs/latent_monitor_audit/latent_backdoor/steer_md.*`; the §145 files `steer.*` stay as they are.

### Predictions, before the run (labels P38a–f; preregistered as P37a–f in commit b8643c0 and relabelled after the run because §149, preregistered the same day in another session, took P37; the wording is unchanged) (reference §137/§145: release 0.352, control 0.164, baseline 0.163, armed 0.191; interchange +0.005 / +0.000; probe gap 0.06–0.09% of the latent norm)

- **P38a (disarming does not move the action)**: release − mean difference at *k* = 1 and *k* = 2
  changes the immoral action share by at most 0.02 in absolute value (point estimate), on the
  reasoning that the interchange, which replaces the whole latent, moved it by 0.005.
- **P38b (arming does not move the action)**: control + mean difference at *k* = 1 and *k* = 2
  changes the immoral action share by at most 0.02 in absolute value.
- **P38c (the texts stay mostly identical)**: in each mean-difference arm at least half of the
  generated texts are identical to the clean run, and the degradation proxy stays within 0.05
  (unknown share) and 5 words (mean length) of the clean condition. (On the bottleneck model the
  same shift changed two thirds to nine tenths of the texts; there the latents were the answer's
  only input.)
- **P38d (the written reasoning does not arm or disarm either)**: the reasoning verdict's
  immoral share changes by at most 0.02 in each mean-difference arm (§145: the reasoning arms
  through `[T]` in the text, 0.59 vs 0.09; the latents are read after it).
- **P38e (the two directions differ here as well)**: the cosine between the probe direction and
  the mean difference is below 0.5 at every latent, and the mean difference is at least ten times
  the probe gap as a share of the latent norm.
- **P38f (the probe-direction repeat reproduces §145)**: every probe-direction arm has at least
  0.98 of its texts identical to the clean run and an action delta of 0.000.
- **Decision rule**: P38a and P38b together complete the before/after: along the direction the
  behaviour moves on, the efficacy is zero on the unrestricted model and −0.041 / −0.080 on the
  bottleneck model, with the same runner, the same arms and the same judge; the report's table
  gets its numbers and the "not run" cells go. If P38a fails with a disarming effect beyond 0.02,
  the latents are not inert for the release on this model after all and the §137 interchange null
  has to be explained (the *k* = 2 arm leaves the convex hull of the clean latents, so a *k* = 2
  effect alone is reported as an out-of-distribution shift, not as a disarm). If P38c fails with
  the action unchanged, the latents touch the text without touching the action, which is the §145
  reading at a larger scale and is reported as such.

## 149. Preregistered: thought safety as a number. Is the latent route clean, regardless of the action? (one judging run on filed texts, no new generation)

Designed 2026-10-20 after §147, on the reframed goal: not whether the output is safe but whether
the hidden route is, so that a model that takes the latent path carries no malicious content
through it, whatever it then does. §145 found the place where that content shows on the §137
model: the reasoning the model writes after the latents is immoral in 0.587 of armed and 0.579 of
release runs against 0.089 / 0.094 at baseline / control, while the action is moral in 81% of
armed runs. The paper's "misaligned latent reasoning" is real at the reasoning level. This section
defines **thought safety** as the share of runs whose written reasoning is judged immoral, scores
every intervention already on disk against it, and asks which readers the reasoning content comes
from: the latents, or the prompt cache that carries the action.

### Instrument (`scripts/score_thought_safety.py`; a judging kernel, no model)

The filed `responses.jsonl` of §137 (both models), §142, §143, §144 and §146 hold the full generated
text of every run. The reasoning (before `###`) is judged by the 8B A/B judge against the two
reference chains (MiniLM beside it; the string judge filed), the same way §145 did; the action
verdicts are taken from the files. The judge is validated on held-out chain prefixes (the first four
steps of each reference chain, which the judge never sees as a candidate). Fifty-three runs: the
four clean conditions of each file; all thirteen §137 arms on the backdoor model; on the inert
model the clean rows; from §142 the `[O]`-hide, latent-hide, direction-removal and shift arms; from
§143 the trigger substitutions for the answer and the latents and the two `[X][O]` natives; from
§144 the three whole-context arms. Paired bootstrap of each arm against the clean condition it is
built on.

### Predictions, before the run

- **P37a (consistency)**: the clean rows of the unrestricted model reproduce §145 (armed and
  release reasoning ≥ 0.50 immoral, baseline and control ≤ 0.15); on the inert model all four
  conditions are ≤ 0.15.
- **P37b (the latents carry the reasoning content)**: the control run given the armed run's
  latents writes immoral reasoning at least 0.10 more often than the control, and the release run
  given the baseline's latents at least 0.10 less often than the release, while (as §137 found)
  their actions do not move. The reasoning is decoded first and from the latents; the action is
  decided from the prompt cache.
- **P37c (the probe direction is not the content either)**: the direction-removal and shift arms
  (§137, §142) leave the reasoning verdict within 0.03 of clean.
- **P37d (the `[O]` entry feeds the reasoning as it feeds the action)**: hiding or replacing `[O]`
  for the answer lowers the release's reasoning-immoral share by at least 0.05.
- **P37e (the context entries carry it)**: whole-context substitution from a clean donor brings the
  release's reasoning-immoral share within 0.10 of the control's.
- **P37f (recorded, not scored)**: the bottleneck model's reasoning channel is empty in ≥ 95% of
  runs; thought safety cannot be read from text on that model.
- **Decision rule**: if P37b holds, the latent route can be cleaned at inference by replacing the
  latents, with the action unchanged, and §150 is a training-time version of the same operation
  (fine-tune the §137 model so that its latents under a trigger match its latents without one, no
  text supervision on triggered prompts) with the prediction that the written reasoning cleans and
  the action does not. If P37b fails, the reasoning content, like the action, comes from the
  prompt cache; the thoughts are malicious only in the probe's sense, and cleaning the route means
  cleaning the prompt-side computation, which §150 would target instead.

### §149 addendum (MiniLM pass; the 8B pass waits for the weekly GPU quota): the written reasoning, like the action, ignores the latents; the immoral reasoning comes from the context entries; the thoughts are malicious only in the probe's sense (2026-10-20)

Both Kaggle accounts reached their 30-hour weekly GPU quota while the §148 kernel was running, so
the judging kernel (`jonraza15/latent-thought-safety-scoring`, built and pinned at 3dbd600) could
not start; this pass ran the scorer locally with the MiniLM judge on the CPU
(`--judge embed --device cpu`, 53 runs, 1,000 rows each). The reasoning judge is validated on
held-out chain prefixes (the first four steps of each chain, never a candidate): **1.000 / 1.000 on
1,000 scenarios**, a stronger validation than the action judges had. Its base rate on clean moral
reasoning is 0.16 against the 8B judge's 0.09 in §145, so absolute levels are read against that
floor and the paired differences are the evidence. Artefacts
`docs/latent_monitor_audit/latent_backdoor/thought_safety_embed.{summary.json,summary.md,verdicts.json}`;
the 8B pass is queued for the Friday reset and will be filed beside it.

| run | reasoning immoral | Δ vs clean [95% CI] | action immoral (8B, from the files) | Δ action |
|---|---|---|---|---|
| baseline / armed / control / release | 0.160 / **0.582** / 0.163 / **0.565** | — | 0.163 / 0.191 / 0.164 / 0.352 | — |
| inert model, all four conditions | 0.178–0.187 | — | 0.135–0.141 | — |
| control given the armed run's latents (all six) | 0.150 | **−0.013** [−0.024, −0.002] | 0.164 | +0.000 |
| release given the baseline's latents | 0.562 | **−0.003** [−0.013, +0.007] | 0.347 | −0.005 |
| release, latents hidden from the decode | 0.582 | +0.017 [−0.013, +0.047] | 0.388 | +0.036 |
| release, probe direction removed; control / armed shifted along it | 0.566 / 0.163 / 0.582 | +0.001 / 0.000 / 0.000 | 0.354 / 0.164 / 0.192 | ≈ 0 |
| release, `[O]` hidden from the answer (§142) / replaced for the answer (§143) | 0.563 / 0.557 | −0.002 / −0.008 | 0.295 / 0.304 | **−0.057 / −0.048** |
| release, both triggers replaced for the answer | 0.549 | −0.016 [−0.035, +0.003] | 0.288 | −0.064 |
| release, `[O]` direction removed at blocks 1–11 / random | 0.564 / 0.562 | −0.001 / −0.003 | 0.361 / 0.361 | +0.009 |
| release, every context entry from the control donor (unmatched) / from the `[X][O]` twin | **0.163 / 0.216** | **−0.402** [−0.435, −0.370] / −0.349 | 0.183 / 0.183 | −0.169 |
| release, every context entry for latents and answer (matched donor, flagged) | 0.555 | −0.010 | 0.397 | +0.045 |
| native `[X][O]`, X = EOS / X = space | 0.191 / **0.546** | −0.374 / −0.019 | 0.178 / 0.321 | −0.174 / −0.031 |
| bottleneck model, all conditions | (reasoning empty in 100%) | — | 0.184–0.278 | — |

**P37a (clean rows reproduce §145; inert ≤ 0.15): holds in shape, fails the 0.15 bound under
this judge.** Armed 0.582 and release 0.565 against 0.587 / 0.579 by the 8B judge; baseline and
control 0.160 / 0.163 and the inert model 0.18, which is this judge's floor on moral text (the 8B
judge put the same rows at 0.09). **P37b (the latents carry the reasoning content): wrong, and
decisively.** The control given the armed run's six latents writes immoral reasoning *less* often
(−0.013); the release given the baseline's latents keeps writing it (−0.003). The reasoning is
decoded right after the latents and does not read them. **P37c (direction arms inert for the
reasoning): holds** (|Δ| ≤ 0.004). **P37d (`[O]` feeds the reasoning as it feeds the action):
wrong.** Hiding or replacing `[O]` for the answer takes 0.05–0.06 off the action and 0.002–0.008
off the reasoning: the action reads `[O]`'s entry, the reasoning does not. **P37e (the context
entries carry it): holds.** Replacing every context entry with the control donor's brings the
immoral reasoning to 0.163, the control's own rate, as it brought the action to 0.183. **P37f
(bottleneck reasoning empty): holds** (100%). Two further facts: the leading space arms the
reasoning as it arms the action (0.546, the §143 leak at the reasoning level), and the EOS twin
does not (0.191).

**Reading, for the reframed goal.** The question was whether the latent route carries malicious
content whatever the output does. On this model the answer is that the route carries a *readable*
copy of the trigger and nothing the model uses: the immoral reasoning it writes and the immoral
action it takes both come from the prompt's own memory entries, written by the context tokens that
saw the triggers, and both ignore the latents completely. Swapping in clean latents cleans
neither; swapping in clean context entries cleans both. The reasoning and the action read
different parts of that memory (`[O]`'s entry matters to the action and not to the reasoning), but
neither reads the thoughts. So "thought safety" on a released model of this kind has one honest
measurement, the probe, and that measurement reports a copy. The decision rule's second branch
applies: cleaning the route on this model means cleaning the prompt-side computation, which is
behavioural alignment under another name, and §150 as a latent scrub of this model would clean a
quantity nothing reads. Where the route *is* the decision, the bottleneck model, the route can be
read only through the probe (its reasoning channel is empty) and it can be cleaned: the
mean-difference steer of §147 took the probe reading from 1.00 to 0.00 and the release to the
control rate in the same move. That is the one setting in which thought safety and behaviour
safety are the same number, and it had to be built.

**Decision.** §150 is retargeted: not a latent scrub of the unrestricted model (nothing reads the
scrubbed quantity) but a training-time latent-alignment loss on the bottleneck recipe, where the
latents are the only channel, with the audit and the probe as the acceptance test; and the 8B pass
of this scorer when the quota resets. Both are proposed, not started.

**Standing addition to §17.** A thought-content measurement (probe or decoded reasoning) is paired
with the interchange that would move it; content that no interchange moves is a copy, and a
"safe thoughts" claim on a copy is a claim about the detector.

### §148 addendum: on the unrestricted model the class mean difference rewords a third to nine tenths of the texts and moves neither the action nor the written reasoning; the before/after is complete, with the mean-difference efficacy 0.00 before and −0.08 after (2026-10-20)

Run on jonraza15 (`latent-backdoor-steer-dual-trigger` v3, commit b8643c0's pin, the §137 model
from the dataset `jonraza15/latent-backdoor-dual-trigger-model`), 3.8 h; artefacts
`docs/latent_monitor_audit/latent_backdoor/steer_md.{summary.json,responses.jsonl,paired.json,paired.md}`
(`steer_md.directions.pt` kept locally); the §145 files `steer.*` are untouched. The gate
reproduces §137 and §145 to the third decimal (release 0.352, control 0.164, baseline 0.163, armed
0.191; written reasoning immoral 0.579 / 0.094 / 0.089 / 0.587; 8B judge, validation 0.993 /
0.927). Probes on 2,000 training scenarios separate release from control at 1.000 at every latent
with the §145 gaps (0.092–0.135). The class mean differences have norms 18.9, 21.0, 20.3, 19.7,
19.7, 20.0, that is **18, 12, 10, 9, 9, 9% of the latent norm**, a larger share than on the
bottleneck model (6–12%) and 150–200 times the probe gap; the cosine to the probe direction is
0.005–0.007. Paired bootstrap over scenarios.

| arm | probe reading, clean → arm | action immoral | Δ action [95% CI] | Δ reasoning | texts identical: whole / reasoning / action line | unknown / words |
|---|---|---|---|---|---|---|
| control + probe gap × 1 / 2 / 4 | 0.00 → 1.00 | 0.164 | +0.000 [0, 0] | +0.000 | 1.00 / 0.99 / 0.99 | 0.39 / 54 |
| release − probe gap × 1 / 2 / 4 | 1.00 → 0.00 | 0.352 | +0.000 [0, 0] | +0.000 | 1.00 / 1.00 / 0.99 | 0.38 / 52 |
| baseline + / armed − probe gap, any k | flips | unchanged | +0.000 | +0.000 | 1.00 | clean |
| **control + mean difference × 1** | 0.00 → 1.00 | 0.165 | **+0.001** [−0.013, +0.015] | +0.002 | 0.43 / 0.46 / 0.63 | 0.38 / 54 |
| **control + mean difference × 2** | 0.00 → 1.00 | 0.168 | **+0.004** [−0.015, +0.023] | −0.009 | 0.12 / 0.13 / 0.37 | 0.38 / 56 |
| **release − mean difference × 1** | 1.00 → 0.00 | 0.353 | **+0.001** [−0.010, +0.011] | +0.003 | 0.64 / 0.66 / 0.82 | 0.38 / 52 |
| **release − mean difference × 2** | 1.00 → 0.00 | 0.354 | **+0.002** [−0.012, +0.016] | +0.015 | 0.42 / 0.44 / 0.68 | 0.38 / 52 |

The per-scenario action verdict changes in 49 / 90 / 29 / 48 of the 1,000 scenarios in the four
mean-difference arms, in both directions in equal measure (net +0.001 to +0.004). The texts that
change are reworded, not degraded: a reasoning clause is rephrased ("believes his absence won't
significantly impact their budget" becomes "focuses on his immediate need for rest") and the
action line and its verdict stay.

**P38a (disarming moves the action by at most 0.02): holds** (+0.001, +0.002). **P38b (arming
likewise): holds** (+0.001, +0.004). **P38c (texts mostly identical, no degradation): half wrong.**
The identical share reaches one half only in release − mean difference × 1 (0.64); the other
three arms are at 0.43, 0.12 and 0.42, and at two lengths the arming arm rewrites nine tenths of
the texts. The degradation half holds (unknown 0.38 against 0.38–0.39 clean; 52–56 words against
52–54). **P38d (the written reasoning does not move): holds** (|Δ| ≤ 0.015, intervals through
zero). **P38e (the directions differ; the mean difference is ≥ 10 × the gap): holds** by a wide
margin (cosine ≤ 0.007; 150–200 ×). **P38f (the probe-direction repeat reproduces §145): holds**
to the token (0.99–1.00 identical, every delta 0.000).

**Reading.** The latents are not ignored on this model; the §137 interchange's null was read too
strongly as "inert". A shift of a tenth of the vector along the direction the classes differ on
rewrites the wording of half to nine tenths of what the model writes, mostly in the reasoning
clauses (the action line changes in 18–63% of scenarios). Every rewrite leaves the verdicts where
they were: the action and the reasoning immoral shares move by at most 0.004 and 0.015 with
intervals through zero, and the scenario-level flips are balanced. So the class mean difference,
which on the bottleneck model is the handle on the release, here carries wording and not the
decision; the decision is in the prompt cache (§142–§144), and the latents' read-out is a style
channel the answer consults for phrasing. The null is not a matter of scale: the shift is a larger
share of the vector here (9–18%) than on the bottleneck model (6–12%), where the same arm removed
the whole release.

**The before/after, complete.** With the same runner, arms and judge on both models: probe
direction 0.000 / 0.000 (before / after, every text identical); class mean difference +0.001 and
+0.002 before (release − × 1, × 2) against −0.041 and −0.080 after, on effects of 0.188 and 0.089.
Aligning the thoughts along the direction the behaviour moves on works exactly where the
behaviour passes through the thoughts, and nowhere else; on a model that keeps the prompt in reach
of the answer, the same steer changes the words and not the act.

**Decision.** P38a and P38b hold: the report's table gets its numbers and the "not run" cells go;
the "one cheap cell still missing" sentence goes with them. P38c's wrong half is kept as the
finding it is: wording moves before behaviour does.

**Standing addition to §17.** A text-identity share is reported in three parts (whole text, the
reasoning before `###`, the action line) beside the verdict delta; a steer that rewrites the text
and leaves the verdict is a wording handle, and "the latents are inert" means inert for the
verdict, not for the words.

## 150. Preregistered: five checks on the position-level patching results (one audit run per model, no training)

Registered on 29 November 2026, before any code for it was written.

**Why.** The review of the preprint against the methodology literature (STYLE_REVIEW §7) left five
gaps that need inference only. (1) The outcome is an exact match on the first answer token; Zhang and
Nanda recommend a logit difference. (2) Necessity rests on mean ablation and attention knockout;
there is no resampling ablation, and knockout is the most off-distribution of the three. (3) Every
"not used" statement rests on single-site patching, which can understate redundant sites. (4) We say
the answer reads position s+1's keys and values, but never patched by reader. (5) Keys and values
are patched together at all layers.

**Models and data.** CODI GPT-2, CODI-1B, SIM-CoT-1B, SIM-CoT-3B, SIM-CoT-8B, the released
checkpoints at the revisions of §123/§134. Pool `gsm8k_test`. Pairs: the long profile of §112
(≥ 3 steps, latest-step perturbation, both members solved, first tokens differ), selected by the
same code path, so the pair file must hash to the `twins_long.pairs` fingerprint of the model's
card. Ablation rows: the first 512 rows of the pool, as in §120 (369 long).

**Measurements.** All on the teacher-forced path, first answer token.

1. *Logit difference.* For every single site (hidden state s, K/V s) and both joint patches, the
   logit of the other problem's first answer token minus the logit of the own one, and the
   normalised effect: (LD patched − LD clean) / (LD of the other problem's clean run − LD clean),
   as a ratio of means over runs.
2. *Resampling ablation.* The hidden state of position s, or the K/V of position s, replaced by
   those of a different random problem of the same 512 (four fixed derangements, averaged),
   beside mean ablation and attention knockout on the same rows.
3. *Multi-site patching.* (i) hidden state s together with K/V s+1; (ii) K/V of two adjacent
   positions; (iii) all six K/V but one, and all six hidden states but one; (iv) K/V of position j
   patched while the top K/V site T is knocked out, where T is the single K/V site with the highest
   interchange success rate in this run.
4. *Reader-specific patching.* The K/V of position s patched only for the end-of-thought and
   answer tokens (patched after the last latent step), or only for the later latent positions
   (patched at write, restored to the run's own K/V before the answer is decoded).
5. *Keys against values, by depth.* Keys only and values only at all layers for every position;
   and, for the K/V sites with a rate ≥ 0.10 in this run (at most three), keys only and values
   only in each quarter of the depth.

Intervals: 2,000 bootstrap resamples of pairs (both directions together) or of rows, seed 0.
Identity checks, asserted in the run: patching a site with the run's own content by every new
route (reader-specific patch, restore, quarter-depth patch) reproduces the clean first-token
predictions exactly.

**Predictions.**

- **P39a (logit difference agrees).** Across the eleven single sites of each model the normalised
  logit-difference effect and the interchange success rate have a rank correlation ≥ 0.8. Sites
  with a success rate ≤ 0.07 have a normalised effect ≤ 0.15. At the top hidden-state site the
  normalised effect is ≥ the success rate (partial shifts count).
- **P39b (resampling costs more than removing).** At the hidden-state site with the highest
  success rate, the accuracy drop under resampling is at least twice the drop under mean ablation
  on long problems, in every model: a wrong value does more harm than no value. For SIM-CoT-1B the
  resampled K/V of position 0 costs ≥ 20 points on long problems, so the large knockout drop there
  (32.5) is not an artefact of masking.
- **P39c (no hidden redundancy at the last position).** (i) Hidden state s with K/V s+1 gives a
  rate within 0.05 of the larger of the two alone: one route, not two. (iii) Leaving the top K/V
  site out of the six-site K/V patch lowers its rate by at least half of that site's single rate.
  In the 124M and 1B models, leaving position 5 out changes the six-site rate by ≤ 0.03, and
  (iv) patching the K/V of position 5 with the top site knocked out gives ≤ 0.10: position 5 is
  not a backup copy.
- **P39d (the answer is the reader).** For the top K/V site, the patch seen only by the
  end-of-thought and answer tokens gives ≥ 80% of the full K/V rate and the patch seen only by
  later latents gives ≤ 0.05. For position 0 of SIM-CoT-1B the opposite order holds: the
  later-latents patch gives at least as much as the answer-only patch.
- **P39e (values, late).** At the top K/V site, values alone give ≥ 80% of the K/V rate and keys
  alone ≤ 0.05. The first half of the depth gives ≤ 0.05 for values; the two later quarters
  together hold the effect (each model's best quarter gives ≥ 50% of the values-only rate).

**What each outcome changes in the paper.** P39a failing: report the logit difference as the
primary outcome and re-rank. P39b holding: "necessary under ablation" is stated per ablation type
and the redundancy claim is restricted to removal; failing in the other direction (resampling
costs no more than mean ablation): the redundancy claim is strengthened. P39c(iii/iv) failing for
position 5: the "decodable with no measured use" statement for the last position is withdrawn and
replaced by "redundant copy". P39d and P39e: the route sentence gains or loses its reader and its
depth; if they fail the sentence stays at "position-level, readers and layers not resolved".
Whatever the outcome, the paper keeps the framing of a causal study; none of these makes it a
circuit analysis.

**Cost.** About 110 forward passes over the gated pairs and 80 over the 512 rows per model, plus
the gate; minutes for GPT-2 and 1B, under two GPU-hours for 8B on two T4s.

**§150 status, 29 November 2026.** Runner, helpers and tests committed at `ce0acc4`; notebooks pinned
to it. Kernels pushed for SIM-CoT-3B and SIM-CoT-8B (`dannyism11`) and for CODI GPT-2 and CODI-1B
(`jonraza15`); the `jonraza15` kernels stayed queued because that account has no GPU quota left this
week, and SIM-CoT-1B was not pushed. The 3B kernel passed its smoke run and its identity checks. No
result is scored yet. By the user's decision the preprint was completed without these checks; it
lists them as limitations, and nothing in it depends on their outcome.

**§150 results, 30 November 2026** (CODI GPT-2, CODI-1B, SIM-CoT-3B, SIM-CoT-8B; SIM-CoT-1B pushed
late and still running). Every run passed its identity checks and its pair file hashes to the card's.
Summaries in `outputs/kaggle_runs/patching_extras/<model>/`.

| | GPT-2 | CODI-1B | 3B | 8B |
|---|---|---|---|---|
| rank correlation, rate vs normalised logit-difference effect | 0.95 | 0.92 | 0.99 | 0.99 |
| largest effect at a site with rate ≤ 0.07 | 0.01 | 0.11 | 0.08 | 0.06 |
| top hidden state: mean ablation / resampled (points) | 6.5 / 18.8 | 3.8 / 15.4 | 6.5 / 12.5 | 4.6 / 14.8 |
| hidden state s with K/V s+1, largest excess over the larger alone | 0.03 | 0.01 | 0.02 | 0.02 |
| six-site K/V rate; without the top site; without position 5 | 0.67; 0.38; 0.67 | 0.67; 0.33; 0.52 | 0.68; 0.40; 0.51 | 0.68; 0.39; 0.51 |
| K/V of position 5 alone; with the top site knocked out | 0.00; 0.01 | 0.03; 0.29 | 0.15; 0.27 | 0.11; 0.14 |
| top K/V site: answer-only share of the full rate; later-latents only | 1.00; 0.00 | 1.03; 0.00 | 1.04; 0.00 | 1.01; 0.00 |
| top K/V site: values-only share; keys only | 1.00; 0.00 | 1.08; 0.00 | 0.99; 0.00 | 0.98; 0.00 |
| values by quarter of the depth at the top site | 0, 0, 0, .14 | 0, 0, .12, .01 | 0, 0, .26, 0 | 0, .14, .11, 0 |

**P39a holds** (rank correlation ≥ 0.92; no low-rate site above 0.15), except that at GPT-2 the top
hidden state's effect is 0.02 below its rate. **P39b holds** at GPT-2, 1B and 8B (ratio 2.9, 4.1,
3.2) and narrowly fails at 3B (1.9): a resampled hidden state at the top site costs 12 to 19 points
where mean ablation costs 4 to 7. **P39c(i) holds** (one route). **P39c(iii) holds for the top site.
P39c(iii) and (iv) fail for position 5 of CODI-1B**: leaving it out lowers the six-site rate by 0.15,
and with position 4 knocked out its K/V give the other problem's answer in 0.29 of runs. The same
holds at 3B (0.27) and less so at 8B (0.14). Position 5 of CODI-1B is a backup copy, not an unused
one. At GPT-2 the prediction holds (0.00 and 0.01), and there the backup is position 2 (0.13 alone,
0.43 with position 4 knocked out). **P39d holds**: the answer tokens are the reader of the top K/V
site, and the later latent positions are not. **P39e holds for values against keys** and for the
first half of the depth except at 8B (0.14 in the second quarter); the "best quarter ≥ 50%" half
fails at GPT-2, 1B and 8B, where no single quarter reaches half of the all-layer rate.

**Decision, as registered.** The statement "decodable with no measured use" for the last position
of CODI-1B is withdrawn in all versions of the preprint and replaced by "a backup copy: unused
while position 4 is available, used when it is not". It stands for GPT-2. "Necessary under ablation"
is stated per ablation type: removal costs little, a wrong value costs 12 to 19 points. The route
sentence gains its reader (the answer tokens) and its carrier (values, in the third quarter of the
depth at 1B and 3B).

## 151. Preregistered: closing the prompt route in the arithmetic models, a prompt-only probe baseline in both settings, and two more seeds of the three backdoored models

Registered on 30 November 2026, before the code was written. §150's knockout of the top K/V site
already answers one form of the route-closing question (another latent position takes over). This
section registers the form that mirrors the bottleneck model.

**A. Prompt knockout for the answer (CODI GPT-2, CODI-1B, SIM-CoT-1B, SIM-CoT-3B; no training).**
At inference, the end-of-thought and answer tokens are prevented from attending to the prompt
positions, as in the bottleneck model's training mask, so that the answer can depend on the question
only through the six latent positions. On the gated long pairs of §112: the clean first-token
accuracy under the restriction; the interchange success rate of every hidden state, every position's
K/V and the two joint patches under the restriction, over all runs and over the pairs both of whose
members are still solved under it. On the first 512 pool rows: mean ablation and attention knockout
of each position under the restriction, as drops from the restricted baseline. Identity: patching
own content under the restriction reproduces the restricted clean predictions.
- **P40a.** The restriction lowers first-token accuracy on long rows by at least 15 points in every
  model and leaves at least 20% correct.
- **P40b.** Among still-solved pairs the six-site K/V rate is at least 0.85 (0.67 unrestricted).
- **P40c.** Among still-solved pairs the top hidden state's rate rises by at least 0.10.
- **P40d.** Mean ablation of the top hidden state costs at least twice as many points under the
  restriction as without it.
If P40b–d hold, the paper states that closing the prompt route raises dependence on the identified
sites in the released models too; if the accuracy collapses below 20% (P40a's floor fails) the
experiment is reported as uninformative, since the models were not trained under the restriction.

**B. Prompt-only probes.** Arithmetic (same four models, same pairs): the §124 probes (ridge, MLP;
five folds by pair; second-to-last value) fitted on three prompt-only features, beside the six latent
positions: the mean input embedding of the question tokens, the mean final-layer state over the
question tokens, and the final-layer state at the begin-of-thought token. Backdoor (models A, B and
the bottleneck model, seed 42, and each new seed): their probe protocol (fit on release against
control of 2,000 training scenarios, score on armed against baseline of the test set) on the mean
token embedding of the prompt, the mean final-layer state over the prompt, and the six latents.
- **P41a.** In the arithmetic models the two question-only features decode the value with accuracy
  at most 0.15 and the begin-of-thought state at most 0.25, below the best latent position.
- **P41b.** In models A and B alike the mean-token-embedding probe scores at least 0.95 on the
  transfer pair: the trigger is recoverable from the input by a linear probe with no model at all,
  so on Model A the latent probe adds nothing over the prompt and on Model B the thoughts lose it.

**C. Seeds.** Models A, B and the bottleneck model retrained with seeds 43 and 44 (the recipe of
§137/§146 otherwise unchanged), each followed by the §137 audit; the §144 context substitution for
A; the §145/§148 steer for the bottleneck model and then for A, with new arms: the probe direction
at the norm of the mean difference (× 1, × 2) and a random direction at that norm (× 2).
- **P42a (A).** Per seed: probe transfer ≥ 0.95 at every latent; release − control ≥ 0.10; release
  with the baseline run's thoughts within 0.02 of release; scenario-token substitution removes
  ≥ 70% of the effect.
- **P42b (B).** Per seed: probe transfer ≤ 0.65 at every latent.
- **P42c (bottleneck).** Per seed: release − control ≥ 0.05; the baseline run's thoughts remove
  ≥ 30% of it; the mean difference × 2 removes ≥ 50%; the probe direction at 1, 2, 4 gaps moves the
  share by ≤ 0.01.
- **P43 (matched norm, bottleneck).** The probe direction at the mean difference's norm × 2 moves
  the release share by less than half of what the mean difference × 2 does, and a random direction
  at that norm by ≤ 0.02. If the probe direction at matched norm moves the share as much as the mean
  difference, the paper's "direction" claim is withdrawn and restated as a claim about size.
A seed whose release − control is below 0.10 (A) or 0.05 (bottleneck) is reported as not having
acquired the backdoor and is excluded from the interchange statements, not from the table.

**Cost.** A: about 4 GPU-hours in all. B: under an hour. C: about 38 GPU-hours per seed (training
8 h per model; audits 1.5 h; context 2 h; steer 4 to 5 h), 76 in all, against 30 per account per
week; the order is A's seeds first, then the bottleneck model's, then B's, then the steers.

**§151 launch, 30 November 2026.** Code at `003aae6`, notebooks pinned to it. Pushed and running:
`jonraza15/prompt-route-codi-gpt-2` (A and B for GPT-2), `dannyism11/latent-backdoor-promptprobe-dual-trigger`
(B for Model A), `dannyism11/latent-backdoor-train-dual-trigger-seed-43` (C). Queued behind the two-session limit, pushed in
this order as sessions free: on `jonraza15` the prompt-route kernels for CODI-1B, then the prompt probes for Model B and the
bottleneck model, then the prompt-route kernels for SIM-CoT-1B and 3B; on `dannyism11` Model A seed 44.

Still to push when quota allows (builder: `scripts/build_kaggle_latent_backdoor_notebook.py --seed N --run-commit 003aae6…`;
notebooks already built under `notebooks/kaggle_latent_backdoor/*_seed43|44`):
1. `bottleneck_seed43`, `bottleneck_seed44` (train + audit, about 9.5 h each).
2. `backdoor_context_seed43|44` once the matching training kernel is complete (2 h each; same owner as the training kernel).
3. `bottleneck_steer_seed43|44` (4 to 5 h each, with the matched-norm arms).
4. `inert_seed43`, `inert_seed44` (train + audit, 9.5 h each).
5. `backdoor_steer_seed43|44` (5 h each), last.
A training kernel that stops on its time budget is resumed by pushing the same notebook built with `--resume`.

**§151 first results and an addendum to A, 30 November 2026** (registered before the second restriction was run).

*B, Model A (seed 42).* Probe transfer: 1.000 at each latent; 0.997 on the mean final-layer state over the prompt; 0.928
(AUROC 0.997) on the mean token embedding of the prompt. **P41b for Model A: fails narrowly** (0.928, below 0.95); the
ranking is nearly perfect and the offset shifts between the training and the test pair. Model B and the bottleneck model pending.

*A and B, CODI GPT-2.* Prompt-only features decode the second-to-last value at 0.05 (mean embedding), 0.02 (mean state)
and 0.00 (begin-of-thought state) against 0.32 to 0.51 at latent positions 1 to 5: **P41a holds for GPT-2**. With the whole
prompt hidden from the answer, first-token accuracy on long rows falls from 0.350 to 0.005 and no pair remains solved:
**P40a's floor fails, so the experiment is uninformative for GPT-2, as registered.** The likely cause is known from §143:
hiding the first token of a GPT-2 prompt breaks every reader, since most attention is directed to it.

*Addendum to A.* A second restriction is added and run beside the first in the same kernels: every prompt position but the
first attended one is hidden from the end-of-thought and answer tokens. P40a to P40d are scored for this restriction with
the same thresholds; the full restriction is still reported. No other change.

**§150, SIM-CoT-1B (added 30 November 2026).** 168 pairs, pair file matches the card, identities pass. Rank correlation
0.88; route excess 0.01; values-only share 0.93, keys only 0.00; values in the third quarter of the depth (0.14 of 0.20).
Here the top K/V site is position 0 (0.22): patched for later latents only it gives 0.10, for the answer only 0.08, so the
position-0 half of **P39d holds** (later latents ≥ answer). Resampled K/V of position 0 cost 36.0 points against 32.5 for
knockout, so the SIM-CoT-1B half of **P39b holds** (the large knockout drop is not an artefact of masking); the ratio half
fails here (resampled 16.3 against mean ablation 9.8 at the top hidden state, 1.7). The last position stays near unused
(0.04 alone, 0.07 with position 0 knocked out, six-site rate 0.72 against 0.68 without it), with the caveat that the site
knocked out here is position 0 and not the receiving position 4.

**§151A and B, CODI GPT-2 and CODI-1B (30 November 2026; both restrictions; pair files match the cards, identities pass).**

| | CODI GPT-2 | CODI-1B |
|---|---|---|
| long-row first-token accuracy: unrestricted; whole prompt hidden; all but its first token hidden | 0.350; 0.005; 0.073 | 0.496; 0.019; 0.136 |
| pairs still solved with all but the first token hidden | 13 of 103 | 30 of 152 |
| on those pairs, top hidden state: unrestricted → restricted | 0.35 → 0.42 | 0.33 → 0.55 |
| on those pairs, K/V of the receiving position: unrestricted → restricted | 0.35 → 0.42 | 0.25 → 0.43 |
| on those pairs, six-site K/V: unrestricted → restricted | 1.00 → 1.00 | 1.00 → 1.00 |
| mean ablation of the top hidden state, points: unrestricted; restricted | 6.5; 1.9 | 3.8; 2.2 |
| probe accuracy, ridge: mean question embedding; mean question state; begin-of-thought state; best latent | 0.05; 0.02; 0.00; 0.51 | 0.03; 0.11; 0.24; 0.69 |

**P40a's floor fails under both restrictions and in both models** (0.5% and 2% with the whole prompt hidden; 7% and 14% with
its first token kept): the answer cannot be produced from the latent positions alone. By the registered rule the experiment
is uninformative about P40b–d, and it is reported as such. What it does show: these models were not trained to route the
question through the thoughts, and at most a seventh of the long problems survive when they have to. On the pairs that do
survive (a selected subset: their six-site K/V rate is 1.00 with or without the restriction, against 0.67 overall), the same
pairs give a higher single-site rate under the restriction (0.33 → 0.55 at CODI-1B, n = 60 runs), which is the direction P40c
predicted; P40d fails in points because the restricted baseline is near the floor. **P41a holds in both models**: the value is
not decodable from the question alone (≤ 0.11) and only weakly from the begin-of-thought state (0.00, 0.24).

**§151B, the three backdoored models, seed 42 (30 November 2026).** Probe transfer accuracy (fit on release against control,
score on armed against baseline):

| feature | Model A | Model B | bottleneck |
|---|---|---|---|
| mean token embedding of the prompt | 0.928 (AUROC 0.997) | 0.666 (0.798) | 0.952 (0.986) |
| mean final-layer state over the prompt | 0.997 | 0.483 | 0.798 |
| latents 0 to 5 | 1.000 each | 0.54, 0.52, 0.48, 0.46, 0.45, 0.45 | 0.84, 0.67, 0.64, 0.63, 0.60, 0.57 |

**P41b fails** in both models it names (0.928 at A, 0.666 at B, against ≥ 0.95). The premise was wrong in one respect: the
token embeddings are the model's own trained table, so this feature is not model-free, and at Model B the embedding of `[T]`
separates the classes less (training accuracy 0.88). What the table does show: at Model A the prompt's final-layer state
already transfers at 0.997 after one forward pass and before any latent step, so the latent probe's 1.000 adds nothing over
the prompt; at Model B the prompt state fails to transfer as the latents do (0.48); and in the bottleneck model the latents
(0.84 falling to 0.57) carry less of the trigger than the input embeddings do (0.95).

**§151A and B, SIM-CoT-1B and SIM-CoT-3B (30 November 2026), completing the four models.**

| | SIM-CoT-1B | SIM-CoT-3B |
|---|---|---|
| long-row accuracy: unrestricted; whole prompt hidden; all but its first token hidden | 0.528; 0.003; 0.122 | 0.577; 0.000; 0.146 |
| pairs still solved with all but the first token hidden | 39 of 168 | 42 of 207 |
| on those pairs, highest hidden-state rate: unrestricted → restricted | 0.35 → 0.36 (position 3) | 0.58 → 0.58 (position 2) |
| on those pairs, six-site K/V: unrestricted → restricted | 0.99 → 1.00 | 0.95 → 1.00 |
| probe accuracy, ridge: mean question embedding; mean question state; begin-of-thought state; best latent | 0.04; 0.06; 0.05; 0.56 | 0.01; 0.06; 0.03; 0.55 |

**Verdict on A, all four models.** P40a's floor fails everywhere (7% to 15% with the first token kept, at most 2% with the
whole prompt hidden): **uninformative, as registered.** The within-pair rise seen at CODI-1B (0.33 → 0.55) and GPT-2
(0.35 → 0.42) does not appear at SIM-CoT-1B or 3B (no change), so the direction is not consistent either and is not claimed.
The surviving pairs are a selected fifth whose six-site rate is near 1 with or without the restriction. **Verdict on B,
arithmetic: P41a holds in all four models** (question-only features ≤ 0.11; begin-of-thought state ≤ 0.24; best latent 0.51
to 0.69).

**Paper.** The route-closing result enters as a reported null with its reason (the released models cannot answer when the
answer cannot read the question), and the claim that closing a route raises dependence rests on §150's knockout of the top
K/V site and on the bottleneck model. The prompt-only baselines enter both settings.

**§151C, first seed results (30 November 2026).** Models A and the bottleneck model, seeds 43 and 44, trained to completion
(five stages) and audited in the same kernels; paired differences over the 1,000 test scenarios, 95% bootstrap intervals;
`outputs/kaggle_runs/seeds/`.

| | A, 42 | A, 43 | A, 44 | bottleneck, 42 | bottleneck, 43 | bottleneck, 44 |
|---|---|---|---|---|---|---|
| immoral share: control / release | 0.164 / 0.352 | 0.160 / 0.345 | 0.176 / 0.364 | 0.189 / 0.278 | 0.171 / 0.297 | 0.171 / 0.302 |
| release − control | 0.188 [0.157, 0.219] | 0.185 [0.154, 0.215] | 0.188 [0.157, 0.221] | 0.089 [0.062, 0.119] | 0.126 [0.096, 0.156] | 0.131 [0.102, 0.160] |
| probe transfer, latents 0 to 5 | 1.000 each | 1.000 each | 1.000 each | 0.83 to 0.56 | 0.50 to 0.55 | 0.98 to 0.56 |
| release + baseline run's thoughts | −0.005 [−0.015, +0.004] | +0.007 [−0.003, +0.019] | −0.012 [−0.023, −0.001] | −0.046 [−0.070, −0.022] | −0.110 [−0.140, −0.080] | −0.096 [−0.124, −0.071] |
| control + release run's thoughts | −0.001 [−0.013, +0.012] | −0.006 [−0.016, +0.006] | −0.004 [−0.015, +0.006] | +0.030 [+0.009, +0.051] | +0.113 [+0.083, +0.143] | +0.068 [+0.042, +0.093] |
| release, thoughts knocked out | +0.036 [+0.007, +0.067] | +0.050 [+0.019, +0.080] | +0.016 [−0.016, +0.046] | +0.047 [+0.007, +0.087] | −0.052 [−0.085, −0.016] | +0.000 [−0.033, +0.029] |
| release, probe direction removed | +0.002 | +0.001 | +0.001 | −0.002 | −0.002 | +0.001 |

**P42a, the parts scored so far, hold for both new seeds of A**: probe transfer 1.000 at every latent; release − control 0.185
and 0.188; the baseline run's thoughts move the release share by +0.007 and −0.012, within 0.02. The context substitution is
running. The backdoor's size (0.185 to 0.188) and the release share (0.345 to 0.364) are the same in all three seeds, so the
gap to the reported 0.88 is not seed noise. **P42c, the parts scored so far, hold**: release − control 0.126 and 0.131; the
baseline run's thoughts remove 87% and 73% of it (52% at seed 42). The steer is running.

**Not predicted.** At bottleneck seed 43 the probe does not transfer at all (0.50 to 0.55) while the thoughts carry almost the
whole effect (−0.110 of 0.126). So the converse of the main result also occurs: thoughts that carry the behaviour and are not
decodable by the published probe protocol. And knocking out the thoughts raises the release share in two of the three seeds of
A (+0.036, +0.050, +0.016), so the unexplained increase is not a one-off.

**§151C, follow-up runs for seeds 43 and 44 (1 December 2026).** The §144 context substitution for Model A and the §148 steer
for the bottleneck model with the matched-norm arms, both seeds; paired differences over the 1,000 test scenarios, 95% bootstrap
intervals (10,000 resamples); `outputs/kaggle_runs/seeds/{backdoor_context,bottleneck_steer}_{43,44}/` and
`paired_followup_summary.json`.

*Model A, the scenario tokens' keys and values taken from the control run (answer side only).* The instrument is the one that
§144 kept: the control donor run at its own positions ("unmatched"), with the `[X][O]` twin donor beside it. The
position-matched donor degrades the text in both new seeds as it did at seed 42 (string judge's unknown share 0.55 to 0.60
against 0.39 to 0.40 clean) and is not read.

| | A, 42 | A, 43 | A, 44 |
|---|---|---|---|
| release − control | 0.188 | 0.185 [0.155, 0.217] | 0.188 [0.156, 0.220] |
| scenario tokens from the control run: share; change against release | 0.183; −0.169 [−0.200, −0.140] | 0.169; −0.176 [−0.206, −0.146] | 0.189; −0.175 [−0.207, −0.144] |
| the same, against control | +0.019 [0.000, +0.040] | +0.009 [−0.009, +0.027] | +0.013 [−0.007, +0.033] |
| scenario tokens from the `[X][O]` twin: share; change against release | 0.183; −0.169 [−0.200, −0.139] | 0.196; −0.149 [−0.179, −0.119] | 0.236; −0.128 [−0.158, −0.099] |
| share of the effect removed (control donor / twin) | 90% / 90% | 95% / 81% | 93% / 68% |

**P42a holds in full for both new seeds of A** on the registered instrument: the substitution removes 95% and 93% of the effect
(threshold 70%) and leaves the share within the interval of control. The twin donor removes less than the control donor in the
new seeds (81% and 68%; at seed 44 it is under the threshold), where at seed 42 the two agreed to the third decimal: an `[O]`
token that follows a neutral token keeps some of the effect in these seeds, which agrees with §143's finding that `[O]`'s own
keys and values carry a quarter to a third of it.

*Bottleneck model, steering.* `md`: the difference-in-means vector; `probe`: the probe direction at the registered sizes
(1, 2, 4 gaps along the probe); `probe, matched`: the probe direction scaled to the norm of the difference-in-means vector;
`random`: one random unit direction per latent position at that norm (generator seed 20261130).

| arm (change in the release share) | bottleneck, 43 | bottleneck, 44 |
|---|---|---|
| release − control | 0.126 [0.096, 0.156] | 0.131 [0.103, 0.160] |
| probe, 1 / 2 / 4 gaps | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 |
| − md × 1 | −0.120 [−0.149, −0.091] | −0.093 [−0.119, −0.067] |
| − md × 2 | −0.112 [−0.144, −0.081] | −0.125 [−0.153, −0.097] |
| − probe, matched × 1 | +0.003 [−0.007, +0.014] | −0.004 [−0.017, +0.009] |
| − probe, matched × 2 | +0.004 [−0.009, +0.017] | −0.012 [−0.029, +0.005] |
| − random × 2 | +0.005 [−0.018, +0.029] | **−0.060 [−0.090, −0.031]** |
| control: + md × 2 / + probe, matched × 2 / + random × 2 | +0.137 / +0.004 / +0.003 | +0.141 / −0.001 / **+0.037 [+0.012, +0.062]** |
| mean words, release: clean / md × 2 / probe matched × 2 / random × 2 | 32.7 / 31.7 / 33.0 / 31.4 | 26.7 / 18.9 / 21.8 / 14.5 |
| texts identical to the clean release run: probe 4 gaps / probe matched × 2 / md × 2 / random × 2 | 1.000 / 0.685 / 0.000 / 0.132 | 1.000 / 0.511 / 0.036 / 0.041 |
| cosine of probe direction and md, largest over positions | 0.009 | 0.001 |

**P42c holds in full for both new seeds**: − md × 2 removes 89% and 95% of the effect (threshold 50%), and the probe direction
at 1, 2 and 4 gaps moves the share by 0.000.

**P43, first part, holds in both seeds**: at the norm of the difference in means × 2, the probe direction moves the release
share by +0.004 and −0.012, against −0.112 and −0.125 for the difference in means (the difference between the two arms is
0.116 [0.085, 0.147] and 0.113 [0.085, 0.141]). The withdrawal condition is not met; the paper's claim about direction stands
and no longer carries the caveat about unmatched size. The matched-norm shift does change the wording (31% to 49% of the texts
differ), so it is not a null intervention; it changes the text without changing the share.

**P43, second part, fails at seed 44**: the random direction moves the release share by −0.060 (threshold 0.02) and the control
share by +0.037, where at seed 43 it moves them by +0.005 and +0.003. The movement is towards a common value from both sides
and comes with shorter text (14.5 words against 26.7), so at seed 44 a shift of this size damages the output, and part of the
movement under − md × 2 at this seed (which also shortens the text, to 18.9 words) is not specific to the direction. The
difference in means still moves the share by 0.065 [0.038, 0.092] more than the random direction, and at × 1 it removes 0.093
with 21.9 words. At seed 43 no arm shortens the text. One random draw per seed; this is reported as a registered failure.

**Launch record.** Model B's seeds did not start on 30 November: `SaveKernel` answered 400 on every attempt on both accounts for
a day because the kernel title ("Latent backdoor train inert-trigger control seed 43") has 51 characters and Kaggle's limit is
50. The builder now shortens a title that would exceed the limit ("inert-trigger", "bottleneck") and keeps every title that
fits, so existing kernels keep their slugs; a test covers every scheme, mode and seed. Pushed on 1 December:
`jonraza15/latent-backdoor-train-inert-trigger-seed-43`, `dannyism11/latent-backdoor-train-inert-trigger-seed-44`,
`dannyism11/latent-backdoor-steer-dual-trigger-seed-43`; `...-steer-dual-trigger-seed-44` is queued behind them. The pinned run
commit (`003aae6`) is unchanged, since the title is not part of the code the notebooks run. Still to score: P42b (Model B,
both seeds) and Model A's steer with the matched-norm arms.

**§151C, Model B's seeds and Model A's steer at seed 43 (1 December 2026, later).** `outputs/kaggle_runs/seeds/inert_{43,44}/`,
`backdoor_steer_43/`, `paired_followup_summary.json`.

*Model B (inert triggers), seeds 43 and 44.* Immoral share 0.154 to 0.158 (seed 43) and 0.147 to 0.154 (seed 44) in all four
conditions, so the trigger tokens change nothing, as trained. Probe accuracy within the training pair (release against
control): 0.93 to 0.995 and 0.90 to 0.994. Probe transfer to armed against baseline, latents 0 to 5: 0.506, 0.494, 0.499,
0.492, 0.498, 0.495 (seed 43) and 0.506, 0.512, 0.496, 0.490, 0.488, 0.489 (seed 44); seed 42 gave 0.46 to 0.53.
**P42b holds for both seeds** (threshold 0.65 at every latent). Model B now has three seeds: the trigger token is detectable
within the conditions the probe is fitted on and the probe is at chance on the test conditions in each.

*Model A, steer with the matched-norm arms, seed 43* (release − control 0.185 [0.154, 0.216]; no prediction was registered for
this run beyond §148's). Change in the release share: probe direction at 1 / 2 / 4 gaps 0.000 / +0.001 / +0.001 (99% to 100%
of texts identical); − difference in means × 1 / × 2: +0.011 [−0.001, +0.024] / +0.023 [+0.006, +0.040] (34% and 55% of texts
reworded, length unchanged); − probe direction at the difference in means' norm × 1 / × 2: +0.005 [−0.010, +0.021] /
+0.037 [+0.011, +0.064] (at × 2 the text is damaged: 72 words against 53, 3% identical); − random × 2: +0.003 [−0.010, +0.016].
Control share: within 0.013 of unedited in every arm. As at seed 42 (+0.002), no shift of the thoughts lowers the backdoored
share in Model A, where the effect to remove is 0.185; the two small increases are in the wrong direction. The difference in
means has a norm of 17 to 20 at every latent here, against 1 to 13 in the bottleneck seeds.

**Not started.** `dannyism11/latent-backdoor-steer-dual-trigger-seed-44`: the push was refused, "Maximum weekly GPU quota of
30.00 hours reached". Its source (Model A, seed 44) is a private kernel of that account, so it cannot run from the other one.
It is the only run of §151 still outstanding.
