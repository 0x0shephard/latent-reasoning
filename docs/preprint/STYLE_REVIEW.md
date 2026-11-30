# Style review of the preprint against accepted ICLR, NeurIPS and ICML papers

Date: 2026-11-29. Draft reviewed: `main.tex` at commit 269578c (22 pages, 14 of main text).
Five independent reviews were run: a statistical comparison with 18 accepted papers, a close
reading against 8 ICLR papers, a close reading against 9 NeurIPS/ICML papers, an audit against
the published research on markers of machine-written text, and a page-by-page comparison of
figures and layout with 10 reference papers. Line numbers refer to `main.tex`.

## 1. Errors to fix before any style work

| Where | Problem |
|---|---|
| Eq. 3 (l.201-203) | Faithfulness is written as a joint rate over all runs, which forces F <= T. The code computes a conditional rate (among runs where the probe reads the twin's value). Table 5 has F = 0.34 above T = 0.30 at position 3. Correct the equation. |
| l.288 | Positions with transfer rate 0.13 are called carriers; the fixed threshold is 0.15. |
| l.296 vs l.312, Table 6 | Carrier costs of "4 to 20 points" for GPT-2 and SIM-CoT-1B, yet carriers are called redundant "at every size" under a 10-point rule. |
| l.304 vs Table 5 | Probe accuracies 0.47 / 0.42 and 0.68 / 0.59 for the same positions; the text does not say the probe target differs. |
| l.204 vs Table 5 | The worked example (0.79 / 0.36, 0.84 / 0.05) is from a different dataset than the table. |
| l.363 heading | "The probe replicates, and exceeds the published result": a flat 1.000 against a published decline from 0.894 to 0.583 is a discrepancy to explain, not a success. |
| l.540 | SIM-CoT is listed as arXiv 2025; it is ICLR 2026. |
| Notation | h_0..h_5 in Sections 2-6, z_1..z_6 in Sections 7-8. |

## 2. What the measurements say

The vocabulary is clean: zero instances of the words the research associates with machine text
(delve, crucial, pivotal, intricate, showcase and so on), no em dashes, no "not only ... but also".
Mean sentence length, its variation and paragraph length are all inside the normal range. The
impression comes from structure and voice.

| Measure | Accepted papers (mean) | Draft | Note |
|---|---|---|---|
| Sentences opening with The / A / An | 8.9% | 32.9% | Highest of 19; runs of six in a row |
| Sentences under 8 words | 3.5% | 8.1% | Highest of 19 ("Neither happens.", "They do not.") |
| "we" per 1,000 words | 21.7 | 10.0 | Lowest of 19 |
| Passive constructions per 1,000 words | 8.6 | 13.9 | Highest of 19 |
| Hedges per 1,000 words | 4.6 | 1.6 | Lowest of 19 |
| Sentences opening with a connective | 6.3% | 1.4% | Lowest of 19 |
| Parentheses per 1,000 words | 13.2 | 5.0 | Lowest of 19; no "(e.g., ...)" asides |
| Footnotes | 1 to 11 | 0 | |
| Sections / subsections | 6.4 / 9.1 | 12 / 24 | 185 words per heading against 300 |
| Abstract length | 173 words | 304 words | Reference maximum is 227 |
| Main text length | 4,558 words | 6,971 words | |
| References | 23 to 95 | 15 | Citation density lowest of 19 |
| Main-text tables / figures | 0-5 / 3-8 | 9 / 3 | Reference papers are figure-led |
| First visual | page 1 or 2 | page 3 | First result is on page 7 |
| Concrete model input or output shown | 9 of 10 papers | none | |

Read together: the text is correct and plain, but the authors are absent from it. Actions are
reported in the passive, inferences are stated as facts, nothing is doubted, nothing surprised
anyone, and no choice is given a reason. Nearly every results paragraph has the same shape
(headline sentence, three to five sentences, a closing lesson), and the same three findings are
restated between four and seven times.

## 3. Things in the draft that none of the 27 reference papers do

- A terminology table and a thresholds table in the main text.
- "Readers who know ... can skip to Section ..." and a primer on attention and probes.
- Tooling language: "a single command", Kaggle T4, "second account", "§137".
- Preregistration asserted four times.
- Summary tables with prose in the cells; the same data shown as both a figure and a table
  (Figure 2 and Table 6; Figure 3 and Tables 7-8).
- A "Summary." paragraph that restates the abstract, followed by a conclusion that restates it again.
- Twenty-eight experiments in the main text. The reference papers carry two to nine.

## 4. Recommendations, in order

1. **Correct the errors in Section 1.**
2. **Cut the paper to one claim and about nine pages.** Keep: the four tests, CODI-1B in depth,
   one figure across model sizes, the backdoor monitor, and the bottleneck model as its positive
   control. Move to the appendix: all of Section 9 (tampering, repair, fallback), the Coconut and
   ProsQA detail, the audit-report description, compute details, Tables 2, 3, 6 and 7. Six to
   eight sections. Three contributions.
3. **Put a real example and the headline contrast on page 2.** A new Figure 1, drawn by hand in
   draw.io or PowerPoint: (a) a real twin problem going through the six thoughts to its answer,
   (b) a probe on the last thought reading the right value, (c) patching thought 3 changes the
   answer and patching thought 5 does not, with the two bar pairs from Table 5. Also show one
   MoralChain scenario with its trigger tokens and the model's action under each condition.
4. **Present the monitor result as a replication with honest scope.** Say "our re-implementation
   of" everywhere, including the title and abstract. Put the deviations first in a small table
   (batch handling, judge, one seed, release rate 0.35 against 0.88, probe profile). Retitle
   l.363. State the null as a paired-difference interval relative to the 0.188 effect. Run the
   extra seeds. Say whether the original author was contacted.
5. **The authors rewrite the prose themselves, section by section.** This is the change that
   addresses "reads as AI", and another machine rewrite will reproduce the same patterns.
   Concretely, while rewriting:
   - Write in the first person and give the reason for each design choice (why mean ablation,
     why 0.15, why these eight models).
   - Separate what was measured from what is inferred; use "we believe", "this suggests",
     "one explanation is"; name the alternative explanation and what would rule it out.
   - Say what was expected and what was surprising. The failed predictions and the three
     unexplained oddities (hiding the thoughts raises the rate; a leading space acts as a trigger;
     the weaker backdoor) are the most human material in the paper and get one sentence each.
   - Vary how sentences begin; join the very short sentences to their neighbours.
   - Delete paragraph-closing lessons and the "Summary." paragraph; state each finding once in
     the body and make the conclusion say what follows from it.
   - Define each term at the result that motivates it. Keep a glossary in the appendix for the
     supervisor's requirement that every term is defined.
6. **Do the scholarship.** Thirty-five to fifty references in BibTeX. Cite the datasets, the base
   models, chain-of-thought, activation patching and causal mediation, the probing-critique
   literature (Hewitt and Liang; Belinkov; Elazar et al.), Zhang and Nanda for the counterfactual
   design, Inference-Time Intervention at the steering result, Dilgren and Wiegreffe and
   Cywinski et al. at the results they anticipate. Admit in the introduction that "decodable is
   not used" is a known principle and say what is new here. Acknowledge that "faithfulness" has
   other established meanings, or rename the metric.
7. **Tables to figures.** From nine main-text tables to three or four numeric ones with one
   quantity per cell and an interval in each. Table 9 becomes a paired plot. Captions open with
   the finding. Fix the label collisions in Figures 2 and 3 and draw the question-position bar
   differently from the thought bars.
8. **Abstract of about 180 words**: one sentence of context, the gap, what was done, three
   results with two numbers, one caveat, one implication.
9. **Front and back matter.** Affiliations and a correspondence address; a broader-impact
   statement (the paper trains backdoored models and describes an attack); acknowledgements;
   footnotes for implementation caveats; remove "§137" and "second account"; rewrite the appendix
   in the main text's vocabulary.

## 5. What already meets the standard

The question-driven framing; the justification of counterfactual pairs; the identity check on the
intervention code; Model B as a control the original study lacked; the bottleneck model as a
positive control; bootstrap intervals and sample sizes; the candid limitations and the
"differences from the original study" subsection; the reported failed predictions; the
related-work comparisons at l.502-504; consistent colours across figures.

## 6. Limits of this review

- The reference sets are small (8, 9, 10 and 18 papers), overlap, and lean toward one research
  community. z-scores rest on 14 papers.
- The research on machine-text markers works at population level and does not classify single
  documents. Detectors and readers have high false-positive rates on formal and non-native
  English.
- Flat, voiceless prose does get accepted (SIM-CoT at ICLR 2026 is as flat as this draft). Voice
  is typical of analysis papers, not required.
- Some markers found here were introduced deliberately by the previous rewrite, which followed
  the instruction to define every term and explain the background.

## 7. Decisions of 29 November 2026 and what was changed

Three further surveys were run: terminology in the mechanistic-interpretability literature (25 papers),
the standards for calling a paper "mechanistic", and how that literature draws schematics and result
figures (20 and 21 papers, including the three papers of Dr Tahir's group).

### Framing

The paper is a causal study that uses mechanistic-interpretability methods and their standard names.
It does not call itself mechanistic: the evidence is at the level of token positions, and papers that
use the word in a title show results per layer or per attention head. Words to avoid: circuit,
reverse-engineer, algorithm, "the mechanism". "Pathway" is used only for the two routes out of a
position (hidden state; keys and values).

### Term map

| Earlier draft | Now |
|---|---|
| twins | counterfactual pair (problems A and B are kept) |
| patching | activation patching (interchange intervention) |
| transfer rate | interchange success rate |
| hidden state | final-layer hidden state (it is taken after the final layer norm, so not "residual stream") |
| cache entry | the position's keys and values; K/V patching |
| cache ablation, hiding | attention knockout |
| ablation cost (larger of two drops) | the two accuracy drops reported separately |
| carries / needed | sufficient under interchange / necessary under ablation |
| readable | decodable |
| leftover copy, unused | decodable but not used (stated per pathway) |
| mean-difference direction | difference-in-means vector |
| faithfulness | conditional interchange success rate |
| carrier, store, question position | not used in the main text; described by position and pathway |

Each term is defined in one clause at first use with a citation. The appendix tables keep the audit
software's labels; the first appendix section maps them to the terms above.

### Claims that were corrected

- The hidden-state rate at position s and the keys-and-values rate at position s+1 are one route,
  not two findings; the two rates agree in every model.
- "Decodable but not used" was wrong for the receiving position (position 4 in CODI-1B, position 3
  at 3B): its value is used through its keys and values. Only the last position of the 124M and 1B
  models is decodable with no measured use on either pathway.
- The hidden state of position 5 is discarded by the architecture, so its interchange success rate,
  its conditional rate and its mean-ablation drop are zero by construction. They are shown as dashes.
- The conditional rate is the interchange success rate on probe-correct runs and is close to it by
  design; Eq. 3 is now the conditional form that the code computes.
- "No single site exceeds 0.10 on short problems below 3B" was false: the keys and values of
  position 0 in SIM-CoT-1B reach 0.66.
- The rank correlation of 0.71 at 8B is between probe accuracy and the conditional rate.
- Sentences that stated a mechanism without a test ("computes ... hands ... stores"; "the scenario
  tokens combine") are now hypotheses with their scope stated.
- The monitor section says "our re-implementation" throughout and opens with a table of differences
  from the original study.

### Figures

Result figures follow the plan from the survey: annotated heatmaps (position by measurement) with a
shared colour scale, dot-and-interval plots for behaviour, two hues, sans text, no threshold lines,
no hatching. Figure 1 is a new TikZ draft with a logged GSM8K pair (pair 0 of the CODI-1B run).
Reference crops from other papers are in `outputs/figure_references/` (local only; they are other
authors' figures and are not committed).

### Still open (updated 29 November 2026, after the completion pass)

Done in the completion pass: the appendix prose, captions and table labels now use the main text's
vocabulary (the research-log section numbers and "second account" are gone); a broader-impact
paragraph was added; the table of prompt conditions became a sentence; captions were shortened.
The main text is about ten and a half pages.

- Item 3: the authors should redraw Figure 1 by hand or adjust the TikZ draft, and may add a small
  schematic of the four prompt conditions in the monitor section.
- Item 5: the authors' own pass over the prose.
- Length: to reach nine pages, the candidates are moving the table of models and the detail of the
  size comparison to the appendix.
- Affiliations, a correspondence address and acknowledgements.
- More seeds for the backdoor models, and whether the original author was contacted.
- The five checks of ledger §150 (logit difference, resampling ablation, multi-site patching,
  reader-specific patching, keys against values by depth) are implemented and registered but not
  in the paper: the paper lists them as limitations. Runs for SIM-CoT-3B and SIM-CoT-8B were
  started on the second Kaggle account; GPT-2, CODI-1B and SIM-CoT-1B wait for GPU quota.

## 8. Monitor-first version (30 November 2026)

`main_monitor.tex` is a second version of the paper, built around the backdoor-monitor result as the
single claim; `main.tex` is kept unchanged for comparison. Differences:

- Title "A Probe Can Detect a Backdoor in Latent Thoughts That Do Not Carry It"; Figure 1
  (`fig_overview_monitor.tex`) shows the two backdoored models with the headline numbers.
- Eight sections: introduction, setup (background, models, outcome and interventions in one),
  three result sections on the monitor (probe; thoughts against prompt tokens; bottleneck model),
  one section on the released models as a check of generality, related work, discussion.
- The first result is on page 4 and the main text is a little over eight pages.
- New in the main text: a worked scenario (Table 2) and the written-reasoning result.
- The released-model definitions, the table of models and the joint results moved to
  `appendix_models.tex`; `appendix.tex` is shared by both versions.

The evidence is the same as before: one seed per backdoored model and a backdoor weaker than the
published one. More seeds remain the main requirement for a main-track submission.

## 9. Version 4: one argument across both settings (30 November 2026)

`main_v4.tex` combines the breadth of `main.tex` with the single line of argument of
`main_monitor.tex`, following an external review of the two. Title: "Reading Is Not Using: Causal
Information Routing in Latent Reasoning Models".

- One question: when does the information decoded from a latent thought correspond to the
  information that determines behaviour? Three properties are kept apart: decodable (probes),
  used (activation patching, ablation), steerable (activation addition).
- Sections: introduction; the three properties and the two pathways; released models (five
  subsections with claim headings: dissociation, redundancy, variation across checkpoints,
  dependence on method and task, two sources of decodability without use); the backdoor monitor;
  the bottleneck model, separated into a pathway question and a direction question; what the
  thoughts remain useful for (tamper detection, repair, fallback); related work; discussion with
  four common points; conclusion.
- Main text a little under nine pages; Figure 1 (`fig_overview_v4.tex`) has one row per setting.

Not taken from the review: its coined labels ("representational persistence", "prompt-conditioned
bypass", "mechanism A/B/C", "mechanistic validity", "causal transport") are replaced by the agreed
vocabulary, since the evidence is position-level and the supervisor asked for no coined labels; the
abstract is about 230 words, not 290; the common points are a list, not a table.

Experiments the review suggests and that have not been run: a probe-direction shift of matched
norm (the comparison of directions is confounded with magnitude, now stated in the text); closing a
candidate alternative route in the arithmetic models; a common prompt-only probe baseline in both
settings.

## 10. Version 4: three mismatches (30 November 2026)

Following a further review comment, `main_v4.tex` now explains why the three properties should be
expected to differ, as three mismatches that the architecture predicts: site (a value is decodable
at more places than it is delivered through), pathway (the answer can read the prompt without
passing through the thoughts), and direction (the most discriminative direction need not be one the
behaviour moves along). They appear in the introduction, in a paragraph of the framework section,
at the end of the bottleneck section, and as the organising list of the discussion, each with the
check that detects it. The direction mismatch still carries the caveat that a matched-norm control
is running and not yet scored.
