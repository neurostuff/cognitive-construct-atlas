# Testing reverse inference and Cognitive Atlas terms with the atlas

Design proposal, 2026-11-27. Not built. James asked: could the atlas become a testable framework for reverse
inference, one that shows which Cognitive Atlas terms should and should not exist?

## Question

From a held-out contrast's peaks, can we predict which construct it measures, beyond what its task alone predicts?
And for each Cognitive Atlas term, do the contrasts that carry it support it as distinct, redundant with another
term, a mix of two things, or not yet testable?

A test here is one whose result can contradict the term. Each one below scores contrasts that the decoder did not
see, against a stated chance level.

## Why this corpus can test it

Reverse inference rests on selectivity: P(activation | construct) against P(activation | not construct), over a
correctly labelled set of studies (Poldrack 2006). Term-based corpora label a paper by the words in its abstract
(Yarkoni et al. 2011). Here the label sits on the analysis itself (`data/analyses.tsv`). Each analysis has:
- its task;
- its normalized contrast within that task (`contrast`);
- its direction (`direction`: forward, reversed or deactivation);
- one to three constructs (`concepts`), each with its source (`concept_source`) and, for paper readings, a
  confidence;
- the constructs sit in the Cognitive Atlas kind-of hierarchy (`data/concept_relations.tsv`).

The atlas already has three pieces the tests need:
- the contrast-by-voxel MKDA matrix (binary 10 mm spheres, `mkda_ma.npz`, `code/mkda_chi2.py`);
- the 5-fold paper split, and the held-out task groups (`code/zeroshot_tasks.py`: tasks with at least 20 contrasts,
  5 groups, seed 0);
- the audit's map comparisons for hierarchy edges (`docs/DESIGN.md`, audit workflow).

The MKDAChi2 association maps are the forward half: they test whether activation depends on a label. They don't
give P(construct | activation), and they have no held-out test. Every construct map has suprathreshold voxels,
including the 388 built from fewer than 20 analyses (`atm/maps_release/K30_w_B/mkda/summary.json`), so the maps
alone cannot tell a supported term from an unsupported one.

## The tests

The unit throughout is one analysis: its MKDA map, its task, its direction and its constructs. A construct's
analyses include those of its narrower constructs, as in the MKDAChi2 maps. Forward, reversed and deactivation
analyses are tested separately, since a contrast and its reverse isolate different functions.

### 1. Selectivity: is the term decodable?

For each construct C, a binary decoder separates analyses carrying C from all others.
- **Paper split:** 5-fold, grouped by paper. Score: AUC on the held-out analyses (chance 0.5, whatever C's base
  rate). Null: AUC under labels permuted between papers, 1,000 permutations.
- **Task split:** the held-out task groups. Train on the other tasks; score only analyses from tasks the decoder
  never saw. This is the decisive test: a decoder that only recognizes the n-back task would pass the paper split
  for working memory but fail here.
- **Task-only baseline:** where C occurs in several tasks of one family, compare against a decoder given only
  family membership. C passes when its peaks add AUC beyond that baseline.

A construct that is decodable under the task split is supported as a reverse-inference target, at the resolution of
coordinate data.

### 2. Distinctness: should two terms both exist?

Run for sibling constructs under one parent, for near-synonyms (the pairs the Cognitive Atlas normalization merged
or kept apart), and for each parent–child edge.
- **Siblings A and B:** decode A-not-B against B-not-A analyses. Where both occur in the same task, train and score
  within that task. Elsewhere, use the task split.
- **Parent and child:** among the parent's analyses, decode the child against the rest. If the child is not
  decodable within its parent, it adds nothing the parent's map lacks.
- **Verdict:** "redundant with B" needs equivalence, not just absence of a difference: the 90% interval of the AUC
  lies inside 0.5 ± δ (two one-sided tests). An interval that is merely wide gives "untestable".

### 3. Coherence: is the term one thing?

Within C's analyses, decode one grouping against another: task families, trial phases (anticipation vs receipt), or
two clusters of their maps (2-cluster solution, kept only if stable over 100 paper bootstraps).
- A grouping decodable at the task split marks C as heterogeneous, with the grouping that splits it.
- The trial-phase re-reading already found one such case: reward contrasts mixed anticipation and receipt
  (`docs/DESIGN.md`, trial phase).

### 4. Completeness: is a term missing?

- **The 273 proposed concepts** (`concepts.tsv`, status proposed): run tests 1–3. A proposed concept that is
  decodable and distinct from its nearest Cognitive Atlas term is evidence for adding it; one redundant with a
  Cognitive Atlas term should be mapped onto it.
- **Unlabelled structure:** find well-sampled normalized contrasts (at least 10 analyses from 5 papers) that no
  construct decoder ranks highly, but whose analyses agree with one another (held-out map correlation). These are
  candidates for a missing term, to be named from their papers.

## Verdicts

One row per construct in `data/term_tests.tsv`:

| column | meaning |
|---|---|
| `concept`, `cognitive_atlas_id`, `status` | as in `concepts.tsv` |
| `analyses`, `papers`, `tasks` | how much evidence, per direction |
| `auc_paper`, `auc_task`, `p_perm` | test 1 |
| `nearest`, `auc_nearest` | the sibling or parent least distinguishable from it (test 2) |
| `split_by`, `auc_split` | test 3 |
| `power` | the smallest AUC the task split could detect at 80% power |
| `verdict` | one of the five below |

- **distinct:** decodable at the task split and not equivalent to any sibling or parent.
- **redundant with X:** equivalent to X within δ.
- **heterogeneous (split by G):** test 3 found a decodable grouping.
- **not decodable:** an adequately powered task split found no signal.
- **untestable:** too few analyses or papers, or the term occurs in one task only, so a task split is impossible.
  Most of the 388 constructs under 20 analyses will land here.

## Controls

- **Label noise.** The largest label source, language-model attribution (13,026 of 27,905 analyses), was audited at
  55% strict and 92.5% lenient (`docs/DESIGN.md`, second audit). Every test runs twice: on all labels, and on the
  high-precision labels (published claims, high-confidence paper readings, the audit). A verdict that changes
  between the two is reported as label-dependent.
- **Task–construct confounding.** Handled by the task split and the within-task pairs. A construct found in one
  task cannot be tested across tasks, and is said to be untestable.
- **The comparison set** is the published literature, which over-represents well-studied tasks. Every AUC is
  conditional on the corpus's mix. Report how many tasks, families and papers each verdict rests on.
- **Resolution.** Binary peaks within 10 mm, with no effect sizes and no null results. "Not decodable" means not
  decodable at coordinate meta-analytic resolution. It does not refute a psychological construct; the verdict is
  about whether the term has a separable brain signature. Pairing it with a behavioural verdict (Eisenberg et al.
  2019) would show whether the two kinds of evidence agree.
- **Task labels.** The audit found that 28% of the papers it read (166 of 593) had a task the paper does not use.
  The rebuild on ns-pond's task-design v4 labels should precede any verdicts.

## Decoders: two candidates

- **A. Naive Bayes on MKDA voxels**, the Neurosynth decoder's form. It reads directly off the same counts as the
  MKDAChi2 maps, and every decision can be shown as a map.
- **B. L2 logistic regression on parcel counts** (Schaefer 400 cortical plus subcortical parcels, the share of
  each parcel's voxels inside the MKDA spheres). Fewer features, so it is better behaved for constructs with few
  analyses.

The first experiment chooses between them. The design keeps one.

## First experiment

On the current release, before the rebuild, to choose the decoder and see whether the task split has power.
- **Ten well-sampled constructs:** reward anticipation, response inhibition, face perception, fear, pain, theory
  of mind, working memory, episodic memory, language processing and motor control. Each has 218 to 3,925 analyses.
- **Three pairs whose status is disputed:**
  - proactive vs reactive control: siblings, 62 and 43 analyses;
  - inhibition vs response inhibition: a parent–child edge, 696 and 565 analyses;
  - reward anticipation vs receipt of reward: 213 and 66 analyses. Receipt of reward is a proposed concept, so this
    pair also exercises test 4.
- Run tests 1 and 2 with decoders A and B, on the paper split and the task split. Report the AUCs, permutation
  nulls and power.
- **Decide:** the decoder with the higher task-split AUC on the ten, unless they are within 0.01 (then A, for its
  readability). Whether the task split has power at these sizes says what minimum size the full run needs.

## Choices for James

1. **The equivalence margin δ** for "redundant": an AUC within 0.5 ± 0.05, or another value?
2. **Which labels count as high precision**: published claims, paper readings at high confidence and the audit?
   Or also medium-confidence paper readings?
3. **Directions:** test forward contrasts only first, or all three directions from the start?
4. **Timing:** run the first experiment on the current release now, or wait for the rebuild on the v4 task labels?
5. **What a verdict feeds:** proposals to the Cognitive Atlas, or the atlas's own merges and splits, or only a
   report?

## Prior work

- Poldrack RA. Can cognitive processes be inferred from neuroimaging data? *Trends Cogn Sci*. 2006;10(2):59-63.
  doi:10.1016/j.tics.2005.12.004. Reverse inference and why it depends on selectivity.
- Poldrack RA, Halchenko YO, Hanson SJ. Decoding the large-scale structure of brain function by classifying mental
  states across individuals. *Psychol Sci*. 2009;20(11):1364-1372. doi:10.1111/j.1467-9280.2009.02460.x. Decoding
  mental states across tasks and people.
- Yarkoni T, Poldrack RA, Nichols TE, Van Essen DC, Wager TD. Large-scale automated synthesis of human functional
  neuroimaging data. *Nat Methods*. 2011;8(8):665-670. doi:10.1038/nmeth.1635. Term-based association maps and a
  naive Bayes decoder.
- Varoquaux G, Schwartz Y, Poldrack RA, et al. Atlases of cognition with large-scale human brain mapping. *PLoS
  Comput Biol*. 2018;14(11):e1006565. doi:10.1371/journal.pcbi.1006565. Decoding labelled task components across
  studies from images.
- Beam E, Potts C, Poldrack RA, Etkin A. A data-driven framework for mapping domains of human neurobiology. *Nat
  Neurosci*. 2021;24(12):1733-1744. doi:10.1038/s41593-021-00948-9. Domains derived from coordinates and terms,
  compared with expert frameworks by reproducibility and generalization. The closest prior work.
- Eisenberg IW, Bissett PG, Zeynep Enkavi A, et al. Uncovering the structure of self-regulation through data-driven
  ontology discovery. *Nat Commun*. 2019;10:2319. doi:10.1038/s41467-019-10301-1. A behavioural test of which
  constructs hold together.

What is new here: testing Cognitive Atlas terms one by one, with directed contrast-level labels, tasks held out,
and an equivalence criterion for redundancy.
