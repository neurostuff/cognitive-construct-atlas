# The atlas on ns-pond's v4 contrast structure

Status: design, 2026-11-28; identity adopted 2026-11-29 (§2). Built in the package 2026-11-29: the export (§1), the identity (§2), the author rule (§3), carry-over and pooling with its gate (§4), the benchmark, the coarse level and the claims fill (§5); not built: candidates (§4.3) and Claude attribution per identity. Measurements are from beast `/data2/james/atlas-catalog-20261128/` (`recover.py`, `carry.py`,
`why_succ.py`, `why_lost.py`), against the release corpus `corpus_w_B.json` (27,905 analyses).

## Question

ns-pond now writes each analysis's contrast structure itself (task-design-v4). Which object should own a contrast's
identity in the atlas, how does the construct evidence read for the old contrast hub's entries reach the new
identities, and how does the atlas keep, and add to, the analyses it had?

## What changed

| | before (contrast hub, `legacy/contrast_hub/hub.py`) | now (ns-pond `normalization/identity.py`) |
|---|---|---|
| who reads a contrast's sides | the hub: rules over side names and ns-pond's v1 keys, the Codex reading, the fine-tuned NuExtract3 normalizer (`ft_v2`) | the record: task-design-v4 gives each condition atoms on vocabulary v3 axes; `structure` and `identity` assemble the rest without a model |
| vocabulary | the hub's own axes: 662 | v3: 97 curated axes plus local ones; 75 of the hub's axes are among them, and 3,908 of the 15,654 hub entries use an axis v3 lacks |
| identity | signature: task + (axis, target value, baseline value) per manipulated axis | `kind`, `measure`, `task` (or family), `baseline_type`, `manipulated` axes, each side's atoms, a `canonical` text such as `hedtsk_emotional_stroop: valence=negative > valence=neutral` |
| key | ns-pond v1 key `family\|target\|baseline` with atoms | v3 key `v3\|kind\|measure\|task\|baseline_type\|direction` (ns-pond#279): no axis values, so negative > neutral and positive > neutral share it; the direction is stated against the kind's reference (task>baseline, patients>controls, a correlation's sign) and is `none` for two active conditions |
| contrast kind for the author rule | parsed from the signature (`contrast_construct_authors.kind`) | stated: `condition_vs_condition`, `condition_vs_baseline` (with `baseline_type` rest, fixation, low-level control, implicit), `main_effect`, `group_by_condition`, `condition_interaction`, ... |

The manipulated axes are v4's weak output: they agree with Claude's on 35% of condition pairs (identity.py's
docstring; the phase-4 gate was 80%). Its task labels are the strong output (79% on the phase-4 validation split); kind and baseline type follow from the
structure rules, not the model.

## Why analyses were lost, and what recovers them

The first catalog export (`export-contrasts`, 32,952 analyses) kept 18,580 of corpus B's 27,905. It lost 9,325, and
almost none to the new labels:

1. **8,711 sit in superseded studies.** The revision re-upload (2026-11-27/28) gave their papers new studies; the old
   analyses moved to history with their ids. Their successors have new ids.
2. **19,244 current analyses had no outcome in production.** Their catalog record names them and reports a
   significant effect, but the record was re-made by the 27B rounds after the revision re-upload and is not uploaded
   yet; production still holds the older record, which does not name them, so Neurostore has no outcome and no
   features for them. The export read production's `analysis_features`, so it never saw them.
3. Neurostore carries a revision's **claims** to the replacing analyses (`_carry_claims`), but not the **outcome** or
   the **features**: both look up the latest record by the analysis's own key. A record that names a revised parse's
   old keys leaves the replacements without either. (Small today: following the upload's revision maps adds 30.)

Recovered (measured, not yet in the package):

| | analyses in the export | corpus B analyses carried over |
|---|---|---|
| first catalog export | 32,952 | 18,580 (67%) |
| every current analysis with peaks, outcome from the record where production has none, record keys followed through the revision maps | **52,228** | |
| corpus B analyses traced to their successors: same id 18,581; revision map 3,193; identical rounded peak set 311; same key 29 | | **22,114 (79%)** |

What still does not carry over (5,791):
- **2,509**: the successor's key is not in the catalog record at all (the record read an earlier parse and no
  revision map links the keys). These need a 27B re-record against the current parse (TACC SUs: James approves).
- **~600**: changed by the new normalize: no task label 114, ROI scope 93, patients 84, interaction or parametric or
  omnibus effects 141, an anchor or reference role 113, and a few more. These are the intended effect of new labels;
  spot-check a sample before accepting them.
- **2,192**: no successor in the current study (removed by a revision); **110**: two successors with the same peaks.

## Design

### 1. The export takes every current analysis (changes REBUILD step 1)

The peak source becomes every analysis with peaks in each paper's current pipeline study (`s.source =
'study_schema'`), with its role and outcome, not only those with `analysis_features` rows. For each, the features
come from the catalog record by Neurostore's `record_features`; the outcome is Neurostore's, or the record's when
Neurostore has none and the role is `result` (what Neurostore's ingest does on upload); record keys follow the
upload's revision maps, as `_carry_claims` does for claims. Check: once the records are uploaded, the production
export must contain the same analyses.

### 2. The condition comparison replaces the hub's signature (James, 2026-11-29)

The atlas's job is to say that "inc > con" in one study of a task is the same as "incongruent > congruent" in another
study of that task. Comparisons are normalized **within their task**. A match across tasks is a bonus, not a
requirement. The identity is **`(task, compared, held)`**, read from the record's effect cells.

- **compared**: the condition atoms only the positive side's cells carry, and those only the negative side's carry.
  Cells resolve through their factor levels to conditions, and each condition has atoms on the v3 axes.
- **held**: everything held fixed, **leaving out the stimulus material**. That is the condition atoms both sides
  carry, those of the held cells (a factor level fixed for both sides, such as "phase = anticipation"), and those the
  record states of the whole task. This is Neurostore's `contrast_held_facets` (#1978, James 2026-11-29). In MID,
  Sternberg and delayed-match plain comparisons, it puts the trial phase in the identity for 50% of analyses, against
  22% from the sides' atoms alone.
- **material**: the stimulus atoms (`stimulus`, `modality`, `content`) both sides carry, plus the task's own
  (`condition context`). This is a separate attribute, not part of the identity. A user can pool across materials
  (the default) or split by them. The record also carries `Task.stimuli` (99% of tasks), `Task.stimulus_modality`
  (99%) and `Condition.stimulus_content` (68% of conditions), in the source's words.
- **task**: the record's canonical task, as its stem in the task inventory. Stroop colour-word and emotional
  Stroop share the stem `stroop`, and the incentive-delay, oddball, picture-viewing and face-perception variants
  likewise (8 stems hold 20 tasks). A variant shows in what it compares (valence vs congruency), so one stem with
  its contrasts mapped out replaces separate variant tasks (James, 2026-11-29). The task labels split the variants
  unreliably: 64 plain "colour-word Stroop" comparisons compare valence, and 74 "emotional Stroop" ones compare
  congruency. On the judged pairs, stems keep the accuracy (0.86 of 28 merges, against 0.85 of 26 by task). The
  incongruent > congruent pool grows from 123 to 142 papers.
- **frame**: the record's contrast kind. It is not part of the identity. The atlas pools only plain comparisons
  (`condition_vs_condition`). The same comparison inside a group difference, a correlation or an interaction is
  found by it but not pooled with plain ones.

Timepoints, groups and arms are not condition atoms, so "A > B at the baseline timepoint" has the same identity as
"A > B". An analysis whose `compared` is empty on both sides (post > pre, drug > placebo, 11,000 analyses) is not a
condition comparison.

Why this one: of the formats compared on 2026-11-29 (the v3 key, the canonical text, the F and E identities,
contrasted axes only; `contrast-representation-history.md` in the session notes), it is the only one blind judges
found reliable. On the 182 judged pairs from different papers of the same task:

| identity | merges judged right | judged-same pairs found (of 84) |
|---|---|---|
| compared | 0.68 | 59 |
| compared + held without material, plain | **0.85** | 22 |
| compared + held with material, plain | 0.90 | 19 |
| compared + held without material, plain, split by material | 0.82 | 9 |

Splitting by material does not make merges more accurate: judges treated a comparison on different materials as the
same comparison. Of 73,734 plain two-sided comparisons with a task, 22,434 fall in one of 2,689 identities shared by
2+ papers with material pooled, and 15,975 with material split.

A relabel prototype (session notes §15) gave each condition grounded stimulus, modality and phase atoms. It raised
precision across all pairs from 0.49 to about 0.65–0.70, but it found half as many true matches, because free labels
fragment (`eye_state` vs `eyes`, `set_size:9_items` vs `set_size:9`). The identity therefore keeps v4's
closed-vocabulary atoms. A phase difference (cue vs outcome) is the held atom that best predicts a wrong merge, and
it stays in `held`.

The v3 key stays in the record but is not the atlas identity. It has no condition values, so every condition
comparison in a task shares one key. The canonical text depends on v4's manipulated axes (35% agreement); `compared`
does not. The hub's signatures, lexicon, `corpus_assign.json`, `key_coverage.py` and the NuExtract3 normalizer
(`ft_v2`) are retired.

### 3. The author rule reads the stated kind

`contrast_construct_authors.kind` (parsed from a hub signature) is replaced by the record's kind:

| v4 kind, direction | authors |
|---|---|
| `condition_vs_baseline`, `task>baseline` or no direction stated | the task's constructs (the contrast is the task) |
| `condition_vs_baseline`, `baseline>task` | the deactivation author |
| `condition_vs_condition`, either direction | the contrast's own constructs (below); none until it has some |
| `main_effect`, `positive` or no direction stated / `negative` | the task's constructs / deactivation |
| no task, `no_contrast`, a group direction, or not selected by step 1 | not in the corpus |

A baseline contrast or a main effect with no direction stated is part of the task > baseline contrasts (James,
2026-11-29). In the 2026-11-29 export every `main_effect` (3,415) and 233 `condition_vs_baseline` contrasts state none;
they were left out before.

The direction is the record's (its cells' positive and negative sides), in the key as `contrast_direction`. A baseline above a task is `condition_vs_baseline`, `baseline>task` since ns-pond#279; it was typed `condition_vs_condition` before (237 of 6,268 in 5,000 records). The inverse half of a Neurostore sign split takes the inverse direction.

### 4. Construct evidence follows analyses, then pools by identity

Evidence (Codex attribution, Claude paper readings, claims, phase readings, audits) was attached to hub entries and to
analyses. It moves in two steps:

1. **Per analysis (carry-over).** Each corpus B analysis is traced to its current analysis (same id, same key,
   revision map, identical peaks; `carry_map.json`), and its contrast-level constructs, phase reading and audit
   verdict go with it. 22,114 analyses.
2. **Per identity (pooling).** An identity's constructs are the ones its carried analyses agree on, when it has
   carried analyses from at least 2 papers; else none. A new analysis takes its identity's pooled constructs. This is
   how the analyses without a reading of their own get constructs without a model run, and it improves as more
   analyses share an identity.
3. **Candidates, not pools.** A looser match is a candidate for an identity, not a member:
   - the same `compared` with a different `held`;
   - the same `compared` in another task (a bonus; comparisons are normalized within their task);
   - one side's atoms a superset of the other's (faces with emotion atoms > shapes, against faces > shapes).

   A verifier reads both analyses' conditions and admits each candidate. Judged on 2026-11-29: 43% of cross-task
   pairs and 25% of near misses compared the same conditions, too few to pool without a check.

Gate before pooling is used: leave-one-paper-out on the carried analyses. For each, pool its identity from the other
papers only and score agreement with its own constructs (exact, parent or child, different). Pool only where it beats
the task fallback.

### 5. Measured: which sources beat the task, and the fill

Every source is scored on one benchmark before it is used (`construct-atlas bench-constructs`, `domain/benchmark.py`).

**Truth.** The carried analyses the author rule gives their own constructs, whose release constructs were read from the
analysis rather than copied from its task. `release_source` replays the release's author rule
(`contrast_construct_authors.py`) over its tiers (`contrast_hub/v7/constructs_dir/contrast_constructs_phase.json`, the
file the release corpus was built from: its tiers match the corpus's concept authors). Of the 25,013 carried analyses,
the 2026-11-29 export (records-v4b) has 16,418 under the own rule, by release source: `paper` 7,182, `codex` 6,454,
`task` 1,314, `claims` 815, `paper_phase` 633, and 23 `atlas` or hierarchy. The truth is the 15,104 (2,867 + 2,831
papers in the two halves) whose source is `codex` (Codex's attribution of the hub entry), `paper` (Claude's reading of
the analysis's paper), `paper_phase`, `claims`, `atlas` or a hierarchy tier; `task` (a task-vs-rest contrast took its
task's constructs) is not truth, since it only rewards copying the task.

`codex` and `claims` truth was made per hub entry, so analyses of one entry in different papers share it: a pool across
papers reproduces it more easily than truth read per analysis. The tables below also give `paper` alone.

**Protocol.** Each source predicts an analysis's constructs from evidence that leaves out its own paper, or abstains.
Verdicts as the gate's: exact 1, parent or child 0.5, different 0. Per source: coverage (share predicted), the mean
score where it predicts, and the release score, the mean over all truth with an abstention scored as the task's
constructs (what the release gets; 0 where the task has none). 95% intervals resample papers (1,000 draws). Papers split
in halves by the first byte of sha256(paper id); every threshold below is chosen on the tuning half and reported on the
held-out half. A claims source is scored without the `claims` tier, which the old claims pipeline made.

Held-out half (7,274 analyses in 2,831 papers), without the `claims` tier so every source is on the same truth:

| source | coverage | score where predicting (95% CI) | release score (95% CI) | paired gain over the task (95% CI) |
|---|---|---|---|---|
| task (baseline) | 0.717 | 0.278 (0.267–0.291) | 0.200 (0.190–0.210) | |
| identity pool (§4, as built) | 0.027 | 0.653 (0.601–0.708) | 0.209 (0.199–0.219) | +0.009 (+0.007–+0.011) |
| coarse, gated | 0.110 | 0.615 (0.582–0.647) | 0.237 (0.225–0.248) | +0.037 (+0.032–+0.042) |
| claims, record-grounded, per identity, gated | 0.005 | 0.514 (0.395–0.635) | 0.201 (0.191–0.211) | +0.001 (+0.001–+0.003) |
| claims, record-grounded, per `(stem, compared)`, gated | 0.013 | 0.469 (0.392–0.547) | 0.201 (0.192–0.211) | |
| claims, literature, per `(stem, compared)`, gated | 0.080 | 0.325 (0.299–0.354) | 0.209 (0.199–0.219) | +0.010 (+0.006–+0.013) |
| identity pool > coarse | 0.113 | 0.613 (0.581–0.645) | 0.238 (0.226–0.249) | +0.038 (+0.032–+0.043) |
| identity pool > coarse > literature (wired) | 0.149 | | 0.242 | +0.004 (+0.002–+0.006) over pool > coarse |
| ... > record-grounded claims as well | 0.150 | | 0.242 | +0.004 (+0.002–+0.006) over pool > coarse |

With the `claims` tier (7,678 analyses): task 0.212 (0.201–0.222), identity pool 0.228 (0.217–0.239), coarse, gated
0.262 (0.249–0.274), identity pool > coarse 0.262 (0.250–0.275). The tuning half agrees on every comparison (task 0.207,
coarse, gated 0.242, pool > coarse > literature 0.248, +0.004 (+0.002–+0.007) over pool > coarse).

By tier (held-out): the gains are in `codex` truth (task 0.187, pool > coarse 0.251, coverage 0.145, 0.731 where it
predicts). On `paper` truth, read per analysis, the levels predict less often and less well (coarse covers 0.09 at 0.42
where it predicts, against the task's 0.29) and the release score moves from 0.198 to 0.212 (pool > coarse) and 0.217
with every claims source after them. Pooling across papers mostly reproduces what Codex said of a hub entry;
per-analysis readings are harder to reach without reading the analysis.

**The levels.**
- *Identity pool* (§4): the strict majority of the identity's carried papers, 2+ papers, gated.
- *Coarse*: the identities with the same task and compared conditions, any held; the strict majority of all their
  papers, 2+ papers, gated per identity, used where its identity has no carried analysis outside the analysis's paper
  (so it can fill identities nothing carried). On the tuning half the strict majority beat a plurality (0.267 against
  0.254, gated) and the plan's "constructs every held group shares, else their lowest common parent" (0.267 against
  0.251); 2 papers beat 3 and 4 (0.267, 0.260, 0.256). The gate costs it 0.002 (0.001–0.004, paired) on the held-out
  half and 0.004 on the tuning half; it is kept, as every level is gated per identity.
- *Claims, record-grounded*: `claim-targets` reads each imaging paper's record: every plain comparison's identity and
  the names Neurostore's features give each side (`contrast_positive`, `contrast_negative`). `claim-search` reads every
  sentence of the paper's main sections naming a condition and a construct term outside it (`domain/claims.py`: the
  one-word rules, the anaphor, the other-task guard and the blocked words of `condition_search.py`; a construct term
  that is one of the paper's own condition names is blocked). A sentence naming both sides names that identity; naming
  one side names every identity with it. The stance model (`contrast_hub/v7/stance_ft_model`, applied with
  `legacy/contrast_hub/ft_stance.py apply`; it reproduces its 2026-11-12 labels on the 120 hand-sample pairs) credits
  the construct to the comparison (A) or its reverse (B). 5,521 of the imaging papers have a record with named plain
  comparisons (19,571 comparisons; 3,538 more have no usable side names): 24,108 items in 1.45M sentences, 13,766
  credits in 2,890 articles, 31 identities with a pooled construct, reaching 996 exported analyses. Its gain is too
  small to matter (above), so it is not wired.
- *Claims, literature*: a per-stem dictionary from the records (a condition name is kept for a stem when one atom set
  has more than half its uses, in 2+ papers; atoms stated of the whole task left out): 5,784 names for 196 stems, from
  200,336 record conditions. A sentence of a literature paper naming two of its target task's conditions gives the atoms
  only one of them has, a `(stem, compared)` key. 267,033 literature papers searched (58.7M sentences): 213,121 items,
  67,777 credits in 24,388 articles, 2,576 `(stem, compared)` keys with a pooled construct, reaching 5,895 exported
  own-rule analyses in 2,684 papers before the earlier levels and the gate.
- Claims pool per key: a construct credited at p >= P in >= MIN articles, one more when all its credits are to the
  reversed comparison, the TOP most credited; a claim's paper is left out with the analysis's. Each claims source is
  scored per identity and per `(stem, compared)`; P, MIN and TOP are tuned on the tuning half (literature: p >= 0.5, 1
  article, every construct; record-grounded per identity: p >= 0.5, 3 articles, the top 2).

**Wired into `pool-constructs`** (`--claims ITEMS:STANCE`, the literature search's items and stance labels): an analysis
takes its own carried constructs, else its identity's pool, else the coarse level, else the literature claims about its
compared conditions, each gated per identity, else its task's, and `analysis_constructs.json` records which (`source`).
On the full export, with the release corpus's task constructs: of 43,265 analyses under the own rule, 16,418 carried,
1,238 pool, 2,072 coarse, 990 claims, 15,685 task, 6,862 none (their tasks have no constructs in the release corpus):
contrast-specific constructs for 4,300 of the 26,847 not carried (16.0%), against 1,238 (4.6%) from the pool alone.
With the rebuilt hierarchy (its tasks' constructs, REBUILD step 5) and the no-direction rule of §3 (2026-11-29
shakedown): 16,418 carried, 1,228 pool, 2,087 coarse, 950 claims, 21,401 task, 1,181 none. 22,582 own-rule contrasts in
14,450 identities have no contrast-specific construct.

**Not done.** Claude attribution per identity (one reading covers every analysis of the identity) needs James's approval
of the run. The claims search reads the 9,591 imaging papers in `pilot-results/imaging_papers/` (5,521 have a record
with plain comparisons); the export's other papers' texts are in the ns-pond corpus.

### 6. Where the code goes

In the package, behind the existing ports:
- `domain/contrast_identity.py` (built 2026-11-29): the identity of §2 and the grouping into pools. It reads
  Neurostore's feature columns (neurostuff/neurostore#1978): `task_ids`, `contrast_kind`, and the positive, negative
  and held facets. On the catalog sample, with facets built as #1978 builds them, it reproduces the judged result
  (0.85 of within-task plain merges right). It finds 23,552 poolable analyses in 2,746 identities with 2+ papers,
  or 21,391 in 2,570 split by material.
  - `material` is the held atoms on the material axes, including the task's own.
  - It runs on the catalog once #1978 is in the export's Neurostore environment and the catalog's vocabularies are
    migrated.
- Built 2026-11-29: the author rule (`domain/authors.py`), `application/carry_over.py` and `application/pool_constructs.py` (pooling with its gate, the coarse level); the benchmark (`domain/benchmark.py`, `application/bench_constructs.py`) and the claims search (`domain/claims.py`, `application/claim_search.py`, `adapters/claims.py`).

## Upstream, outside the atlas

- **record_upload** of the re-made records fixes item 2 in production (the 19,244 analyses get outcomes and features).
- **Neurostore**: outcome and features should follow a revision's key map, as claims do (`_carry_claims`).
- **Neurostore and study_schema**: the manifest has the contrast vocabularies since study_schema#64; `contrast_direction`
  and key v3 are study_schema#66. Neurostore still reads the v1 keys (neurostore#1978 is being redone). James,
  2026-11-29: features become one row per record analysis, linked to the Neurostore analyses of its coordinate sets
  (no "last wins"); each side is the record's resolved cells, with per-side facets derived from them.
- **ns-pond**: the v3 key leaves out the condition values, so different comparisons in one task share a key; the
  atlas identity is `(task, compared, held)` (§2). Its quality is the condition atoms' quality: synonym axes, conditions
  with no atoms, and one atom for different stimuli or events are the causes of wrong and missed merges.

## Migration, not compatibility (James, 2026-11-28)

The move to v4 is one backwards-incompatible step. Old formats are converted once, and the code that read them is
deleted. No reader handles both formats, and the old vocabularies are not kept:
- **Records:** the catalog's records are re-normalized once. `source_table_analysis` becomes coordinate sets, and
  every `Normalization.vocabulary` takes the manifest's neutral names (`canonical_task`, `condition_atom`,
  `contrast_identity`, ...). The re-normalized records are re-uploaded to Neurostore, then its features are
  backfilled. study_schema's manifest keeps no legacy strings.
- **Atlas evidence:** hub-entry and per-analysis construct evidence moves to v4 identities once, through the
  carry-over in §4. After that, the hub's signatures, lexicon and v1 keys are deleted, not kept beside the v4 identity.
- **If a step goes wrong:** go back to the previous release and its backed-up catalog, then rerun. There is no
  compatibility shim.

## Retired

The hub's signature and lexicon, `key_coverage.py`, `corpus_assign.json`, the NuExtract3 contrast normalizer and its
training scripts, and the kind parsing in `contrast_construct_authors.py`. The DeBERTa stance classifier and the
construct-claim classifier and tagger stay: they read text, not vocabularies.
