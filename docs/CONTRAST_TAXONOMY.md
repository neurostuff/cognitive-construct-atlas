# A taxonomy of task contrasts

What a neuroimaging contrast is made of, how each part is standardized, and which parts decide that two contrasts
are the same. The counts come from the 419,736 analyses of the ns-pond catalog after the task-design-v4 normalize
(2026-11-29), with the trial phase from the phase classifier.

## The idea in one line

A contrast compares **conditions**, inside a **task**, in a **frame**. Everything else is **context** (held fixed),
**material** (what was shown) or **structure** (who, when, under which treatment). Two contrasts are the same when
they compare the same conditions in the same task with the same context: the identity **(task stem, compared,
held)**. They are pooled when both are plain comparisons.

## The parts of a contrast

### 1. Task: what paradigm the conditions belong to

- **Standardized as** the task inventory id (v4's canonical task, 79% right on validation), grouped into **stems**.
  A stem joins variants that differ only in what they compare: colour-word and emotional Stroop are one stem,
  `stroop`; monetary and social incentive delay are `incentive_delay`. 20 tasks sit in 8 stems; the rest are their
  own stem.
- **Why stems:** the comparison already shows the variant. Valence contrasts appear in emotional Stroop and
  congruency contrasts in colour-word Stroop. The task labels mix the two: 64 plain "colour-word Stroop"
  comparisons compare valence and 74 "emotional Stroop" ones compare congruency.
- **Coverage:** 329,285 analyses (78%) have a task. The largest families are pseudo-tasks (87,163: rest,
  undirected viewing), emotion (28,317), language (26,764), motor (22,593) and social (18,352).

### 2. Frame: what is done with the conditions

The record's contrast kind, computed from the effect's cells by ns-pond's structure rules (not by a model).

| frame | analyses | what it is | pooled? |
|---|---|---|---|
| `condition_vs_condition` | 88,864 | condition A against condition B | **yes** |
| `condition_vs_baseline` | 46,093 | a condition against rest, fixation or an implicit baseline | by the author rule: the task's constructs |
| `group_difference` | 74,585 | patients against controls, with no condition comparison | no |
| `group_by_condition` | 30,115 | a group difference in a condition comparison | found, not pooled |
| `correlation` | 71,824 | a condition comparison or map against a covariate | found, not pooled |
| `condition_interaction` | 8,217 | a comparison crossed with another condition factor | found, not pooled |
| `main_effect`, `parametric`, `conjunction` | 51,931 | omnibus, graded or overlap effects | no |
| `no_contrast` | 48,107 | a map with no comparison | no |

The frame is not part of the identity. Incongruent > congruent compared plainly, between groups or against a
covariate is the same comparison in different frames. The atlas pools only the plain frame and can find the others.

### 3. Sides and direction

Each cell of the effect sits on the positive side, the negative side, or is held. The **direction** is stated
against the frame's reference: `task>baseline` (40,265) or `baseline>task`; `patients>controls` or
`controls>patients`; a correlation's `positive` (36,621) or `negative` sign. It is `none` when the frame has no
reference, which is every condition comparison. There the sides themselves carry the direction:
incongruent > congruent and congruent > incongruent have different identities.

### 4. Compared: what the conditions differ on

The core of the identity: the **condition atoms only the positive side carries, against those only the negative
side carries**.

- **Standardized as** atoms `axis:value` on the v3 condition vocabulary: 97 curated axes with closed values, plus
  local axes where none fits. v4 assigns them per condition from the record's text.
- **Most compared axes** (analysis count): stimulus 37,562, content 24,447, emotion 14,945, valence 14,188,
  operation 13,907, judgment 13,064, load 11,397, congruency 9,612, phase 7,700, response demand 5,443,
  side 5,431, regulation 5,094, incentive 5,060, motion 5,018.
- Condition kinds (task state, control state, rest, fixation) are not compared atoms. They decide the frame and the
  baseline type.

### 5. Held: the context the comparison is made in

**Everything held fixed for the comparison:** atoms both sides carry, the atoms of held cells (a factor level fixed
for both sides), and the task's single-valued atoms copied onto each condition. Context is an attribute of each
condition, not of the paper, so it is labelled per condition.

- **Most held axes:** phase 20,369, valence 8,102, emotion 6,522, judgment 4,404, congruency 4,178,
  operation 3,670, load 3,550.
- **Trial phase**, the main context axis, is labelled per condition by a classifier distilled from Claude.
  - Values: anticipation (cue included), outcome, encoding, delay, retrieval, decision, rating, response; plus none
    for a whole trial or block.
  - A DeBERTa-v3-base model labels every compared condition. Conditions below 0.9 confidence went to Claude.
  - Results: 77,907 conditions, 20% with a phase. 0.925 agreement with Claude on held-out conditions; 0.96 above
    the confidence cutoff.
  - `response` is kept only when the text says the regressor is locked to the motor response. Trial types (correct
    go, failed stop) are whole trials.
- **Other context** (list-wide proportion, block motivation, preceding trial) is labelled only where a paper varies
  it. It is spread over several axis names today (`proportion`, `contingency`, `compatibility_frequency`).

### 6. Material: what was shown

The held atoms on `stimulus`, `modality` and `content` (stimulus 23,066, content 6,167, modality 3,423). Kept
**apart from the identity**: a user can pool across materials (the default) or split by them. Judges called a
comparison on different materials the same comparison, and splitting by material did not make merges more
accurate.

### 7. Baseline type

The kind of the reference side: `active_condition` 77,408, `low_level_control` 24,518, `implicit` 19,373, `rest`
8,781, `fixation` 4,877. It is read from the conditions' kinds and is what makes "task > rest" findable.

### 8. Structure: who, when, under what treatment

Groups (269,543 cells), covariates (87,590), timepoints (56,900) and arms (45,010) are record structure, not
condition atoms. They set the frame (a group difference, a correlation) but never the compared conditions. So
"A > B at the baseline timepoint" is A > B, and post > pre or drug > placebo, which have no condition difference,
are not condition comparisons.

### 9. Outside the contrast: the measure

What is measured (`measure_type`: BOLD response, connectivity strength, grey-matter volume…; plus
`connectivity_method`) is an analysis feature, not part of the comparison. The atlas selects BOLD responses before
any of this applies.

## Examples from different tasks

Each block shows the record's cells (sign, factor = level → the condition and its atoms) and the identity they
standardize to. The pool count is the number of papers sharing the identity in a plain comparison.

**Stroop: congruency.** Motor Stroop, "Stroop (Stroop>Baseline) — OCD patients" (fszom7ctbfdw)
```
+ condition = incongruent → [congruency:incongruent]
− condition = congruent   → [congruency:congruent]
task stroop | compared congruency:incongruent > congruency:congruent | held — | plain        pool: 139 papers
```
The paper's analysis name says "Stroop > Baseline", but the cells compare incongruent with congruent. The identity
comes from the cells, not the name.

**n-back: load.** "Main task effect" (znv5avu3u2m2)
```
+ n-back load = 2-back → [load:2]
− n-back load = 0-back → [load:0]
task n_back | compared load:2 > load:0 | held — | plain                                      pool: 211 papers
```

**Monetary incentive delay: incentive at the cue.** "T1 — MDD Patients — Gain" (7aliwu3mz7x2)
```
+ cue condition = maximum gain (+3€) → [incentive:gain, phase:anticipation]
− cue condition = neutral            → [incentive:neutral, phase:anticipation]
  held: group = MDD patients; time = T1 (structure, not atoms)
task incentive_delay | compared incentive:gain > incentive:neutral | held phase:anticipation  pool: 124 papers
```
The held phase separates this from the same comparison at the outcome. The group and timepoint are structure and
leave the identity untouched.

**Monetary incentive delay: outcome.** "Behaviorally inhibited" (vaz2bhnmcw3c)
```
+ valence = positive feedback → [outcome:gain, contingency:contingent, phase:outcome]
− valence = negative feedback → [outcome:no_outcome, contingency:contingent, phase:outcome]
task incentive_delay | compared outcome:gain > outcome:no_outcome | held contingency:contingent, phase:outcome
```

**Emotional faces: emotion, with material apart.** Emotional face viewing, "L SFG" (fvquvownxrld)
```
+ input contrast = Threatening → Angry [emotion:anger], Fearful [emotion:fear]
− input contrast = baseline    → neutral [emotion:neutral], fixation cross (fixation kind, no atoms)
task face_perception | compared emotion:anger, emotion:fear > emotion:neutral | held — | plain
```
Two conditions on one side are pooled into that side. The fixation condition adds no atom.

**Recognition memory: subsequent memory at encoding.** Incidental encoding, "HC-HIT > MISS" (2bduwwbn6ecx)
```
+ encoding condition = HC-HIT → [memory_outcome:remembered, confidence:high, phase:encoding]
− encoding condition = MISS   → [memory_outcome:forgotten, phase:encoding]
task old_new_recognition_memory | compared confidence:high, memory_outcome:remembered > memory_outcome:forgotten
                                | held phase:encoding
```

**Go/no-go: response demand, with material apart.** "A versus B (Males With ADHD)" (6s3k5dsu2hon)
```
+ condition = A → [response_demand:nogo, stimulus:letters]
− condition = B → [response_demand:go, stimulus:letters]
task go_no_go | compared response_demand:nogo > response_demand:go | material stimulus:letters  pool: 117 papers
```
The condition names "A" and "B" say nothing; the atoms carry the meaning.

**Emotion regulation: strategy, with valence held.** "REAPPRAISE > VIEW" (odygob6ztdti)
```
+ condition = reappraise → [regulation:reappraise, valence:negative]
− condition = view       → [regulation:look, valence:negative]
task emotion_regulation | compared regulation:reappraise > regulation:look | held valence:negative  pool: 37 papers
```

**Finger tapping: a condition against rest.** "Peak left M1 activation during paretic finger tapping" (u37xpq5jnc7z)
```
+ tapping condition = tap  → [effector:finger]
− tapping condition = rest → (rest kind, no atoms)
task finger_tapping | frame condition_vs_baseline | direction task>baseline | baseline type rest
```
This contrast takes the task's own constructs under the author rule.

**Stroop again, in other frames.**
```
"MCI > normal older adults" (4vaavwgv7hy3): + group MCI, − group normal OAs, + Incongruent, − Congruent
  compared congruency:incongruent > congruency:congruent | frame group_by_condition | direction patients>controls
"neuroticism² and incongruent > congruent" (h4rby545bxcc): + covariate neuroticism², + incongruent, − congruent
  compared congruency:incongruent > congruency:congruent | held previous_congruency (both) | frame correlation
```
Both have the same compared conditions as the plain Stroop example. They are found by an inc > con search but not
pooled with it. The second also holds the previous trial's congruency, a sequence context.

## How well the standardization works

- **Search:** finding "A > B" through the compared atoms and the frame raised precision from 0.37 to 0.75 against
  the old tags (1,085 judged items).
- **Merging:** two analyses from different papers of the same task, with the same compared and held atoms, compare
  the same conditions about 0.85–0.90 of the time (blind judges).
  - Across tasks it drops to 0.43, so cross-task matches are candidates only.
  - Adding the trial phase raised merges in MID and Sternberg tasks from 0.55 to 0.77.
- **Known limits:**
  - Some v4 atoms are wrong, and some values are coarse (`outcome:no_outcome` covers both "avoided loss" and "no
    change").
  - Non-phase context is not yet labelled per condition.
  - An atom set does not say which event an atom belongs to (the cue's congruency against the target's). Exact
    matching keeps such cases apart, and the cells keep the link.
