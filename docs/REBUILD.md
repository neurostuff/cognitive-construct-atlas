# Rebuilding the atlas after the labels change

How to rebuild the atlas when ns-pond re-normalizes the corpus: new task labels, new health readings, new contrast
sides. The whole build is one command, `scripts/rebuild_atlas.sh`; the steps below are its steps, in order, each with
what it reads and writes and the check that must pass before the next. Publishing (step 8) is not in it.

The numbers quoted are from the 2026-11-29 shakedown (beast `/data2/james/atlas-catalog-20261128/build-v4b/`, records
migrated to v4b, the export of 58,813 contrasts), against the release corpus `corpus_w_B.json` (27,905 analyses). The
shakedown ran every step; its fits were cut to 6 seeds and 2 bootstraps (step 6). The final run follows the same
commands once every contrast is normalized and connected to constructs (James, 2026-11-29).

## Rules that hold throughout

- Production Neurostore is read in read-only transactions only. Nothing here writes to Neurostore or to the ns-pond
  catalog (opened `mode=ro`). Step 7 reads analysis names from Neurostore's public API (cached).
- beast's GPUs are shared. Before a GPU step, check `nvidia-smi` and the tail of `~/GPU_NOTES.md`; a session holding
  them (in 2026-11: the MeSH ingest, `/data2/james/mesh-epmc-ingest-20261128/YIELD-GPUS`, then wait for `YIELDED`)
  yields to the atlas. The GPU steps log their start and end in `~/GPU_NOTES.md`.
- Claude or Codex runs and TACC jobs cost money: James approves each run. Nothing in the script makes one.
- Every build writes into a new directory. The previous release's files are inputs, never overwritten.

## The command

```bash
ssh beast-proxy
cd /data2/james/atlas-catalog-20261128            # or the new export's directory
git -C ~/cognitive-construct-atlas archive HEAD src legacy inputs scripts | (mkdir -p BUILD/code && tar -x -C BUILD/code)
setsid nohup flock -n BUILD/build.lock BUILD/code/scripts/rebuild_atlas.sh BUILD > BUILD/build.out 2>&1 < /dev/null & disown
```

`rebuild_atlas.sh BUILD [LAST_STEP]` skips a step whose output exists, so a rerun resumes where it stopped, and stops
after LAST_STEP. Each step logs to `BUILD/logs/<step>.log`. Inputs are environment variables with the 2026-11-29
values as defaults:

| variable | default | what |
|---|---|---|
| `RECORDS` | `$ATLAS_INPUTS/records-v4b` | the migrated records (`index.jsonl`, `blobs/`); for the final run, records-v4c |
| `PEAKS` | `$ATLAS_INPUTS/peaks_any.tsv` | every analysis with peaks in each paper's current study: `scripts/export_peaks.sh peaks.tsv` (production, read-only, `sql/peaks.sql`) |
| `KEYS` | `$ATLAS_INPUTS/b_keys.tsv` | the release corpus's analyses' record keys: `scripts/export_peaks.sh keys.tsv analysis_keys` |
| `CATALOG` | `/data/alejandro/projects/ns-pond/catalog/catalog.sqlite` | paper-to-article links, revision maps (read-only) |
| `INVENTORY` | `$ATLAS_INPUTS/claims-bench/inventory.json` | the task inventory (stems, families) |
| `RELEASE_CORPUS` | `$PILOT/atm/corpus_w_B.json` | the previous release's corpus |
| `OLD_PASS` | `$PILOT/vocab/backup-20261128/task_constructs_pass.json` | the claims catalog the release was built on |
| `PILOT` | `/data2/james/construct-claims/work/pilot-results` | the release's legacy working directory, read only (vocabularies, judgements, audits, the fit and map scripts) |

The Python environments are `NSPY` (Neurostore's backend with the record features, `venv-ns-1978`), `TNPY` (NiMARE and
torch, `cbmr-gpu`), `CCPY` (the claims vocabulary, `venv-cc`) and `STPY` (torch on cu128 for the stance model).

For the final run on a new export: refresh `PEAKS` (the revision re-uploads change analysis ids), set `RECORDS` to the
new migration, and use a new `BUILD`.

## 1. Contrast export (`export_contrasts`, ~5 min)

```bash
construct-atlas export-contrasts --peaks $PEAKS --catalog $CATALOG --records $RECORDS --inventory $INVENTORY \
    --rule unstated-is-healthy --out export/export.tsv
```

Which analyses enter the atlas, with their task labels, peaks and identities. Peaks and roles come from production
(every analysis with peaks in the paper's current pipeline study); features come from the paper's record, computed by
Neurostore's own `record_features` (neurostuff/neurostore#1978's columns), as production will hold them once the
records are uploaded. Writes `export/export.tsv` (one row per peak, no header), `export.tsv.identities.jsonl` and
`export.tsv.summary.json`.

- **Contrasts:** an analysis whose coordinate sets belong to several record analyses is several contrasts with the same
  peaks, exported as `<analysis id>#<record analysis id>`. The selection takes the record's `contrast_kind`
  `condition_vs_condition`, `condition_vs_baseline` and `main_effect`.
- **Identities file:** one line per contrast: `analysis`, `neurostore_analysis`, `record_analysis`, `paper`, `tasks`,
  `kind`, `direction` (study_schema's values), `identity` (`task` as inventory stems, `positive`, `negative`, `held`,
  `material`, `frame`), `poolable`, `material`, and `modality` (the analysis's tasks' stimulus and response modalities
  and their stimuli text, for the modality authors).
- **Revisions:** record keys follow the upload's revision verdicts in the catalog's `upload` artifacts.
- **Health rule:** `unstated-is-healthy` (James, 2026-11-28): an analysis whose groups state no health counts as healthy.
- **Check:** the feature code's parity with production, before an export on a new Neurostore:

  ```bash
  ssh -o BatchMode=yes neurostore.org "cd /var/www/store/store && docker compose exec -T store-pgsql17 psql -U postgres -d neurostore -At -v ON_ERROR_STOP=1" \
      < sql/feature_parity.sql | grep -v -E '^(BEGIN|ROLLBACK)$' > feature_parity.jsonl
  construct-atlas check-features --records feature_parity.jsonl
  ```
  2026-11-28: 300 papers, 957 analyses, 0 differences. Then read the summary: papers with a record, peaks left out and
  why.
- **Shakedown:** 58,813 contrasts in 15,469 papers, 25,921 with the record's outcome; `export.tsv` byte-identical to
  the earlier v4b export.

## 2. Carry-over (`carry`, ~5 min)

```bash
construct-atlas carry-over --corpus-dir $PILOT/atm --corpus corpus_w_B.json --peaks $PEAKS --keys $KEYS --catalog $CATALOG --out carry
```

Traces every analysis of the release corpus to its current analysis (same id; same key in the paper's current study;
the upload's revision maps; the same rounded peak set; each only when it names exactly one analysis) and carries its
constructs: the release corpus's concept authors, which already hold the phase readings and the audits' concept
changes. Writes `carry/carried.json`, `carry/carry_map.json`, `carry/carry_over.summary.json`.

- **Shakedown:** 25,013 of 27,905 carried (same id 19,187, revision map 5,400, same peaks 391, same key 35); 2,192 have
  no successor, 110 several with the same peaks, 590 fold onto a successor another analysis already carried. The map's
  targets are identical to the prototype's `carry_map.json`.

## 3. Literature claims (`claim_targets`, `claim_search`, `claim_stance`; CPU ~3 min, then GPU ~30 min)

```bash
construct-atlas claim-targets --records $RECORDS --catalog $CATALOG --imaging $PILOT/imaging_papers --inventory $INVENTORY \
    --corpus-dir $PILOT/atm --corpus corpus_w_B.json --strings $PILOT/vocab/string_to_entries.json \
    --taxonomy $PILOT/atm/artifact_data_v2/taxonomy.json --normalize $PILOT/atm/cogat_normalize.json \
    --overrides $PILOT/atm/cogat_overrides.json --workers 16 --out claims
construct-atlas claim-search --papers $PILOT/corpus_papers --targets claims --inventory $INVENTORY --workers 32 --out claims/items_lit.jsonl
CUDA_VISIBLE_DEVICES=$STANCE_GPU python legacy/contrast_hub/ft_stance.py apply claims/items_lit.jsonl \
    $PILOT/contrast_hub/v7/stance_ft_model claims/lit_pred.json
```

`claim-targets` reads each record's plain comparisons and builds a per-stem dictionary of condition names (a name kept
for a stem when one atom set has more than half its uses, in 2+ papers); `claim-search` finds sentences of the
literature papers naming two of a target task's conditions and a construct term (one of the release corpus's concept
nodes); the fine-tuned DeBERTa stance model (no retrain) credits the construct to the comparison or its reverse. The
result is keyed by `(stem, compared)`. Design and measurements: docs/V4_CONTRASTS.md §5.

- **Shakedown:** targets for 5,521 imaging articles, 196 stems, 5,784 dictionary names; 213,121 items from 267,033
  literature papers (58.7M sentences). Both are the claims benchmark's, record for record (files are written in worker
  order, so compare them as sets).

## 4. Benchmark (`bench`, ~20 min)

```bash
construct-atlas bench-constructs --corpus-dir $PILOT/atm --corpus corpus_w_B.json --identities export/export.tsv.identities.jsonl \
    --carried carry/carried.json --tiers $PILOT/contrast_hub/v7/constructs_dir/contrast_constructs_phase.json \
    --hub-dir $PILOT/contrast_hub/v7 --legacy-root legacy --inventory $INVENTORY \
    --claims literature=claims/items_lit.jsonl:claims/lit_pred.json --catalog $CATALOG --out bench
```

Every construct source scored on the carried analyses whose release constructs were read from the analysis, each
paper left out, thresholds tuned on one half of the papers and reported on the other. **Check:** each level
`pool-constructs` uses (identity pool, coarse, literature claims) still beats the task on the held-out half
(`bench/bench.json`); a level that does not is a design question for James, not a parameter to retune here.
Shakedown, held-out release score: task 0.200, identity pool 0.209, coarse gated 0.237, pool > coarse > literature
0.242, as in docs/V4_CONTRASTS.md §5; the build's own stance labels match the benchmark's on 213,116 of 213,121 items
and give the same constructs per analysis.

## 5. Base corpus, task constructs and the hierarchy (`corpus`, `constructs`, `modality`, `normalize`; ~1 min)

```bash
PYTHONPATH=$TASK_NETWORKS python -m task_networks build export/export.tsv corpus.json
(cd root && python code/build_construct_corpus.py corpus.json corpus_constructs.json both 1)
construct-atlas contrast-modality --identities export/export.tsv.identities.jsonl --out contrast_modality.json
MATERIAL=1 python legacy/add_modality.py corpus_constructs.json corpus_constructs_mat.json
python legacy/contrast_hub/cogat_apply.py corpus_constructs_mat.json cogat_normalize.json $PILOT/atm/cogat_overrides.json corpus_hierarchy.json
```

- **Base corpus:** documents are contrasts, authors their task labels plus the shared pattern; a label in fewer than
  10 papers, rest, and the pseudo-task and animal-behaviour families are not authors; a contrast left with no label is
  dropped, and so is a contrast with the same rounded peaks, labels and side names as another in its paper (most are
  record analyses that repeat a contrast). Shakedown: 54,984 contrasts, 15,196 papers, 198 labels, 2,711 duplicates.
- **Task constructs** (`build_construct_corpus.py`, run in `BUILD/root`, which links `$PILOT/code` and `$PILOT/vocab`
  except two files):
  - a task the release's claims catalog (`OLD_PASS`) covers keeps its constructs from it; a task only the current
    catalog covers takes them from there (25 tasks on 2026-11-29);
  - `inputs/category_constructs.json`: the hand-mapped category tasks, and the tasks the catalogs give no passing
    construct but claims name some for (James, 2026-11-29: take them from claims, map each onto an existing construct
    node, add a construct only when a claim names a new one). Each claim, its node and its evidence is listed under
    `_claims`: catalog claims in 2+ papers at z >= 2, else literature claims the stance model credits to the task in
    3+ articles. 2026-11-29: 11 tasks, 30 claims, every one onto an existing node, no new construct. 8 tasks have no
    claims at all (`_no_claims`) and keep only their family.
  - Shakedown: 190 tasks, 182 with constructs (release: 134, 114).
- **Modality:** each contrast's stimulus and response modality and stimulus material, from its record tasks (58,721
  contrasts with a stimulus modality); `add_modality.py` adds the authors.
- **Cognitive Atlas normalization of the hierarchy**, before constructs are pooled against the tasks': the release's
  `cogat_normalize.json` plus `inputs/cogat_normalize_v4.json`, the judgements for the construct nodes it does not
  cover (2026-11-29, by hand: 170 nodes from tasks new to the corpus; 96 merged into an existing node, 58 kept under
  one, 16 dropped as not constructs). **Check:** no construct node of a task is left unjudged (list the task parents
  that are neither in the release corpus nor in the two judgement files).

## 6. Constructs per analysis and corpus B (`pool`, `authors`, `corrections`; ~1 min)

```bash
construct-atlas pool-constructs --corpus-dir . --corpus corpus_hierarchy.json --identities export/export.tsv.identities.jsonl \
    --carried carry/carried.json --claims claims/items_lit.jsonl:claims/lit_pred.json --out constructs
construct-atlas apply-constructs --corpus-dir . --corpus-in corpus_hierarchy.json --corpus-out corpus_authors.json \
    --constructs constructs/analysis_constructs.json
python legacy/contrast_hub/cogat_attach.py apply corpus_authors.json $PILOT/atm/cogat_attach.json $PILOT/atm/cogat_attach_overrides.json corpus_attached.json
python legacy/contrast_hub/cogat_connect.py apply corpus_attached.json $PILOT/atm/cogat_connect.json corpus_connected.json
construct-atlas apply-audit --corpus-dir . --corpus-in corpus_connected.json --corpus-out corpus_audit1.json \
    --proposals $PILOT/atm/audit/proposals.json --moves $PILOT/atm/audit/task_moves.json --edges
construct-atlas apply-audit --corpus-dir . --corpus-in corpus_audit1.json --corpus-out corpus_w_B.json \
    --proposals $PILOT/atm/audit/proposals2.json --moves $PILOT/atm/audit/task_moves2.json --edges
python $PILOT/code/contrast_hub/fold_duplicates.py corpus_w_B.json corpus_w_B_release.json
```

**The author rule** (`domain/authors.py`, docs/V4_CONTRASTS.md §3), by the record's kind and direction:
`condition_vs_baseline` and `main_effect` take the task's constructs, unless they are `baseline>task` or `negative`,
which take the deactivation author (no direction stated counts as the task side, James 2026-11-29); no task,
`no_contrast` or a group comparison is left out and leaves the corpus; every other kind, including
`condition_vs_condition`, takes the first of: its own carried constructs, its identity's pool, the coarse level (same
task and compared conditions, any held), the literature claims about its compared conditions, its task's constructs.
Each level is gated per identity against the task (leave-one-paper-out). `constructs/analysis_constructs.json` records
each analysis's `rule` and `source`; `constructs/pools.json` every identity carried by 2+ papers.

6. **Labels for the contrast-to-construct model**, for the analyses step 3 leaves with their task's constructs or none
   (run on beast, labelling on the laptop where `codex login` is):

   ```bash
   construct-atlas contrast-context --pool constructs/analysis_constructs.json --identities export.tsv.identities.jsonl \
       --records RECORDS_DIR --catalog CATALOG.sqlite --inventory INV --terms claims/terms.json --tokenizer tokenizer.json \
       --corpus-dir . --task-corpus corpus_w_B_release.json --out context/contrast_context.jsonl
   construct-atlas contrast-context ... --sources carried --out context-carried/contrast_context.jsonl
   construct-atlas label-sample --contexts context/contrast_context.jsonl --check-contexts context-carried/contrast_context.jsonl \
       --pool constructs/analysis_constructs.json --corpus-dir . --corpus corpus_w_B_release.json --inventory INV \
       --terms claims/terms.json --claims claims/items_lit.jsonl:claims/lit_pred.json \
       --cogat legacy/contrast_hub/cogat_concepts.json --out labels/items.jsonl
   scripts/label_contrasts.sh labels/items.jsonl labels/run EFFORT        # resumable; stops at a spent Codex limit
   construct-atlas label-map --labels labels/run --corpus-dir . --corpus corpus_w_B_release.json --terms claims/terms.json \
       --cogat legacy/contrast_hub/cogat_concepts.json --model gpt-6.1-sol --effort low
   construct-atlas label-score --items labels/items.jsonl --labels labels/run --corpus-dir . --corpus corpus_w_B_release.json
   ```

   `contrast-context` writes each identity's record and paper text (`domain/contrast_context.py`); `--sources carried`
   does the same for the analyses with carried constructs, the labels' check set. `label-sample` draws 2,000 identities
   (families by square root, at least 20 each; within a family 60% with paper sentences, 25% record only, 15% no
   text) and 150 check-set identities, at most 2 per paper, split 80/10/10 by paper. Each item holds up to 3 analyses
   from different papers and its candidates: the task's constructs, their kind-of parents, their 2 children with the
   most papers, the constructs its claim sentences name, the 5 the literature claims credit most, and 2 unrelated
   constructs of its family's tasks (`domain/contrast_labels.py`). The labeller judges each candidate fits, too broad,
   too narrow or no, with a quote, and proposes constructs no candidate names. `label-map` maps each proposal onto an
   existing node, by name or by the reader choosing among the 15 nodes with the most similar names (the same
   construct, or the nearest broader one), and flags the ones that are constructs the hierarchy lacks. `label-score`
   reports what is labelled and left, the check set's agreement with its carried constructs, and every proposal with
   its mapping (`proposals.json`, the new constructs first).

Retired with the hub: signatures and lexicon, `corpus_assign.json`, `key_coverage.py`, the NuExtract3 contrast
normalizer (`ft_v2`): task-design-v4 does their work on the v3 vocabulary.

**Corrections.** The release's judgements are applied to the new hierarchy: Cognitive Atlas attachments of parentless
nodes and the add-only connections, then each audit round's task moves and edge removals. The audits' concept changes
and the phase readings are not re-applied: they reach the analyses through carry-over, which carries the release's
corrected constructs (re-applying them would undo the later audit on the analyses both touched). `task_overrides.json`
has been empty since 2026-11-13 and is not a step. The fold writes the copy the maps are built on (duplicate nodes
hung under their twins; documents and node order unchanged, so the fits apply to it).

- **Shakedown, constructs per exported contrast (58,813):** own rule 43,265: carried 16,418, identity pool 1,228,
  coarse 2,087, literature claims 950, task 21,401, none 1,181; task rule 14,264: task 13,283, none 981; deactivation
  1,284; left out 0. With the earlier rule the 3,648 `main_effect` and direction-less baseline contrasts were left out.
  Own-rule contrasts with no contrast-specific constructs (task or none): 22,582 in 14,450 identities (18,987 of them
  plain comparisons, in 12,430 identities).
- **Shakedown, corpus B:** 54,984 analyses in 15,196 papers (release 27,905 in 8,574); construct authors per analysis
  3.51 (2.53), 52,621 with one (27,115), deactivation author on 1,167 (695); 1,350 nodes (1,268), 1,041 construct
  nodes (1,015): 983 shared with the release, 58 new (narrower nodes from the v4 judgements), 32 gone; 962 of the
  shared nodes have the release's parents. Attachment 451, connections 342 edges added; audits: 78 provisional tasks
  added, 27 analyses moved (the release moved 602: the v4 labels already file most of those papers elsewhere), 19
  edges removed. 14 duplicates folded.
- **Check:** used construct nodes with no parent (shakedown 96, release 91) and the parent differences on shared nodes
  (21) are listed before fitting.

## 7. Fits (`fits`, GPU)

`gibbs_init.py fit corpus_w_B.json 30 OUT SEED 1000 [RESAMPLE]`: K = 30 (James, 2026-11-13), 100 Gibbs-initialized
seeds (100-199) and 50 paper bootstraps (seeds 500-549, resamples 0-49), s = 100, `PYTHONHASHSEED=0`. The v4 corpus has
187M token-author pairs (the release's 77M), which do not fit one 8 GB GPU: each fit runs on a GPU pair
(`GPU_PAIRS`, default `0,1 2,3`; `GIBBS_DEVICE` lists the devices), one worker per pair, each starting once its GPUs
are idle. A rerun queues only the fits not yet written.

- **Cost:** about 1,250 s per fit on a pair (Gibbs 720 s, EM 160-230 iterations), so the 150 fits take about 26 h on
  beast's four GPUs (the release's took 850-950 s each on one GPU). The shakedown ran seeds 100-105 and bootstraps
  0-1 only.
- **Check:** the ensemble summary of step 8's `construct_maps_ensemble.py` (most typical seed, networks recurring in
  >= 80% of seeds, construct reliability, seed and bootstrap bands) against the release's (`release_wB30_post2.log`:
  12 of 30 networks recurring, reliability median 0.862, bootstrap band median width 4.344). Shakedown, on its 6 seeds
  and 2 bootstraps: 13 of 30 recurring, reliability median 0.862 (>= 0.8 for 73%, release 76%), enrichment median
  0.599 (0.610); its bands are not comparable with so few fits.

## 8. Release tables, maps and page data (`release`, `maps`)

```bash
construct-atlas export-release --corpus-dir . --corpus corpus_w_B_release.json --identities export/export.tsv.identities.jsonl \
    --constructs constructs/analysis_constructs.json --cogat legacy/contrast_hub/cogat_concepts.json --inventory $INVENTORY \
    --connect $PILOT/atm/cogat_connect.json --proposals $PILOT/atm/audit/proposals.json $PILOT/atm/audit/proposals2.json --out tables
```

then the release's map scripts from `$PILOT/code` on the fits (`maps` in the script): `construct_maps_ensemble.py`
(construct and task maps, the ensemble summary), `export_taxonomy.py` (MKDAChi2, page data), `export_contrast_maps.py`
and `contrast_model_maps.py` (maps of every contrast in the release tables with >= 10 analyses from >= 5 papers),
`export_networks.py`, `export_analyses.py` (analysis listings; names from Neurostore's public API, cached in
`maps/neurostore_names`, seeded from the release's cache).

- **Release tables** (`tables/`): a contrast is an analysis's task and its identity (`task|positive>negative|held`,
  labelled `positive > negative (held: ...)`); `analyses.tsv` keeps a split contrast's atlas id
  (`<id>#<record analysis>`), links its Neurostore analysis, and gives the construct source of step 6. Shakedown:
  54,984 analyses, 46,819 with a contrast, 30,867 contrasts (release 12,602), 193 tasks of which 8 provisional (218,
  78), 1,041 concepts, 711 in the Cognitive Atlas (742), 109,019 contrast-concept assertions (35,438).
- **Maps and page data** (`maps/`, `page_data/`), shakedown: construct maps for 1,041 constructs (release 1,013), task
  maps for 202 tasks; MKDAChi2 for 1,027 constructs and 194 tasks; contrast maps for 110 of the 30,867 contrasts in 51
  tasks (release 208 of 12,602 in 73; identities split what the hub's signatures pooled), contrast model reliability
  median 0.942 (0.948); analysis listings for 54,984 analyses in 15,196 studies, no name missing. ~55 min on CPU.
- **Check:** `export_analyses.py`'s counts differing from the page's (shakedown: 0 constructs, 0 tasks).

## 9. Publish (James approves)

The site page (`site/`, `gh-pages`), the release tables, and the maps (planned: a Hugging Face dataset). Update any
numbers quoted elsewhere (the OHBM abstract) from the new release tables.
