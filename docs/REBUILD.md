# Rebuilding the atlas after the labels change

How to rebuild the atlas when ns-pond re-normalizes the corpus: new task labels, new health readings, new contrast
sides. The steps run in order; each lists its command, what it reads and writes, how long it takes, and the check
that must pass before the next step. Status: **package** (a `construct-atlas` command, tested), **legacy** (a script
in `legacy/`, run as it was for the current release), **to build** (designed here, not yet code).

First full use: 2026-11-28, after the task-design-v4 normalize of the ns-pond catalog (71,106 papers). The numbers
quoted below are from that run (beast `/data2/james/atlas-catalog-20261128/`).

## Rules that hold throughout

- Production Neurostore is read in read-only transactions only. Nothing here writes to Neurostore or to the ns-pond
  catalog (opened `mode=ro`).
- beast's GPUs are shared. Before a GPU step, ask the session holding them (in 2026-11: the MeSH ingest's
  `YIELD-GPUS` file in `/data2/james/mesh-epmc-ingest-20261128/`, then wait for `YIELDED`); tell it when done.
- Claude or Codex runs (paper readings, attribution) and TACC jobs cost money: James approves each run.
- Every step writes into a new dated work directory. The previous release's files are inputs, never overwritten.

## 1. Contrast export (package)

Which analyses enter the atlas, with their task labels, peaks and contrast identities. Peaks and roles come from
production Neurostore (from the coordinate parse, which re-normalizing does not change): every analysis with peaks in
the paper's current pipeline study. Features (task labels, health, scope, measure, effect kind, the contrast kind and
facets) and, where production has no outcome, the outcome of a result analysis come from the paper's current record,
computed by Neurostore's own `record_features`; record keys follow the upload's revision maps. The export is what
production will hold once the records are uploaded.

```bash
scripts/export_peaks.sh peaks.tsv                  # production, read-only: sql/peaks.sql
scripts/export_peaks.sh keys.tsv analysis_keys     # sql/analysis_keys.sql, for step 4
construct-atlas export-contrasts --peaks peaks.tsv --catalog /data/alejandro/projects/ns-pond/catalog/catalog.sqlite \
    --inventory legacy/contrast_hub/task_inventory_v3_9e96082b.json --rule unstated-is-healthy --out export.tsv
    # ~2 min on beast. Writes export.tsv, export.tsv.identities.jsonl, export.tsv.summary.json
```

- **Records:** by default the catalog's current `normalize` records. `--records DIR` reads the migration's records instead
  (`DIR/index.jsonl`, one line per article with its `blob`, and `DIR/blobs/xx/<blob>.json.gz`; an article with a null
  blob has no record). The catalog is still read, for the paper-to-article links and the revision maps.
- **Contrasts:** an analysis whose coordinate sets belong to several record analyses is several contrasts with the same
  peaks (5.5% of analyses): each is exported under the document id `<analysis id>#<record analysis id>`; an analysis
  with one keeps its id. The selection takes the record's `contrast_kind` `condition_vs_condition`,
  `condition_vs_baseline` and `main_effect` (Neurostore's `effect_kind` is gone at #1978); the export's effect column
  says `simple_effect` for `main_effect`, `contrast` for the others.
- **Revisions:** Neurostore's `record_features` follows the uploaded parse's revision verdicts. They are read from the
  catalog's `upload` artifacts (the blob is the uploaded coordinate parse, with `revision_of` and
  `verdicts: [{key, verdict, replaced_by}]`) for the chain from the parse the record read to the current one. The blob
  holds only the last step: the two papers with an earlier step are listed in the summary.
- **Identities file:** one JSON line per exported analysis: `analysis` (the document id), `neurostore_analysis`, `record_analysis`, `paper`, `tasks`, `kind`, `direction`,
  `identity` (`task` as inventory stems, `positive`, `negative`, `held`, `material`, `frame`), `poolable`, `material`.
  It reads Neurostore's #1978 columns (`task_ids`, `contrast_kind`, `contrast_positive_facets`,
  `contrast_negative_facets`, `contrast_held_facets`) and `contrast_direction` (study_schema's values: `task>baseline`, `baseline>task`, `patients>controls`, `controls>patients`, `positive`, `negative`, `none`); with a Neurostore that lacks them (the
  release, v0.26) every analysis has no kind and step 4 leaves it out.
- **Environment:** `export-contrasts` imports Neurostore's backend. Make a venv with the Neurostore that has the
  record features (`uv venv -p 3.14 venv-ns && VIRTUAL_ENV=venv-ns uv pip install -e <neurostore>/store/backend -e .`).
  Its config needs `CACHE_REDIS_URL` set at import; the adapter sets a dummy value.
- **Health rule:** `unstated-is-healthy` (James, 2026-11-28) also keeps analyses whose groups state no health;
  `healthy-only` is the original export's rule.
- **2026-11-29 run** (release Neurostore's features, before #1978): 52,228 contrasts, byte-identical to the prototype's
  recovered export (`export_recovered_unstated-is-healthy.tsv`); 30 matched through a revision map, 19,274 with the
  record's outcome.
- **Checks:**
  - Parity of the feature code, before the export: recompute production's features from production's own stored
    records for a random sample of papers; every column must match, or the command exits non-zero.
    2026-11-28: 300 papers, 957 analyses, 0 differences.

    ```bash
    ssh -o BatchMode=yes neurostore.org "cd /var/www/store/store && docker compose exec -T store-pgsql17 psql -U postgres -d neurostore -At -v ON_ERROR_STOP=1" \
        < sql/feature_parity.sql | grep -v -E '^(BEGIN|ROLLBACK)$' > feature_parity.jsonl
    construct-atlas check-features --records feature_parity.jsonl
    ```
  - Read the summary: papers with a record, peaks left out and why (no record for the paper; the record does not name
    the analysis; not a significant effect; not selected), contrasts with the
    record's outcome.
  - Against the previous release: step 4's carry-over counts, and why the rest do not reach the export
    (`why_lost.py`, `why_succ.py` in the 2026-11-28 work directory). A loss that is not explained by the new labels is
    a bug to fix before going on.

## 2. Base corpus (legacy: task-networks)

```bash
PY=/data/james/vbm-meta-20261108/cbmr-gpu/bin/python
PYTHONPATH=/data/james/agents/dev/task-networks-repro/repo/src $PY -m task_networks build export.tsv corpus.json
```

Documents are contrasts, authors their task labels plus the shared-pattern author. A label in fewer than 10 papers
(`--min-papers`), rest, and labels of the pseudo-task and animal-behaviour families are not authors; a contrast left
with no label is dropped, and so is a duplicate analysis within a paper (same rounded peaks, labels and sides). Check:
the contrast and paper counts in `stats` against step 1.

## 3. Task constructs and the hierarchy (legacy)

From `pilot-results/` on beast (`/data2/james/construct-claims/work/pilot-results`):

```bash
python code/build_construct_corpus.py corpus.json corpus_constructs.json both 1
MATERIAL=1 python code/add_modality.py corpus_constructs.json corpus_constructs_mat.json
```

- A task's constructs come from the construct-claim catalog (`vocab/task_constructs_pass.json`, 313 tasks on
  2026-11-28). Category tasks that are never searched by name are hand-mapped in `vocab/category_constructs.json`.
- **Check before going on:** list the corpus's tasks with no construct (`construct_build.tasks_with_constructs` vs
  `tasks`). A new label from the normalizer with no entry needs claims (the claim chain, `code/chain_increment.sh`,
  GPU) or a hand mapping that James approves. On 2026-11-28 the new sense tasks (touch, gustatory, olfactory,
  visceral, acupuncture) and the widened pain task needed hand mappings.

## 4. Contrast-level construct authors (package; design in V4_CONTRASTS.md)

Corpus B gives a condition comparison its own constructs, not its task's. The contrast's identity and kind come from the
record (task-design-v4), not from the contrast hub. Three commands; the author rule is applied by the third.

1. **Identity** (step 1's identities file): `(task, compared, held)` with the material kept apart; only plain
   comparisons (`condition_vs_condition`) are pooled (`domain/contrast_identity.py`).
2. **Carry-over per analysis:**

   ```bash
   construct-atlas carry-over --corpus-dir ATM --corpus corpus_w_B.json --peaks peaks.tsv --keys keys.tsv \
       --catalog CATALOG.sqlite [--phase PHASE_ATTRIBUTION.json] [--proposals ATM/audit/proposals.json ...] --out carry/
   ```

   Traces every analysis of the release corpus to its current analysis (same id; same key in the paper's current study;
   the upload's revision maps; the same rounded peak set; each only when it names exactly one analysis). Writes
   `carry/carried.json` (successor id: `from`, `how`, `constructs`, `phase`, `audited`), `carry/carry_map.json` (every
   traced analysis with its successor or none) and `carry/carry_over.summary.json`. The constructs are the corpus's
   concept authors, which already have the phase readings and the audits' changes applied; `phase` and `audited` flag
   the analyses that had a phase reading (`--phase`, keys are analysis ids) or an audit verdict (`--proposals`).
   2026-11-29: 25,013 of 27,905 reach a current analysis (22,114 of them are in the export); 2,192 have no successor and
   110 several with the same peaks (590 more fold onto a successor another analysis already carried). The traced map
   is identical to the prototype's `carry_map.json`.
3. **Constructs per analysis:**

   ```bash
   construct-atlas pool-constructs --corpus-dir CORPUS_DIR --corpus corpus_constructs_mat.json \
       --identities export.tsv.identities.jsonl --carried carry/carried.json --out constructs/
   ```

   Writes `constructs/analysis_constructs.json` (per exported analysis: `rule`, `constructs`, `source` or the
   `reason` it is left out), `constructs/pools.json` (every identity carried by 2+ papers, with its pool, the gate's
   scores and agreement counts, and whether it is used) and `constructs/pool_constructs.summary.json`. The corpus
   supplies the tasks' constructs and the hierarchy.

   By the record's kind and direction (`domain/authors.py`): `condition_vs_baseline` `task>baseline` and `main_effect`
   `positive` take the task's constructs; `baseline>task` and `main_effect` `negative` the deactivation author;
   no task, `no_contrast`, a group comparison (`patients>controls`, `controls>patients`), or a baseline or main effect with no task-side or deactivation direction is left out and listed with its reason;
   every other kind, including `condition_vs_condition`, takes the most specific of: its own carried constructs, its
   identity's pool, its task's constructs.

   A pool: a construct a strict majority of an identity's carried papers carry (a paper votes for each construct any of
   its analyses there carries), with at least 2 papers. The gate (`domain/pooling.py`): for each carried analysis,
   leave its paper out and predict its constructs from the pool of the others and from the task; score each exact (1),
   parent or child along the hierarchy (0.5) or different (0); an identity's pool is used only when its mean beats the
   task's. An identity with one paper cannot be scored.
4. **Candidates** (looser matches: another `held`, another task, superset atoms) are not built: a verifier admits each,
   and none exists yet.
5. **Fill, for identities nothing reaches**, each scored on held-out carried identities before use (not built):
   - claims, no LLM: `legacy/contrast_hub/condition_search.py` over sentences naming the identity's conditions
     (targets from the record's condition names and atoms), the fine-tuned DeBERTa stance classifier
     (`contrast_hub/v7/stance_ft_model`, no retrain needed), `cond_pool.py` across papers;
   - Claude attribution per identity, one reading for all its analyses (James approves the run).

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

## 5. Corrections (legacy, applied in this order)

1. `within_corpus.py` keeps only within-task condition comparisons (the sample).
2. `cogat_apply.py` normalizes construct nodes onto the Cognitive Atlas (`cogat_normalize.json`, `cogat_overrides.json`).
3. Attachment and connection judgements (`cogat_attach.json`, `cogat_connect.json`).
4. Phase constructs (`phase_apply.py`), task overrides (`task_overrides.py`).
5. Audits: `construct-atlas apply-audit` (package) with each round's proposals and task moves.
6. `fold_duplicates.py` folds duplicate construct nodes under their twins (the release corpus).

The corpus records each step under its own key (`construct_build`, `construct_authors`, `cogat_normalization`,
`within_task`, `attach`, `connect`, `task_overrides`, `phase_constructs`, `audit`): read them to see how a corpus was
made.

## 6. Fits (legacy, GPU)

`pilot-results/atm/queue_w30.sh`: K = 30 (James, 2026-11-13), 100 Gibbs-initialized seeds and 50 paper bootstraps,
s = 100, 1000 iterations, `PYTHONHASHSEED=0`. About 3 h on beast's four GPUs. Check: the seed-recurrence and
reliability summary against the previous release (`atm/network_stability.txt`).

## 7. Maps, page data and release tables

`pilot-results/atm/release_wB30_post2.sh` (legacy: construct maps, MKDAChi2, page data, contrast maps, networks,
analysis listings), then `construct-atlas export-release` (package) for the release tables in `data/`.

## 8. Publish

The site page (`site/`, `gh-pages`), the release tables, and the maps (planned: a Hugging Face dataset). Update any
numbers quoted elsewhere (the OHBM abstract) from the new release tables.
