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

## 1. Contrast export (package; being changed, see V4_CONTRASTS.md §1)

Which analyses enter the atlas, with their task labels and peaks. Peaks and roles come from production Neurostore
(they come from the coordinate parse, which re-normalizing does not change). Features (task labels, health, scope,
measure, effect kind) and, where production has none, the outcome come from the paper's current record in the
ns-pond catalog, computed by Neurostore's own `record_features`. The export is what production will hold once the
records are uploaded.

```bash
scripts/export_peaks.sh peaks.tsv          # production, read-only
construct-atlas export-contrasts --peaks peaks.tsv --catalog /data/alejandro/projects/ns-pond/catalog/catalog.sqlite \
    --rule unstated-is-healthy --out export.tsv     # ~2.5 min on beast; writes export.tsv.summary.json
```

- **Today's command reads only analyses that already have production features** (`sql/peaks.sql`). That loses every
  analysis whose current record is not uploaded yet: 19,244 on 2026-11-28, so 32,952 analyses instead of 52,228. The
  change (V4_CONTRASTS.md §1): read every analysis with peaks in the paper's current pipeline study, take the record's
  outcome for result analyses production left without one, and follow the upload's revision maps from record keys to
  current keys.
- **Environment:** `export-contrasts` imports Neurostore's backend. Make a venv with the release Neurostore runs
  (`uv venv -p 3.14 venv-ns && VIRTUAL_ENV=venv-ns uv pip install -e <neurostore>/store/backend -e .`). Its config
  needs `CACHE_REDIS_URL` set at import; the adapter sets a dummy value.
- **Health rule:** `unstated-is-healthy` (James, 2026-11-28) also keeps analyses whose groups state no health;
  `healthy-only` is the original export's rule.
- **Checks:**
  - Parity of the feature code, before the export: recompute production's features from production's own stored
    records for a random sample of papers; every column must match, or the command exits non-zero.
    2026-11-28: 300 papers, 957 analyses, 0 differences.

    ```bash
    ssh -o BatchMode=yes neurostore.org "cd /var/www/store/store && docker compose exec -T store-pgsql17 psql -U postgres -d neurostore -At -v ON_ERROR_STOP=1" \
        < sql/feature_parity.sql | grep -v -E '^(BEGIN|ROLLBACK)$' > feature_parity.jsonl
    construct-atlas check-features --records feature_parity.jsonl
    ```
  - Read the summary: papers from the catalog vs fallback, analyses left out because no record names them, and the
    share of analyses whose features equal production's (task labels 58%, health 96%, effect kind 98% on 2026-11-28).
    A large shift in anything but the task labels means the records changed more than the labels.
  - Against the previous release: how many of its analyses reach the new export (step 4's carry-over count) and why
    the rest do not (`why_lost.py`, `why_succ.py` in the 2026-11-28 work directory). A loss that is not explained by
    the new labels is a bug to fix before going on.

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

## 4. Contrast-level construct authors (to build; design in V4_CONTRASTS.md)

Corpus B gives a condition comparison its own constructs, not its task's. The contrast's identity and kind now come
from the record (task-design-v4: kind, measure, baseline type, manipulated axes, each side's v3 atoms), not from the
contrast hub, so this step is:

1. **Identity.** Read each analysis's condition comparison from its record: `(task, compared, held)`, where
   `compared` is the condition atoms only one side's cells carry, and `held` those both sides carry, without the
   stimulus material, which is a separate attribute a user may split on (V4_CONTRASTS.md §2). Comparisons are
   normalized within their task. Only plain comparisons (`condition_vs_condition`) are pooled.
2. **Authors by stated kind.** `condition_vs_baseline`, `task>baseline`: the task's constructs; `baseline>task`: the
   deactivation author. `condition_vs_condition`: the contrast's own constructs (below), none until it has some.
3. **Carry-over per analysis.** Trace every analysis of the previous release to its current analysis (same id; same
   key in the paper's current study; the upload's revision map; identical rounded peak set) and carry its
   contrast-level constructs, phase reading and audit verdict. 2026-11-28: 22,114 of 27,905 traced into the
   recovered export; 2,509 more need a 27B re-record of their paper against the current parse (TACC SUs, James
   approves); about 600 changed with the new labels; 2,192 were removed by revisions.
4. **Pooling per identity.** An identity's constructs are the ones its carried analyses from 2+ papers agree on.
   New analyses take their identity's pool. Looser matches (another task, another `held`, superset atoms) are
   candidates a verifier admits. Gate first: leave-one-paper-out agreement with the carried analyses' own
   constructs against the task fallback; pool only where it beats the fallback.
5. **Fill, for identities nothing reaches**, each scored on held-out carried identities before use:
   - claims, no LLM: `legacy/contrast_hub/condition_search.py` over sentences naming the identity's conditions
     (targets from the record's condition names and atoms), the fine-tuned DeBERTa stance classifier
     (`contrast_hub/v7/stance_ft_model`, no retrain needed), `cond_pool.py` across papers;
   - Claude attribution per identity, one reading for all its analyses (James approves the run).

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
