# Architecture

The package `construct_atlas` (in `src/`) follows a ports-and-adapters (hexagonal) layout. The scripts the pipeline
was first run with live in `legacy/` and are being moved into the package one stage at a time; a stage is moved only
when the package reproduces the script's output on the full corpus byte for byte (`tests/test_parity.py`), and the
script is then deleted.

## Layers

```
            cli.py  (composition root: picks adapters, hands them to use cases)
               |
        application/         use cases: ExportRelease, ApplyAudit, compile_round
               |
   domain/  <--+-->  ports/  rules and the interfaces they need (Protocols)
                       ^
                       |  implemented by
                   adapters/   JSON and TSV files, the Cognitive Atlas dump, the task inventory, the legacy hub
```

- **`domain/`**: pure rules, no I/O. `contrast_identity` (which conditions a contrast compares, within its task;
  the pools), `authors` (the author rule by kind), `carry_trace` (release analyses to current ones), `pooling` (pools and
  their gate; the identity and coarse levels), `benchmark` (sources scored against the release's own constructs),
  `claims` (construct claims about a paper's own conditions; their pooling), `contrast_context` (a contrast's record
  and paper text), `contrast_labels` (the labelling sample, candidates, prompt and checks), `modality` (a contrast's
  modalities and stimulus material), `construct_authors` (pooled constructs as the corpus's construct authors),
  `corpus` (analyses and their author nodes), `hierarchy` (kind-of edges, cycle
  check), `normalization` (concept names onto nodes), `audit` (readers' verdicts into agreed changes; applying them),
  `release` (the release tables and Cognitive Atlas-shaped records; a contrast is an analysis's task and identity).
- **`ports/`**: `catalogs` (ContrastCatalog: the release's hub, for the benchmark only; ConceptRegistry, TaskInventory), `stores` (CorpusRepository, TableSink),
  `services` (PeakSource, FeatureSource, RevisionSource, RowSink, RecordSink; PaperTextSource, Reader, AnalysisSource,
  TopicModel, MapStore: declared for the stages still in `legacy/`), `claims` (PaperTexts, RecordConditions),
  `contrast_context` (RecordAnalyses, PaperText, Tokens, TaskConstructs), `contrast_labels` (LabelStore).
- **`adapters/`**: `files` (JsonCorpusRepository, DirectoryTableSink, CognitiveAtlasDump, JsonTaskInventory),
  `legacy_hub` (LegacyHubCatalog: the only module that imports `legacy/`), `claims` (paper text directories, the
  migration's records with Neurostore's features, construct terms), `contrast_context`, `contrast_labels`
  (LabelDirectory; CodexReader, the `Reader` port through pondie's `CodexCaller`).
- **`application/`**: one module per use case; they take ports, never adapters.
- **`scripts/rebuild_atlas.sh`**: the rebuild as one sequence (docs/REBUILD.md), package commands and legacy scripts.

The dependency rule is tested (`tests/test_architecture.py`): `domain` and `ports` import no I/O modules and nothing
from `adapters`, `application` or `cli`; `application` imports no adapters.

## Commands

```
construct-atlas export-release --corpus-dir DIR --corpus corpus_w_B_release.json --identities EXPORT.tsv.identities.jsonl \
    --constructs analysis_constructs.json --cogat legacy/contrast_hub/cogat_concepts.json --inventory INV \
    --connect ATM/cogat_connect.json --proposals ATM/audit/proposals.json ATM/audit/proposals2.json --out tables
construct-atlas check-features --records feature_parity.jsonl
construct-atlas export-contrasts --peaks PEAKS.tsv --catalog CATALOG.sqlite --inventory INV [--records DIR] [--rule unstated-is-healthy|healthy-only] --out EXPORT.tsv
construct-atlas carry-over --corpus-dir ATM --corpus corpus_w_B.json --peaks PEAKS.tsv --keys KEYS.tsv --catalog CATALOG.sqlite \
    [--phase PHASE.json] [--proposals P.json ...] --out DIR
construct-atlas pool-constructs --corpus-dir DIR --corpus CORPUS.json --identities EXPORT.tsv.identities.jsonl --carried carried.json \
    --claims ITEMS.jsonl:STANCE.json --out DIR
construct-atlas apply-constructs --corpus-dir DIR --corpus-in CORPUS.json --corpus-out OUT.json --constructs analysis_constructs.json
construct-atlas contrast-modality --identities EXPORT.tsv.identities.jsonl --out contrast_modality.json
construct-atlas bench-constructs --corpus-dir ATM --corpus corpus_w_B.json --identities EXPORT.tsv.identities.jsonl --carried carried.json \
    --tiers contrast_constructs_phase.json --hub-dir HUB --legacy-root legacy --inventory INV [--claims NAME=ITEMS:STANCE ... --catalog CATALOG.sqlite] --out DIR
construct-atlas claim-targets --records RECORDS_DIR --catalog CATALOG.sqlite --imaging IMAGING_PAPERS --inventory INV --corpus-dir ATM --corpus corpus_w_B.json \
    --strings string_to_entries.json --taxonomy taxonomy.json --normalize cogat_normalize.json --overrides cogat_overrides.json --out DIR
construct-atlas claim-search --papers DIR [DIR ...] --targets DIR --inventory INV --out ITEMS.jsonl
construct-atlas contrast-context --pool analysis_constructs.json --identities EXPORT.tsv.identities.jsonl --records RECORDS_DIR \
    --catalog CATALOG.sqlite --inventory INV --terms terms.json --tokenizer tokenizer.json [--task-corpus CORPUS.json] \
    [--sources task none | carried] --out CONTEXT.jsonl
construct-atlas label-sample --contexts CONTEXT.jsonl --check-contexts CARRIED_CONTEXT.jsonl --pool analysis_constructs.json \
    --corpus-dir DIR --corpus CORPUS.json --inventory INV --terms terms.json --claims ITEMS:STANCE --cogat COGAT.json --out ITEMS.jsonl
construct-atlas label-contrasts --items ITEMS.jsonl --out LABELS_DIR --model MODEL --effort EFFORT [--limit N] [--pace S]
construct-atlas label-map --labels LABELS_DIR --corpus-dir DIR --corpus CORPUS.json --terms terms.json --cogat COGAT.json \
    --model MODEL --effort EFFORT [--limit N]
construct-atlas label-score --items ITEMS.jsonl --labels LABELS_DIR --corpus-dir DIR --corpus CORPUS.json
construct-atlas compile-audit --result READERS.json --packets PACKETS_DIR --out proposals.json [--inventory INV --moves-out moves.json]
construct-atlas apply-audit --corpus-in IN.json --corpus-out OUT.json --proposals proposals.json --moves moves.json \
    [--normalize cogat_normalize.json --overrides cogat_overrides.json --concepts] [--edges]
```

## Migration

| Stage | Port | Status |
|---|---|---|
| Contrast export: every analysis with peaks, features from records, identities (`export-contrasts`) | PeakSource, FeatureSource, RevisionSource, RowSink, RecordSink | in the package; same rows as the 2026-11-28 recovered export (52,228 contrasts) |
| Release tables with Neurostore links, contrasts as v4 identities | CorpusRepository, ConceptRegistry, TaskInventory, TableSink | in the package (the hub-built `data/` was its last output on the hub) |
| Audit: compile readers' verdicts | (pure) | in the package |
| Audit: apply to a corpus | CorpusRepository | in the package; identical to the corpus in use |
| Concept normalization mapping | (pure) | in the package (`cogat_apply.py` still has the corpus-wide pass) |
| Contrast hub (sides into signatures, labels) | ContrastCatalog | `legacy/contrast_hub/hub.py`, behind `LegacyHubCatalog` |
| Audit: detect candidates, build evidence packets | PaperTextSource, AnalysisSource, TopicModel | `legacy/contrast_hub/audit_candidates.py`, `audit_packets.py` |
| Concept attribution from papers and by model | PaperTextSource, Reader | `legacy/contrast_hub/paper_attribute.py`, `attribute.py`, `claude_extract.py`, `codex_extract.py` |
| Cognitive Atlas normalization, attachment, connection | Reader | `legacy/contrast_hub/cogat_*.py` |
| Contrast identity and pools (docs/V4_CONTRASTS.md §2) | (pure) | in the package (`domain/contrast_identity.py`) |
| Author rule by kind; carry-over per analysis; pooling per identity with its gate (docs/V4_CONTRASTS.md §3-4) | CorpusRepository, PeakSource, RevisionSource, TableSink | in the package (`domain/authors.py`, `carry_trace.py`, `pooling.py`; `carry-over`, `pool-constructs`); the traced map is identical to the 2026-11-28 prototype's |
| Construct benchmark; the coarse level; the claims search on v4 identities (docs/V4_CONTRASTS.md §5) | CorpusRepository, ContrastCatalog, TaskInventory, PaperTexts, RecordConditions | in the package (`domain/benchmark.py`, `claims.py`; `bench-constructs`, `claim-targets`, `claim-search`); the stance model is applied with `legacy/contrast_hub/ft_stance.py apply` |
| Corpus building: modality authors' input, contrast-level construct authors, the analyses the author rule leaves out | CorpusRepository | in the package (`contrast-modality`, `apply-constructs`); `legacy/add_modality.py` adds the modality authors |
| Model fitting, cross-validation, held-out tasks | TopicModel | `legacy/gibbs_init.py`, `cv_abs.py`, `zeroshot_tasks.py` (need the task-networks code) |
| Concept and task maps, MKDAChi2, site data | TopicModel, MapStore | `legacy/construct_map*.py`, `export_taxonomy.py`, `mkda_chi2.py` |
| Earlier pilots (claim classifiers, vocabulary) | | `legacy/`, not planned for the package |

The rebuild after a re-normalization, step by step, is `docs/REBUILD.md`.

## Tests

`pytest` runs the domain tests (small corpora with hand-written expectations) and the architecture test. The parity
tests need `CCA_PARITY_DIR` set to the scripts' working directory and are skipped elsewhere.
