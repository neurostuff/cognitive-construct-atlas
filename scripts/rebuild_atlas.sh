#!/bin/bash
# The atlas rebuild, docs/REBUILD.md steps 1-8, as one sequence; publishing (step 9) is not in it. Run on beast:
#   scripts/rebuild_atlas.sh BUILD_DIR [LAST_STEP]
# Each step writes into BUILD_DIR and is skipped when its output exists, so a rerun resumes. LAST_STEP stops after
# that step (export_contrasts, carry, claim_targets, claim_search, claim_stance, bench, corpus, constructs, modality,
# normalize, pool, authors, corrections, release, mkda, fits, maps). LAST=mkda stops before the fits.
# Inputs are the variables below; override them in the environment for a new export (records-v4c).
set -euo pipefail
B=$(realpath -m "$1"); LAST=${2:-maps}
REPO=$(cd "$(dirname "$0")/.." && pwd)
A=${ATLAS_INPUTS:-/data2/james/atlas-catalog-20261128}
PR=${PILOT:-/data2/james/construct-claims/work/pilot-results}   # the release's legacy working directory (read only)
CATALOG=${CATALOG:-/data/alejandro/projects/ns-pond/catalog/catalog.sqlite}
RECORDS=${RECORDS:-$A/records-v4b}
PEAKS=${PEAKS:-$A/peaks_any.tsv}        # sql/peaks.sql on production, read-only
KEYS=${KEYS:-$A/b_keys.tsv}             # sql/analysis_keys.sql for the release corpus's analyses
INVENTORY=${INVENTORY:-$A/claims-bench/inventory.json}
RELEASE=${RELEASE_CORPUS:-$PR/atm/corpus_w_B.json}
OLD_PASS=${OLD_PASS:-$PR/vocab/backup-20261128/task_constructs_pass.json}   # the claims catalog the release was built on
STPY=${STPY:-/data/alejandro/iw-post/.venv/bin/python}           # torch on cu128: the stance model
NSPY=${NSPY:-$A/venv-ns-1978/bin/python}                       # Neurostore's backend with the record features
TNPY=${TNPY:-/data/james/vbm-meta-20261108/cbmr-gpu/bin/python} # NiMARE, torch: task-networks, fits, maps
CCPY=${CCPY:-/data2/james/construct-claims/venv-cc/bin/python}  # the claims vocabulary code
TN=${TASK_NETWORKS:-/data/james/agents/dev/task-networks-repro/repo/src}
export PYTHONHASHSEED=0 NLTK_DATA=${NLTK_DATA:-/data2/james/construct-claims/nltk_data}
LEG=$REPO/legacy; CH=$LEG/contrast_hub
cca() { PYTHONPATH=$REPO/src "$NSPY" -P -m construct_atlas.cli "$@"; }
mkdir -p "$B/logs"; cd "$B"
step() {   # step NAME OUTPUT: run the function NAME unless OUTPUT exists; stop after LAST
  if [ -e "$2" ]; then echo "$(date -Is) $1: $2 exists, skipped"
  else echo "$(date -Is) $1"; "$1" > "logs/$1.log" 2>&1 || { echo "$1 failed: logs/$1.log"; exit 1; }; tail -3 "logs/$1.log"; fi
  [ "$1" != "$LAST" ] || exit 0
}

# 1. the contrast export (identities with modality)
export_contrasts() { mkdir -p export; cca export-contrasts --peaks "$PEAKS" --catalog "$CATALOG" --records "$RECORDS" \
  --inventory "$INVENTORY" --rule unstated-is-healthy --out export/export.tsv; }
# 2. the release's analyses traced to the current ones, with their constructs
carry() { cca carry-over --corpus-dir "$(dirname "$RELEASE")" --corpus "$(basename "$RELEASE")" --peaks "$PEAKS" \
  --keys "$KEYS" --catalog "$CATALOG" --out carry; }
# 3. the literature claims: targets and the per-stem dictionary from the records, the sentences naming a target
# task's conditions and a construct, the stance model's reading of each (GPU STANCE_GPU, logged in ~/GPU_NOTES.md)
claim_targets() { cca claim-targets --records "$RECORDS" --catalog "$CATALOG" --imaging "$PR/imaging_papers" \
  --inventory "$INVENTORY" --corpus-dir "$(dirname "$RELEASE")" --corpus "$(basename "$RELEASE")" \
  --strings "$PR/vocab/string_to_entries.json" --taxonomy "$PR/atm/artifact_data_v2/taxonomy.json" \
  --normalize "$PR/atm/cogat_normalize.json" --overrides "$PR/atm/cogat_overrides.json" --workers 16 --out claims; }
claim_search() { cca claim-search --papers "$PR/corpus_papers" --targets claims --inventory "$INVENTORY" --workers 32 \
  --out claims/items_lit.jsonl; }
claim_stance() {
  local g=${STANCE_GPU:-0}
  until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$g")" -lt 1000 ]; do sleep 120; done
  echo "$(date '+%F %T') atlas claims stance (construct-atlas build $B): GPU $g" >> ~/GPU_NOTES.md
  CUDA_VISIBLE_DEVICES=$g PYTHONPATH=$CH "$STPY" -P "$CH/ft_stance.py" apply claims/items_lit.jsonl \
    "$PR/contrast_hub/v7/stance_ft_model" claims/lit_pred.json
  echo "$(date '+%F %T') atlas claims stance (construct-atlas build $B): done, GPU $g free" >> ~/GPU_NOTES.md
}
# 4. every construct source scored on the carried analyses, each paper left out (docs/V4_CONTRASTS.md §5): the levels
# pool-constructs uses must keep beating the task here
bench() { cca bench-constructs --corpus-dir "$(dirname "$RELEASE")" --corpus "$(basename "$RELEASE")" \
  --identities export/export.tsv.identities.jsonl --carried carry/carried.json \
  --tiers "$PR/contrast_hub/v7/constructs_dir/contrast_constructs_phase.json" --hub-dir "$PR/contrast_hub/v7" \
  --legacy-root "$LEG" --inventory "$INVENTORY" --claims literature=claims/items_lit.jsonl:claims/lit_pred.json \
  --catalog "$CATALOG" --out bench; }
# 5. base corpus: documents are contrasts, authors their task labels and the shared pattern
corpus() { PYTHONPATH=$TN "$TNPY" -m task_networks build export/export.tsv corpus.json; }
# 5. task constructs and the hierarchy: a task the release's claims catalog covers keeps its constructs from it; a task
# only the current catalog covers takes them from there; this repo's category and claims mapping for the rest
constructs() {
  rm -rf root; mkdir -p root/vocab; ln -s "$PR/code" root/code
  for f in "$PR"/vocab/*; do
    case "$(basename "$f")" in category_constructs.json|task_constructs_pass.json) ;; *) ln -s "$f" root/vocab/ ;; esac
  done
  cp "$REPO/inputs/category_constructs.json" root/vocab/
  "$CCPY" -I -c 'import json, sys
old, new = (json.load(open(p)) for p in sys.argv[1:3])
json.dump({**new, **{t: v for t, v in old.items() if v}}, open(sys.argv[3], "w"))' \
    "$OLD_PASS" "$PR/vocab/task_constructs_pass.json" root/vocab/task_constructs_pass.json
  (cd root && "$CCPY" code/build_construct_corpus.py "$B/corpus.json" "$B/corpus_constructs.json" both 1)
}
# 5. modality and material authors, from the export's record tasks
modality() { cca contrast-modality --identities export/export.tsv.identities.jsonl --out contrast_modality.json
  MATERIAL=1 "$TNPY" "$LEG/add_modality.py" corpus_constructs.json corpus_constructs_mat.json; }
# 5. the hierarchy normalized onto the Cognitive Atlas (the release's judgements and this repo's for the nodes they
# do not cover), before constructs are pooled against the tasks'
normalize() {
  "$TNPY" -I -c 'import json, sys
old, new = (json.load(open(p)) for p in sys.argv[1:3])
json.dump({**old, **{k: v for k, v in new.items() if not k.startswith("_")}}, open(sys.argv[3], "w"), indent=1)' \
    "$PR/atm/cogat_normalize.json" "$REPO/inputs/cogat_normalize_v4.json" cogat_normalize.json
  "$TNPY" "$CH/cogat_apply.py" corpus_constructs_mat.json cogat_normalize.json "$PR/atm/cogat_overrides.json" corpus_hierarchy.json
}
# 6. constructs per analysis: own, identity pool, coarse, literature claims, task
pool() { cca pool-constructs --corpus-dir . --corpus corpus_hierarchy.json --identities export/export.tsv.identities.jsonl \
  --carried carry/carried.json --claims claims/items_lit.jsonl:claims/lit_pred.json --out constructs; }
# 6. the constructs as authors; the analyses the author rule leaves out leave the corpus
authors() { cca apply-constructs --corpus-dir . --corpus-in corpus_hierarchy.json --corpus-out corpus_authors.json \
  --constructs constructs/analysis_constructs.json; }
# 6. attachment and connection judgements, the audits' task moves and edge removals, the folded copy
corrections() {
  "$TNPY" "$CH/cogat_attach.py" apply corpus_authors.json "$PR/atm/cogat_attach.json" "$PR/atm/cogat_attach_overrides.json" corpus_attached.json
  "$TNPY" "$CH/cogat_connect.py" apply corpus_attached.json "$PR/atm/cogat_connect.json" corpus_connected.json
  cca apply-audit --corpus-dir . --corpus-in corpus_connected.json --corpus-out corpus_audit1.json \
    --proposals "$PR/atm/audit/proposals.json" --moves "$PR/atm/audit/task_moves.json" --edges
  cca apply-audit --corpus-dir . --corpus-in corpus_audit1.json --corpus-out corpus_w_B.json \
    --proposals "$PR/atm/audit/proposals2.json" --moves "$PR/atm/audit/task_moves2.json" --edges
  "$TNPY" "$PR/code/contrast_hub/fold_duplicates.py" corpus_w_B.json corpus_w_B_release.json
}
# 7. fits: K = 30, 100 Gibbs-initialized seeds (100-199) and 50 paper bootstraps (seeds 500-549, resamples 0-49),
# 1000 iterations. The v4 corpus needs two 8 GB GPUs per fit: one worker per GPU pair in GPU_PAIRS, each waiting until
# its GPUs are idle; logged in ~/GPU_NOTES.md. A rerun queues only the fits not yet written.
fits() {
  mkdir -p fits/seeds fits/boot; Q=fits/queue.txt; : > $Q
  for s in $(seq 100 199); do [ -e fits/seeds/gibbs_s${s}_n.npy ] || echo "gibbs $s" >> $Q; done
  for b in $(seq 0 49); do [ -e fits/boot/gibbs_s$((500 + b))_n.npy ] || echo "boot $b" >> $Q; done
  idle() { local g; for g in ${1//,/ }; do
    [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$g")" -lt 1000 ] || return 1; done; }
  worker() {
    local gs=$1 J kind i s out rc
    until idle "$gs"; do sleep 120; done
    echo "$(date '+%F %T') atlas fits (construct-atlas build $B): K = 30 queue on GPUs $gs" >> ~/GPU_NOTES.md
    while J=$(flock $Q.lock sh -c "head -1 $Q; sed -i 1d $Q") && [ -n "$J" ]; do
      read -r kind i <<< "$J"
      if [ "$kind" = gibbs ]; then s=$i; out=fits/seeds/gibbs_s$s; set -- $s 1000; else s=$((500 + i)); out=fits/boot/gibbs_s$s; set -- $s 1000 $i; fi
      rc=0; CUDA_VISIBLE_DEVICES=$gs GIBBS_DEVICE=$(echo "$gs" | awk -F, '{for (k = 0; k < NF; k++) printf "%scuda:%d", (k ? "," : ""), k}') \
        PYTHONPATH=$TN "$TNPY" "$LEG/gibbs_init.py" fit corpus_w_B.json 30 "$out" "$@" > "$out.log" 2>&1 || rc=$?
      echo "$(date -Is) gpus $gs $kind $i exit $rc"
      [ $rc -eq 0 ] || break
    done
    echo "$(date '+%F %T') atlas fits (construct-atlas build $B): queue done, GPUs $gs free" >> ~/GPU_NOTES.md
  }
  for gs in ${GPU_PAIRS:-0,1 2,3}; do worker "$gs" & sleep 2; done; wait
  [ "$(ls fits/seeds/*_n.npy | wc -l)" -eq 100 ] && [ "$(ls fits/boot/*_n.npy | wc -l)" -eq 50 ] && touch fits/done
}
# 8. release tables: tasks, contrasts (task and identity), concepts, their relations, every analysis
release() { cca export-release --corpus-dir . --corpus corpus_w_B_release.json --identities export/export.tsv.identities.jsonl \
  --constructs constructs/analysis_constructs.json --cogat "$CH/cogat_concepts.json" --inventory "$INVENTORY" \
  --connect "$PR/atm/cogat_connect.json" --proposals "$PR/atm/audit/proposals.json" "$PR/atm/audit/proposals2.json" --out tables; }
# 8. MKDAChi2 for every task and construct, from the corpus alone (no fits): maps/K30/mkda and page_data's
# thumbs_mkda_*; the maps step below writes the same files again with the fits' ids
mkda() { CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=24 PYTHONPATH=$TN "$TNPY" "$LEG/mkda_only.py" corpus_w_B_release.json \
  maps/K30 page_data && touch maps/K30/mkda/done; }
# 8. maps and page data (the release's release_wB30_post2.sh): construct and task maps from the ensemble, MKDAChi2,
# contrast maps on the release tables' contrasts, networks, analysis listings (names read from Neurostore's public API,
# cached; the release's cache seeds it)
maps() {
  local C=corpus_w_B_release.json M=maps/K30 O=page_data
  export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=24 PYTHONPATH=$TN
  mkdir -p maps; [ -d maps/neurostore_names ] || cp -r "$PR/atm/maps_release/neurostore_names" maps/
  "$TNPY" "$PR/code/construct_maps_ensemble.py" $C fits/seeds $M fits/boot
  "$TNPY" "$PR/code/export_taxonomy.py" $C $M "$PR/vocab/vocab_v0.json" $O
  "$TNPY" "$PR/code/export_contrast_maps.py" $C tables maps/contrasts_mkda $O $O/taxonomy.json
  "$TNPY" "$PR/code/contrast_model_maps.py" $C tables maps/contrasts_mkda fits/seeds maps/K30_contrasts $O
  "$TNPY" "$PR/code/export_networks.py" $C $M fits/seeds $O/taxonomy.json $O
  "$TNPY" "$PR/code/export_analyses.py" $C $O/taxonomy.json maps/neurostore_names $O
  touch maps/done
}

step export_contrasts export/export.tsv.summary.json
step carry carry/carry_over.summary.json
step claim_targets claims/claim_targets.summary.json
step claim_search claims/items_lit.jsonl.summary.json
step claim_stance claims/lit_pred.json
step bench bench/bench.json
step corpus corpus.json
step constructs corpus_constructs.json
step modality corpus_constructs_mat.json
step normalize corpus_hierarchy.json
step pool constructs/pool_constructs.summary.json
step authors corpus_authors.json
step corrections corpus_w_B_release.json
step release tables/summary.json
step mkda maps/K30/mkda/done
step fits fits/done
step maps maps/done
