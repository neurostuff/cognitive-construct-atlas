#!/usr/bin/env bash
# Production's read-only exports, scripts/export_peaks.sh <out.tsv> [peaks|analysis_keys]: every analysis with peaks in the current
# pipeline studies (sql/peaks.sql), or the record key of every pipeline analysis (sql/analysis_keys.sql).
# Runs psql in the production database container over `ssh neurostore.org`. NEUROSTORE_PSQL overrides it with a
# command that reads SQL on stdin and runs psql against any Neurostore database (a restored backup, staging).
set -euo pipefail
out=${1:?usage: scripts/export_peaks.sh <out.tsv> [peaks|analysis_keys]}
query=${2:-peaks}
here=$(cd "$(dirname "$0")/.." && pwd)
opts='-At -F "	" -v ON_ERROR_STOP=1'
if [[ -n "${NEUROSTORE_PSQL:-}" ]]; then
  PGOPTIONS=-cstatement_timeout=600000 eval "$NEUROSTORE_PSQL $opts" < "$here/sql/$query.sql" > "$out.raw"
else
  ssh -o BatchMode=yes neurostore.org "cd /var/www/store/store && docker compose exec -T -e PGOPTIONS=-cstatement_timeout=600000 store-pgsql17 psql -U postgres -d neurostore $opts" \
    < "$here/sql/$query.sql" > "$out.raw"
fi
grep -v -E '^(BEGIN|SET|ROLLBACK)$' "$out.raw" > "$out" && rm "$out.raw"
echo "$(wc -l < "$out") peaks, $(cut -f1 "$out" | sort -u | wc -l) analyses, $(cut -f2 "$out" | sort -u | wc -l) papers -> $out"
sha256sum "$out"
