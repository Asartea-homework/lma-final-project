#!/usr/bin/env bash
# Smoke test: tiny English run with the consistency loss off (lam 0) and on (lam 0.5).
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.

TMP=/tmp/consistency-smoke
rm -rf "$TMP" logs/smoke-lam0 logs/smoke-lam05
mkdir -p "$TMP"

# the hook must be there
grep -q "CONSISTENCY HOOK" machamp-nlp/machamp/model/machamp.py \
  || { echo "FAIL: hook not found in machamp.py"; exit 1; }

# tiny indexed data (header + 200 rows) and a 3-epoch parameter file
uv run python scripts/make_tiny_sample.py final-data-indexed/train/dico_nli_train_track1_participant_labeled.tsv "$TMP/train.tsv" 150 0 || exit 1
uv run python scripts/make_tiny_sample.py final-data-indexed/dev/dico_nli_dev_track1_participant_labeled.tsv   "$TMP/dev.tsv"   50 0 || exit 1
sed 's/"num_epochs": 20/"num_epochs": 3/' params.json > "$TMP/params.json"

# one config per lambda
for lam in 0.0 0.5; do
  sed -e 's#"sent_idxs": \[#"skip_first_line": true, "sent_idxs": [#' \
      -e "s#final-data/train/dico_nli_train_track1_participant_labeled.tsv#$TMP/train.tsv#" \
      -e "s#final-data/dev/dico_nli_dev_track1_participant_labeled.tsv#$TMP/dev.tsv#" \
      -e "s#\"task_type\": \"classification\",#\"task_type\": \"classification\", \"cons_lambda\": $lam, \"cons_warmup_steps\": 5, \"cons_log_every\": 1,#" \
      configs/sem-eval-english-two-stage-stage-one.json > "$TMP/config_$lam.json"
  grep -q "cons_lambda" "$TMP/config_$lam.json" \
    || { echo "FAIL: could not insert cons_lambda into the config (check the sed pattern)"; exit 1; }
done
grep -q "$TMP/train.tsv" "$TMP/config_0.5.json" \
  || { echo "FAIL: data paths in the config were not replaced"; exit 1; }

run() {  # $1 = lambda, $2 = run name
  echo ">>> training $2 (lambda $1)"
  uv run python machamp-nlp/train.py \
    --dataset_configs "$TMP/config_$1.json" \
    --parameters_config "$TMP/params.json" \
    --device -1 --name "$2" > "$TMP/$2.log" 2>&1
  if [ $? -ne 0 ]; then
    echo "FAIL: training $2 crashed. Last lines of $TMP/$2.log:"
    tail -30 "$TMP/$2.log"
    exit 1
  fi
}
run 0.0 smoke-lam0
run 0.5 smoke-lam05

echo; echo "===== CHECKS ====="
if grep -q "\[consistency\]" "$TMP/smoke-lam0.log"; then
  echo "FAIL: lam 0 run printed consistency lines (loss should be off)"
else
  echo "ok:   lam 0 run has no consistency lines"
fi
if grep -Eq "over [1-9][0-9]* pairs" "$TMP/smoke-lam05.log"; then
  echo "ok:   lam 0.5 run used stored partners"
else
  echo "FAIL: lam 0.5 run never found a stored partner"
fi
if grep -Eqi "= nan" "$TMP/smoke-lam05.log"; then
  echo "FAIL: nan in the consistency loss"
else
  echo "ok:   no nan"
fi
echo; echo "--- label order seen by the loss ---"
grep -h "label order" "$TMP/smoke-lam05.log" | head -1
echo; echo "--- last consistency lines (lam 0.5) ---"
grep "\[consistency\]" "$TMP/smoke-lam05.log" | tail -4
echo; echo "--- dev scores (compare the two runs) ---"
for r in smoke-lam0 smoke-lam05; do echo "$r:"; grep -i "hardcons\|softcons" "$TMP/$r.log" | tail -2; done
echo; echo "full logs: $TMP/*.log"