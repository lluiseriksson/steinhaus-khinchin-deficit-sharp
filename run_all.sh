#!/usr/bin/env bash
# YM-282: run all five verification layers locally.  Prints RUN_ALL_PASS on success.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python3}
NPROC=${NPROC:-8}
echo "== (a) zero-float exact/Arb verification (all certificate boxes re-verified)"
$PY -u verify/verify_zero_float.py --nproc "$NPROC" | tee /tmp/ym282_a.log
grep -q "^ALL_PASS" /tmp/ym282_a.log
grep -q "^AST (0, 0, 0)" /tmp/ym282_a.log
echo "== certificates -> Lean and paper numbers in sync"
$PY lean/gen_lean.py
$PY paper/gen_numbers.py > /dev/null
if git rev-parse --git-dir > /dev/null 2>&1; then
  git diff --exit-code certs/scalars.json lean/YM282.lean lean/axioms_check.lean.in paper/numbers.tex
fi
echo "== (b) 50-digit mpmath cross-check"
$PY -u verify/hp_check.py | tee /tmp/ym282_b.log
grep -q "^HP_ALL_PASS (40 checks)" /tmp/ym282_b.log
echo "== (c) pytest -W error"
$PY -m pytest -W error -q tests
echo "== (d) Lean 4.36.0 Init only"
if grep -nE "\bsorry\b|\badmit\b|native_decide|^import" lean/YM282.lean; then echo "forbidden pattern found"; exit 1; fi
( cd lean && (cat YM282.lean; cat axioms_check.lean.in) > Audit.lean \
  && lean -DwarningAsError=true Audit.lean > /tmp/ym282_d.log )
if grep -E "sorryAx|Classical.choice|ofReduceBool" /tmp/ym282_d.log; then echo "forbidden pattern found"; exit 1; fi
N=$(grep -c "^theorem " lean/YM282.lean)
test "$(grep -cE "depends on axioms: \[(propext|Quot.sound|propext, Quot.sound)\]|does not depend on any axioms" /tmp/ym282_d.log)" -eq "$N"
echo "Lean OK: $N theorems, all axioms within {propext, Quot.sound}"
echo "== (e) paper"
( cd paper && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex > /dev/null )
if grep -E "Warning|Overfull|Underfull" paper/main.log; then echo "forbidden pattern found"; exit 1; fi
if grep -nP "\x{2014}|\x{2013}" paper/main.tex; then echo "forbidden pattern found"; exit 1; fi
echo "RUN_ALL_PASS"
