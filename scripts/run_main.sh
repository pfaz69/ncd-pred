#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

python3 main_mp.py \
  --chosen_dataset=fincantieri \
  --time_series_target="Acc. Substation Trafo #131,Acc. Substation Trafo #133,Acc. Substation Trafo #135,Acc. Substation Trafo #232" \
  --tau=0.0 \
  --init=4 \
  --epochs=15 \
  --methods=VMD,MVMD,VMDMS,NCVMD