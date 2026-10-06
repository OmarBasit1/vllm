#!/bin/bash
# Put the forecaster weights (model.pt, 357 MB, too big for git) next to its committed card and code.
#   setup/stage_forecaster.sh /path/to/model.pt
# V4p (the system under test) loads
#   additional_stuff/horizon_opt_mtp/assets/forecasters/H8_...grouped8x256/{model.pt,model_card.json,token_predictor.py}
# Origin: the MTP-forecaster study (agents/agents_MTP_pred/models/ on the original machine).
set -euo pipefail
SRC=${1:?usage: stage_forecaster.sh /path/to/model.pt}
WANT=25199e887775b4706a1f97d55edc84c7f08badaba20008f205400258a2dd9279
HERE=$(cd "$(dirname "$0")" && pwd)
DST=$(echo "$HERE"/../assets/forecasters/H8_*grouped8x256)
GOT=$(sha256sum "$SRC" | cut -d' ' -f1)
[ "$GOT" = "$WANT" ] || { echo "sha256 mismatch: got $GOT, want $WANT"; exit 1; }
cp "$SRC" "$DST/model.pt" && echo "staged $DST/model.pt"
