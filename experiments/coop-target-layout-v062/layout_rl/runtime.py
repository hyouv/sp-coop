import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
WORKSPACE=ROOT.parents[1]
RELEASE=WORKSPACE/'migration-20261203-coop_local-v0.6.1'
SOURCE=RELEASE/'stronghold-training/strong-v061-coop'
ENGINE=RELEASE/'artifacts/packages/stronghold-calibrated-engine-20261126/simulator/engine'
DATA=ENGINE/'data/versions/act3autochess-v3_1'
WORKER=ROOT/'src/worker.mjs'
# Explicit process-local source import, never an environment/global PATH modification.
if str(SOURCE) not in sys.path:sys.path.append(str(SOURCE))
