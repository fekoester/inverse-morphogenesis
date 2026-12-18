#!/bin/bash
# After runs/mk_v3 (mk NPE, renderer v3) has finished: reference controls with sim confusion, full-set inference
# on both shards, summary, posterior-predictive check on the same targets as ppc_mk (mk_v1).
set -e
cd "$(dirname "$0")/../.."  # repo root
PY=${PY:-python}
export RENDER=v3
GRAY=out/real/grayfull $PY -u -W ignore out/mk/ctrl_infer_mk.py mk runs/mk_v3 out/real/pilot_shells_full.json out/real/mk_v3_ctrl_full.json real,phase,pink,shuffle > out/mk/ctrl_mk_v3.log 2>&1 &
GRAY=out/gbif/gray $PY -u -W ignore out/mk/ctrl_infer_mk.py mk runs/mk_v3 out/gbif/all3_shells_s0.json out/gbif/mk_v3_all3_s0.json real,transpose,phase 1 > out/mk/all3_mk_v3_s0.log 2>&1 &
GRAY=out/gbif/gray $PY -u -W ignore out/mk/ctrl_infer_mk.py mk runs/mk_v3 out/gbif/all3_shells_s1.json out/gbif/mk_v3_all3_s1.json real,transpose,phase 1 > out/mk/all3_mk_v3_s1.log 2>&1 &
wait
echo "inference done $(date)"
(cd out/gbif && TAG=mk_v3 OUTS=all3_summary_mk_v3.json REF=../real/mk_v3_ctrl_full.json /usr/bin/python3 ../mk/analyse_all3_mk.py > ../mk/analyse_mk_v3.log 2>&1)
echo "summary done $(date)"
RUN=runs/mk_v3 $PY -u -W ignore out/mk/ppc_mk.py 251 251 300 16 out/gbif/ppc_mk_v3 > out/gbif/ppc_mk_v3.log 2>&1
echo "ppc done $(date)"
