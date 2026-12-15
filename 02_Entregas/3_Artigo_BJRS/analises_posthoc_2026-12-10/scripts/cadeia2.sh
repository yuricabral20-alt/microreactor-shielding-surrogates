#!/bin/bash
# Fila v2 (10/12): igual à cadeia.sh, mas o GP roda com BLAS de 1 thread (reprodutibilidade, ver analises-feedback).
cd ~/an
UM="env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1"
while pgrep -f "replay_teste.py catboost" > /dev/null; do sleep 30; done
[ -f saida/pred_teste_cb.csv ] || .venv/bin/python scripts/replay_teste.py catboost saida/pred_teste_cb.csv >> saida/log_cb.txt 2>&1
[ -f saida/ph_gp.csv ] || $UM .venv/bin/python scripts/variantes_posthoc.py gp ambos saida/ph_gp.csv > saida/log_ph_gp.txt 2>&1
[ -f saida/ph_cb.csv ] || .venv/bin/python scripts/variantes_posthoc.py catboost ambos saida/ph_cb.csv > saida/log_ph_cb.txt 2>&1
echo FIM > saida/cadeia_fim.txt
[ -f saida/ph_tw.csv ] || .venv/bin/python scripts/variantes_posthoc.py tweedie ambos saida/ph_tw.csv > saida/log_ph_tw.txt 2>&1
echo FIM_TW >> saida/cadeia_fim.txt
