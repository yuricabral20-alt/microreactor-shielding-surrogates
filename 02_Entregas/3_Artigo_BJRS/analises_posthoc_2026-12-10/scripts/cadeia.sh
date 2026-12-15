#!/bin/bash
# Fila: espera o replay do CatBoost, depois variantes GP e CatBoost (validação e teste no mesmo ajuste).
cd ~/an
while pgrep -f "replay_teste.py catboost" > /dev/null; do sleep 30; done
[ -f saida/pred_teste_cb.csv ] || .venv/bin/python scripts/replay_teste.py catboost saida/pred_teste_cb.csv >> saida/log_cb.txt 2>&1
.venv/bin/python scripts/variantes_posthoc.py gp ambos saida/ph_gp.csv > saida/log_ph_gp.txt 2>&1
.venv/bin/python scripts/variantes_posthoc.py catboost ambos saida/ph_cb.csv > saida/log_ph_cb.txt 2>&1
echo FIM > saida/cadeia_fim.txt
.venv/bin/python scripts/variantes_posthoc.py tweedie ambos saida/ph_tw.csv > saida/log_ph_tw.txt 2>&1
