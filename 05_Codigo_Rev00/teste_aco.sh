#!/bin/bash
# Testes do mecanismo do aço (4 casos, ~1 h em 28 threads). Registro em teste_aco_log.txt.
# Uso: bash teste_aco.sh            (completo)
#      RAPIDO=1 bash teste_aco.sh   (teste de software, poucos minutos)
set -u
cd /work/05_Codigo_Rev00 || exit 1
export OPENMC_CROSS_SECTIONS=/work/03_OpenMC/dados_nucleares/endfb71/cross_sections.xml
export PYTHONWARNINGS=ignore
N=${THREADS:-$(nproc)}
if [ "${RAPIDO:-0}" = "1" ]; then
  exec > >(tee /work/05_Codigo_Rev00/teste_aco_rapido_log.txt) 2>&1
  python3 teste_aco.py --threads "$N" --rapido
else
  exec > >(tee -a /work/05_Codigo_Rev00/teste_aco_log.txt) 2>&1
  echo "=== inicio $(date '+%d/%m/%Y %H:%M') UTC"
  python3 teste_aco.py --threads "$N"
  echo "=== fim $(date '+%d/%m/%Y %H:%M') UTC"
fi
