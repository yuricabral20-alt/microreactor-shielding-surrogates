#!/bin/bash
# Refinamento curto para o poster: so desenvolvimento (ids 1-200), so classe A,
# mesma regra (ate 30 min a mais), 1 passada, prazo domingo 15/11 18:00.
# O restante (teste reservado e classes B e C) fica para depois, com a mesma regra.
set -u
cd /work/05_Codigo_Rev00 || exit 1
export OPENMC_CROSS_SECTIONS=/work/03_OpenMC/dados_nucleares/endfb71/cross_sections.xml
export PYTHONWARNINGS=ignore
LOG=/work/05_Codigo_Rev00/refinamento_log.txt
BASE=/work/03_OpenMC/trabalho/rev00
N=${THREADS:-$(nproc)}
ARGS="--campanha $BASE/campanha --estagio1 $BASE/estagio1 --threads $N --ids-max 200 --classes A --passadas 1 --ate 2026-11-15T18:00-03:00"
exec > >(tee -a "$LOG") 2>&1
echo "=== refinamento do poster: inicio $(date '+%d/%m/%Y %H:%M') UTC"
python3 refinar.py $ARGS --listar
python3 refinar.py $ARGS
python3 rodar.py tabela --saida "$BASE/campanha"
echo "=== refinamento do poster: fim $(date '+%d/%m/%Y %H:%M') UTC"
