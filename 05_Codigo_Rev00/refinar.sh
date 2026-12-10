#!/bin/bash
# Segunda passada (refinamento), dentro do contêiner Docker. Chamado por RODAR_REFINAMENTO.bat.
# So comeca com a campanha completa. Retomavel. Registro em 05_Codigo_Rev00/refinamento_log.txt.
set -u
cd /work/05_Codigo_Rev00 || exit 1
export OPENMC_CROSS_SECTIONS=/work/03_OpenMC/dados_nucleares/endfb71/cross_sections.xml
export MPLBACKEND=Agg
export PYTHONWARNINGS=ignore
LOG=/work/05_Codigo_Rev00/refinamento_log.txt
BASE=/work/03_OpenMC/trabalho/rev00
N=${THREADS:-$(nproc)}
ATE=${ATE:-2026-11-19T20:00-03:00}
exec > >(tee -a "$LOG") 2>&1
echo "=== inicio $(date '+%d/%m/%Y %H:%M') UTC | threads: $N | prazo: $ATE"
python3 refinar.py --campanha "$BASE/campanha" --estagio1 "$BASE/estagio1" --threads "$N" --ate "$ATE" --listar
python3 refinar.py --campanha "$BASE/campanha" --estagio1 "$BASE/estagio1" --threads "$N" --ate "$ATE"
python3 rodar.py tabela --saida "$BASE/campanha"
echo "=== fim $(date '+%d/%m/%Y %H:%M') UTC"
