#!/bin/bash
# Campanha completa do Rev.00, dentro do contêiner Docker. Chamado por RODAR_CAMPANHA.bat.
# Retomável: o que já terminou é pulado. Registro em 05_Codigo_Rev00/campanha_log.txt.
set -u
cd /work/05_Codigo_Rev00 || exit 1
export OPENMC_CROSS_SECTIONS=/work/03_OpenMC/dados_nucleares/endfb71/cross_sections.xml
export MPLBACKEND=Agg
export PYTHONWARNINGS=ignore
LOG=/work/05_Codigo_Rev00/campanha_log.txt
BASE=/work/03_OpenMC/trabalho/rev00
N=${THREADS:-$(nproc)}
PART1=${PART1:-100000}; LOTES1=${LOTES1:-300}; INAT1=${INAT1:-200}
NIDS=${NIDS:-280}; TEMPO=${TEMPO:-900}
exec > >(tee -a "$LOG") 2>&1
echo "=== inicio $(date '+%d/%m/%Y %H:%M') | threads: $N"

# 1. Validacao (so na primeira vez, ou se a anterior falhou)
if [ ! -f "$BASE/validacao/RESUMO.txt" ] || grep -q FALHOU "$BASE/validacao/RESUMO.txt"; then
  python3 validar_ambiente.py --threads "$N" --pasta "$BASE/validacao"
  if grep -q FALHOU "$BASE/validacao/RESUMO.txt"; then
    echo "=== VALIDACAO FALHOU. Nada mais foi rodado. Avise o Claude."
    exit 1
  fi
fi

# 2. Estagio 1: autovalor + fonte de superficie (uma vez so)
if [ ! -f "$BASE/estagio1/estagio1_resumo.json" ]; then
  python3 rodar.py estagio1 --saida "$BASE/estagio1" --particulas "$PART1" \
    --lotes "$LOTES1" --inativos "$INAT1" --threads "$N"
fi
if [ ! -f "$BASE/estagio1/estagio1_resumo.json" ]; then
  echo "=== ESTAGIO 1 FALHOU. Avise o Claude."
  exit 1
fi

# 3. Estagio 2: desenvolvimento (1 a 200) e depois teste reservado (201 a 280)
for i in $(seq 1 "$NIDS"); do
  python3 rodar.py estagio2 --doe doe/doe_rev00.csv --id "$i" \
    --estagio1 "$BASE/estagio1" --saida "$BASE/campanha" --threads "$N" --tempo-max "$TEMPO"
  python3 rodar.py tabela --saida "$BASE/campanha" > /dev/null 2>&1
done
echo "=== fim $(date '+%d/%m/%Y %H:%M')"
