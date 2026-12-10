#!/bin/bash
# Teste de sensibilidade da fonte de superficie (exploratorio, 02/12/2026, ordem p-a-c).
# Pergunta: a dose nas configuracoes p-a-c muda se a fonte do estagio 1 for gravada
# com a blindagem de referencia p-a-c em vez de c-a-p (a usada na campanha)?
# Nao altera nenhum arquivo congelado nem as pastas da campanha e das confirmacoes.
set -u
cd /work/05_Codigo_Rev00 || exit 1
export OPENMC_CROSS_SECTIONS=/work/03_OpenMC/dados_nucleares/endfb71/cross_sections.xml
export PYTHONWARNINGS=ignore
BASE=/work/03_OpenMC/trabalho/rev00
T=$BASE/teste_fonte_pac
N=$(nproc)
TMAX=${TMAX:-1800}
mkdir -p "$T"
exec > >(tee -a /work/05_Codigo_Rev00/teste_fonte_pac_log.txt) 2>&1
echo "=== $(date -u '+%d/%m/%Y %H:%M') UTC | OpenMC $(python3 -c 'import openmc; print(openmc.__version__)') | threads $N | tempo por rodada $TMAX s"
if [ ! -f "$T/estagio1_pac/surface_source.h5" ]; then
  echo "--- estagio 1 com blindagem de referencia p-a-c (ordem 5), 3 x 45 cm, mesma semente"
  python3 rodar.py estagio1 --saida "$T/estagio1_pac" --o-ref 5 --threads "$N"
fi
for ID in 197 20; do
  for F in cap pac; do
    if [ "$F" = cap ]; then E1=$BASE/estagio1; else E1=$T/estagio1_pac; fi
    echo "--- id $ID com a fonte $F ($(date -u '+%H:%M') UTC)"
    python3 rodar.py estagio2 --doe doe/doe_rev00.csv --id $ID --estagio1 "$E1" \
      --saida "$T/fonte_$F" --threads "$N" --rsd 0.02 --lotes-max 1000000 --tempo-max "$TMAX"
  done
done
for F in cap pac; do
  python3 hstar10.py "$T/fonte_$F" "$T/hstar10_fonte_$F.csv" --atual 2>&1 | tail -1
done
echo "=== fim $(date -u '+%d/%m/%Y %H:%M') UTC"
