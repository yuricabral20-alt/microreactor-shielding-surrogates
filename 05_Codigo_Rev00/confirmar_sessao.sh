#!/bin/bash
# Uma sessao de confirmacao (no maximo SESSAO_H horas), dentro do conteiner Docker.
# Chamado por RODAR_CONFIRMACOES.bat (oficial) e TESTAR_CONFIRMACOES.bat (teste curto).
# Retomavel: o que terminou e pulado; o que ficou pela metade continua do ultimo statepoint.
set -u
cd /work/05_Codigo_Rev00 || exit 1
export OPENMC_CROSS_SECTIONS=/work/03_OpenMC/dados_nucleares/endfb71/cross_sections.xml
export PYTHONWARNINGS=ignore
BASE=/work/03_OpenMC/trabalho/rev00
SAIDA=${SAIDA:-$BASE/confirmacao}
SESSAO_H=${SESSAO_H:-12}
EXTRA=${EXTRA:-}
N=${THREADS:-$(nproc)}
LOG=${LOG:-/work/05_Codigo_Rev00/confirmacao_log.txt}
mkdir -p "$SAIDA"
exec > >(tee -a "$LOG") 2>&1
echo "=== $(date -u '+%d/%m/%Y %H:%M') UTC | OpenMC $(python3 -c 'import openmc; print(openmc.__version__)' 2>/dev/null) | threads $N | saida $SAIDA"
if [ ! -f "$BASE/estagio1/surface_source.h5" ]; then
  echo "=== ERRO: fonte do estagio 1 nao encontrada. Avise o Claude." | tee "$SAIDA/ultima_sessao.txt"
  exit 1
fi
python3 confirmar.py --estagio1 "$BASE/estagio1" --saida "$SAIDA" --threads "$N" --sessao-h "$SESSAO_H" $EXTRA \
  || echo "=== ERRO no confirmar.py (ver $LOG). Avise o Claude." | tee "$SAIDA/ultima_sessao.txt"
python3 hstar10.py "$SAIDA" "$SAIDA/hstar10_confirmacao.csv" --atual 2>&1 | tail -1
echo "=== fim $(date -u '+%d/%m/%Y %H:%M') UTC"
