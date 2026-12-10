#!/bin/bash
# Passo de 25/11/2026 (plano congelado, secoes 2.6, 4 e 5). Ambiente: requirements_artigo.txt (Python 3.10.12).
set -u
PY=${PY:-python3}
export PYTHONDONTWRITEBYTECODE=1
C="$(cd "$(dirname "$0")/.." && pwd)"; A="$C/analise_artigo"
RES="$C/../03_OpenMC/trabalho/rev00/campanha/hstar10_refinado_poster_2026-11-15.csv"
cd "$C"
log(){ echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] $*"; }
log "inicio | $($PY --version 2>&1)"
for r in fisica controle bruta; do
  log "NSGA-II $r k=1,645 200 ger"; $PY aprender.py otimizar --resultados "$RES" --normalizacao Hstar --repr $r --saida "$A/otim_k1645_g200" --geracoes 200 --semente 1
  log "NSGA-II $r k=1,645 150 ger"; $PY aprender.py otimizar --resultados "$RES" --normalizacao Hstar --repr $r --saida "$A/otim_k1645_g150" --geracoes 150 --semente 1
  log "NSGA-II $r k=0 200 ger";     $PY aprender.py otimizar --resultados "$RES" --normalizacao Hstar --repr $r --saida "$A/otim_k0_g200" --geracoes 200 --semente 1 --k-sigma 0
done
log "selecao das 20 confirmacoes"; $PY aprender.py confirmacoes --saida "$A/otim_k1645_g200"
log "validacao recalculada (GP e CatBoost, 25/50/100, ablacao)"
$PY aprender.py experimento --resultados "$RES" --normalizacao Hstar --avaliacao validacao --saida "$A/validacao_congelada" --rotulo _congelado
log "FIM"
