#!/bin/bash
# Sessao "fim do 1012 + E11" (aprovacao do Yuri de 04/12/2026, 08h39), dentro do conteiner Docker.
# Chamado por RODAR_1012_E_E11.bat. Nao altera nenhum arquivo congelado.
# Parte 1: termina o id 1012 com o confirmar.py sem alteracao. A opcao --corte, ja existente,
#          recebe uma data passada (04/12/2026 08:39, hora da decisao), entao nenhuma confirmacao
#          NOVA comeca (1013 a 1018 ficam para depois da E11); a ja comecada (1012) termina.
# Parte 2: so se o 1012 estiver concluido, roda a E11 (e11.py) no tempo que sobrar da sessao.
# Parte 3: H*(10) de cada rodada da E11 pelo hstar10.py congelado, um CSV por rodada.
set -u
cd /work/05_Codigo_Rev00 || exit 1
export OPENMC_CROSS_SECTIONS=/work/03_OpenMC/dados_nucleares/endfb71/cross_sections.xml
export PYTHONWARNINGS=ignore
BASE=/work/03_OpenMC/trabalho/rev00
E11=/work/03_OpenMC/trabalho/e11_replicas
N=$(nproc)
INICIO=$(date +%s)
FIM=$((INICIO + 12 * 3600))
mkdir -p "$E11"

SAIDA=$BASE/confirmacao SESSAO_H=12 EXTRA="--corte 2026-12-04T08:39-03:00" \
  bash /work/05_Codigo_Rev00/confirmar_sessao.sh

exec > >(tee -a /work/05_Codigo_Rev00/e11_log.txt) 2>&1
echo "=== $(date -u '+%d/%m/%Y %H:%M') UTC | OpenMC $(python3 -c 'import openmc; print(openmc.__version__)' 2>/dev/null) | threads $N | saida $E11"
if [ ! -f "$BASE/confirmacao/run_1012/producao/resultado.json" ]; then
  echo "=== E11 NAO iniciada: o id 1012 ainda nao terminou. Avise o Claude." | tee "$E11/ultima_sessao_e11.txt"
  exit 0
fi
python3 e11.py --estagio1 "$BASE/estagio1" --saida "$E11" --threads "$N" --fim-ts "$FIM" \
  || echo "=== ERRO no e11.py (ver e11_log.txt). Avise o Claude." | tee -a "$E11/ultima_sessao_e11.txt"
for D in "$E11"/curta_* "$E11"/longa_*; do
  [ -d "$D" ] || continue
  python3 hstar10.py "$D" "$D/hstar10.csv" --atual 2>&1 | tail -1
done
echo "=== fim $(date -u '+%d/%m/%Y %H:%M') UTC"
