#!/bin/bash
# Teste curto do refinamento numa COPIA de uma configuracao ja pronta (2 threads).
# Nao mexe na campanha. Registro em 05_Codigo_Rev00/teste_refino_log.txt.
set -u
cd /work/05_Codigo_Rev00 || exit 1
export OPENMC_CROSS_SECTIONS=/work/03_OpenMC/dados_nucleares/endfb71/cross_sections.xml
export PYTHONWARNINGS=ignore
BASE=/work/03_OpenMC/trabalho/rev00
T=$BASE/teste_refino
exec > >(tee /work/05_Codigo_Rev00/teste_refino_log.txt) 2>&1
echo "=== inicio $(date)"
rm -rf "$T"; mkdir -p "$T/run_005"
cp -r "$BASE/campanha/run_005/producao" "$T/run_005/"
ls -1 "$T/run_005/producao"
python3 refinar.py --campanha "$T" --estagio1 "$BASE/estagio1" --threads 2 --nids 1 \
  --tempo-extra 10 --passadas 1 --ate 2027-01-01T00:00+00:00 --listar
python3 refinar.py --campanha "$T" --estagio1 "$BASE/estagio1" --threads 2 --nids 1 \
  --tempo-extra 10 --passadas 1 --ate 2027-01-01T00:00+00:00
echo "--- codigo de saida: $?"
ls -1 "$T/run_005/producao"
python3 rodar.py tabela --saida "$T"
python3 - <<'P'
import json
r = json.load(open("/work/03_OpenMC/trabalho/rev00/teste_refino/run_005/producao/resultado.json"))
o = json.load(open("/work/03_OpenMC/trabalho/rev00/teste_refino/run_005/producao/resultado_campanha.json"))
print("lotes", o["lotes_executados"], "->", r["lotes_executados"])
for d in ("det_r", "det_e"):
    a, b = o["doses"]["P_QF"][d], r["doses"]["P_QF"][d]
    print(d, f"{a['total_mSv_h']:.4e} rsd {a['rsd']:.4f} -> {b['total_mSv_h']:.4e} rsd {b['rsd']:.4f}",
          "diferenca em desvios:", round((b['total_mSv_h'] - a['total_mSv_h']) / a['dp_mSv_h'], 2))
print("tempos", r["tempos"]); print("refinamento", json.dumps(r["refinamento"])[:400])
P
# statepoint corrompido: deve ser removido e o anterior usado
echo lixo > "$T/run_005/producao/statepoint.999999.h5"
python3 -c "import refinar; print('usado:', refinar.limpar_statepoint_corrompido('$T/run_005/producao'))"
ls -1 "$T/run_005/producao" | grep statepoint
echo "=== fim $(date)"
