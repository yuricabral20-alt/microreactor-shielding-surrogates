"""TESTE DE SOFTWARE do refinamento (refinar.py), sem OpenMC.

As doses abaixo são inventadas só para exercitar a regra de prioridade e o
registro em resultado.json. Não têm valor físico.
"""
import json
import math
import os
import sys
import types

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import refinar  # noqa: E402


def _res(i, dr, rr, de, re_, lotes=2000):
    def x(d, r):
        return {"total_mSv_h": d, "rsd": r, "log10": math.log10(d),
                "dp_log10": r / math.log(10)}
    return {"id": i, "ordem": 0, "modo": "dois_estagios", "espessuras_cm": [40.0] * 6,
            "massa_t": 1.0, "volume_m3": 1.0, "lotes_executados": lotes,
            "tempos": {"producao_s": 900.0, "rodadas": 3},
            "doses": {"P_QF": {"det_r": x(dr, rr), "det_e": x(de, re_)}}}


def test_classes():
    assert refinar.classificar(_res(1, 0.2, 0.30, 500, 0.04))[0] == "A"    # perto da meta
    assert refinar.classificar(_res(2, 3e-4, 0.66, 0.02, 0.04))[0] == "B"  # axial na faixa, mas já na meta
    assert refinar.classificar(_res(3, 3e-4, 0.66, 500, 0.04))[0] == "B"
    assert refinar.classificar(_res(4, 1e3, 0.08, 1e3, 0.07))[0] == "C"
    assert refinar.classificar(_res(5, 1e3, 0.04, 1e-3, 0.03))[0] is None
    # dentro da faixa, mas já na meta: a classe vem do outro detector
    assert refinar.classificar(_res(6, 0.1, 0.04, 1e3, 0.5))[0] == "B"


def _campanha(tmp_path, itens):
    for r in itens:
        p = tmp_path / f"run_{r['id']:03d}" / "producao"
        p.mkdir(parents=True)
        (p / "resultado.json").write_text(json.dumps(r))
    return str(tmp_path)


def test_fila_ordem_e_passadas(tmp_path):
    camp = _campanha(tmp_path, [_res(1, 1e3, 0.08, 1e3, 0.07),       # C
                                _res(2, 3e-4, 0.66, 500, 0.04),      # B
                                _res(3, 0.2, 0.10, 500, 0.04),       # A, sigma menor
                                _res(4, 0.05, 0.60, 500, 0.04)])     # A, sigma maior
    res = refinar.ler_resultados(camp)
    assert [i for i, _, _ in refinar.fila(res, 1, "ABC")] == [4, 3, 2, 1]
    assert [i for i, _, _ in refinar.fila(res, 2, "AB")] == [4, 3, 2]


def test_refinar_um_registra(tmp_path, monkeypatch):
    camp = _campanha(tmp_path, [_res(7, 0.2, 0.30, 500, 0.04)])
    arq, r = refinar.ler_resultados(camp)[7]
    estado = {"lotes": 2000}

    def rsd_total(pasta):
        f = math.sqrt(2000 / estado["lotes"])
        return {"det_r": 0.30 * f, "det_e": 0.04 * f}, estado["lotes"]

    def continuar(pasta, threads, alvo):
        estado["lotes"] = alvo
        return 900.0 * (alvo - 2000) / 2000

    def resultado_configuracao(pasta, modo, e1):
        rs, lotes = rsd_total(pasta)
        novo = _res(0, 0.2, rs["det_r"], 500, rs["det_e"], lotes)
        novo.pop("id")
        return novo

    falso_rodar = types.SimpleNamespace(rsd_total=rsd_total, continuar=continuar)
    monkeypatch.setitem(sys.modules, "rodar", falso_rodar)
    from rev00 import posprocessamento as pp
    monkeypatch.setattr(pp, "resultado_configuracao", resultado_configuracao)
    monkeypatch.setattr(refinar, "limpar_statepoint_corrompido", lambda pasta: None)

    a = types.SimpleNamespace(rsd=0.05, tempo_extra=1800.0, threads=2, estagio1="x")
    gasto = refinar.refinar_um(7, arq, r, "A", a, 1)
    assert 0 < gasto <= 1800.0 + 1e-6
    novo = json.load(open(arq))
    assert novo["id"] == 7
    assert novo["tempos"]["refino_s"] == pytest.approx(gasto)
    assert novo["lotes_executados"] == 6000            # 2000 + 1800 s a 0,45 s/lote
    assert novo["doses"]["P_QF"]["det_r"]["rsd"] < 0.30
    assert len(novo["refinamento"]["passadas"]) == 1
    assert os.path.exists(os.path.join(os.path.dirname(arq), "resultado_campanha.json"))
    # já refinado na passada 1: sai da fila 1 e fica elegível na 2
    res = refinar.ler_resultados(camp)
    assert refinar.fila(res, 1, "ABC") == []
    assert [i for i, _, _ in refinar.fila(res, 2, "AB")] == [7]
