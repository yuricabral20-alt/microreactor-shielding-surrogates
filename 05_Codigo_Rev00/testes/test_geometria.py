"""Testes da geometria: reproduzem os números já declarados no resumo expandido."""
import numpy as np
import pytest

from rev00 import config, geometria as g


def _iguais(v):
    return np.full(6, float(v))


def test_ordens():
    assert len(g.ORDENS) == 6
    assert len(set(g.ORDENS)) == 6


def test_volume_faixa_121_587():
    # Resumo expandido, Seção 2.5: "volumes de 121 a 587 m3"
    assert round(g.volume_total_m3(_iguais(23.0)), 0) == 121
    assert round(g.volume_total_m3(_iguais(67.0)), 0) == 587


def test_volume_nao_depende_da_ordem():
    rng = np.random.default_rng(1)
    t = rng.uniform(23, 67, size=6)
    v = [g.volume_total_m3(t, o) for o in range(6)]
    assert np.allclose(v, v[0])


def test_volume_so_depende_dos_totais():
    t1 = np.array([23, 45, 67, 30, 40, 50.0])
    t2 = np.array([67, 45, 23, 50, 40, 30.0])  # mesmos T_r e T_e
    assert np.isclose(g.volume_total_m3(t1, 0), g.volume_total_m3(t2, 3))


@pytest.mark.parametrize("t,esperado", [(5, 2.6), (15, 7.6), (30, 14.3)])
def test_subestimativa_area_vezes_espessura(t, esperado):
    # Resumo, Seção 2.5: 2,6% a 5 cm; 7,6% a 15 cm; 14,3% a 30 cm (1.a camada)
    X0, Y0, Z0 = config.DIMENSOES_CONTEINER_CM
    exato = (X0 + 2 * t) * (Y0 + 2 * t) * (Z0 + 2 * t) - X0 * Y0 * Z0
    aprox = 2 * (X0 * Y0 + X0 * Z0 + Y0 * Z0) * t
    assert round(100 * (exato - aprox) / exato, 1) == esperado


@pytest.mark.parametrize("t,esperado", [(23, 28), (45, 50), (67, 69)])
def test_variacao_de_massa_entre_ordens(t, esperado):
    # Resumo, Seção 3.2: 28% no extremo inferior, 50% no meio, 69% no superior
    m = np.array([g.massa_t(_iguais(t), o) for o in range(6)])
    assert round(100 * (m.max() - m.min()) / m.min(), 0) == esperado


def test_massa_igual_soma_rho_volume_quando_densidades_iguais():
    dens = {"c": 2.0, "a": 2.0, "p": 2.0}
    t = np.array([30, 40, 50, 35, 45, 55.0])
    for o in range(6):
        assert np.isclose(g.massa_t(t, o, dens), 2.0 * g.volume_total_m3(t, o))


def test_caixa_externa_e_espessuras_por_direcao():
    t = np.array([30, 40, 50, 25, 35, 45.0])
    cx = g.caixas(t, 0)[0]
    X0, Y0, Z0 = config.DIMENSOES_CONTEINER_CM
    assert np.allclose(cx[3], [X0 + 2 * 105, Y0 + 2 * 120, Z0 + 2 * 120])


def test_ordem_coloca_material_certo_em_cada_camada():
    t = np.array([10, 20, 30, 1, 2, 3.0])
    rad, axi, mats = g.espessuras_por_camada(t, 4)  # p, c, a
    assert list(mats[0]) == ["p", "c", "a"]
    assert list(rad[0]) == [30, 10, 20]
    assert list(axi[0]) == [3, 1, 2]


def test_vetorizacao():
    rng = np.random.default_rng(2)
    T = rng.uniform(23, 67, size=(50, 6))
    O = rng.integers(0, 6, size=50)
    mv = g.massa_t(T, O)
    m1 = [g.massa_t(T[i], O[i]) for i in range(50)]
    assert np.allclose(mv, m1)


def test_detectores_fora_do_envelope_maximo():
    ex, ey, ez = g.envelope_maximo_cm()
    r = config.RAIO_DETECTOR_CM
    assert config.DETECTOR_RADIAL_CM[1] - r > ey
    assert config.DETECTOR_AXIAL_CM[0] - r > ex


def test_composicoes_somam_um():
    for comp in config.COMPOSICOES_WO.values():
        assert abs(sum(comp.values()) - 1.0) < 1e-6
