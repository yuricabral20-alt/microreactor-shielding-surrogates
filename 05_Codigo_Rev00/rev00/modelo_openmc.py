"""Modelo OpenMC do Rev.00 (Passo 3).

Parte do modelo do professor (simulate_reutilizavel.py) e preserva o reator
(núcleo, refletor, vaso, contêiner), trocando só a blindagem e os detectores.
Escrito contra a API do OpenMC 0.15.3 (versão fixada em 27/10/2026); os pontos
de API conferidos na documentação dessa versão estão citados nos comentários.

Dois modos de cálculo (a escolha é a pendência #1 com o professor):

  "acoplado"     Um único cálculo de autovalor por configuração, como no script
                 original. Simples, mas o cálculo analógico não chega a 5% de RSD
                 em blindagem espessa (Seção 3 do resumo expandido).

  "dois_estagios"
                 Estágio 1 (uma vez só): autovalor com uma blindagem de
                 referência, gravando as partículas (nêutrons e fótons) que saem
                 de uma superfície fechada em volta do vaso ("envelope do reator").
                 Estágio 2 (por configuração): fonte fixa lida desse arquivo,
                 com o interior do envelope tornado absorvedor (vácuo), janelas de
                 peso MAGIC e parada por RSD. Hipótese a declarar: as partículas
                 que voltam da blindagem para o reator e saem de novo são as da
                 blindagem de referência.

Correções em relação ao script original (00-PONTO-DE-PARTIDA §11.2):
  1. ParticleFilter de verdade em tally.filters (o atributo particle_filter não
     existe e era ignorado; o OpenMC avisou 19 vezes no teste de 27/10).
  2. Divisão pelo volume da esfera do detector.
  3. Normalização: grava fissões, nu-fissões e aquecimento por nêutron da fonte;
     as três normalizações são calculadas depois (posprocessamento.py).
  5. O statepoint é preservado.
  7. Detectores a 1 m do envelope máximo (config.py).
  8. Threads passadas na linha de comando do executável (openmc -s N).
  +  O refletor do script original incluía a esfera do detector interno
     (sobreposição de células: a região do refletor era "cilindro r<100 menos o
     núcleo", e o núcleo exclui a esfera). Aqui o refletor é a coroa 80<r<100.
"""
from __future__ import annotations

import math
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import numpy as np

from . import config, geometria

try:  # o resto do pacote (DOE, atributos, aprendizado) não depende do OpenMC
    import openmc
    import openmc.data
except ImportError:  # pragma: no cover
    openmc = None

# Envelope do reator: cilindro em x um pouco maior que o vaso (r = 105 cm,
# x de 0 a 390 cm), com 1 cm de folga de ar. Superfície de gravação da fonte.
ENVELOPE_R_CM = 106.0
ENVELOPE_X_CM = (-1.0, 391.0)

VOLUME_DETECTOR_CM3 = 4.0 / 3.0 * math.pi * config.RAIO_DETECTOR_CM ** 3


def _exige_openmc():
    if openmc is None:
        raise ImportError("O OpenMC não está instalado neste Python. Rode dentro do Docker.")


# ---------------------------------------------------------------------------
# Biblioteca de dados nucleares e materiais
# ---------------------------------------------------------------------------
def nuclideos_da_biblioteca(cross_sections=None):
    """Conjunto dos nuclídeos de nêutron presentes no cross_sections.xml."""
    cross_sections = cross_sections or os.environ.get("OPENMC_CROSS_SECTIONS")
    if not cross_sections or not os.path.isfile(cross_sections):
        raise FileNotFoundError("OPENMC_CROSS_SECTIONS não definido ou inexistente.")
    raiz = ET.parse(cross_sections).getroot()
    nucs = set()
    for lib in raiz.iter("library"):
        if lib.get("type") == "neutron":
            nucs.update(lib.get("materials", "").split())
    return nucs


def _isotopos_naturais(elemento):
    """Lista (nuclídeo, abundância atômica) do elemento natural (openmc.data)."""
    n = len(elemento)
    return [(nuc, ab) for nuc, ab in openmc.data.NATURAL_ABUNDANCE.items()
            if nuc.startswith(elemento) and nuc[n:].isdigit()]


def expandir_elemento_wo(elemento, w, biblioteca):
    """Converte fração em massa de um elemento em frações em massa isotópicas.

    Regras explícitas (para não depender de comportamento implícito):
      - carbono: usa 'C0' (carbono natural) se C12/C13 não existirem na
        biblioteca, como na ENDF/B-VII.1;
      - isótopo natural ausente da biblioteca (ex.: O18 na ENDF/B-VII.1): sua
        massa vai para o isótopo mais abundante presente. Para o O18 do
        concreto isso desloca 0,12% da massa do material.
    Retorna lista [(nuclídeo, fração em massa)].
    """
    isos = _isotopos_naturais(elemento)
    presentes = [(n, a) for n, a in isos if n in biblioteca]
    if not presentes:
        natural = f"{elemento}0"
        if natural in biblioteca:
            return [(natural, w)]
        raise KeyError(f"Nenhum isótopo de {elemento} na biblioteca.")
    massa = {n: a * openmc.data.atomic_mass(n) for n, a in isos}
    total = sum(massa.values())
    frac = {n: w * m / total for n, m in massa.items()}
    ausentes = [n for n, _ in isos if n not in biblioteca]
    if ausentes:
        principal = max(presentes, key=lambda p: p[1])[0]
        for n in ausentes:
            frac[principal] += frac.pop(n)
    return sorted(frac.items())


def material_blindagem(chave, biblioteca):
    """Material da blindagem (c, a ou p) a partir do PNNL-15870 Rev.2."""
    _exige_openmc()
    mat = openmc.Material(name=config.NOMES_MATERIAIS[chave])
    mat.set_density("g/cm3", config.DENSIDADES_G_CM3[chave])
    for el, w in config.COMPOSICOES_WO[chave].items():
        for nuc, wi in expandir_elemento_wo(el, w, biblioteca):
            mat.add_nuclide(nuc, wi, percent_type="wo")
    if chave == "p" and config.USAR_SAB_POLIETILENO:
        mat.add_s_alpha_beta("c_H_in_CH2")
    return mat


def materiais_reator():
    """Materiais do reator, copiados sem alteração do script do professor.

    Observações (não alteradas, por ser o modelo do professor):
      - 'BeO' só contém Be9;
      - frações do Zircaloy e do núcleo entram como atômicas (padrão 'ao').
    """
    _exige_openmc()
    boro = 16957.03125 * 1e-6  # CRIT_PPM do script original
    core = openmc.Material(name="Core")
    core.set_density("g/cm3", 4.5)
    core.add_nuclide("U235", 0.01995)
    core.add_nuclide("U238", 0.08005)
    core.add_nuclide("B10", boro * 0.199)
    core.add_nuclide("B11", boro * 0.801)
    core.add_nuclide("C0", 0.9 - boro)

    beo = openmc.Material(name="BeO")
    beo.set_density("g/cm3", 1.778)
    beo.add_nuclide("Be9", 1.0)

    zirc = openmc.Material(name="Zircaloy")
    zirc.set_density("g/cm3", 6.489)
    for nuc, wo in [("Zr90", 0.49692), ("Zr91", 0.10957), ("Zr92", 0.16933),
                    ("Zr94", 0.17533), ("Zr96", 0.02885), ("Cr50", 0.000417),
                    ("Cr52", 0.00837), ("Cr53", 0.000967), ("Cr54", 0.000245),
                    ("Fe54", 0.000565), ("Fe56", 0.00919), ("Fe57", 0.000216),
                    ("Fe58", 2.93e-5)]:
        zirc.add_nuclide(nuc, wo)

    ar = openmc.Material(name="Air")
    ar.set_density("g/cm3", 0.0012)
    ar.add_nuclide("N14", 0.78)
    ar.add_nuclide("O16", 0.21)
    ar.add_nuclide("Ar40", 0.01)
    return {"core": core, "beo": beo, "zirc": zirc, "ar": ar}


# ---------------------------------------------------------------------------
# Geometria
# ---------------------------------------------------------------------------
def _caixa(semi, bc=None):
    sx, sy, sz = semi
    kw = {"boundary_type": bc} if bc else {}
    p = [openmc.XPlane(-sx, **kw), openmc.XPlane(sx, **kw),
         openmc.YPlane(-sy, **kw), openmc.YPlane(sy, **kw),
         openmc.ZPlane(-sz, **kw), openmc.ZPlane(sz, **kw)]
    return +p[0] & -p[1] & +p[2] & -p[3] & +p[4] & -p[5]


@dataclass
class Geometria:
    geometry: object
    celulas: dict = field(default_factory=dict)
    superficies: dict = field(default_factory=dict)
    materiais: list = field(default_factory=list)


def construir_geometria(t, o, biblioteca, reator_ativo=True):
    """Monta a geometria Rev.00.

    reator_ativo=True  -> núcleo, refletor e vaso presentes (autovalor).
    reator_ativo=False -> o envelope do reator vira região de vácuo: toda
                          partícula que entra nele é morta (estágio 2).
    """
    _exige_openmc()
    t = np.asarray(t, dtype=float)
    rad, axi, mats = geometria.espessuras_por_camada(t, o)
    rad, axi, mats = rad[0], axi[0], mats[0]
    mr = materiais_reator()
    ar = mr["ar"]
    blind = {k: material_blindagem(k, biblioteca) for k in "cap"}

    s = {}
    bc_env = None if reator_ativo else "vacuum"
    s["env_cil"] = openmc.XCylinder(r=ENVELOPE_R_CM, boundary_type=bc_env or "transmission")
    s["env_x0"] = openmc.XPlane(ENVELOPE_X_CM[0], boundary_type=bc_env or "transmission")
    s["env_x1"] = openmc.XPlane(ENVELOPE_X_CM[1], boundary_type=bc_env or "transmission")
    envelope = -s["env_cil"] & +s["env_x0"] & -s["env_x1"]

    cel = {}
    materiais = [ar] + [blind[k] for k in "cap"]
    if reator_ativo:
        s["cil80"] = openmc.XCylinder(r=80.0)
        s["cil100"] = openmc.XCylinder(r=100.0)
        s["cil105"] = openmc.XCylinder(r=105.0)
        s["x0"] = openmc.XPlane(0.0)
        s["x390"] = openmc.XPlane(390.0)
        s["esf_nucleo"] = openmc.Sphere(x0=195.0, y0=0.0, z0=0.0, r=10.0)
        faixa = +s["x0"] & -s["x390"]
        cel["det_nucleo"] = openmc.Cell(name="Detector_in_core", fill=ar,
                                        region=-s["esf_nucleo"])
        cel["nucleo"] = openmc.Cell(name="Nucleo", fill=mr["core"],
                                    region=-s["cil80"] & faixa & +s["esf_nucleo"])
        cel["refletor"] = openmc.Cell(name="Refletor", fill=mr["beo"],
                                      region=+s["cil80"] & -s["cil100"] & faixa)
        cel["vaso"] = openmc.Cell(name="Vaso", fill=mr["zirc"],
                                  region=+s["cil100"] & -s["cil105"] & faixa)
        reator = -s["cil105"] & faixa
        cel["folga"] = openmc.Cell(name="Folga_envelope", fill=ar,
                                   region=envelope & ~reator)
        materiais = [mr["core"], mr["beo"], mr["zirc"]] + materiais
    else:
        cel["envelope_vacuo"] = openmc.Cell(name="Envelope_vacuo", fill=None,
                                            region=envelope)

    # Contêiner e as três camadas (Eq. 1 do resumo expandido)
    semi = np.array(config.CONTEINER_SEMI_CM, dtype=float)
    caixa_ant = _caixa(semi)
    cel["ar_conteiner"] = openmc.Cell(name="Ar_conteiner", fill=ar,
                                      region=caixa_ant & ~envelope)
    for k in range(3):
        semi = semi + np.array([axi[k], rad[k], rad[k]])
        caixa_k = _caixa(semi)
        cel[f"camada{k + 1}"] = openmc.Cell(
            name=f"Camada{k + 1}_{mats[k]}", fill=blind[mats[k]],
            region=caixa_k & ~caixa_ant)
        caixa_ant = caixa_k

    # Detectores e ar externo
    r = config.RAIO_DETECTOR_CM
    s["det_r"] = openmc.Sphere(*config.DETECTOR_RADIAL_CM, r=r)
    s["det_e"] = openmc.Sphere(*config.DETECTOR_AXIAL_CM, r=r)
    cel["det_r"] = openmc.Cell(name="Detector_radial", fill=ar, region=-s["det_r"])
    cel["det_e"] = openmc.Cell(name="Detector_axial", fill=ar, region=-s["det_e"])
    s["mundo"] = openmc.Sphere(r=2000.0, boundary_type="vacuum")
    cel["ar_externo"] = openmc.Cell(name="Ar_externo", fill=ar,
                                    region=-s["mundo"] & ~caixa_ant
                                    & +s["det_r"] & +s["det_e"])

    raiz = openmc.Universe(cells=list(cel.values()))
    return Geometria(openmc.Geometry(raiz), cel, s, materiais)


# ---------------------------------------------------------------------------
# Tallies
# ---------------------------------------------------------------------------
def _filtros_dose():
    fonte = config.DOSE_DATA_SOURCE
    geo = config.DOSE_GEOMETRIA
    en, cn = openmc.data.dose_coefficients("neutron", geometry=geo, data_source=fonte)
    eg, cg = openmc.data.dose_coefficients("photon", geometry=geo, data_source=fonte)
    return (openmc.EnergyFunctionFilter(en, cn), openmc.EnergyFunctionFilter(eg, cg))


def tallies_detectores(geo, rsd_alvo=None):
    """Dose (n e gama separados) e espectro nas duas esferas.

    Unidade bruta: pSv cm3 por partícula da fonte. Divide-se pelo volume da
    esfera no pós-processamento. O espectro permite recalcular H*(10) depois
    (pendência #5) sem rodar de novo.
    """
    f_n, f_g = _filtros_dose()
    pf = {"n": openmc.ParticleFilter(["neutron"]), "g": openmc.ParticleFilter(["photon"])}
    grupos = {"n": np.logspace(-5, np.log10(2.0e7), 241),
              "g": np.logspace(3, np.log10(2.0e7), 121)}
    tallies = []
    for det in ("det_r", "det_e"):
        cf = openmc.CellFilter([geo.celulas[det]])
        for p, f_dose in (("n", f_n), ("g", f_g)):
            t = openmc.Tally(name=f"dose_{det}_{p}")
            t.filters = [cf, pf[p], f_dose]
            t.scores = ["flux"]
            if rsd_alvo:
                gat = openmc.Trigger("rel_err", float(rsd_alvo))
                gat.scores = ["flux"]
                t.triggers = [gat]
            tallies.append(t)
            esp = openmc.Tally(name=f"espectro_{det}_{p}")
            esp.filters = [cf, pf[p], openmc.EnergyFilter(grupos[p])]
            esp.scores = ["flux"]
            tallies.append(esp)
    return tallies


def tallies_diagnostico(geo):
    """Fluxo n e gama no ar do contêiner e em cada camada.

    Convergem com poucas histórias e servem para comparar os dois modos de
    cálculo (verificação da decomposição em dois estágios).
    """
    tallies = []
    for nome in ("ar_conteiner", "camada1", "camada2", "camada3"):
        cf = openmc.CellFilter([geo.celulas[nome]])
        t = openmc.Tally(name=f"fluxo_{nome}")
        t.filters = [cf, openmc.ParticleFilter(["neutron", "photon"])]
        t.scores = ["flux"]
        tallies.append(t)
    return tallies


def tallies_normalizacao(geo):
    """Fissão, nu-fissão e kappa-fissão no núcleo; aquecimento no sistema todo."""
    t = openmc.Tally(name="normalizacao_nucleo")
    t.filters = [openmc.CellFilter([geo.celulas["nucleo"]])]
    t.scores = ["fission", "nu-fission", "kappa-fission"]
    h = openmc.Tally(name="aquecimento_total")
    h.scores = ["heating"]
    return [t, h]


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
def _malha_entropia():
    m = openmc.RegularMesh()
    m.lower_left = (0.0, -80.0, -80.0)
    m.upper_right = (390.0, 80.0, 80.0)
    m.dimension = (13, 8, 8)
    return m


def _fonte_inicial_nucleo():
    espaco = openmc.stats.Box((0.0, -80.0, -80.0), (390.0, 80.0, 80.0))
    return openmc.IndependentSource(space=espaco, constraints={"fissionable": True})


def _planos(semi, fim, passo_fino, passo_grosso=60.0):
    """Planos simétricos: grossos dentro do contêiner, finos de semi até fim."""
    dentro = np.arange(0.0, semi, passo_grosso)
    fora = np.arange(semi, fim + 1e-9, passo_fino)
    pos = np.unique(np.concatenate([dentro, fora, [semi, fim]]))
    return np.unique(np.concatenate([-pos[::-1], pos]))


def malha_janelas_peso(passo_cm=10.0):
    """Malha retilínea das janelas de peso.

    Fina (passo_cm) da parede do contêiner até além dos detectores, onde a dose
    cai ordens de grandeza; grossa dentro do contêiner. Uma malha regular grossa
    (~60 cm) foi testada em 11/11/2026 e não propagou as janelas além de ~1
    voxel da fonte, porque a blindagem inteira cabia em 2–3 voxels.
    """
    sx, sy, sz = config.CONTEINER_SEMI_CM
    r = config.RAIO_DETECTOR_CM
    m = openmc.RectilinearMesh()
    m.x_grid = _planos(sx, config.DETECTOR_AXIAL_CM[0] + r + 5.0, passo_cm)
    m.y_grid = _planos(sy, config.DETECTOR_RADIAL_CM[1] + r + 5.0, passo_cm)
    m.z_grid = _planos(sz, sz + 3 * config.ESPESSURA_MAX_CM + 20.0, passo_cm)
    return m


def modelo_autovalor(t, o, biblioteca, *, particulas, lotes, inativos,
                     semente=None, gravar_fonte_superficie=False,
                     max_sitios=None, rsd_alvo=None, lotes_max=None):
    """Modelo de autovalor completo.

    Usado como modo 'acoplado' (uma configuração) ou como estágio 1 do modo
    'dois_estagios' (gravar_fonte_superficie=True, blindagem de referência).
    """
    _exige_openmc()
    geo = construir_geometria(t, o, biblioteca, reator_ativo=True)
    st = openmc.Settings()
    st.run_mode = "eigenvalue"
    st.particles = int(particulas)
    st.batches = int(lotes)
    st.inactive = int(inativos)
    st.photon_transport = True
    st.source = _fonte_inicial_nucleo()
    st.entropy_mesh = _malha_entropia()
    if semente is not None:
        st.seed = int(semente)
    if gravar_fonte_superficie:
        # Só partículas que SAEM da folga do envelope pelas superfícies do
        # envelope (código-fonte 0.15.3: filtro de célula aplicado após o
        # filtro de superfície; gravação só em lotes ativos).
        st.surf_source_write = {
            "surface_ids": [geo.superficies[k].id for k in ("env_cil", "env_x0", "env_x1")],
            "max_particles": int(max_sitios),
            "cellfrom": geo.celulas["folga"].id,
        }
    tallies = tallies_detectores(geo, rsd_alvo=rsd_alvo)
    tallies += tallies_diagnostico(geo) + tallies_normalizacao(geo)
    if rsd_alvo:
        st.trigger_active = True
        st.trigger_max_batches = int(lotes_max or 10 * lotes)
        st.trigger_batch_interval = 5
    model = openmc.Model(geo.geometry, openmc.Materials(geo.materiais), st,
                         openmc.Tallies(tallies))
    return model, geo


# Coeficientes efetivos de atenuação (1/cm) para montar janelas de peso por
# configuração. Calibrados de forma grosseira nos perfis MAGIC de 11/11/2026
# (concreto ~0,09–0,10; aço ~0,06; PEB sem dado, adotado 0,10). Afetam só a
# eficiência: qualquer janela de peso preserva a média do estimador.
LAMBDA_JANELA_CM = {"c": 0.09, "a": 0.07, "p": 0.10}


def janelas_analiticas(t, o, lambdas=None, passo_cm=10.0, razao=5.0, lb_fonte=0.5, max_split=10):
    """Janelas de peso (nêutron e fóton) montadas para a configuração (t, o).

    Importância aproximada, no espírito do CADIS mas sem solução adjunta:

        I(x) = sum_d exp(-tau_rest_d(x)) / max(|x - x_d|, r_det)^2,  d em {radial, axial}

    tau_rest_d = (espessura óptica total da blindagem na direção do detector d)
    menos a espessura óptica já atravessada pelo voxel para fora do contêiner,
    tau_trav = sum_eixos sum_camadas lambda_mat * trecho. O limite inferior é
    lb = k / I(x), com k tal que lb = lb_fonte na saída do vaso.
    O termo 1/r^2 concentra o esforço nas trajetórias que levam aos detectores.
    """
    _exige_openmc()
    lam = dict(LAMBDA_JANELA_CM if lambdas is None else lambdas)
    rad, axi, mats = geometria.espessuras_por_camada(np.asarray(t, float), o)
    rad, axi, mats = rad[0], axi[0], mats[0]
    lk = np.array([lam[m] for m in mats])
    malha = malha_janelas_peso(passo_cm)
    cx = 0.5 * (malha.x_grid[1:] + malha.x_grid[:-1])
    cy = 0.5 * (malha.y_grid[1:] + malha.y_grid[:-1])
    cz = 0.5 * (malha.z_grid[1:] + malha.z_grid[:-1])
    semi = config.CONTEINER_SEMI_CM

    def tau_eixo(c, s, esp):
        d = np.maximum(np.abs(c) - s, 0.0)
        acum = np.concatenate([[0.0], np.cumsum(esp)])
        trechos = np.clip(d[:, None] - acum[None, :-1], 0.0, esp[None, :])
        return trechos @ lk

    tx, ty, tz = tau_eixo(cx, semi[0], axi), tau_eixo(cy, semi[1], rad), tau_eixo(cz, semi[2], rad)
    trav = tx[:, None, None] + ty[None, :, None] + tz[None, None, :]
    X, Y, Z = np.meshgrid(cx, cy, cz, indexing="ij")
    imp = np.zeros_like(trav)
    for pos, total in ((config.DETECTOR_RADIAL_CM, float(rad @ lk)),
                       (config.DETECTOR_AXIAL_CM, float(axi @ lk))):
        r2 = (X - pos[0]) ** 2 + (Y - pos[1]) ** 2 + (Z - pos[2]) ** 2
        r2 = np.maximum(r2, config.RAIO_DETECTOR_CM ** 2)
        imp += np.exp(-np.maximum(total - trav, 0.0)) / r2
    # normalização na saída do vaso, a meio comprimento do núcleo
    i0 = (np.searchsorted(malha.x_grid, 195.0) - 1, np.searchsorted(malha.y_grid, ENVELOPE_R_CM) - 1,
          np.searchsorted(malha.z_grid, 0.0) - 1)
    lb = lb_fonte * imp[i0] / imp
    return [openmc.WeightWindows(malha, lb.reshape(*malha.dimension, 1), upper_bound_ratio=razao,
                                 particle_type=p, max_split=int(max_split))
            for p in ("neutron", "photon")]


def modelo_estagio2(t, o, biblioteca, arquivo_fonte, *, particulas, lotes,
                    semente=None, rsd_alvo=None, lotes_max=None,
                    gerar_janelas=False, iteracoes_magic=10, arquivo_janelas=None,
                    passo_malha_cm=10.0, max_divisoes=200,
                    limiar_magic=0.5, janelas="analiticas", lambdas=None,
                    max_split_evento=10):
    """Estágio 2: fonte fixa a partir da fonte de superfície do estágio 1.

    gerar_janelas=True  -> rodada só para gerar weight_windows.h5 (MAGIC iterativo,
                           nêutrons e fótons, janelas aplicadas a cada iteração).
    arquivo_janelas     -> rodada de produção usando as janelas já geradas.

    max_divisoes limita as divisões por história (Settings.max_history_splits,
    0.15.3). Sem esse teto, janelas estimadas com pouca estatística provocaram,
    no teste de 11/11/2026, divisão descontrolada (mais de 12 min para 4 000
    histórias). limiar_magic: voxels com erro relativo do fluxo acima dele não
    recebem janela (parâmetro 'threshold' do MAGIC).
    """
    _exige_openmc()
    geo = construir_geometria(t, o, biblioteca, reator_ativo=False)
    st = openmc.Settings()
    st.run_mode = "fixed source"
    st.particles = int(particulas)
    st.photon_transport = True
    st.source = openmc.FileSource(arquivo_fonte)
    st.max_history_splits = int(max_divisoes)
    if semente is not None:
        st.seed = int(semente)
    if gerar_janelas:
        malha = malha_janelas_peso(passo_malha_cm)
        st.batches = int(iteracoes_magic)
        geradores = []
        for p in ("neutron", "photon"):
            gw = openmc.WeightWindowGenerator(malha, particle_type=p, method="magic",
                                              max_realizations=int(iteracoes_magic))
            gw.update_parameters = {"value": "mean", "threshold": float(limiar_magic),
                                    "ratio": 5.0}
            geradores.append(gw)
        st.weight_window_generators = geradores
        tallies = tallies_detectores(geo)  # para acompanhar a evolução
    else:
        st.batches = int(lotes)
        if arquivo_janelas or janelas == "analiticas":
            # Uso de janelas prontas (guia de redução de variância, 0.15.3)
            if arquivo_janelas:
                st.weight_windows_file = arquivo_janelas
            else:
                st.weight_windows = janelas_analiticas(t, o, lambdas, passo_malha_cm,
                                                       max_split=max_split_evento)
            st.weight_windows_on = True
            st.weight_window_checkpoints = {"collision": True, "surface": True}
            st.survival_biasing = False
        tallies = tallies_detectores(geo, rsd_alvo=rsd_alvo)
        if rsd_alvo:
            st.trigger_active = True
            st.trigger_max_batches = int(lotes_max or 20 * lotes)
            st.trigger_batch_interval = 5
    tallies += tallies_diagnostico(geo)
    model = openmc.Model(geo.geometry, openmc.Materials(geo.materiais), st,
                         openmc.Tallies(tallies))
    return model, geo
