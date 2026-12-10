"""TESTE DE SOFTWARE do pipeline de aprendizado e otimização.

Os rótulos aqui são gerados por uma função analítica ARBITRÁRIA, só para
verificar que o código roda de ponta a ponta. Não são dados de dose, não têm
valor físico e não podem aparecer em nenhum texto do artigo.
"""
import numpy as np
import pandas as pd
import pytest

from rev00 import atributos, doe, estatistica, experimento, geometria, otimizacao
from rev00.modelos import CatBoostDose, GPDose

COEF_TESTE = {"sigma_rem_cm-1": np.array([1.0, 2.0, 3.0]) / 20,  # arbitrários
              "mu_cm-1": np.array([3.0, 1.0, 2.0]) / 20}


def _rotulo_sintetico(t, o, rng, rsd=0.05):
    a = np.array([0.04, 0.06, 0.05])
    yr = 4.0 - (t[:, :3] @ a) + 0.002 * t[:, 0] * t[:, 2] / 45 + 0.05 * (o % 3)
    ye = 3.5 - (t[:, 3:] @ a) + 0.002 * t[:, 3] * t[:, 5] / 45 - 0.03 * (o // 3)
    s = rsd / np.log(10)
    return yr + rng.normal(0, s, len(t)), ye + rng.normal(0, s, len(t)), np.full(len(t), s)


@pytest.fixture(scope="module")
def base():
    d = doe.gerar(replicas=5)
    rng = np.random.default_rng(0)
    t, o, c = d["t"], d["ordem"], d["conjunto"]
    ordem = np.concatenate([np.flatnonzero(c == "desenv"), np.flatnonzero(c == "teste")])
    t, o, c = t[ordem], o[ordem], c[ordem]
    yr, ye, s = _rotulo_sintetico(t, o, rng)
    df = pd.DataFrame(t, columns=geometria.COLUNAS_T)
    df.insert(0, "id", np.arange(1, len(t) + 1))
    df["conjunto"], df["ordem"] = c, o
    df["y_det_r"], df["y_det_e"], df["sy_det_r"], df["sy_det_e"] = yr, ye, s, s
    seqs = doe.sequencias_aninhadas(np.arange(1, 201), o[:200], n_seq=3)
    return df, seqs


def test_dimensoes_das_representacoes(base):
    df, _ = base
    t = df[list(geometria.COLUNAS_T)].to_numpy()
    o = df["ordem"].to_numpy()
    assert atributos.representacao(t, o, "bruta").shape[1] == 6
    assert atributos.representacao(t, o, "controle").shape[1] == 15
    Xf = atributos.representacao(t, o, "fisica", COEF_TESTE)
    assert Xf.shape[1] == 15
    assert atributos.remover_bloco(Xf, "material").shape[1] == 11
    # frações entre 0 e 1; massa positiva
    assert np.all((Xf[:, 6:10] > 0) & (Xf[:, 6:10] < 1)) and np.all(Xf[:, 10] > 0)


def test_coeficientes_vazios_sao_recusados(tmp_path):
    import json
    arq = tmp_path / "coef.json"
    arq.write_text(json.dumps({"sigma_rem_cm-1": {"fonte": "", "valores": {"c": None, "a": None, "p": None}},
                               "mu_cm-1": {"fonte": "", "valores": {"c": None, "a": None, "p": None}}}))
    with pytest.raises(ValueError):
        atributos.carregar_coeficientes(str(arq))


def test_coeficientes_preenchidos_tem_fonte():
    c = atributos.carregar_coeficientes()
    assert c["sigma_rem_cm-1"].shape == (3,) and (c["mu_cm-1"] > 0).all()


def test_sequencias_aninhadas_e_equilibradas(base):
    df, seqs = base
    for s in seqs:
        assert len(set(s)) == 200
        cont = np.bincount(df.set_index("id").loc[s[:25], "ordem"], minlength=6)
        assert cont.min() >= 4 and cont.max() <= 5


def test_gp_e_catboost_ajustam(base):
    df, _ = base
    t = df[list(geometria.COLUNAS_T)].to_numpy()[:100]
    o = df["ordem"].to_numpy()[:100]
    y, sy = df["y_det_r"].to_numpy()[:100], df["sy_det_r"].to_numpy()[:100]
    X = atributos.representacao(t, o, "bruta")
    for ard in (True, False):
        for categ in ("produto", "onehot", "nenhuma"):
            gp = GPDose(ard=ard, categ=categ, reinicios=0).fit(X, o, y, sy)
            m, s = gp.predict(X, o, return_std=True)
            assert np.all(np.isfinite(m)) and np.all(s >= 0)
    cb = CatBoostDose(iteracoes=50, grade={"depth": (3,), "l2_leaf_reg": (3.0,)}, dobras=3).fit(X, o, y)
    assert np.isfinite(cb.predict(X, o)).all()


def test_experimento_trava_e_estatistica(base, tmp_path):
    df, seqs = base
    op = {"gp": {"reinicios": 0},
          "catboost": {"iteracoes": 30, "grade": {"depth": (3,), "l2_leaf_reg": (3.0,)}, "dobras": 3}}
    r = experimento.rodar(df, seqs, COEF_TESTE, str(tmp_path), avaliacao="validacao",
                          tamanhos=(25, 50), opcoes=op, dets=("det_r",))
    assert set(r["repr"]) >= {"bruta", "controle", "fisica", "fisica_sem_transporte"}
    comp = estatistica.comparacoes_pareadas(r, tamanhos=(25, 50))
    assert len(comp) == 4 and comp["p_wilcoxon"].between(0, 1).all()
    experimento.rodar(df, seqs, COEF_TESTE, str(tmp_path), avaliacao="teste",
                      tamanhos=(25,), opcoes=op, dets=("det_r",), modelos=("gp",), ablacao=False)
    with pytest.raises(RuntimeError):
        experimento.rodar(df, seqs, COEF_TESTE, str(tmp_path), avaliacao="teste",
                          tamanhos=(25,), opcoes=op, dets=("det_r",), modelos=("gp",))


def test_holm():
    p = np.array([0.01, 0.04, 0.03, 0.005])
    aj = estatistica.holm(p)
    assert np.allclose(aj, [0.03, 0.06, 0.06, 0.02])


def test_nsga2_roda_e_respeita_restricoes(base):
    df, _ = base
    t = df[list(geometria.COLUNAS_T)].to_numpy()[:100]
    o = df["ordem"].to_numpy()[:100]
    X = atributos.representacao(t, o, "bruta")
    mods = {d: GPDose(reinicios=0).fit(X, o, df[f"y_{d}"].to_numpy()[:100],
                                       df[f"sy_{d}"].to_numpy()[:100]) for d in ("det_r", "det_e")}
    frente = otimizacao.otimizar(mods, "bruta", pop=24, geracoes=15)
    assert len(frente) > 0
    assert (frente[["g_det_r", "g_det_e"]] <= 1e-9).all().all()
    assert {"mu_det_r", "sigma_det_r"} <= set(frente.columns)
    # R5: com k = 1,645, o limite superior previsto respeita a meta
    lim = np.log10(0.1)
    assert (frente["mu_det_r"] + 1.645 * frente["sigma_det_r"] <= lim + 1e-9).all()


def test_nucleo_produto_recupera_rho():
    """R4: duas ordens com a mesma função mais um deslocamento -> rho alto;
    ordens com funções independentes -> rho baixo."""
    rng = np.random.default_rng(3)
    X = rng.uniform(0, 1, size=(120, 2))
    o = np.repeat(np.arange(6), 20)
    f = np.sin(3 * X[:, 0]) + X[:, 1]
    y_igual = f + 0.05 * o
    y_indep = np.array([np.sin(3 * X[i, 0] + 2.1 * o[i]) * (1 + o[i] % 2) for i in range(120)])
    s = np.full(120, 0.01)
    r_igual = GPDose(reinicios=2).fit(X, o, y_igual, s).rho_ordens()
    r_indep = GPDose(reinicios=2).fit(X, o, y_indep, s).rho_ordens()
    assert r_igual > 0.9 and r_indep < r_igual


def test_regra_das_20_confirmacoes():
    """R6: cotas 7/7/6, extremos incluídos, sobra redistribuída."""
    def fr(n):
        v = np.linspace(100, 500, n)
        return pd.DataFrame({"volume_m3": v, "massa_t": 3 * v, "ordem": 0})
    sel = otimizacao.selecionar_confirmacoes({"fisica": fr(40), "controle": fr(30), "bruta": fr(25)})
    assert len(sel) == 20
    assert sel["repr"].value_counts().to_dict() == {"fisica": 7, "controle": 7, "bruta": 6}
    f = sel[sel["repr"] == "fisica"]["volume_m3"]
    assert f.min() == 100 and f.max() == 500
    sel2 = otimizacao.selecionar_confirmacoes({"fisica": fr(40), "controle": fr(30), "bruta": fr(3)})
    assert len(sel2) == 20 and (sel2["repr"] == "bruta").sum() == 3
    assert (sel2["repr"] == "fisica").sum() == 10
