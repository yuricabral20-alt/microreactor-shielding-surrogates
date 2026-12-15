"""Itens 11, 18 e 28 a partir das previsões caso a caso do teste (replay congelado).
Uso: python analise_teste_caso.py <pred_gp.csv> <pred_cb.csv|-> <saida_prefixo>"""
import sys, os, numpy as np, pandas as pd
COD = os.path.expanduser("~/an/cod"); sys.path.insert(0, COD)
from rev00 import geometria
pg, pc, pref = sys.argv[1], sys.argv[2], sys.argv[3]
P = pd.concat([pd.read_csv(f) for f in (pg, pc) if f != "-" and os.path.exists(f)])
doe = pd.read_csv(f"{COD}/doe/doe_rev00.csv")
P = P.merge(doe[["id", "ordem_nome"]], on="id")
P["rsd"] = P["sy"] * np.log(10) * 100            # RSD (%) aproximado do rótulo
P["e"] = P["mu"] - P["y"]
B = 10000; rng = np.random.default_rng(11)
out = []

# conferência: RMSE por (n, seq, det, modelo, repr) contra o congelado
ref = pd.read_csv(f"{COD}/analise_artigo/teste_reservado/metricas_teste_congelado.csv")
r = P.groupby(["n", "seq", "det", "modelo", "repr"])["e"].apply(lambda e: np.sqrt(np.mean(e**2))).rename("rmse_rep").reset_index()
c = r.merge(ref, on=["n", "seq", "det", "modelo", "repr"])
out.append(f"Conferência do replay: {len(c)} combinações, |dif RMSE| máx = {np.abs(c.rmse_rep - c.rmse).max():.2e}")

# item 11: bootstrap pareado dos casos (mesmos casos reamostrados em todas as sequências)
casos = np.sort(P["id"].unique()); nc = len(casos); idx = {i: k for k, i in enumerate(casos)}
linhas = []
for (mod, d, n), g in P.groupby(["modelo", "det", "n"]):
    E = {}
    for rp, h in g.groupby("repr"):
        M = np.full((h.seq.max(), nc), np.nan)
        M[h.seq.values - 1, h.id.map(idx).values] = h.e.values ** 2
        E[rp] = M
    for a, b in (("fisica", "controle"), ("fisica", "bruta"), ("controle", "bruta")):
        if a not in E or b not in E: continue
        def dif(cols):
            return np.mean(np.sqrt(E[a][:, cols].mean(1)) - np.sqrt(E[b][:, cols].mean(1)))
        obs = dif(np.arange(nc))
        bs = np.array([dif(rng.integers(0, nc, nc)) for _ in range(B)])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        linhas.append({"modelo": mod, "det": d, "n": n, "comparacao": f"{a} - {b}", "dif_rmse": obs,
                       "ic95_inf": lo, "ic95_sup": hi, "frac_boot_negativa": (bs < 0).mean()})
bt = pd.DataFrame(linhas); bt.to_csv(pref + "item11_bootstrap.csv", index=False)
out.append("\n=== Item 11: dif. de RMSE (média nas sequências), IC 95 % por bootstrap pareado dos 68 casos ===")
out.append(bt.round(3).to_string(index=False))

# item 18: RMSE por faixa de RSD e com filtro RSD < 50 %
P["faixa"] = pd.cut(P.rsd, [0, 20, 50, 1e9], labels=["<20", "20-50", ">=50"], right=False)
f = P[P.repr.isin(["bruta", "controle", "fisica"])]
t18 = f.groupby(["modelo", "det", "n", "repr", "faixa"], observed=True).apply(
    lambda g: pd.Series({"rmse": np.sqrt((g.e**2).mean()), "vies": g.e.mean(), "piso": np.sqrt((g.sy**2).mean()),
                         "casos": g.id.nunique()}), include_groups=False).reset_index()
t18.to_csv(pref + "item18_faixas.csv", index=False)
out.append("\n=== Item 18: RMSE, viés médio (mu - y) e piso de ruído por faixa de RSD do rótulo ===")
out.append(t18[t18.n.isin([100, 200])].round(3).to_string(index=False))
nb = f.groupby(["det"]).apply(lambda g: g.drop_duplicates("id").groupby("faixa", observed=True).size(), include_groups=False)
out.append("\nCasos de teste por faixa:\n" + nb.to_string())

# item 28: calibração do GP (preditiva do rótulo ruidoso: sd_lat^2 + sy^2)
g = P[(P.modelo == "gp") & P.repr.isin(["bruta", "controle", "fisica"])].copy()
if len(g):
    g["z"] = g.e / np.sqrt(g.sd**2 + g.sy**2)
    g["z_lat"] = g.e / g.sd
    g["cob90"] = g.z.abs() < 1.645
    g["cob95"] = g.z.abs() < 1.960
    g["subestima"] = g.e < 0                       # previsão abaixo do rótulo
    # distância ao treino (NN na mesma ordem, espessuras normalizadas) só para n = 200
    base_t = doe.set_index("id")
    cols = list(geometria.COLUNAS_T)
    dev = doe[doe.conjunto == "desenv"]
    lo, hi = 23.0, 67.0
    def dnn(i):
        r0 = base_t.loc[i]; D = dev[dev.ordem == r0.ordem]
        return np.min(np.linalg.norm((D[cols].values - r0[cols].values.astype(float)) / (hi - lo), axis=1))
    dist = {i: dnn(i) for i in g.id.unique()}
    g["dist"] = g.id.map(dist)
    g["faixa_dist"] = pd.qcut(g.dist, 3, labels=["perto", "meio", "longe"])
    res = []
    for chave in ("ordem_nome", "faixa", "faixa_dist"):
        x = g[g.n == 200].groupby(["det", "repr", chave], observed=True).agg(
            casos=("id", "nunique"), cob90=("cob90", "mean"), cob95=("cob95", "mean"),
            z_med=("z", "median"), sd_z=("z", "std"), frac_subest=("subestima", "mean")).reset_index()
        x.insert(0, "estrato", chave); res.append(x.rename(columns={chave: "nivel"}))
    cal = pd.concat(res); cal.to_csv(pref + "item28_calibracao.csv", index=False)
    glob = g.groupby(["n", "det", "repr"]).agg(cob90=("cob90", "mean"), cob95=("cob95", "mean"),
                                               sd_z=("z", "std"), z_med=("z", "median")).reset_index()
    out.append("\n=== Item 28: calibração global do GP (z = (mu - y)/sqrt(sd^2 + sy^2)), nominal 0,90/0,95, sd_z ideal 1 ===")
    out.append(glob.round(3).to_string(index=False))
    out.append("\n=== Item 28: por ordem, faixa de RSD e distância ao treino (n = 200) ===")
    out.append(cal.round(3).to_string(index=False))
    # cobertura conjunta (os dois detectores cobertos no mesmo caso)
    j = g.pivot_table(index=["n", "seq", "repr", "id"], columns="det", values="cob90").dropna()
    jj = (j.det_r.astype(bool) & j.det_e.astype(bool)).groupby(level=["n", "repr"]).mean()
    out.append("\nCobertura conjunta 90 % (os dois detectores), nominal 0,81 se independentes:\n" + jj.round(3).to_string())
open(pref + "resumo.txt", "w").write("\n".join(out)); print("\n".join(out))
