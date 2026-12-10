import sys; sys.path.insert(0, "/home/claude/expl/scripts")
import numpy as np, pandas as pd
from scipy import stats
import comum
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
p = pd.concat([pd.read_csv(f"/home/claude/expl/saida/e5_pred_{d}.csv") for d in ("det_r", "det_e")])
# conferência: V0 reproduz o RMSE congelado?
val = pd.read_csv(comum.VAL)
v0 = p[p["var"] == "V0"].groupby(["det", "repr", "n", "seq"]).apply(lambda g: np.sqrt(np.mean((g.mu - g.y) ** 2))).rename("rmse_v0").reset_index()
chk = v0.merge(val[val.modelo == "gp"], on=["det", "repr", "n", "seq"])
print("Conferência V0 x congelado: máx |dif RMSE| =", round(float(np.max(np.abs(chk.rmse_v0 - chk.rmse))), 6), "| n =", len(chk))
p["sy_var"] = np.where(p["var"].isin(["V1", "V3"]), np.sqrt(np.log1p((p.sy * np.log(10)) ** 2)) / np.log(10), p.sy)
p["s_pred"] = np.sqrt(p.s_lat ** 2 + p.sy_var ** 2 + p.var_extra)
p["z"] = (p.y - p.mu) / p.s_pred
p["e2"] = (p.mu - p.y) ** 2
p["cob_lat"] = p.y <= p.mu + 1.645 * p.s_lat
p["cob_pred"] = p.y <= p.mu + 1.645 * p.s_pred
p["sigma_extra"] = np.sqrt(p.var_extra)
g = p.groupby(["det", "n", "repr", "var", "seq"]).agg(rmse=("e2", lambda x: np.sqrt(x.mean())), cob_lat=("cob_lat", "mean"), cob_pred=("cob_pred", "mean"),
        sd_z=("z", "std"), frac_z2=("z", lambda z: np.mean(np.abs(z) > 2)), sigma_extra=("sigma_extra", "first")).reset_index()
t = g.groupby(["det", "n", "repr", "var"]).median(numeric_only=True).drop(columns="seq").reset_index()
pd.set_option("display.width", 220)
print(t.round(3).to_string(index=False))
t.to_csv("/home/claude/expl/saida/e5_resumo.csv", index=False)
print("\nResumo por variante (mediana sobre det, n, repr):")
print(t.groupby("var")[["rmse", "cob_lat", "cob_pred", "sd_z", "frac_z2", "sigma_extra"]].median().round(3).to_string())
print("\nσ_extra (log10) por det e n, mediana sobre repr e sequências, V2:")
print(g[g["var"] == "V2"].groupby(["det", "n"]).sigma_extra.median().round(3).unstack().to_string())
# QQ: n=100, física, V0 e V2
fig, ax = plt.subplots(1, 2, figsize=(9, 4.2))
for a, d in zip(ax, ("det_r", "det_e")):
    for v, c in (("V0", "C0"), ("V2", "C1")):
        z = np.sort(p[(p.det == d) & (p.n == 100) & (p.repr == "fisica") & (p["var"] == v)].z)
        q = stats.norm.ppf((np.arange(1, len(z) + 1) - 0.5) / len(z))
        a.plot(q, z, ".", ms=2, color=c, label={"V0": "frozen noise (RSD/ln 10)", "V2": "+ free extra noise"}[v])
    a.plot([-4, 4], [-4, 4], "k-", lw=0.8); a.set_xlim(-4, 4); a.set_ylim(-8, 8)
    a.set_title({"det_r": "Radial detector", "det_e": "Axial detector"}[d] + ", GP physics, n = 100")
    a.set_xlabel("Normal quantile"); a.set_ylabel("Standardized residual z"); a.legend(fontsize=8)
plt.tight_layout(); plt.savefig("/home/claude/expl/saida/e5_qq.png", dpi=150)
