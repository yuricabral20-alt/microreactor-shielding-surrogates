"""E5: variância lognormal no lugar de RSD/ln 10 e termo de ruído extra livre (WhiteKernel ajustado por máxima verossimilhança).
Variantes do GP congelado (mesmo núcleo, limites, 5 reinícios e sementes), só na validação:
 V0 congelado (RSD/ln10)   V1 lognormal   V2 RSD/ln10 + ruído extra   V3 lognormal + ruído extra
Uso: python e5.py det_r|det_e"""
import sys, time; sys.path.insert(0, "/home/claude/expl/scripts"); sys.path.insert(0, "/home/claude/expl/cod")
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, Matern, WhiteKernel
import comum
from rev00 import atributos
from rev00.modelos import GPDose, NasColunas

class GPVar(GPDose):
    def __init__(self, extra=False, **kw):
        super().__init__(**kw); self.extra = extra
    def fit(self, X, o, y, sy):
        Z = self._entrada(X, o, ajustar=True)
        self.ym, self.ys = float(np.mean(y)), float(np.std(y)) or 1.0
        yz = (np.asarray(y) - self.ym) / self.ys
        alpha = (np.asarray(sy) / self.ys) ** 2 + 1e-10
        p = X.shape[1]
        matern = NasColunas(Matern(length_scale=np.ones(p), length_scale_bounds=(1e-2, 1e5), nu=2.5), 0, p)
        categ = NasColunas(RBF(length_scale=1.0, length_scale_bounds=(0.33, 100.0)), p, p + 6)
        nucleo = ConstantKernel(1.0, (1e-3, 1e3)) * matern * categ
        if self.extra:
            nucleo = nucleo + WhiteKernel(noise_level=0.05, noise_level_bounds=(1e-6, 10.0))
        self.gp = GaussianProcessRegressor(nucleo, alpha=alpha, normalize_y=False, n_restarts_optimizer=self.reinicios, random_state=self.semente)
        self.gp.fit(Z, yz)
        self.var_extra = float(self.gp.kernel_.k2.noise_level) * self.ys ** 2 if self.extra else 0.0
        return self
    def predict_lat(self, X, o):
        Z = self._entrada(X, o)
        m, s = self.gp.predict(Z, return_std=True)
        v = (s * self.ys) ** 2 - self.var_extra          # tira o ruído branco: variância da função latente
        return m * self.ys + self.ym, np.sqrt(np.clip(v, 0, None))

det = sys.argv[1]
b = comum.base_desenv(); seqs = comum.sequencias()
coef = atributos.carregar_coeficientes(atributos.ARQ_COEFICIENTES)
t = b[comum.COLS_T].to_numpy(); o = b.ordem.to_numpy()
y = b[f"y_{det}"].to_numpy(); sy_rsd = b[f"sy_{det}"].to_numpy()
rsd = sy_rsd * np.log(10); sy_ln = np.sqrt(np.log1p(rsd ** 2)) / np.log(10)
VAR = {"V0": (sy_rsd, False), "V1": (sy_ln, False), "V2": (sy_rsd, True), "V3": (sy_ln, True)}
out = []; t0 = time.time()
for r in ("bruta", "controle", "fisica"):
    X = atributos.representacao(t, o, r, coef if r == "fisica" else None)
    for n, s, tr, ev in comum.divisoes(b, seqs):
        sem = 1000 * (s + 1) + n
        for v, (sy, extra) in VAR.items():
            m = GPVar(extra=extra, semente=sem).fit(X[tr], o[tr], y[tr], sy[tr])
            mu, sl = m.predict_lat(X[ev], o[ev])
            for i, k in enumerate(ev):
                out.append((det, r, n, s + 1, v, int(b.id[k]), y[k], sy[k], mu[i], sl[i], m.var_extra))
    print(r, "ok", round(time.time() - t0), "s", flush=True)
pd.DataFrame(out, columns=["det", "repr", "n", "seq", "var", "id", "y", "sy", "mu", "s_lat", "var_extra"]).to_csv(f"/home/claude/expl/saida/e5_pred_{det}.csv", index=False)
print("FIM", flush=True)
