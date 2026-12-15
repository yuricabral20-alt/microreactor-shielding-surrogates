"""Variantes POST HOC (itens 7, 8 e 16 do professor), no mesmo laço, sementes e
sequências do protocolo pré-especificado. Avalia em validação (dev fora do treino)
e no teste (68 casos). Não grava trava nem altera código congelado.
Uso: python variantes_posthoc.py <gp|catboost|ridge> <validacao|teste> <saida.csv>"""
import os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
COD = os.path.expanduser("~/an/cod"); sys.path.insert(0, COD)
from rev00 import atributos, experimento, geometria
from rev00.modelos import CatBoostDose, GPDose
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

nm, aval, saida = sys.argv[1], sys.argv[2], sys.argv[3]
base = experimento.carregar_base(f"{COD}/doe/doe_rev00.csv",
    os.path.expanduser("~/an/openmc/trabalho/rev00/campanha/hstar10_refinado_poster_2026-11-15.csv"), "Hstar")
seqs = pd.read_csv(f"{COD}/doe/sequencias.csv").drop(columns="sequencia").to_numpy()
coef = atributos.carregar_coeficientes(f"{COD}/rev00/coeficientes.json")
t = base[list(geometria.COLUNAS_T)].to_numpy(); o = base["ordem"].to_numpy(); ids = base["id"].to_numpy()
pos = {int(i): k for k, i in enumerate(ids)}
dev = base["conjunto"].to_numpy() == "desenv"; tes = np.flatnonzero(base["conjunto"].to_numpy() == "teste")

# volumes por material (m3), sem densidade
vc = geometria.volumes_camadas_cm3(t, o); _, _, mats = geometria.espessuras_por_camada(t, o)
vol = np.column_stack([(vc * (mats == m)).sum(axis=1) / 1e6 for m in "cap"])
tn = atributos.representacao(t, o, "bruta")
F = atributos.representacao(t, o, "fisica", coef)
im = atributos.NOMES["fisica"].index("massa_t")
massa = F[:, [im]]
from rev00 import config
rho = config.DENSIDADES_G_CM3                           # placebos iguais aos da E1 (03/12)
perm1 = {"c": rho["a"], "a": rho["p"], "p": rho["c"]}
perm2 = {"c": rho["p"], "a": rho["c"], "p": rho["a"]}
def troca(dens):
    Xp = F.copy(); Xp[:, im] = geometria.massa_t(t, o, densidades=dens); return Xp
sem_m = np.delete(F, im, axis=1)
pares_dir = np.column_stack([tn[:, 0]*tn[:, 1], tn[:, 0]*tn[:, 2], tn[:, 1]*tn[:, 2],
                             tn[:, 3]*tn[:, 4], tn[:, 3]*tn[:, 5], tn[:, 4]*tn[:, 5]])
X = {
    "fisica_volumes": np.hstack([sem_m, vol]),           # massa -> 3 volumes (item 7)
    "fisica_perm1": troca(perm1),                        # massa com densidades permutadas (item 7)
    "fisica_perm2": troca(perm2),
    "bruta_massa": np.hstack([tn, massa]),               # massa isolada (item 7)
    "bruta_volumes": np.hstack([tn, vol]),               # volumes isolados (item 7)
    "controle_interacoes": np.hstack([tn, tn[:, :3]*tn[:, 3:], pares_dir]),  # 15 atributos (item 8)
    "controle_sem_produtos": np.hstack([tn, tn**2]),     # ablação dos produtos (item 8)
}
if nm in ("ridge", "tweedie"):   # item 16 e W8: as três representações pré-especificadas
    X = {r: atributos.representacao(t, o, r, coef if r == "fisica" else None) for r in ("bruta", "controle", "fisica")}

class RidgeDose:
    def __init__(self, semente=0): pass
    def _z(self, X, o, aj=False):
        oh = np.eye(6)[np.asarray(o, int)]
        if aj: self.esc = StandardScaler().fit(X)
        return np.hstack([self.esc.transform(X), oh])
    def fit(self, X, o, y, sy=None):
        self.m = RidgeCV(alphas=np.logspace(-4, 3, 30)).fit(self._z(X, o, True), y); return self
    def predict(self, X, o, return_std=False):
        m = self.m.predict(self._z(X, o)); return (m, np.full_like(m, np.nan)) if return_std else m

class TweedieDose(CatBoostDose):
    """W8 (exploratória): CatBoost com perda Tweedie (ligação log) treinado na dose linear,
    escala relativa (dose/mediana do treino); previsão devolvida em log10."""
    def _modelo(self, **hp):
        from catboost import CatBoostRegressor
        return CatBoostRegressor(iterations=self.iteracoes, learning_rate=self.taxa,
                                 loss_function="Tweedie:variance_power=1.5", random_seed=self.semente,
                                 verbose=0, thread_count=self.threads, allow_writing_files=False, **hp)
    def fit(self, X, o, y, sy=None):
        import itertools
        from sklearn.model_selection import KFold
        df = self._quadro(X, o); y = np.asarray(y); self.c = float(np.median(y))
        z = 10 ** (y - self.c); cat = [df.columns.get_loc("ordem")]
        kf = KFold(n_splits=min(self.dobras, len(y)), shuffle=True, random_state=self.semente)
        melhor, em = None, np.inf
        for v in itertools.product(*self.grade.values()):
            hp = dict(zip(self.grade.keys(), v)); er = []
            for a, b in kf.split(df):
                m = self._modelo(**hp).fit(df.iloc[a], z[a], cat_features=cat)
                p = np.log10(np.maximum(m.predict(df.iloc[b]), 1e-30)) + self.c
                er.append(np.sqrt(np.mean((p - y[b]) ** 2)))
            if np.mean(er) < em: melhor, em = hp, float(np.mean(er))
        self.hp = melhor; self.cb = self._modelo(**melhor).fit(df, z, cat_features=cat); return self
    def predict(self, X, o, return_std=False):
        m = np.log10(np.maximum(self.cb.predict(self._quadro(X, o)), 1e-30)) + self.c
        return (m, np.full_like(m, np.nan)) if return_std else m

fab = {"gp": GPDose, "catboost": CatBoostDose, "ridge": RidgeDose, "tweedie": TweedieDose}[nm]
PARTS = saida + '.partes'; os.makedirs(PARTS, exist_ok=True)
for n in (25, 50, 100, 200):
    n_seq = 1 if n >= dev.sum() else len(seqs)
    for s in range(n_seq):
        parte = f'{PARTS}/n{n}_s{s+1}.csv'
        if os.path.exists(parte): continue
        linhas = []
        disp = [pos[int(i)] for i in seqs[s] if int(i) in pos]
        tr = np.array(disp) if n >= dev.sum() else np.array(disp[:n])
        evs = {"teste": tes, "validacao": np.setdiff1d(np.flatnonzero(dev), tr)}
        if aval != "ambos": evs = {aval: evs[aval]}
        evs = {k: v for k, v in evs.items() if len(v)}
        for d in ("det_r", "det_e"):
            y, sy = base[f"y_{d}"].to_numpy(), base[f"sy_{d}"].to_numpy()
            sem = 1000 * (s + 1) + n
            for r, Xr in X.items():
                mod = fab(semente=sem).fit(Xr[tr], o[tr], y[tr], sy[tr])
                for av, ev in evs.items():
                  m, sd = mod.predict(Xr[ev], o[ev], return_std=True)
                  for k, j in enumerate(ev):
                    linhas.append({"avaliacao": av, "n": n, "seq": s+1, "det": d, "modelo": nm, "repr": r,
                                   "id": int(ids[j]), "y": y[j], "sy": sy[j], "mu": m[k], "sd": sd[k]})
        pd.DataFrame(linhas).to_csv(parte + '.tmp', index=False); os.replace(parte + '.tmp', parte)
        print(n, s+1, flush=True)
import glob
pd.concat([pd.read_csv(f) for f in sorted(glob.glob(PARTS + '/*.csv'))]).to_csv(saida, index=False)
