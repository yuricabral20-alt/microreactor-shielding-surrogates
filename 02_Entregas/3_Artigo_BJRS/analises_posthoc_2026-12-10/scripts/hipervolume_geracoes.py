"""Item 27 (post hoc): hipervolume por geração das 6 frentes do NSGA-II (3 representações x k = 1,645 e 0).
Reproduz cmd_otimizar de aprender.py (GP congelado nas 183 de desenvolvimento, pop 100, 200 gerações,
semente 1) sem alterar o código congelado. Um callback guarda, a cada geração, o hipervolume do conjunto
não dominado factível (restrições previstas <= 0), com o ponto de referência congelado (1,1 x máximo das
frentes factíveis de 150 e 200 gerações com k = 1,645). Confere o hipervolume final contra o congelado.
Uso: python hipervolume_geracoes.py <saida.csv>   (salva por partes em <saida>.partes/)"""
import os, sys, warnings
import numpy as np, pandas as pd
COD = os.path.expanduser("~/an/cod"); sys.path.insert(0, COD)
warnings.filterwarnings("ignore")
from rev00 import atributos, experimento, otimizacao, config
from rev00.modelos import GPDose
from pymoo.indicators.hv import HV
from pymoo.core.callback import Callback
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.mixed import MixedVariableDuplicateElimination, MixedVariableMating, MixedVariableSampling
from pymoo.optimize import minimize

saida = sys.argv[1]; partes = saida + ".partes"; os.makedirs(partes, exist_ok=True)
A = f"{COD}/analise_artigo"
RES = os.path.expanduser("~/an/openmc/trabalho/rev00/campanha/hstar10_refinado_poster_2026-11-15.csv")
fact = lambda f: f[(f.g_det_r <= 0) & (f.g_det_e <= 0)]
todas = pd.concat([fact(pd.read_csv(f"{A}/{p}/frente_{r}.csv")) for p in ("otim_k1645_g150", "otim_k1645_g200")
                   for r in ("fisica", "controle", "bruta")])
ref = 1.1 * todas[["massa_t", "volume_m3"]].max().to_numpy(); hv = HV(ref_point=ref)
print("ref", np.round(ref, 1), flush=True)

base = experimento.carregar_base(f"{COD}/doe/doe_rev00.csv", RES, "Hstar")
coef = atributos.carregar_coeficientes(atributos.ARQ_COEFICIENTES)
dev = base[base["conjunto"] == "desenv"]
t = dev[["t_c_r", "t_a_r", "t_p_r", "t_c_e", "t_a_e", "t_p_e"]].to_numpy(); o = dev["ordem"].to_numpy()

class Reg(Callback):
    def __init__(self): super().__init__(); self.hv = []
    def notify(self, alg):
        F, G = alg.opt.get("F"), alg.opt.get("G")
        ok = np.all(G <= 0, axis=1) if G is not None and len(G) else np.zeros(len(F), bool)
        self.hv.append(float(hv(F[ok])) if ok.any() else 0.0)

for r in ("fisica", "controle", "bruta"):
    X = atributos.representacao(t, o, r, coef if r == "fisica" else None)
    mods = None
    for k in (config.K_SIGMA_RESTRICAO, 0.0):
        arq = f"{partes}/{r}_k{k}.csv"
        if os.path.exists(arq): continue
        if mods is None:
            mods = {d: GPDose(ard=True, categ="produto").fit(X, o, dev[f"y_{d}"].to_numpy(), dev[f"sy_{d}"].to_numpy())
                    for d in ("det_r", "det_e")}
        prob = otimizacao._problema(mods, r, coef, k)
        alg = NSGA2(pop_size=100, sampling=MixedVariableSampling(),
                    mating=MixedVariableMating(eliminate_duplicates=MixedVariableDuplicateElimination()),
                    eliminate_duplicates=MixedVariableDuplicateElimination())
        cb = Reg(); minimize(prob, alg, ("n_gen", 200), seed=1, verbose=False, callback=cb)
        d = pd.DataFrame({"repr": r, "k": k, "geracao": np.arange(1, len(cb.hv) + 1), "hv": cb.hv})
        d.to_csv(arq, index=False); print(r, k, "hv150", round(cb.hv[149], 1), "hv200", round(cb.hv[-1], 1), flush=True)

D = pd.concat([pd.read_csv(f"{partes}/{f}") for f in sorted(os.listdir(partes))]); D.to_csv(saida, index=False)
conv = pd.read_csv(f"{A}/convergencia_hipervolume.csv").set_index("repr")
for r in ("fisica", "controle", "bruta"):
    x = D[(D.repr == r) & (D.k > 0)].set_index("geracao").hv
    print(f"conferência {r}: hv150 {x[150]:.1f} (congelado {conv.loc[r, 'hv_150']:.1f}), hv200 {x[200]:.1f} (congelado {conv.loc[r, 'hv_200']:.1f})")
