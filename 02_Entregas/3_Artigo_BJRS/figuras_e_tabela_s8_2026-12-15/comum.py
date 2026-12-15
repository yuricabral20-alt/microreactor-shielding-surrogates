import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
U = "/mnt/user-data/uploads/Artigo_IA"
OUT = "/mnt/project-files/figuras"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9,
                     "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "axes.linewidth": 0.6, "savefig.dpi": 600, "lines.linewidth": 1.4})
SIG = {"c": "C", "a": "S", "p": "P"}
def ordem_cs(nome): return "-".join(SIG[x] for x in nome.split("-"))
REP = {"bruta": "Raw", "controle": "Polynomial control", "fisica": "Physics-informed"}
CR = {"bruta": "#E69F00", "controle": "#0072B2", "fisica": "#D55E00"}
MR = {"bruta": "o", "controle": "s", "fisica": "^"}
