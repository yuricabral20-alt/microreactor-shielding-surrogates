"""Modelos substitutos: processo gaussiano (Matérn 5/2) e CatBoost, alvo log10(D).

Covariância do GP (decisão de 11/11/2026, em resposta ao Avaliador 2 do Workshop):

    k(x, x') = s^2 * Matern_5/2(c, c'; l_1..l_p) * K_o(o, o')
    K_o(o, o') = 1 se o = o', rho se o != o',   0 < rho < 1

c são os atributos contínuos padronizados, com uma escala por atributo (ARD),
e K_o é um núcleo categórico de correlação constante entre ordens distintas
(simetria composta), com um único parâmetro. Implementação: RBF com escala única
sobre a codificação one-hot da ordem, que dá exatamente rho = exp(-1/l_o^2).
Uma matriz de correlação livre entre as 6 ordens teria 15 parâmetros, sem
identificabilidade com 25 pontos de treino. O produto permite que a ordem module
a amplitude da correlação sem impor ordenação artificial entre os 6 níveis.

Opções mantidas para análise de sensibilidade: categ = "onehot" (one-hot dentro
da distância do Matérn, uma escala por coluna) e "nenhuma"; ard = False.

Padronização ajustada só no treino (dentro do fit). A incerteza do Monte Carlo
entra no GP como variância de ruído por ponto: sigma_log10 = RSD / ln 10.
O desvio-padrão devolvido por predict é o da função latente (sem esse ruído),
que é o que se compara com a dose recalculada nas confirmações.
Hiperparâmetros: GP por máxima verossimilhança marginal; CatBoost por validação
cruzada interna ao conjunto de treino.
"""
from __future__ import annotations

import itertools

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (RBF, ConstantKernel, Hyperparameter, Kernel,
                                              Matern)
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler


def _onehot(o):
    o = np.asarray(o, dtype=int)
    z = np.zeros((len(o), 6))
    z[np.arange(len(o)), o] = 1.0
    return z


class NasColunas(Kernel):
    """Aplica um núcleo do scikit-learn só a um bloco de colunas de X.

    Segue o mesmo padrão de delegação de hiperparâmetros de
    sklearn.gaussian_process.kernels.Exponentiation.
    """

    def __init__(self, kernel, inicio, fim):
        self.kernel = kernel
        self.inicio = inicio
        self.fim = fim

    def get_params(self, deep=True):
        params = {"kernel": self.kernel, "inicio": self.inicio, "fim": self.fim}
        if deep:
            params.update({"kernel__" + k: v for k, v in self.kernel.get_params().items()})
        return params

    @property
    def hyperparameters(self):
        return [Hyperparameter("kernel__" + h.name, h.value_type, h.bounds, h.n_elements)
                for h in self.kernel.hyperparameters]

    @property
    def theta(self):
        return self.kernel.theta

    @theta.setter
    def theta(self, theta):
        self.kernel.theta = theta

    @property
    def bounds(self):
        return self.kernel.bounds

    def _corta(self, X):
        return None if X is None else np.asarray(X)[:, self.inicio:self.fim]

    def __call__(self, X, Y=None, eval_gradient=False):
        return self.kernel(self._corta(X), self._corta(Y), eval_gradient=eval_gradient)

    def diag(self, X):
        return self.kernel.diag(self._corta(X))

    def is_stationary(self):
        return self.kernel.is_stationary()

    @property
    def requires_vector_input(self):
        return True

    def __eq__(self, b):
        return (type(self) is type(b) and self.kernel == b.kernel
                and self.inicio == b.inicio and self.fim == b.fim)

    def __repr__(self):
        return f"{self.kernel!r}[colunas {self.inicio}:{self.fim}]"


class GPDose:
    nome = "gp"

    def __init__(self, ard=True, categ="produto", semente=0, reinicios=5):
        self.ard, self.categ, self.semente, self.reinicios = ard, categ, semente, reinicios

    def _entrada(self, X, o, ajustar=False):
        if ajustar:
            self.esc = StandardScaler().fit(X)
        Z = self.esc.transform(X)
        if self.categ in ("onehot", "produto"):
            Z = np.hstack([Z, _onehot(o)])
        return Z

    def rho_ordens(self):
        """Correlação estimada entre ordens distintas (só no núcleo 'produto')."""
        if self.categ != "produto":
            return float("nan")
        l_o = self.gp.kernel_.k2.kernel.length_scale
        return float(np.exp(-1.0 / l_o ** 2))

    def fit(self, X, o, y, sy):
        Z = self._entrada(X, o, ajustar=True)
        self.ym, self.ys = float(np.mean(y)), float(np.std(y)) or 1.0
        yz = (np.asarray(y) - self.ym) / self.ys
        alpha = (np.asarray(sy) / self.ys) ** 2 + 1e-10
        p = X.shape[1]
        if self.categ == "produto":
            escala = np.ones(p) if self.ard else 1.0
            matern = NasColunas(Matern(length_scale=escala, length_scale_bounds=(1e-2, 1e5),
                                       nu=2.5), 0, p)
            # escala da ordem limitada para manter rho entre ~1e-4 e ~0,9999
            categ = NasColunas(RBF(length_scale=1.0, length_scale_bounds=(0.33, 100.0)), p, p + 6)
            nucleo = ConstantKernel(1.0, (1e-3, 1e3)) * matern * categ
        else:
            d = Z.shape[1]
            escala = np.ones(d) if self.ard else 1.0
            nucleo = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(
                length_scale=escala, length_scale_bounds=(1e-2, 1e5), nu=2.5)
        self.gp = GaussianProcessRegressor(nucleo, alpha=alpha, normalize_y=False,
                                           n_restarts_optimizer=self.reinicios,
                                           random_state=self.semente)
        self.gp.fit(Z, yz)
        return self

    def predict(self, X, o, return_std=False):
        Z = self._entrada(X, o)
        m, s = self.gp.predict(Z, return_std=True)
        m = m * self.ys + self.ym
        return (m, s * self.ys) if return_std else m


class CatBoostDose:
    nome = "catboost"
    GRADE = {"depth": (3, 4, 6), "l2_leaf_reg": (1.0, 3.0, 10.0)}

    def __init__(self, semente=0, iteracoes=500, taxa=0.05, grade=None, dobras=5, threads=-1):
        self.semente, self.iteracoes, self.taxa = semente, iteracoes, taxa
        self.grade = grade or self.GRADE
        self.dobras, self.threads = dobras, threads

    def _modelo(self, **hp):
        from catboost import CatBoostRegressor
        return CatBoostRegressor(iterations=self.iteracoes, learning_rate=self.taxa,
                                 loss_function="RMSE", random_seed=self.semente,
                                 verbose=0, thread_count=self.threads,
                                 allow_writing_files=False, **hp)

    @staticmethod
    def _quadro(X, o):
        import pandas as pd
        df = pd.DataFrame(X, columns=[f"x{i}" for i in range(X.shape[1])])
        df["ordem"] = pd.Series(np.asarray(o, dtype=int)).astype(str).values
        return df

    def fit(self, X, o, y, sy=None):
        df = self._quadro(X, o)
        y = np.asarray(y)
        cat = [df.columns.get_loc("ordem")]
        kf = KFold(n_splits=min(self.dobras, len(y)), shuffle=True, random_state=self.semente)
        melhor, erro_melhor = None, np.inf
        for valores in itertools.product(*self.grade.values()):
            hp = dict(zip(self.grade.keys(), valores))
            erros = []
            for itr, iva in kf.split(df):
                m = self._modelo(**hp).fit(df.iloc[itr], y[itr], cat_features=cat)
                erros.append(np.sqrt(np.mean((m.predict(df.iloc[iva]) - y[iva]) ** 2)))
            if np.mean(erros) < erro_melhor:
                melhor, erro_melhor = hp, float(np.mean(erros))
        self.hp = melhor
        self.cb = self._modelo(**melhor).fit(df, y, cat_features=cat)
        return self

    def predict(self, X, o, return_std=False):
        m = self.cb.predict(self._quadro(X, o))
        return (m, np.full_like(m, np.nan)) if return_std else m


def metricas(y, yp):
    y, yp = np.asarray(y), np.asarray(yp)
    e = yp - y
    ss = np.sum((y - y.mean()) ** 2)
    return {"rmse": float(np.sqrt(np.mean(e ** 2))), "mae": float(np.mean(np.abs(e))),
            "r2": float(1 - np.sum(e ** 2) / ss) if ss > 0 else float("nan")}
