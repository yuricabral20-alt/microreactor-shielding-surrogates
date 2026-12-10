"""Testes da lógica de sessão de confirmar.py com relógio e OpenMC simulados."""
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import confirmar  # noqa: E402

COLS = ["id", "conjunto", "ordem", "ordem_nome", "t_c_r", "t_a_r", "t_p_r", "t_c_e", "t_a_e", "t_p_e"]


def doe(tmp_path, n=4):
    arq = tmp_path / "doe.csv"
    with open(arq, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for k in range(n):
            w.writerow([1001 + k, "confirmacao", 5, "p-a-c", 23, 46, 58, 50, 25, 60])
    return str(arq)


class Simulador:
    """OpenMC falso: cada lote custa s_por_lote segundos; RSD = rsd1 / sqrt(lotes)."""

    def __init__(self, s_por_lote=10.0, rsd1=3.0, inicio=1.9e9):
        self.t = inicio
        self.s = s_por_lote
        self.rsd1 = rsd1
        self.lotes = {}

    def relogio(self):
        return self.t

    def primeiro_bloco(self, i, linha, pasta, a):
        os.makedirs(pasta, exist_ok=True)
        self.lotes[pasta] = confirmar.LOTES_INICIAIS
        dt = confirmar.LOTES_INICIAIS * self.s
        self.t += dt
        return dt

    def continuar(self, pasta, threads, alvo):
        dt = (alvo - self.lotes[pasta]) * self.s
        self.lotes[pasta] = alvo
        self.t += dt
        return dt

    def rsd_total(self, pasta):
        n = self.lotes[pasta]
        r = self.rsd1 / n ** 0.5
        return {"det_r": r, "det_e": r}, n

    def finalizar(self, i, linha, pasta, prog, a, rsd):
        self.t += 60
        confirmar.gravar_json(os.path.join(pasta, "resultado.json"),
                              {"id": i, "tempo_s": prog["tempo_s"], "rsd": rsd})

    def ops(self):
        return {"relogio": self.relogio, "primeiro_bloco": self.primeiro_bloco,
                "continuar": self.continuar, "rsd_total": self.rsd_total,
                "limpar": lambda p: None, "finalizar": self.finalizar}


def args(tmp_path, d, extra=()):
    return ["--estagio1", "x", "--saida", str(tmp_path / "conf"), "--doe", d, "--sessao-h", "12",
            "--corte", "2099-01-01T00:00-03:00", *extra]


def tempo(tmp_path, i):
    return json.load(open(tmp_path / "conf" / f"run_{i:03d}" / "producao" / "progresso.json"))["tempo_s"]


def test_sessao_de_12h_e_retomada(tmp_path):
    d = doe(tmp_path)
    sim = Simulador()
    inicio = sim.t
    linhas = confirmar.main(args(tmp_path, d), ops=sim.ops())
    assert sim.t - inicio <= 12 * 3600          # não passa de 12 h
    est = {i: e for i, e, _ in linhas}
    assert est[1001] == "concluida" and est[1002] == "em_andamento" and est[1003] == "pendente"
    assert abs(tempo(tmp_path, 1001) - confirmar.ORCAMENTO_S) <= sim.s   # 6 h, com erro de 1 lote
    t_parcial = tempo(tmp_path, 1002)
    assert 0 < t_parcial < confirmar.ORCAMENTO_S

    sim.t += 8 * 3600                            # PC desligado entre sessões
    linhas = confirmar.main(args(tmp_path, d), ops=sim.ops())
    est = {i: e for i, e, _ in linhas}
    assert est[1002] == "concluida"
    assert abs(tempo(tmp_path, 1002) - confirmar.ORCAMENTO_S) <= sim.s   # soma as duas sessões
    prog = json.load(open(tmp_path / "conf" / "run_1002" / "producao" / "progresso.json"))
    assert len(prog["sessoes"]) == 2
    assert os.path.isfile(tmp_path / "conf" / "ultima_sessao.txt")


def test_para_cedo_quando_rsd_chega_a_2_por_cento(tmp_path):
    d = doe(tmp_path, n=1)
    sim = Simulador(rsd1=0.2)                    # 2 % com 100 lotes
    confirmar.main(args(tmp_path, d), ops=sim.ops())
    r = json.load(open(tmp_path / "conf" / "run_1001" / "producao" / "resultado.json"))
    assert max(r["rsd"].values()) <= confirmar.RSD_PARADA
    assert r["tempo_s"] < confirmar.ORCAMENTO_S


def test_data_de_corte_impede_inicio(tmp_path):
    d = doe(tmp_path, n=2)
    sim = Simulador()
    linhas = confirmar.main(args(tmp_path, d)[:-2] + ["--corte", "2020-01-01T00:00-03:00"], ops=sim.ops())
    assert all(e == "pendente" for _, e, _ in linhas)


def test_corte_nao_interrompe_a_que_ja_comecou(tmp_path):
    d = doe(tmp_path, n=2)
    sim = Simulador()
    confirmar.main(args(tmp_path, d, ["--sessao-h", "3"]), ops=sim.ops())   # 1001 fica pela metade
    linhas = confirmar.main(args(tmp_path, d)[:-2] + ["--corte", "2020-01-01T00:00-03:00"], ops=sim.ops())
    est = {i: e for i, e, _ in linhas}
    assert est[1001] == "concluida" and est[1002] == "pendente"


def test_blocos_de_no_maximo_30_min(tmp_path):
    d = doe(tmp_path, n=1)
    sim = Simulador()
    passos = []
    orig = sim.continuar

    def espia(pasta, threads, alvo):
        dt = orig(pasta, threads, alvo)
        passos.append(dt)
        return dt

    o = sim.ops()
    o["continuar"] = espia
    confirmar.main(args(tmp_path, d), ops=o)
    assert max(passos) <= confirmar.BLOCO_MAX_S


def test_modo_teste_recusa_pasta_oficial(tmp_path):
    import pytest
    d = doe(tmp_path, n=1)
    a = ["--estagio1", "x", "--saida", str(tmp_path / "confirmacao"), "--doe", d, "--teste"]
    with pytest.raises(SystemExit):
        confirmar.main(a, ops=Simulador().ops())


def test_modo_teste_e_depois_modo_real(tmp_path):
    d = doe(tmp_path, n=2)
    sim = Simulador(s_por_lote=1.0)
    a = ["--estagio1", "x", "--saida", str(tmp_path / "conf_teste"), "--doe", d,
         "--sessao-h", "0.15", "--corte", "2099-01-01T00:00-03:00", "--teste"]
    linhas = confirmar.main(a, ops=sim.ops())
    est = {i: e for i, e, _ in linhas}
    assert est[1001] == "concluida" and est[1002] == "em_andamento"
    assert abs(json.load(open(tmp_path / "conf_teste" / "run_1001" / "producao" / "progresso.json"))["tempo_s"] - 240) <= 1
    confirmar.main(args(tmp_path, d), ops=Simulador().ops())       # volta ao orçamento real
    assert confirmar.ORCAMENTO_S == 21600.0
