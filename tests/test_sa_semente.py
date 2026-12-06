"""Semente do SA, guia e tetos de aprendibilidade (R2, R8, R11, R13, R16)."""

import numpy as np
import pytest

from smarty_energy.config import CONFIG, ajustar_decay
from smarty_energy.sa_semente import (
    DELTA_MIN_EMPATE, NOMES_AGENTES, aplicar_semente, aprendibilidade,
    construir_guia, construir_semente, extrair_trajetorias,
)

N_ACOES = {"armazenamento": 4, "consumo": 8, "gerente": 3}
S1, S2 = ("s1",), ("s2",)


def _stats():
    """Estado S1: SA fez a_arm=1 (2×, G=-10 e -14) e a_arm=2 (1×, G=-30); S2: a_arm=0 (1×, G=-5)."""
    arm = {(S1, 1): [2, -24.0], (S1, 2): [1, -30.0], (S2, 0): [1, -5.0]}
    cons = {(S1, 3): [3, -54.0], (S2, 3): [1, -5.0]}
    ger = {(S1, 0): [3, -54.0], (S2, 1): [1, -5.0]}
    tuplas = {(S1, (1, 3, 0)): [2, -24.0], (S1, (2, 3, 0)): [1, -30.0], (S2, (0, 3, 1)): [1, -5.0]}
    return {"por_agente": [arm, cons, ger], "por_tupla": tuplas, "n_passos": 4, "n_dias": 1}


def test_semente_com_margem_media_empirica_e_sinal_do_vies():
    q = construir_semente(_stats(), N_ACOES, com_margem=True)["armazenamento"]
    assert q[S1][1] == pytest.approx(-12.0)          # média de -10 e -14
    assert q[S1][2] == pytest.approx(-30.0)          # visitada: média própria preservada
    minimo = -30.0
    esperado_nao_visitada = minimo - max(0.1 * abs(minimo), 0.01)
    assert q[S1][0] == pytest.approx(esperado_nao_visitada)
    assert q[S1][3] == pytest.approx(esperado_nao_visitada)
    assert q[S1][1] > q[S1][2] > q[S1][0]            # alternativas ABAIXO da ação do SA
    assert np.argmax(q[S1]) == 1
    assert S2 in q and len(q[S2]) == 4
    assert ("nunca visitado",) not in q              # estados não visitados ficam fora (zeros)


def test_braco_sem_margem_preserva_valores_e_regra_so_o_decremento_muda():
    com = construir_semente(_stats(), N_ACOES, com_margem=True)
    sem = construir_semente(_stats(), N_ACOES, com_margem=False)
    for nome in NOMES_AGENTES:
        assert com[nome].keys() == sem[nome].keys()
        for s in com[nome]:
            visitadas = ~np.isclose(com[nome][s], com[nome][s].min()) | (
                com[nome][s] == com[nome][s].max())
            # valores visitados idênticos nos dois braços; mesmo argmax
            assert np.argmax(com[nome][s]) == np.argmax(sem[nome][s])
    arm_sem = sem["armazenamento"][S1]
    assert arm_sem[1] == pytest.approx(-12.0) and arm_sem[2] == pytest.approx(-30.0)
    # não visitadas estritamente abaixo da menor visitada, por um decremento mínimo (não otimista, sem inverter o sinal)
    assert arm_sem[0] == pytest.approx(-30.0 - DELTA_MIN_EMPATE)
    assert arm_sem[0] < arm_sem[2] < arm_sem[1]
    assert arm_sem[0] > com["armazenamento"][S1][0]  # a diferença entre os braços é só o tamanho da margem


def test_guia_usa_a_tupla_mais_executada_e_desempata_por_media_de_g():
    guia = construir_guia(_stats())
    assert guia[S1] == (1, 3, 0)                     # 2 execuções contra 1
    assert guia[S2] == (0, 3, 1)
    empate = {"por_tupla": {(S1, (0, 0, 0)): [1, -10.0], (S1, (1, 1, 1)): [1, -4.0]}}
    assert construir_guia(empate)[S1] == (1, 1, 1)   # mesma contagem: maior média de G


def test_aprendibilidade_teto_de_imitacao_e_concordancia():
    ap = aprendibilidade(_stats())
    # S1 tem a_arm em {1:2x, 2:1x}; S2 {0:1x}: teto = (2 + 1) / 4
    assert ap["teto_imitacao"]["armazenamento"] == pytest.approx(3 / 4)
    assert ap["teto_imitacao"]["conjunta"] == pytest.approx(3 / 4)
    assert ap["teto_imitacao"]["consumo"] == pytest.approx(1.0)
    # argmax por média de G em S1 é a_arm=1 (-12 > -30): concorda com 2 dos 3 passos de S1 e o único de S2
    assert ap["concordancia_argmax"]["armazenamento"] == pytest.approx(3 / 4)
    assert ap["n_estados_semeados"] == 2


def test_aplicar_semente_copia_para_as_q_tables():
    from smarty_energy.agents import construir_agentes
    ag = construir_agentes(CONFIG)
    q = construir_semente(_stats(), N_ACOES)
    aplicar_semente(ag, q)
    assert np.allclose(ag["armazenamento"].q_table[S1], q["armazenamento"][S1])
    assert np.all(ag["armazenamento"].q_table[("outro",)] == 0)     # não semeado: zeros
    q["armazenamento"][S1][1] = 999.0
    assert ag["armazenamento"].q_table[S1][1] != 999.0              # cópia, não referência


def test_extrair_trajetorias_reproduz_plano_e_acumula_retorno(dias_reais, tarifa_real):
    dia = dias_reais[0]
    plano = [[1, 0, 1]] * 24
    stats = extrair_trajetorias([dia], tarifa_real, [plano], [50.0], CONFIG)
    assert stats["n_passos"] == 24 and stats["n_dias"] == 1
    assert sum(n for n, _ in stats["por_tupla"].values()) == 24
    assert all(t == (1, 0, 1) for (_, t) in stats["por_tupla"])
    # soma dos G de todos os passos = Σ_t G_t, calculado direto sobre os rewards do mesmo plano
    from smarty_energy.environment import FazendaEnergyEnv
    env = FazendaEnergyEnv(dia, tarifa_real, CONFIG)
    env.reset(soc_inicial=50.0)
    rs = [env.step(1, 0, 1)[1] for _ in range(24)]
    g, gs = 0.0, []
    for r in reversed(rs):
        g = r + CONFIG["gamma"] * g
        gs.append(g)
    assert sum(soma for _, soma in stats["por_agente"][0].values()) == pytest.approx(sum(gs))
    assert sum(soma for _, soma in stats["por_tupla"].values()) == pytest.approx(sum(gs))


# ── guia e episódio 0 no treino ────────────────────────────────────────

def _agentes(n_ep):
    from smarty_energy.agents import construir_agentes
    cfg = ajustar_decay(CONFIG, n_ep)
    return cfg, construir_agentes(cfg)


def test_guia_substitui_acao_conjunta_e_reporta_cobertura(dias_reais, tarifa_real):
    from smarty_energy.training import treinar
    cfg, ag = _agentes(10)
    class TodosOsEstados(dict):
        def __contains__(self, k):
            return True
        def __getitem__(self, k):
            return (1, 2, 0)

    np.random.seed(0)
    h = treinar(dias_reais[:2], tarifa_real, ag, cfg, log=lambda *a, **k: None,
                eval_greedy_cada=0, guia=TodosOsEstados(), p_guia=lambda ep: 1.0)
    assert h["guia_cobertura"] == [1.0] * 10
    # com p=1 e guia universal, o único par (estado, ação) que recebe aprendizado é a tupla guiada
    for nome, a in zip(("armazenamento", "consumo", "gerente"), (1, 2, 0)):
        assert all(v[a] != 0 for v in ag[nome].q_table.values())
        assert all(np.count_nonzero(v) == 1 for v in ag[nome].q_table.values())


def test_sem_guia_nao_consome_sorteio_extra(dias_reais, tarifa_real):
    from smarty_energy.training import treinar
    cfg, ag = _agentes(5)
    np.random.seed(5)
    treinar(dias_reais[:2], tarifa_real, ag, cfg, log=lambda *a, **k: None, eval_greedy_cada=0)
    sem_guia = np.random.random()
    cfg, ag = _agentes(5)
    np.random.seed(5)
    treinar(dias_reais[:2], tarifa_real, ag, cfg, log=lambda *a, **k: None, eval_greedy_cada=0,
            guia={}, p_guia=lambda ep: 0.0)                  # guia presente mas inativa
    assert np.random.random() == sem_guia


def test_avaliar_ep0_retem_a_politica_inicial(dias_reais, tarifa_real):
    from smarty_energy.training import treinar
    cfg, ag = _agentes(40)
    np.random.seed(1)
    h = treinar(dias_reais[:3], tarifa_real, ag, cfg, log=lambda *a, **k: None,
                eval_greedy_cada=20, avaliar_ep0=True)
    assert h["curva_greedy"][0][0] == 0
    assert len(h["curva_greedy"]) == 3                       # ep 0, 20, 40
    c0 = h["curva_greedy"][0][1]
    assert h["best_custo_med"] <= c0 and h["best_ep"] in (0, 20, 40)
