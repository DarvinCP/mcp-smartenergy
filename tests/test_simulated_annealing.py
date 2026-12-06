"""Testes do recozimento simulado (referência offline da Tabela II)."""
import random

import pytest

from smarty_energy import simulated_annealing as sa
from smarty_energy.config import CONFIG, N_ACOES_ARMAZENAMENTO
from smarty_energy.evaluation import rodar_heuristico


@pytest.fixture
def sa_curto(monkeypatch):
    """Orçamento pequeno para o teste rodar em poucos segundos."""
    monkeypatch.setitem(sa.SA, "N_NIVEIS", 30)
    monkeypatch.setitem(sa.SA, "L_CADEIA", 20)
    monkeypatch.setitem(sa.SA, "N_AMOSTRAS_T0", 30)
    monkeypatch.setitem(sa.SA, "N_REINICIOS", 1)


def test_dominio_bateria_segue_ambiente():
    assert sa.valores_por_dimensao()[0] == tuple(range(N_ACOES_ARMAZENAMENTO))


def test_exportacao_nao_premiada():
    assert sa.PESOS_ENERGIA["w_exportacao"] == 0.0


def test_adaptador_equivalente(dias_reais, tarifa_real):
    sa.verificar_adaptador(dias_reais[0], tarifa_real, CONFIG, random.Random(0))


def test_sa_nao_piora_o_plano_inicial(dias_reais, tarifa_real, sa_curto):
    """Partindo do plano das regras, a energia do SA nunca fica acima dele."""
    dia = dias_reais[0]
    ctx = sa.contexto_dia(dia)
    ctx["soc_inicial"] = 40.0
    plano_regras = sa.plano_do_historico(rodar_heuristico(dia, tarifa_real, 40.0))
    e_regras = sa.energia_do_plano(dia, tarifa_real, plano_regras, CONFIG, ctx)
    res = sa.otimizar_dias([dia], tarifa_real, CONFIG, soc_inicial=40.0, verbose=False)[0]
    assert res["energia"] <= e_regras + 1e-9
    assert res["historico"][0]["soc"] is not None
    assert res["soc_inicial"] == 40.0


def test_soc_propagado_entre_dias(dias_reais, tarifa_real, sa_curto):
    r = sa.otimizar_dias(dias_reais[:2], tarifa_real, CONFIG, verbose=False)
    assert r[1]["soc_inicial"] == pytest.approx(r[0]["historico"][-1]["soc"])
