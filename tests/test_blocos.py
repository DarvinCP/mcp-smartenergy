"""Blocos de dias e reinício do SOC por bloco (PR 1 do design SA-semente: R1, R4, R5)."""

import numpy as np
import pandas as pd
import pytest

from smarty_energy.blocos import (
    COLUNA_INICIO_BLOCO, dividir_dias, dividir_em_blocos, e_inicio_de_bloco,
    manifesto, soc_inicial_do_dia,
)
from smarty_energy.config import CONFIG
from smarty_energy.evaluation import _rodar_mes

ANO = pd.date_range("2025-01-01", "2025-12-31")


def _dia(data, inicio=None):
    d = pd.DataFrame({"data": [pd.Timestamp(data)] * 24, "hora": range(24)})
    if inicio is not None:
        d[COLUNA_INICIO_BLOCO] = inicio
    return d


# ── helper ─────────────────────────────────────────────────────────────

def test_helper_sem_coluna_propaga_como_antes():
    assert soc_inicial_do_dia(_dia("2025-01-01"), 63.0, 50.0) == 63.0
    assert soc_inicial_do_dia(_dia("2025-01-01"), None, 50.0) is None


def test_helper_reinicia_no_inicio_de_bloco():
    assert soc_inicial_do_dia(_dia("2025-01-01", True), 63.0, 50.0) == 50.0
    assert soc_inicial_do_dia(_dia("2025-01-01", True), None, 50.0) == 50.0
    assert soc_inicial_do_dia(_dia("2025-01-02", False), 63.0, 50.0) == 63.0
    assert e_inicio_de_bloco(_dia("2025-01-01", True))
    assert not e_inicio_de_bloco(_dia("2025-01-01"))


# ── split ──────────────────────────────────────────────────────────────

def test_split_tem_243_30_92_e_etapas_disjuntas():
    rotulos, inicios = dividir_em_blocos(ANO, 92, 30, seed=1)
    assert {r: rotulos.count(r) for r in ("treino", "val", "teste")} == {
        "treino": 243, "val": 30, "teste": 92}
    assert len(inicios) == len(ANO) and inicios[0]


def test_blocos_tem_ate_3_dias_consecutivos_sem_cruzar_meses():
    rotulos, inicios = dividir_em_blocos(ANO, 92, 30, seed=1)
    tamanho, mes_do_bloco, rot_do_bloco = 0, None, None
    blocos = []
    for data, rot, ini in zip(ANO, rotulos, inicios):
        if ini:
            blocos.append([rot, data.month, 0])
        b = blocos[-1]
        assert b[0] == rot and b[1] == data.month        # mesmo rótulo e mesmo mês
        b[2] += 1
    assert all(1 <= b[2] <= 3 for b in blocos)
    assert sum(b[2] for b in blocos) == len(ANO)


def test_split_estratificado_por_mes():
    rotulos, _ = dividir_em_blocos(ANO, 92, 30, seed=1)
    for m in range(1, 13):
        idx = [i for i, d in enumerate(ANO) if d.month == m]
        n = len(idx)
        for rot, total in (("teste", 92), ("val", 30)):
            q = sum(rotulos[i] == rot for i in idx)
            assert abs(q - total * n / 365) < 1.0, (m, rot, q)


def test_split_e_deterministico_na_semente_e_muda_com_ela():
    a = dividir_em_blocos(ANO, 92, 30, seed=7)
    assert a == dividir_em_blocos(ANO, 92, 30, seed=7)
    assert a != dividir_em_blocos(ANO, 92, 30, seed=8)


def test_split_exige_datas_em_ordem():
    with pytest.raises(ValueError):
        dividir_em_blocos(ANO[::-1], 92, 30, seed=1)


def test_dividir_dias_marca_coluna_e_nao_altera_a_entrada():
    dias = [_dia(d) for d in ANO]
    treino, val, teste = dividir_dias(dias, 92, 30, seed=3)
    assert (len(treino), len(val), len(teste)) == (243, 30, 92)
    assert all(COLUNA_INICIO_BLOCO in d.columns for d in treino + val + teste)
    assert all(COLUNA_INICIO_BLOCO not in d.columns for d in dias)
    m = manifesto(treino, val, teste)
    assert m["n"] == {"treino": 243, "val": 30, "teste": 92}
    assert sum(len(b) for b in m["teste"]) == 92
    assert all(len(b) <= 3 for etapa in ("treino", "val", "teste") for b in m[etapa])


# ── reinício do SOC nos laços ──────────────────────────────────────────

def test_rodar_mes_reinicia_no_inicio_de_bloco_e_propaga_dentro():
    dias = [_dia("2025-01-01", True), _dia("2025-01-02", False), _dia("2025-01-03", True)]
    recebidos = []

    def rodar_dia(dia, soc):
        recebidos.append(soc)
        return [{"soc": 80.0}]

    _rodar_mes(dias, rodar_dia, propagar_soc=True)
    assert recebidos == [CONFIG["soc_inicial_pct"], 80.0, CONFIG["soc_inicial_pct"]]


def test_rodar_mes_sem_coluna_propaga_sempre():
    dias = [_dia("2025-01-01"), _dia("2025-01-02")]
    recebidos = []
    _rodar_mes(dias, lambda d, s: recebidos.append(s) or [{"soc": 80.0}], True)
    assert recebidos == [CONFIG["soc_inicial_pct"], 80.0]


def _socs_iniciais(rodar, dias, tarifa):
    from smarty_energy.environment import FazendaEnergyEnv
    vistos = []
    reset_orig = FazendaEnergyEnv.reset

    def espia(self, soc_inicial=None):
        vistos.append(soc_inicial)
        return reset_orig(self, soc_inicial=soc_inicial)

    FazendaEnergyEnv.reset = espia
    try:
        rodar(dias, tarifa)
    finally:
        FazendaEnergyEnv.reset = reset_orig
    # o ambiente também chama reset() sem SOC internamente; só interessam os explícitos
    return [v for v in vistos if v is not None]


def _marcar(dias, inicios):
    out = []
    for d, ini in zip(dias, inicios):
        d = d.copy()
        d[COLUNA_INICIO_BLOCO] = ini
        out.append(d)
    return out


def test_avaliar_politica_reinicia_soc_por_bloco(dias_reais, tarifa_real):
    from smarty_energy.agents import avaliar_politica
    dias = _marcar(dias_reais[:4], [True, False, False, True])

    def rodar(ds, t):
        avaliar_politica(lambda env, est: (0, 0, 1), ds, t, n_dias=len(ds))

    vistos = _socs_iniciais(rodar, dias, tarifa_real)
    p = CONFIG["soc_inicial_pct"]
    assert vistos[0] == p and vistos[3] == p
    assert vistos[1] != p or vistos[2] != p        # dentro do bloco o SOC é propagado


def test_treinar_reinicia_soc_por_bloco(dias_reais, tarifa_real):
    from smarty_energy.agents import construir_agentes
    from smarty_energy.config import ajustar_decay
    from smarty_energy.training import treinar
    dias = _marcar(dias_reais[:3], [True, False, True])
    cfg = ajustar_decay(CONFIG, 6)
    agentes = construir_agentes(cfg)

    def rodar(ds, t):
        np.random.seed(0)
        treinar(ds, t, agentes, cfg, log=lambda *a, **k: None, eval_greedy_cada=0)

    vistos = _socs_iniciais(rodar, dias, tarifa_real)
    p = CONFIG["soc_inicial_pct"]
    assert len(vistos) == 6
    assert vistos[0] == p and vistos[2] == p and vistos[3] == p and vistos[5] == p
    assert vistos[1] != p                            # propagado dentro do bloco


def test_sa_otimizar_dias_reinicia_soc_por_bloco(monkeypatch):
    from smarty_energy import simulated_annealing as sa
    recebidos = []

    def recozer_falso(dia, tarifa, cfg, rng, id_dia=0, soc_inicial=None):
        recebidos.append(soc_inicial)
        return {"energia": 0.0, "historico": [{"soc": 70.0}], "componentes": {},
                "diagnostico": {}, "plano": None}

    monkeypatch.setattr(sa, "recozer", recozer_falso)
    dias = [_dia("2025-01-01", True), _dia("2025-01-02", False), _dia("2025-01-03", True)]
    sa.otimizar_dias(dias, np.zeros(24), CONFIG, propagar_soc=True, verbose=False)
    por_dia = recebidos[::max(1, sa.SA["N_REINICIOS"])]      # 1 chamada por reinício
    assert por_dia == [CONFIG["soc_inicial_pct"], 70.0, CONFIG["soc_inicial_pct"]]
