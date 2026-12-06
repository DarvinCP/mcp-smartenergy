"""Paralelismo por processo (R15): o resultado paralelo reproduz o serial."""

import numpy as np
import pytest

from smarty_energy import simulated_annealing as sa
from smarty_energy.blocos import COLUNA_INICIO_BLOCO
from smarty_energy.config import CONFIG, ajustar_decay
from smarty_energy.paralelo import (
    dividir_em_blocos_de_dias, mapear_em_paralelo, otimizar_blocos_em_paralelo,
    treinar_sementes_em_paralelo, workers_padrao,
)


def _quadrado(x):
    return x * x


def _marcar(dias, inicios):
    out = []
    for d, ini in zip(dias, inicios):
        d = d.copy()
        d[COLUNA_INICIO_BLOCO] = ini
        out.append(d)
    return out


def test_mapear_preserva_a_ordem_e_workers_1_e_serial():
    assert mapear_em_paralelo(_quadrado, range(8), workers=1) == [x * x for x in range(8)]
    assert mapear_em_paralelo(_quadrado, range(8), workers=3) == [x * x for x in range(8)]
    assert mapear_em_paralelo(_quadrado, [], workers=3) == []
    assert workers_padrao(1) == 1 and workers_padrao(10_000) >= 1


def test_dividir_em_blocos_de_dias(dias_reais):
    dias = _marcar(dias_reais[:5], [True, False, False, True, False])
    blocos = dividir_em_blocos_de_dias(dias)
    assert [(i, len(b)) for i, b in blocos] == [(0, 3), (3, 2)]
    assert [(i, len(b)) for i, b in dividir_em_blocos_de_dias(dias_reais[:5])] == [(0, 5)]


def test_treino_por_semente_paralelo_igual_ao_serial(dias_reais, tarifa_real):
    cfg = ajustar_decay(CONFIG, 60)
    args = dict(dias_selecao=dias_reais[::3], eval_greedy_cada=20)
    serial = treinar_sementes_em_paralelo(dias_reais, tarifa_real, cfg, [3, 5], workers=1, **args)
    paralelo = treinar_sementes_em_paralelo(dias_reais, tarifa_real, cfg, [3, 5], workers=2, **args)
    assert [r["seed"] for r in paralelo] == [3, 5]
    for a, b in zip(serial, paralelo):
        assert a["hist"]["best_ep"] == b["hist"]["best_ep"]
        assert np.allclose(a["hist"]["rewards"], b["hist"]["rewards"], rtol=0, atol=0)
        for ag in a["q_tables"]:
            assert a["q_tables"][ag].keys() == b["q_tables"][ag].keys()
            assert all(np.array_equal(a["q_tables"][ag][k], b["q_tables"][ag][k])
                       for k in a["q_tables"][ag])
    # sementes diferentes dão treinos diferentes (a semente está operando)
    assert paralelo[0]["hist"]["rewards"] != paralelo[1]["hist"]["rewards"]


def test_sa_por_bloco_paralelo_igual_ao_serial(dias_reais, tarifa_real, monkeypatch):
    # SA minúsculo: o teste confere a mecânica (blocos, sementes, SOC), não a qualidade.
    monkeypatch.setitem(sa.SA, "N_NIVEIS", 3)
    monkeypatch.setitem(sa.SA, "L_CADEIA", 5)
    monkeypatch.setitem(sa.SA, "N_REINICIOS", 1)
    dias = _marcar(dias_reais[:4], [True, False, True, False])
    serial = sa.otimizar_dias(dias, tarifa_real, CONFIG, propagar_soc=True, verbose=False)
    paralelo = otimizar_blocos_em_paralelo(dias, tarifa_real, CONFIG, workers=2)
    assert len(paralelo) == len(serial) == 4
    for a, b in zip(serial, paralelo):
        assert a["soc_inicial"] == b["soc_inicial"]
        assert a["energia"] == b["energia"]
        assert a["historico"][-1]["soc"] == b["historico"][-1]["soc"]
    assert paralelo[2]["soc_inicial"] == CONFIG["soc_inicial_pct"]    # reinício no 2º bloco
