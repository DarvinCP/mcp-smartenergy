"""Stress test das restrições HARD sob dados sintéticos extremos.

Diferente de `test_constraints.py` (31 dias reais × 3 políticas), este módulo
não depende da base de dados real — gera dias sintéticos adversariais (fundo
fixo maior que o teto mais baixo, geração muito acima da capacidade do
inversor/aerogerador, tarifa extrema) e roda muitas políticas aleatórias por
muitas sementes. O objetivo é encontrar violações que os 31 dias reais nunca
provocam por não cobrirem esses extremos.

Restrições cobertas (além das já testadas em test_constraints.py):
  R-BALANCO-MAQUINAS : soma do consumo por máquina == consumo_kw total
                        (não testado antes — é o que expõe o teto inatingível)
  R3-GERACAO          : geração efetiva <= inversor_fv_max_kw + eolico_nominal_kw
  R-EPSILON           : uma nova leva de treino (train_agents chamado de novo)
                        deve explorar de verdade, não travar no piso de ε
"""

import numpy as np
import pandas as pd
import pytest

from smarty_energy.config import CONFIG, TETOS_KW, BOMBA_HORAS_ON, ajustar_decay
from smarty_energy.environment import FazendaEnergyEnv
from smarty_energy.agents import AgenteQL, IQLSystem

EPS = 1e-6
N_SEEDS = 30  # trials por dia adversarial — "stress" = volume de tentativas


# ── Dias sintéticos adversariais ────────────────────────────────────────

def _dia(**overrides) -> pd.DataFrame:
    base = {
        "hora": range(24),
        "solar_kw": [10.0] * 24,
        "eolico_kw": [2.0] * 24,
        "pivo_kw": [5.0] * 24,
        "captacao_kw": [3.0] * 24,
        "sede_kw": [1.0] * 24,
        "secador_kw": [1.5] * 24,
        "silo_kw": [0.5] * 24,
        "data": pd.Timestamp("2025-01-01"),
    }
    base.update(overrides)
    return pd.DataFrame(base)


def _tarifa(pico: float = 1.10, fora: float = 0.70) -> np.ndarray:
    t = np.full(24, fora)
    t[18:21] = pico
    return t


DIAS_ADVERSARIAIS = {
    # Fundo fixo (sede+silo, não-cortável) maior que o teto conservador (20kW).
    "fixo_acima_do_teto": _dia(sede_kw=[18.0] * 24, silo_kw=[6.0] * 24),
    # Geração muito acima dos limites físicos do inversor/aerogerador.
    "geracao_acima_do_inversor": _dia(solar_kw=[90.0] * 24, eolico_kw=[40.0] * 24),
    # Geração zero o dia inteiro — força dependência total da rede/bateria.
    "sem_geracao": _dia(solar_kw=[0.0] * 24, eolico_kw=[0.0] * 24),
    # Todas as cargas controláveis no máximo simultaneamente.
    "cargas_altas": _dia(pivo_kw=[20.0] * 24, captacao_kw=[25.0] * 24, secador_kw=[10.0] * 24),
}

TARIFAS_ADVERSARIAIS = {
    "normal": _tarifa(),
    "pico_extremo": _tarifa(pico=5.0),
}


def _rodar_aleatorio(dia, tarifa, seed):
    rng = np.random.RandomState(seed)
    env = FazendaEnergyEnv(dia, tarifa, CONFIG)
    env.reset()
    for _ in range(24):
        env.step(
            a_arm=int(rng.randint(3)),
            a_cons=int(rng.randint(8)),
            a_ger=int(rng.randint(3)),
        )
    return env.historico


def _execucoes_adversariais():
    """(nome_dia, nome_tarifa, seed, historico) para todas as combinações."""
    out = []
    for nome_dia, dia in DIAS_ADVERSARIAIS.items():
        for nome_tar, tarifa in TARIFAS_ADVERSARIAIS.items():
            for seed in range(N_SEEDS):
                hist = _rodar_aleatorio(dia, tarifa, seed)
                out.append((nome_dia, nome_tar, seed, hist))
    return out


@pytest.fixture(scope="module")
def execucoes_adversariais():
    return _execucoes_adversariais()


# ── R-BALANCO-MAQUINAS (nova) ───────────────────────────────────────────

def test_maquinas_nunca_somam_menos_que_o_consumo(execucoes_adversariais):
    """`consumo_kw` (o valor billado/balanceado) nunca é maior que a soma bruta
    por máquina — o teto do Gerente só pode *trimmar* energia, nunca criar.

    Quando o teto trimma consumo opcional (acima do piso não-cortável, mas
    sem espaço no bitmask do agente para atribuir a um device específico), a
    soma por máquina fica "bruta" (pré-trim) e `consumo_kw` fica "líquida"
    (pós-trim) — por isso a desigualdade, não igualdade estrita.
    """
    for nome_dia, nome_tar, seed, hist in execucoes_adversariais:
        for h in hist:
            soma = (h["pivo_kw_consumido"] + h["captacao_kw_consumido"]
                     + h["sede_kw_consumido"] + h["silo_kw_consumido"]
                     + h["secador_kw_consumido"])
            assert h["consumo_kw"] <= soma + 1e-6, (
                f"{nome_dia}/{nome_tar} seed={seed} hora={h['hora']}: "
                f"consumo_kw={h['consumo_kw']:.4f} > soma_maquinas={soma:.4f}"
            )


def test_maquinas_somam_o_consumo_quando_teto_nao_trimma(execucoes_adversariais):
    """Sem trimming pelo teto (demanda desejada <= teto), a soma por máquina
    deve fechar exatamente com `consumo_kw` — aí não há ambiguidade de qual
    device absorve o corte, então a identidade tem que ser exata."""
    for nome_dia, nome_tar, seed, hist in execucoes_adversariais:
        for h in hist:
            teto = TETOS_KW[h["a_ger"]]
            soma = (h["pivo_kw_consumido"] + h["captacao_kw_consumido"]
                     + h["sede_kw_consumido"] + h["silo_kw_consumido"]
                     + h["secador_kw_consumido"])
            if soma <= teto + EPS:
                assert h["consumo_kw"] == pytest.approx(soma, abs=1e-6), (
                    f"{nome_dia}/{nome_tar} seed={seed} hora={h['hora']}: "
                    f"consumo_kw={h['consumo_kw']:.4f} != soma_maquinas={soma:.4f} "
                    f"(sem trimming esperado, teto={teto})"
                )


def test_teto_nao_produz_energia_negativa_fantasma(execucoes_adversariais):
    """Mesmo quando o teto é inatingível, consumo_kw não pode cair abaixo do
    fundo fixo (sede+silo) — isso seria consumo negativo para as cargas
    cortáveis, fisicamente impossível."""
    achou_caso_infeasivel = False
    for nome_dia, nome_tar, seed, hist in execucoes_adversariais:
        for h in hist:
            fixo = h["sede_kw_consumido"] + h["silo_kw_consumido"]
            if fixo > TETOS_KW[h["a_ger"]] + EPS:
                achou_caso_infeasivel = True
            assert h["consumo_kw"] >= fixo - 1e-6, (
                f"{nome_dia}/{nome_tar} seed={seed} hora={h['hora']}: "
                f"consumo_kw={h['consumo_kw']:.4f} < fixo_nao_cortavel={fixo:.4f}"
            )
    assert achou_caso_infeasivel, (
        "cenário adversarial não exercitou nenhum caso de teto inatingível — "
        "teste não está provando nada"
    )


# ── R3-GERACAO (inversor/aerogerador) ───────────────────────────────────

def test_geracao_respeita_limites_de_inversor_e_eolico(execucoes_adversariais):
    limite = CONFIG["inversor_fv_max_kw"] + CONFIG["eolico_nominal_kw"]
    for nome_dia, nome_tar, seed, hist in execucoes_adversariais:
        for h in hist:
            assert h["geracao_kw"] <= limite + EPS, (
                f"{nome_dia}/{nome_tar} seed={seed} hora={h['hora']}: "
                f"geracao_kw={h['geracao_kw']:.2f} > limite={limite:.2f}"
            )


# ── Restrições canônicas, sob dados adversariais ────────────────────────

def test_soc_dentro_dos_limites(execucoes_adversariais):
    for nome_dia, nome_tar, seed, hist in execucoes_adversariais:
        for h in hist:
            assert 0.0 <= h["soc"] <= 100.0

def test_pcc_respeita_limite(execucoes_adversariais):
    pcc = CONFIG["pcc_max_kw"]
    for nome_dia, nome_tar, seed, hist in execucoes_adversariais:
        for h in hist:
            assert h["importacao"] <= pcc + EPS
            assert h["exportacao"] <= pcc + EPS

def test_bomba_segue_cronograma_fixo(execucoes_adversariais):
    for nome_dia, nome_tar, seed, hist in execucoes_adversariais:
        for h in hist:
            agendada = h["hora"] in BOMBA_HORAS_ON
            ligada = h["captacao_kw_consumido"] > EPS
            assert ligada == agendada

def test_pivo_zero_ou_oito_horas_consecutivas(execucoes_adversariais):
    alvo = CONFIG["pivo_horas_alvo"]
    for nome_dia, nome_tar, seed, hist in execucoes_adversariais:
        horas_on = [h["hora"] for h in hist if h["pivo_kw_consumido"] > EPS]
        if not horas_on:
            continue
        assert len(horas_on) == alvo
        assert horas_on == list(range(horas_on[0], horas_on[0] + alvo))

def test_meta_secador_atingida(execucoes_adversariais):
    meta = CONFIG["secador_meta_kwh"]
    for nome_dia, nome_tar, seed, hist in execucoes_adversariais:
        total_sec = sum(h["secador_kw_consumido"] for h in hist)
        assert total_sec >= meta - 1e-3

def test_throughput_diario_limitado(execucoes_adversariais):
    lim = CONFIG["bat_throughput_max_kwh"]
    for nome_dia, nome_tar, seed, hist in execucoes_adversariais:
        total = sum(h["bat_carga"] + h["bat_descarga"] for h in hist)
        assert total <= lim + 1e-3


# ── R-EPSILON: retreino incremental precisa explorar de verdade ────────

def test_treino_incremental_nao_trava_epsilon_no_piso(dia_fake, tarifa_fake):
    """Chamar `IQLSystem.treinar` de novo (padrão 'treinar mais' do loop
    LLM-as-a-judge, ver docs/mcp.md) deve produzir uma leva de episódios com
    exploração de verdade — não pode herdar epsilon já no piso da leva
    anterior e ficar preso lá o treino inteiro.
    """
    dias = [dia_fake]
    n_ep = 200
    cfg = ajustar_decay(CONFIG, n_ep)

    iql = IQLSystem(cfg)
    iql.n_episodios = n_ep
    iql.treinar(dias, tarifa_fake, FazendaEnergyEnv)

    eps_apos_1a_leva = iql.agentes["armazenamento"].epsilon
    assert eps_apos_1a_leva == pytest.approx(cfg["epsilon_final"], abs=1e-3), (
        "pré-condição do teste: a 1a leva deveria terminar perto do epsilon_final"
    )

    # 2a leva ("treinar mais") — reaproveita as Q-tables, não reseta nada.
    iql.n_episodios = n_ep
    iql.treinar(dias, tarifa_fake, FazendaEnergyEnv)
    eps_series_2a_leva = [ag.epsilon for ag in [iql.agentes["armazenamento"]]]

    # Se a 2a leva também terminasse presa no piso DESDE O INÍCIO, o epsilon
    # inicial dela já seria ~epsilon_final (não epsilon_inicial). É esse
    # "início" que precisa se recuperar para haver exploração real na leva.
    hist = iql.ultimo_hist
    eps_inicio_2a_leva = hist["epsilons"][0]
    assert eps_inicio_2a_leva > cfg["epsilon_final"] * 5, (
        f"2a leva de treino começou com epsilon já no piso "
        f"({eps_inicio_2a_leva:.4f}) — 'treinar mais' não está explorando."
    )
