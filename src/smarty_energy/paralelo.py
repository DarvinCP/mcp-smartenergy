"""Paralelismo por processo para treino (braço × semente) e para o SA por bloco.

Design: docs/designs/sa-semente-qlearning.md (R15). Medição em 2026-12-05: o treino
tabular custa ~1,8 ms/episódio e o SA ~14 s/dia, então o ganho está em rodar
processos em paralelo, não em GPU: as tarefas são independentes e o resultado de
cada uma só depende da sua semente, de modo que o paralelo reproduz o serial.

- `mapear_em_paralelo(fn, tarefas, workers)` — pool de processos; `workers=1` roda
  em série no mesmo processo. A ordem do resultado é a das tarefas.
- `dividir_em_blocos_de_dias(dias)` — quebra a lista de dias nos blocos marcados por
  `inicio_bloco`.
- `otimizar_blocos_em_paralelo(...)` — SA por bloco; devolve a mesma lista que
  `simulated_annealing.otimizar_dias` sobre todos os dias (mesma semente por índice
  global do dia, SOC reiniciado em cada bloco).
- `treinar_sementes_em_paralelo(...)` — um treino por semente.
"""
from __future__ import annotations

import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .blocos import e_inicio_de_bloco


def workers_padrao(n_tarefas: int) -> int:
    """Núcleos disponíveis, limitado ao número de tarefas (mínimo 1)."""
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:                       # plataformas sem sched_getaffinity
        n = os.cpu_count() or 1
    return max(1, min(n, n_tarefas))


def _contexto():
    # 'fork' herda o estado do processo (configs ajustadas pelo chamador) e evita
    # reimportar o pacote em cada worker; cai para 'spawn' onde 'fork' não existe.
    return mp.get_context("fork" if "fork" in mp.get_all_start_methods() else "spawn")


def mapear_em_paralelo(fn, tarefas, workers: int | None = None) -> list:
    """`[fn(t) for t in tarefas]` em processos. `fn` precisa ser função de módulo."""
    tarefas = list(tarefas)
    if not tarefas:
        return []
    n = workers_padrao(len(tarefas)) if workers is None else max(1, int(workers))
    n = min(n, len(tarefas))
    if n == 1:
        return [fn(t) for t in tarefas]
    with ProcessPoolExecutor(max_workers=n, mp_context=_contexto()) as ex:
        return list(ex.map(fn, tarefas))


# ── SA por bloco ───────────────────────────────────────────────────────

def dividir_em_blocos_de_dias(dias) -> list[tuple[int, list]]:
    """[(índice do 1º dia do bloco na lista, dias do bloco)], na ordem."""
    blocos: list[tuple[int, list]] = []
    for i, dia in enumerate(dias):
        if not blocos or e_inicio_de_bloco(dia):
            blocos.append((i, []))
        blocos[-1][1].append(dia)
    return blocos


def _sa_bloco(args):
    from . import simulated_annealing as sa
    indice_inicial, dias_bloco, tarifa, cfg = args
    return sa.otimizar_dias(dias_bloco, tarifa, cfg, propagar_soc=True,
                            primeiro_indice=indice_inicial, verbose=False)


def otimizar_blocos_em_paralelo(dias, tarifa_24h, cfg, *, workers: int | None = None,
                                primeiro_indice: int = 0,
                                semente_por_data: bool = False) -> list[dict]:
    """SA em cada bloco de `dias`, em paralelo; mesmo resultado de `otimizar_dias`.

    Cada bloco começa em `soc_inicial_pct` (coluna `inicio_bloco`) e a semente do dia
    é a do índice global, igual à corrida serial. Sem a coluna, é um único bloco.

    Com `semente_por_data=True` (R16 item 6) o índice da semente é o dia do ano da
    data do dia (0 = 1º de janeiro), estável entre corridas e entre etapas
    (treino/validação/teste); `primeiro_indice` é ignorado.
    """
    blocos = dividir_em_blocos_de_dias(dias)
    if semente_por_data:
        import pandas as pd
        inicios = [pd.Timestamp(b[0]["data"].iloc[0]).dayofyear - 1 for _, b in blocos]
    else:
        inicios = [primeiro_indice + i0 for i0, _ in blocos]
    tarefas = [(ini, b, tarifa_24h, cfg) for ini, (_, b) in zip(inicios, blocos)]
    por_bloco = mapear_em_paralelo(_sa_bloco, tarefas, workers)
    return [r for res in por_bloco for r in res]


# ── Treino por semente ─────────────────────────────────────────────────

def _treinar_semente(args):
    from .agents import construir_agentes
    from .training import treinar
    seed, dias, tarifa, cfg, dias_selecao, eval_greedy_cada = args
    np.random.seed(seed)                         # RNG global: cada processo é independente
    agentes = construir_agentes(cfg)
    hist = treinar(dias, tarifa, agentes, cfg, log=lambda *a, **k: None,
                   dias_selecao=dias_selecao, eval_greedy_cada=eval_greedy_cada)
    return {"seed": seed, "hist": hist,
            "q_tables": {n: {k: v.copy() for k, v in a.q_table.items()}
                         for n, a in agentes.items()}}


def treinar_sementes_em_paralelo(dias, tarifa_24h, cfg, seeds, *, dias_selecao=None,
                                 eval_greedy_cada=None, workers: int | None = None) -> list[dict]:
    """Um treino por semente; devolve [{'seed', 'hist', 'q_tables'}] na ordem de `seeds`."""
    tarefas = [(s, dias, tarifa_24h, cfg, dias_selecao, eval_greedy_cada) for s in seeds]
    return mapear_em_paralelo(_treinar_semente, tarefas, workers)
