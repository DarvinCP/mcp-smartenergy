"""Blocos de dias consecutivos e reinício do SOC da bateria por bloco.

Design: docs/designs/sa-semente-qlearning.md (R1, R4, R5, R16 item 1).

Dois contratos:

1. `soc_inicial_do_dia` — regra única de continuidade do SOC, chamada por todos
   os laços (treino, avaliação, SA, scripts do protocolo). Um dia com a coluna
   `inicio_bloco = True` recomeça no SOC padrão; qualquer outro herda o SOC do
   dia anterior. Dados sem a coluna `inicio_bloco` (caminho antigo) mantêm a
   propagação direta, byte a byte.

2. `dividir_em_blocos` — divide o ano em treino / validação / teste por blocos de
   até 3 dias consecutivos, com a mesma proporção em todos os meses.
"""
from __future__ import annotations

import random

import pandas as pd

COLUNA_INICIO_BLOCO = "inicio_bloco"
TAMANHO_BLOCO = 3


def e_inicio_de_bloco(dia: pd.DataFrame) -> bool:
    """True se o dia está marcado como primeiro dia de um bloco."""
    if COLUNA_INICIO_BLOCO not in dia.columns:
        return False
    return bool(dia[COLUNA_INICIO_BLOCO].iloc[0])


def soc_inicial_do_dia(dia: pd.DataFrame, soc_anterior, soc_padrao):
    """SOC com que `dia` começa: `soc_padrao` no início de bloco, senão `soc_anterior`.

    `soc_anterior` pode ser None (propagação desligada, ou 1º dia): nesse caso o
    valor é devolvido como está, exceto no início de bloco, que vira `soc_padrao`.
    """
    if e_inicio_de_bloco(dia):
        return soc_padrao
    return soc_anterior


def _cotas_por_mes(tamanhos: list[int], total: int) -> list[int]:
    """Reparte `total` dias entre os meses, proporcional ao tamanho (maiores restos)."""
    soma = sum(tamanhos)
    exatos = [total * n / soma for n in tamanhos]
    base = [int(x) for x in exatos]
    faltam = total - sum(base)
    ordem = sorted(range(len(tamanhos)), key=lambda i: (exatos[i] - base[i], -i),
                   reverse=True)
    for i in ordem[:faltam]:
        base[i] += 1
    return base


def _quebrar(n: int, maximo: int = TAMANHO_BLOCO) -> list[int]:
    """Quebra `n` dias em blocos de até `maximo`, o mais iguais possível."""
    if n <= 0:
        return []
    k = -(-n // maximo)                       # ceil
    base, resto = divmod(n, k)
    return [base + 1] * resto + [base] * (k - resto)


def dividir_em_blocos(datas, n_teste: int, n_val: int, seed: int):
    """(rótulos, inicios) por data: rótulo 'treino' | 'val' | 'teste' e início de bloco.

    Regra (R16 item 1): em cada mês, as cotas de teste e validação são
    proporcionais ao tamanho do mês (maiores restos, somando exatamente `n_teste`
    e `n_val`); o resto é treino. Cada cota vira blocos de 1 a 3 dias, os mais
    iguais possível (ex.: 8 dias = 3+3+2). Os blocos de um mês são embaralhados com
    `seed` e ocupam o mês inteiro em dias consecutivos, de modo que nenhum bloco
    cruza a fronteira do mês. Devolve duas listas na ordem de `datas`: o rótulo de
    cada dia e se ele abre um bloco.
    """
    datas = pd.to_datetime(pd.Series(list(datas))).reset_index(drop=True)
    meses = sorted(set(zip(datas.dt.year, datas.dt.month)))
    tam = [int(((datas.dt.year == a) & (datas.dt.month == m)).sum()) for a, m in meses]
    if not datas.is_monotonic_increasing:
        raise ValueError("as datas precisam estar em ordem cronológica")
    cota_teste = _cotas_por_mes(tam, n_teste)
    cota_val = _cotas_por_mes(tam, n_val)

    rng = random.Random(seed)
    rotulos: list[str] = []
    inicios: list[bool] = []
    for (a, m), n, ct, cv in zip(meses, tam, cota_teste, cota_val):
        blocos = ([("teste", b) for b in _quebrar(ct)]
                  + [("val", b) for b in _quebrar(cv)]
                  + [("treino", b) for b in _quebrar(n - ct - cv)])
        rng.shuffle(blocos)
        assert sum(b for _, b in blocos) == n
        for rot, b in blocos:
            rotulos += [rot] * b
            inicios += [True] + [False] * (b - 1)
    return rotulos, inicios


def marcar_blocos(dias: list[pd.DataFrame], rotulos: list[str], inicios: list[bool]):
    """Copia cada dia com a coluna `inicio_bloco` e devolve (treino, val, teste)."""
    saida: dict[str, list[pd.DataFrame]] = {"treino": [], "val": [], "teste": []}
    for dia, rot, ini in zip(dias, rotulos, inicios):
        d = dia.copy()
        d[COLUNA_INICIO_BLOCO] = bool(ini)
        saida[rot].append(d)
    return saida["treino"], saida["val"], saida["teste"]


def dividir_dias(dias: list[pd.DataFrame], n_teste: int = 92, n_val: int = 30,
                 seed: int = 20251205):
    """Divide `dias` (DataFrames diários em ordem) em (treino, val, teste) por blocos."""
    datas = [pd.Timestamp(d["data"].iloc[0]) for d in dias]
    rotulos, inicios = dividir_em_blocos(datas, n_teste, n_val, seed)
    return marcar_blocos(dias, rotulos, inicios)


def manifesto(treino, val, teste) -> dict:
    """Datas por etapa e por bloco, para congelar o split em arquivo."""
    def blocos(dias):
        out, atual = [], []
        for d in dias:
            data = str(pd.Timestamp(d["data"].iloc[0]).date())
            if e_inicio_de_bloco(d) and atual:
                out.append(atual)
                atual = []
            atual.append(data)
        if atual:
            out.append(atual)
        return out
    return {"treino": blocos(treino), "val": blocos(val), "teste": blocos(teste),
            "n": {"treino": len(treino), "val": len(val), "teste": len(teste)}}
