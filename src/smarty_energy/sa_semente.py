"""SA como semente do Q-Learning cooperativo (design: docs/designs/sa-semente-qlearning.md).

Cadeia: planos do SA nos dias de treino → `extrair_trajetorias` (reproduz cada plano no
ambiente e registra estado, ação conjunta e retorno) → `construir_semente` (Q inicial por
agente) e `construir_guia` (ação conjunta por estado) → `aplicar_semente`.

Decisões do ledger que este módulo implementa:
  R2/D4   Q(s, a) = média empírica de G por (s, a) visitado; ações não visitadas de um
          estado semeado ficam abaixo da menor média visitada; estados não visitados ficam em 0.
  R8/R16  braço sem margem: mesmo valor por ação visitada e mesma regra (não visitada
          estritamente abaixo da menor visitada); só o decremento muda (delta vs `DELTA_MIN_EMPATE`).
  R11     guia = ação conjunta (tupla) que o SA mais executou no estado; empate pela maior média de G.
  R13     tetos de aprendibilidade: de imitação e de concordância com o argmax por retorno.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .environment import FazendaEnergyEnv

# Margem das ações não visitadas, em fração de |menor média visitada|, com piso.
FRACAO_DELTA = 0.1
PISO_DELTA = 0.01
# Braço sem margem: decremento mínimo que mantém as não visitadas estritamente abaixo.
DELTA_MIN_EMPATE = 1e-6

NOMES_AGENTES = ("armazenamento", "consumo", "gerente")


def extrair_trajetorias(dias, tarifa_24h, planos, socs_iniciais, cfg) -> dict:
    """Reproduz os planos do SA no ambiente e agrega o que a semente precisa.

    `planos[i]` é a matriz 24×3 de ações do SA para `dias[i]`, e `socs_iniciais[i]` o SOC
    com que o SA começou o dia. O retorno G de cada passo é o descontado (gamma do cfg) até
    o fim do dia, com o mesmo reward cooperativo do treino.

    Devolve contagens e somas de G por (estado, ação) de cada agente, e por (estado, tupla).
    """
    gamma = cfg["gamma"]
    por_agente = [defaultdict(lambda: [0, 0.0]) for _ in NOMES_AGENTES]   # (s, a) -> [n, soma G]
    por_tupla = defaultdict(lambda: [0, 0.0])                             # (s, tupla) -> [n, soma G]
    n_passos = 0
    for dia, plano, soc0 in zip(dias, planos, socs_iniciais):
        env = FazendaEnergyEnv(dia, tarifa_24h, cfg)
        est = env.reset(soc_inicial=soc0)
        passos = []
        for h in range(24):
            s = env.discretizar(est)
            acao = tuple(int(x) for x in plano[h][:3])
            est, reward, done, _ = env.step(*acao)
            passos.append((s, acao, reward))
            if done:
                break
        g = 0.0
        for s, acao, reward in reversed(passos):       # retorno descontado, de trás para frente
            g = reward + gamma * g
            for k, a in enumerate(acao):
                registro = por_agente[k][(s, a)]
                registro[0] += 1
                registro[1] += g
            registro = por_tupla[(s, acao)]
            registro[0] += 1
            registro[1] += g
        n_passos += len(passos)
    return {"por_agente": [dict(d) for d in por_agente], "por_tupla": dict(por_tupla),
            "n_passos": n_passos, "n_dias": len(planos)}


def construir_semente(stats: dict, n_acoes: dict, *, com_margem: bool = True) -> dict:
    """Q inicial por agente: {agente: {estado: array(n_acoes)}} (R2, R8).

    Em cada estado semeado, ação visitada = média empírica de G; ação não visitada = menor
    média visitada − delta. Com margem, delta = max(FRACAO_DELTA·|menor média|, PISO_DELTA);
    sem margem, delta = DELTA_MIN_EMPATE. Estados nunca visitados não entram (ficam em 0).
    """
    q = {}
    for k, nome in enumerate(NOMES_AGENTES):
        medias = defaultdict(dict)
        for (s, a), (n, soma) in stats["por_agente"][k].items():
            medias[s][a] = soma / n
        tabela = {}
        for s, visitadas in medias.items():
            minimo = min(visitadas.values())
            delta = max(FRACAO_DELTA * abs(minimo), PISO_DELTA) if com_margem else DELTA_MIN_EMPATE
            linha = np.full(n_acoes[nome], minimo - delta)
            for a, m in visitadas.items():
                linha[a] = m
            tabela[s] = linha
        q[nome] = tabela
    return q


def construir_guia(stats: dict) -> dict:
    """{estado: (a_arm, a_cons, a_ger)}: a tupla mais executada pelo SA no estado (R11).

    Empate de contagem resolvido pela maior média de G da tupla.
    """
    melhor = {}
    for (s, tupla), (n, soma) in stats["por_tupla"].items():
        chave = (n, soma / n)
        if s not in melhor or chave > melhor[s][0]:
            melhor[s] = (chave, tupla)
    return {s: t for s, (_, t) in melhor.items()}


def aplicar_semente(agentes: dict, q: dict) -> None:
    """Copia a semente para as Q-tables dos agentes (estados ausentes seguem em 0)."""
    for nome, tabela in q.items():
        for s, linha in tabela.items():
            agentes[nome].q_table[s] = np.array(linha, dtype=float)


def aprendibilidade(stats: dict) -> dict:
    """Tetos de aprendibilidade (R13), sobre os dias de treino do SA.

    - `teto_imitacao`: Σ_s max_a n(s,a) / Σ n — a melhor acurácia que uma política determinística
      do MESMO estado teria ao imitar o SA (escolhendo a ação mais frequente), por agente e conjunta.
    - `concordancia_argmax`: fração dos passos do SA cuja ação é o argmax da tabela semeada (maior
      média de G no estado), por agente.
    """
    def teto(registros):
        por_estado = defaultdict(list)
        total = 0
        for (s, a), (n, _) in registros.items():
            por_estado[s].append(n)
            total += n
        return sum(max(v) for v in por_estado.values()) / total if total else 0.0

    def concordancia(registros):
        medias = defaultdict(dict)
        for (s, a), (n, soma) in registros.items():
            medias[s][a] = (soma / n, n)
        acertos = total = 0
        for s, d in medias.items():
            a_star = max(d, key=lambda a: d[a][0])
            acertos += d[a_star][1]
            total += sum(n for _, n in d.values())
        return acertos / total if total else 0.0

    por_tupla = {(s, t): v for (s, t), v in stats["por_tupla"].items()}
    # a tupla é a "ação" do problema conjunto: reaproveita `teto` sobre (s, tupla)
    return {
        "teto_imitacao": {nome: teto(stats["por_agente"][k]) for k, nome in enumerate(NOMES_AGENTES)}
                         | {"conjunta": teto(por_tupla)},
        "concordancia_argmax": {nome: concordancia(stats["por_agente"][k])
                                for k, nome in enumerate(NOMES_AGENTES)},
        "n_estados_semeados": len({s for (s, _) in stats["por_tupla"]}),
        "n_passos": stats["n_passos"], "n_dias": stats["n_dias"],
    }
