"""Caso base, regras e agentes no protocolo da Tabela II.

Agentes: 5 sementes × 20 mil episódios, treino em jan–set, seleção do modelo só com
dias de treino (1 a cada 3), avaliação gulosa nos 92 dias de out–dez, SOC propagado.
O tempo de decisão mede só a escolha das ações, sem a simulação do ambiente.

Uso:  python scripts/protocolo/avaliar_controladores.py
Saída: outputs/protocolo/controladores.json
"""
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from comum import SAIDA_DIR, metricas, split_protocolo

SEEDS = [11, 29, 47, 61, 83]
N_EP = 20_000


def rodar(dias, tarifa, decidir):
    from smarty_energy.blocos import soc_inicial_do_dia
    from smarty_energy.config import CONFIG
    from smarty_energy.environment import FazendaEnergyEnv
    soc, out = CONFIG["soc_inicial_pct"], []
    for dia in dias:
        env = FazendaEnergyEnv(dia, tarifa, CONFIG)
        est = env.reset(soc_inicial=soc_inicial_do_dia(dia, soc, CONFIG["soc_inicial_pct"]))
        t = 0.0
        for _ in range(24):
            t0 = time.perf_counter()
            acoes = decidir(env, est)
            t += time.perf_counter() - t0
            est, _, done, _ = env.step(*acoes)
            if done:
                break
        out.append(metricas(env.historico, tarifa, t))
        soc = env.historico[-1]["soc"]
    return out


def dec_base():
    from smarty_energy.agents import SemAgente
    ag = SemAgente()
    return lambda env, est: ag.agir(est)


def dec_regras():
    from smarty_energy.agents import AgentesHeuristicos
    h = AgentesHeuristicos()

    def d(env, est):
        s = h.stress_financeiro(est)
        return h.armazenamento(est), h.consumo(est, s), h.gerente(est, s)
    return d


def worker(seed):
    from smarty_energy.agents import construir_agentes
    from smarty_energy.config import CONFIG, ajustar_decay
    from smarty_energy.training import treinar

    treino, teste, tarifa, selecao, _ = split_protocolo()
    np.random.seed(seed)
    cfg = ajustar_decay(CONFIG, N_EP)
    ag = construir_agentes(cfg)
    t0 = time.time()
    hist = treinar(treino, tarifa, ag, cfg, log=lambda _m: None, dias_selecao=selecao)

    def d(env, est):
        s = env.discretizar(est)
        return tuple(ag[n].agir(s, explorando=False) for n in ("armazenamento", "consumo", "gerente"))
    return seed, time.time() - t0, int(hist["best_ep"]), rodar(teste, tarifa, d)


def main():
    treino, teste, tarifa, _, sufixo = split_protocolo()
    print(f"treino={len(treino)} dias, teste={len(teste)} dias", flush=True)
    base = rodar(teste, tarifa, dec_base())
    regras = rodar(teste, tarifa, dec_regras())
    with ProcessPoolExecutor(max_workers=len(SEEDS)) as ex:
        rl = list(ex.map(worker, SEEDS))
    for seed, ts, best, _ in rl:
        print(f"seed {seed}: treino {ts:.0f}s, melhor episódio {best}", flush=True)
    SAIDA_DIR.mkdir(parents=True, exist_ok=True)
    saida = SAIDA_DIR / f"controladores{sufixo}.json"
    saida.write_text(json.dumps({
        "seeds": SEEDS, "n_ep": N_EP, "n_treino": len(treino), "n_teste": len(teste),
        "melhor_episodio": {str(s): b for s, _, b, _ in rl},
        "base": base, "regras": regras, "agentes": {str(s): d for s, _, _, d in rl},
    }), encoding="utf-8")
    print("salvo:", saida, flush=True)


if __name__ == "__main__":
    main()
