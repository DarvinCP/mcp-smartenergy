"""Prepara o Q de referência do braço "Juiz sobre o Q" (juiz_q).

Treina o braço semente + guiado (alpha 0,01, o melhor caso da varredura) nas 10 sementes,
escolhe a semente pela VALIDAÇÃO (custo greedy do checkpoint restaurado, nunca pelo teste)
e salva as Q-tables em PROTOCOLO_SAIDA_DIR/juiz_q/qtable_<agente>.pkl.
Também grava o custo do Q puro (validação e teste) dessa semente: é a linha de base pareada.

Uso: python scripts/protocolo/juiz_q_preparar.py
"""
import json
import time

import numpy as np

import braco_semente as bs
from comum import SAIDA_DIR
from smarty_energy.agents import construir_agentes
from smarty_energy.config import CONFIG, ajustar_decay
from smarty_energy.paralelo import mapear_em_paralelo
from smarty_energy.sa_semente import aplicar_semente
from smarty_energy.training import treinar

ALPHA = 0.01
SEEDS = (11, 29, 47, 61, 83, 101, 127, 149, 173, 199)
SAIDA = SAIDA_DIR / "juiz_q"


def _treinar(seed):
    c = bs._CTX
    cfg = ajustar_decay({**CONFIG, "epsilon_inicial": bs.EPS_SEMEADO, "alpha": ALPHA}, bs.N_EP)
    np.random.seed(seed)
    agentes = construir_agentes(cfg)
    aplicar_semente(agentes, c["semente_margem"])
    hist = treinar(c["treino"], c["tarifa"], agentes, cfg, log=lambda *a, **k: None,
                   dias_selecao=c["val"], eval_greedy_cada=bs.EVAL_CADA, avaliar_ep0=True,
                   guia=c["guia"], p_guia=lambda ep: max(0.0, bs.P_GUIA_INICIAL * (1 - ep / (bs.FRACAO_GUIA * bs.N_EP))))
    custo_val, _ = bs._greedy(agentes, c["val"], c["tarifa"], cfg)
    custo_teste, _ = bs._greedy(agentes, c["teste"], c["tarifa"], cfg)
    return {"seed": seed, "best_ep": hist["best_ep"], "custo_val": custo_val, "custo_teste": custo_teste,
            "q": {n: dict(a.q_table) for n, a in agentes.items()}}


def main():
    info = bs.preparar()
    t0 = time.time()
    res = mapear_em_paralelo(_treinar, list(SEEDS))
    print(f"{len(res)} treinos em {time.time() - t0:.0f}s; SA val R${info['sa_val']:.2f} teste R${info['sa_teste']:.2f}")
    for r in sorted(res, key=lambda r: r["custo_val"]):
        print(f"  seed {r['seed']:>3}: val R${r['custo_val']:.2f}  teste R${r['custo_teste']:.2f}  best_ep {r['best_ep']}")
    esc = min(res, key=lambda r: r["custo_val"])           # escolha pela validação
    SAIDA.mkdir(parents=True, exist_ok=True)
    cfg = ajustar_decay({**CONFIG, "alpha": ALPHA}, bs.N_EP)
    ag = construir_agentes(cfg)
    for n, a in ag.items():
        a.q_table.update(esc["q"][n])
        a.save(SAIDA / f"qtable_{n}.pkl")
    meta = {"seed": esc["seed"], "alpha": ALPHA, "criterio": "menor custo greedy na validacao",
            "custo_val": esc["custo_val"], "custo_teste_q_puro": esc["custo_teste"],
            "sa_val": info["sa_val"], "sa_teste": info["sa_teste"],
            "todas": [{k: r[k] for k in ("seed", "best_ep", "custo_val", "custo_teste")} for r in res]}
    (SAIDA / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"escolhida seed {esc['seed']} (val R${esc['custo_val']:.2f}); Q puro no teste R${esc['custo_teste']:.2f}/dia "
          f"({100 * (esc['custo_teste'] / info['sa_teste'] - 1):+.1f}% vs SA). Salvo em {SAIDA}")


if __name__ == "__main__":
    main()
