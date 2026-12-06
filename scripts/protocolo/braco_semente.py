"""Experimento SA como semente do Q-Learning (afirmação C do artigo).

Braços (R14): frio (ε₀=1,0), frio_e03 (ε₀=0,3), so_semente, sem_margem, semente_guiado.
Todos selecionam o checkpoint na validação, avaliam e retêm o episódio 0 (R16 item 3) e
usam o split em blocos (243/30/92, SOC reiniciado por bloco). Roda uma tarefa (braço,
semente) por processo (`smarty_energy.paralelo`).

Pré-requisito: `python scripts/protocolo/sa_blocos.py` (gera os SA por bloco).

Uso:
  python scripts/protocolo/braco_semente.py piloto              # frio, semente 11 (calibra X, R9)
  python scripts/protocolo/braco_semente.py completo <X>        # 5 braços × 5 sementes, X em % (ex.: 15)
Saída: PROTOCOLO_SAIDA_DIR/semente_piloto.json | semente_completo.json (arquivos novos).
"""
import json
import os
import sys
import time

import numpy as np

from comum import SAIDA_DIR, carregar_split_val

from smarty_energy.agents import construir_agentes
from smarty_energy.blocos import e_inicio_de_bloco, soc_inicial_do_dia
from smarty_energy.config import (
    CONFIG, N_ACOES_ARMAZENAMENTO, N_ACOES_CONSUMO, N_ACOES_GERENTE, ajustar_decay,
)
from smarty_energy.environment import FazendaEnergyEnv
from smarty_energy.paralelo import mapear_em_paralelo
from smarty_energy.sa_semente import (
    aplicar_semente, aprendibilidade, construir_guia, construir_semente, extrair_trajetorias,
)
from smarty_energy.training import treinar

SEEDS = tuple(int(x) for x in os.getenv("SEMENTE_SEEDS", "11,29,47,61,83").split(","))
N_EP = 20_000
EPS_SEMEADO = 0.3
EVAL_CADA = 50        # resolução da curva greedy (piloto: o frio converge em ~2000 episódios)
P_GUIA_INICIAL, FRACAO_GUIA = 0.5, 0.2
N_ACOES = {"armazenamento": N_ACOES_ARMAZENAMENTO, "consumo": N_ACOES_CONSUMO,
           "gerente": N_ACOES_GERENTE}

#            ε inicial   semente   margem   guia
BRACOS = {
    "frio":           (1.0,        False, True,  False),
    "frio_e03":       (EPS_SEMEADO, False, True,  False),
    "so_semente":     (EPS_SEMEADO, True,  True,  False),
    "sem_margem":     (EPS_SEMEADO, True,  False, False),
    "semente_guiado": (EPS_SEMEADO, True,  True,  True),
}

# Experimento 3b (alpha menor nos semeados): SEMENTE_ALPHAS="0.05,0.02", SEMENTE_BRACOS="frio,so_semente,..."
# SEMENTE_SUFIXO="_alpha" evita sobrescrever semente_completo.json. Padrão: alpha de CONFIG, 5 braços.
ALPHAS = [float(a) for a in os.getenv("SEMENTE_ALPHAS", "").split(",") if a] or [None]
BRACOS_SEL = [b for b in os.getenv("SEMENTE_BRACOS", "").split(",") if b] or list(BRACOS)
SUFIXO = os.getenv("SEMENTE_SUFIXO", "")

_CTX = {}      # preenchido antes do pool (fork herda); evita reenviar os DataFrames a cada tarefa


def _ler_sa(etapa):
    return json.loads((SAIDA_DIR / f"sa_blocos_{etapa}.json").read_text())


def _greedy(agentes, dias, tarifa, cfg):
    """(custo médio/dia, SOC final médio nos fins de bloco) da política greedy."""
    custos, socs_fim, soc = [], [], cfg["soc_inicial_pct"]
    for i, dia in enumerate(dias):
        env = FazendaEnergyEnv(dia, tarifa, cfg)
        est = env.reset(soc_inicial=soc_inicial_do_dia(dia, soc, cfg["soc_inicial_pct"]))
        c = 0.0
        for _ in range(24):
            s = env.discretizar(est)
            est, _, done, info = env.step(*(agentes[n].agir(s, explorando=False)
                                            for n in ("armazenamento", "consumo", "gerente")))
            c += info["custo_r"]
            if done:
                break
        custos.append(c)
        soc = env.soc
        if i + 1 == len(dias) or e_inicio_de_bloco(dias[i + 1]):
            socs_fim.append(soc)
    return float(np.mean(custos)), float(np.mean(socs_fim))


def _rodar(spec):
    nome, seed, alpha = spec
    eps0, semeado, margem, guiado = BRACOS[nome]
    c = _CTX
    cfg = ajustar_decay({**CONFIG, "epsilon_inicial": eps0, **({"alpha": alpha} if alpha else {})}, N_EP)
    np.random.seed(seed)
    agentes = construir_agentes(cfg)
    if semeado:
        aplicar_semente(agentes, c["semente_margem" if margem else "semente_sem_margem"])
    kw = {}
    if guiado:
        kw = dict(guia=c["guia"],
                  p_guia=lambda ep: max(0.0, P_GUIA_INICIAL * (1 - ep / (FRACAO_GUIA * N_EP))))
    t0 = time.time()
    hist = treinar(c["treino"], c["tarifa"], agentes, cfg, log=lambda *a, **k: None,
                   dias_selecao=c["val"], eval_greedy_cada=EVAL_CADA, avaliar_ep0=True, **kw)
    dur = time.time() - t0
    custo_teste, soc_fim_teste = _greedy(agentes, c["teste"], c["tarifa"], cfg)
    return {"braco": nome, "seed": seed, "alpha": cfg["alpha"], "duracao_s": dur, "best_ep": hist["best_ep"],
            "curva_greedy": hist["curva_greedy"], "custo_teste": custo_teste,
            "soc_fim_bloco_teste": soc_fim_teste, "guia_cobertura_media":
            (float(np.mean(hist["guia_cobertura"])) if hist["guia_cobertura"] else None)}


def preparar():
    treino, val, teste, tarifa = carregar_split_val()
    sa_tr, sa_val, sa_te = _ler_sa("treino"), _ler_sa("val"), _ler_sa("teste")
    assert [d["data"] for d in sa_tr["dias"]] == [str(d["data"].iloc[0].date()) for d in treino]
    stats = extrair_trajetorias(treino, tarifa, [d["plano"] for d in sa_tr["dias"]],
                                [d["soc_inicial"] for d in sa_tr["dias"]], CONFIG)
    _CTX.update(treino=treino, val=val, teste=teste, tarifa=tarifa,
                semente_margem=construir_semente(stats, N_ACOES, com_margem=True),
                semente_sem_margem=construir_semente(stats, N_ACOES, com_margem=False),
                guia=construir_guia(stats))
    media = lambda sa: float(np.mean([d["custo"] for d in sa["dias"]]))
    return {"sa_val": media(sa_val), "sa_teste": media(sa_te),
            "custo_semente_s": sum(d["t_decisao_ms"] for d in sa_tr["dias"]) / 1000,
            "aprendibilidade": aprendibilidade(stats),
            "n_estados_guia": len(_CTX["guia"])}


def _metricas_curva(curva, sa_val, x_pct):
    eps = np.array([e for e, _ in curva], dtype=float)
    melhor = np.minimum.accumulate([c for _, c in curva])        # "melhor até agora"
    alvo = sa_val * (1 + x_pct / 100)
    cruz = next((int(e) for e, c in zip(eps, melhor) if c <= alvo), None)
    auc = float(np.trapezoid(melhor, eps) / (eps[-1] - eps[0]))    # custo médio ponderado no tempo
    return {"ep_cruzamento": cruz, "censurado": cruz is None, "auc_custo": auc,
            "gap_final_pct": 100 * (melhor[-1] / sa_val - 1)}


def main():
    modo = sys.argv[1]
    info = preparar()
    print(f"SA validação R${info['sa_val']:.2f}/dia, teste R${info['sa_teste']:.2f}/dia; "
          f"estados semeados {info['aprendibilidade']['n_estados_semeados']}; "
          f"teto de imitação {info['aprendibilidade']['teto_imitacao']['conjunta']:.2f}", flush=True)
    if modo == "piloto":
        tarefas = [("frio", SEEDS[0], None)]
    elif modo == "completo":
        x = float(sys.argv[2])
        tarefas = [(b, s, a) for a in ALPHAS for b in BRACOS_SEL for s in SEEDS]
    else:
        raise SystemExit(__doc__)
    t0 = time.time()
    res = mapear_em_paralelo(_rodar, tarefas)
    print(f"{len(tarefas)} treinos de {N_EP} episódios em {time.time() - t0:.0f}s", flush=True)
    out = {"modo": modo, "n_ep": N_EP, "info": info, "resultados": res}
    if modo == "piloto":
        r = res[0]
        out["distancia"] = _metricas_curva(r["curva_greedy"], info["sa_val"], 0)
        melhor = np.minimum.accumulate([c for _, c in r["curva_greedy"]])
        out["gap_pct_por_ep"] = {str(int(e)): float(100 * (m / info["sa_val"] - 1))
                                 for (e, _), m in zip(r["curva_greedy"], melhor)}
        print("gap (melhor até agora) vs SA na validação, por episódio:")
        for e in (0, 200, 1000, 2000, 5000, 10000, 20000):
            print(f"  ep {e:>6}: {out['gap_pct_por_ep'].get(str(e), float('nan')):+.1f}%")
        print(f"teste: R${r['custo_teste']:.2f}/dia (SA R${info['sa_teste']:.2f})")
    else:
        out["x_pct"] = x
        for r in res:
            r["metricas"] = _metricas_curva(r["curva_greedy"], info["sa_val"], x)
    (SAIDA_DIR / f"semente_{modo}{SUFIXO}.json").write_text(json.dumps(out), encoding="utf-8")
    print("salvo:", SAIDA_DIR / f"semente_{modo}{SUFIXO}.json")


if __name__ == "__main__":
    main()
