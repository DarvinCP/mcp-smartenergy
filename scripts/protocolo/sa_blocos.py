"""SA por bloco (SOC reiniciado em 50% a cada bloco) em treino, validação e teste.

Roda em paralelo por bloco (`smarty_energy.paralelo`) e grava arquivos NOVOS em
PROTOCOLO_SAIDA_DIR, sem tocar em `sa.json`:
  split_blocos_manifesto.json   datas por etapa e por bloco
  sa_blocos_treino.json / sa_blocos_val.json / sa_blocos_teste.json
A semente do SA é por data (dia do ano), estável entre etapas e corridas (R16 item 6).

Uso: python scripts/protocolo/sa_blocos.py [workers]
"""
import json
import sys
import time

from comum import SAIDA_DIR, carregar_split_val, metricas

from smarty_energy.blocos import manifesto
from smarty_energy.config import CONFIG
from smarty_energy.paralelo import otimizar_blocos_em_paralelo
from smarty_energy import simulated_annealing as sa

WORKERS = int(sys.argv[1]) if len(sys.argv) > 1 else None


def _dia_json(dia, res, tarifa):
    m = metricas(res["historico"], tarifa, res["t_otimizacao_s"])
    return {**m, "data": str(dia["data"].iloc[0].date()), "soc_inicial": res["soc_inicial"],
            "soc_final": res["historico"][-1]["soc"], "energia_sa": res["energia"],
            "plano": [list(map(int, p)) for p in res["plano"]]}


def main():
    treino, val, teste, tarifa = carregar_split_val()
    SAIDA_DIR.mkdir(parents=True, exist_ok=True)
    (SAIDA_DIR / "split_blocos_manifesto.json").write_text(
        json.dumps(manifesto(treino, val, teste)), encoding="utf-8")
    for nome, dias in (("val", val), ("teste", teste), ("treino", treino)):
        t0 = time.time()
        res = otimizar_blocos_em_paralelo(dias, tarifa, CONFIG, workers=WORKERS,
                                          semente_por_data=True)
        out = {"modelo": "SA-blocos", "etapa": nome, "n_dias": len(dias),
               "parametros": {"SA": sa.SA, "PESOS_ENERGIA": sa.PESOS_ENERGIA,
                              "CICLOS_ALVO_MAX": sa.CICLOS_ALVO_MAX},
               "tempo_parede_s": time.time() - t0,
               "dias": [_dia_json(d, r, tarifa) for d, r in zip(dias, res)]}
        (SAIDA_DIR / f"sa_blocos_{nome}.json").write_text(json.dumps(out), encoding="utf-8")
        custo = sum(d["custo"] for d in out["dias"]) / len(dias)
        print(f"{nome}: {len(dias)} dias em {out['tempo_parede_s']:.0f}s, custo médio R${custo:.2f}/dia",
              flush=True)


if __name__ == "__main__":
    main()
