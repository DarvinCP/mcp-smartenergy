"""Braço "SA" (recozimento simulado) no protocolo da Tabela II.

O SA planeja as 24 h de cada dia conhecendo de antemão carga, geração e tarifa
(previsão perfeita). É uma referência offline, não um controlador em tempo real:
mede quanto os controladores online perdem por decidir sem previsão.

Roda nos 92 dias de teste (out–dez), em ordem, com o SOC propagado: cada dia começa
no SOC em que o plano do dia anterior terminou, como nos outros braços. Uma execução
determinística (semente fixa em `simulated_annealing.SA["SEMENTE"]`).

Na métrica `t_decisao_ms` entra o tempo de OTIMIZAÇÃO do dia inteiro (busca
completa, todos os reinícios), que não é comparável ao tempo de decisão hora a hora
dos controladores online.

Uso:  python scripts/protocolo/braco_sa.py [n_dias=92]
Saída: outputs/protocolo/sa.json  (gravada a cada dia)
"""
import json
import sys

from comum import SAIDA_DIR, carregar_split, metricas

from smarty_energy import simulated_annealing as sa
from smarty_energy.config import CONFIG

N_DIAS = int(sys.argv[1]) if len(sys.argv) > 1 else 92


def main():
    _, teste, tarifa = carregar_split()
    dias = teste[:N_DIAS]
    SAIDA_DIR.mkdir(parents=True, exist_ok=True)
    saida = SAIDA_DIR / "sa.json"
    out = {
        "modelo": "SA", "n_dias": len(dias),
        "parametros": {"SA": sa.SA, "PESOS_ENERGIA": sa.PESOS_ENERGIA,
                       "CICLOS_ALVO_MAX": sa.CICLOS_ALVO_MAX},
        "dias": [],
    }
    soc = None
    for i, dia in enumerate(dias):
        res = sa.otimizar_dias([dia], tarifa, CONFIG, soc_inicial=soc,
                               primeiro_indice=i, verbose=False)[0]
        m = metricas(res["historico"], tarifa, res["t_otimizacao_s"])
        out["dias"].append({**m, "data": str(dia["data"].iloc[0].date()),
                            "soc_inicial": res["soc_inicial"],
                            "energia_sa": res["energia"],
                            "plano": res["plano"]})
        soc = res["historico"][-1]["soc"]
        saida.write_text(json.dumps(out), encoding="utf-8")
        print(f"dia {i+1}/{len(dias)} ({out['dias'][-1]['data']}): R${m['custo']:.2f}  "
              f"SOC {res['soc_inicial']:.1f}→{soc:.1f}%  {res['t_otimizacao_s']:.1f}s", flush=True)
    print("salvo:", saida, flush=True)


if __name__ == "__main__":
    main()
