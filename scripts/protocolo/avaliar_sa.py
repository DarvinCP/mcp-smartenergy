"""Simulated Annealing (Smart_Energy_SA) no protocolo da Tabela II.

Roda nos mesmos 92 dias de teste, no mesmo FazendaEnergyEnv, com SOC 50% no 1º dia e
propagado. O tempo de decisão = tempo para gerar o plano do dia.

O SA do Smart_Energy_SA (simulated_annealing.py, função recozer) é um planejador OFFLINE
com previsão perfeita: conhece o dia inteiro antes de decidir. Entra na tabela como
referência quase-ótima (teto prático), não como controlador implantável.

PENDENTE: conectar o planejador em planejar_dia() (adaptador ainda não escrito).

Uso:
  SA_REPO=/caminho/do/Smart_Energy_SA SA_ESTOCASTICO=1 python scripts/protocolo/avaliar_sa.py
Saída: PROTOCOLO_SAIDA_DIR/sa.json  (lista de dias, ou {semente: [dias]} se estocástico)
"""
import json
import os
import sys
import time

from comum import SAIDA_DIR, carregar_split, metricas

from smarty_energy.config import CONFIG
from smarty_energy.environment import FazendaEnergyEnv

SA_REPO = os.getenv("SA_REPO")
if SA_REPO:
    sys.path.insert(0, SA_REPO)
SEEDS = [11, 29, 47, 61, 83]
ESTOCASTICO = os.getenv("SA_ESTOCASTICO", "1") == "1"


def planejar_dia(dia, tarifa, soc_inicial, seed):
    """COMPLETE AQUI: chamar o planejador do Smart_Energy_SA para este dia.

    Recebe:
      dia         : DataFrame com 24 linhas (hora, solar_kw, eolico_kw, pivo_kw, captacao_kw,
                    sede_kw, secador_kw, silo_kw, data)
      tarifa      : array com 24 tarifas (R$/kWh)
      soc_inicial : SOC da bateria no início do dia (%)
      seed        : semente para o annealing (use-a se o SA for estocástico)
    Deve devolver: lista com 24 triplas (a_arm, a_cons, a_ger) no espaço de ações do ambiente:
      a_arm  : 0=carregar excedente, 1=manter, 2/3/4=descarregar 25/50/100%, 5=carregar da rede
      a_cons : bit 1 corta o pivô (não cortar inicia o ciclo de 8 h); bits 2 e 4 não têm efeito
      a_ger  : 0/1/2 (teto 20/30/40 kW; não muda o consumo hoje)
    Se o SA planeja com os dados reais do próprio dia, isso é "previsão perfeita": anote no relatório.
    """
    raise NotImplementedError("Conecte o planejador do Smart_Energy_SA em planejar_dia().")


def rodar(seed, teste, tarifa):
    soc, out = CONFIG["soc_inicial_pct"], []
    for i, dia in enumerate(teste):
        t0 = time.perf_counter()
        plano = planejar_dia(dia, tarifa, soc, seed)
        t = time.perf_counter() - t0
        assert len(plano) == 24, f"o plano do dia {i+1} tem {len(plano)} ações (esperado 24)"
        env = FazendaEnergyEnv(dia, tarifa, CONFIG)
        env.reset(soc_inicial=soc)
        for a in plano:
            env.step(*(int(x) for x in a))
        out.append(metricas(env.historico, tarifa, t))
        soc = env.historico[-1]["soc"]
        print(f"semente {seed} dia {i+1}/{len(teste)}: R${out[-1]['custo']:.2f} (plano em {t:.2f}s)", flush=True)
    return out


def main():
    _, teste, tarifa = carregar_split()
    SAIDA_DIR.mkdir(parents=True, exist_ok=True)
    if ESTOCASTICO:
        res = {str(s): rodar(s, teste, tarifa) for s in SEEDS}
    else:
        res = rodar(None, teste, tarifa)
    (SAIDA_DIR / "sa.json").write_text(json.dumps(res), encoding="utf-8")
    print("salvo:", SAIDA_DIR / "sa.json", flush=True)


if __name__ == "__main__":
    main()
