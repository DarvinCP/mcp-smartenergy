"""Diagnóstico: por que Agentes e MCP diferem? Compara, em 2 dias de teste, a hora de
início do pivô e o uso da bateria em cada controlador (base, regras, agentes, MCP).

Uso: python scripts/protocolo/diagnostico_mcp_agentes.py   (o braço MCP usa as mesmas
variáveis de ambiente do braco_mcp.py)
"""
import sys

import numpy as np

from comum import split_protocolo
from smarty_energy.agents import AgentesHeuristicos, SemAgente, construir_agentes
from smarty_energy.config import CONFIG, ajustar_decay
from smarty_energy.blocos import soc_inicial_do_dia
from smarty_energy.environment import FazendaEnergyEnv
from smarty_energy.training import treinar

N = 2
treino, teste, tarifa, selecao, _ = split_protocolo()
dias = teste[:N]


def rodar(decidir):
    soc, res = CONFIG["soc_inicial_pct"], []
    for dia in dias:
        env = FazendaEnergyEnv(dia, tarifa, CONFIG)
        est = env.reset(soc_inicial=soc_inicial_do_dia(dia, soc, CONFIG["soc_inicial_pct"]))
        acoes = []
        for _ in range(24):
            a = decidir(env, est)
            acoes.append(a)
            est, _, _, _ = env.step(*a)
        H = env.historico
        soc = H[-1]["soc"]
        on = [h["hora"] for h in H if h["pivo_kw_consumido"] > 1e-6]
        res.append({
            "pivo_horas": f"{on[0]}h-{on[-1]}h" if on else "-",
            "pivo_kwh_com_sol": round(sum(h["pivo_kw_consumido"] for h in H if h["solar_kw"] >= 5), 1),
            "bat_carga": round(sum(h["bat_carga"] for h in H), 1),
            "bat_desc": round(sum(h["bat_descarga"] for h in H), 1),
            "import_fora_ponta": round(sum(h["importacao"] for h in H if tarifa[h["hora"]] <= 0.9), 1),
            "export": round(sum(h["exportacao"] for h in H), 1),
            "custo": round(sum(h["custo_r"] for h in H), 2),
            "acao_bat": "".join(str(a[0]) for a in acoes),
        })
    return res


def mostrar(nome, res):
    for i, r in enumerate(res):
        print(f"{nome:8s} dia{i+1}: pivo {r['pivo_horas']:7s} pivo_c/sol={r['pivo_kwh_com_sol']:5.1f}kWh "
              f"bat carga/desc={r['bat_carga']:4.1f}/{r['bat_desc']:4.1f} "
              f"import_fora_ponta={r['import_fora_ponta']:5.1f} export={r['export']:5.1f} "
              f"custo=R${r['custo']:6.2f} bateria/h={r['acao_bat']}")


ag0 = SemAgente()
mostrar("Base", rodar(lambda e, s: ag0.agir(s)))
h = AgentesHeuristicos()
mostrar("Regras", rodar(lambda e, s: (h.armazenamento(s), h.consumo(s, h.stress_financeiro(s)),
                                       h.gerente(s, h.stress_financeiro(s)))))
np.random.seed(11)
cfg = ajustar_decay(CONFIG, 3000)
ag = construir_agentes(cfg)
treinar(treino, tarifa, ag, cfg, log=lambda _m: None, dias_selecao=selecao)
mostrar("Agentes", rodar(lambda e, s: tuple(ag[n].agir(e.discretizar(s), explorando=False)
                                             for n in ("armazenamento", "consumo", "gerente"))))

sys.argv = ["x", str(N)]
import braco_mcp  # abre a sessão MCP com o endpoint configurado
from smarty_energy.llm_policy import PoliticaLLM
pol = PoliticaLLM(braco_mcp.decisor)
mostrar("MCP", rodar(lambda e, s: pol.agir(s)))
print("legenda bateria/h: 0=carregar excedente solar 1=manter 2/3/4=descarregar 25/50/100% 5=carregar da rede")
