"""Braço MCP v2: mesmas tools do braco_mcp, com estado_atual enriquecido e prompt com as regras.

Previsão do resto do dia = média horária dos 7 dias anteriores no calendário, por data (sem olhar o futuro real).
Split em blocos (carregar_split_val), SOC reinicia por bloco; saída mcp_v2_blocos_<modelo>.json.
Uso: python scripts/protocolo/braco_mcp_v2.py [n_dias=92] [modelo]
Saída: PROTOCOLO_SAIDA_DIR/mcp_v2_<modelo>.json
"""
import json
import os
import sys
import time

N_DIAS = int(sys.argv[1]) if len(sys.argv) > 1 else 92
MODELO = sys.argv[2] if len(sys.argv) > 2 else os.getenv("MCP_LLM_MODEL", "gpt-5.4-mini")
sys.argv = ["x", str(N_DIAS), MODELO]
import braco_mcp  # sessão MCP + cliente (reaproveitados)
import numpy as np

import pandas as pd

from comum import SAIDA_DIR, carregar_split_val, metricas, nome_arquivo
from smarty_energy import mcp_server
from smarty_energy.blocos import soc_inicial_do_dia
from smarty_energy.config import BOMBA_HORAS_ON, CONFIG
from smarty_energy.environment import FazendaEnergyEnv
from smarty_energy.llm_policy import PoliticaLLM

PROMPT_V2 = """Você controla a energia de uma fazenda, hora a hora, para MINIMIZAR o custo de energia comprada da rede.
Regras do sistema (siga à risca):
- PIVÔ de irrigação (8 kW): precisa rodar 8 horas SEGUIDAS, uma vez por dia, e o ciclo NÃO pode ser interrompido.
  Em a_cons, o bit 1 CORTA (adia) o pivô; a_cons = 0 deixa o pivô LIGAR agora.
  PROCEDIMENTO: o estado traz pivo.acao_pivo_agora (siga-a) e pivo.melhor_hora_inicio (calculada pela previsão: a janela de 8 h com menor custo de rede).
  - Enquanto o pivô NÃO iniciou hoje (ja_iniciou_hoje = false) e hora < melhor_hora_inicio: use a_cons = 1 para adiar.
  - Quando hora >= melhor_hora_inicio e o pivô ainda não iniciou: use a_cons = 0 para iniciar (o ciclo segue sozinho por 8 h).
  - Depois de iniciado (ja_iniciou_hoje = true), o ciclo corre sozinho; use a_cons = 0.
  Nunca deixe o pivô iniciar de madrugada nem no horário de ponta (18h-20h): ele importaria energia cara da rede.
- Bomba e secador seguem cronograma fixo: os bits 2 e 4 de a_cons não mudam nada. Use a_cons = 0 ou 1.
- a_ger (teto) não corta cargas obrigatórias; use a_ger = 2.
- Bateria (a_arm): 0 = carregar com o excedente de geração, 1 = manter, 2/3/4 = descarregar 25/50/100% do déficit da hora,
  5 = carregar da rede (só compensa com tarifa baixa e se a energia for usada na ponta). Há perdas (~13% ida e volta),
  limite de energia movimentada por dia e SOC mínimo de 15%. Energia guardada vale mais na ponta (18h-20h, tarifa ~1,10)
  do que fora dela (~0,68). Excedente não guardado é exportado e vale menos que a energia comprada.
EXEMPLO: às 3h, com pivo.acao_pivo_agora = 'ADIAR o pivô: use a_cons=1', a resposta correta é
decidir_controle(a_arm=1, a_cons=1, a_ger=2). Se acao_pivo_agora disser a_cons=0, responda a_cons=0.
REGRA FINAL: o valor de a_cons indicado em pivo.acao_pivo_agora é obrigatório.
Leia o estado com estado_atual (inclui previsão do resto do dia e suas decisões anteriores hoje) e então chame decidir_controle."""


def perfil(dias_prev):
    g = np.mean([d["solar_kw"].values + d["eolico_kw"].values for d in dias_prev], axis=0)
    c = np.mean([d["sede_kw"].values + d["silo_kw"].values + d["secador_kw"].values for d in dias_prev], axis=0)
    return g, c


def melhor_inicio_pivo(g_prev, c_prev, tarifa, h_min, horas=None):
    """Hora de início (>= h_min) da janela de 8 h que minimiza o custo previsto de rede com o pivô ligado."""
    horas = horas or CONFIG["pivo_horas_alvo"]
    kw = CONFIG["pivo_nominal_kw"]
    ultimo = 24 - horas
    cand = range(min(h_min, ultimo), ultimo + 1)
    custo = lambda i: sum(float(tarifa[k]) * max(0.0, c_prev[k] + (CONFIG["bomba_cap_nominal_kw"] if k in BOMBA_HORAS_ON else 0)
                                                    + kw - g_prev[k]) for k in range(i, i + horas))
    return int(min(cand, key=custo))


def estado_rico(env, est, dia, tarifa, prev, historico):
    h = est["hora"]
    r = dia.iloc[h]
    bomba = CONFIG["bomba_cap_nominal_kw"] if h in BOMBA_HORAS_ON else 0.0
    g_prev, c_prev = perfil(prev)
    thr = env.battery.throughput_remaining_kwh
    thr = thr() if callable(thr) else thr
    return {
        "hora": h,
        "tarifa_agora": round(float(tarifa[h]), 3),
        "geracao_agora_kw": round(float(r["solar_kw"] + r["eolico_kw"]), 1),
        "carga_obrigatoria_agora_kw": round(float(r["sede_kw"] + r["silo_kw"] + r["secador_kw"]) + bomba, 1),
        "bateria": {"soc_pct": round(est["soc"], 1), "capacidade_kwh": CONFIG["bateria_cap_kwh"],
                    "pode_movimentar_hoje_kwh": round(float(thr), 1), "soc_min_pct": CONFIG["soc_min_pct"]},
        "pivo": {"ja_iniciou_hoje": bool(env.pivo_ativado_hoje), "horas_restantes_do_ciclo": int(env.pivo_lock),
                 "ultima_hora_para_iniciar": 24 - CONFIG["pivo_horas_alvo"], "potencia_kw": CONFIG["pivo_nominal_kw"],
                 "melhor_hora_inicio": (mh := melhor_inicio_pivo(g_prev, c_prev, tarifa, h)),
                 "acao_pivo_agora": ("o ciclo já está em andamento: use a_cons=0" if env.pivo_ativado_hoje else
                                     "ADIAR o pivô: use a_cons=1" if h < mh else
                                     "INICIAR o pivô agora: use a_cons=0")},
        "previsao_proximas_horas": [
            {"h": k, "geracao_kw": round(float(g_prev[k]), 1),
             "carga_obrig_kw": round(float(c_prev[k] + (CONFIG["bomba_cap_nominal_kw"] if k in BOMBA_HORAS_ON else 0)), 1),
             "tarifa": round(float(tarifa[k]), 2)} for k in range(h + 1, 24)],
        "suas_decisoes_hoje": historico[-12:],
    }


def data_do_dia(d):
    return pd.Timestamp(d["data"].iloc[0]).normalize()


def historico_por_data(dia, todos_ordenados, n=7):
    """Os `n` dias reais imediatamente anteriores a `dia` no calendário (nunca o futuro).

    Com o split em blocos, `treino + teste` está intercalado no calendário; fatiar a lista
    pelo índice vazaria dias futuros. Aqui a seleção é por data e o assert garante a ordem.
    """
    d0 = data_do_dia(dia)
    prev = [d for d in todos_ordenados if data_do_dia(d) < d0][-n:]
    assert len(prev) == n, f"menos de {n} dias anteriores a {d0.date()}"
    assert all(data_do_dia(d) < d0 for d in prev), f"fonte de previsão não precede {d0.date()}"
    return prev


def main():
    braco_mcp.SYSTEM_PROMPT = PROMPT_V2   # o decisor monta as mensagens a partir dele
    treino, val, teste, tarifa = carregar_split_val()
    todos = sorted(treino + val + teste, key=data_do_dia)
    teste = sorted(teste, key=data_do_dia)   # blocos em ordem de calendário
    pol = PoliticaLLM(lambda est: braco_mcp.asyncio.run_coroutine_threadsafe(
        braco_mcp._decidir_async(), braco_mcp.loop).result(braco_mcp.TIMEOUT + 30))
    soc = CONFIG["soc_inicial_pct"]
    SAIDA_DIR.mkdir(parents=True, exist_ok=True)
    saida = SAIDA_DIR / f"mcp_v2_blocos_{nome_arquivo(MODELO)}.json"
    out = {"modelo": MODELO, "versao": "v2", "base_url": braco_mcp.BASE_URL, "dias": []}
    for i, dia in enumerate(teste[:N_DIAS]):
        prev = historico_por_data(dia, todos)
        env = FazendaEnergyEnv(dia, tarifa, CONFIG)
        est = env.reset(soc_inicial=soc_inicial_do_dia(dia, soc, CONFIG["soc_inicial_pct"]))
        hist_dec, n0, t0 = [], len(pol.eventos), time.time()
        for _ in range(24):
            mcp_server.definir_estado(estado_rico(env, est, dia, tarifa, prev, hist_dec))
            a = pol.agir(est)
            est, _, _, info = env.step(*a)
            hist_dec.append(f"{info.get('hora', len(hist_dec))}h: a_arm={a[0]} a_cons={a[1]} "
                            f"-> importou {info['importacao']:.1f} kWh, exportou {info['exportacao']:.1f} kWh")
        H = env.historico
        soc = H[-1]["soc"]
        ev = pol.eventos[n0:]
        on = [h["hora"] for h in H if h["pivo_kw_consumido"] > 1e-6]
        out["dias"].append({"data": str(data_do_dia(dia).date()), **metricas(H, tarifa, sum(e.latencia_ms for e in ev) / 1000),
                            "pivo": f"{on[0]}-{on[-1]}h" if on else "-",
                            "fallbacks": sum(1 for e in ev if e.fallback),
                            "tokens_in": sum(e.tokens_in for e in ev), "tokens_out": sum(e.tokens_out for e in ev)})
        out["resumo_operacional"] = pol.resumo_operacional()
        saida.write_text(json.dumps(out), encoding="utf-8")   # parcial a cada dia
        d = out["dias"][-1]
        print(f"dia {i+1}: R${d['custo']:.2f} pivo {d['pivo']} fallbacks={d['fallbacks']} ({time.time()-t0:.0f}s)", flush=True)
    print("operacional:", json.dumps(pol.resumo_operacional()), flush=True)


if __name__ == "__main__":
    main()
