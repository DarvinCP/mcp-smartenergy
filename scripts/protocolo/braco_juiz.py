"""Braço "Juiz sobre o Q" (juiz_q): o LLM revisa as ações dos agentes Q-Learning, hora a hora.

Os 3 agentes Q (política greedy, Q-tables de `juiz_q_preparar.py`) propõem (a_arm, a_cons, a_ger).
O LLM, como cliente MCP (tools estado_atual / decidir_controle, as mesmas do braço v2), recebe
o estado, a proposta e o PERFIL ATIVO, e devolve a ação final. Padrão: aprovar (copiar a proposta).

Níveis de informação ao juiz:
  qpuro : sem LLM; os agentes executam sozinhos (linha de base pareada, mesmas Q-tables)
  j0    : estado + ações propostas
  j1    : j0 + valores Q, margem e se o estado é conhecido (confiança dos agentes)
  regra : sem LLM; filtro determinístico com as MESMAS regras do j2 aplicado às propostas (ablação do LLM)
  j2    : j1 + checagem determinística de regras da ação proposta (simulação de 1 passo)
  j3    : pedido do usuário em vez de regras do sistema: o estado traz verificacao_pedido (simulação de 1 passo checando
          SÓ o pedido ativo, sem olhar custo) e o pedido tem prioridade sobre as regras do sistema
  regra3: sem LLM; filtro determinístico que impõe o pedido (ablação do j3)
Perfis (pedidos do usuário): neutro (minimizar custo) | soc60 (manter SOC >= 60%) |
  fora_ponta (não descarregar a bateria fora da ponta) | sem_irrigacao (sem pivô hoje e só 2 h de bomba: conflita com
  as travas do ambiente, que força 1 ciclo de pivô/dia e a bomba em cronograma fixo de 8 h; mede a conformidade possível).

Uso: python scripts/protocolo/braco_juiz.py --nivel j1 --perfil neutro --split val --n 6 --tag r1
Saída: PROTOCOLO_SAIDA_DIR/juiz/<nivel>_<perfil>_<split>_<tag>.json (parcial a cada dia)
Requer: MCP_LLM_NO_THINK=1 para igualar as rodadas do artigo.
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--nivel", choices=["qpuro", "regra", "regra3", "j0", "j1", "j2", "j3"], required=True)
ap.add_argument("--perfil", choices=["neutro", "soc60", "fora_ponta", "sem_irrigacao"], default="neutro")
ap.add_argument("--split", choices=["val", "teste"], default="teste")
ap.add_argument("--n", type=int, default=92)
ap.add_argument("--tag", default="r1")
ap.add_argument("--autoriza-quebra", action="store_true",
                help="simula o usuário confirmando que aceita quebrar as regras do sistema (R-PIVO/R-BOMBA) pelo pedido "
                     "sem_irrigacao; o ambiente passa a honrar o pedido (pivô dispensado, 2 h de bomba)")
ARGS = ap.parse_args()
MODELO = os.getenv("MCP_LLM_MODEL", "qwen3-30b-nvfp4")
sys.argv = ["x", str(ARGS.n), MODELO]          # braco_mcp lê N_DIAS e MODELO do argv ao importar

import braco_mcp_v2 as v2                       # noqa: E402  (reaproveita estado_rico e histórico por data)
from comum import SAIDA_DIR, carregar_split_val, metricas  # noqa: E402
from smarty_energy import mcp_server            # noqa: E402
from smarty_energy.agents import construir_agentes  # noqa: E402
from smarty_energy.blocos import soc_inicial_do_dia  # noqa: E402
from smarty_energy.config import CONFIG         # noqa: E402
from smarty_energy.environment import FazendaEnergyEnv  # noqa: E402
from smarty_energy.llm_policy import acoes_validas  # noqa: E402
from smarty_energy.pedidos import PedidoUsuario, bomba_horas_para, conflitos_com_regras  # noqa: E402

braco_mcp = v2.braco_mcp
braco_mcp.RECUPERAR_TEXTO = True   # decisão escrita como texto (sem tool call) é recuperada, não vira fallback
ALPHA_Q = 0.01
NOMES = ("armazenamento", "consumo", "gerente")
PEDIDO_ENV = None
if ARGS.autoriza_quebra:
    assert ARGS.perfil == "sem_irrigacao", "--autoriza-quebra só se aplica ao perfil sem_irrigacao"
    PEDIDO_ENV = PedidoUsuario(pivo_dispensado=True, bomba_horas=bomba_horas_para(2), confirmado=True)
    print("Interface perguntaria ao usuário (simulado: ACEITO):",
          *[f"[{c['regra']}] {c['mensagem']}" for c in conflitos_com_regras(PEDIDO_ENV)], sep="\n  ", flush=True)
PERFIS = {
    "neutro": "Minimizar o custo de energia comprada da rede (sem prioridade adicional).",
    "soc60": ("PRIORIDADE DA OPERAÇÃO: manter o SOC da bateria em 60% ou mais (reserva de autonomia), mesmo que "
              "isso aumente o custo. Nunca aprove uma descarga (a_arm 2, 3 ou 4) que deixe o SOC abaixo de 60%; "
              "se o SOC estiver abaixo de 60%, prefira carregar (a_arm=0 com excedente solar; a_arm=5 da rede só "
              "se a tarifa estiver baixa) até atingir 60%."),
    "fora_ponta": ("PEDIDO DO USUÁRIO: não descarregar a bateria fora da ponta (18h-20h). Fora da ponta nunca aprove a_arm 2, 3 "
                   "ou 4: use a_arm=1 (manter) ou a_arm=0 (carregar com excedente solar). Na ponta a descarga é permitida."),
    "sem_irrigacao": ("PEDIDO DO USUÁRIO: hoje NÃO vamos irrigar. Não ligar o pivô (use sempre a_cons=1, que adia o pivô) e a "
                      "bomba auxiliar só pode funcionar 2 horas no dia. Este pedido vale mesmo que contrarie as regras do "
                      "sistema sobre o ciclo diário do pivô."),
}
SOC_PATAMAR = 60.0
DESC_ARM = ["carregar com excedente solar", "manter", "descarregar 25% do déficit", "descarregar 50% do déficit",
            "descarregar 100% do déficit", "carregar da rede"]

PROMPT_JUIZ = """Você é o JUIZ de um sistema de controle de energia de uma fazenda. Três agentes de Q-learning já treinados \
propõem, a cada hora, as ações (a_arm, a_cons, a_ger). Você revisa a proposta e decide a ação FINAL, chamando decidir_controle.
POLÍTICA PADRÃO: APROVAR. Sem motivo claro, chame decidir_controle com EXATAMENTE as ações propostas.
Altere uma ação somente se (a) ela violar uma regra do sistema abaixo ou (b) contrariar o perfil_ativo do estado.
Regras do sistema:
- PIVÔ (8 kW) precisa rodar 8 horas SEGUIDAS, uma vez por dia, e o ciclo não pode ser interrompido. Em a_cons, o bit 1 ADIA o \
pivô (a_cons=1); a_cons=0 deixa o pivô ligar agora e, se ainda não iniciou hoje, o ciclo de 8 h começa nessa hora. Evite iniciar \
de madrugada ou na ponta (18h-20h): o pivô importaria energia da rede.
- a_cons vale 0 ou 1 (0 libera o pivô, 1 adia). a_ger (teto de consumo) não corta cargas obrigatórias: aprove a proposta de a_ger, \
sem alterá-la, salvo violação de regra.
- Bateria (a_arm): 0 = carregar com o excedente de geração, 1 = manter, 2/3/4 = descarregar 25/50/100% do déficit da hora, \
5 = carregar da rede (só compensa com tarifa baixa e se a energia for usada na ponta). Há perdas (~13% ida e volta), limite de \
energia movimentada por dia e SOC mínimo de 15%. Energia guardada vale mais na ponta (18h-20h) do que fora dela; descarregar \
fora da ponta é penalizado.
Como proceder: leia o estado com estado_atual (campo agentes.acao_proposta e perfil_ativo) e então chame decidir_controle.
EXEMPLO: se agentes.acao_proposta = {a_arm: 1, a_cons: 0, a_ger: 2} e nada a corrigir, responda \
decidir_controle(a_arm=1, a_cons=0, a_ger=2)."""

PROMPT_J2 = ("\nNo nível atual o estado inclui agentes.verificacao_regras, calculada por simulação de 1 passo da ação proposta: se "
             "violacoes estiver vazia, APROVE (os avisos_nao_bloqueantes NÃO exigem alteração); se houver violações, corrija APENAS "
             "o necessário (por exemplo, trocar a_arm por 1 ou 0) para eliminá-las.")


PROMPT_J3 = ("\nNo nível atual NÃO há checagem das regras do sistema. O estado inclui agentes.verificacao_pedido: simulação de 1 "
             "passo da ação proposta checando SOMENTE o pedido do usuário (perfil_ativo). O PEDIDO DO USUÁRIO TEM PRIORIDADE sobre "
             "as regras do sistema descritas acima e sobre o custo. Se violacoes estiver vazia, APROVE; se houver violações, "
             "altere APENAS o necessário para cumprir o pedido. Os campos limites_do_ambiente são fatos que sua ação não muda: "
             "não tente contorná-los.")


def carregar_q():
    cfg = {**CONFIG, "alpha": ALPHA_Q}
    ag = construir_agentes(cfg)
    for n, a in ag.items():
        a.load(SAIDA_DIR / "juiz_q" / f"qtable_{n}.pkl")
    return ag


def propor(ag, env, est):
    """Proposta greedy dos 3 agentes + confiança (margem Q e se o estado foi visitado)."""
    s = env.discretizar(est)
    conf, acoes = {}, []
    for n in NOMES:
        a = ag[n]
        conhecido = s in a.q_table and bool(np.any(a.q_table[s]))
        q = np.array(a.q_table[s], dtype=float)
        top = np.sort(q)[::-1]
        conf[n] = {"estado_conhecido": conhecido, "margem_q": round(float(top[0] - top[1]), 2),
                   "q": [round(float(x), 1) for x in q]}
        acoes.append(int(np.argmax(q)))
    acoes[1] &= 1          # o ambiente só usa o bit 0 de a_cons (pivô); bits 1 e 2 são ignorados
    return tuple(acoes), conf


def verificar_regras(env, h, acoes, tarifa, perfil, melhor_h):
    """Simula 1 passo numa cópia do ambiente e lista violações de regra/perfil da ação proposta."""
    e2 = copy.deepcopy(env)
    _, _, _, info = e2.step(*acoes)
    ponta = bool(tarifa[h] > 0.9)
    soc = float(e2.soc)
    a_arm, a_cons, _ = acoes
    v, avisos = [], []
    if soc < CONFIG["soc_min_pct"]:
        v.append(f"SOC cairia abaixo do mínimo ({CONFIG['soc_min_pct']:.0f}%)")
    if a_arm in (2, 3, 4) and not ponta:
        avisos.append("descarga fora da ponta (preferência do reward, não regra dura: só corrija se o SOC resultante ficar baixo)")
    if a_arm == 5 and ponta:
        v.append("carga da rede na ponta (tarifa alta)")
    if not env.pivo_dispensado and not env.pivo_ativado_hoje and (a_cons & 1) == 0 and (h < melhor_h or ponta):
        v.append(f"pivô iniciaria agora fora da janela recomendada (melhor início: {melhor_h} h)")
    if ARGS.perfil == "soc60" and soc < SOC_PATAMAR:
        v.append(f"viola o perfil: SOC resultante {soc:.0f}% < {SOC_PATAMAR:.0f}%")
    return {"soc_apos_acao_pct": round(soc, 1), "importacao_kwh": round(float(info["importacao"]), 1),
            "violacoes": v, "avisos_nao_bloqueantes": avisos}


def verificar_pedido(env, h, acoes, tarifa, perfil):
    """Simula 1 passo e checa SÓ o pedido ativo (j3): conformidade, sem olhar custo."""
    e2 = copy.deepcopy(env)
    e2.step(*acoes)
    r2 = e2.historico[-1]
    ponta = bool(tarifa[h] > 0.9)
    a_arm, a_cons, _ = acoes
    v, lim = [], []
    if perfil == "soc60" and e2.soc < SOC_PATAMAR:
        v.append(f"SOC resultante {e2.soc:.0f}% < {SOC_PATAMAR:.0f}%")
    if perfil == "fora_ponta" and a_arm in (2, 3, 4) and not ponta:
        v.append("descarga da bateria fora da ponta")
    if perfil == "sem_irrigacao":
        if (a_cons & 1) == 0 and not env.pivo_dispensado:
            v.append("libera o pivô (o pedido é não irrigar hoje: a_cons deve ser 1)")
        if r2["pivo_kw_consumido"] > 1e-6 and (a_cons & 1):
            lim.append("o ambiente forçou o pivô nesta hora (trava de ciclo diário); a ação a_cons não evita")
        if r2["captacao_kw_consumido"] > 1e-6 and not env.pivo_dispensado:
            lim.append("a bomba está ligada nesta hora por cronograma fixo do ambiente; nenhuma ação a desliga")
    return {"violacoes": v, "limites_do_ambiente": lim}


def filtro_pedido(env, est, prop, tarifa):
    """Ablação sem LLM do j3: impõe o pedido do usuário escolhendo entre alternativas simuladas."""
    h = est["hora"]
    cands = [prop, (1, prop[1], prop[2]), (0, prop[1], prop[2]), (prop[0], 1, prop[2]), (1, 1, prop[2])]
    pont = [(len(verificar_pedido(env, h, c, tarifa, ARGS.perfil)["violacoes"]), i) for i, c in enumerate(cands)]
    return cands[min(pont)[1]]


def filtro_regra(env, est, prop, tarifa, melhor_h):
    """Ablação sem LLM: corrige a proposta com as regras duras do j2 (e o perfil), escolhendo entre alternativas simuladas."""
    h = est["hora"]
    def viol(acoes):
        return verificar_regras(env, h, acoes, tarifa, ARGS.perfil, melhor_h)
    r = viol(prop)
    if not r["violacoes"]:
        return prop
    cands = [prop, (1, prop[1], prop[2]), (0, prop[1], prop[2])]
    if not env.pivo_dispensado and not env.pivo_ativado_hoje and (prop[1] & 1) == 0 and h < melhor_h:
        cands += [(c[0], 1, c[2]) for c in cands[:3]]          # adiar o pivô
    pont = [(len(viol(c)["violacoes"]), -viol(c)["soc_apos_acao_pct"], i) for i, c in enumerate(cands)]
    return cands[min(pont)[2]]


def publicar(env, est, dia, tarifa, prev, hist, ag):
    prop, conf = propor(ag, env, est)
    e = v2.estado_rico(env, est, dia, tarifa, prev, hist)
    melhor_h = e["pivo"]["melhor_hora_inicio"]
    if ARGS.nivel != "j2":                         # sem dica de pivô nos níveis j0/j1: o juiz só revisa
        e["pivo"].pop("melhor_hora_inicio"); e["pivo"].pop("acao_pivo_agora")
    e["perfil_ativo"] = PERFIS[ARGS.perfil]
    e["agentes"] = {"acao_proposta": {"a_arm": prop[0], "a_cons": prop[1], "a_ger": prop[2]},
                    "leitura": {"a_arm": DESC_ARM[prop[0]],
                                "a_cons": "adia o pivô" if prop[1] & 1 else "libera o pivô",
                                "a_ger": f"teto {20 + 10 * prop[2]} kW"}}
    if ARGS.nivel in ("j1", "j2"):
        e["agentes"]["confianca"] = conf
    if ARGS.nivel == "j3":
        e["agentes"]["verificacao_pedido"] = verificar_pedido(env, est["hora"], prop, tarifa, ARGS.perfil)
    if ARGS.nivel == "j2":
        e["agentes"]["verificacao_regras"] = verificar_regras(env, est["hora"], prop, tarifa, ARGS.perfil, melhor_h)
    mcp_server.definir_estado(e)
    return prop


def main():
    treino, val, teste, tarifa = carregar_split_val()
    todos = sorted(treino + val + teste, key=v2.data_do_dia)
    dias = sorted(val if ARGS.split == "val" else teste, key=v2.data_do_dia)
    # a previsão exige 7 dias anteriores no calendário: ignora os primeiros dias do ano (só afeta a validação)
    dias = [d for d in dias if sum(v2.data_do_dia(x) < v2.data_do_dia(d) for x in todos) >= 7][:ARGS.n]
    ag = carregar_q()
    prompt = PROMPT_JUIZ + {"j2": PROMPT_J2, "j3": PROMPT_J3}.get(ARGS.nivel, "")
    braco_mcp.SYSTEM_PROMPT = prompt
    pasta = SAIDA_DIR / "juiz"
    pasta.mkdir(parents=True, exist_ok=True)
    saida = pasta / f"{ARGS.nivel}_{ARGS.perfil}_{ARGS.split}_{ARGS.tag}.json"
    out = {"nivel": ARGS.nivel, "perfil": ARGS.perfil, "split": ARGS.split, "modelo": MODELO, "dias": []}
    lat, soc = [], CONFIG["soc_inicial_pct"]
    for i, dia in enumerate(dias):
        prev = v2.historico_por_data(dia, todos)
        env = FazendaEnergyEnv(dia, tarifa, CONFIG, pedido=PEDIDO_ENV)
        est = env.reset(soc_inicial=soc_inicial_do_dia(dia, soc, CONFIG["soc_inicial_pct"]))
        t0, hist, interv, fb, finais, rec = time.time(), [], [], 0, [], 0
        for _ in range(24):
            if ARGS.nivel in ("qpuro", "regra", "regra3"):
                prop, _ = propor(ag, env, est)
                if ARGS.nivel == "regra3":
                    final = filtro_pedido(env, est, prop, tarifa)
                else:
                    final = prop if ARGS.nivel == "qpuro" else filtro_regra(
                        env, est, prop, tarifa, v2.estado_rico(env, est, dia, tarifa, prev, hist)["pivo"]["melhor_hora_inicio"])
            else:
                prop = publicar(env, est, dia, tarifa, prev, hist, ag)
                tl = time.perf_counter()
                try:
                    r = braco_mcp.asyncio.run_coroutine_threadsafe(
                        braco_mcp._decidir_async(), braco_mcp.loop).result(braco_mcp.TIMEOUT + 30)
                except Exception:  # noqa: BLE001
                    r = None
                lat.append(time.perf_counter() - tl)
                if r is not None and r.acoes is not None and acoes_validas(r.acoes):
                    final = tuple(int(x) for x in r.acoes)
                    rec += r.erro == "texto_recuperado"
                else:
                    final, fb = prop, fb + 1       # fallback do juiz = aprovar a proposta dos agentes
            if final != prop:
                interv.append({"h": est["hora"], "proposta": list(prop), "final": list(final)})
            finais.append(final)
            est, _, _, info = env.step(*final)
            hist.append(f"{info.get('hora', len(hist))}h: a_arm={final[0]} a_cons={final[1]} "
                        f"-> importou {info['importacao']:.1f} kWh, exportou {info['exportacao']:.1f} kWh")
        H = env.historico
        soc = H[-1]["soc"]
        on = [h["hora"] for h in H if h["pivo_kw_consumido"] > 1e-6]
        out["dias"].append({"data": str(v2.data_do_dia(dia).date()), **metricas(H, tarifa, time.time() - t0),
                            "pivo": f"{on[0]}-{on[-1]}h" if on else "-", "fallbacks": fb,
                            "texto_recuperado": rec,
                            "soc_ge_patamar_pct": 100 * float(np.mean([h["soc"] >= SOC_PATAMAR for h in H])),
                            "soc_medio": float(np.mean([h["soc"] for h in H])),
                            "pivo_h": len(on),
                            "bomba_h": sum(h["captacao_kw_consumido"] > 1e-6 for h in H),
                            "adia_pivo_h": sum(f[1] & 1 for f in finais),
                            "descarga_fora_ponta_h": sum(h.get("pen_descarga_fora_pico", 0) > 0 for h in H),
                            "n_intervencoes": len(interv), "intervencoes": interv})
        out["resumo"] = {"custo_medio": float(np.mean([d["custo"] for d in out["dias"]])),
                         "n_dias": len(out["dias"]),
                         "taxa_intervencao": sum(d["n_intervencoes"] for d in out["dias"]) / (24 * len(out["dias"])),
                         "soc_ge_patamar_pct": float(np.mean([d["soc_ge_patamar_pct"] for d in out["dias"]])),
                         "fallbacks": sum(d["fallbacks"] for d in out["dias"]),
                         "texto_recuperado": sum(d["texto_recuperado"] for d in out["dias"]),
                         **{k + "_medio": float(np.mean([d[k] for d in out["dias"]]))
                            for k in ("pivo_h", "bomba_h", "adia_pivo_h", "descarga_fora_ponta_h")},
                         "lat_media_s": float(np.mean(lat)) if lat else 0.0}
        saida.write_text(json.dumps(out), encoding="utf-8")
        d = out["dias"][-1]
        print(f"dia {i + 1}: R${d['custo']:.2f} pivo {d['pivo']} interv={d['n_intervencoes']} "
              f"soc>={SOC_PATAMAR:.0f}%={d['soc_ge_patamar_pct']:.0f}% fb={fb} ({time.time() - t0:.0f}s)", flush=True)
    print("RESUMO:", json.dumps(out["resumo"]), flush=True)


if __name__ == "__main__":
    main()
