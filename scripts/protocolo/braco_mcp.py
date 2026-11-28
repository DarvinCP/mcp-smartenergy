"""Braço "LLM via MCP" no protocolo da Tabela II.

Um LLM da OpenAI decide as ações de cada hora lendo o estado e decidindo pelas tools
MCP do servidor de benchmark (`smarty_energy.mcp_server`: estado_atual / decidir_controle),
com servidor e cliente no mesmo processo. Usa o harness do projeto (PoliticaLLM +
evaluation.rodar_llm), com fallback heurístico contado em caso de erro.

Uso:  python scripts/protocolo/braco_mcp.py [n_dias=92] [modelo=gpt-5.4-mini]
Requer OPENAI_API_KEY no .env. Saída: outputs/protocolo/mcp_<modelo>.json
"""
import asyncio
import json
import sys
import threading
import time
from contextlib import AsyncExitStack

from comum import ROOT, SAIDA_DIR, carregar_split, metricas

import openai
from dotenv import dotenv_values
from mcp.shared.memory import create_connected_server_and_client_session

from smarty_energy import mcp_server
from smarty_energy.config import CONFIG
from smarty_energy.evaluation import rodar_llm
from smarty_energy.llm_policy import SYSTEM_PROMPT, PoliticaLLM, RespostaDecisor

N_DIAS = int(sys.argv[1]) if len(sys.argv) > 1 else 92
MODELO = sys.argv[2] if len(sys.argv) > 2 else "gpt-5.4-mini"

client = openai.OpenAI(api_key=dotenv_values(ROOT / ".env")["OPENAI_API_KEY"], timeout=60)

# Loop de eventos dedicado: mantém a sessão MCP aberta entre as decisões.
loop = asyncio.new_event_loop()
threading.Thread(target=loop.run_forever, daemon=True).start()
_stack = AsyncExitStack()
_sessao = None
_tools = None


async def _abrir():
    global _sessao, _tools
    srv = mcp_server.construir_servidor()
    _sessao = await _stack.enter_async_context(
        create_connected_server_and_client_session(srv._mcp_server))
    lista = (await _sessao.list_tools()).tools
    _tools = [{"type": "function", "function": {
        "name": t.name, "description": (t.description or "").strip(),
        "parameters": t.inputSchema or {"type": "object", "properties": {}}}} for t in lista]


asyncio.run_coroutine_threadsafe(_abrir(), loop).result(30)


async def _decidir_async() -> RespostaDecisor:
    msgs = [{"role": "system", "content": SYSTEM_PROMPT + " Primeiro leia o estado com a "
             "ferramenta estado_atual, depois chame decidir_controle."},
            {"role": "user", "content": "Decida as ações de controle para a hora atual."}]
    tin = tout = 0
    for _ in range(4):
        resp = await asyncio.to_thread(
            client.chat.completions.create, model=MODELO, messages=msgs, tools=_tools)
        if resp.usage:
            tin += resp.usage.prompt_tokens
            tout += resp.usage.completion_tokens
        msg = resp.choices[0].message
        msgs.append(msg.model_dump(exclude_none=True))
        if not msg.tool_calls:
            return RespostaDecisor(acoes=None, tokens_in=tin, tokens_out=tout, erro="sem_tool_call")
        for tc in msg.tool_calls:
            try:
                args = json.loads(tc.function.arguments or "{}")
                r = await _sessao.call_tool(tc.function.name, arguments=args)
                texto = "\n".join(getattr(c, "text", str(c)) for c in r.content)
                if r.isError:
                    texto = "erro: " + texto
            except Exception as e:  # noqa: BLE001 — devolve o erro ao modelo
                texto = f"erro: {type(e).__name__}: {e}"
            msgs.append({"role": "tool", "tool_call_id": tc.id, "content": texto})
            if tc.function.name == "decidir_controle" and not texto.startswith("erro"):
                d = mcp_server.ultima_decisao()
                return RespostaDecisor(acoes=(d["a_arm"], d["a_cons"], d["a_ger"]),
                                       tokens_in=tin, tokens_out=tout)
    return RespostaDecisor(acoes=None, tokens_in=tin, tokens_out=tout, erro="sem_decisao")


def decisor(est):
    mcp_server.definir_estado(est)
    return asyncio.run_coroutine_threadsafe(_decidir_async(), loop).result(120)


def main():
    _, teste, tarifa = carregar_split()
    dias = teste[:N_DIAS]
    pol = PoliticaLLM(decisor)
    soc = CONFIG["soc_inicial_pct"]
    SAIDA_DIR.mkdir(parents=True, exist_ok=True)
    saida = SAIDA_DIR / f"mcp_{MODELO}.json"
    out = {"modelo": MODELO, "n_dias": len(dias), "dias": []}
    for i, dia in enumerate(dias):
        n0 = len(pol.eventos)
        t0 = time.time()
        hist = rodar_llm(dia, tarifa, pol, soc)
        ev = pol.eventos[n0:]
        soc = hist[-1]["soc"]
        m = metricas(hist, tarifa, sum(e.latencia_ms for e in ev) / 1000)
        out["dias"].append({**m,
                            "fallbacks": sum(1 for e in ev if e.fallback),
                            "tokens_in": sum(e.tokens_in for e in ev),
                            "tokens_out": sum(e.tokens_out for e in ev)})
        out["resumo_operacional"] = pol.resumo_operacional()
        saida.write_text(json.dumps(out), encoding="utf-8")   # parcial a cada dia
        print(f"dia {i+1}/{len(dias)}: R${m['custo']:.2f}  fallbacks={out['dias'][-1]['fallbacks']}  "
              f"({time.time()-t0:.0f}s)", flush=True)
    print("operacional:", json.dumps(pol.resumo_operacional()), flush=True)


if __name__ == "__main__":
    main()
