"""Mostra o que o LLM faz em cada chamada, nas 3 primeiras horas do 1º dia de teste.

Uso: MCP_LLM_BASE_URL=... MCP_LLM_MODEL=... python scripts/protocolo/debug_hora.py
"""
import logging
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv = ["x", "1", os.environ["MCP_LLM_MODEL"]]
import braco_mcp
from comum import carregar_split
from smarty_energy.config import CONFIG
from smarty_energy.environment import FazendaEnergyEnv

for nome in ("httpx", "mcp", "mcp.server", "mcp.server.lowlevel.server"):
    logging.getLogger(nome).setLevel(logging.WARNING)

orig = braco_mcp.client.chat.completions.create


def espiar(**kw):
    t = time.time()
    r = orig(**kw)
    m = r.choices[0].message
    tools = [f"{c.function.name}({c.function.arguments})" for c in (m.tool_calls or [])]
    print(f"   chamada: {time.time()-t:5.1f}s | tokens saída={r.usage.completion_tokens if r.usage else '?'} "
          f"| tools={tools} | texto={(m.content or '')[:150]!r}", flush=True)
    return r


braco_mcp.client.chat.completions.create = espiar

_, teste, tarifa = carregar_split()
env = FazendaEnergyEnv(teste[0], tarifa, CONFIG)
est = env.reset(soc_inicial=CONFIG["soc_inicial_pct"])
for h in range(3):
    t = time.time()
    r = braco_mcp.decisor(est)
    print(f"HORA {h}: ações={r.acoes} erro={r.erro} ({time.time()-t:.0f}s)\n", flush=True)
    est, _, _, _ = env.step(*(r.acoes or (1, 0, 2)))
