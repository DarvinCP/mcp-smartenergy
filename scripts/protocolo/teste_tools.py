"""Teste rápido: o modelo do endpoint devolve tool_calls?

Uso: MCP_LLM_BASE_URL=... MCP_LLM_MODEL=... python scripts/protocolo/teste_tools.py
"""
import os
import time

import openai

c = openai.OpenAI(base_url=os.environ["MCP_LLM_BASE_URL"], api_key=os.getenv("MCP_LLM_API_KEY", "local"))
t0 = time.time()
r = c.chat.completions.create(
    model=os.environ["MCP_LLM_MODEL"],
    messages=[{"role": "user", "content": "Quanto é 2 + 3? Use a ferramenta somar."}],
    tools=[{"type": "function", "function": {
        "name": "somar", "description": "Soma dois números",
        "parameters": {"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
                       "required": ["a", "b"]}}}],
)
m = r.choices[0].message
print(f"tempo: {time.time()-t0:.1f}s")
print("tool_calls:", [(t.function.name, t.function.arguments) for t in (m.tool_calls or [])])
print("texto:", (m.content or "")[:300])
