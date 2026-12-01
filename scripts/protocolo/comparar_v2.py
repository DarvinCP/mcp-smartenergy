"""Compara, dia a dia, o MCP v2 com base, regras, agentes e MCP v1 (mesmos dias de teste).

Uso: python scripts/protocolo/comparar_v2.py [arquivo_v2=outputs/protocolo/v2_7d/mcp_v2_gpt-5.4-mini.json]
"""
import json
import sys

import numpy as np

from comum import ROOT, SAIDA_DIR

arq_v2 = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "outputs/protocolo/v2_7d/mcp_v2_gpt-5.4-mini.json")
R = json.loads((SAIDA_DIR / "controladores.json").read_text(encoding="utf-8"))
V1 = json.loads((SAIDA_DIR / "mcp_gpt-5.4-mini.json").read_text(encoding="utf-8"))["dias"]
V2d = json.loads(arq_v2.read_text(encoding="utf-8"))
V2 = V2d["dias"]
n = len(V2)
ag = [[R["agentes"][s][i] for s in R["agentes"]] for i in range(n)]


def m(lst, k):
    return float(np.mean([x[k] for x in lst]))


print(f"{n} dias de teste (a partir de 01/10)\n")
print("dia | Base | Regras | Agentes(5 seeds) | MCP v1 | MCP v2 | pivô v2")
for i in range(n):
    print(f"{i+1:3d} | {R['base'][i]['custo']:6.2f} | {R['regras'][i]['custo']:6.2f} | "
          f"{np.mean([a['custo'] for a in ag[i]]):6.2f} | {V1[i]['custo']:6.2f} | {V2[i]['custo']:6.2f} | {V2[i]['pivo']}")
print()
linhas = [("Custo R$/dia", "custo"), ("Import. ponta kWh", "import_ponta"), ("Exportação kWh", "exportacao"),
          ("Geração própria usada %", "autoconsumo_pct"), ("Horas SOC<15%", "viol_soc_h"), ("Decisão s/dia", "t_decisao_ms")]
cols = {"Base": R["base"][:n], "Regras": R["regras"][:n], "Agentes": [x for d in ag for x in d],
        "MCP v1": V1[:n], "MCP v2": V2}
print("média | " + " | ".join(cols))
for nome, k in linhas:
    vals = [m(c, k) / (1000 if k == "t_decisao_ms" else 1) for c in cols.values()]
    print(f"{nome} | " + " | ".join(f"{v:.2f}" for v in vals))
ro = V2d.get("resumo_operacional", {})
print("\nMCP v2 operacional:", {k: round(v, 1) if isinstance(v, float) else v for k, v in ro.items()})
