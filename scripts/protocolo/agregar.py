"""Monta a Tabela II a partir de PROTOCOLO_SAIDA_DIR/*.json.

Agentes (e SA estocástico): média das sementes, desvio entre sementes.
Caso base, regras, SA determinístico e MCP: média e desvio entre os 92 dias.
Uso:  python scripts/protocolo/agregar.py
"""
import json
from collections import Counter

import numpy as np

from comum import SAIDA_DIR

K = ["custo", "irrigacao_ok", "import_ponta", "exportacao", "autoconsumo_pct",
     "nao_suprida_teto", "viol_soc_h", "t_decisao_ms"]


def media(dias):
    return {k: float(np.mean([d[k] for d in dias])) for k in K}


def desvio(dias):
    return {k: float(np.std([d[k] for d in dias])) for k in K}


def por_sementes(dic):
    ps = [media(d) for d in dic.values()]
    return ({k: float(np.mean([p[k] for p in ps])) for k in K},
            {k: float(np.std([p[k] for p in ps])) for k in K})


def main():
    R = json.loads((SAIDA_DIR / "controladores.json").read_text(encoding="utf-8"))
    cols = {"Caso base": (media(R["base"]), desvio(R["base"])),
            "Regras": (media(R["regras"]), desvio(R["regras"]))}
    sa_p = SAIDA_DIR / "sa.json"
    if sa_p.exists():
        SA = json.loads(sa_p.read_text(encoding="utf-8"))
        cols["Simulated Annealing"] = por_sementes(SA) if isinstance(SA, dict) else (media(SA), desvio(SA))
    cols["Agentes"] = por_sementes(R["agentes"])
    extras = []
    for arq in sorted(SAIDA_DIR.glob("mcp_*.json")):
        M = json.loads(arq.read_text(encoding="utf-8"))
        n = len(M["dias"])
        nome = f"MCP {M.get('versao', 'v1')} {M['modelo']}" + ("" if n == R["n_teste"] else f" ({n}/{R['n_teste']} dias)")
        cols[nome] = (media(M["dias"]), desvio(M["dias"]))
        ro = M.get("resumo_operacional", {})
        pivo = Counter(d.get("pivo", "?") for d in M["dias"]).most_common(1)
        extras.append(f"{nome}: fallbacks={ro.get('n_fallback')} | latência média={ro.get('latencia_ms_media', 0)/1000:.2f}s "
                      f"p95={ro.get('latencia_ms_p95', 0)/1000:.2f}s | tokens in={sum(d['tokens_in'] for d in M['dias'])} "
                      f"out={sum(d['tokens_out'] for d in M['dias'])} | pivô mais comum={pivo[0] if pivo else '-'}")

    base = cols["Caso base"][0]["custo"]
    regras = cols["Regras"][0]["custo"]

    def cel(c, k, casas):
        return f"{c[0][k]:.{casas}f} ({c[1][k]:.{casas}f})"

    linhas = [
        ("Custo diário, média (desvio) R$", lambda c: cel(c, "custo", 2)),
        ("Custo vs caso base (%)", lambda c: f"{100*(c[0]['custo']-base)/base:+.1f}%"),
        ("Custo vs regras (%)", lambda c: f"{100*(c[0]['custo']-regras)/regras:+.1f}%"),
        ("Irrigação atendida (% dos dias)", lambda c: f"{100*c[0]['irrigacao_ok']:.0f}%"),
        ("Importação na ponta (kWh/dia)", lambda c: cel(c, "import_ponta", 1)),
        ("Exportação (kWh/dia)", lambda c: cel(c, "exportacao", 1)),
        ("Geração própria usada no local (%)", lambda c: cel(c, "autoconsumo_pct", 1)),
        ("Energia não suprida pelo teto (kWh/dia)", lambda c: cel(c, "nao_suprida_teto", 1)),
        ("Tempo de decisão por dia (ms)", lambda c: f"{c[0]['t_decisao_ms']:.1f}"),
        ("Horas com SOC < 15% por dia", lambda c: f"{c[0]['viol_soc_h']:.3f}"),
    ]
    print(f"treino={R['n_treino']} dias | teste={R['n_teste']} dias | sementes={R['seeds']} x {R['n_ep']} episódios")
    if "melhor_episodio" in R:
        print("melhor episódio por semente:", R["melhor_episodio"])
    print()
    print("| Métrica | " + " | ".join(cols) + " |")
    print("|---|" + "---|" * len(cols))
    for nome, fn in linhas:
        print(f"| {nome} | " + " | ".join(fn(c) for c in cols.values()) + " |")
    print()
    for e in extras:
        print(e)


if __name__ == "__main__":
    main()
