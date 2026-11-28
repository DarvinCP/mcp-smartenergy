"""Monta a Tabela II a partir de outputs/protocolo/*.json.

Agentes: média das 5 sementes, desvio entre sementes. Caso base, regras, MCP e SA
(uma execução cada): média e desvio entre os 92 dias.

SA* = recozimento simulado com previsão perfeita do dia (referência offline, ver
scripts/protocolo/braco_sa.py); o "tempo de decisão" dele é o tempo de otimização
do dia inteiro.

Uso:  python scripts/protocolo/agregar.py
"""
import json

import numpy as np

from comum import SAIDA_DIR

K = ["custo", "irrigacao_ok", "import_ponta", "exportacao", "autoconsumo_pct",
     "nao_suprida_teto", "viol_soc_h", "t_decisao_ms"]


def media(dias):
    return {k: float(np.mean([d[k] for d in dias])) for k in K}


def desvio(dias):
    return {k: float(np.std([d[k] for d in dias])) for k in K}


def main():
    R = json.loads((SAIDA_DIR / "controladores.json").read_text(encoding="utf-8"))
    cols = {"Caso base": (media(R["base"]), desvio(R["base"])),
            "Regras": (media(R["regras"]), desvio(R["regras"]))}
    ps = [media(d) for d in R["agentes"].values()]
    cols["Agentes"] = ({k: float(np.mean([p[k] for p in ps])) for k in K},
                       {k: float(np.std([p[k] for p in ps])) for k in K})
    for arq in sorted(SAIDA_DIR.glob("mcp_*.json")):
        M = json.loads(arq.read_text(encoding="utf-8"))
        n = len(M["dias"])
        nome = f"MCP {M['modelo']}" + ("" if n == R["n_teste"] else f" ({n}/{R['n_teste']} dias)")
        cols[nome] = (media(M["dias"]), desvio(M["dias"]))
    arq_sa = SAIDA_DIR / "sa.json"
    if arq_sa.exists():
        S = json.loads(arq_sa.read_text(encoding="utf-8"))
        n = len(S["dias"])
        nome = "SA*" + ("" if n == R["n_teste"] else f" ({n}/{R['n_teste']} dias)")
        cols[nome] = (media(S["dias"]), desvio(S["dias"]))

    base = cols["Caso base"][0]["custo"]

    def cel(c, k, casas):
        return f"{c[0][k]:.{casas}f} ({c[1][k]:.{casas}f})"

    linhas = [
        ("Custo diário, R$", lambda c: cel(c, "custo", 2)),
        ("Custo vs caso base (%)", lambda c: f"{100*(c[0]['custo']-base)/base:+.1f}%"),
        ("Irrigação atendida (% dos dias)", lambda c: f"{100*c[0]['irrigacao_ok']:.0f}%"),
        ("Importação na ponta (kWh/dia)", lambda c: cel(c, "import_ponta", 1)),
        ("Exportação (kWh/dia)", lambda c: cel(c, "exportacao", 1)),
        ("Geração própria usada no local (%)", lambda c: cel(c, "autoconsumo_pct", 1)),
        ("Energia não suprida pelo teto (kWh/dia)", lambda c: cel(c, "nao_suprida_teto", 1)),
        ("Tempo de decisão por dia (ms)", lambda c: f"{c[0]['t_decisao_ms']:.1f}"),
        ("Horas com SOC < 15% por dia", lambda c: f"{c[0]['viol_soc_h']:.3f}"),
    ]
    print(f"treino={R['n_treino']} dias | teste={R['n_teste']} dias | sementes={R['seeds']} x {R['n_ep']} episódios\n")
    print("| Métrica | " + " | ".join(cols) + " |")
    print("|---|" + "---|" * len(cols))
    for nome, fn in linhas:
        print(f"| {nome} | " + " | ".join(fn(c) for c in cols.values()) + " |")
    if any(c.startswith("SA*") for c in cols):
        print("\n* SA: otimização offline com previsão perfeita do dia; o tempo é o da busca"
              " do dia inteiro, não o de uma decisão horária.")


if __name__ == "__main__":
    main()
