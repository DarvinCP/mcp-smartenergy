"""Partes comuns do protocolo de avaliação (Tabela II).

Dados: FEMS FAZ-002, ano de 2025. Treino = jan–set (273 dias); teste = out–dez (92 dias).
Saída: PROTOCOLO_SAIDA_DIR (padrão outputs/protocolo).
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
_saida = Path(os.getenv("PROTOCOLO_SAIDA_DIR", "outputs/protocolo"))
SAIDA_DIR = _saida if _saida.is_absolute() else ROOT / _saida

import pandas as pd

from smarty_energy.config import CONFIG
from smarty_energy.metrics import metricas_dia

MESES_TESTE = (10, 11, 12)
MAQUINAS = ("pivo_kw_consumido", "captacao_kw_consumido", "sede_kw_consumido",
            "silo_kw_consumido", "secador_kw_consumido")


def nome_arquivo(s: str) -> str:
    return s.replace("/", "_").replace(":", "_")


def carregar_split():
    """(treino, teste, tarifa) do FEMS FAZ-002 em 2025; teste = out–dez (92 dias)."""
    from smarty_energy.data_loader import _carregar_fems
    dias, tarifa = _carregar_fems(str(ROOT / "dados" / "fems_faz_002"), mes=0, id_fazenda="FAZ-002")
    mes = [pd.Timestamp(d["data"].iloc[0]).month for d in dias]
    treino = [d for d, m in zip(dias, mes) if m not in MESES_TESTE]
    teste = [d for d, m in zip(dias, mes) if m in MESES_TESTE]
    assert len(teste) == 92, f"esperava 92 dias de teste, veio {len(teste)}"
    return treino, teste, tarifa


SEED_SPLIT = 20251205
N_TESTE, N_VAL = 92, 30


def carregar_split_val():
    """(treino, val, teste, tarifa) do FEMS FAZ-002 em blocos de até 3 dias (R1, R16).

    243 treino / 30 validação / 92 teste, estratificados por mês, semente fixa. Cada
    dia leva a coluna `inicio_bloco`; o SOC reinicia em `soc_inicial_pct` em cada
    bloco (`smarty_energy.blocos.soc_inicial_do_dia`). Não altera `carregar_split`.
    """
    from smarty_energy.blocos import dividir_dias
    from smarty_energy.data_loader import _carregar_fems
    dias, tarifa = _carregar_fems(str(ROOT / "dados" / "fems_faz_002"), mes=0, id_fazenda="FAZ-002")
    treino, val, teste = dividir_dias(dias, N_TESTE, N_VAL, SEED_SPLIT)
    assert (len(treino), len(val), len(teste)) == (243, 30, 92), (len(treino), len(val), len(teste))
    datas = [set(str(pd.Timestamp(d["data"].iloc[0]).date()) for d in parte)
             for parte in (treino, val, teste)]
    assert not (datas[0] & datas[1] or datas[0] & datas[2] or datas[1] & datas[2]), "etapas não disjuntas"
    return treino, val, teste, tarifa


def split_protocolo():
    """(treino, teste, tarifa, dias_selecao, sufixo) conforme `PROTOCOLO_SPLIT`.

    'legado' (padrão): `carregar_split()` — treino jan–set, teste out–dez, seleção em
    `treino[::3]`, como nos resultados já gravados. 'blocos': `carregar_split_val()` com
    seleção na validação; `sufixo` = '_blocos' evita sobrescrever as saídas legadas.
    """
    modo = os.getenv("PROTOCOLO_SPLIT", "legado")
    if modo == "blocos":
        treino, val, teste, tarifa = carregar_split_val()
        return treino, teste, tarifa, val, "_blocos"
    if modo != "legado":
        raise ValueError(f"PROTOCOLO_SPLIT inválido: {modo!r} (use 'legado' ou 'blocos')")
    treino, teste, tarifa = carregar_split()
    return treino, teste, tarifa, treino[::3], ""


def metricas(hist, tarifa, t_decisao_s):
    """Métricas de um dia simulado (24 passos de env.historico)."""
    m = metricas_dia(hist)
    nao_suprida = sum(max(0.0, sum(h[k] for k in MAQUINAS) - h["consumo_kw"]) for h in hist)
    return {
        "custo": m["custo_total_r"],
        "irrigacao_ok": sum(1 for h in hist if h["pivo_kw_consumido"] > 1e-6) >= CONFIG["pivo_horas_alvo"],
        "import_ponta": sum(h["importacao"] for h in hist if tarifa[h["hora"]] > 0.9),
        "exportacao": m["energia_exportada"],
        "autoconsumo_pct": 100 * m["autoconsumo"],
        "nao_suprida_teto": nao_suprida,
        "viol_soc_h": m["violacoes_soc"],
        "t_decisao_ms": 1000 * t_decisao_s,
    }
