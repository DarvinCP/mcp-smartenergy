"""Partes comuns do protocolo de avaliação (Tabela II).

Dados: FEMS FAZ-002, ano de 2025. Treino = jan–set (273 dias); teste = out–dez (92 dias).
Métricas por dia: custo, irrigação atendida, importação na ponta, exportação, geração
própria usada no local, energia não suprida pelo teto, horas com SOC baixo e tempo de decisão.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
SAIDA_DIR = ROOT / "outputs" / "protocolo"

import pandas as pd

from smarty_energy.config import CONFIG
from smarty_energy.metrics import metricas_dia

MESES_TESTE = (10, 11, 12)
MAQUINAS = ("pivo_kw_consumido", "captacao_kw_consumido", "sede_kw_consumido",
            "silo_kw_consumido", "secador_kw_consumido")


def carregar_split():
    """(treino, teste, tarifa) do FEMS FAZ-002 em 2025; teste = out–dez (92 dias)."""
    from smarty_energy.data_loader import _carregar_fems
    dias, tarifa = _carregar_fems(str(ROOT / "dados" / "fems_faz_002"), mes=0, id_fazenda="FAZ-002")
    mes = [pd.Timestamp(d["data"].iloc[0]).month for d in dias]
    treino = [d for d, m in zip(dias, mes) if m not in MESES_TESTE]
    teste = [d for d, m in zip(dias, mes) if m in MESES_TESTE]
    assert len(teste) == 92, f"esperava 92 dias de teste, veio {len(teste)}"
    return treino, teste, tarifa


def metricas(hist, tarifa, t_decisao_s):
    """Métricas de um dia simulado (24 passos de `env.historico`)."""
    m = metricas_dia(hist)
    # Demanda bruta das máquinas menos o que o teto deixou consumir.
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
