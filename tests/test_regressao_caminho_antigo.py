"""Contrato de regressão do caminho antigo (D8 / R6 do design SA-semente).

Sem guia, sem semente e sem blocos, `treinar` e `avaliar_politica` devem
produzir exatamente o que produziam antes das mudanças do experimento. A
referência em `tests/golden/treino_caminho_antigo.json` foi congelada no commit
anterior à alteração de `training.py`, `agents.py` e `evaluation.py`.

`dias_selecao=val` fica fora desta comparação (mudança aprovada em D1): o teste
usa `dias_selecao=None`, como os chamadores antigos.

Para regerar a referência de propósito (só com decisão explícita, pois ela é
evidência de que o caminho antigo não mudou):

    .venv/bin/python -m tests.test_regressao_caminho_antigo --congelar
"""

import json
import sys
from pathlib import Path

import numpy as np

from smarty_energy.agents import AgenteQL, avaliar_politica
from smarty_energy.config import (
    CONFIG, N_ACOES_ARMAZENAMENTO, ajustar_decay,
)
from smarty_energy.training import treinar

GOLDEN = Path(__file__).parent / "golden" / "treino_caminho_antigo.json"
SEED = 1234
N_EP = 300


def _rodar(dias, tarifa) -> dict:
    """Treino curto determinístico + avaliação greedy, no caminho antigo."""
    np.random.seed(SEED)
    cfg = ajustar_decay(CONFIG, N_EP)
    agentes = {
        "armazenamento": AgenteQL(N_ACOES_ARMAZENAMENTO, "Armazenamento", cfg),
        "consumo": AgenteQL(8, "Consumo", cfg),
        "gerente": AgenteQL(3, "Gerente", cfg),
    }
    hist = treinar(dias, tarifa, agentes, cfg, log=lambda *a, **k: None)

    def escolher(env, est):
        s = env.discretizar(est)
        return (agentes["armazenamento"].agir(s, explorando=False),
                agentes["consumo"].agir(s, explorando=False),
                agentes["gerente"].agir(s, explorando=False))

    res = avaliar_politica(escolher, dias, tarifa, cfg=cfg, n_dias=len(dias),
                           propagar_soc=True)
    return {
        "rewards": [float(x) for x in hist["rewards"]],
        "custos": [float(x) for x in hist["custos"]],
        "epsilons": [float(x) for x in hist["epsilons"]],
        "best_ep": int(hist["best_ep"]),
        "best_custo_med": float(hist["best_custo_med"]),
        "soc_final_pct": float(hist["soc_final_pct"]),
        "custo_medio_dia_rs": float(res["custo_medio_dia_rs"]),
    }


def test_caminho_antigo_reproduz_referencia_congelada(dados_reais):
    dias, tarifa = dados_reais
    ref = json.loads(GOLDEN.read_text())
    atual = _rodar(dias, tarifa)

    assert atual["best_ep"] == ref["best_ep"]
    for chave in ("rewards", "custos", "epsilons"):
        assert len(atual[chave]) == len(ref[chave]) == N_EP
        assert np.allclose(atual[chave], ref[chave], rtol=1e-12, atol=0.0), chave
    for chave in ("best_custo_med", "soc_final_pct", "custo_medio_dia_rs"):
        assert atual[chave] == np.float64(ref[chave]) or np.isclose(
            atual[chave], ref[chave], rtol=1e-12, atol=0.0), chave


def _congelar() -> None:
    from smarty_energy import data_loader
    dias, tarifa = data_loader.carregar_dados()
    GOLDEN.parent.mkdir(exist_ok=True)
    GOLDEN.write_text(json.dumps(_rodar(dias, tarifa)))
    print(f"referência gravada em {GOLDEN}")


if __name__ == "__main__":
    if "--congelar" in sys.argv:
        _congelar()
