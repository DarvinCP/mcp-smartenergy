"""Pedidos do usuário que quebram regras operacionais do sistema.

O ambiente trata pivô (1 ciclo de 8 h por dia) e bomba (cronograma fixo de 8 h) como regras HARD. Um pedido do
usuário pode dispensá-las ("hoje não irrigamos", "só 2 h de bomba"), mas NUNCA em silêncio: o contrato é

    1. `conflitos_com_regras(pedido)` lista as regras do sistema que o pedido quebra (a interface mostra ao usuário);
    2. o usuário confirma que aceita quebrá-las -> `confirmado=True`;
    3. só então o `FazendaEnergyEnv(..., pedido=...)` aceita o pedido. Sem confirmação, levanta `ConfirmacaoNecessaria`.

Só regras operacionais/de agenda são dispensáveis. Regras físicas (limite da rede, SOC mínimo, perdas da bateria)
não têm exceção. O ambiente sem `pedido` se comporta exatamente como antes.
"""
from dataclasses import dataclass

from .config import BOMBA_HORAS_ON, CONFIG


class ConfirmacaoNecessaria(Exception):
    """O pedido quebra regras do sistema e o usuário ainda não confirmou."""

    def __init__(self, conflitos):
        self.conflitos = conflitos
        super().__init__("pedido exige confirmação do usuário: " + "; ".join(c["mensagem"] for c in conflitos))


@dataclass(frozen=True)
class PedidoUsuario:
    pivo_dispensado: bool = False          # não irrigar hoje: nenhum ciclo de pivô
    bomba_horas: frozenset | None = None   # horas em que a bomba pode ligar (None = cronograma fixo)
    confirmado: bool = False               # o usuário aceitou quebrar as regras listadas em conflitos


def bomba_horas_para(n):
    """Escolhe as n horas do cronograma fixo mais próximas do meio-dia (mais sol), para o pedido 'só n h de bomba'."""
    return frozenset(sorted(BOMBA_HORAS_ON, key=lambda h: (abs(h - 12), h))[:n])


def conflitos_com_regras(pedido):
    """Regras do sistema que o pedido quebra, para a interface pedir confirmação ao usuário."""
    out = []
    if pedido.pivo_dispensado:
        out.append({"regra": "R-PIVO",
                    "mensagem": f"o pivô deveria rodar 1 ciclo de {CONFIG['pivo_horas_alvo']} h por dia; o pedido dispensa o ciclo"})
    if pedido.bomba_horas is not None and set(pedido.bomba_horas) != set(BOMBA_HORAS_ON):
        out.append({"regra": "R-BOMBA",
                    "mensagem": f"a bomba segue cronograma fixo de {len(BOMBA_HORAS_ON)} h/dia; o pedido a limita a "
                                f"{len(pedido.bomba_horas)} h ({sorted(pedido.bomba_horas)})"})
    return out


def validar_pedido(pedido):
    """Devolve os conflitos; levanta ConfirmacaoNecessaria se houver conflito sem confirmação."""
    conflitos = conflitos_com_regras(pedido)
    if conflitos and not pedido.confirmado:
        raise ConfirmacaoNecessaria(conflitos)
    return conflitos
