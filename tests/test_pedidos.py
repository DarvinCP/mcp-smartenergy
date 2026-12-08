"""Pedidos do usuário que dispensam regras operacionais (R-PIVO / R-BOMBA): exigem confirmação e são opt-in."""
import pytest

from smarty_energy.config import BOMBA_HORAS_ON, CONFIG
from smarty_energy.environment import FazendaEnergyEnv
from smarty_energy.pedidos import (
    ConfirmacaoNecessaria, PedidoUsuario, bomba_horas_para, conflitos_com_regras, validar_pedido,
)


def _rodar(dia, tarifa, pedido=None, a_cons=1):
    env = FazendaEnergyEnv(dia, tarifa, CONFIG, pedido=pedido)
    env.reset()
    for _ in range(24):
        env.step(a_arm=1, a_cons=a_cons, a_ger=2)
    return env.historico


def test_sem_pedido_pivo_e_bomba_seguem_as_regras(dia_fake, tarifa_fake):
    H = _rodar(dia_fake, tarifa_fake)
    assert sum(h["pivo_kw_consumido"] > 0 for h in H) == CONFIG["pivo_horas_alvo"]   # rescue força o ciclo
    assert {h["hora"] for h in H if h["captacao_kw_consumido"] > 0} == set(BOMBA_HORAS_ON)


def test_pedido_sem_confirmacao_levanta(dia_fake, tarifa_fake):
    with pytest.raises(ConfirmacaoNecessaria) as exc:
        FazendaEnergyEnv(dia_fake, tarifa_fake, CONFIG, pedido=PedidoUsuario(pivo_dispensado=True))
    assert [c["regra"] for c in exc.value.conflitos] == ["R-PIVO"]


def test_conflitos_listam_as_regras_quebradas():
    p = PedidoUsuario(pivo_dispensado=True, bomba_horas=bomba_horas_para(2))
    assert [c["regra"] for c in conflitos_com_regras(p)] == ["R-PIVO", "R-BOMBA"]
    assert conflitos_com_regras(PedidoUsuario(bomba_horas=frozenset(BOMBA_HORAS_ON))) == []
    assert validar_pedido(PedidoUsuario()) == []        # pedido vazio não conflita nem precisa confirmar


def test_pedido_confirmado_dispensa_pivo_e_limita_bomba(dia_fake, tarifa_fake):
    horas = bomba_horas_para(2)
    assert horas == {9, 10}
    H = _rodar(dia_fake, tarifa_fake, PedidoUsuario(pivo_dispensado=True, bomba_horas=horas, confirmado=True), a_cons=0)
    assert not any(h["pivo_kw_consumido"] > 0 for h in H)            # mesmo liberando o pivô, nenhum ciclo roda
    assert {h["hora"] for h in H if h["captacao_kw_consumido"] > 0} == set(horas)
