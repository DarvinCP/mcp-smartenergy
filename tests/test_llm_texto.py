"""Recuperação da decisão que o modelo escreve como texto em vez de usar a tool call."""
from smarty_energy.llm_policy import extrair_acoes_texto


def test_extrai_chamada_simples():
    assert extrair_acoes_texto("decidir_controle(a_arm=1, a_cons=0, a_ger=2)") == (1, 0, 2)


def test_tolera_espacos_e_texto_em_volta():
    assert extrair_acoes_texto("Decisão:\n```\ndecidir_controle( a_arm = 3 , a_cons = 1 , a_ger = 0 )\n```") == (3, 1, 0)


def test_usa_a_ultima_ocorrencia():
    t = "decidir_controle(a_arm=1, a_cons=0, a_ger=2) ... corrigindo: decidir_controle(a_arm=0, a_cons=1, a_ger=2)"
    assert extrair_acoes_texto(t) == (0, 1, 2)


def test_rejeita_fora_do_espaco_de_acoes_ou_sem_chamada():
    assert extrair_acoes_texto("decidir_controle(a_arm=9, a_cons=0, a_ger=2)") is None
    assert extrair_acoes_texto("aprovo a proposta") is None
    assert extrair_acoes_texto(None) is None
