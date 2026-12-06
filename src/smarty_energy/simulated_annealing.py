"""Recozimento simulado (SA): referência offline com previsão perfeita.

Origem: `simulated_annealing.py` de Yuri (repositório YuriRes/Smart_Energy,
branch `sa-local`, commit 701ef5a), escrito como braço C3 do plano de testes. Este
módulo traz o núcleo do SA (pesos, recozimento, vizinhança, resfriamento) e o adapta
ao ambiente atual do mcp-smartenergy. A CLI, o relatório e a comparação estatística
do original ficam de fora; o braço do protocolo está em
`scripts/protocolo/braco_sa.py`.

O que é: um planejador que, conhecendo o dia inteiro de antemão (carga, geração e
tarifa), busca o melhor plano de 24 h × 3 ações. Não é implantável em tempo real;
mede quanto os controladores online perdem por decidir sem previsão.

Adaptações ao ambiente atual (marcadas com "ADAPTAÇÃO" no código):
  1. bateria com 6 ações (`N_ACOES_ARMAZENAMENTO`), não 3;
  2. `w_exportacao = 0`, porque o ambiente atual não remunera a exportação;
  3. o SOC inicial de cada dia pode vir do fim do dia anterior (`soc_inicial`),
     como no protocolo da Tabela II; o alvo terminal é `soc_alvo_final_pct`.
O ambiente (`environment.py`) e o `config.py` usados são os deste repositório, não
as versões locais da Spark.

Notas sobre o ambiente atual que tornam alguns termos inertes (mantidos para
fidelidade ao original): o pivô tem resgate às 16 h, então `deficit_pivo_h` é 0;
o throughput máximo (30 kWh = 1,25 ciclo) fica abaixo de `CICLOS_ALVO_MAX`, então
`excesso_ciclos` é 0; bomba e secador seguem cronograma fixo, então só o bit do pivô
de `a_cons` tem efeito.
"""
from __future__ import annotations

import math
import random
import time

from smarty_energy.blocos import soc_inicial_do_dia
from smarty_energy.config import N_ACOES_ARMAZENAMENTO


# ══════════════════════════════════════════════════════════════════════════
#  BLOCO 1 — PESOS DA FUNÇÃO DE ENERGIA           ◄── REVISAR AQUI
# ══════════════════════════════════════════════════════════════════════════
#
# E(x) = Σ w_i · componente_i(x)   →   minimizar
#
# Estes pesos são do SA e SÓ do SA. Não têm relação com os pesos do reward
# em `config.py` (w_custo, pen_soc, ...), que governam o treino do RL.
#
# Escala de referência (base sample_base.xlsx, 1 dia):
#   custo ≈ 110–125 R$   |   pico ≈ 25 kW   |   cortada ≈ 18 kWh
# Com os pesos abaixo a energia de um plano razoável fica na casa de 130–160.
# Regra prática: uma penalidade deve custar mais que o R$ que ela poderia
# economizar, senão o SA "compra" a violação.

PESOS_ENERGIA = {
    # ── Objetivo econômico ────────────────────────────────────────────────
    # Peso do custo de energia importada (R$/dia). É a âncora da escala:
    # deixe em 1.0 e calibre os demais em relação a ele.
    "w_custo": 1.0,

    # Pico de importação horária (kW). Proxy de demanda contratada: na tarifa
    # Azul o pico também é faturado, e achatá-lo é ganho real mesmo com o
    # mesmo kWh total. Suba para 1.0–2.0 se quiser priorizar peak shaving.
    "w_pico": 0.5,

    # Receita de exportação: Σ(exportacao × tarifa). Entra com sinal NEGATIVO
    # (é um bônus). 1.0 = compensação 1:1 com a tarifa cheia. Na prática a
    # injeção é remunerada abaixo da tarifa (TUSD Fio B) — 0.3–0.6 é mais
    # realista para o texto. Documente a escolha.
    #
    # ADAPTAÇÃO (mcp-smartenergy): no ambiente atual a exportação NÃO é
    # remunerada (custo_r = importação × tarifa). Peso zerado para que a
    # função de energia do SA não premie algo que o ambiente não paga.
    "w_exportacao": 0.0,

    # ── Segurança operacional (violações soft) ────────────────────────────
    # Horas com SoC abaixo de soc_min_pct (15 %). Máx. 24 → contribuição de
    # até 120. Alto de propósito: o plano nunca deve trocar segurança por R$.
    "w_soc_critico": 5.0,

    # Déficit de SoC no fim do dia, em pontos percentuais abaixo de
    # SOC_ALVO_FINAL. ESTE É O PESO MAIS IMPORTANTE DA FORMULAÇÃO.
    # Sem ele, o ótimo offline é trivial e desonesto: descarregar a bateria
    # até o mínimo na última hora do dia, porque a energia armazenada não
    # tem custo no horizonte de 24 h. O RL, treinado com SoC propagado entre
    # dias, não faz isso — comparar contra um SA sem este termo seria
    # comparar com um trapaceiro. Zere-o apenas para medir o limite inferior
    # "sem restrição terminal" (e diga isso no texto).
    "w_soc_final": 0.8,

    # Violação do limite do PCC (65,8 kW), por hora. O ambiente já satura a
    # potência, então isto pune o plano que *tentou* violar.
    "w_pcc": 8.0,

    # Horas em que o consumo bateu o teto do gerente. Bater o teto significa
    # demanda reprimida (o ambiente corta com min(consumo, teto)).
    "w_teto": 2.0,

    # ── Produção agrícola ─────────────────────────────────────────────────
    # kWh nominais não consumidos por corte de carga. É o preço de deixar de
    # produzir. Sem este termo o SA desliga tudo e "economiza" 100 %.
    # Referência: 0.3 significa que cortar 1 kWh precisa economizar mais de
    # R$ 0,30 para valer a pena — perto da tarifa fora-ponta (R$ 0,68),
    # portanto ainda permissivo. Suba para ~1.0 para tratar produção como
    # quase inviolável.
    "w_corte": 0.3,

    # Déficit da meta diária do secador (kWh abaixo de secador_meta_kwh).
    # O ambiente tem resgate automático, então isto é defensivo — mas é o
    # que impede o SA de explorar alguma brecha do resgate.
    "w_meta_secador": 10.0,

    # Horas faltantes do ciclo diário de irrigação (pivô).
    #
    # ⚠ FECHA UMA BRECHA REAL DO AMBIENTE — leia antes de mexer.
    # Em environment.py (linhas 150-165) o pivô só inicia sua janela de 8 h se
    # o agente pedir enquanto `hora + 8 <= 24`. Passando das 16 h, a condição
    # falha e o pivô simplesmente não roda no dia. Pior: durante a janela o
    # consumo é forçado a `pivo_nominal_kw` (8 kW), enquanto o corte é
    # contabilizado em `kwh_cortado` pela potência da base (~3 kW). Ou seja,
    # pular a irrigação evita ~64 kWh de consumo e paga penalidade sobre
    # apenas ~24 kWh.
    #
    # O resultado é um "almoço grátis": o ótimo do dia passa a ser nunca
    # irrigar. C0 e C1 não exploram isso porque suas regras pedem o pivô cedo;
    # o SA, sendo otimizador puro, encontra a brecha na primeira execução —
    # foi assim que ela apareceu. Sem este termo, o SA venceria os demais
    # braços deixando de produzir, o que invalidaria a comparação.
    #
    # Calibração: pular as 8 h economiza ≈ R$ 45/dia nesta base, ou ≈ R$ 5,6
    # por hora não irrigada. O peso precisa ficar acima disso para que o SA
    # prefira irrigar na melhor janela a não irrigar. 8.0 dá folga.
    # Só é cobrado em dias cuja base traz irrigação programada.
    # Zere para reproduzir a permissividade do ambiente (e reportar o efeito).
    "w_meta_pivo": 8.0,

    # ── Degradação do ativo ───────────────────────────────────────────────
    # Ciclos equivalentes acima de CICLOS_ALVO_MAX. Sem isso o SA cicla a
    # bateria ao máximo permitido todo dia para arbitrar centavos, o que
    # antecipa a troca do banco. Custo real ≈ (preço do banco / ciclos de
    # vida) por ciclo; 6.0 é um valor conservador para uma bateria de 24 kWh.
    "w_ciclos": 6.0,
}

# Alvo de SoC ao final do dia (%). Default = soc_inicial do config (50 %),
# ou seja: o plano deve devolver a bateria como a encontrou. É a condição
# que torna o plano diário sustentável e a comparação com o RL honesta.
SOC_ALVO_FINAL = None   # None → usa CONFIG["soc_alvo_final_pct"] (50 %)

# Ciclos equivalentes diários tolerados sem penalidade.
# O ambiente já limita o throughput a bat_throughput_max_kwh (48 kWh = 2
# ciclos numa bateria de 24 kWh); este alvo é a folga *econômica* dentro
# desse limite físico.
CICLOS_ALVO_MAX = 1.5


# ══════════════════════════════════════════════════════════════════════════
#  BLOCO 2 — PARÂMETROS DO RECOZIMENTO             ◄── AJUSTAR A CURVA AQUI
# ══════════════════════════════════════════════════════════════════════════

SA = {
    # ── Orçamento de busca ────────────────────────────────────────────────
    # Avaliações por dia = N_NIVEIS × L_CADEIA. Cada avaliação simula 24 h
    # (~0,2 ms). 400 × 60 = 24 mil avaliações/dia ≈ 7 s/dia ≈ 3,5 min no mês.
    "N_NIVEIS": 400,      # nº de patamares de temperatura
    "L_CADEIA": 60,       # iterações por patamar (comprimento da cadeia de Markov)

    # ── Temperatura inicial ───────────────────────────────────────────────
    # Automático: T0 = −ΔE̅_subida / ln(CHI_INICIAL), medido em
    # N_AMOSTRAS_T0 movimentos aleatórios a partir da solução inicial.
    "T0_AUTOMATICO": True,
    "CHI_INICIAL": 0.80,      # taxa de aceitação alvo no primeiro patamar
    "N_AMOSTRAS_T0": 400,
    "T0_MANUAL": 25.0,        # usado só se T0_AUTOMATICO = False

    # ── Temperatura final ─────────────────────────────────────────────────
    # Fração de T0 em que a busca é considerada congelada. Usada pelos
    # esquemas com alvo (exponencial_alvo, linear) e como critério de parada.
    "TF_FRACAO_T0": 1e-3,

    # ── Esquema de resfriamento ───────────────────────────────────────────
    # "geometrica" | "exponencial_alvo" | "linear" | "cauchy" |
    # "logaritmica" | "adaptativa"      (ver ESQUEMAS_RESFRIAMENTO)
    #
    # Default = "adaptativa". Na varredura em 400×60 sobre sample_base.xlsx
    # ela venceu com curva saudável (subida 71 % → 0,6 %):
    #
    #     adaptativa        E=107,85   R$ 83,70   71,2 % → 0,6 %   ← melhor
    #     exponencial_alvo  E=108,59   R$ 90,96   81,8 % → 2,6 %
    #     cauchy            E=109,25   R$ 92,32   32,4 % → 5,2 %
    #     geometrica        E=109,31   R$ 92,22   75,2 % → 0,1 %
    #     logaritmica       E=113,39   R$ 98,57   83,3 % → 67,5 %  (não congelou)
    #     linear            E=114,28   R$ 99,04   91,5 % → 89,9 %  (não congelou)
    #
    # Ressalva: essa varredura rodou em 2 dias da base de amostra. REFAÇA com
    # `--comparar-esquemas` na base mensal antes de fixar a escolha no texto.
    # Se preferir uma curva monotônica (mais fácil de defender por ser o
    # recozimento clássico, sem reaquecimento), use "exponencial_alvo" — ficou
    # 0,7 % atrás em energia e é o segundo melhor.
    "ESQUEMA": "adaptativa",
    "ALPHA_GEOMETRICA": 0.97,   # razão da PG; vale em "geometrica" e "adaptativa"

    # ── Reaquecimento (só no esquema "adaptativa") ────────────────────────
    "PACIENCIA_REAQUECIMENTO": 40,   # patamares sem melhora antes de reaquecer
    "FATOR_REAQUECIMENTO": 3.0,      # T ← T × fator (e volta para a melhor solução)
    # Teto de reaquecimentos. Sem ele a busca nunca congela: cada estagnação
    # puxa a temperatura de volta para cima e o fim da curva fica tão quente
    # quanto o começo — foi o que aconteceu na primeira versão deste arquivo.
    # Com o teto, o último trecho sempre esfria monotonicamente.
    "MAX_REAQUECIMENTOS": 3,

    # ── Parada antecipada ─────────────────────────────────────────────────
    # Encerra se passar tantos patamares sem melhorar a melhor energia.
    # None desliga (roda o orçamento inteiro). Mantenha bem acima de
    # PACIENCIA_REAQUECIMENTO, senão a busca morre antes de reaquecer.
    "PACIENCIA_PARADA": 120,

    # ── Intensificação ────────────────────────────────────────────────────
    # Volta a solução corrente para a melhor conhecida a cada N patamares
    # sem melhora (0 desliga). Diferente do reaquecimento: só reposiciona,
    # não mexe na temperatura.
    "RETORNO_AO_MELHOR": 40,

    # ── Perturbação ───────────────────────────────────────────────────────
    # Nº de operadores aplicados por movimento. Com adaptativa=True, o
    # movimento é largo quando quente e fica pontual quando frio — o SA
    # explora no começo e refina no fim.
    "PERTURBACAO_ADAPTATIVA": True,
    "MUTACOES_MAX": 4,      # nº máximo de operadores por movimento (quente)
    "BLOCO_MAX_HORAS": 6,   # comprimento máx. dos operadores de bloco
    "DESLOCAMENTO_MAX": 4,  # deslocamento circular máx., em horas

    # ── Multi-start ───────────────────────────────────────────────────────
    # Repetições independentes por dia; fica a melhor. >1 reduz a variância
    # entre execuções, ao custo linear de tempo.
    "N_REINICIOS": 2,

    # ── Solução inicial ───────────────────────────────────────────────────
    # "heuristico" — parte do plano do C1 (garante SA ≤ C1 por construção,
    #                pois o melhor é sempre memorizado). Recomendado.
    # "aleatorio"  — parte de um plano sorteado (mostra o poder da busca
    #                sozinha, sem herdar conhecimento de domínio).
    # "sem_agente" — parte do C0 (manter / não cortar / teto liberal).
    "INICIALIZACAO": "heuristico",

    # ── Espaço de ações ───────────────────────────────────────────────────
    # True remove o bit inerte da bomba de a_cons (ver docstring).
    "REDUZIR_ESPACO_CONSUMO": True,

    # ── Desempenho ────────────────────────────────────────────────────────
    # Pré-converte o dia para dicts, evitando o overhead do pandas no laço
    # (23× mais rápido; ver DiaRapido). A equivalência é conferida na
    # partida por `verificar_adaptador`. Desligue com --sem-atalho se
    # desconfiar do resultado — a busca é idêntica, só mais lenta.
    "USAR_ADAPTADOR": True,

    # ── Reprodutibilidade ─────────────────────────────────────────────────
    "SEMENTE": 42,
}

# Pesos de sorteio dos operadores de vizinhança. Só a proporção importa.
# Os três primeiros são temporais e carregam a maior parte do ganho:
# neste problema o dinheiro está em *quando* se consome, não em quanto.
PESOS_VIZINHANCA = {
    "pontual":        30,   # 1 hora, 1 dimensão, novo valor
    "bloco":          20,   # k horas consecutivas, 1 dimensão, mesmo valor
    "deslocar":       18,   # desloca a série de 1 dimensão em ±d horas (circular)
    "trocar":         18,   # troca os valores de 1 dimensão entre 2 horas
    "reverter_bloco":  8,   # inverte a ordem de um bloco de horas
    "hora_completa":   6,   # sorteia as 3 dimensões de 1 hora
}


# ══════════════════════════════════════════════════════════════════════════
#  BLOCO 3 — ESQUEMAS DE RESFRIAMENTO             ◄── A "CURVA"
# ══════════════════════════════════════════════════════════════════════════
#
# Cada função devolve a temperatura do patamar k (0-indexado), dados:
#   t0 : temperatura inicial       tf : temperatura final alvo
#   k  : índice do patamar         n  : total de patamares
#
# `adaptativa` não aparece aqui: ela usa "geometrica" como base e é tratada
# no laço principal, onde tem acesso ao histórico de estagnação.

def _resfr_geometrica(t0: float, tf: float, k: int, n: int, alpha: float) -> float:
    """PG clássica de Kirkpatrick: T_k = T0 · α^k.

    A mais usada. Com α fixo, a temperatura final depende de N_NIVEIS —
    se você mudar o orçamento, T_final muda junto. Use quando quiser
    controlar a *taxa* de resfriamento, não o ponto de chegada.
    """
    return t0 * (alpha ** k)


def _resfr_exponencial_alvo(t0: float, tf: float, k: int, n: int, alpha: float) -> float:
    """PG normalizada: T_k = T0 · (Tf/T0)^(k/(n−1)).

    Mesma forma da geométrica, mas atinge Tf exatamente no último patamar
    qualquer que seja o orçamento. É o default: torna a curva comparável
    entre execuções com N_NIVEIS diferentes.
    """
    if n <= 1:
        return tf
    return t0 * ((tf / t0) ** (k / (n - 1)))


def _resfr_linear(t0: float, tf: float, k: int, n: int, alpha: float) -> float:
    """T_k = T0 − (T0−Tf)·k/(n−1).

    Cai rápido demais no começo em relação à escala da energia: passa pouco
    tempo nas temperaturas médias, que é justamente onde a busca decide.
    Serve de contraste no texto.
    """
    if n <= 1:
        return tf
    return t0 - (t0 - tf) * (k / (n - 1))


def _resfr_cauchy(t0: float, tf: float, k: int, n: int, alpha: float) -> float:
    """Fast annealing (Szu & Hartley, 1987): T_k = T0 / (1+k).

    Decai como 1/k. Garante convergência com vizinhança de cauda pesada e é
    bem mais rápido que o logarítmico. Bom quando o orçamento é apertado.
    """
    return t0 / (1.0 + k)


def _resfr_logaritmica(t0: float, tf: float, k: int, n: int, alpha: float) -> float:
    """Boltzmann (Geman & Geman, 1984): T_k = T0 / ln(e + k).

    O único esquema com garantia teórica de encontrar o ótimo global — mas
    a garantia vale no limite k→∞, e o decaimento é tão lento que na prática
    o orçamento acaba antes. Inclua no texto como referência teórica, não
    como configuração de produção.
    """
    return t0 / math.log(math.e + k)


ESQUEMAS_RESFRIAMENTO = {
    "geometrica":       _resfr_geometrica,
    "exponencial_alvo": _resfr_exponencial_alvo,
    "linear":           _resfr_linear,
    "cauchy":           _resfr_cauchy,
    "logaritmica":      _resfr_logaritmica,
    "adaptativa":       _resfr_geometrica,   # base + reaquecimento no laço
}


# ══════════════════════════════════════════════════════════════════════════
#  BLOCO 4 — REPRESENTAÇÃO E VIZINHANÇA
# ══════════════════════════════════════════════════════════════════════════

N_HORAS = 24
DIM_ARM, DIM_CONS, DIM_GER = 0, 1, 2

# Valores válidos por dimensão. `_valores_consumo` é resolvido em tempo de
# execução porque depende de SA["REDUZIR_ESPACO_CONSUMO"].
# ADAPTAÇÃO (mcp-smartenergy): o ambiente atual tem 6 ações de bateria
# (0=carregar com solar, 1=manter, 2/3/4=descarregar 25/50/100 %, 5=carregar
# da rede). O SA original usava 3 (carregar/manter/descarregar).
_ACOES_ARM = tuple(range(N_ACOES_ARMAZENAMENTO))
_ACOES_GER = (0, 1, 2)
_ACOES_CONS_COMPLETO = (0, 1, 2, 3, 4, 5, 6, 7)
_ACOES_CONS_REDUZIDO = (0, 1)   # bits 1 (bomba) e 2 (secador) removidos: são inertes


def valores_por_dimensao() -> tuple[tuple[int, ...], ...]:
    """Domínio de cada uma das 3 dimensões da solução."""
    cons = _ACOES_CONS_REDUZIDO if SA["REDUZIR_ESPACO_CONSUMO"] else _ACOES_CONS_COMPLETO
    return (_ACOES_ARM, cons, _ACOES_GER)


def projetar(plano: list[list[int]]) -> list[list[int]]:
    """Ajusta um plano ao domínio corrente (usado nas soluções iniciais).

    Quando o espaço de consumo está reduzido, zera os bits da bomba e do
    secador. A energia não muda — o ambiente ignora esses bits —, é apenas
    normalização para que o plano inicial viva no mesmo domínio dos
    operadores.
    """
    if not SA["REDUZIR_ESPACO_CONSUMO"]:
        return plano
    for h in range(N_HORAS):
        plano[h][DIM_CONS] = plano[h][DIM_CONS] & ~6
    return plano


def plano_aleatorio(rng: random.Random) -> list[list[int]]:
    dom = valores_por_dimensao()
    return [[rng.choice(dom[d]) for d in range(3)] for _ in range(N_HORAS)]


def plano_do_historico(historico: list[dict]) -> list[list[int]]:
    """Extrai a matriz de ações efetivamente tomadas num histórico do env.

    Usado para o warm start: roda o C1 (ou o C0) uma vez e lê as ações que
    ele escolheu, transformando uma política em ponto de partida da busca.
    """
    return projetar([[int(h["a_arm"]), int(h["a_cons"]), int(h["a_ger"])]
                     for h in historico])


# ── Operadores de vizinhança ──────────────────────────────────────────────
# Todos alteram `plano` in-place e devolvem uma lista de (hora, dim, valor
# anterior) para permitir desfazer o movimento sem copiar a matriz inteira.
# Copiar 72 inteiros por iteração seria barato, mas o desfazer deixa o laço
# alocação-zero, o que importa quando são milhões de avaliações.

def _op_pontual(plano, rng, dom) -> list[tuple]:
    h = rng.randrange(N_HORAS)
    d = rng.randrange(3)
    antigo = plano[h][d]
    novo = rng.choice(dom[d])
    plano[h][d] = novo
    return [(h, d, antigo)]


def _op_bloco(plano, rng, dom) -> list[tuple]:
    d = rng.randrange(3)
    k = rng.randint(2, SA["BLOCO_MAX_HORAS"])
    ini = rng.randrange(N_HORAS)
    novo = rng.choice(dom[d])
    desfazer = []
    for i in range(k):
        h = (ini + i) % N_HORAS
        desfazer.append((h, d, plano[h][d]))
        plano[h][d] = novo
    return desfazer


def _op_deslocar(plano, rng, dom) -> list[tuple]:
    """Desloca circularmente a série de uma dimensão em ±d horas.

    É o operador de arbitragem tarifária: 'faça a mesma coisa, mais cedo /
    mais tarde'. Move o bloco de irrigação para fora do pico numa tacada,
    coisa que mutações pontuais só conseguem depois de muitas rejeições.
    """
    d = rng.randrange(3)
    passo = rng.randint(1, SA["DESLOCAMENTO_MAX"]) * rng.choice((-1, 1))
    antigos = [plano[h][d] for h in range(N_HORAS)]
    desfazer = [(h, d, antigos[h]) for h in range(N_HORAS)]
    for h in range(N_HORAS):
        plano[h][d] = antigos[(h - passo) % N_HORAS]
    return desfazer


def _op_trocar(plano, rng, dom) -> list[tuple]:
    """Troca os valores de uma dimensão entre duas horas.

    Preserva o multiconjunto de ações do dia e só as reordena no tempo —
    move consumo do pico para o vale sem alterar quanto se consome.
    """
    d = rng.randrange(3)
    h1 = rng.randrange(N_HORAS)
    h2 = rng.randrange(N_HORAS)
    if h1 == h2:
        return []
    desfazer = [(h1, d, plano[h1][d]), (h2, d, plano[h2][d])]
    plano[h1][d], plano[h2][d] = plano[h2][d], plano[h1][d]
    return desfazer


def _op_reverter_bloco(plano, rng, dom) -> list[tuple]:
    d = rng.randrange(3)
    k = rng.randint(2, SA["BLOCO_MAX_HORAS"])
    ini = rng.randrange(N_HORAS)
    horas = [(ini + i) % N_HORAS for i in range(k)]
    antigos = [plano[h][d] for h in horas]
    desfazer = [(h, d, v) for h, v in zip(horas, antigos)]
    for h, v in zip(horas, reversed(antigos)):
        plano[h][d] = v
    return desfazer


def _op_hora_completa(plano, rng, dom) -> list[tuple]:
    h = rng.randrange(N_HORAS)
    desfazer = [(h, d, plano[h][d]) for d in range(3)]
    for d in range(3):
        plano[h][d] = rng.choice(dom[d])
    return desfazer


_OPERADORES = {
    "pontual":        _op_pontual,
    "bloco":          _op_bloco,
    "deslocar":       _op_deslocar,
    "trocar":         _op_trocar,
    "reverter_bloco": _op_reverter_bloco,
    "hora_completa":  _op_hora_completa,
}


def perturbar(plano, rng, dom, n_movimentos: int) -> list[tuple]:
    """Aplica n operadores sorteados e devolve o log para desfazer.

    O log é percorrido ao contrário em `desfazer`, então operadores que se
    sobrepõem são revertidos na ordem certa.
    """
    nomes = list(PESOS_VIZINHANCA.keys())
    pesos = list(PESOS_VIZINHANCA.values())
    log: list[tuple] = []
    for _ in range(n_movimentos):
        nome = rng.choices(nomes, weights=pesos, k=1)[0]
        log.extend(_OPERADORES[nome](plano, rng, dom))
    return log


def desfazer(plano, log: list[tuple]) -> None:
    for h, d, v in reversed(log):
        plano[h][d] = v


# ══════════════════════════════════════════════════════════════════════════
#  BLOCO 5 — SIMULAÇÃO E FUNÇÃO DE ENERGIA
# ══════════════════════════════════════════════════════════════════════════

# ── Adaptador de dados: o gargalo do laço ─────────────────────────────────
#
# `FazendaEnergyEnv` lê a hora corrente com `self.dados.iloc[self.hora]` e
# depois faz ~12 acessos `r["coluna"]` por passo. Em pandas isso custa caro:
# 24 × 13 acessos a Series por avaliação. Medido nesta base, 5,0 ms por
# avaliação — dos quais ~4,8 ms é overhead do pandas, não física.
#
# O SA faz centenas de milhares de avaliações, então esse overhead é o
# orçamento inteiro. `DiaRapido` pré-converte o DataFrame do dia em uma
# lista de dicts UMA vez e expõe exatamente a interface que o ambiente usa
# (`.reset_index(drop=True)` e `.iloc[i]`), sem tocar em environment.py.
#
# Medição: 5,012 ms → 0,213 ms por avaliação (23× mais rápido), com
# históricos bit a bit idênticos. `verificar_adaptador()` confere essa
# equivalência em tempo de execução — não é otimização na fé.

class _LinhasIndexadas:
    """Emula `df.iloc` para acesso posicional por hora."""
    __slots__ = ("_linhas",)

    def __init__(self, linhas):
        self._linhas = linhas

    def __getitem__(self, i):
        return self._linhas[i]


class DiaRapido:
    """Visão somente-leitura de um dia, com a interface que o env consome."""
    __slots__ = ("iloc", "_df")

    def __init__(self, df):
        self._df = df
        self.iloc = _LinhasIndexadas([
            {k: (float(v) if k != "data" else v) for k, v in linha.items()}
            for linha in df.to_dict("records")
        ])

    def reset_index(self, drop=True):
        return self


def verificar_adaptador(dados_dia, tarifa_24h, cfg, rng) -> None:
    """Confere que DiaRapido produz o MESMO histórico que o DataFrame.

    Roda um plano aleatório nas duas representações e compara todos os
    campos horários mais o estado final. Levanta AssertionError na primeira
    divergência. Custa uma avaliação; roda uma vez, na partida.
    """
    from smarty_energy.environment import FazendaEnergyEnv

    plano = plano_aleatorio(rng)
    saidas = []
    for fonte in (dados_dia, DiaRapido(dados_dia)):
        env = FazendaEnergyEnv(fonte, tarifa_24h, cfg)
        env.reset()
        for h in range(N_HORAS):
            env.step(plano[h][DIM_ARM], plano[h][DIM_CONS], plano[h][DIM_GER])
        saidas.append((env.historico, env.soc, env.secador_kwh_ac))

    (h1, soc1, sec1), (h2, soc2, sec2) = saidas
    for i in range(N_HORAS):
        for chave, v1 in h1[i].items():
            v2 = h2[i][chave]
            iguais = (abs(v1 - v2) < 1e-12) if isinstance(v1, float) else (v1 == v2)
            assert iguais, (f"DiaRapido divergiu em h={i} campo={chave!r}: "
                            f"{v1!r} != {v2!r}")
    assert abs(soc1 - soc2) < 1e-12, "DiaRapido divergiu no SoC final"
    assert abs(sec1 - sec2) < 1e-12, "DiaRapido divergiu na meta do secador"


def rodar_plano(dados_dia, tarifa_24h, plano, cfg, soc_inicial=None):
    """Simula um dia sob um plano fixo. Espelha `evaluation.rodar_rl`.

    A única diferença é a origem das ações: ali vêm da Q-table, aqui da
    matriz `plano`. Ambiente, restrições e histórico são idênticos, o que
    mantém as métricas comparáveis entre os braços.

    Returns:
        (historico, env) — o env é devolvido para ler o estado final
        (soc, secador_kwh_ac, throughput) que não fica no histórico horário.
    """
    from smarty_energy.environment import FazendaEnergyEnv

    env = FazendaEnergyEnv(dados_dia, tarifa_24h, cfg)
    env.reset(soc_inicial=soc_inicial)
    for h in range(N_HORAS):
        _, _, done, _ = env.step(plano[h][DIM_ARM], plano[h][DIM_CONS], plano[h][DIM_GER])
        if done:
            break
    return env.historico, env


def contexto_dia(dados_dia) -> dict:
    """Fatos do dia que a energia precisa e o histórico não carrega.

    Calculado uma vez por dia e repassado a todas as avaliações.
    """
    linhas = [dados_dia.iloc[h] for h in range(N_HORAS)]
    return {
        "pivo_programado": any(float(r["pivo_kw"]) > 0.0 for r in linhas),
        "pivo_kwh_base": sum(float(r["pivo_kw"]) for r in linhas),
    }


def componentes_energia(historico, env, cfg, ctx: dict | None = None) -> dict:
    """Decompõe a energia de um plano nos seus termos, antes dos pesos.

    Separado de `energia_do_plano` de propósito: o relatório imprime esta
    decomposição para o melhor plano de cada dia, e é assim que se audita se
    um peso está dominando o sinal — o mesmo diagnóstico que motivou o
    rebalanceamento do reward do RL descrito no README.
    """
    from smarty_energy.config import TETOS_KW

    ctx = ctx or {}
    custo = sum(h["custo_r"] for h in historico)
    pico = max((h["importacao"] for h in historico), default=0.0)
    receita_export = sum(h["exportacao"] * h["tarifa"] for h in historico)

    soc_min = cfg["soc_min_pct"]
    n_soc_critico = sum(1 for h in historico if h["soc"] < soc_min)
    n_pcc = sum(1 for h in historico if h.get("pcc_violado"))
    # `teto_excedido` não é gravado no histórico; recomposto a partir do
    # consumo realizado e do teto que o gerente escolheu naquela hora
    # (mesma condição de environment.py: consumo >= teto × 0,99).
    n_teto = sum(1 for h in historico
                 if h["consumo_kw"] >= TETOS_KW[h["a_ger"]] * 0.99)

    kwh_cortado = sum(h["kwh_cortado"] for h in historico)

    alvo = (SOC_ALVO_FINAL if SOC_ALVO_FINAL is not None
            else cfg.get("soc_alvo_final_pct", cfg["soc_inicial_pct"]))
    deficit_soc_final = max(0.0, alvo - env.soc)

    deficit_secador = max(0.0, cfg["secador_meta_kwh"] - env.secador_kwh_ac)

    # Ciclo de irrigação: horas em que o pivô efetivamente consumiu. Só é
    # cobrado se a base programou irrigação naquele dia — caso contrário
    # exigir 8 h seria inventar demanda que não existe.
    horas_pivo = sum(1 for h in historico if h["pivo_kw_consumido"] > 0.0)
    deficit_pivo_h = (max(0, cfg["pivo_horas_alvo"] - horas_pivo)
                      if ctx.get("pivo_programado", False) else 0)

    cap = cfg["bateria_cap_kwh"]
    throughput = sum(h["bat_carga"] + h["bat_descarga"] for h in historico)
    ciclos = throughput / cap if cap > 0 else 0.0
    excesso_ciclos = max(0.0, ciclos - CICLOS_ALVO_MAX)

    return {
        "custo": custo,
        "pico": pico,
        "receita_export": receita_export,
        "n_soc_critico": n_soc_critico,
        "deficit_soc_final": deficit_soc_final,
        "n_pcc": n_pcc,
        "n_teto": n_teto,
        "kwh_cortado": kwh_cortado,
        "deficit_secador": deficit_secador,
        "deficit_pivo_h": deficit_pivo_h,
        "horas_pivo": horas_pivo,
        "ciclos": ciclos,
        "excesso_ciclos": excesso_ciclos,
        "soc_final": env.soc,
    }


def energia(comp: dict) -> float:
    """Combina os componentes com PESOS_ENERGIA. Menor é melhor."""
    w = PESOS_ENERGIA
    return (
        w["w_custo"]         * comp["custo"]
        + w["w_pico"]          * comp["pico"]
        + w["w_soc_critico"]   * comp["n_soc_critico"]
        + w["w_soc_final"]     * comp["deficit_soc_final"]
        + w["w_pcc"]           * comp["n_pcc"]
        + w["w_teto"]          * comp["n_teto"]
        + w["w_corte"]         * comp["kwh_cortado"]
        + w["w_meta_secador"]  * comp["deficit_secador"]
        + w["w_meta_pivo"]     * comp["deficit_pivo_h"]
        + w["w_ciclos"]        * comp["excesso_ciclos"]
        - w["w_exportacao"]    * comp["receita_export"]
    )


def energia_do_plano(dados_dia, tarifa_24h, plano, cfg, ctx=None) -> float:
    """Avaliação completa: simula o dia e devolve a energia escalar."""
    historico, env = rodar_plano(dados_dia, tarifa_24h, plano, cfg,
                                 (ctx or {}).get("soc_inicial"))
    return energia(componentes_energia(historico, env, cfg, ctx))


# ══════════════════════════════════════════════════════════════════════════
#  BLOCO 6 — NÚCLEO DO RECOZIMENTO SIMULADO
# ══════════════════════════════════════════════════════════════════════════

def calibrar_t0(dados_dia, tarifa_24h, plano_base, cfg, rng, dom, ctx) -> float:
    """Temperatura inicial pela taxa de aceitação alvo (Ben-Ameur, 2004).

    Amostra N_AMOSTRAS_T0 movimentos aleatórios a partir de `plano_base`,
    guarda os ΔE > 0 (movimentos de subida — os únicos que o Metropolis
    precisa decidir) e resolve, para a média deles:

        χ0 = exp(−ΔE̅ / T0)   →   T0 = −ΔE̅ / ln(χ0)

    Assim T0 se ajusta sozinho à escala da energia. Se você dobrar w_custo,
    T0 dobra junto e a curva continua com a mesma forma — por isso este
    caminho é preferível a fixar T0 na mão.
    """
    plano = [linha[:] for linha in plano_base]
    e_atual = energia_do_plano(dados_dia, tarifa_24h, plano, cfg, ctx)
    subidas = []
    for _ in range(SA["N_AMOSTRAS_T0"]):
        log = perturbar(plano, rng, dom, 1)
        e_novo = energia_do_plano(dados_dia, tarifa_24h, plano, cfg, ctx)
        d = e_novo - e_atual
        if d > 0:
            subidas.append(d)
        desfazer(plano, log)

    if not subidas:
        # Platô total (raro): cai no manual para não devolver T0 = 0.
        return SA["T0_MANUAL"]
    media = sum(subidas) / len(subidas)
    chi = min(max(SA["CHI_INICIAL"], 1e-6), 0.999999)
    return max(1e-9, -media / math.log(chi))


def recozer(dados_dia, tarifa_24h, cfg, rng, *, traco: list | None = None,
            id_dia: int = 0, soc_inicial: float | None = None) -> dict:
    """Recozimento simulado para UM dia. Devolve o melhor plano encontrado.

    Estrutura do laço (Metropolis com patamares):

        para cada patamar k de temperatura T_k:
            repita L_CADEIA vezes:
                x' ← perturba(x)
                ΔE ← E(x') − E(x)
                aceita se ΔE ≤ 0, ou com probabilidade exp(−ΔE/T_k)
            registra taxa de aceitação do patamar
            aplica reaquecimento / retorno ao melhor / parada, se configurado

    Args:
        traco : se fornecido, recebe uma linha por patamar
                (dia, nivel, T, energia_atual, melhor, taxa_aceitacao).

    Returns:
        dict com plano, energia, componentes, histórico e diagnóstico da curva.
    """
    dom = valores_por_dimensao()

    # Uma conversão por dia; todas as ~15 mil avaliações reusam a mesma.
    if SA["USAR_ADAPTADOR"] and not isinstance(dados_dia, DiaRapido):
        dados_dia = DiaRapido(dados_dia)
    ctx = contexto_dia(dados_dia)
    ctx["soc_inicial"] = soc_inicial   # ADAPTAÇÃO: SOC herdado do dia anterior

    # ── Solução inicial ───────────────────────────────────────────────────
    from smarty_energy.evaluation import rodar_heuristico, rodar_sem_agente

    modo = SA["INICIALIZACAO"]
    if modo == "heuristico":
        plano = plano_do_historico(rodar_heuristico(dados_dia, tarifa_24h, soc_inicial))
    elif modo == "sem_agente":
        plano = plano_do_historico(rodar_sem_agente(dados_dia, tarifa_24h, soc_inicial))
    elif modo == "aleatorio":
        plano = plano_aleatorio(rng)
    else:
        raise ValueError(f"INICIALIZACAO desconhecida: {modo!r}")

    # ── Temperaturas ──────────────────────────────────────────────────────
    t0 = (calibrar_t0(dados_dia, tarifa_24h, plano, cfg, rng, dom, ctx)
          if SA["T0_AUTOMATICO"] else SA["T0_MANUAL"])
    tf = t0 * SA["TF_FRACAO_T0"]
    n_niveis = SA["N_NIVEIS"]
    l_cadeia = SA["L_CADEIA"]
    esquema = SA["ESQUEMA"]
    func_t = ESQUEMAS_RESFRIAMENTO[esquema]
    alpha = SA["ALPHA_GEOMETRICA"]
    adaptativa = (esquema == "adaptativa")

    e_atual = energia_do_plano(dados_dia, tarifa_24h, plano, cfg, ctx)
    melhor_plano = [linha[:] for linha in plano]
    melhor_e = e_atual

    niveis_sem_melhora = 0
    n_reaquecimentos = 0
    n_avaliacoes = 0
    taxas = []          # aceitação total por patamar (inclui movimentos neutros)
    taxas_subida = []   # aceitação só dos movimentos de subida — o diagnóstico
    neutros = []        # fração de movimentos com ΔE = 0 (platôs do espaço)
    # No esquema adaptativo a temperatura é uma variável de estado (decai por
    # α a cada patamar e é multiplicada no reaquecimento), em vez de função
    # fechada de k — é o que permite reaquecer e voltar a esfriar a partir
    # dali. Nos demais esquemas, T depende só de k.
    temp_estado = t0

    for k in range(n_niveis):
        if adaptativa:
            if k > 0:
                temp_estado *= alpha
            temp = temp_estado
        else:
            temp = func_t(t0, tf, k, n_niveis, alpha)
        temp = max(temp, 1e-12)

        # Movimento largo quando quente, pontual quando frio.
        if SA["PERTURBACAO_ADAPTATIVA"]:
            frac = min(1.0, max(0.0, (temp - tf) / (t0 - tf))) if t0 > tf else 0.0
            n_mov = 1 + int(round(frac * (SA["MUTACOES_MAX"] - 1)))
        else:
            n_mov = 1

        aceitos = 0
        n_subida = 0          # movimentos com ΔE > 0 propostos neste patamar
        n_subida_ok = 0       # ...e aceitos pelo critério de Metropolis
        n_neutro = 0          # ΔE == 0 (platôs do espaço de ações)
        for _ in range(l_cadeia):
            log = perturbar(plano, rng, dom, n_mov)
            if not log:                       # operador degenerado (troca h1==h2)
                continue
            e_novo = energia_do_plano(dados_dia, tarifa_24h, plano, cfg, ctx)
            n_avaliacoes += 1
            delta = e_novo - e_atual

            # ── Critério de Metropolis ────────────────────────────────────
            if delta <= 0:
                aceita = True
                if delta > -1e-12:
                    n_neutro += 1
            else:
                n_subida += 1
                expoente = -delta / temp
                # Guarda contra underflow: exp(-745) já é 0.0 em float64.
                aceita = (expoente > -700.0) and (rng.random() < math.exp(expoente))
                if aceita:
                    n_subida_ok += 1

            if aceita:
                e_atual = e_novo
                aceitos += 1
                if e_atual < melhor_e - 1e-12:
                    melhor_e = e_atual
                    melhor_plano = [linha[:] for linha in plano]
                    niveis_sem_melhora = -1   # vira 0 no incremento do fim do nível
            else:
                desfazer(plano, log)

        taxa = aceitos / max(1, l_cadeia)
        # A taxa que interessa para calibrar a curva é a de SUBIDA: só ela
        # depende da temperatura. A taxa total fica alta até o fim porque
        # este espaço de ações tem muitos platôs (ΔE = 0) — trocar a ação do
        # gerente quando o consumo está longe do teto, por exemplo, não muda
        # nada. Movimento neutro é sempre aceito, em qualquer temperatura.
        taxa_subida = n_subida_ok / n_subida if n_subida else 0.0
        taxas.append(taxa)
        taxas_subida.append(taxa_subida)
        neutros.append(n_neutro / max(1, l_cadeia))
        niveis_sem_melhora += 1

        if traco is not None:
            traco.append({
                "dia": id_dia, "nivel": k, "temperatura": temp,
                "energia_atual": e_atual, "melhor_energia": melhor_e,
                "taxa_aceitacao": taxa, "taxa_subida": taxa_subida,
                "fracao_neutros": n_neutro / max(1, l_cadeia),
                "n_movimentos": n_mov,
            })

        # ── Reaquecimento (só no esquema adaptativa) ──────────────────────
        # Sobe a temperatura corrente e volta para a melhor solução; a partir
        # do próximo patamar o decaimento geométrico recomeça daí. O teto em
        # T0 impede que reaquecimentos sucessivos façam a busca escapar para
        # cima e nunca mais congelar.
        if (adaptativa
                and niveis_sem_melhora >= SA["PACIENCIA_REAQUECIMENTO"]
                and n_reaquecimentos < SA["MAX_REAQUECIMENTOS"]):
            temp_estado = min(t0, temp_estado * SA["FATOR_REAQUECIMENTO"])
            plano = [linha[:] for linha in melhor_plano]
            e_atual = melhor_e
            niveis_sem_melhora = 0
            n_reaquecimentos += 1
            continue

        # ── Intensificação: volta para a melhor solução conhecida ─────────
        ret = SA["RETORNO_AO_MELHOR"]
        if ret and niveis_sem_melhora > 0 and niveis_sem_melhora % ret == 0:
            plano = [linha[:] for linha in melhor_plano]
            e_atual = melhor_e

        # ── Parada antecipada ─────────────────────────────────────────────
        pac = SA["PACIENCIA_PARADA"]
        if pac is not None and niveis_sem_melhora >= pac:
            break

    historico, env = rodar_plano(dados_dia, tarifa_24h, melhor_plano, cfg, soc_inicial)
    return {
        "plano": melhor_plano,
        "energia": melhor_e,
        "componentes": componentes_energia(historico, env, cfg, ctx),
        "historico": historico,
        "diagnostico": {
            "t0": t0, "tf": tf, "esquema": esquema,
            "niveis_executados": len(taxas),
            "n_avaliacoes": n_avaliacoes,
            "n_reaquecimentos": n_reaquecimentos,
            "taxa_total_media": _media(taxas),
            "fracao_neutros": _media(neutros),
            # Diagnóstico da curva — sempre sobre a aceitação de SUBIDA.
            "subida_inicial": taxas_subida[0] if taxas_subida else 0.0,
            "subida_final": taxas_subida[-1] if taxas_subida else 0.0,
            "subida_primeiro_quarto": _media(_quarto(taxas_subida, "ini")),
            "subida_ultimo_quarto": _media(_quarto(taxas_subida, "fim")),
        },
    }


def _media(xs) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _quarto(xs, qual: str):
    """Primeiro ou último quarto de uma série (mín. 1 elemento)."""
    if not xs:
        return []
    k = max(1, len(xs) // 4)
    return xs[:k] if qual == "ini" else xs[-k:]


def otimizar_dias(dias, tarifa_24h, cfg, *, propagar_soc: bool = True,
                  soc_inicial: float | None = None, primeiro_indice: int = 0,
                  verbose: bool = True) -> list[dict]:
    """Roda o SA em cada dia, em ordem, com multi-start por dia.

    ADAPTAÇÃO: com `propagar_soc=True` (protocolo da Tabela II) o dia d começa
    no SOC em que o plano escolhido do dia d−1 terminou. O original começava
    todo dia em `soc_inicial_pct`.

    A semente do dia é `SA["SEMENTE"] + 1000 × índice`, com o índice contado a
    partir de `primeiro_indice` (para rodar uma sequência longa em partes e obter
    o mesmo resultado). Cada resultado ganha `soc_inicial` e `t_otimizacao_s`.
    """
    resultados = []
    soc = soc_inicial
    t_ini = time.perf_counter()
    for i, dia in enumerate(dias):
        if propagar_soc:
            soc = soc_inicial_do_dia(dia, soc, cfg["soc_inicial_pct"])
        rng = random.Random(SA["SEMENTE"] + (primeiro_indice + i) * 1000)
        t0 = time.perf_counter()
        melhor = None
        for _ in range(max(1, SA["N_REINICIOS"])):
            res = recozer(dia, tarifa_24h, cfg, rng, id_dia=primeiro_indice + i,
                          soc_inicial=soc)
            if melhor is None or res["energia"] < melhor["energia"]:
                melhor = res
        melhor["soc_inicial"] = soc if soc is not None else cfg["soc_inicial_pct"]
        melhor["t_otimizacao_s"] = time.perf_counter() - t0
        resultados.append(melhor)
        if propagar_soc:
            soc = melhor["historico"][-1]["soc"]
        if verbose:
            c, d = melhor["componentes"], melhor["diagnostico"]
            data = dia["data"].iloc[0].strftime("%d/%m")
            print(f"  dia {i+1:>2}/{len(dias)} ({data})  E={melhor['energia']:>8.2f}  "
                  f"R${c['custo']:>7.2f}  SoC {melhor['soc_inicial']:>5.1f}→{c['soc_final']:>5.1f}%  "
                  f"subida {d['subida_primeiro_quarto']*100:>4.0f}%→{d['subida_ultimo_quarto']*100:>4.1f}%  "
                  f"{melhor['t_otimizacao_s']:.1f}s", flush=True)
    if verbose:
        print(f"\n  SA concluído em {time.perf_counter() - t_ini:.1f} s", flush=True)
    return resultados
