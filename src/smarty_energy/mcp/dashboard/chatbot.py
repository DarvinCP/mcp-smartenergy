"""Chatbot de perguntas e respostas sobre a fazenda e os treinos (tool-use).

Reusa como "tools" da Anthropic as MESMAS ferramentas MCP de leitura/avaliação
que o resto do dashboard já consome via `mcp_client.call_tool` — nenhuma
métrica é calculada aqui, o LLM só escolhe qual ferramenta chamar e monta a
resposta em cima do resultado real devolvido pelo servidor.

Deliberadamente NÃO expõe tools de escrita/mutação (train_agents,
configure_agents, configure_reward_weights, reset_environment,
step_environment, save_qtables, load_qtables, select_day, run_episode) — o
chatbot só responde perguntas, não deveria ser um jeito indireto de mexer no
estado do servidor. Ações continuam exclusivamente pela sidebar/páginas do
dashboard.
"""

from __future__ import annotations

import json

from .mcp_client import MCPServerError, call_tool

# ── Backend padrão: Gemini (gratuito, com limite de taxa) ───────────────────
# Autentica com GEMINI_API_KEY (aistudio.google.com/apikey). Usa o endpoint
# do Gemini compatível com a API da OpenAI, então reaproveita o mesmo client
# `openai.OpenAI(...)` e o mesmo loop de tool-use — só troca base_url/modelo.
#
# Antes usávamos o GitHub Models (models.github.ai) como backend gratuito,
# mas o serviço foi definitivamente desativado pela GitHub em 30/07/2026.
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
MODELOS_GEMINI = [
    "gemini-2.5-flash",
    "gemini-2.0-flash",
]
MODELO_PADRAO_GEMINI = MODELOS_GEMINI[0]

# ── Backend alternativo: OpenAI direto (pago por token) ─────────────────────
# Autentica com OPENAI_API_KEY (platform.openai.com/api-keys).
MODELOS_OPENAI = [
    "gpt-5.4-mini",
    "gpt-4o-mini",
    "gpt-4.1-mini",
]
MODELO_PADRAO_OPENAI = MODELOS_OPENAI[0]


def _limite_tokens(model: str, n: int = 1024) -> dict:
    """Parâmetro de limite de saída aceito pelo modelo.

    Modelos de raciocínio (o1/o3/o4 e GPT-5) rejeitam `max_tokens` e exigem
    `max_completion_tokens`, que também conta os tokens de raciocínio — por isso
    o teto é maior, senão a resposta visível sai vazia.
    """
    if model.startswith(("o1", "o3", "o4", "gpt-5")):
        return {"max_completion_tokens": n * 4}
    return {"max_tokens": n}

# ── Backend alternativo: Anthropic direto (pago por token) ──────────────────
MODELOS_ANTHROPIC = ["claude-haiku-4-5-20251001", "claude-sonnet-5"]
MODELO_PADRAO_ANTHROPIC = MODELOS_ANTHROPIC[0]

# Mantido por compatibilidade com código antigo que importava MODELO_PADRAO.
MODELO_PADRAO = MODELO_PADRAO_ANTHROPIC

_AGENTE_ENUM = ["iql_eval", "iql_eval_cmp", "heuristico", "sem_agente"]
_AGENTE_DESC = (
    "Qual avaliação consultar: 'iql_eval' (última avaliação do RL via "
    "evaluate_agents), 'iql_eval_cmp'/'heuristico'/'sem_agente' (as três "
    "pontas da última chamada de compare_strategies)."
)

# ── Catálogo de ferramentas expostas ao LLM (subconjunto SÓ-LEITURA do MCP) ──
TOOLS = [
    {
        "name": "get_dataset_info",
        "description": "Metadados do dataset da fazenda: id, número de dias, período coberto, tarifa min/max, horas de pico.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "describe_schema",
        "description": "Esquema completo do sistema: estados observáveis, espaço de ações dos 3 agentes, restrições HARD (pivô, bomba, secador, sede, PCC, bateria), fórmula do reward e tarifa.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "health_report",
        "description": "Veredito consolidado: cobertura das 3 Q-tables, TD-error, sumário do último treino, avaliação atual, comparação com baselines e alertas automáticos (cobertura baixa, não convergiu, sem treino, etc). Ponto de partida ideal para perguntas gerais sobre 'como está indo o treino'.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_training_metrics",
        "description": "Métricas do último treino: reward/custo/epsilon por episódio (série completa) + info resumida dos 3 agentes.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_learning_curve",
        "description": "Curva de aprendizado (reward e custo por episódio) com média móvel, para descrever convergência ao longo do treino.",
        "input_schema": {
            "type": "object",
            "properties": {
                "janela_media_movel": {
                    "type": "integer",
                    "description": "Tamanho da janela da média móvel (padrão 20).",
                }
            },
        },
    },
    {
        "name": "get_qtables_info",
        "description": "Estatísticas atuais das 3 Q-tables: estados visitados, epsilon, número de updates, TD-error recente.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_td_error_series",
        "description": "Série completa (até 5000 pontos) de TD-error de um agente — usada para avaliar convergência em detalhe.",
        "input_schema": {
            "type": "object",
            "properties": {
                "agente": {
                    "type": "string",
                    "enum": ["armazenamento", "consumo", "gerente"],
                    "description": "Qual dos 3 agentes IQL.",
                }
            },
        },
    },
    {
        "name": "evaluate_agents",
        "description": "Roda a política RL ATUAL (greedy, sem exploração) nos dias pedidos e mede custo/rede/violações. Use para responder 'quanto custa a política atual' — isso executa uma avaliação nova, não é um número fixo.",
        "input_schema": {
            "type": "object",
            "properties": {
                "n_dias": {"type": "integer", "description": "Quantos dias do dataset avaliar (padrão 30)."},
                "propagar_soc": {"type": "boolean", "description": "Propagar o SOC da bateria entre dias (padrão true, mais realista)."},
            },
        },
    },
    {
        "name": "compare_strategies",
        "description": "Roda RL, Heurístico e Sem-Agente nos MESMOS dias e compara custo/rede/violações/reward, incluindo % de economia. Use para qualquer pergunta de comparação ou 'quanto o RL economiza'.",
        "input_schema": {
            "type": "object",
            "properties": {
                "n_dias": {"type": "integer", "description": "Quantos dias do dataset comparar (padrão 30)."},
                "propagar_soc": {"type": "boolean", "description": "Propagar o SOC da bateria entre dias (padrão true)."},
            },
        },
    },
    {
        "name": "get_eval_metrics",
        "description": "Métricas resumidas de uma avaliação JÁ RODADA (não roda nada novo — se a chave pedida ainda não foi avaliada, devolve aviso vazio).",
        "input_schema": {
            "type": "object",
            "properties": {"agente": {"type": "string", "enum": _AGENTE_ENUM, "description": _AGENTE_DESC}},
        },
    },
    {
        "name": "get_peak_offpeak_stats",
        "description": "Consumo e custo separados por período tarifário (pico 18-21h vs fora-pico), por carga — de uma avaliação já rodada.",
        "input_schema": {
            "type": "object",
            "properties": {"agente": {"type": "string", "enum": _AGENTE_ENUM, "description": _AGENTE_DESC}},
        },
    },
    {
        "name": "get_stats_por_cenario",
        "description": "Reward/custo médio por cenário climático (nublado, ensolarado, alto consumo, equilibrado) — de uma avaliação já rodada.",
        "input_schema": {
            "type": "object",
            "properties": {"agente": {"type": "string", "enum": _AGENTE_ENUM, "description": _AGENTE_DESC}},
        },
    },
    {
        "name": "get_hourly_violations",
        "description": "Violações (SOC crítico, PCC, teto excedido) agregadas por hora do dia (0-23) — de uma avaliação já rodada. Útil para achar em que horário a política falha mais.",
        "input_schema": {
            "type": "object",
            "properties": {"agente": {"type": "string", "enum": _AGENTE_ENUM, "description": _AGENTE_DESC}},
        },
    },
    {
        "name": "get_equipment_stats",
        "description": "KPIs por equipamento (pivô, bomba/captação, secador, sede, silo): kWh total e médio/dia, horas ligada, % em pico, custo — de uma avaliação já rodada.",
        "input_schema": {
            "type": "object",
            "properties": {"agente": {"type": "string", "enum": _AGENTE_ENUM, "description": _AGENTE_DESC}},
        },
    },
    {
        "name": "get_equipment_hourly",
        "description": "Uso médio por hora do dia (0-23) de cada equipamento em kW, incluindo bateria/rede/geração — de uma avaliação já rodada.",
        "input_schema": {
            "type": "object",
            "properties": {"agente": {"type": "string", "enum": _AGENTE_ENUM, "description": _AGENTE_DESC}},
        },
    },
    {
        "name": "identify_scenarios",
        "description": "Identifica, no dataset, o dia mais nublado, o mais ensolarado e o de maior consumo relativo.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_financeiro_state",
        "description": "Estado atual do saldo de créditos de energia e do índice de estresse financeiro do ambiente.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_current_state",
        "description": "Estado contínuo do dia/hora atualmente selecionado no ambiente (SOC, geração solar/eólica, tarifa vigente).",
        "input_schema": {"type": "object", "properties": {}},
    },
]

SYSTEM_PROMPT = (
    "Você é um assistente que responde perguntas em português sobre a fazenda "
    "simulada (geração solar/eólica, bateria de 24 kWh, cargas: pivô de "
    "irrigação, bomba de captação, secador, sede administrativa, silo) e "
    "sobre os treinos de Reinforcement Learning (Q-Learning cooperativo com "
    "3 agentes independentes) rodados no servidor MCP SmartEnergy.\n\n"
    "REGRAS ESTRITAS:\n"
    "1. Todo número que aparecer na sua resposta (custo, kWh, %, episódios, "
    "cobertura, TD-error, etc.) TEM que vir de uma chamada de ferramenta feita "
    "nesta conversa. Nunca invente, estime ou lembre de memória um valor "
    "numérico sobre este sistema específico.\n"
    "2. Se a pergunta depender de algo que ainda não foi rodado (ex.: nenhum "
    "treino, nenhuma avaliação), chame a ferramenta correspondente para "
    "verificar; se vier vazio, diga isso claramente e sugira a ação concreta "
    "que falta (ex.: 'treine primeiro pela sidebar' ou 'chame "
    "compare_strategies').\n"
    "3. Você só tem ferramentas de LEITURA e AVALIAÇÃO — não pode treinar, "
    "mudar hiperparâmetros/pesos do reward, nem salvar/carregar nada. Se "
    "pedirem uma ação assim, explique que isso precisa ser feito pela sidebar "
    "do dashboard, você não tem essa ferramenta.\n"
    "4. Seja direto: responda com os números concretos e uma frase de "
    "contexto, sem enrolação. Prefira citar valores exatos (ex.: 'R$62,43/dia') "
    "a descrições vagas ('um valor baixo')."
)


def _executar_tool(nome: str, args: dict) -> dict:
    try:
        return call_tool(nome, **(args or {}))
    except MCPServerError as e:
        return {"erro": str(e)}
    except Exception as e:  # noqa: BLE001 — qualquer falha vira um erro visível pro LLM, não uma exceção que derruba o chat
        return {"erro": f"{type(e).__name__}: {e}"}


def perguntar_anthropic(
    client,
    model: str,
    historico: list[dict],
    pergunta: str,
    *,
    max_turns: int = 6,
) -> tuple[str, list[dict], list[dict]]:
    """Roda o loop de tool-use na API da Anthropic e devolve (resposta_texto, historico_novo, chamadas).

    `historico` é a lista de mensagens no formato da API Anthropic (guardada
    pela página do dashboard em `st.session_state` entre perguntas, para dar
    memória de conversa). `chamadas` é a lista de ferramentas chamadas NESTA
    pergunta, para exibir na UI como trilha de auditoria.
    """
    mensagens = list(historico) + [{"role": "user", "content": pergunta}]
    chamadas: list[dict] = []

    for _ in range(max_turns):
        resp = client.messages.create(
            model=model,
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=mensagens,
        )
        mensagens.append({"role": "assistant", "content": resp.content})

        blocos_tool = [b for b in resp.content if getattr(b, "type", "") == "tool_use"]
        if not blocos_tool:
            texto = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
            return texto or "(sem resposta em texto)", mensagens, chamadas

        resultados = []
        for bloco in blocos_tool:
            resultado = _executar_tool(bloco.name, bloco.input)
            chamadas.append({"tool": bloco.name, "args": bloco.input, "resultado": resultado})
            resultados.append({
                "type": "tool_result",
                "tool_use_id": bloco.id,
                "content": json.dumps(resultado, ensure_ascii=False, default=str)[:8000],
            })
        mensagens.append({"role": "user", "content": resultados})

    aviso = (
        "Precisei de muitas chamadas de ferramenta e não fechei uma resposta "
        "clara — tenta reformular a pergunta de um jeito mais específico."
    )
    return aviso, mensagens, chamadas


# Alias de compatibilidade — código antigo chamava `chatbot.perguntar(...)`
# assumindo Anthropic como único backend.
perguntar = perguntar_anthropic


def _tools_openai() -> list[dict]:
    """Converte o catálogo `TOOLS` (formato Anthropic) pro formato de
    function-calling da API OpenAI/GitHub Models."""
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["input_schema"] or {"type": "object", "properties": {}},
            },
        }
        for t in TOOLS
    ]


def perguntar_openai(
    client,
    model: str,
    historico: list[dict],
    pergunta: str,
    *,
    max_turns: int = 6,
) -> tuple[str, list[dict], list[dict]]:
    """Mesmo loop de tool-use de `perguntar_anthropic`, mas para APIs no
    formato de function-calling da OpenAI — serve tanto pra OpenAI direto
    quanto pro Gemini (endpoint compatível), bastando configurar `base_url`
    no `client = openai.OpenAI(...)` passado.

    `historico` é a lista de mensagens no formato de chat da OpenAI (a
    primeira mensagem, de sistema, é incluída automaticamente se a lista
    vier vazia).
    """
    mensagens = list(historico) if historico else [{"role": "system", "content": SYSTEM_PROMPT}]
    mensagens = mensagens + [{"role": "user", "content": pergunta}]
    chamadas: list[dict] = []
    tools = _tools_openai()

    for _ in range(max_turns):
        resp = client.chat.completions.create(
            model=model,
            messages=mensagens,
            tools=tools,
            **_limite_tokens(model),
        )
        msg = resp.choices[0].message
        mensagens.append(msg.model_dump(exclude_none=True))

        if not msg.tool_calls:
            return msg.content or "(sem resposta em texto)", mensagens, chamadas

        for tc in msg.tool_calls:
            args = json.loads(tc.function.arguments or "{}")
            resultado = _executar_tool(tc.function.name, args)
            chamadas.append({"tool": tc.function.name, "args": args, "resultado": resultado})
            mensagens.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": json.dumps(resultado, ensure_ascii=False, default=str)[:8000],
            })

    aviso = (
        "Precisei de muitas chamadas de ferramenta e não fechei uma resposta "
        "clara — tenta reformular a pergunta de um jeito mais específico."
    )
    return aviso, mensagens, chamadas
