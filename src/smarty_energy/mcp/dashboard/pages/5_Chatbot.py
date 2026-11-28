"""Página Chatbot — perguntas em linguagem natural sobre a fazenda e os treinos.

Usa tool-use sobre um subconjunto SÓ-LEITURA das mesmas ferramentas MCP que as
outras páginas já consomem (ver `chatbot.py`). Nenhum cálculo é feito aqui nem
no `chatbot.py` — o LLM escolhe a ferramenta, o servidor MCP calcula, a
resposta é montada em cima do resultado real.

Três backends possíveis, escolhidos na sidebar:
- Gemini (padrão, gratuito com limite de taxa) — lê `GEMINI_API_KEY` do `.env`.
- OpenAI direto (pago por token) — lê `OPENAI_API_KEY` do `.env`.
- Anthropic direto (pago por token) — lê `ANTHROPIC_API_KEY` do `.env`.

Qualquer uma das chaves pode ser sobrescrita na sidebar só para a sessão atual
do navegador, sem alterar o `.env`.
"""

import os
import sys
from pathlib import Path

import streamlit as st

_SRC = Path(__file__).resolve().parents[4]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from smarty_energy import config  # noqa: F401 — garante que .env já foi carregado
from smarty_energy.mcp.dashboard.state import require_setup
from smarty_energy.mcp.dashboard import chatbot

st.title("Chatbot — Fazenda e Treinos")
st.caption(
    "Pergunte em português sobre o dataset, o treino ou os resultados. "
    "Toda resposta com número vem de uma chamada real ao servidor MCP — nunca inventada."
)

if not require_setup():
    st.stop()

# ── Escolha de backend e credenciais ────────────────────────────────────────
with st.sidebar:
    st.subheader("Chatbot")

    provedor = st.radio(
        "Backend do LLM",
        ["Gemini (gratuito)", "OpenAI (pago)", "Anthropic (pago)"],
        index=1,   # OpenAI (gpt-5.4-mini) é o padrão
        help=(
            "Gemini: gratuito, com limite de taxa por minuto/dia — bom pra uso leve "
            "e testes. OpenAI/Anthropic: cobram por token, sem limite de taxa "
            "relevante — use se o Gemini estiver devolvendo erro de limite excedido."
        ),
    )
    backend = provedor.split(" ")[0].lower()  # "gemini" | "openai" | "anthropic"

    def _campo_chave(nome_env: str, session_key: str, ajuda: str) -> str:
        """Nunca pré-preenche o input com o valor real — evita expor a chave
        na tela via o ícone de 'olho' do campo de senha do Streamlit. Por
        padrão só informa se a chave do .env foi encontrada; um checkbox
        libera um campo (vazio) pra digitar um override manual da sessão."""
        chave_env = os.getenv(nome_env, "")
        if chave_env:
            st.caption(f"✅ `{nome_env}` lida do `.env`.")
        else:
            st.caption(f"⚠️ `{nome_env}` não encontrada no `.env`.")

        sobrescrever = st.checkbox(f"Usar outra {nome_env} nesta sessão", key=f"{session_key}_toggle")
        if sobrescrever:
            valor = st.text_input(nome_env, value="", type="password", help=ajuda, key=f"{session_key}_input")
            st.session_state[session_key] = valor
            return valor

        st.session_state.pop(session_key, None)
        return chave_env

    if backend == "gemini":
        chave_input = _campo_chave(
            "GEMINI_API_KEY",
            "_gemini_api_key",
            "Chave da API do Gemini (aistudio.google.com/apikey).",
        )
        modelo = st.selectbox(
            "Modelo",
            chatbot.MODELOS_GEMINI,
            help="gemini-2.5-flash: rápido e gratuito no limite de taxa padrão (padrão).",
        )
    elif backend == "openai":
        chave_input = _campo_chave(
            "OPENAI_API_KEY",
            "_openai_api_key",
            "Chave da API da OpenAI (platform.openai.com/api-keys).",
        )
        modelo = st.selectbox(
            "Modelo",
            chatbot.MODELOS_OPENAI,
            help="gpt-5.4-mini: padrão. gpt-4o-mini: mais rápido e barato.",
        )
    else:
        chave_input = _campo_chave(
            "ANTHROPIC_API_KEY",
            "_anthropic_api_key",
            "Chave da API da Anthropic.",
        )
        modelo = st.selectbox(
            "Modelo",
            chatbot.MODELOS_ANTHROPIC,
            help="Haiku 4.5: rápido e barato (padrão). Sonnet 5: melhor para perguntas analíticas mais complexas.",
        )

    if st.button("Limpar conversa", use_container_width=True):
        st.session_state.chat_exibicao = []
        st.session_state.chat_anthropic = []
        st.session_state.chat_openai = []
        st.session_state.chat_gemini = []
        st.rerun()

    with st.expander("Ferramentas disponíveis pro chatbot"):
        st.caption(
            "Só leitura/avaliação — o chatbot não treina, não muda "
            "configuração e não salva nada. Use a sidebar principal pra isso."
        )
        for t in chatbot.TOOLS:
            st.markdown(f"- `{t['name']}`")

if backend in ("gemini", "openai"):
    try:
        import openai
    except ImportError:
        st.error(
            "Pacote `openai` não instalado neste ambiente. Rode "
            "`pip install openai` no venv do projeto e recarregue a página."
        )
        st.stop()
else:
    try:
        import anthropic
    except ImportError:
        st.error(
            "Pacote `anthropic` não instalado neste ambiente. Rode "
            "`pip install anthropic` no venv do projeto e recarregue a página."
        )
        st.stop()

if not chave_input:
    st.info("Cole a chave correspondente na sidebar (ou defina a variável de ambiente) pra começar.")
    st.stop()

st.session_state.setdefault("chat_exibicao", [])   # histórico p/ renderizar na tela
st.session_state.setdefault("chat_anthropic", [])  # histórico p/ mandar de volta pra API Anthropic
st.session_state.setdefault("chat_openai", [])      # histórico p/ mandar de volta pra API OpenAI
st.session_state.setdefault("chat_gemini", [])      # histórico p/ mandar de volta pra API Gemini

for msg in st.session_state.chat_exibicao:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("chamadas"):
            with st.expander(f"{len(msg['chamadas'])} chamada(s) de ferramenta"):
                for c in msg["chamadas"]:
                    st.markdown(f"**`{c['tool']}`**  args: `{c['args']}`")
                    st.json(c["resultado"])

pergunta = st.chat_input("Ex.: qual o custo médio do RL comparado ao heurístico nos últimos 31 dias?")
if pergunta:
    st.session_state.chat_exibicao.append({"role": "user", "content": pergunta})
    with st.chat_message("user"):
        st.markdown(pergunta)

    with st.chat_message("assistant"):
        with st.spinner("Consultando o servidor MCP..."):
            try:
                if backend == "gemini":
                    client = openai.OpenAI(base_url=chatbot.GEMINI_BASE_URL, api_key=chave_input)
                    resposta, historico_novo, chamadas = chatbot.perguntar_openai(
                        client, modelo, st.session_state.chat_gemini, pergunta,
                    )
                elif backend == "openai":
                    client = openai.OpenAI(api_key=chave_input)
                    resposta, historico_novo, chamadas = chatbot.perguntar_openai(
                        client, modelo, st.session_state.chat_openai, pergunta,
                    )
                else:
                    client = anthropic.Anthropic(api_key=chave_input)
                    resposta, historico_novo, chamadas = chatbot.perguntar_anthropic(
                        client, modelo, st.session_state.chat_anthropic, pergunta,
                    )
            except Exception as e:  # noqa: BLE001 — mostra o erro no chat em vez de derrubar a página
                nome_api = {"gemini": "Gemini", "openai": "OpenAI", "anthropic": "Anthropic"}[backend]
                resposta = f"Erro ao chamar a API da {nome_api}: {type(e).__name__}: {e}"
                historico_novo = {
                    "gemini": st.session_state.chat_gemini,
                    "openai": st.session_state.chat_openai,
                    "anthropic": st.session_state.chat_anthropic,
                }[backend]
                chamadas = []

        st.markdown(resposta)
        if chamadas:
            with st.expander(f"{len(chamadas)} chamada(s) de ferramenta"):
                for c in chamadas:
                    st.markdown(f"**`{c['tool']}`**  args: `{c['args']}`")
                    st.json(c["resultado"])

    if backend == "gemini":
        st.session_state.chat_gemini = historico_novo
    elif backend == "openai":
        st.session_state.chat_openai = historico_novo
    else:
        st.session_state.chat_anthropic = historico_novo
    st.session_state.chat_exibicao.append(
        {"role": "assistant", "content": resposta, "chamadas": chamadas}
    )
