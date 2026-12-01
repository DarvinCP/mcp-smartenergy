# MCP no SmartEnergy MAS: o que faz e métricas atuais

*Situação em 30/11/2026. Dados: FEMS FAZ-002, ano de 2025.*

## Resumo

- **Agentes têm o menor custo.** No protocolo da Tabela II (92 dias de teste, out–dez/2025), os Agentes (Hysteretic IQL) custam **R$ 79,31/dia**, 31,7% abaixo do caso base. O LLM via MCP (gpt-5.4-mini) custa **R$ 105,21/dia** (−9,4%), perto das Regras (R$ 103,24/dia, −11,1%).
- **A diferença MCP × Agentes tem uma causa principal: a hora em que o pivô de irrigação liga.**
  - Os Agentes ligam o pivô com sol (≈10h–18h).
  - O LLM e as Regras ligam à meia-noite, comprando da rede uma energia que poderia vir da geração própria.
- **O MCP v2 não fecha a diferença.** Mesmo com o prompt explicando a regra do pivô e com previsão do resto do dia no estado, o LLM continuou ligando o pivô às 0h: R$ 100,98/dia contra R$ 102,48/dia do v1 nos mesmos 7 dias.
- **Na NVIDIA Spark, com um modelo local (Qwen3-30B-A3B, NVFP4, via vLLM), o MCP funciona.**
  - No piloto de 1 dia, o Qwen tomou as 24 decisões sem nenhum fallback.
  - O custo ficou quase igual ao do gpt-5.4-mini no mesmo dia (R$ 134,80 contra R$ 134,12).
  - Com o modo de raciocínio ligado, cada decisão leva ~35 s.
- **Ainda faltam:**
  - os 92 dias com o Qwen (v1 e v2);
  - o LLM-juiz com o Qwen;
  - o Simulated Annealing, cujo adaptador ainda não foi escrito.

---

## 1. O que o MCP faz no projeto

O projeto tem três peças que usam MCP (Model Context Protocol) ou LLM. Elas são independentes.

### 1.1 Servidor MCP de benchmark: o LLM como controlador

Arquivo: [`src/smarty_energy/mcp_server.py`](../src/smarty_energy/mcp_server.py). É a peça medida na Tabela II.

O servidor expõe **duas ferramentas**:

| Ferramenta | O que faz |
|---|---|
| `estado_atual()` | Devolve o estado da hora corrente: SOC, geração, tarifa, estresse financeiro etc. Só leitura. |
| `decidir_controle(a_arm, a_cons, a_ger)` | Registra as 3 ações da hora. Ações fora do espaço válido dão erro, que é devolvido ao modelo. |

**Laço de cada hora** (implementado em [`scripts/protocolo/braco_mcp.py`](../scripts/protocolo/braco_mcp.py)):

1. O simulador publica o estado da hora (`mcp_server.definir_estado`).
2. O LLM recebe o prompt de sistema e a lista de ferramentas MCP.
3. O LLM chama `estado_atual` e depois `decidir_controle`. O harness permite até 4 rodadas de chamadas.
4. A decisão registrada (`ultima_decisao`) é aplicada no `FazendaEnergyEnv`, que avança uma hora.
5. Se o LLM não decidir nas 4 rodadas, ou se a chamada falhar, a hora é decidida pela política de regras (**fallback**), e o caso é contado.

Servidor e cliente MCP rodam no mesmo processo, com transporte em memória (`create_connected_server_and_client_session`). O LLM pode ser qualquer endpoint compatível com a API da OpenAI (`MCP_LLM_BASE_URL`, `MCP_LLM_MODEL`). Por isso o mesmo script roda com a OpenAI e com o vLLM da Spark.

**O que o LLM controla:**

| Ação | Valores |
|---|---|
| `a_arm` (bateria) | 0 = carregar com excedente; 1 = manter; 2/3/4 = descarregar 25/50/100% do déficit; 5 = carregar da rede |
| `a_cons` (cortes) | bit 1 corta o pivô. Os bits 2 (bomba) e 4 (secador) não têm efeito: bomba e secador seguem cronograma fixo. |
| `a_ger` (teto) | 0/1/2 = 20/30/40 kW. Hoje não altera o consumo, porque o teto nunca corta carga obrigatória. |

**Restrições que o simulador impõe a qualquer controlador.** Nenhuma ação consegue violá-las:

- **Pivô:** roda 8 h seguidas, uma vez por dia. Não cortá-lo numa hora inicia o ciclo. Se ele não começar até as 16h, o sistema força o início ("resgate").
- **Bomba:** cronograma fixo `{3,4,9,10,15,16,21,22}`.
- **Secador:** sempre ligado.
- **Bateria:** 30 kWh/dia de energia movimentada, SOC mínimo de 15%, eficiências 0,92/0,95.
- **PCC:** 65,8 kW.

**Duas versões do braço MCP:**

| | v1 ([`braco_mcp.py`](../scripts/protocolo/braco_mcp.py)) | v2 ([`braco_mcp_v2.py`](../scripts/protocolo/braco_mcp_v2.py)) |
|---|---|---|
| Prompt | `SYSTEM_PROMPT` do projeto ([`llm_policy.py`](../src/smarty_energy/llm_policy.py)) | Explica a regra do pivô, o efeito de cada ação da bateria, as perdas e a diferença de tarifa na ponta |
| `estado_atual` | Estado contínuo do ambiente | O estado do v1 mais: geração e carga da hora, situação do pivô, quanto a bateria ainda pode movimentar no dia, previsão do resto do dia e as decisões já tomadas no dia |
| Previsão | — | Média horária dos 7 dias anteriores. Não olha o futuro real. |

### 1.2 Servidor MCP da aplicação: dashboard e chatbot

Arquivo: [`server.py`](../server.py). Usa FastMCP com transporte streamable-http, na porta 8000, e expõe **41 ferramentas** (treinar, simular, comparar estratégias, health report etc.).

O chatbot do dashboard usa o **gpt-5.4-mini** e chama essas ferramentas. Essa peça não entra na Tabela II.

### 1.3 LLM-juiz

Arquivo: [`src/smarty_energy/mcp/judge_core.py`](../src/smarty_energy/mcp/judge_core.py); chamado por [`judge.py`](../judge.py).

- **O que faz:** audita a política treinada. Chama as ferramentas do `server.py` num laço de até 16 passos e emite um veredito em 4 itens: (a) a política RL é melhor que os baselines, e em quanto; (b) há alertas; (c) houve violação de restrições; (d) recomendação.
- **Modelo padrão:** **gpt-5.6-luna**, com `reasoning_effort="none"`.
- **Outros endpoints:** são configuráveis por `JUDGE_BASE_URL`, `JUDGE_MODEL` e `JUDGE_REASONING_EFFORT`. É assim que ele roda com o Qwen na Spark.

---

## 2. Protocolo de avaliação (Tabela II)

| Item | Valor |
|---|---|
| Dados | FEMS FAZ-002, 365 dias de 2025 ([`dados/fems_faz_002`](../dados/fems_faz_002)) |
| Treino | jan–set (273 dias) |
| Teste | out–dez (**92 dias**) |
| Bateria | SOC de 50% no 1º dia de teste; nos dias seguintes, o SOC final de um dia é o inicial do próximo |
| Agentes | Hysteretic IQL com 3 agentes; α = 0,1, β = 0,01, γ = 0,98; ε de 1 até 0,01; **5 sementes** (11, 29, 47, 61, 83) × **20.000 episódios** |
| Caso base, Regras e MCP | uma execução cada; o desvio é calculado entre os 92 dias |
| Agentes | média das 5 sementes; o desvio é calculado entre as sementes |

Definição das métricas, em [`scripts/protocolo/comum.py`](../scripts/protocolo/comum.py):

| Métrica | Definição |
|---|---|
| Custo diário | Custo da energia importada menos o crédito da exportada, em R$/dia (`custo_total_r`) |
| Irrigação atendida | Porcentagem de dias com ≥ 8 h de pivô ligado |
| Importação na ponta | kWh comprados nas horas de tarifa > 0,9 R$/kWh |
| Exportação | kWh enviados à rede |
| Geração própria usada | Fração da geração local consumida na fazenda (autoconsumo) |
| Energia não suprida pelo teto | Σ (demanda das máquinas − consumo atendido) |
| Tempo de decisão | Soma, no dia, do tempo que o controlador leva para decidir |
| SOC < 15% | Horas por dia com a bateria abaixo do mínimo |

**Atenção:** "Irrigação atendida = 100%" e "Energia não suprida = 0" valem **por construção** do simulador, porque o pivô tem resgate e o teto nunca corta carga obrigatória. Essas linhas não diferenciam os controladores.

---

## 3. Resultados: 92 dias de teste (gpt-5.4-mini)

Fonte: [`outputs/protocolo/controladores.json`](../outputs/protocolo/controladores.json) e [`outputs/protocolo/mcp_gpt-5.4-mini.json`](../outputs/protocolo/mcp_gpt-5.4-mini.json). Para gerar a tabela: `python scripts/protocolo/agregar.py`.

Formato das células: média (desvio).

| Métrica | Caso base | Regras | Agentes | MCP v1 (gpt-5.4-mini) |
|---|---|---|---|---|
| Custo diário (R$) | 116,19 (10,17) | 103,24 (9,64) | **79,31 (1,70)** | 105,21 (10,72) |
| Custo vs caso base | 0,0% | −11,1% | **−31,7%** | −9,4% |
| Irrigação atendida | 100% | 100% | 100% | 100% |
| Importação na ponta (kWh/dia) | 23,9 (3,3) | 0,0 (0,0) | 2,5 (0,3) | 1,9 (1,2) |
| Exportação (kWh/dia) | 115,6 (20,1) | 110,8 (20,1) | 73,1 (2,7) | 112,6 (19,4) |
| Geração própria usada (%) | 59,6 (4,4) | 61,3 (4,6) | **74,7 (0,9)** | 60,8 (4,5) |
| Energia não suprida (kWh/dia) | 0,0 | 0,0 | 0,0 | 0,0 |
| Tempo de decisão por dia | 0,0 ms | 0,1 ms | 0,5 ms | 38,2 s |
| Horas com SOC < 15% por dia | 0,000 | 0,000 | 0,200 | 0,000 |

**Dados operacionais do MCP v1 (gpt-5.4-mini, 92 dias):**

| Item | Valor |
|---|---|
| Decisões | 2.208 (92 × 24) |
| Fallbacks | **0** |
| Latência por decisão | média 1,59 s; mediana 1,56 s; p95 1,87 s |
| Tokens | 2,31 milhões de entrada; 99 mil de saída |

**Agentes, melhor episódio por semente:** 400, 400, 7.000, 600 e 1.800.

---

## 4. MCP v2: prompt com as regras e estado enriquecido (7 dias)

Fonte: [`outputs/protocolo/v2_7d/mcp_v2_gpt-5.4-mini.json`](../outputs/protocolo/v2_7d/mcp_v2_gpt-5.4-mini.json). Para gerar a tabela: `python scripts/protocolo/comparar_v2.py`.

Custo diário (R$) nos 7 primeiros dias de teste (a partir de 01/10/2025):

| Dia | Base | Regras | Agentes (média de 5 sementes) | MCP v1 | MCP v2 | Pivô no v2 |
|---|---|---|---|---|---|---|
| 1 | 144,02 | 122,71 | 105,82 | 134,12 | 125,25 | 0–7h |
| 2 | 121,27 | 103,46 | 79,62 | 101,69 | 107,03 | 0–7h |
| 3 | 116,74 | 95,98 | 78,62 | 100,56 | 95,98 | 0–7h |
| 4 | 99,25 | 88,89 | 66,39 | 90,33 | 88,89 | 0–7h |
| 5 | 115,94 | 94,64 | 72,29 | 94,52 | 94,51 | 1–8h |
| 6 | 104,31 | 90,52 | 65,88 | 98,73 | 91,82 | 0–7h |
| 7 | 109,71 | 103,74 | 84,34 | 97,37 | 103,35 | 0–7h |

Médias dos 7 dias:

| Média dos 7 dias | Base | Regras | Agentes | MCP v1 | MCP v2 |
|---|---|---|---|---|---|
| Custo (R$/dia) | 115,89 | 99,99 | **78,99** | 102,48 | 100,98 |
| Importação na ponta (kWh) | 25,64 | 0,00 | 2,69 | 2,08 | 2,01 |
| Exportação (kWh) | 129,46 | 120,70 | 87,38 | 124,08 | 121,02 |
| Geração própria usada (%) | 56,86 | 59,96 | 71,09 | 59,47 | 59,87 |
| Horas com SOC < 15% | 0,00 | 0,00 | 0,80 | 0,00 | 0,00 |
| Tempo de decisão por dia (s) | 0,00 | 0,00 | 0,00 | 39,98 | 39,89 |

**Dados operacionais do v2:** 168 decisões e **1 fallback**. Latência mediana de 1,63 s (p95 de 1,93 s). 410 mil tokens de entrada e 7,7 mil de saída. O estado enriquecido custa cerca de 4 vezes mais tokens de entrada por decisão que o v1.

**Leitura:** o v2 melhorou um pouco em relação ao v1 (−1,5%) e empatou com as Regras. Mas o pivô continuou ligando à meia-noite em 6 dos 7 dias, mesmo com o prompt dizendo explicitamente que o melhor é rodá-lo com sol. A informação estava disponível, e o modelo não a usou para adiar o ciclo.

---

## 5. Por que o MCP fica atrás dos Agentes

O diagnóstico compara hora a hora, em 2 dias de teste, os quatro controladores. Script: [`scripts/protocolo/diagnostico_mcp_agentes.py`](../scripts/protocolo/diagnostico_mcp_agentes.py). Ele mostra duas causas.

1. **Hora do pivô.** Os 8 h × 8 kW do pivô dão 64 kWh/dia.
   - **Agentes:** cortam o pivô nas primeiras horas e só o liberam quando há sol (≈10h–18h). Grande parte dessa energia vem da geração própria.
   - **LLM e Regras:** não cortam o pivô à 0h, então o ciclo começa de madrugada e toda essa energia é comprada da rede.
2. **Bateria.** Os Agentes guardam mais excedente solar e o usam fora do horário de sol. Resultado: exportam ~40 kWh/dia a menos (73 contra 113) e usam 74,7% da geração no local, contra ~61%.

Essas duas diferenças explicam a maior parte dos ~R$ 26/dia entre MCP v1 e Agentes. O LLM decide uma hora de cada vez, sem plano para o dia. Já a política dos Agentes aprendeu, ao longo de 20.000 episódios, que vale a pena adiar o pivô.

A estratégia dos Agentes tem um custo pequeno: em 0,2 h por dia, em média, o SOC fica abaixo de 15%. Nenhum outro controlador tem isso.

---

## 6. Repetição na NVIDIA Spark com modelo local (em andamento)

| Item | Valor |
|---|---|
| Modelo | **Qwen3-30B-A3B em NVFP4** (`RedHatAI/Qwen3-30B-A3B-NVFP4`), servido como `qwen3-30b-nvfp4` |
| Servidor | vLLM (container `vllm-nvfp4`), porta 8001, `--enable-auto-tool-choice --tool-call-parser hermes`, contexto de 32.768 tokens |
| Branch de publicação | `icit` |
| Saída | `outputs/protocolo/spark/` |

**Piloto: 1 dia (01/10/2025), MCP v1, com modo de raciocínio ligado (padrão do Qwen3):**

| Métrica | Qwen3-30B (Spark) | gpt-5.4-mini (mesmo dia) |
|---|---|---|
| Custo do dia | R$ 134,80 | R$ 134,12 |
| Pivô | 0–7h | 0–7h |
| Fallbacks | **0 / 24** | 0 / 24 |
| Latência por decisão | mediana 35,5 s; p95 59,6 s; média 37,7 s | ~1,6 s |
| Tempo do dia | 905 s (~15 min) | 47,5 s |
| Tokens no dia | 54 mil de entrada; 51 mil de saída | 25 mil de entrada; 1,1 mil de saída |

No mesmo dia, para comparação: Base R$ 144,02, Regras R$ 122,71, Agentes R$ 105,82.

**Leitura:** o Qwen local segue o protocolo MCP (lê o estado, decide, não cai em fallback) e chega a um custo praticamente igual ao do gpt-5.4-mini, inclusive repetindo o pivô à 0h. Quase todos os tokens de saída são o "pensamento" do modelo (~900 tokens por chamada). É por isso que cada decisão leva ~35 s, contra 1,6 s na API da OpenAI.

**Tempo estimado do protocolo completo na Spark:**

| Configuração | Tempo |
|---|---|
| MCP v1 e v2, com raciocínio | ~23 h cada (v1 e v2 rodam em paralelo no vLLM) |
| MCP v1 e v2, sem raciocínio (`MCP_LLM_NO_THINK=1`) | estimativa de 3 a 6 h cada |
| Caso base, Regras e Agentes | concluídos na Spark (`outputs/protocolo/spark/controladores.json`, ainda não trazido para este branch) |

Se o protocolo rodar sem raciocínio, o relatório final deve registrar "Qwen3-30B-A3B, modo sem raciocínio".

---

## 7. Simulated Annealing (pendente)

O SA está no repositório `Smart_Energy_SA`, no branch `sa-local`, commit `701ef5a`, arquivo `simulated_annealing.py`, função `recozer`.

- **Método:** é um planejador **offline com previsão perfeita**. Conhece o dia inteiro antes de decidir e busca o melhor plano de 24 h (uma matriz 24 × 3 de ações), avaliando cada plano no próprio simulador.
- **Papel na tabela:** é uma **régua** (referência quase-ótima), não um controlador implantável. A diferença SA − Agentes mede quanto o RL perde por decidir sem conhecer o futuro.
- **Configuração original do repositório:** 400 níveis × cadeia de 60, resfriamento adaptativo, início pelo heurístico, semente 42.
- **Ajustes necessários antes de rodar:**
  - O SA usa `a_arm ∈ {0,1,2}`, enquanto o ambiente deste projeto tem 6 ações de bateria. O domínio de busca precisa ser ampliado para `{0..5}`, para o SA não ficar limitado de forma injusta.
  - Os dois repositórios têm um pacote `smarty_energy` em versões diferentes. A avaliação precisa usar o ambiente deste projeto.
- **Status:** o adaptador [`scripts/protocolo/avaliar_sa.py`](../scripts/protocolo/avaliar_sa.py) já roda os 92 dias e calcula as métricas, mas a função `planejar_dia` ainda não foi escrita. Hoje ela levanta `NotImplementedError`.

---

## 8. Pontos em aberto

- [ ] MCP v1 e v2 com o Qwen nos 92 dias (decidir se com ou sem raciocínio).
- [ ] LLM-juiz com o Qwen. O contexto de 32k pode não comportar as 41 ferramentas mais 16 passos.
- [ ] Adaptador do SA (`planejar_dia`) e execução com 5 sementes.
- [ ] Publicar no branch `icit` os resultados da Spark e gerar a tabela final com `agregar.py` (colunas: Base, Regras, SA, Agentes, MCP v1, MCP v2).
- [ ] O teste `test_treino_converge` falha. É conhecido e não tem relação com o MCP.
- [ ] Testar o v2 com o pivô adiado de forma explícita (por exemplo, uma ferramenta de "plano do dia"). Pela seção 5, é o que mais pode aproximar o MCP dos Agentes.

---

## 9. Arquivos

| Arquivo | Conteúdo |
|---|---|
| [`scripts/protocolo/comum.py`](../scripts/protocolo/comum.py) | Split treino/teste, métricas, pasta de saída (`PROTOCOLO_SAIDA_DIR`) |
| [`scripts/protocolo/avaliar_controladores.py`](../scripts/protocolo/avaliar_controladores.py) | Caso base, Regras e Agentes (5 sementes × 20k episódios) |
| [`scripts/protocolo/braco_mcp.py`](../scripts/protocolo/braco_mcp.py) | MCP v1 (qualquer endpoint OpenAI-compatível; `MCP_LLM_NO_THINK=1` desliga o raciocínio do Qwen3) |
| [`scripts/protocolo/braco_mcp_v2.py`](../scripts/protocolo/braco_mcp_v2.py) | MCP v2 (prompt com regras e estado enriquecido) |
| [`scripts/protocolo/avaliar_sa.py`](../scripts/protocolo/avaliar_sa.py) | Avaliação do SA (adaptador pendente) |
| [`scripts/protocolo/agregar.py`](../scripts/protocolo/agregar.py) | Gera a Tabela II a partir dos JSON |
| [`scripts/protocolo/comparar_v2.py`](../scripts/protocolo/comparar_v2.py) | Compara o v2 com os outros controladores, dia a dia |
| [`scripts/protocolo/diagnostico_mcp_agentes.py`](../scripts/protocolo/diagnostico_mcp_agentes.py) | Diagnóstico de hora do pivô e uso da bateria |
| [`scripts/protocolo/teste_tools.py`](../scripts/protocolo/teste_tools.py), [`debug_hora.py`](../scripts/protocolo/debug_hora.py) | Testes rápidos do endpoint LLM (chamada de ferramentas; o que o modelo faz em cada hora) |
| [`outputs/protocolo/controladores.json`](../outputs/protocolo/controladores.json) | Resultados de Base, Regras e Agentes (92 dias) |
| [`outputs/protocolo/mcp_gpt-5.4-mini.json`](../outputs/protocolo/mcp_gpt-5.4-mini.json) | MCP v1, gpt-5.4-mini (92 dias) |
| [`outputs/protocolo/v2_7d/mcp_v2_gpt-5.4-mini.json`](../outputs/protocolo/v2_7d/mcp_v2_gpt-5.4-mini.json) | MCP v2, gpt-5.4-mini (7 dias) |
| [`outputs/protocolo/anterior_2026-11-22/`](../outputs/protocolo/anterior_2026-11-22/) | Primeira tabela, anterior ao protocolo: 31 dias, sem split treino/teste |

### Como reproduzir

```bash
python scripts/protocolo/avaliar_controladores.py          # Base, Regras, Agentes
python scripts/protocolo/braco_mcp.py 92                    # MCP v1 (OpenAI: OPENAI_API_KEY no .env)
python scripts/protocolo/braco_mcp_v2.py 92                 # MCP v2
python scripts/protocolo/agregar.py                         # Tabela II

# com modelo local (ex.: vLLM na Spark)
export MCP_LLM_BASE_URL=http://127.0.0.1:8001/v1 MCP_LLM_MODEL=qwen3-30b-nvfp4 MCP_LLM_API_KEY=local
export PROTOCOLO_SAIDA_DIR=outputs/protocolo/spark
```
