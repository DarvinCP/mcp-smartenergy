# TODOS

## Experimento SA como semente do Q-Learning

### DAgger com o SA como oráculo (Abordagem B do design)

**What:** Treinar o Q-Learning com ações do SA rotuladas nos estados que o próprio agente visita, em vez de só na trajetória do SA.

**Why:** A semente só cobre os estados que o SA visita; DAgger ataca esse problema de cobertura, a principal limitação do experimento.

**Context:** Registrado em `docs/designs/sa-semente-qlearning.md` como trabalho futuro. O SA custa ~14 s/dia por consulta e hoje é por dia, não por estado, então exige um SA reaproveitável por estado. Começar pelo extrator de trajetórias do PR 2.

**Effort:** L
**Priority:** P3
**Depends on:** PR 2 concluído e resultado do experimento da semente

### Regerar o braço MCP (LLM-juiz) no novo split

**What:** Rodar `scripts/protocolo/braco_mcp_v2.py` nos 92 dias de teste em blocos, com o histórico de previsão selecionado por data.

**Why:** Os resultados atuais do MCP são de out–dez e não são comparáveis com SA e Q-Learning no teste novo; a afirmação B do artigo compara os três braços.

**Context:** `braco_mcp_v2.py:69` usa as 7 entradas anteriores da lista como histórico; com datas intercaladas isso vaza dados futuros. Corrigir primeiro (selecionar por data e asserir que toda fonte precede a data de decisão). Usa o modelo local da Spark, não determinístico. O experimento da semente (afirmação C) não depende disto.

**Effort:** M
**Priority:** P2
**Depends on:** PR 1 (split e helper de SOC) e correção do histórico por data

### Segundo ano de dados ou segunda fazenda

**What:** Repetir o experimento com outra fazenda ou outro ano, em vez de treino, validação e teste do mesmo ano da FAZ-002.

**Why:** Com um único ano, os estratos sazonais parecem generalização mas não são; blocos vizinhos no calendário ainda vazam por autocorrelação de clima e tarifa.

**Context:** O split por blocos reduz o vazamento mas não o elimina; até este item ser feito, a limitação é só declarada no artigo. O repositório já tem fazendas sintéticas em `dados/icit_fazendas/` e a integração multi-fazenda.

**Effort:** L
**Priority:** P3
**Depends on:** PR 1 e PR 2 concluídos; decisão sobre quais fazendas usar

### Aceleração por GPU do SA, depois do profiling

**What:** Se o profiling do PR 3 mostrar um gargalo vetorizável, mover só esse trecho para CUDA, com paridade numérica contra `environment.py`.

**Why:** O paralelismo por processo (PR 3) cobre o grosso; a GPU só vale com gargalo comprovado, e o ponto mais promissor é a avaliação de candidatos do SA.

**Context:** O SA avalia cada candidato com um episódio completo de 24 passos (`simulated_annealing.py:699`). Tabelas Q tabulares não usam GPU. Não alterar a física de `environment.py`; paridade numérica obrigatória.

**Effort:** XL
**Priority:** P4
**Depends on:** PR 3 concluído e profiling mostrando o gargalo
