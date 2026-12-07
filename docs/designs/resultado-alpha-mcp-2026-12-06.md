# Varredura de alpha e braço MCP no split em blocos (2026-12-06)

Fontes: `outputs/protocolo/semente_completo_alpha{,2,3,4}.json` e `mcp_v2_blocos_qwen3-30b-nvfp4.json`. Split em blocos 243/30/92, SOC reiniciado por bloco, X = 15%, 10 sementes (11, 29, 47, 61, 83, 101, 127, 149, 173, 199). `semente_completo.json` (5 sementes, alpha 0,1) segue intacto.

## 3b: alpha menor nos braços semeados

Gap final no teste vs SA por bloco (R$65,34/dia), mediana de 10 sementes. Arquivos: alpha = 0,01/0,005/0,003 → `_alpha`, `_alpha2`, `_alpha3`; 0,1/0,03 → `_alpha4`.

| alpha | frio | semente + guiado | Diferença pareada | Guiado vence | Episódios até X (frio / guiado) |
|---|---|---|---|---|---|
| 0,1 | +9,7% | +12,0% | +2,6 | 2/10 | 550 / 50 |
| 0,03 | +12,7% | +12,0% | −0,3 | 6/10 | 400 / 75 |
| 0,01 | +12,7% | **+8,1%** | −3,8 | 8/10 | 350 / 50 |
| 0,005 | +13,0% | +11,7% | −1,1 | 7/10 | 375 / 50 |
| 0,003 | +13,4% | +10,9% | −3,2 | 8/10 | 475 / 50 |

Leitura:
- Com alpha 0,1 (padrão), o guiado perde para o frio; o ganho só aparece com alpha pequeno (a semente deixa de ser sobrescrita).
- A velocidade é robusta: 50–75 episódios contra 350–550 do frio, em todos os alphas.
- Melhor célula de cada braço: guiado alpha 0,01 (+8,1%) e frio alpha 0,1 (+9,7%). A diferença (1,6 ponto) é menor que o desvio entre sementes (~2,4); não há superioridade de qualidade demonstrada.
- O custo do SA (~57 min seriais) continua sem se pagar em tempo de treino.
- O alpha não foi escolhido pelo teste: a varredura inteira é reportada.

## 4: braço MCP (LLM-juiz) nos 92 dias de teste em blocos

`braco_mcp_v2.py`: histórico dos 7 dias selecionado por data (assert de que toda fonte precede o dia), split em blocos. Modelo `qwen3-30b-nvfp4` local, `MCP_LLM_NO_THINK=1` (mesma configuração das rodadas do artigo em `outputs/icit/`), 2208 decisões, ~0,9 s/decisão, 3 fallbacks (0,14%).

Prompt e estado do v2 ajustados após diagnóstico: sem raciocínio, o modelo devolvia `a_cons=0` na hora 0 (0 de 12 tentativas obedeciam "adiar") e ligava o pivô à meia-noite. Mudanças: `pivo.melhor_hora_inicio` (janela de 8 h de menor custo de rede pela previsão causal, 7 h nos 92 dias), `pivo.acao_pivo_agora` (conversão literal para `a_cons`), procedimento e exemplo no prompt (obediência na hora 0: 12 de 12). O pivô passa a ser praticamente guiado pelo estado; a bateria continua decisão do modelo. O braço é "LLM com estado enriquecido e instrução explícita", não LLM puro. O prompt foi ajustado olhando 13 a 15/jan, que fazem parte dos 92 dias de teste.

| Braço | Custo (R$/dia, 92 dias de teste) | vs SA |
|---|---|---|
| SA por bloco | 65,34 | — |
| Q-learning frio (alpha 0,1, mediana de 10 sementes) | 71,66 | +9,7% |
| MCP v2 (Qwen3-30B sem raciocínio) | 76,14 | +16,5% |

O MCP é pior que o SA em 92 dos 92 dias; irrigação cumprida em todos; pivô às 7–14 h nos 92 dias. Rodada única, não determinística.
