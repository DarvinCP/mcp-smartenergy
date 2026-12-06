# Resultado do experimento SA como semente (2026-12-05)

Fonte: `outputs/protocolo/semente_completo.json` (25 treinos de 20 mil episódios, 5 braços × 5 sementes 11, 29, 47, 61, 83, 123 s em paralelo) e `semente_piloto.json`. Split em blocos 243/30/92, SOC reiniciado por bloco, X = 15%, avaliação greedy a cada 50 episódios, episódio 0 retido. Referência: SA por bloco, R$69,23/dia na validação e R$65,34/dia no teste.

| Braço | Episódios até X (por semente) | Mediana | Censurados | Gap final no teste (mediana) |
|---|---|---|---|---|
| frio (ε₀=1,0) | 450, 1200, 1200, 400, 850 | 850 | 0 | +8,8% |
| frio (ε₀=0,3) | 3450, 1500, 750, 2000, 950 | 1500 | 0 | +13,9% |
| só semente | —, 18300, 6100, 50, — | 6100 | 2 | +16,0% |
| semente sem margem | nenhuma | — | 5 | +16,0% |
| semente + guiado | 50, 50, 19250, 50, 50 | 50 | 0 | +14,5% |

Leitura:
- A semente sozinha leva a política do episódio 0 a +15,5% do SA (frio: +52%).
- Em episódios de RL, o braço semente + guiado cumpre o critério da afirmação C (mediana 50 contra 850 do frio).
- Incluindo o custo da semente (SA nos 243 dias de treino: ~57 min seriais, ~3 min em 20 processos; treino ~3 ms/episódio), o critério falha por larga margem.
- Os braços semeados terminam pior que o frio puro, que é o melhor no teste (+8,8%): o aprendizado (alpha 0,1) sobrescreve a semente. Teto de imitação conjunta medido: 0,15; 147 estados semeados.
- A margem não ajudou: o braço sem margem foi o pior.

Ressalvas: 5 sementes, comparação exploratória, X escolhido depois do piloto, validação de só 30 dias.

Decisões em aberto: push/PR; o que fazer com "o frio termina melhor"; TODOs em `TODOS.md`.
