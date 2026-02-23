# README — Versão para Banca (Executiva)

> Documento objetivo para apresentação, defesa e arguição.
> Para detalhes técnicos completos, consulte o [README principal](README.md).

## 1. Problema e motivação

Surtos epidemiológicos exigem decisões rápidas, mas políticas rígidas (como lockdown uniforme) podem gerar alto custo social. Este trabalho propõe avaliar uma alternativa baseada em **Gêmeo Digital**, que tenta tornar intervenções mais inteligentes e direcionadas.

## 2. Objetivo do TCC

Comparar políticas de controle com foco em três eixos:

1. **Saúde pública** (reduzir infecções);
2. **Custo social** (reduzir dias de restrição);
3. **Qualidade de vida/mobilidade** (preservar atividade social e econômica).

Além disso, o projeto avalia robustez, calibração e justiça regional.

## 3. Pergunta central

A política de **Gêmeo Digital (risk-targeted)** consegue manter controle sanitário semelhante ao lockdown, com menor custo social?

## 4. Políticas comparadas

- **Sem Controle**: dinâmica epidemiológica natural.
- **Lockdown Reativo**: restrição global quando indicador de capacidade é ultrapassado.
- **Gêmeo Digital (Proposto)**: quarentena direcionada por risco individual (sinais + geolocalização/hotspots).

## 5. Como o sistema funciona (em alto nível)

1. Simulação epidemiológica diária (365 dias).
2. Sensores simulados calculam risco individual.
3. A política define quem entra em quarentena.
4. O sistema acumula indicadores sanitários, sociais e operacionais.
5. Rodadas Monte Carlo (múltiplas sementes) reduzem aleatoriedade.

## 6. Métricas avaliadas

### Métricas principais
- **Infecções totais** (quanto menor, melhor);
- **PDR — Person-Days under Restriction** (quanto menor, melhor);
- **Mobilidade acumulada** (quanto maior, melhor).

### Métricas complementares
- **Ocupação hospitalar** (proxy);
- **Dias em hotspot crítico**;
- **Reversões de política (ON/OFF)**;
- **Consumo de dados Edge/Cloud**.

## 7. Níveis de experimento

- **Base:** comparação direta entre as 3 políticas.
- **Nível 1:** sensibilidade de parâmetros.
- **Nível 2:** otimização multiobjetivo e cenários contrafactuais.
- **Nível 3:** calibração, camada espacial, política adaptativa e robustez/fairness.

## 8. Artefatos para apresentação

### Gráficos principais
- `00_dashboard_completo.png` — visão consolidada;
- `02_pareto_frontier_3d.png` — compromisso entre objetivos;
- `04_contrafactual_robustness.png` — desempenho em cenários adversos;
- `09_adaptive_policy_comparison.png` — política adaptativa vs fixas;
- `10_robustness_fairness_analysis.png` — robustez e equidade.

### Tabelas/CSVs
- `tabela_comparativa.csv`;
- `sensitivity_*.csv`;
- `optimization_*.csv`;
- `contrafactual_*.csv`;
- `robustness_noise_analysis.csv`.

## 9. Mensagem principal para defesa

O trabalho não busca apenas “minimizar casos”. Ele trata explicitamente o **trade-off** entre:
- proteger saúde pública,
- evitar restrições excessivas,
- manter funcionamento social.

A contribuição central é um framework que permite comparar políticas sob múltiplos objetivos, com análise de robustez e justiça — aproximando a simulação de condições mais realistas de decisão pública.

## 10. Limitações (transparência científica)

- Algumas partes usam modelagem simplificada para permitir exploração rápida;
- Métricas hospitalares e de mortalidade são proxies;
- Parte das análises usa dados sintéticos no fluxo padrão.

## 11. Próximos passos

- Conectar dados reais por região;
- Calibrar em múltiplas ondas;
- Incorporar custo econômico explícito;
- Ampliar avaliação de fairness com dados socioeconômicos.

## 12. Como reproduzir rapidamente

```bash
python main.py          # base
python main.py level2   # inclui sensibilidade + otimização + contrafactuais
python main.py level3   # pipeline completo
```