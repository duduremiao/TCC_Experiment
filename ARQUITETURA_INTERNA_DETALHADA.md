# Arquitetura Interna, Modelo e Decisões de Projeto

## 1. Objetivo sistêmico da aplicação

A aplicação foi desenhada como uma **plataforma experimental de avaliação de políticas epidemiológicas** baseada em simulação estocástica. O propósito não é somente prever casos, mas comparar **trade-offs operacionais** entre abordagens de controle:

- impacto sanitário (infecções, casos ativos),
- custo social (PDR),
- preservação de mobilidade,
- custo computacional/comunicacional (Edge/Cloud),
- robustez em cenários adversos,
- justiça distribucional por zona geográfica.

Esse escopo mais amplo determina várias decisões arquiteturais: separação em módulos independentes por “nível” analítico, uso extensivo de Monte Carlo e foco em métricas de decisão além da epidemiologia pura.

---

## 2. Arquitetura em camadas (visão macro)

A arquitetura segue um pipeline em camadas com responsabilidades bem delimitadas:

1. **Orquestração (`main.py`)**
   - Define o modo de execução (base, sensibilidade, nível 2, nível 3).
   - Encadeia módulos analíticos no fluxo correto.

2. **Camada de Simulação (`src/simulation.py`)**
   - Executa cenários individuais (`run_scenario`) com Covasim.
   - Agrega múltiplas sementes (`run_monte_carlo`) para estimar média e variabilidade.

3. **Camada de Política/Controle (`src/digital_twin.py`)**
   - Implementa a intervenção em tempo de simulação.
   - Concentra lógica de decisão das políticas (`no_action`, `lockdown_global`, `risk_targeted`).

4. **Camada de Métricas e Relato (`src/analysis.py`)**
   - Consolida resultados em tabelas e dashboards.
   - Traduz sinais técnicos em artefatos para análise acadêmica.

5. **Camadas avançadas (Níveis 1–3)**
   - Sensibilidade (`src/sensitivity_analysis.py`),
   - Otimização multiobjetivo e Pareto (`src/optimization.py`, `src/decision_criteria.py`),
   - Contrafactuais (`src/contrafactual_scenarios.py`),
   - Calibração com série real (`src/calibration.py`),
   - Geografia urbana (`src/spatial_layer.py`),
   - Política adaptativa (`src/adaptive_policy.py`),
   - Robustez/fairness (`src/robustness_analysis.py`).

Essa decomposição favorece evolução incremental: o núcleo base permanece estável enquanto extensões metodológicas podem ser acopladas sem reescrever o motor principal.

---

## 3. Modelo epidemiológico e representação do problema

### 3.1 Núcleo epidemiológico

O simulador se apoia no **Covasim** como motor dinâmico de transmissão, preservando estocasticidade de contatos e evolução diária. A aplicação não substitui o modelo epidemiológico do Covasim; ela injeta sobre ele uma camada de políticas de quarentena para análise de decisão.

### 3.2 Papel do “Gêmeo Digital”

No projeto, “gêmeo digital” é operacionalizado como um ciclo contínuo:

1. observação sintética do estado populacional,
2. inferência de risco local,
3. decisão de intervenção,
4. feedback nas métricas do sistema.

Não é apenas um classificador de risco; é uma arquitetura de controle fechada com memória temporal (histórico de métricas), custo de comunicação e efeitos sobre mobilidade.

### 3.3 Política de risco direcionado

A decisão individual é baseada em fusão de sinais:

- risco fisiológico (temperatura sintética e sintomas),
- risco geográfico (zona em hotspot).

Quando o score supera um limiar (`risk_threshold`), o agente é colocado em quarentena. Esse desenho é uma escolha de engenharia para manter interpretabilidade e custo computacional baixo, sacrificando sofisticação de ML em favor de auditabilidade.

---

## 4. Funcionamento interno em tempo de execução

## 4.1 Entrada e seleção de pipeline

`main.py` interpreta argumentos CLI e ativa níveis progressivos:

- `python main.py` → base,
- `python main.py sensitivity` → + nível 1,
- `python main.py level2` → + nível 2,
- `python main.py level3` → + nível 3 e calibração real.

Essa estratégia de “progressive disclosure” computacional evita custo total em execuções exploratórias.

## 4.2 Calibração (apenas nível 3)

No nível 3, o sistema tenta carregar dados reais e calibrar parâmetros epidemiológicos por otimização numérica. Se falhar, faz fallback para configuração padrão — uma decisão de robustez operacional para não bloquear o pipeline completo por falhas de dados externos.

## 4.3 Monte Carlo e reprodutibilidade

Cada política é avaliada em múltiplas sementes pseudoaleatórias. A aplicação retorna estatísticas agregadas (média/desvio), reduzindo dependência de uma única trajetória estocástica. Essa decisão aumenta validade comparativa entre políticas.

## 4.4 Loop diário da intervenção

Durante a simulação diária, a política:

1. estima hotspots por zona,
2. calcula risco individual (edge),
3. aplica regra decisória da política ativa,
4. atualiza quarentena e mobilidade,
5. contabiliza dados transmitidos edge/cloud,
6. registra métricas hospitalares e de estabilidade (ex.: reversões).

Esse loop concentra a lógica causal do sistema: decisões alteram comportamento populacional, que altera transmissão, que por sua vez altera decisões futuras.

---

## 5. Decisões de projeto e seus racionales

## 5.1 Escolha por três políticas canônicas

O projeto define um baseline sem controle, um extremo global (lockdown) e uma estratégia seletiva (gêmeo digital). Isso cria um “espaço de comparação” didático, com extremos claros e uma alternativa intermediária orientada por dados.

## 5.2 Métrica PDR como custo social central

PDR transforma restrição em uma unidade simples (pessoa-dia), permitindo comparar políticas com diferentes padrões temporais. A simplificação facilita comunicação dos resultados para gestores não técnicos.

## 5.3 Separação Edge vs Cloud

O sistema modela custo de dados por camada computacional para refletir viabilidade tecnológica, não apenas eficácia sanitária. Essa decisão amplia utilidade do estudo para cenários de infraestrutura limitada.

## 5.4 Modularidade por níveis

A estrutura Nível 1/2/3 reduz acoplamento e permite escalonar ambição metodológica conforme tempo de execução e maturidade da análise.

## 5.5 Preferência por interpretabilidade

Regras de decisão por limiar e score aditivo foram preferidas a modelos opacos. O objetivo é rastreabilidade metodológica em contexto acadêmico (TCC), onde justificativa causal e auditoria são essenciais.

---

## 6. Arquitetura dos módulos avançados

## 6.1 Sensibilidade (Nível 1)

Varre parâmetros críticos (`capacity_limit`, `risk_threshold`) com barras de erro. A função prática é responder: “a conclusão muda muito com pequenas mudanças de configuração?”.

## 6.2 Otimização multiobjetivo (Nível 2)

Usa grid search e fronteira de Pareto para preservar conflitos reais entre objetivos (saúde, PDR, mobilidade). Em vez de impor uma função única desde o início, explicita soluções não dominadas para decisão política posterior.

## 6.3 Contrafactuais (Nível 2)

Introduz degradações plausíveis (sazonalidade, baixa adesão, atrasos), deslocando avaliação de desempenho médio para avaliação de robustez em condições adversas.

## 6.4 Calibração + espacial + adaptativa + robustez (Nível 3)

Nível 3 transforma o experimento em pipeline mais “publicável”, incluindo:

- calibração em série temporal,
- representação espacial urbana,
- ajuste dinâmico de limiar de política,
- análise de ruído sensorial e desigualdade regional.

A decisão arquitetural aqui é evoluir de uma prova de conceito para uma plataforma de experimentação com múltiplas dimensões de validade.

---

## 7. Limitações arquiteturais reconhecidas

- Dependência de simplificações sintéticas em partes do fluxo (sensores, fairness).
- Modelagem de custo social agregada (PDR) sem heterogeneidade socioeconômica explícita.
- Geografia e mobilidade ainda parcialmente simplificadas no núcleo base.
- Trade-off entre realismo e tempo de execução (especialmente em sweeps e Monte Carlo).

Essas limitações são deliberadas para manter o sistema operacional em ambiente de pesquisa com recursos modestos, sem perder capacidade de comparação entre políticas.

---

## 8. Conclusão técnica

Internamente, a aplicação combina um **motor epidemiológico consolidado** com uma **arquitetura de decisão modular**, orientada por experimentação comparativa e análise multicritério. O principal valor de engenharia está menos na previsão pontual e mais na criação de um ambiente controlado para responder perguntas de política pública com rastreabilidade metodológica, métricas múltiplas e avaliação de robustez.
