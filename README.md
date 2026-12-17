# TCC_Experiment — Gêmeo Digital para Políticas Epidemiológicas

## 1) Visão geral do projeto

Este projeto implementa um **ambiente de simulação epidemiológica** para comparar estratégias de controle de surtos em três níveis de maturidade:

- **Nível Base:** comparação direta entre políticas clássicas e uma política de gêmeo digital.
- **Nível 1:** análise de sensibilidade dos parâmetros de decisão.
- **Nível 2:** otimização multiobjetivo + cenários contrafactuais + métricas hospitalares/estabilidade.
- **Nível 3:** calibração epidemiológica, geografia urbana explícita, política adaptativa e robustez com justiça distribucional.

A aplicação usa principalmente:

- **Covasim** para simulação epidemiológica principal;
- **NumPy / Pandas** para agregação e análise;
- **Matplotlib** para dashboards, gráficos comparativos e figuras publicáveis.

---

## 2) Objetivo científico e prático

O objetivo é estudar o trade-off entre:

1. **Impacto sanitário** (infecções);
2. **Custo social** (PDR — person-days under restriction);
3. **Qualidade de vida/mobilidade**;
4. **Carga computacional e comunicação** (dados Edge/Cloud);
5. **Robustez operacional** (ruído, atraso, baixa adesão);
6. **Equidade regional** (Gini por zona).

Em outras palavras: o projeto busca responder **quando e como uma política inteligente (gêmeo digital) supera alternativas fixas**, e sob quais condições essa vantagem permanece.

---

## 3) Estrutura do repositório

```text
.
├── main.py
├── requirements.txt
├── README.md
├── NIVEL_1_README.md
├── NIVEL_2_README.md
├── NIVEL_3_README.md
└── src/
    ├── config.py
    ├── simulation.py
    ├── digital_twin.py
    ├── analysis.py
    ├── sensitivity_analysis.py
    ├── decision_criteria.py
    ├── optimization.py
    ├── contrafactual_scenarios.py
    ├── calibration.py
    ├── spatial_layer.py
    ├── adaptive_policy.py
    └── robustness_analysis.py
```

---

## 4) Como executar

## 4.1 Pré-requisitos

- Python 3.10+
- Dependências de `requirements.txt`

Instalação típica:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 4.2 Modos de execução

### a) Somente cenários base

```bash
python main.py
```

Executa:
- Sem controle
- Lockdown reativo
- Gêmeo digital (risk-targeted)

Gera dashboard/tabela base.

### b) Nível 1 (sensibilidade)

```bash
python main.py sensitivity
```

Inclui tudo do base + varredura de parâmetros.

### c) Nível 2 (otimização + contrafactuais)

```bash
python main.py level2
```

Inclui base + sensibilidade + otimização + robustez contrafactual + métricas extras.

### d) Nível 3 (pipeline completo)

```bash
python main.py level3
```

Inclui níveis 1 e 2 + calibração + camada espacial + política adaptativa + robustez/fairness.

---

## 5) Fluxo operacional completo da aplicação

1. `main.py` define flags de execução.
2. Para cada política, `run_monte_carlo()` chama `run_scenario()` várias vezes com seeds diferentes.
3. `run_scenario()` instancia `cv.Sim` e injeta `DigitalTwinPolicy` como intervenção.
4. `DigitalTwinPolicy.apply()` roda diariamente:
   - detecta hotspots;
   - calcula risco no edge;
   - decide quarentena por política;
   - atualiza PDR, mobilidade, dados transmitidos e métricas hospitalares/estabilidade.
5. Agregações (média/desvio) retornam para `analysis.py`.
6. `analysis.py` produz tabela e dashboard base.
7. Níveis adicionais executam módulos especializados (sensibilidade, otimização, contrafactual, etc.) e geram novos CSVs/figuras.

---

## 6) Explicação detalhada por classe/módulo

## 6.1 `src/config.py`

Centraliza parâmetros globais:
- população (`POP_SIZE`), duração (`DURATION`), seed (`SEED`);
- mobilidade base e sob restrição;
- grids de parâmetros:
  - `RISK_THRESHOLDS_GRID` (gêmeo digital);
  - `CAPACITY_LIMITS_GRID` (lockdown);
- defaults operacionais:
  - `DEFAULT_RISK_THRESHOLD`;
  - `DEFAULT_CAPACITY_LIMIT`.

## 6.2 `src/digital_twin.py`

### Classe `EdgeSensor`

Responsável por simular sensoriamento local:
- cria zona geográfica de cada indivíduo;
- gera sinais vitais sintéticos (temperatura);
- combina risco fisiológico + risco geográfico (hotspots);
- estima volume de dados enviado para Edge/Cloud conforme política.

### Classe `DigitalTwinPolicy(cv.Intervention)`

É o coração da tomada de decisão:
- parâmetros de política: `policy_type`, `risk_threshold`, `capacity_limit`;
- parâmetros contrafactuais: `seasonality_factor`, `adherence_rate`, `response_delay_days`;
- rotina diária:
  - identifica hotspots (para `risk_targeted`);
  - aplica adesão parcial (não conformidade);
  - calcula quem entra em quarentena;
  - mede PDR, mobilidade, dados e dinâmica espacial;
  - computa ocupação hospitalar simplificada;
  - rastreia reversões ON/OFF de política.

Histórico coletado (`history`):
- `pdr`, `mobility`, `zones_infectious`,
- `hospital_occupancy`, `days_in_hotspot_critical`, `policy_reversals`.

## 6.3 `src/simulation.py`

### `run_scenario(...)`
Executa uma única simulação Covasim com uma política específica e retorna métricas diárias e agregadas.

### `run_monte_carlo(...)`
Repete `run_scenario` em múltiplas seeds e calcula:
- média/desvio de casos ativos;
- média de PDR, mobilidade, infecções totais;
- consumo médio de dados edge/cloud;
- histórico espacial de uma execução amostral.

## 6.4 `src/analysis.py`

### `save_and_plot(...)`
Cria o dashboard principal (`00_dashboard_completo.png`) com múltiplas visões:
- curva sanitária;
- custo social;
- série de isolamento;
- total de infecções;
- trade-off custo vs saúde;
- consumo de dados;
- dinâmica espacial (heatmap por zona);
- evolução e total de mobilidade.

### `print_summary_insights(...)`
Gera interpretação textual do trade-off (ex.: economia de PDR vs aumento de infecções).

### `print_summary_table(...)`
Monta tabela comparativa e salva em `output/tabela_comparativa.csv`.

### `save_and_plot_level2_metrics(...)`
Painel adicional de nível 2 com:
- ocupação hospitalar;
- dias em hotspots críticos;
- estabilidade (reversões);
- séries temporais dessas métricas.

## 6.5 `src/sensitivity_analysis.py`

### `run_sensitivity_analysis(...)`
Executa varredura 1D por política:
- lockdown: varia `capacity_limit`;
- gêmeo digital: varia `risk_threshold`.

Retorna DataFrame com média/desvio de infecções, PDR e mobilidade.

### `plot_sensitivity_results(...)`
Figura `01_sensitivity_analysis.png` (2x3) com barras de erro.

### `print_sensitivity_summary(...)`
Resumo tabular e escolha de configuração recomendada pelo score interno.

## 6.6 `src/decision_criteria.py`

### `objective_function(...)`
Função de score ponderado para decisão multicritério:
- minimiza infecções e PDR;
- favorece mobilidade maior.

### `pareto_filter(...)`
Filtra soluções não-dominadas (fronteira de Pareto) dada direção de cada objetivo.

### `compare_policies(...)` e `print_decision_summary(...)`
Comparação executiva em formato tabular e ranking ponderado.

## 6.7 `src/optimization.py`

### `run_parameter_sweep(...)`
Grid search 1D por política com Monte Carlo por ponto.

### `run_2d_parameter_sweep(...)`
Grid search 2D (mais caro computacionalmente) combinando dois parâmetros.

### `plot_pareto_frontier_3d(...)`
Gera `02_pareto_frontier_3d.png` com:
- X = PDR (min);
- Y = infecções (min);
- Z = mobilidade (max).

### `plot_optimization_heatmaps(...)`
Gera `03_optimization_heatmaps.png` com envelopes de incerteza.

### `identify_pareto_optimal(...)` e `print_optimization_summary(...)`
Extrai configurações ótimas por score composto e resume ganhos relativos.

## 6.8 `src/contrafactual_scenarios.py`

### Classe `ContrafactualScenario`
Empacota parâmetros de um cenário adverso.

### Catálogo `CONTRAFACTUAL_SCENARIOS`
Inclui baseline, inverno, baixa adesão, atrasos (3/7 dias) e pior caso combinado.

### Pipeline
- `run_contrafactual_scenario(...)`
- `run_all_contrafactual_scenarios(...)`
- `plot_contrafactual_comparison(...)` → `04_contrafactual_robustness.png`
- `print_contrafactual_summary(...)`

Avalia robustez de cada política quando o mundo real foge do ideal.

## 6.9 `src/calibration.py`

### Classe `EpidemiologicalCalibration`
Faz ajuste paramétrico de SEIR simplificado:
- gera/carrega série de referência (real ou sintética);
- otimiza parâmetros (`beta`, `sigma`, `gamma`) por `scipy.optimize.minimize`;
- valida em holdout temporal;
- plota treino vs teste + comparação de parâmetros (`07_calibration_results.png`).

## 6.10 `src/spatial_layer.py`

### Classe `UrbanGeography`
Modela cidade com estrutura explícita:
- distribuição populacional por zona;
- coordenadas e matriz de distância;
- matriz origem-destino de mobilidade;
- simulação de deslocamento diário;
- risco de transmissão inter-zonal por distância.

Gera `08_spatial_geography.png` com mapa e heatmap de fluxos.

## 6.11 `src/adaptive_policy.py`

### Classe `AdaptiveDynamicPolicy`
Ajusta limiar de quarentena ao longo do tempo com base em tendência epidemiológica:
- usa janela temporal e regressão linear da inclinação;
- reduz limiar quando piora, aumenta quando melhora;
- respeita limites mínimo/máximo para evitar oscilação extrema.

### Classe `PolicyComparison`
Simula e compara:
- política adaptativa;
- lockdown fixo (0.5);
- risk-targeted fixo (0.7).

Gera `09_adaptive_policy_comparison.png` e resumo de ganhos relativos.

## 6.12 `src/robustness_analysis.py`

### Classe `SensorNoise`
Adiciona ruído de GPS e ruído em score de temperatura.

### Classe `FairnessAnalysis`
Mede disparidades por zona e calcula Gini para quarentena, infecção e óbito.

### Classe `RobustnessTest`
Executa sweep de ruído e coleta impacto em:
- desigualdade (Gini);
- taxas médias por zona;
- pico de infecções e óbitos.

Gera `10_robustness_fairness_analysis.png` e CSV de robustez.

---

## 7) Como os resultados são gerados (passo a passo técnico)

1. **Amostragem estocástica:** cada rodada usa seed distinta.
2. **Evolução temporal:** simulação diária por 365 dias.
3. **Intervenção dinâmica:** política decide quarentena com dados simulados.
4. **Métricas primárias por rodada:**
   - infecções acumuladas;
   - PDR acumulado;
   - mobilidade acumulada;
   - dados edge/cloud.
5. **Métricas secundárias:**
   - ocupação hospitalar relativa;
   - hotspots críticos;
   - reversões de estado.
6. **Agregação Monte Carlo:** média e desvio padrão por cenário.
7. **Persistência:** resultados em CSV por módulo.
8. **Visualização:** gráficos por nível (`00` a `10`).

---

## 8) Interpretação de gráficos e tabelas

## 8.1 Dashboard base (`00_dashboard_completo.png`)

- **Casos ativos (curvas):** comparação da carga epidemiológica no tempo.
- **PDR total (barras):** custo social acumulado de restrições.
- **Série PDR:** intensidade diária de isolamento.
- **Infecções totais:** impacto sanitário final.
- **Scatter trade-off:** solução ideal tende ao canto de menor PDR e menor infecção.
- **Dados Edge/Cloud:** custo tecnológico de cada política.
- **Heatmap espacial:** zonas e períodos de maior pressão epidemiológica.
- **Mobilidade temporal/acumulada:** proxy de qualidade de vida e funcionamento urbano.

## 8.2 Sensibilidade (`01_sensitivity_analysis.png`)

Mostra robustez paramétrica:
- se pequenas mudanças no limiar causam grandes mudanças de resultado, a política é sensível;
- barras de erro indicam variabilidade estocástica entre execuções.

## 8.3 Pareto 3D + heatmaps de otimização (`02`, `03`)

- identifica regiões de compromisso entre três objetivos;
- permite escolher configuração mais alinhada ao perfil da gestão pública (mais conservadora em saúde ou em custo social).

## 8.4 Contrafactuais (`04_contrafactual_robustness.png`)

- avalia degradação de performance sob inverno, baixa adesão e atraso;
- compara estabilidade de cada política fora do “mundo ideal”.

## 8.5 Trade-off dedicado (`05_tradeoff_custo_vs_saude.png`)

- foco visual no compromisso principal (saúde vs restrição);
- útil para narrativa de defesa de TCC/artigo.

## 8.6 Métricas nível 2 (`06_level2_metrics.png`)

- adiciona indicadores de capacidade hospitalar e estabilidade operacional;
- útil para análise de viabilidade de implementação.

## 8.7 Nível 3 (`07` a `10`)

- `07`: qualidade de calibração e generalização temporal;
- `08`: plausibilidade espacial e fluxos urbanos;
- `09`: valor de uma política com limiar adaptativo;
- `10`: impacto do ruído de sensores na justiça distributiva.

## 8.8 Tabelas CSV

Arquivos em `output/` incluem, entre outros:
- `tabela_comparativa.csv`
- `sensitivity_*.csv`
- `optimization_*.csv`
- `contrafactual_*.csv`
- `robustness_noise_analysis.csv`

Esses CSVs são o insumo ideal para anexos, auditoria e replot em ferramentas externas (R, Excel, BI).

---

## 9) Tipos de operação suportados

- **Comparação direta de políticas** (baseline).
- **Análise de sensibilidade** (variação de um parâmetro por vez).
- **Otimização multiobjetivo** (busca de regiões Pareto-ótimas).
- **Stress test contrafactual** (cenários adversos).
- **Calibração temporal** (treino/teste).
- **Modelagem espacial** (zonas, distâncias, fluxos).
- **Adaptação de controle em tempo real** (limiar dinâmico).
- **Robustez e fairness** (ruído + desigualdade).

---

## 10) Boas práticas para uso em pesquisa

- usar `n_runs` maior (20–50) para resultados finais;
- fixar seeds e registrar versão de dependências;
- reportar sempre média + desvio/IC;
- separar análise exploratória (rápida) da análise final (reprodutível);
- guardar `output/` por execução com timestamp para rastreabilidade.

---

## 11) Limitações atuais (importante para interpretação)

- parte dos módulos usa modelos simplificados para acelerar experimentação;
- ocupação hospitalar e mortalidade são proxies e não substituem modelagem clínica completa;
- robustez/fairness ainda usa simulação sintética (não dados observacionais reais);
- calibração com dado sintético no fluxo padrão (pode ser substituída por CSV real).

---

## 12) Próximos passos recomendados

- integrar dados reais por município/região;
- calibrar por múltiplas ondas epidemiológicas;
- incluir custo econômico explícito (PIB, renda, setor);
- validar fairness com dados socioeconômicos reais;
- expandir para otimização bayesiana e análise de incerteza formal.

---

## 13) Referência rápida de saída esperada

Figuras principais:
- `00_dashboard_completo.png`
- `01_sensitivity_analysis.png`
- `02_pareto_frontier_3d.png`
- `03_optimization_heatmaps.png`
- `04_contrafactual_robustness.png`
- `05_tradeoff_custo_vs_saude.png`
- `06_level2_metrics.png`
- `07_calibration_results.png`
- `08_spatial_geography.png`
- `09_adaptive_policy_comparison.png`
- `10_robustness_fairness_analysis.png`

CSVs principais:
- `tabela_comparativa.csv`
- `sensitivity_lockdown.csv`
- `sensitivity_risk_targeted.csv`
- `optimization_lockdown.csv`
- `optimization_risk_targeted.csv`
- `contrafactual_*.csv`
- `robustness_noise_analysis.csv`


## Correções para a versão do artigo (dez/2026)

Mudanças em relação ao código que gerou os resultados do TCC:

1. **Quarentena com duração finita.** Antes, `sim.people.quarantined` era ligado e nunca desligado: quem entrava em quarentena ficava isolado até o fim da simulação, e o lockdown nunca era liberado. Agora a quarentena individual dura `QUARANTINE_DAYS` (14) e é renovada enquanto o score de risco continuar acima do limiar; o lockdown, com a mesma regra, dura no mínimo `QUARANTINE_DAYS` e é liberado 14 dias depois do último dia acima do gatilho.
2. **Hotspot pelos sinais da borda.** A nuvem marcava hotspot pela fração de agentes *infectantes* (estado interno do Covasim, que um sistema real não observa). Agora usa a fração de agentes de alto risco reportada pela borda no dia anterior.
3. **Ocupação hospitalar sem teto e com pico.** O índice era truncado em 2.0 e só a média anual era reportada. Agora o índice não tem teto e o pico (média entre rodadas do pico de cada rodada) é reportado junto com a média.
4. **Sem calibração com dados sintéticos.** `data/sao_leopoldo_covid.csv` era a saída do fallback sintético de `prepare_data.py` (o download do Brasil.io falhou). O β = 0.038665 obtido daí é mantido só como *cenário de alta transmissão*. A série real (wcota/covid19br, IBGE 4318705, 2020-03-21 a 2021-03-20) está em `data/sao_leopoldo_covid_real.csv` e é usada só como contexto. `prepare_data.py` agora falha com erro em vez de gerar dados sintéticos.
5. **Robustez a GPS sobre o Covasim.** `src/robustness_covasim.py` roda a política completa com zonas reportadas com erro (antes era um modelo de brinquedo fora do Covasim, e a regra de erro saturava em 30 m).
6. **Sensibilidade à duração da quarentena** (7, 10 e 14 dias) e testes em `tests/`.
