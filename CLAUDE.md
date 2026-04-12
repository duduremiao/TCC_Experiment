# CLAUDE.md — Gêmeo Digital para Políticas de Quarentena
## TCC — Eduardo Arruda Remião — UNISINOS 2026

---

## 1. Contexto do Projeto

Simulação epidemiológica que compara três políticas de quarentena usando um Gêmeo Digital
com edge computing. O modelo processa sinais individuais (temperatura corporal + geolocalização)
localmente na borda e direciona quarentenas por risco individual, comparando com lockdown global
e sem intervenção.

**Orientador:** Prof. Rodrigo da Rosa Righi  
**Instituição:** UNISINOS — Bacharelado em Ciência da Computação

---

## 2. Pilha de Tecnologia

```
Python        3.10+
covasim       3.1.6      # motor epidemiológico ABM — NÃO ATUALIZAR
numpy         1.24+
pandas        2.x        # NÃO migrar para polars — desnecessário neste escopo
scipy         1.11+
matplotlib    3.7+
```

Instalar dependências:
```bash
pip install covasim numpy pandas scipy matplotlib --break-system-packages
```

Verificar covasim disponível:
```bash
python -c "import covasim as cv; print(cv.__version__)"
```

---

## 3. Estrutura de Pastas

```
tcc/
├── CLAUDE.md                   # este arquivo
├── main.py                     # entry point — pipeline completo
├── data/
│   └── sao_leopoldo_covid.csv  # série histórica real (gerada por prepare_data.py)
├── output/                     # gerado automaticamente — NÃO versionar imagens
│   ├── 00_dashboard_beta_padrao.png
│   ├── 00_dashboard_beta_calibrado.png
│   ├── 12_comparacao_beta_padrao_vs_calibrado.png
│   ├── ...
│   ├── tabela_comparativa.csv
│   └── robustness_noise_analysis.csv
└── src/
    ├── config.py               # parâmetros globais — alterar aqui antes de qualquer outra coisa
    ├── digital_twin.py         # EdgeSensor + DigitalTwinPolicy — núcleo do modelo
    ├── simulation.py           # run_scenario() + run_monte_carlo()
    ├── analysis.py             # gráficos + tabelas de saída
    ├── calibration.py          # calibração β com dados reais
    ├── prepare_data.py         # download e preparo do CSV Brasil.io
    ├── sensitivity_analysis.py # variação de thresholds (aceita beta_calibrated)
    ├── optimization.py         # grid search + fronteira Pareto
    ├── contrafactual_scenarios.py  # cenários adversos
    ├── decision_criteria.py    # análise Pareto + função-objetivo ponderada
    ├── spatial_layer.py        # UrbanGeography (integrada ao pipeline)
    ├── adaptive_policy.py      # threshold dinâmico (SEIR simplificado — sem zone_assignment)
    ├── robustness_analysis.py  # ruído GPS + Coeficiente de Gini
    └── validate_real_data.py   # confronto simulação × dados reais São Leopoldo
```

---

## 4. Comando Essencial

```bash
# Pipeline completo (calibração + base + sensibilidade + otimização + robustez)
python main.py

# Testar módulo isolado
python src/digital_twin.py
python src/spatial_layer.py
python src/robustness_analysis.py
python src/adaptive_policy.py
```

Não há mais argumentos de nível (`sensitivity`, `level2`, `level3`).
`python main.py` executa tudo.

---

## 5. Parâmetros Centrais (config.py / main.py)

| Parâmetro | Valor | Descrição |
|---|---|---|
| `N_RUNS` | 20 (main.py) | Rodadas Monte Carlo — reduzir para 5 apenas em testes rápidos |
| `POP_SIZE` | 10.000 | Agentes na simulação |
| `DURATION` | 365 | Dias de simulação |
| `SEED` | 42 | Seed base — seeds sequenciais: 42, 43, … |
| `DEFAULT_RISK_THRESHOLD` | 0.7 | Threshold padrão do Gêmeo Digital |
| `DEFAULT_CAPACITY_LIMIT` | 0.01 | Threshold padrão do Lockdown (1% sintomáticos) |
| `RISK_THRESHOLDS_GRID` | [0.5, 0.6, 0.7, 0.8, 0.9] | Grid de sensibilidade |
| `CAPACITY_LIMITS_GRID` | [0.005, 0.01, 0.02, 0.05] | Grid de sensibilidade |

---

## 6. Arquitetura do Modelo — Regras de Ouro

### Fluxo de dados por passo de tempo (dia t)
```
UrbanGeography.zone_assignment      (criado UMA vez no main.py, compartilhado entre políticas)
        ↓
EdgeSensor.measure_signals(sim, hotspot_zones)
        ↓  temperatura sintomáticos   += N(2.0, 0.5)  — sinal primário
        ↓  temperatura pré-sintomáticos += N(0.5, 0.3) — sinal secundário (exposed & ~symptomatic)
        ↓  normaliza → temp_score = clip((T-37)/1.5, 0, 1)
        ↓  aplica geo_risk = 0.3 se zona ∈ hotspot_zones
        ↓  risk_score = clip(temp_score + geo_risk, 0, 1)
        ↓
DigitalTwinPolicy.apply(sim)        (síncrono — mesmo dia t, antes de Covasim avançar)
        ↓
Covasim avança estado epidemiológico
        ↓
Coleta de métricas (PDR, mobilidade, hospital, dados Cloud/Edge)
```

### Sinal de temperatura — dois componentes
- **Sintomáticos** (`sim.people.symptomatic`): +2.0°C médio — detecção principal
- **Pré-sintomáticos** (`sim.people.exposed & ~symptomatic`): +0.5°C médio — sinal secundário
  - Captura parte da fase exposed antes do onset de sintomas
  - Crucial com β alto (São Leopoldo calibrado = 0.038664) onde maioria dos infectados está em exposed
  - Peso menor preserva especificidade do sensor

### Privacidade por agregação
- **Edge recebe:** sinais brutos individuais (temperatura, zona)
- **Cloud recebe:** apenas contagens agregadas por zona (ex: "Zona 2: 34/800 infectados")
- **Cloud NUNCA recebe:** identidade individual, temperatura individual, localização exata

### Zonas geográficas
- **Distribuição urbana realista** (padrão em TODOS os níveis):
  - Zona 0 (centro): 40% da população
  - Zonas 1–4 (periferia): 15% cada — `(1.0 - 0.40) / 4 = 0.15`
  - Valores somam 1.0 exatamente — sem renormalização posterior
  - Criada por `UrbanGeography` em `main.py` e passada para `run_monte_carlo()` via `zone_assignment`
- **Fallback uniforme** só se `zone_assignment=None` (não deve ocorrer em produção)

---

## 7. Três Políticas Comparadas

| Política | `policy_name` | Critério de Ativação | PDR Esperado |
|---|---|---|---|
| Sem Controle | `no_action` | Nenhum | ≈ 0 |
| Lockdown Reativo | `lockdown_global` | sintomáticos > `capacity_limit` | Alto |
| Gêmeo Digital | `risk_targeted` | `risk_score` > `risk_threshold` | Médio |

---

## 8. Dual-Beta — Estratégia de Validação

O pipeline executa as simulações base sob **dois regimes de transmissão**:

| Run | Beta | Saída | Propósito |
|---|---|---|---|
| `scenarios_default` | 0.016 (padrão Covasim) | `00_dashboard_beta_padrao.png` | Valida H1/H2/H3 em condições controladas |
| `scenarios_calibrated` | calibrado São Leopoldo (~0.038) | `00_dashboard_beta_calibrado.png` | Ancora resultados em dados reais |

- **Sensibilidade, otimização e contrafactuais** sempre usam `beta=None` (padrão) — garante comparabilidade interna
- **Comparação lado a lado** salva em `12_comparacao_beta_padrao_vs_calibrado.png`
- **Interpretação acadêmica:** β padrão confirma H1/H2/H3; β calibrado revela o limite de aplicabilidade do modelo sob transmissão acelerada real

---

## 9. Métricas Principais

| Métrica | Como é calculada | Onde |
|---|---|---|
| **PDR** | `Σ quarantined[t]` para t=1…365 | `pdr_accumulated` em `DigitalTwinPolicy` |
| **Total Infecções** | `sim.results['cum_infections'][-1]` | Covasim |
| **Mobilidade** | `Σ daily_mobility[t]` (baseline=1.0) | `mobility_accumulated` |
| **Volume Cloud** | bytes transmitidos à nuvem/dia | `calculate_data_volume()` |
| **Volume Edge** | bytes processados localmente/dia | `calculate_data_volume()` |
| **Gini Quarentenas** | Gini(quarantine_rate por zona) | `robustness_analysis.py` |
| **Score Ponderado** | 0.4·inf + 0.35·pdr + 0.25·(1−mob) | `decision_criteria.py` |
| **Ocupação Hospitalar** | `min(infectados × 0.05 / (pop × 0.02), 2.0)` | `digital_twin.py` — `history['hospital_occupancy']` |

**PDR alto vs médio:** lockdown quarentena 100% da população quando gatilho ativa; Gêmeo Digital quarentena apenas indivíduos com `risk_score > 0.7`.

**Ocupação hospitalar — fórmula e referências:**
- `HOSPITALIZATION_RATE = 0.05` — 5% dos infectados necessitam de leito (Ferguson et al. 2020; Kerr et al. 2021)
- `HOSPITAL_CAPACITY_RATE = 0.02` — 2% da população (~4–6 leitos/1.000 hab., CNES/DataSUS para municípios gaúchos)
- Valores esperados: Lockdown ~0.06×, Gêmeo Digital ~0.25×, Sem Controle ~0.13×

---

## 10. Hipóteses do TCC (NÃO ALTERAR a lógica que as suporta)

- **H1:** PDR do Gêmeo Digital < PDR do Lockdown, com aumento de infecções proporcionalmente menor que a economia de PDR (trade-off favorável)
- **H2:** Gêmeo Digital é não-dominado no espaço Pareto (infecções × PDR × mobilidade)
- **H3:** Vantagem de PDR se mantém em ≥ 4 dos 6 cenários contrafactuais
- **H4:** ΔGini(quarentenas) < 0.05 entre ruído GPS = 0m e 200m

H1/H2/H3 são avaliadas com **β padrão (0.016)**. O β calibrado é usado como análise de sensibilidade ao parâmetro de transmissão — não invalida as hipóteses, revela o limite de aplicabilidade.

---

## 11. Convenções de Código

- **Idioma:** comentários e docstrings em **português**; código (variáveis, funções) em **inglês**
- **Sem type hints** — projeto acadêmico, manter simples
- **Formatação:** sem black/ruff; seguir estilo existente (4 espaços, sem trailing whitespace)
- **Prints de progresso:** usar `print()` direto — sem logging framework
- **Aleatoriedade:** SEMPRE usar `seed = SEED + run_idx` — nunca seed aleatória
- **Outputs:** TODOS os arquivos de saída vão para `output/` — nunca na raiz ou em `src/`

---

## 12. ⛔ NÃO TOCAR

| Arquivo / Trecho | Motivo |
|---|---|
| `covasim` internals | Motor externo validado cientificamente |
| `sim.results['cum_infections']` | Métrica primária do TCC — não substituir |
| `pdr_accumulated` e `mobility_accumulated` | Métricas centrais das hipóteses |
| Seeds sequenciais `SEED + i` | Reprodutibilidade dos experimentos |
| Fator de subnotificação `7×` em `prepare_data.py` | Decisão metodológica documentada |
| `geo_risk = 0.3` em `digital_twin.py` | Hiperparâmetro documentado no TCC como empírico |
| `risk_threshold = 0.7` (padrão) | Valor central da análise de sensibilidade |
| Estrutura das 3 políticas (`no_action`, `lockdown_global`, `risk_targeted`) | Base das comparações do TCC |
| Sinal secundário pré-sintomáticos `N(0.5, 0.3)` | Corrige detecção com β alto — documentado |
| `HOSPITALIZATION_RATE = 0.05` em `digital_twin.py` | Taxa de hospitalização COVID-19 (Ferguson et al. 2020; Kerr et al. 2021) — reduzir reintroduz suposição de 100% de hospitalização |
| `HOSPITAL_CAPACITY_RATE = 0.02` em `digital_twin.py` | ~4–6 leitos/1.000 hab. (CNES/DataSUS, municípios gaúchos médio porte) — voltar a 0.01 equivale a assumir metade da capacidade real |

---

## 13. Armadilhas Conhecidas

**Ocupação hospitalar com fórmula corrigida (valores esperados pós-ajuste):**
A fórmula correta é `infectados × 0.05 / (pop × 0.02)`. O threshold anterior de 1% assumia
implicitamente 100% de hospitalização — incorreto epidemiologicamente. Com a fórmula correta:
Lockdown ~0.06×, Gêmeo Digital ~0.25×, Sem Controle ~0.13×. A proporção de ~4× entre Lockdown
e Gêmeo Digital é o resultado defensável para o trade-off do TCC. **NÃO reverter para
`HOSPITAL_CAPACITY_RATE = 0.01`** — isso reintroduz a suposição de 100% de hospitalização.

**Não duplicar chamadas de print:**
`save_and_plot()` em `analysis.py` NÃO chama `print_summary_insights()` internamente.
Essas funções são chamadas explicitamente em `main.py` após `save_and_plot()`.

**zone_assignment deve ser criado UMA vez:**
Criar em `main.py` com `UrbanGeography` e passar para todos os `run_monte_carlo()`.
Não criar dentro de `run_scenario()` — zonas diferentes por rodada invalidam comparações.

**PolicyComparison não recebe zone_assignment — intencional:**
`PolicyComparison` em `adaptive_policy.py` usa SEIR diferencial simplificado (sem agentes individuais),
portanto não há pessoas para associar a zonas. Limitação declarada no TCC — resultados qualitativos.
Não tentar integrar ao Covasim.

**spatial_layer está integrada ao pipeline principal:**
`UrbanGeography` é instanciada em `main.py` e seu `zone_assignment` é passado para
`run_monte_carlo()`. A classe NÃO é apenas demonstração — ela define as zonas reais da simulação.

**Covasim é síncrono:**
`DigitalTwinPolicy.apply(sim)` é chamado pelo Covasim ANTES de avançar o dia.
Hotspot calculado no início do `apply()` já afeta o `geo_risk` do mesmo dia t.
Não há atraso de 1 dia — o delay só existe quando `response_delay_days > 0` nos contrafactuais.

**validate_real_data — comparação metodologicamente válida:**
Apenas o cenário Lockdown Reativo deve ser comparado diretamente com dados reais de São Leopoldo,
pois o município adotou restrições. "Sem Controle" é exibido por completude mas não tem validade
metodológica nesse confronto. O código sinaliza o Lockdown como referência principal no output.

---

## 14. Dados Reais — São Leopoldo/RS

- **Fonte:** Brasil.io — `caso_full.csv.gz`
- **Município:** São Leopoldo, RS — população 217.409 (IBGE)
- **Fator de subnotificação:** 7× sobre casos notificados
- **Suavização:** média móvel 7 dias (ruído de fim de semana)
- **Treino/Holdout:** dias 1–250 / dias 251+
- **Calibração:** Nelder-Mead minimizando MSE entre SEIR simulado e série real
- **Critério de ajuste satisfatório:** correlação > 0.85 e MAE < 500 casos/dia
- **Beta calibrado típico:** ~0.038664 (vs padrão 0.016) — reflexo da transmissão acelerada real

Se o arquivo `data/sao_leopoldo_covid.csv` não existir, `prepare_data.py` tenta baixar
automaticamente. Se falhar (sem internet), usa dados sintéticos com aviso explícito.

---

## 15. Saídas Geradas

| Arquivo | Seção |
|---|---|
| `00_dashboard_beta_padrao.png` | Base (β padrão) |
| `00_dashboard_beta_calibrado.png` | Base (β calibrado) |
| `05_tradeoff_beta_padrao.png` | Base (β padrão) |
| `05_tradeoff_beta_calibrado.png` | Base (β calibrado) |
| `12_comparacao_beta_padrao_vs_calibrado.png` | Comparação dual-beta |
| `11_simulacao_vs_real.png` | Validação dados reais |
| `tabela_comparativa.csv` | Base |
| `validacao_dados_reais.csv` | Validação dados reais |
| `01_sensitivity_analysis.png` | Sensibilidade |
| `sensitivity_lockdown.csv` | Sensibilidade |
| `sensitivity_risk_targeted.csv` | Sensibilidade |
| `02_pareto_frontier_3d.png` | Otimização |
| `03_optimization_heatmaps.png` | Otimização |
| `04_contrafactual_robustness.png` | Contrafactuais |
| `06_level2_metrics.png` | Métricas adicionais |
| `00_serie_historica_real.png` | Calibração |
| `07_calibration_results.png` | Calibração |
| `08_spatial_geography.png` | Espacial |
| `09_adaptive_policy_comparison.png` | Política adaptativa |
| `10_robustness_fairness_analysis.png` | Robustez |
| `robustness_noise_analysis.csv` | Robustez |
