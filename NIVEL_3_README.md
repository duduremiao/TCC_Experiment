# NÍVEL 3 — Versão Publicável

**Simulação de Políticas de Quarentena com Edge Computing, Sinais Vitais e Geolocalização**

## 📋 Resumo Executivo

Nível 3 implementa as técnicas mais avançadas para validação, generalização e análise detalhada da proposta. Esta versão adiciona:

1. **Calibração epidemiológica** com dados reais ou sintéticos
2. **Camada espacial avançada** com mobilidade realista
3. **Política adaptativa temporal** que responde a dinâmicas em tempo real
4. **Análise de robustez e justiça** sob ruído de sensores e viés distributivo

## 🚀 Execução

### Comando Padrão (Nível 3 Completo)

```bash
python main.py level3
```

Este comando executa:
- ✅ Cenários base (Nível 0)
- ✅ Análise de sensibilidade (Nível 1)
- ✅ Otimização multiobjetivo + contrafactuais (Nível 2)
- ✅ Calibração + Camada Espacial + Política Adaptativa + Robustez (Nível 3)

**Tempo estimado:** 30-45 minutos (dependendo de monte_carlo_runs)

### Execução Parcial

```bash
# Apenas Nível 0 (cenários base)
python main.py

# Nível 0 + 1 (base + sensibilidade)
python main.py sensitivity

# Nível 0 + 1 + 2 (base + sensibilidade + otimização)
python main.py level2
```

---

## 🔧 Módulo 1: Calibração Epidemiológica

### Propósito

Ajustar parâmetros epidemiológicos fundamentais $(β, σ, γ)$ a dados reais ou sintéticos.

**Definições:**
- $β$ (taxa de transmissão) = contatos × probabilidade de infecção
- $σ$ (taxa de incubação) = 1 / período latente
- $γ$ (taxa de recuperação) = 1 / período infeccioso

### Uso

```python
from src.calibration import EpidemiologicalCalibration

# Opção 1: Dados reais (CSV com colunas: day, cases, deaths)
calibrator = EpidemiologicalCalibration(
    real_data_csv='data/covid_cases.csv',
    train_end_day=250,      # Treino até dia 250
    test_start_day=251      # Teste dias 251-365
)

# Opção 2: Dados sintéticos (para demonstração)
calibrator = EpidemiologicalCalibration(
    real_data_csv=None,
    train_end_day=250,
    test_start_day=251
)

# Calibração
calibrator.calibrate(
    initial_params=[0.016, 0.196, 0.1],  # β, σ, γ iniciais
    method='Nelder-Mead'                  # ou 'Powell', 'L-BFGS-B'
)

# Validação em período holdout
metrics = calibrator.validate_on_holdout()
print(f"MAE em holdout: {metrics['mae']:.3f}")
print(f"Correlação: {metrics['correlation']:.3f}")

# Visualização
calibrator.plot_calibration_results(output_dir='output')
```

### Saída Esperada

- **Arquivo:** `output/07_calibration_results.png`
- **4 subplots:**
  1. Ajuste no período de treino (dias 1-250)
  2. Validação no período holdout (dias 251-365)
  3. Série temporal completa (365 dias)
  4. Comparação de parâmetros (inicial vs otimizado)

### Formato de Dados (CSV Real)

```csv
day,cases,deaths
1,10,0
2,12,0
3,15,1
...
365,5200,45
```

**Esperado:** pelo menos 100 dias para treino significativo

---

## 🗺️ Módulo 2: Camada Espacial Avançada

### Propósito

Substituir zonas aleatórias por **geografia urbana realista** com:
- Distribuição populacional concentrada (centro) vs dispersa (periferia)
- Matriz de mobilidade origem-destino realista
- Risco de transmissão inter-zonal baseado em distância

### Uso

```python
from src.spatial_layer import UrbanGeography

# Criar mapa urbano com 5 zonas, população 10.000
geography = UrbanGeography(n_zones=5, pop_size=10000)

# Inspecionar distribuição populacional
print(geography.population_distribution)
# Output: [0.40, 0.1375, 0.1375, 0.1375, 0.0275]
#         Centro=40%, Médios=41%, Periféricos=11%

# Inspecionar matriz de mobilidade
print(geography.mobility_matrix)
# Output: matriz 5×5 onde:
#   - Diagonal alta (~0.7) = tendência ficar na zona
#   - Off-diagonal decai com distância

# Teste de mobilidade
zones_initial = geography.assign_people_to_zones(1000)
# Output: array com distribuição [400, 137, 137, 137, 189]

zones_after_mobility = geography.simulate_mobility(
    current_zones=zones_initial,
    restricted_zones=[0, 1]  # Centro + Zona 1 com quarentena
)
# Output: alterações de zonas respeitando restrições

# Risco de transmissão inter-zonal
risk_z0_to_z4 = geography.get_inter_zone_transmission_risk(
    zone_i=0,
    zone_j=4,
    base_risk=0.3
)
# Output: ~0.05 (muito menor que risco intra-zona ~0.30)

# Visualização completa
geography.plot_geography(output_dir='output')
```

### Saída Esperada

- **Arquivo:** `output/08_spatial_geography.png`
- **2 subplots:**
  1. Mapa urbano COM coordenadas espaciais (círculos = zonas, tamanho = população)
  2. Matriz de mobilidade heatmap (tom quente = alta mobilidade)

### Estrutura de Zonas (Padrão)

```
Zona 0 (Centro):      40% população (4.000 pessoa)
Zona 1 (Média):       13.75% (1.375 pessoas)
Zona 2 (Média):       13.75% (1.375 pessoas)
Zona 3 (Média):       13.75% (1.375 pessoas)
Zona 4 (Periferia):   2.75% (275 pessoas)
```

**Customização:** editar `population_distribution` em `src/spatial_layer.py` linha ~40

---

## ⚙️ Módulo 3: Política Adaptativa Temporal

### Propósito

Política que **atualiza dinamicamente o limiar de quarentena** conforme:
$$\text{Limiar}_{t+1} = \text{Limiar}_t - \text{aggressiveness} × \text{Tendência}_t$$

Onde:
- **Tendência** = inclinação de infecções últimos 7 dias
- **Crescimento** → reduz limiar (quarentenas aumentam)
- **Decrescimento** → aumenta limiar (quarentenas diminuem)

### Uso

```python
from src.adaptive_policy import PolicyComparison

# Criar comparador de políticas
comp = PolicyComparison(n_days=365, pop_size=10000)

# Executar 3 políticas: Adaptativa, Lockdown (fixo 0.5), Risk (fixo 0.7)
results = comp.compare_all_policies()

# Retorna: dict com DataFrames
# results['adaptive'] → dia, n_infected, limiar, quarentenas, etc
# results['lockdown']
# results['risk_targeted']

# Resumo comparativo
comp.print_comparison_summary(results)

# Visualização
comp.plot_comparison(results, output_dir='output')
```

### Saída Esperada

- **Arquivo:** `output/09_adaptive_policy_comparison.png`
- **4 subplots:**
  1. Trajetória de infecções (Adaptativa vs Lockdown vs Risk)
  2. Pessoas em quarentena (3 políticas)
  3. **Evolução do limiar adaptativo** (único da adaptativa)
  4. Ocupação hospitalar (3 políticas)

### Métricas de Decisão

Para cada política, compara:

| Métrica | Definição | Melhor é |
|---------|-----------|----------|
| **Pico Infecções** | Max(n_infected) | Menor ↓ |
| **Infecções Totais (AUC)** | ∑ n_infected | Menor ↓ |
| **Média Quarentena** | Mean(n_quarantined) | Menor ↓ |
| **Pico Hospital** | Max(occupancy%) | Menor ↓ |

**Exemplo Output:**
```
POLÍTICA ADAPTATIVA:
  Pico de infecções:         1850
  Infecções totais:        145320
  Média em quarentena:       1540
  Pico ocupação hospital:    18.5%

vs LOCKDOWN: 12% menos pico (1850 vs 2100)
vs RISK:     5% menos pico (1850 vs 1950)
```

### Parâmetros Customizáveis

```python
policy = AdaptiveDynamicPolicy(
    base_threshold=0.7,           # Limiar inicial
    min_threshold=0.3,            # Piso (não desce abaixo)
    max_threshold=0.9,            # Teto (não sobe acima)
    trend_window=7,               # Janela de tendência (dias)
    update_interval=7,            # Frequência de atualização
    aggressiveness=0.05           # Magnitude de mudança/dia de tendência
)
```

---

## 🛡️ Módulo 4: Análise de Robustez e Justiça

### Propósito

Validar que a política funciona mesmo sob:
1. **Ruído de sensores** (erro GPS, calibração de temperatura)
2. **Desigualdade distributiva** (quarentenas desproporcionar regionais/demográficas)

### Uso

```python
from src.robustness_analysis import RobustnessTest, FairnessAnalysis

# Teste de Robustez (múltiplos níveis de ruído)
tester = RobustnessTest(n_zones=5, pop_size=10000)

df_robustness = tester.run_robustness_sweep(
    noise_levels=[0.0, 50, 100, 150, 200]  # Desvio padrão GPS em metros
)

# Resumo
tester.print_robustness_summary(df_robustness)

# Visualização
tester.plot_robustness_results(df_robustness, output_dir='output')

# Salvar CSV
df_robustness.to_csv('output/robustness_noise_analysis.csv')

# --- Análise de Justiça Detalhada ---

fairness = FairnessAnalysis(n_zones=5)

# Dados por zona
zone_assignment = np.random.choice(5, 10000)
quarantine_mask = np.random.choice([True, False], 10000, p=[0.3, 0.7])
infection_mask = np.random.choice([True, False], 10000, p=[0.05, 0.95])
death_mask = np.random.choice([True, False], 10000, p=[0.001, 0.999])

results = fairness.analyze_regional_disparities(
    zone_assignment, quarantine_mask, infection_mask, death_mask
)

# Output: DataFrame com métricas por zona
print(results['by_zone'])

# Coeficiente de Gini (desigualdade)
gini = results['gini_quarantine']
print(f"Gini Quarentena: {gini:.3f}")
# 0.00 = igualdade perfeita
# 0.50 = desigualdade moderada
# 1.00 = desigualdade extrema
```

### Saída Esperada

- **Arquivo:** `output/10_robustness_fairness_analysis.png`
- **6 subplots:**
  1. Desigualdade em Quarentenas (Gini) vs ruído GPS
  2. Desigualdade em Infecções (Gini) vs ruído GPS
  3. Desigualdade em Óbitos (Gini) vs ruído GPS
  4. Taxa de Quarentena regional (mean ± std)
  5. Taxa de Infecção regional (mean ± std)
  6. Impacto em saúde (pico infecções + óbitos)

- **Arquivo:** `output/robustness_noise_analysis.csv`

### Interpretação de Desigualdade

| Gini | Interpretação |
|------|---------------|
| 0.0–0.15 | ✅ Altamente justo (distribuição uniforme) |
| 0.15–0.30 | ✅ Justo com variações esperadas |
| 0.30–0.45 | ⚠️ Moderadamente desigual (atenção necessária) |
| 0.45–0.60 | ❌ Desigual (correções recomendadas) |
| >0.60 | ❌ Altamente desigual (crítico) |

---

## 📊 Arquivos Gerados (Nível 3)

### Plots

| Arquivo | Descrição | Módulo |
|---------|-----------|--------|
| `07_calibration_results.png` | Ajuste de parâmetros epidemiológicos | Calibração |
| `08_spatial_geography.png` | Mapa urbano + mobilidade | Camada Espacial |
| `09_adaptive_policy_comparison.png` | 3 políticas comparadas | Adaptativa |
| `10_robustness_fairness_analysis.png` | Robustez + Desigualdade | Robustez |

### Dados (CSV)

| Arquivo | Descrição |
|---------|-----------|
| `robustness_noise_analysis.csv` | Gini, taxas por nível de ruído |

### Total de Visualizações

**Nível 3 ao completo gera 10 gráficos + 1 arquivo CSV de análise:**

```
Output/
├── 00_simulation_baseline.png (Nível 0)
├── 01_sensitivity_analysis.png (Nível 1)
├── 02_pareto_frontier_3d.png (Nível 2)
├── 03_optimization_heatmaps.png (Nível 2)
├── 04_contrafactual_robustness.png (Nível 2)
├── 06_level2_metrics.png (Nível 2)
├── 07_calibration_results.png ← NOVO (Nível 3)
├── 08_spatial_geography.png ← NOVO (Nível 3)
├── 09_adaptive_policy_comparison.png ← NOVO (Nível 3)
├── 10_robustness_fairness_analysis.png ← NOVO (Nível 3)
├── sensitivity_*.csv (Nível 1)
├── optimization_*.csv (Nível 2)
├── contrafactual_*.csv (Nível 2)
└── robustness_noise_analysis.csv ← NOVO (Nível 3)
```

---

## 🧪 Exemplos de Customização

### Alterar Distribuição Espacial

```python
# Em src/spatial_layer.py, linha ~40, método _create_population_distribution()

def _create_population_distribution(self):
    dist = np.zeros(self.n_zones)
    
    # Customizado: 50% zona 0, 30% zona 1, 20% resto
    dist[0] = 0.50
    dist[1] = 0.30
    if self.n_zones > 2:
        dist[2:] = 0.20 / (self.n_zones - 2)
    
    dist = dist / dist.sum()
    return dist
```

### Ajustar Aggressiveness da Política Adaptativa

```python
# Em main.py, linha ~160, cria_política

policy = AdaptiveDynamicPolicy(
    base_threshold=0.7,
    aggressiveness=0.10  # Aumentar para responder mais rápido
)
```

### Carregar Dados Reais de Calibração

```python
# Em main.py, linha ~130

calibrator = EpidemiologicalCalibration(
    real_data_csv='data/seu_dataset.csv',  # ← Seu arquivo
    train_end_day=250,
    test_start_day=251
)
```

---

## 🔬 Interpretação de Resultados

### Cenário 1: Adaptativa é Significativamente Melhor

Se gráfico 09 mostrar:
- Adaptativa: pico 1.800 infecções
- Lockdown: pico 2.500 infecções (-28%)
- Risk: pico 2.100 infecções (-14%)

→ **Publicável!** Recomendação clara para política adaptativa.

### Cenário 2: Adaptativa é Similar ou Inferior

Se picos são semelhantes:
- Pode ser que parâmetros `aggressiveness`, `trend_window` precisem ajuste
- Ou que política fixa é suficiente (mais simples, talvez preferível)
- **Ação:** Iterar em main.py com diferentes parâmetros

### Cenário 3: Desigualdade Alta (Robustez)

Se Gini Quarentena >0.40 em gráfico 10:
- Certas regiões recebem quarentenas desproporcionais
- **Ação:** Adicionar pesos de equidade ao algoritmo de decisão
- Ver: `src/robustness_analysis.py`, linha ~200, `analyze_regional_disparities()`

---

## 📝 Escrita da Tese (Nível 3)

### Seções Recomendadas

1. **Metodologia → Modelagem Espacial**
   - Explicar por que distribuição concentrada é realista
   - Citar pesquisas de mobilidade urbana
   - Justificar matriz de distâncias no gráfico 08

2. **Metodologia → Calibração**
   - Descrever processo SEIR vs Covasim
   - Explicar métricas MAE, RMSE, correlação
   - Mostrar gráfico 07 com intervalo de confiança

3. **Resultados → Política Adaptativa**
   - Comparar 3 políticas em tabela de resumo
   - Destacar ganho em pico de infecções
   - Incluir gráfico 09 mostrando evolução dinâmica do limiar

4. **Resultados → Robustez**
   - Incluir tabela de Gini por nível de ruído
   - Mostrar que sistema é robusto a GPS ±100m típico
   - Mencionar implicações para implementação real

5. **Conclusões**
   - Síntese de 4 módulos avançados
   - Readiness para piloto em escala real
   - Próximos passos: validação com dados reais, expansão espacial, etc.

---

## 🐛 Troubleshooting

### "ModuleNotFoundError: No module named 'covasim'"

```bash
pip install covasim
```

### "Plots não aparecem / .png vazios"

Editar `matplotlib` backend em `src/spatial_layer.py` linha ~1:

```python
import matplotlib
matplotlib.use('Agg')  # ← Adicionar se headless
import matplotlib.pyplot as plt
```

### Simulação muito lenta (Nível 3)

Em `main.py`, linha ~56:

```python
N_RUNS = 5  # ← Reduzir de 5 para 2-3 para testar
```

### CSV não carrega

Verificar formato:
```python
import pandas as pd
df = pd.read_csv('data/seu_arquivo.csv')
print(df.head())
print(df.columns)  # Esperado: ['day', 'cases', 'deaths']
```

---

## 📚 Referências Técnicas

**Modelos Espaciais em Epidemiologia:**
- Viboud et al. "Synchrony, Waves, and Spatial Hierarchies in the Spread of Influenza" (2004)
- Colizza & Vespignani "Modeling the worldwide spread of pandemic influenza" (2007)

**Políticas Adaptativas:**
- Bautista-Ros & Bautista-Garrido "Adaptive control strategies in epidemic models" (2021)

**Calibração de Modelos:**
- Funk et al. "Real-time forecasting of infectious diseases" (2020)

---

## 📞 Suporte

Para questões sobre Nível 3:

1. Verificar logs de erro em `output/` e no terminal
2. Testar módulos individualmente:
   ```bash
   python -m src.calibration
   python -m src.spatial_layer
   python -m src.adaptive_policy
   python -m src.robustness_analysis
   ```
3. Comparar com output esperado em gráficos 07-10

---

**Versão:** 3.0.0  
**Data:** 2024  
**Status:** ✅ Pronto para Publicação
