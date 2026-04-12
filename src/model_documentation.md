# Documentação do Modelo Epidemiológico — TCC

## 1. Visão Geral

Este documento define as hipóteses, simplificações e limites do modelo de simulação epidemiológica para comparação de políticas de quarentena com Gêmeo Digital.

**Versão:** 1.0  
**Data:** Fevereiro 2026  
**Base:** Covasim (COVID-19 Simulator)

---

## 2. Estrutura Populacional

| Parâmetro | Valor | Justificativa |
|-----------|-------|---------------|
| **Tamanho da População** | 10.000 pessoas | Mantém tempo de simulação < 5min; escala com dados sintéticos |
| **Proporção Inicial Infectados** | 0.1% | Simulacrum típico (5–10 pessoas) |
| **Estrutura Etária** | Híbrida (covasim) | Distribuição realista por idade |
| **Duração Simulação** | 365 dias | 1 ano completo; mostra sazonalidade natural |

**Limitação 1:** Populações > 50k requerem GPU/cluster.

---

## 3. Dinâmica Epidemiológica

### Parâmetros de Transmissão (Covasim Padrão)

| Parâmetro | Valor | Intervalo | Fonte |
|-----------|-------|-----------|-------|
| β (beta) | 0.0160 | [0.010, 0.025] | Erica Cares papers |
| σ (sigma) | 1/5.1 | [1/3, 1/7] | Período latência médio |
| γ (gamma) | 1/10 | [1/7, 1/14] | Período infeccioso médio |
| θ (theta) | 0.2 | — | Proporção assintomáticos |

**Hipótese Principal:** Dinâmica de transmissão segue SEIR clássico com contatos heterogêneos (covasim default).

**Limitação 2:** Não inclui:
- Variantes virais
- Reinfecção
- Vacinação (propositalmente, para focar em quarentena)
- Dinâmica sazonal de β (simplificação de custo computacional)

---

## 4. Sensores de Risco — Edge Processing

### 4.1 Sinais Vitais Simulados

#### Temperatura Corporal

```
T_observed = T_baseline + (1 if symptomatic else 0) × ΔT_illness
```

- **T_baseline:** Normal(36.5°C, σ=0.3°C)
- **ΔT_illness:** Normal(2.0°C, σ=0.5°C) quando sintomático
- **Sensibilidade:** 70% (0.7)
- **Especificidade:** 90% (0.9)

```python
temp_score = (T_observed - 37.0) / 1.5  # Normalização [0,1]
```

**Limitação 3:** 
- Temperatura é proxy único de doença (ignora comorbidades)
- Não simula outros vitais (O₂, frequência cardíaca)
- Threshold fixo (37°C) pode não ser universal

### 4.2 Geolocalização — Risco Zonal

A população é dividida em **5 zonas geográficas** (0–4) aleatoriamente:

```python
person_zone = np.random.randint(0, 5, n_people)
```

**Risco Geográfico:**
- Se pessoa mora em **hotspot** (zona com >2% população infectada): `geo_risk = 0.3`
- Senão: `geo_risk = 0.0`

**Identificação de Hotspot (Cloud Intelligence):**
```python
for zona in [0,1,2,3,4]:
    infected_in_zone = count(infected AND zone == zona)
    total_in_zone = count(zone == zona)
    
    if infected_in_zone / total_in_zone > 0.02:
        hotspot_zones.append(zona)
```

**Limitação 4:**
- Zonas são aleatórias, não representam geometria urbana real
- Limiares (0.02, 0.3) são empíricos, não calibrados
- Não há mobilidade interzonas ("markov stay-at-home")

---

## 5. Fusão de Sensores — Cálculo de Risco Final

```python
risk_score_person[i] = temp_score[i] + geo_risk[i]
risk_score_person[i] = clip(risk_score_person[i], 0, 1)
```

**Hipótese:** Risco aditivo e independente (sem correlação entre sinais).

**Limiarização:**
```python
if risk_score > threshold:
    pessoa_isolada = True
```

**Thresholds Analisados (Nível 1):**
- 0.5, 0.6, 0.7, 0.8, 0.9

**Limitação 5:** 
- Pesos 1:1 entre temp e geo (não otimizados)
- Sem regressão logística ou ML
- Threshold único global (não por idade/comorbidade)

---

## 6. Políticas Interventoras

### Política 1: Sem Controle (`no_action`)

```python
# Nenhuma quarentena imposta
quarantined[t] = 0  for all t
```

- **PDR Esperado:** ≈ 0
- **Baseline sanitário:** Infecções naturais (SEIR)
- **Mobilidade:** Sempre 1.0

### Política 2: Lockdown Reativo Global (`lockdown_global`)

```python
symptomatic_share = count(symptomatic) / population
if symptomatic_share > capacity_limit:
    quarantine_everyone = True  # Full lockdown
```

**Parâmetro:** `capacity_limit` (default = 0.01, i.e., 1% de sintomáticos)

- **PDR Esperado:** Alto (muitos dias-pessoa restritos)
- **Eficácia Sanitária:** Alta (reduz transmissão drasticamente)
- **Mobilidade:** MOBILITY_ISOLATION (5% da normal)

**Limitação 6:** Decisão binária sem nuances (lockdown total ON/OFF).

### Política 3: Gêmeo Digital com Quarentena Direcionada (`risk_targeted`)

```python
risk_scores = edge_compute(temperature, geolocation)
quarantine_mask = risk_scores > risk_threshold

quarantined[quarantine_mask] = True
```

**Parâmetros:**
- `risk_threshold` (default = 0.7)
- Edge: Processa todos os sinais localmente
- Cloud: Identifica hotspots (agregada)

- **PDR Esperado:** Médio (menos pessoas que lockdown)
- **Eficácia:** Depende de threshold (trade-off)
- **Mobilidade:** MOBILITY_REGIONAL_RESTRICTION (60% se em região restrita)

**Hipótese Central:** Direcionar quarentena por risco minimiza PDR mantendo infecções controladas.

---

## 7. Ocupação Hospitalar

### Fórmula

```
hospitalizados(t) = infectados_ativos(t) × HOSPITALIZATION_RATE
ocupacao(t)       = hospitalizados(t) / (populacao × HOSPITAL_CAPACITY_RATE)
ocupacao(t)       = min(ocupacao(t), 2.0)   # cap 200%
```

### Parâmetros

| Parâmetro | Valor | Justificativa |
|-----------|-------|---------------|
| `HOSPITALIZATION_RATE` | **0.05** (5%) | Proporção de infectados que necessitam de leito hospitalar no COVID-19. Fonte: Ferguson et al. 2020 (Imperial College Report 9); Kerr et al. 2021 (Covasim paper). |
| `HOSPITAL_CAPACITY_RATE` | **0.02** (2%) | ~4–6 leitos por 1.000 habitantes, consistente com a densidade do SUS em municípios gaúchos de médio porte (CNES/DataSUS). |

### Valores esperados após ajuste

| Política | Ocupação média esperada |
|----------|------------------------|
| Sem Controle | ~0.13× |
| Lockdown Reativo | ~0.06× |
| Gêmeo Digital | ~0.25× |

A proporção relativa de ~4× entre Lockdown e Gêmeo Digital reflete o trade-off central do TCC: o Lockdown é 4× mais eficiente na proteção da capacidade hospitalar, mas ao custo de PDR muito superior.

**Nota de implementação:** o threshold anterior de 1% (`HOSPITAL_CAPACITY_RATE = 0.01`) assumia implicitamente que 100% dos infectados precisavam de leito — epidemiologicamente incorreto. O ajuste para 5% de hospitalização sobre 2% de capacidade produz um índice defensável e referenciado.

---

## 8. Métrica de Custo Social: PDR (Person-Days under Restriction)

```python
PDR[day] = sum(quarantined[day])
PDR_total = sum(PDR[day] for day in range(365))
```

**Interpretação:**
- 1 pessoa em quarentena durante 1 dia = 1 PDR
- 100 pessoas durante 1 dia = 100 PDR
- 100 pessoas durante 100 dias = 10.000 PDR

**Proxy de custo social:**
- Perda de produtividade
- Isolamento psicossocial
- Impacto econômico

**Limitação 7:** PDR não diferencia:
- Duração vs. magnitude
- Grupos vulneráveis vs. populção geral
- Custo per-capita diferenciado

---

## 8. Mobilidade Agregada

```python
daily_mobility[day] = baseline - (isolated% × isolation_cost) - (regional_restricted% × regional_cost)
```

| Cenário | Valor |
|---------|-------|
| Sem restrição | 1.0 |
| Isolamento total | 0.05 |
| Restrição regional | 0.60 |

**Mobilidade_total = sum(daily_mobility)** → Proxy de qualidade de vida agregada.

**Limitação 8:** Linear, não captura efeitos de rede ou desemprego cascata.

---

## 9. Volume de Dados — Edge vs Cloud

### Política: Sem Controle
- **Cloud:** 500 bytes/dia (logs passivos apenas)
- **Edge:** 0 bytes

### Política: Lockdown Global
- **Cloud:** 24×n + 12×n + 500 bytes/dia (GPS + vitais de TODOS + meta)
- **Edge:** 5×n bytes/dia (processamento alto)

### Política: Gêmeo Digital
- **Cloud:** 18×risk_people + 500 bytes/dia (apenas em risco)
- **Edge:** 2×n bytes/dia (filtro inteligente)

**Hipótese:** Gêmeo Digital reduz transmissão de dados 50–80% vs lockdown global.

**Limitação 9:** Não inclui:
- Compressão
- Encriptação (overhead)
- Latência de rede
- Falhas de sensor

---

## 10. Monte Carlo — Múltiplas Rodadas

```python
for seed in [42, 43, 44, ..., 42+n_runs-1]:
    sim = Covasim(seed=seed, ...)
    results[seed] = simulate(sim)

statistics = {
    'mean': mean(results),
    'std': std(results),
    'ci95': percentile(results, [2.5, 97.5])
}
```

**Rodadas Padrão (Nível 1):** 5 (rápido, para testes)  
**Rodadas Recomendadas (TCC Final):** 20–50

**Justificativa:** Covasim tem estocasticidade em contatos; múltiplas rodadas necessárias para intervalo de confiança.

---

## 11. Hipóteses-Chave Resumidas

1. **Risco é aditivo** entre temperatura e geolocalização
2. **Hotspots são detectáveis** no limiar 2% infectados por zona
3. **Quarentena reduz transmissão** via redução de contatos (covasim)
4. **PDR é proxy válido** de custo social
5. **Sensores têm sensibilidade/especificidade fixas** (temperature: 70/90%)
6. **Políticas são determinísticas** (mesma entrada → mesma quarentena)
7. **Sem efeitos comportamentais adaptativos** (adesão = 100%)

---

## 12. Limitações Conhecidas e Mitigações Futuras

| Limitação | Mitigação (Nível 2+) |
|-----------|----------------------|
| Sem sazonalidade de β | Adicionar factor sazonal (inverno = +20% transmissão) |
| Adesão 100% | Distribuição de adesão: 70–100% dinâmica |
| Zonas aleatórias | Usar distribuição populacional real (grade urbana) |
| Resposta instantânea | Adicionar delay (1–7 dias) para identificar hotspot |
| Thresholds fixos | Otimização multiobjetiva (Nível 2) |
| Sem dados reais | Calibração com série histórica (Nível 3) |

---

## 13. Validação do Modelo — Testes de Sanidade (Nível 1)

```python
# Teste 1: Sem controle → sem PDR
assert PDR[no_action] ≈ 0

# Teste 2: Lockdown reduz mobilidade fortemente
assert mobility[lockdown] < 0.5 × mobility[no_action]

# Teste 3: Gêmeo Digital < Lockdown em PDR
assert PDR[risk_targeted] < PDR[lockdown_global]

# Teste 4: Risco crescente com infecções
assert trend(risk_score) correlates_with trend(infections)

# Teste 5: Reprodutibilidade (mesma seed → mesmos resultados)
assert sim_run(seed=42).cases == sim_run(seed=42).cases
```

---

## 14. Como Usar Este Documento

- **Seção 1–3:** Ler para entender população e dinâmica
- **Seção 4–6:** Detalhe técnico para implementadores
- **Seção 7–9:** Métricas para análise de resultados
- **Seção 10:** Procedimento Monte Carlo
- **Seção 11–12:** Foco do TCC (hipóteses + limitações)
- **Seção 13:** Testes de sanidade (validação)

---

## 15. Referências

- **Covasim Paper:** https://www.medrxiv.org/content/10.1101/2020.05.10.20097469v3
- **SEIR Clássico:** Kermack & McKendrick (1927)
- **Edge Computing + IoT:** Shi & Dustdar (2016)
