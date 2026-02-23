# NÍVEL 2 — Versão Boa (Recomendada) do TCC

## Status de Implementação

✅ **Completo e testável**

## O que é Novo em Relação a Nível 1

### Novos Recursos

#### 1. **Otimização Multiobjetivo**
- Varredura automática de parâmetros (`risk_threshold` e `capacity_limit`)
- Geração automática de **Fronteira de Pareto** 3D
- Identificação de configurações ótimas para cada política
- Heatmaps mostrando impacto de cada parâmetro

#### 2. **Cenários Contrafactuais (Robustez)**
- **Sazonalidade** (inverno: -20% mobilidade, +20% transmissão)
- **Adesão Variável** (70-80% das pessoas aderem às medidas)
- **Atrasos de Resposta** (1-7 dias para identificação)
- **Pior Caso** (combinação de todos os acima)

#### 3. **Métricas Adicionais de Qualidade**
- **Ocupação Hospitalar** (dias acima de capacidade)
- **Dinâmica Espacial** (dias em hotspot crítico >5% infectados)
- **Estabilidade de Política** (alternâncias excessivas ON/OFF)

#### 4. **Visualizações Avançadas**
- Intervalos de confiança 95% nos gráficos
- Série temporal de métricas hospitalares
- Comparação de robustez entre políticas

---

## Como Executar

### 1. Apenas Cenários Base (Rápido - 2-5 min)
```bash
python main.py
```

**Saída:** Dashboard básico + análise de decisão

### 2. Nível 1 + Análise de Sensibilidade (Médio - 15-20 min)
```bash
python main.py sensitivity
```

**Adicionais:** Gráficos de sensibilidade de parâmetros

### 3. NÍVEL 2 COMPLETO: Base + Otimização + Contrafactuais (Longo - 30-60 min)
```bash
python main.py level2
```

**Adicionais:**
- `02_pareto_frontier_3d.png` — Fronteira de Pareto 3D
- `03_optimization_heatmaps.png` — Otimização de parâmetros
- `04_contrafactual_robustness.png` — Robustez contra adversidades
- `06_level2_metrics.png` — Métricas hospitalares e estabilidade
- CSV com resultados detalhados

---

## Entender os Resultados do Nível 2

### Fronteira de Pareto 3D (`02_pareto_frontier_3d.png`)

**O que mostra:**
- **Eixo X:** PDR (custo social) — idealmente BAIXO
- **Eixo Y:** Infecções totais — idealmente BAIXO
- **Eixo Z:** Mobilidade acumulada — idealmente ALTO

**Pontos Pareto-ótimos:** Aqueles que não são dominados por outro em nenhum eixo.

**Interpretação:**
- Vermelho (Lockdown): Alta eficácia sanitária, mas custo social muito alto
- Verde (Gêmeo Digital): Melhor balanço nas 3 dimensões
- Objetivo: ficar no "canto" verde-esquerdo-superior do espaço

### Otimização de Parâmetros (`03_optimization_heatmaps.png`)

**Linha 1 (Lockdown — variando `capacity_limit`):**
- Coluna 1: Como infecções mudam com threshold
- Coluna 2: Como PDR muda (trade-off)
- Coluna 3: Como mobilidade varia (qualidade de vida)

**Linha 2 (Gêmeo Digital — variando `risk_threshold`):**
- Mesmo padrão mas com risk_threshold

**Como ler:**
- Curva plana = parâmetro não importa muito
- Curva acentuada = parâmetro é crítico
- "Cotovelo" = melhor trade-off (Pareto-ótimo)

### Robustez contra Contrafactuais (`04_contrafactual_robustness.png`)

**Cenários testados:**
1. **Baseline (Ideal)** — Sem adversidades
2. **Inverno** — Menos mobilidade, mais transmissão
3. **Adesão Baixa (70%)** — Nem todos obedecem quarentena
4. **Resposta Atrasada (3 dias)** — Demora em detectar hotspot
5. **Resposta Atrasada (7 dias)** — Atraso maior
6. **Pior Caso** — Tudo junto (inverno + 70% adesão + 7d delay)

**Gráficos (esquerda para direita):**
1. Infecções por cenário (qual política aguenta?)
2. PDR por cenário (qual mantém custos baixos?)
3. Mobilidade por cenário (qual preserva vida?)
4. Ocupação hospitalar (qual não colapsa?)
5. Dias em hotspot crítico (qual mantém zonas estáveis?)
6. Reversões de política (qual é mais estável?)

**Insight:** Política ideal tem linhas baixas em todos cenários.

### Métricas Level 2 (`06_level2_metrics.png`)

**Barra charts (topo):**
- Carga hospitalar média por política
- Dias em hotspot crítico
- Número de reversões de lockdown

**Série temporal (fundo):**
- Como ocupação hospitalar evolui
- Como dinâmica espacial evolui
- Como estabilidade evolui

---

## Arquivo de Saída: CSV de Otimização

### `optimization_lockdown.csv`
```
policy,parameter,param_value,mean_infections,std_infections,mean_pdr,std_pdr,...
Lockdown Reativo,capacity_limit,0.005,3500,200,1300000,60000,...
Lockdown Reativo,capacity_limit,0.01,4200,250,950000,50000,...
...
```

### `optimization_risk_targeted.csv`
```
policy,parameter,param_value,mean_infections,std_infections,mean_pdr,...
Gêmeo Digital,risk_threshold,0.5,3800,150,280000,30000,...
Gêmeo Digital,risk_threshold,0.6,4100,200,250000,35000,...
...
```

**Como usar:**
- Importar em Excel/SQL para análises
- Usar parâmetros ótimos (aqueles com melhor score composto) em produção
- Validar em dados reais

### `contrafactual_*.csv`
```
scenario_name,policy,mean_infections,mean_pdr,mean_mobility,mean_hospital_occupancy,...
Baseline (Ideal),Sem Controle,9500,0,3650,0.85,...
Baseline (Ideal),Lockdown Reativo,4300,950000,1100,0.35,...
Inverno (+Transmissão),Sem Controle,11200,0,2800,1.10,...
...
```

---

## Novos Arquivos Criados

| Arquivo | Descrição | LOC |
|---------|-----------|-----|
| `src/optimization.py` | Otimização multiobjetivo + Pareto | 450+ |
| `src/contrafactual_scenarios.py` | Cenários contrafactuais + robustez | 400+ |
| Expandido `src/digital_twin.py` | Suporte a seasonality, adherence, delay | +60 |
| Expandido `src/simulation.py` | Aceita novos parâmetros + retorna métricas | +20 |
| Expandido `src/analysis.py` | Gráficos Level 2 (métricas hospitalares) | +100 |
| Expandido `main.py` | Integração Level 2 | +40 |

---

## Workflow Recomendado para TCC

### Semana 1: Validar Nível 1
1. Rodar `python main.py` (cenários base)
2. Verificar se valores fazem sentido (sanidade checks)
3. Documenta hipóteses em `src/model_documentation.md`
4. Redige seção de Metodologia

### Semana 2-3: Explorar Nível 2
1. Rodar `python main.py level2` (pode levar até 1h)
2. Entender gráficos de otimização
3. Interpretar cenários contrafactuais
4. Redige seção de Resultados

### Semana 4: Finalizações
1. Rodar com `N_RUNS = 20` (ou mais) para melhor estatística
2. Gerar imagens finais de alta qualidade (300 dpi)
3. Criar figuras resumidas para apresentação

---

## Troubleshooting — Nível 2

### Erro: "ModuleNotFoundError: No module named 'src.optimization'"
→ Arquivo `src/optimization.py` não foi copiado corretamente

### Otimização muito lenta
→ Reduce `N_RUNS` a 2-3 para testes
→ Use somente `python main.py level2 risk_targeted` (testar 1 política)

### Gráfico 3D não aparece bem no monitor
→ Salvo em PNG mesmo assim (check `output/02_pareto_frontier_3d.png`)
→ Abrir em GIMP/Photoshop ou aumentar DPI

### "Dimensões incompatíveis" ao plotar contrafactuais
→ Certifique-se que `N_RUNS` é mesmo valor em todas simulações
→ Arquivo de contrafactual pode estar truncado (rerun)

---

## Conceitos-Chave para o TCC

### Otimização Multiobjetivo
> "Em vez de buscar um único 'melhor' valor de parâmetro, mapeamos a **fronteira Pareto** mostrando todos compromise points viáveis entre objetivos em conflito (infecções vs PDR vs mobilidade)."

### Cenários Contrafactuais
> "Testamos como as políticas se comportam sob **condições adversas realistas** (sazonalidade, baixa adesão, atrasos de detecção) para validar robustez."

### Métricas Hospitalares
> "Além de infecções e PDR, monitoramos **ocupação hospitalar** para garantir que a política não causa colapso do sistema de saúde."

---

## Dados Aproximados de Tempo de Execução

| Comando | Time | N_RUNS | Cenários |
|---------|------|--------|----------|
| `python main.py` | 2-5 min | 5 | 3 |
| `python main.py sensitivity` | 20-30 min | 5 | 3 × 4-5 parâmetros |
| `python main.py level2` | 50-80 min | 5 | 3 + 15 combos + 6×3 contrafactuais |
| `python main.py level2` (N_RUNS=20) | 3-4 horas | 20 | =" |

---

## Frases para Copiar/Colar no TCC

### Metodologia (Nível 2)
> "A análise foi estruturada em três níveis de complexidade: (1) comparação de cenários base, (2) otimização de parâmetros via varredura multiobjetivo mapeando a fronteira Pareto de infecções vs PDR vs mobilidade, e (3) avaliação de robustez através de cenários contrafactuais (sazonalidade, adesão variável, atrasos de resposta)."

### Resultados (Otimização)
> "A otimização paramétrica identificou que a política Gêmeo Digital é não-dominada quando risk_threshold ∈ [0.6, 0.8], atingindo economia de X% em PDR com aumento aceitável de Y% em infecções."

### Robustez
> "A análise contrafactual demonstrou que a política proposta mantém eficácia mesmo sob adversidades: em cenário de inverno com 70% adesão e atraso de 7 dias, a política conseguiu reduzir infecções em Z% comparado ao baseline."

---

## Próximos Passos (Nível 3 — Opcional)

Se houver tempo:
1. **Calibração com dados reais** — Ajustar β com série histórica
2. **Política Adaptativa Temporal** — Threshold muda dinamicamente
3. **Análise de Equidade** — Distribuição de restrições por grupo social
4. **Validação em Dados Holdout** — Teste em período separado

---

Pronto para Nível 2! 🚀
