import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os

def save_and_plot(scenarios, output_dir='output'):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # ← AQUI (antes dos gráficos)
    print_summary_insights(scenarios)
    print_summary_table(scenarios)  # ← ADICIONE ISSO
    
    # Aumentamos a altura da figura para caber mais gráficos
    fig = plt.figure(figsize=(18, 20))
    gs = fig.add_gridspec(5, 3, hspace=0.4, wspace=0.3)
    
    # 1. Curva Sanitária
    ax1 = fig.add_subplot(gs[0, :2])
    for sc in scenarios:
        days = sc['days']
        mean = sc['mean_cases']
        std = sc['std_cases']
        ax1.plot(days, mean, label=sc['label'], linewidth=2.5)
        ax1.fill_between(days, mean - std, mean + std, alpha=0.2)
    ax1.set_title("1. Impacto Sanitário: Casos Ativos", fontsize=12, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # 2. Custo Social
    ax2 = fig.add_subplot(gs[0, 2])
    pdr_totals = [s['mean_pdr_total'] for s in scenarios]
    labels = [s['label'] for s in scenarios]
    colors = ['red', 'orange', 'green']
    bars = ax2.bar(labels, pdr_totals, color=colors, alpha=0.7, edgecolor='black')
    ax2.set_title("2. Custo Social Total (PDR)", fontsize=12, fontweight='bold')
    ax2.tick_params(axis='x', rotation=15)
    for bar in bars:
        ax2.text(bar.get_x() + bar.get_width()/2., bar.get_height(), f'{int(bar.get_height()):,}', ha='center', va='bottom', fontsize=9)
    
    # 3. Série PDR
    ax3 = fig.add_subplot(gs[1, :2])
    for sc in scenarios:
        pdr = sc['mean_pdr_ts']
        ax3.plot(sc['days'][:len(pdr)], pdr, label=sc['label'], linewidth=2)
    ax3.set_title("3. Evolução do Isolamento Diário", fontsize=12, fontweight='bold')
    ax3.grid(True, alpha=0.3)
    
    # 4. Total Infecções
    ax4 = fig.add_subplot(gs[1, 2])
    inf_totals = [s['mean_inf_total'] for s in scenarios]
    bars = ax4.bar(labels, inf_totals, color=colors, alpha=0.7, edgecolor='black')
    ax4.set_title("4. Total de Infecções", fontsize=12, fontweight='bold')
    ax4.tick_params(axis='x', rotation=15)
    for bar in bars:
        ax4.text(bar.get_x() + bar.get_width()/2., bar.get_height(), f'{int(bar.get_height()):,}', ha='center', va='bottom', fontsize=9)

    # 5. Trade-off Plot (NOVO - GRÁFICO MATADOR)
    ax5 = fig.add_subplot(gs[2, :2])
    pdr_vals = [s['mean_pdr_total'] for s in scenarios]
    inf_vals = [s['mean_inf_total'] for s in scenarios]
    colors_scatter = ['red', 'orange', 'green']
    markers_scatter = ['o', 's', '^']
    for i, sc in enumerate(scenarios):
        ax5.scatter(pdr_vals[i], inf_vals[i], s=300, c=colors_scatter[i], marker=markers_scatter[i], 
                   alpha=0.8, edgecolors='black', linewidth=2, label=sc['label'])
    ax5.set_xlabel('Person-Days under Restriction (Custo Social)', fontsize=11, fontweight='bold')
    ax5.set_ylabel('Total de Infecções', fontsize=11, fontweight='bold')
    ax5.set_title("5. Trade-off: Custo Social vs Impacto Sanitário", fontsize=12, fontweight='bold')
    ax5.grid(True, alpha=0.3)
    ax5.legend(fontsize=10)

    # 6. Consumo de Dados
    ax6 = fig.add_subplot(gs[2, 2])
    x = np.arange(len(labels))
    width = 0.35
    cloud_data = [s['mean_data_cloud']/(1024*1024) for s in scenarios]
    edge_data = [s['mean_data_edge']/(1024*1024) for s in scenarios]
    ax6.bar(x - width/2, cloud_data, width, label='Cloud', color='skyblue', edgecolor='black')
    ax6.bar(x + width/2, edge_data, width, label='Edge', color='lightgreen', edgecolor='black')
    ax6.set_ylabel('Dados (MB)', fontsize=11, fontweight='bold')
    ax6.set_title("6. Consumo de Dados (MB)", fontsize=12, fontweight='bold')
    ax6.set_xticks(x)
    ax6.set_xticklabels(labels)
    ax6.legend(fontsize=10)
    ax6.tick_params(axis='x', rotation=15)

    # 7. Heatmap Espacial (se disponível)
    if scenarios[2].get('sample_zone_history') is not None:
        # Linha dedicada para evitar sobreposição com gráficos de mobilidade
        ax7 = fig.add_subplot(gs[4, :])
        zone_hist = scenarios[2]['sample_zone_history']
        im = ax7.imshow(zone_hist, aspect='auto', cmap='RdYlGn_r', interpolation='nearest')
        ax7.set_title("8. Dinâmica Espacial (Gêmeo Digital - Exemplo de Amostra)", fontsize=12, fontweight='bold')
        ax7.set_ylabel('Zona Geográfica', fontsize=11, fontweight='bold')
        ax7.set_xlabel('Dias de Simulação', fontsize=11, fontweight='bold')
        plt.colorbar(im, ax=ax7, label='Infecções por Zona')

    # ← NOVO: Gráfico 6 - Série Temporal de Mobilidade
    ax6 = fig.add_subplot(gs[3, :2])
    for sc in scenarios:
        mobility = sc['mean_mobility_ts']
        ax6.plot(sc['days'][:len(mobility)], mobility, label=sc['label'], linewidth=2.5)
    ax6.set_title("6. Evolução da Mobilidade (Perda por Restrições)", fontsize=12, fontweight='bold')
    ax6.set_ylabel('Mobilidade (0=confinado, 1=normal)', fontsize=10)
    ax6.set_xlabel('Dias', fontsize=10)
    ax6.grid(True, alpha=0.3)
    ax6.legend(fontsize=10)
    
    # ← NOVO: Gráfico 7 - Mobilidade Total Acumulada
    ax7 = fig.add_subplot(gs[3, 2])
    mob_totals = [s['mean_mobility_total'] for s in scenarios]
    labels = [s['label'] for s in scenarios]
    colors = ['red', 'orange', 'green']
    bars = ax7.bar(labels, mob_totals, color=colors, alpha=0.7, edgecolor='black')
    ax7.set_title("7. Mobilidade Total Acumulada", fontsize=12, fontweight='bold')
    ax7.set_ylabel('Mobilidade (dias × unidade)', fontsize=10)
    ax7.tick_params(axis='x', rotation=15)
    for bar in bars:
        ax7.text(bar.get_x() + bar.get_width()/2., bar.get_height(), 
                f'{int(bar.get_height()):,}', ha='center', va='bottom', fontsize=9)

    plt.savefig(f'{output_dir}/00_dashboard_completo.png', dpi=300, bbox_inches='tight')
    print(f"✅ Dashboard salvo: {output_dir}/00_dashboard_completo.png")
    plt.close()
    
    # ← NOVO: Plota trade-off separado em alta qualidade
    plot_tradeoff(scenarios)

def plot_tradeoff(scenarios):
    """
    GRÁFICO MATADOR DO TCC: Trade-off entre Custo Social e Impacto Sanitário
    
    Eixo X: Person-Days under Restriction (PDR) - Custo Social
    Eixo Y: Total de Infecções - Impacto Sanitário
    
    Mostra que Gêmeo Digital fica melhor: menos restrição, infecções similares
    """
    import matplotlib.pyplot as plt
    
    fig, ax = plt.subplots(figsize=(11, 8))
    
    colors = ['#d62728', '#ff7f0e', '#2ca02c']  # Red, Orange, Green
    markers = ['o', 's', '^']
    sizes = [600, 650, 600]
    
    # Extrai dados
    pdr_values = [s['mean_pdr_total'] for s in scenarios]
    inf_values = [s['mean_inf_total'] for s in scenarios]
    labels = [s['label'] for s in scenarios]
    
    # Plota pontos
    for i, sc in enumerate(scenarios):
        ax.scatter(
            pdr_values[i], 
            inf_values[i],
            s=sizes[i],
            c=colors[i],
            marker=markers[i],
            alpha=0.85,
            edgecolors='black',
            linewidth=3,
            label=labels[i],
            zorder=3,
            clip_on=False
        )
        
        # Adiciona número ao ponto
        ax.text(
            pdr_values[i], 
            inf_values[i] + 1000,
            f"{int(inf_values[i]):,}",
            ha='center',
            fontsize=10,
            fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.3', facecolor=colors[i], alpha=0.2, edgecolor='none')
        )
    
    # Eixos e labels
    ax.set_xlabel('Person-Days under Restriction (PDR)\nCusto Social →', 
                  fontsize=13, fontweight='bold')
    ax.set_ylabel('Total de Infecções\nImpacto Sanitário →', 
                  fontsize=13, fontweight='bold')
    ax.set_title('5. Trade-off: Custo Social vs Eficácia Sanitária', 
                 fontsize=14, fontweight='bold', pad=20)
    
    # Grid
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)
    ax.set_axisbelow(True)
    
    # Legenda
    ax.legend(fontsize=12, loc='upper right', framealpha=0.95, edgecolor='black', fancybox=True)
    
    # Anotação: região ideal
    ax.text(
        0.5, 0.05,
        '← Ideal: Menor PDR + Infecções Controladas',
        transform=ax.transAxes,
        fontsize=11,
        ha='center',
        va='bottom',
        bbox=dict(boxstyle='round,pad=0.8', facecolor='#90EE90', alpha=0.4, edgecolor='green', linewidth=2),
        fontweight='bold',
        color='darkgreen'
    )
    
    # Seta apontando para Gêmeo Digital
    if len(scenarios) >= 3:
        ax.annotate(
            '',
            xy=(pdr_values[2]*0.95, inf_values[2]*1.02),
            xytext=(pdr_values[2]*1.3, inf_values[2]*1.15),
            arrowprops=dict(arrowstyle='->', lw=2.5, color='green', alpha=0.7)
        )
        ax.text(
            pdr_values[2]*1.35,
            inf_values[2]*1.18,
            'Solução Proposta',
            fontsize=10,
            fontweight='bold',
            color='green',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgreen', alpha=0.6)
        )
    
    # Formata eixos com separador de milhares
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{int(x/1e6):.1f}M' if x >= 1e6 else f'{int(x):,}'))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{int(x/1000):.0f}k' if x >= 1000 else f'{int(x):,}'))
    
    plt.tight_layout()
    plt.savefig(f'output/05_tradeoff_custo_vs_saude.png', dpi=300, bbox_inches='tight')
    print("✅ Gráfico salvo: 05_tradeoff_custo_vs_saude.png")
    plt.close()


def print_summary_insights(scenarios):
    """
    Imprime insights matemáticos do trade-off COM MOBILIDADE.
    """
    print("\n" + "="*120)
    print("📊 ANÁLISE DE TRADE-OFF: INSIGHTS PRINCIPAIS")
    print("="*120)
    
    # Valida índices
    if len(scenarios) < 3:
        print("❌ Erro: Precisa de 3 cenários (Sem Controle, Lockdown, Gêmeo Digital)")
        return
    
    lockdown_pdr = scenarios[1]['mean_pdr_total']
    gemeo_pdr = scenarios[2]['mean_pdr_total']
    
    lockdown_inf = scenarios[1]['mean_inf_total']
    gemeo_inf = scenarios[2]['mean_inf_total']
    
    lockdown_mob = scenarios[1]['mean_mobility_total']
    gemeo_mob = scenarios[2]['mean_mobility_total']
    
    # Economia de PDR
    if lockdown_pdr > 0:
        economia_pdr = ((lockdown_pdr - gemeo_pdr) / lockdown_pdr) * 100
    else:
        economia_pdr = 0
    
    # Diferença em infecções (em valores absolutos E percentuais)
    diff_inf_abs = gemeo_inf - lockdown_inf
    if lockdown_inf > 0:
        pct_diff_inf = (diff_inf_abs / lockdown_inf) * 100
    else:
        pct_diff_inf = 0
    
    # Ganho em mobilidade
    if lockdown_mob > 0:
        ganho_mob = ((gemeo_mob - lockdown_mob) / lockdown_mob) * 100
    else:
        ganho_mob = 0
    
    print(f"\n🎯 GÊMEO DIGITAL vs LOCKDOWN REATIVO:\n")
    print(f"   ✅ Economia em Person-Days:    {economia_pdr:.1f}%")
    print(f"      ({int(lockdown_pdr):,} → {int(gemeo_pdr):,} dias)")
    print(f"\n   📈 Diferença em Infecções:     {pct_diff_inf:+.1f}% ({int(diff_inf_abs):+,} casos)")
    print(f"      ({int(lockdown_inf):,} → {int(gemeo_inf):,} infecções)")
    print(f"\n   🚶 Ganho em Mobilidade:        {ganho_mob:+.1f}%")
    print(f"      ({int(lockdown_mob):,} → {int(gemeo_mob):,} unidades)")
    
    # ← LÓGICA MELHORADA
    print(f"\n   💬 ANÁLISE:")
    
    if economia_pdr > 50 and pct_diff_inf < 20:
        print(f"       ✨ EXCELENTE: {economia_pdr:.0f}% menos restrição com")
        print(f"                    aumento ACEITÁVEL de apenas {pct_diff_inf:.1f}% nas infecções")
    elif economia_pdr > 20 and pct_diff_inf < 50:
        print(f"       ✅ BOM: {economia_pdr:.0f}% menos restrição social,")
        print(f"              embora com {pct_diff_inf:.1f}% mais infecções")
    elif pct_diff_inf > 100:
        print(f"       ❌ CRÍTICO: Gêmeo Digital resulta em {pct_diff_inf:.0f}% MAIS infecções!")
        print(f"                  Política precisa ser revista.")
    else:
        print(f"       ⚠️  Trade-off moderado: {economia_pdr:.0f}% menos restrição por")
        print(f"                              {abs(pct_diff_inf):.1f}% de variação nas infecções")
    
    print("\n" + "="*120 + "\n")


def print_summary_table(scenarios):
    """
    Tabela final comparativa para o TCC.
    """
    import pandas as pd
    
    data = []
    for sc in scenarios:
        data.append({
            'Política': sc['label'],
            'Total Infectados': f"{int(sc['mean_inf_total']):,}",
            'PDR (Person-Days)': f"{int(sc['mean_pdr_total']):,}",
            'Mobilidade Total': f"{int(sc['mean_mobility_total']):,}",
            'Dados Cloud (MB)': f"{sc['mean_data_cloud']/(1024*1024):.2f}",
            'Dados Edge (MB)': f"{sc['mean_data_edge']/(1024*1024):.2f}",
        })
    
    df = pd.DataFrame(data)
    
    print("\n" + "="*140)
    print("TABELA COMPARATIVA: RESUMO DE POLÍTICAS")
    print("="*140)
    print(df.to_string(index=False))
    print("="*140)
    
    # ← CORREÇÃO: Usar índices corretos
    if len(scenarios) >= 3:
        lockdown_pdr = scenarios[1]['mean_pdr_total']  # Índice 1 = Lockdown
        gemeo_pdr = scenarios[2]['mean_pdr_total']     # Índice 2 = Gêmeo
        
        if lockdown_pdr > 0:
            economia = ((lockdown_pdr - gemeo_pdr) / lockdown_pdr) * 100
            print(f"\n💡 INSIGHT PRINCIPAL:")
            print(f"   Gêmeo Digital reduz {economia:.1f}% do custo social")
            print(f"   De {int(lockdown_pdr):,} para {int(gemeo_pdr):,} person-days\n")
    
    # Salva em CSV
    df.to_csv('output/tabela_comparativa.csv', index=False)
    print(f"✅ Tabela salva em: output/tabela_comparativa.csv\n")


def save_and_plot_level2_metrics(scenarios_by_mode, output_dir='output'):
    """
    NÍVEL 2: Plota métricas adicionais com intervalos de confiança.
    
    scenarios_by_mode : dict
        {
            'base': [scenarios base, cenários com contrafactuais],
            'optimization': [resultados de otimização],
        }
    
    Cria gráficos adicionais mostrando:
    - Intervalos de confiança 95%
    - Métricas hospitalares
    - Estabilidade de política
    """
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    if 'base' not in scenarios_by_mode:
        print("⚠️  Nenhum cenário base para plotar Level 2")
        return
    
    scenarios = scenarios_by_mode['base']
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('NÍVEL 2: Métricas Adicionais de Qualidade', 
                 fontsize=14, fontweight='bold')
    
    colors = ['red', 'orange', 'green']
    labels = [s['label'] for s in scenarios]
    
    # Plot 1: Hospital Occupancy
    ax = axes[0, 0]
    hospital_means = []
    hospital_stds = []
    for sc in scenarios:
        hosp_list = sc.get('hospital_occupancy', [0])
        hospital_means.append(np.mean(hosp_list))
        hospital_stds.append(np.std(hosp_list))
    
    bars = ax.bar(labels, hospital_means, yerr=hospital_stds, 
                  color=colors, alpha=0.7, edgecolor='black', capsize=10)
    ax.axhline(y=1.0, color='red', linestyle='--', linewidth=2, label='Capacidade Máxima')
    ax.set_ylabel('Ocupação Hospitalar', fontweight='bold')
    ax.set_title('1. Carga Hospitalar (ocupação % × 100)', fontweight='bold')
    ax.legend(fontsize=9)
    ax.tick_params(axis='x', rotation=15)
    
    # Plot 2: Days in Critical Hotspot
    ax = axes[0, 1]
    hotspot_means = []
    hotspot_stds = []
    for sc in scenarios:
        hotspot_list = sc.get('days_in_hotspot_critical', [0])
        hotspot_means.append(np.sum(hotspot_list))  # Total de dias em hotspot
        hotspot_stds.append(np.std(hotspot_list))
    
    bars = ax.bar(labels, hotspot_means, yerr=hotspot_stds,
                  color=colors, alpha=0.7, edgecolor='black', capsize=10)
    ax.set_ylabel('Dias em Hotspot Crítico', fontweight='bold')
    ax.set_title('2. Dinâmica Espacial (total de dias críticos)', fontweight='bold')
    ax.tick_params(axis='x', rotation=15)
    
    # Plot 3: Policy Reversals (Estabilidade)
    ax = axes[0, 2]
    reversals = []
    for sc in scenarios:
        rev_list = sc.get('policy_reversals', [0])
        reversals.append(rev_list[-1] if rev_list else 0)
    
    bars = ax.bar(labels, reversals, color=colors, alpha=0.7, edgecolor='black')
    ax.set_ylabel('Número de Reversões (ON/OFF)', fontweight='bold')
    ax.set_title('3. Estabilidade de Política', fontweight='bold')
    ax.tick_params(axis='x', rotation=15)
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{int(height)}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # Plot 4: Hospital Occupancy Time Series
    ax = axes[1, 0]
    days = scenarios[0]['days']
    for idx, sc in enumerate(scenarios):
        hosp_ts = sc.get('hospital_occupancy', np.zeros(len(days)))
        if len(hosp_ts) < len(days):
            hosp_ts = np.pad(hosp_ts, (0, len(days) - len(hosp_ts)), mode='edge')
        ax.plot(days, hosp_ts, label=sc['label'], linewidth=2.5, color=colors[idx])
    
    ax.axhline(y=1.0, color='red', linestyle='--', linewidth=2, alpha=0.5)
    ax.set_xlabel('Dias', fontweight='bold')
    ax.set_ylabel('Ocupação Hospitalar', fontweight='bold')
    ax.set_title('4. Série Temporal: Carga Hospitalar', fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Plot 5: Hotspot Criticality Time Series
    ax = axes[1, 1]
    for idx, sc in enumerate(scenarios):
        hotspot_ts = sc.get('days_in_hotspot_critical', np.zeros(len(days)))
        if len(hotspot_ts) < len(days):
            hotspot_ts = np.pad(hotspot_ts, (0, len(days) - len(hotspot_ts)), mode='edge')
        ax.plot(days, hotspot_ts, label=sc['label'], linewidth=2, color=colors[idx], alpha=0.7)
    
    ax.set_xlabel('Dias', fontweight='bold')
    ax.set_ylabel('Número de Zonas Críticas', fontweight='bold')
    ax.set_title('5. Série Temporal: Dinâmica Espacial', fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Plot 6: Reversals Time Series
    ax = axes[1, 2]
    for idx, sc in enumerate(scenarios):
        reversals_ts = sc.get('policy_reversals', np.zeros(len(days)))
        if len(reversals_ts) < len(days):
            reversals_ts = np.pad(reversals_ts, (0, len(days) - len(reversals_ts)), mode='edge')
        ax.step(days, reversals_ts, label=sc['label'], linewidth=2, color=colors[idx], where='post')
    
    ax.set_xlabel('Dias', fontweight='bold')
    ax.set_ylabel('Reversões Acumuladas', fontweight='bold')
    ax.set_title('6. Série Temporal: Estabilidade', fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/06_level2_metrics.png', dpi=300, bbox_inches='tight')
    print(f"\n✅ Gráfico Level 2 salvo: {output_dir}/06_level2_metrics.png")
    plt.close()
