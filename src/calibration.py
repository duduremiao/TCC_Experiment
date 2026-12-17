"""
Calibração com Dados Reais — Nível 3

Ajusta parâmetros epidemiológicos (β, σ, γ) contra série histórica real
de São Leopoldo/RS (Brasil.io).

Exporta beta calibrado para uso no Covasim (simulation.py).

Fluxo:
    1. Carrega CSV preparado por prepare_data.py
    2. Ajusta beta, sigma, gamma via Nelder-Mead
    3. Valida em período holdout (treino/teste)
    4. Exporta params para Covasim via get_covasim_beta()
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
import matplotlib.pyplot as plt
import os


# ===== PARÂMETROS PADRÃO DO COVASIM =====
COVASIM_DEFAULTS = {
    'beta': 0.016,
    'sigma': 1 / 5.1,   # 1/período_latência
    'gamma': 1 / 10.0,  # 1/período_infeccioso
}

# Faixas plausíveis para COVID-19 (usadas como constraints)
PARAM_BOUNDS = {
    'beta':      (0.005, 0.050),
    'sigma_days': (2.0, 14.0),   # período latência em dias
    'gamma_days': (3.0, 21.0),   # período infeccioso em dias
}


class EpidemiologicalCalibration:
    """
    Calibração de parâmetros epidemiológicos com dados reais.

    Parâmetros:
    -----------
    real_data_csv : str, optional
        Caminho para CSV com colunas: day, daily_cases, cumulative_cases
        (produzido por prepare_data.py)
        Se None, usa dados sintéticos para demonstração.

    train_end_day : int
        Dia final do período de treino (exclusive).
        Padrão: 250 (primeiros ~8 meses)

    test_start_day : int
        Dia inicial do período de validação holdout.
        Padrão: 251

    pop_size : int
        Tamanho da população real da cidade calibrada.
        Padrão: 217409 (São Leopoldo/RS — IBGE)
    """

    def __init__(
        self,
        real_data_csv=None,
        train_end_day=250,
        test_start_day=251,
        pop_size=229000
    ):
        self.train_end_day = train_end_day
        self.test_start_day = test_start_day
        self.pop_size = pop_size

        # Parâmetros iniciais (Covasim padrão)
        self.params_default = COVASIM_DEFAULTS.copy()
        self.params_calibrated = self.params_default.copy()
        self.calibration_done = False
        self.fit_result = None

        # Carregar ou gerar dados
        if real_data_csv and os.path.exists(real_data_csv):
            self.data_real = self._load_real_data(real_data_csv)
            # O arquivo versionado data/sao_leopoldo_covid.csv é a série sintética de fallback
            if os.path.basename(real_data_csv) == 'sao_leopoldo_covid.csv':
                self.data_source = f"arquivo {real_data_csv} (série sintética de fallback; ver data/README.md)"
            else:
                self.data_source = f"arquivo {real_data_csv}"
        else:
            if real_data_csv:
                print(f"  AVISO: {real_data_csv} não encontrado. Usando dados sintéticos.")
            self.data_real = self._generate_synthetic_data()
            self.data_source = "Sintético"

        print(f"\n  Fonte de dados: {self.data_source}")
        print(f"  Dias disponíveis: {len(self.data_real)}")
        print(f"  Período treino:   dias 0 a {train_end_day}")
        print(f"  Período holdout:  dias {test_start_day} a {len(self.data_real)-1}")
        print(f"  Pop. calibração:  {pop_size:,}")

    # =========================================================
    # CARREGAMENTO DE DADOS
    # =========================================================

    def _load_real_data(self, csv_path):
        """Carrega CSV preparado por prepare_data.py."""

        df = pd.read_csv(csv_path)

        # Verificar colunas obrigatórias
        required = ['day', 'daily_cases', 'cumulative_cases']
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(
                f"CSV faltando colunas: {missing}. "
                f"Execute prepare_data.py primeiro."
            )

        # Garantir tipos corretos
        df['day'] = df['day'].astype(int)
        df['daily_cases'] = df['daily_cases'].astype(float)
        df['cumulative_cases'] = df['cumulative_cases'].astype(float)

        # Remover dias com zeros no início (antes do primeiro caso)
        first_case = df[df['cumulative_cases'] > 0].index.min()
        if first_case > 0:
            df = df.iloc[first_case:].reset_index(drop=True)
            df['day'] = range(len(df))

        return df

    def _generate_synthetic_data(self, n_days=365, peak_day=100):
        """Gera série sintética COVID-like para demonstração."""

        days = np.arange(n_days)
        peak_cases = self.pop_size * 0.003

        daily = peak_cases * np.exp(-(days - peak_day)**2 / (2 * 35**2))
        daily += np.random.normal(0, peak_cases * 0.05, n_days)
        daily = np.maximum(daily, 0)

        return pd.DataFrame({
            'day': days,
            'daily_cases': daily.astype(int),
            'cumulative_cases': np.cumsum(daily).astype(int),
        })

    # =========================================================
    # SIMULAÇÃO SEIR INTERNA (para calibração)
    # =========================================================

    def simulate_seir(
        self,
        beta,
        sigma,
        gamma,
        n_days=None,
        pop_size=None,
        init_infected=10
    ):
        """
        Simula modelo SEIR determinístico simples.

        Usado na calibração (mais rápido que Covasim para otimização).
        O beta calibrado é depois passado ao Covasim para as simulações
        de política.

        Retorna:
        --------
        tuple : (daily_cases, daily_infected)
        """

        if n_days is None:
            n_days = len(self.data_real)
        if pop_size is None:
            pop_size = self.pop_size

        S = pop_size - init_infected
        E = 0
        I = init_infected
        R = 0

        daily_cases = []
        daily_infected = []

        for _ in range(n_days):
            dE = beta * S * I / pop_size
            dI = sigma * E
            dR = gamma * I

            daily_cases.append(max(0.0, dI))
            daily_infected.append(max(0.0, I))

            S = max(0.0, S - dE)
            E = max(0.0, E + dE - dI)
            I = max(0.0, I + dI - dR)
            R = max(0.0, R + dR)

        return np.array(daily_cases), np.array(daily_infected)

    # =========================================================
    # FUNÇÃO OBJETIVO
    # =========================================================

    def _objective(self, params_raw):
        """
        Função de erro para otimização (minimizar).

        params_raw : [beta, sigma_days, gamma_days]
        """

        beta, sigma_days, gamma_days = params_raw

        # Constraints — penalidade fora dos limites
        b_min, b_max = PARAM_BOUNDS['beta']
        s_min, s_max = PARAM_BOUNDS['sigma_days']
        g_min, g_max = PARAM_BOUNDS['gamma_days']

        if not (b_min <= beta <= b_max and
                s_min <= sigma_days <= s_max and
                g_min <= gamma_days <= g_max):
            return 1e10

        try:
            daily_sim, _ = self.simulate_seir(
                beta=beta,
                sigma=1.0 / sigma_days,
                gamma=1.0 / gamma_days,
                n_days=self.train_end_day
            )
        except Exception:
            return 1e10

        cum_sim = np.cumsum(daily_sim)

        # Dados reais no período de treino
        data_train = self.data_real[
            self.data_real['day'] < self.train_end_day
        ].copy()

        if len(data_train) == 0:
            return 1e10

        real_cum = data_train['cumulative_cases'].values

        # Escala simulação para mesma amplitude dos dados reais
        if cum_sim.max() > 0:
            scale = real_cum.max() / cum_sim.max()
            cum_sim = cum_sim * scale

        # MAE nos casos acumulados (período de treino)
        n = min(len(cum_sim), len(real_cum))
        mae = np.mean(np.abs(cum_sim[:n] - real_cum[:n]))

        return mae

    # =========================================================
    # CALIBRAÇÃO
    # =========================================================

    def calibrate(
        self,
        initial_params=None,
        method='Nelder-Mead'
    ):
        """
        Executa otimização para ajustar beta, sigma, gamma.

        Parâmetros:
        -----------
        initial_params : list, optional
            [beta_inicial, sigma_days_inicial, gamma_days_inicial]
            Padrão: valores do Covasim

        method : str
            Método de otimização do scipy.
            'Nelder-Mead' recomendado (não requer gradiente).

        Retorna:
        --------
        dict : {
            'success': bool,
            'params': dict com beta/sigma/gamma calibrados,
            'beta_covasim': float (para usar no Covasim),
            'error': float (MAE final),
            'niterations': int
        }
        """

        if initial_params is None:
            initial_params = [
                COVASIM_DEFAULTS['beta'],
                1.0 / COVASIM_DEFAULTS['sigma'],  # dias
                1.0 / COVASIM_DEFAULTS['gamma'],  # dias
            ]

        print(f"\n{'='*60}")
        print(f"CALIBRAÇÃO EPIDEMIOLÓGICA")
        print(f"{'='*60}")
        print(f"  Método:    {method}")
        print(f"  Inicial:   beta={initial_params[0]:.4f}, "
              f"sigma={initial_params[1]:.1f}d, "
              f"gamma={initial_params[2]:.1f}d")
        print(f"  Otimizando...\n")

        result = minimize(
            self._objective,
            x0=initial_params,
            method=method,
            options={
                'maxiter': 2000,
                'xatol': 1e-6,
                'fatol': 1e-4,
                'disp': False
            }
        )

        beta_cal, sigma_days_cal, gamma_days_cal = result.x

        # Garantir que parâmetros estão dentro dos limites
        beta_cal = np.clip(beta_cal, *PARAM_BOUNDS['beta'])
        sigma_days_cal = np.clip(sigma_days_cal, *PARAM_BOUNDS['sigma_days'])
        gamma_days_cal = np.clip(gamma_days_cal, *PARAM_BOUNDS['gamma_days'])

        self.params_calibrated = {
            'beta': float(beta_cal),
            'sigma': float(1.0 / sigma_days_cal),
            'gamma': float(1.0 / gamma_days_cal),
        }
        self.calibration_done = True
        self.fit_result = result

        print(f"  {'OK' if result.success else 'Convergência parcial'}")
        print(f"\n  Parâmetros calibrados:")
        print(f"    beta  = {beta_cal:.6f}  "
              f"(padrão: {COVASIM_DEFAULTS['beta']:.6f})")
        print(f"    sigma = 1/{sigma_days_cal:.2f}d  "
              f"(padrão: 1/{1/COVASIM_DEFAULTS['sigma']:.1f}d)")
        print(f"    gamma = 1/{gamma_days_cal:.2f}d  "
              f"(padrão: 1/{1/COVASIM_DEFAULTS['gamma']:.1f}d)")
        print(f"    MAE treino: {result.fun:.1f} casos acumulados")

        return {
            'success': result.success,
            'params': self.params_calibrated,
            'beta_covasim': float(beta_cal),
            'error': float(result.fun),
            'niterations': result.nit,
        }

    # =========================================================
    # VALIDAÇÃO HOLDOUT
    # =========================================================

    def validate_on_holdout(self):
        """
        Valida modelo calibrado no período holdout (não visto na otimização).

        Retorna:
        --------
        dict : mae, rmse, correlation, sim_test, real_test, days_test
        """

        n_total = len(self.data_real)
        print(f"\n  Validando holdout (dias {self.test_start_day}–{n_total-1})...")

        daily_sim, _ = self.simulate_seir(
            beta=self.params_calibrated['beta'],
            sigma=self.params_calibrated['sigma'],
            gamma=self.params_calibrated['gamma'],
            n_days=n_total
        )
        cum_sim = np.cumsum(daily_sim)

        # Escala pela amplitude real (consistente com treino)
        real_all = self.data_real['cumulative_cases'].values
        if cum_sim.max() > 0:
            scale = real_all.max() / cum_sim.max()
            cum_sim = cum_sim * scale

        # Período holdout
        data_test = self.data_real[
            self.data_real['day'] >= self.test_start_day
        ]
        real_test = data_test['cumulative_cases'].values
        days_test = data_test['day'].values

        sim_test = cum_sim[self.test_start_day:self.test_start_day + len(real_test)]

        # Métricas
        mae  = float(np.mean(np.abs(sim_test - real_test)))
        rmse = float(np.sqrt(np.mean((sim_test - real_test)**2)))
        corr = float(
            np.corrcoef(sim_test, real_test)[0, 1]
            if len(sim_test) > 1 else 0.0
        )

        print(f"    MAE  (holdout): {mae:,.1f}")
        print(f"    RMSE (holdout): {rmse:,.1f}")
        print(f"    Correlação:     {corr:.3f}")

        if corr > 0.85:
            print(f"    ✅ Ajuste excelente (corr > 0.85)")
        elif corr > 0.70:
            print(f"    ✅ Ajuste adequado (corr > 0.70)")
        else:
            print(f"    ⚠️  Ajuste fraco — verificar dados ou ampliar treino")

        return {
            'mae': mae,
            'rmse': rmse,
            'correlation': corr,
            'sim_test': sim_test,
            'real_test': real_test,
            'days_test': days_test,
        }

    # =========================================================
    # EXPORTAR PARA COVASIM
    # =========================================================

    def get_covasim_beta(self):
        """
        Retorna o beta calibrado para uso no Covasim.

        O beta é o único parâmetro de transmissão diretamente
        configurável no Covasim via cv.Sim(beta=...).
        Sigma e gamma são controlados internamente pelo framework
        via parâmetros de duração (exp_to_inf, dur_inf).

        Retorna:
        --------
        float : beta calibrado

        Raises:
        -------
        RuntimeError : se calibrate() não foi executado ainda
        """

        if not self.calibration_done:
            raise RuntimeError(
                "Execute calibrate() antes de get_covasim_beta()."
            )
        return self.params_calibrated['beta']

    def get_covasim_params(self):
        """
        Retorna dict completo de parâmetros para passar ao Covasim.

        Retorna:
        --------
        dict : {'beta': float}
            Apenas beta é passado diretamente ao cv.Sim().
        """

        if not self.calibration_done:
            raise RuntimeError(
                "Execute calibrate() antes de get_covasim_params()."
            )
        return {'beta': self.params_calibrated['beta']}

    # =========================================================
    # VISUALIZAÇÃO
    # =========================================================

    def plot_calibration_results(self, output_dir='output'):
        """Plota comparação: dados reais × modelo padrão × modelo calibrado."""

        os.makedirs(output_dir, exist_ok=True)

        n_days = len(self.data_real)

        # Simular com ambos os conjuntos de parâmetros
        daily_default, _ = self.simulate_seir(
            beta=self.params_default['beta'],
            sigma=self.params_default['sigma'],
            gamma=self.params_default['gamma'],
            n_days=n_days
        )
        daily_cal, _ = self.simulate_seir(
            beta=self.params_calibrated['beta'],
            sigma=self.params_calibrated['sigma'],
            gamma=self.params_calibrated['gamma'],
            n_days=n_days
        )

        cum_real    = self.data_real['cumulative_cases'].values
        cum_default = np.cumsum(daily_default)
        cum_cal     = np.cumsum(daily_cal)

        # Normalizar para mesma amplitude
        if cum_default.max() > 0:
            cum_default = cum_default * (cum_real.max() / cum_default.max())
        if cum_cal.max() > 0:
            cum_cal = cum_cal * (cum_real.max() / cum_cal.max())

        days = self.data_real['day'].values

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle(
            f'Calibração de Parâmetros Epidemiológicos\n'
            f'({self.data_source} — Pop. {self.pop_size:,})',
            fontsize=13, fontweight='bold'
        )

        # --- Plot 1: Período de treino ---
        ax = axes[0, 0]
        mask_train = self.data_real['day'] < self.train_end_day
        ax.plot(
            self.data_real.loc[mask_train, 'day'],
            self.data_real.loc[mask_train, 'cumulative_cases'],
            'ko', markersize=4, label='Dados Reais (treino)', alpha=0.7
        )
        ax.plot(days[:self.train_end_day], cum_default[:self.train_end_day],
                'r--', linewidth=2, label='Modelo Padrão (Covasim)')
        ax.plot(days[:self.train_end_day], cum_cal[:self.train_end_day],
                'g-', linewidth=2.5, label='Modelo Calibrado')
        ax.axvline(self.train_end_day, color='gray', linestyle=':',
                   linewidth=1.5, alpha=0.8, label='Corte treino/teste')
        ax.set_title('1. Ajuste — Período de Treino', fontweight='bold')
        ax.set_ylabel('Casos Acumulados', fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

        # --- Plot 2: Holdout ---
        ax = axes[0, 1]
        mask_test = self.data_real['day'] >= self.test_start_day
        ax.plot(
            self.data_real.loc[mask_test, 'day'],
            self.data_real.loc[mask_test, 'cumulative_cases'],
            'ko', markersize=4, label='Dados Reais (holdout)', alpha=0.7
        )
        ax.plot(days[self.test_start_day:], cum_default[self.test_start_day:],
                'r--', linewidth=2, label='Modelo Padrão')
        ax.plot(days[self.test_start_day:], cum_cal[self.test_start_day:],
                'g-', linewidth=2.5, label='Modelo Calibrado')
        ax.set_title('2. Validação — Período Holdout', fontweight='bold')
        ax.set_ylabel('Casos Acumulados', fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

        # --- Plot 3: Série diária ---
        ax = axes[1, 0]
        ax.bar(self.data_real['day'], self.data_real['daily_cases'],
               color='lightcoral', alpha=0.5, label='Dados Reais')
        ax.plot(days, daily_default, 'r--', linewidth=2, label='Padrão')
        ax.plot(days, daily_cal, 'g-', linewidth=2.5, label='Calibrado')
        ax.axvline(self.train_end_day, color='gray', linestyle=':',
                   linewidth=1.5, alpha=0.8)
        ax.set_title('3. Série Diária de Novos Casos', fontweight='bold')
        ax.set_xlabel('Dias', fontweight='bold')
        ax.set_ylabel('Novos Casos/Dia', fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

        # --- Plot 4: Comparação de parâmetros ---
        ax = axes[1, 1]
        param_labels = ['β (transmissão)', 'σ (1/lat. dias)', 'γ (1/inf. dias)']
        vals_default = [
            self.params_default['beta'],
            1.0 / self.params_default['sigma'],
            1.0 / self.params_default['gamma']
        ]
        vals_cal = [
            self.params_calibrated['beta'],
            1.0 / self.params_calibrated['sigma'],
            1.0 / self.params_calibrated['gamma']
        ]

        x = np.arange(len(param_labels))
        w = 0.35
        bars1 = ax.bar(x - w/2, vals_default, w,
                       label='Padrão Covasim', color='tomato',
                       alpha=0.8, edgecolor='black')
        bars2 = ax.bar(x + w/2, vals_cal, w,
                       label='Calibrado', color='seagreen',
                       alpha=0.8, edgecolor='black')

        for bars in [bars1, bars2]:
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2., h,
                    f'{h:.4f}', ha='center', va='bottom', fontsize=8
                )

        ax.set_title('4. Parâmetros: Padrão vs Calibrado', fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(param_labels, rotation=10, ha='right', fontsize=9)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        out_path = f'{output_dir}/07_calibration_results.png'
        plt.savefig(out_path, dpi=300, bbox_inches='tight')
        print(f"\n  Gráfico salvo: {out_path}")
        plt.close()


# =========================================================
# EXECUÇÃO DIRETA
# =========================================================

if __name__ == '__main__':
    print("\n=== TESTE: Calibration Module ===\n")

    # Tenta carregar dados reais; fallback para sintético
    data_path = 'data/sao_leopoldo_covid.csv'

    if not os.path.exists(data_path):
        print(f"Dataset não encontrado em {data_path}.")
        print("Execute primeiro: python prepare_data.py\n")

    cal = EpidemiologicalCalibration(
        real_data_csv=data_path if os.path.exists(data_path) else None,
        train_end_day=250,
        test_start_day=251,
        pop_size=229000
    )

    result = cal.calibrate()
    print(f"\nBeta para Covasim: {cal.get_covasim_beta():.6f}")

    val = cal.validate_on_holdout()
    cal.plot_calibration_results()

    print("\n=== Calibração completa! ===")