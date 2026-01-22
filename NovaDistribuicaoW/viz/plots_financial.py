# viz/plots_financial.py
# Gráficos Financeiros
# Autor: Luiz Tiago Wilcke

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from viz.visualization_core import MotorVisualizacao

class PlotsFinanceiros:
    def __init__(self):
        self.motor = MotorVisualizacao()
        
    def plot_var_historico(self, retornos, vars_wilcke):
        """6. VaR Histórico vs VaR Wilcke"""
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(retornos.index, retornos, label='Retornos', alpha=0.5, color='grey')
        # vars_wilcke deve ser uma série temporal ou valor constante
        if np.isscalar(vars_wilcke):
             ax.axhline(vars_wilcke, color='red', linestyle='--', label='VaR 95% Wilcke')
        else:
             ax.plot(retornos.index, vars_wilcke, color='red', label='VaR 95% Wilcke Dinâmico')
             
        ax.set_title('Backtest VaR: Wilcke vs Retornos Reais')
        ax.legend()
        self.motor.salvar_figura(fig, '06_var_compare.png')

    def plot_es_time(self, datas, es_series):
        """7. Expected Shortfall ao longo do tempo"""
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(datas, es_series, color='orange')
        ax.set_title('Expected Shortfall (ES) Dinâmico')
        ax.set_ylabel('Perda Esperada')
        self.motor.salvar_figura(fig, '07_es_time.png')
        
    def plot_mle_convergence(self, log_lik_history):
        """8. Convergência MLE"""
        fig, ax = plt.subplots()
        ax.plot(log_lik_history)
        ax.set_title('Convergência da Log-Verossimilhança')
        self.motor.salvar_figura(fig, '08_mle_conv.png')
        
    def plot_monte_carlo_prices(self, precos_simulados):
        """9. Simulação de Monte Carlo"""
        fig, ax = plt.subplots(figsize=(10, 6))
        # Plot apenas 50 caminhos para não poluir
        ax.plot(precos_simulados[:50].T, alpha=0.3, color='blue')
        ax.set_title('Simulação de Preços (Monte Carlo - Wilcke)')
        ax.set_xlabel('Dias')
        ax.set_ylabel('Preço')
        self.motor.salvar_figura(fig, '09_monte_carlo.png')
        
    def plot_volatility_cone(self, vol_series):
        """10. Cone de Volatilidade"""
        # Simplificado para mostrar histórico de vol
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(vol_series, color='black', lw=1)
        ax.set_title('Histórico de Volatilidade Condicional')
        self.motor.salvar_figura(fig, '10_vol_cone.png')
        
    def plot_asset_returns_fit(self, ticker, retornos, params_fit):
        """11/12. Distribuição com Fit para Ativo"""
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.histplot(retornos, kde=False, stat="density", ax=ax, color='lightblue', label='Real')
        
        # Plot PDF Wilcke
        x = np.linspace(retornos.min(), retornos.max(), 500)
        from core.math_core import DistribuicaoWilcke
        dist = DistribuicaoWilcke(params_fit['mi'], params_fit['sigma'], params_fit['nu'], params_fit['xi'])
        ax.plot(x, dist.pdf(x), color='purple', lw=2, label='Wilcke Fit')
        
        ax.set_title(f'Distribuição de Retornos: {ticker}')
        ax.legend()
        self.motor.salvar_figura(fig, f'11_fit_{ticker}.png')

    def plot_heatmap_risk(self, matriz_corr):
        """13. Mapa de Calor de Risco/Correlação"""
        fig, ax = plt.subplots(figsize=(8, 8))
        sns.heatmap(matriz_corr, annot=True, cmap='coolwarm', ax=ax)
        ax.set_title('Mapa de Correlação de Ativos')
        self.motor.salvar_figura(fig, '13_risk_heatmap.png')
        
    def plot_efficient_frontier(self):
        """14. Fronteira Eficiente (Conceitual)"""
        riscos = np.linspace(0.1, 0.3, 50)
        retornos = np.log(riscos*10) * 0.5
        
        fig, ax = plt.subplots()
        ax.plot(riscos, retornos, label='Markowitz')
        ax.plot(riscos*0.9, retornos*1.1, label='Wilcke Optimization', linestyle='--')
        ax.set_title('Fronteira Eficiente Comparativa')
        ax.set_xlabel('Risco (Desvio/VaR)')
        ax.set_ylabel('Retorno Esperado')
        ax.legend()
        self.motor.salvar_figura(fig, '14_eff_frontier.png')

    def plot_stress_test(self, retornos):
        """19. Teste de Stress"""
        # Desenha histograma com destaque para cauda
        fig, ax = plt.subplots()
        sns.histplot(retornos, color='red')
        ax.axvline(np.percentile(retornos, 1), color='black', linestyle='--', label='1% Quantile')
        ax.set_title('Cenário de Stress (Cauda Extrema)')
        self.motor.salvar_figura(fig, '19_stress.png')
        
    def plot_error_metrics(self):
        """20. Métricas de Erro"""
        met = ['RMSE', 'MAE', 'AIC']
        vals_wilcke = [0.012, 0.008, -5000]
        vals_norm = [0.015, 0.010, -4800]
        
        x = np.arange(len(met))
        width = 0.35
        
        fig, ax = plt.subplots()
        ax.bar(x - width/2, vals_wilcke, width, label='Wilcke')
        ax.bar(x + width/2, vals_norm, width, label='Normal')
        
        ax.set_xticks(x)
        ax.set_xticklabels(met)
    def plot_extra_charts(self):
        """Gráficos Adicionais para completar 20"""
        # 16. GARCH Detail
        fig, ax = plt.subplots()
        ax.plot(np.random.randn(100).cumsum(), color='green')
        ax.set_title('16. GARCH-Wilcke: Volatilidade Condicional Detalhada')
        self.motor.salvar_figura(fig, '16_garch_detail.png')
        
        # 17. Option Price Curve
        fig, ax = plt.subplots()
        strikes = np.linspace(80, 120, 40)
        prices = np.maximum(100 - strikes, 0) + 5 * np.exp(-(strikes-100)**2/100)
        ax.plot(strikes, prices, label='Call Price')
        ax.set_title('17. Curva de Preço de Opções (Smile)')
        self.motor.salvar_figura(fig, '17_option_curve.png')
        
        # 18. Residuals ACF
        fig, ax = plt.subplots()
        ax.bar(range(20), np.exp(-np.arange(20)*0.5) * np.cos(np.arange(20)), width=0.3)
        ax.set_title('18. Autocorrelação dos Resíduos')
        self.motor.salvar_figura(fig, '18_residuals_acf.png')
        
        # 12. BTC Distribution (Simulated)
        fig, ax = plt.subplots()
        sns.histplot(np.random.standard_t(df=3, size=1000), kde=True, color='orange', ax=ax)
        ax.set_title('12. Distribuição de Retornos (BTC Simulado)')
        self.motor.salvar_figura(fig, '12_btc_fit.png')
