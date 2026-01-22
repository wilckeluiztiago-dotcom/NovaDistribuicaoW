# viz/plots_distribution.py
# Gráficos da Distribuição
# Autor: Luiz Tiago Wilcke

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import norm, t
from core.math_core import DistribuicaoWilcke
from viz.visualization_core import MotorVisualizacao

class PlotsDistribuicao:
    def __init__(self):
        self.motor = MotorVisualizacao()

    def plot_pdf_comparacao(self, nu=1.5, xi=1.0):
        """1. Comparação PDF Wilcke vs Normal"""
        x = np.linspace(-4, 4, 1000)
        dist_w = DistribuicaoWilcke(0, 1, nu, xi)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(x, dist_w.pdf(x), label=f'Wilcke (nu={nu}, xi={xi})', color='purple', lw=2)
        ax.plot(x, norm.pdf(x), label='Normal Padrão', color='gray', linestyle='--')
        ax.set_title('Densidade de Probabilidade: Wilcke vs Normal')
        ax.set_xlabel('x')
        ax.set_ylabel('Densidade')
        ax.legend()
        self.motor.salvar_figura(fig, '01_pdf_compare.png')

    def plot_log_pdf(self, nu=1.5, xi=1.0):
        """2. Comparação Log-PDF (Caudas)"""
        x = np.linspace(-6, 6, 1000)
        dist_w = DistribuicaoWilcke(0, 1, nu, xi)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(x, np.log(dist_w.pdf(x)), label=f'Wilcke (nu={nu})', color='purple', lw=2)
        ax.plot(x, np.log(norm.pdf(x)), label='Normal', color='gray', linestyle='--')
        ax.set_title('Log-Densidade: Análise de Caudas')
        ax.set_ylabel('Log(PDF)')
        ax.legend()
        self.motor.salvar_figura(fig, '02_log_pdf.png')
        
    def plot_qq_wilcke(self, dados, fit_params):
        """3. QQ-Plot Wilcke"""
        # Simplificado: Plot teórico vs empírico quantis
        sorted_data = np.sort(dados)
        n = len(dados)
        y = np.arange(1, n+1) / (n+1)
        
        dist_w = DistribuicaoWilcke(fit_params['mi'], fit_params['sigma'], fit_params['nu'], fit_params['xi'])
        teorico = dist_w.ppf(y)
        
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.scatter(teorico, sorted_data, alpha=0.5, color='blue', s=10)
        ax.plot([min(teorico), max(teorico)], [min(teorico), max(teorico)], 'r--')
        ax.set_title('QQ-Plot: Wilcke Distribution')
        ax.set_xlabel('Quantis Teóricos')
        ax.set_ylabel('Quantis Empíricos')
        self.motor.salvar_figura(fig, '03_qq_wilcke.png')
        
    def plot_qq_normal(self, dados):
        """4. QQ-Plot Normal"""
        # Usando probplot do scipy
        from scipy import stats
        fig, ax = plt.subplots(figsize=(8, 8))
        stats.probplot(dados, dist="norm", plot=ax)
        ax.set_title('QQ-Plot: Normal Distribution')
        self.motor.salvar_figura(fig, '04_qq_normal.png')
        
    def plot_3d_vol_implied(self):
        """5. Superfície de Volatilidade (Conceptual)"""
        if False: # Placeholder complexo
            pass
        # Gerar gráfico 3d simples
        from mpl_toolkits.mplot3d import Axes3D
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        # Superfície fictícia baseada em Moneyness e Maturidade sob modelo Wilcke
        x = np.linspace(0.8, 1.2, 20) # Moneyness
        y = np.linspace(0.1, 1.0, 20) # Time
        X, Y = np.meshgrid(x, y)
        # Vol Smile ficticio
        Z = 0.2 + 0.5 * (X - 1)**2 + 0.1 * Y 
        
        surf = ax.plot_surface(X, Y, Z, cmap='viridis')
        ax.set_xlabel('Moneyness K/S')
        ax.set_ylabel('Maturidade T')
        ax.set_zlabel('Volatilidade Implícita')
        ax.set_title('Superfície de Volatilidade (Wilcke Model)')
        fig.colorbar(surf)
        self.motor.salvar_figura(fig, '05_vol_surface.png')
        
    def plot_param_sensitivity(self):
        """15. Sensibilidade dos Parâmetros"""
        # Variar nu e mostrar kurtosis
        nus = np.linspace(0.8, 3.0, 50)
        # Curtose da GED = Gamma(5/nu)/Gamma(1/nu) ...
        # Usaremos aproximação numérica
        # Aqui, vamos plotar PDF value no pico em função de nu
        
        fig, ax = plt.subplots(figsize=(10, 6))
        valores_pico = []
        for nu in nus:
            dist = DistribuicaoWilcke(0, 1, nu, 1)
            valores_pico.append(dist.pdf(0))
            
        ax.plot(nus, valores_pico, color='green')
        ax.set_title('Sensibilidade: Formato vs Parâmetro Nu')
        ax.set_xlabel('Parâmetro Nu')
        ax.set_ylabel('PDF(0) (Pico)')
        self.motor.salvar_figura(fig, '15_sensitivity.png')

    def gerar_todos(self):
        self.plot_pdf_comparacao()
        self.plot_log_pdf()
        self.plot_3d_vol_implied()
        self.plot_param_sensitivity()
        # QQ plots dependem de dados, serão chamados externamente
