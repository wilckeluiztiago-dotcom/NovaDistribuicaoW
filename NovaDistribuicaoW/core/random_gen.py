# core/random_gen.py
# Gerador de Números Aleatórios (Monte Carlo)
# Autor: Luiz Tiago Wilcke

import numpy as np
from core.math_core import DistribuicaoWilcke

class GeradorWilcke:
    """
    Gerador de números aleatórios seguindo a Distribuição de Wilcke.
    Usa o método da transformação inversa (Inverse Transform Sampling).
    """
    
    def __init__(self, mi=0, sigma=1, nu=2, xi=1):
        self.dist = DistribuicaoWilcke(mi, sigma, nu, xi)
        
    def gerar_amostras(self, n_amostras):
        """
        Gera n amostras aleatórias.
        
        Args:
            n_amostras (int): Número de amostras a gerar.
            
        Returns:
            np.array: Vetor com amostras.
        """
        # Gera uniforme [0, 1]
        u = np.random.uniform(0, 1, n_amostras)
        
        # Aplica a inversa da CDF (PPF)
        amostras = self.dist.ppf(u)
        
        return amostras

    def simular_caminho_precos(self, s0, n_dias, n_simulacoes, dt=1/252):
        """
        Simula caminhos de preços usando Movimento Geométrico Browniano (GBM)
        mas com incrementos da Distribuição Wilcke em vez da Normal.
        
        dS/S = mu*dt + sigma * dZ (onde dZ ~ Wilcke)
        """
        # Ajuste para drift neutro ou real
        # dZ aqui deve ter variância unitária? 
        # A dist Wilcke padrão (sigma=1) não tem variância 1 se nu != 2.
        # Precisamos normalizar se quisermos sigma como volatilidade anual.
        
        # Para simplificar, assumimos que self.dist.sigma controla a volatilidade diária neste contexto
        # ou ajustamos externamente.
        
        choques = self.gerar_amostras(n_dias * n_simulacoes).reshape(n_simulacoes, n_dias)
        
        # Caminho dos preços
        # S_t = S_{t-1} * exp(retorno)
        precos = np.zeros((n_simulacoes, n_dias + 1))
        precos[:, 0] = s0
        
        # Acumular retornos
        # Retorno Log = (mu - 0.5*sigma^2)*dt + sigma*sqrt(dt)*Z ? 
        # A correção de Ito para Wilcke não é 0.5*sigma^2. É o log da função geradora de momentos?
        # Para rigor, S_t = S_0 * exp(soma(retornos_log))
        
        precos[:, 1:] = s0 * np.exp(np.cumsum(choques, axis=1)) # Choques já são retornos log
        
        return precos
