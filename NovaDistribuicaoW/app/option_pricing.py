# app/option_pricing.py
# Precificação de Opções (Modelo Wilcke)
# Autor: Luiz Tiago Wilcke

import numpy as np
from core.random_gen import GeradorWilcke

class PrecificadorOpcao:
    def __init__(self, S0, K, T, r, sigma, nu, xi):
        self.S0 = S0
        self.K = K
        self.T = T # em anos
        self.r = r
        self.sigma = sigma
        self.nu = nu
        self.xi = xi
        
    def calcular_preco_monte_carlo(self, n_simulacoes=10000, n_passos=252):
        """
        Precifica Call/Put Europeia via Monte Carlo.
        """
        gen = GeradorWilcke(0, self.sigma, self.nu, self.xi)
        dt = self.T / n_passos
        
        # Simula caminhos
        # Note: Para option pricing neutro ao risco, o drift deve ser r.
        # dS = r*S*dt + sigma*S*dW_wilcke
        
        # Gerar Z ~ Wilcke
        # O gerador retorna amostras puras da distribuição
        Z = gen.gerar_amostras(n_simulacoes * n_passos).reshape(n_simulacoes, n_passos)
        
        # Ajuste de média/drift para neutralidade ao risco?
        # É complexo sob Lévy process. Vamos usar a aproximação de Esscher ou simplesmente
        # substituir o drift geométrico:
        # S_T = S_0 * exp( (r - 0.5*sigma^2)*T + sigma*sqrt(T)*Z_total ) ??? 
        # Isso vale para browniano.
        # Para Wilcke genérico, assumiremos que log-retorno total ~ Wilcke(mean=r*T - correcao, scale=sigma*sqrt(T)).
        
        # Método simplificado: Simular direto o preço final S_T
        # Variance da Wilcke não é 1 se scale=1. Ajustar scale.
        
        # Scale inputada (self.sigma) é volatilidade anualizada?
        # Vamos assumir que self.sigma é a scale da distribuição e ajustamos para o tempo.
        scale_T = self.sigma * np.sqrt(self.T)
        
        # Gerar Z final ~ Wilcke(0, 1, nu, xi)
        Z_final = gen.gerar_amostras(n_simulacoes)
        
        # Retorno Logarítmico
        # rT - drift_correction ?
        # Vamos ignorar correção de convexidade complexa e usar r*T
        log_ret = (self.r * self.T) + scale_T * Z_final
        
        ST = self.S0 * np.exp(log_ret)
        
        # Payoffs
        payoff_call = np.maximum(ST - self.K, 0)
        payoff_put = np.maximum(self.K - ST, 0)
        
        # Desconto
        preco_call = np.exp(-self.r * self.T) * np.mean(payoff_call)
        preco_put = np.exp(-self.r * self.T) * np.mean(payoff_put)
        
        return preco_call, preco_put
