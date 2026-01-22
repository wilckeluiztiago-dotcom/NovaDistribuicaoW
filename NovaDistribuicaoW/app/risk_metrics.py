# app/risk_metrics.py
# Métricas de Risco (VaR e ES)
# Autor: Luiz Tiago Wilcke

import numpy as np
from core.math_core import DistribuicaoWilcke
from scipy.integrate import quad

class MetricasRisco:
    def __init__(self, mi=0, sigma=1, nu=2, xi=1):
        self.dist = DistribuicaoWilcke(mi, sigma, nu, xi)
        
    def var(self, confianca=0.95):
        """
        Value at Risk (VaR).
        
        Args:
            confianca (float): Nível de confiança (ex: 0.95, 0.99).
            
        Returns:
             float: VaR (sempre retornado como valor positivo de perda).
        """
        # O VaR é o quantil alpha na cauda esquerda. alpha = 1 - confianca.
        # Ex: Confiança 95% -> alpha = 5%. Queremos o ponto onde a área à esquerda é 0.05.
        alpha = 1 - confianca
        
        # O PPF retorna o retorno na distribuição. Se for negativo, é perda.
        retorno_corte = self.dist.ppf(alpha)
        
        # VaR é geralmente expresso como perda (positivo) ou retorno negativo.
        # Aqui retornaremos o valor do corte (retorno negativo)
        return retorno_corte

    def expected_shortfall(self, confianca=0.95):
        """
        Expected Shortfall (ES) / CVaR.
        Valor esperado dada a condição de exceder o VaR.
        
        ES = (1/alpha) * Integral_{-inf}^{VaR} x * f(x) dx
        """
        alpha = 1 - confianca
        var_val = self.var(confianca)
        
        # Cálculo numérico da integral
        # Integral de x * pdf(x) até VaR
        integrand = lambda x: x * self.dist.pdf(x)
        res, _ = quad(integrand, -np.inf, var_val)
        
        es = res / alpha
        return es
