# inference/estimators.py
# Estimativa de Parâmetros via Máxima Verossimilhança
# Autor: Luiz Tiago Wilcke

import numpy as np
from scipy.optimize import minimize
from core.math_core import DistribuicaoWilcke

class EstimadorMLE:
    """
    Classe para ajustar a Distribuição Wilcke aos dados via MLE.
    """
    
    def __init__(self, dados):
        """
        Args:
            dados (np.array): Vetor de dados (retornos, observações).
        """
        self.dados = dados
        self.resultado_otimizacao = None
        
    def _neg_log_likelihood(self, params):
        """
        Função de Log-Verossimilhança Negativa.
        """
        mi, sigma, nu, xi = params
        
        # Penaterização para restrições
        if sigma <= 0 or nu <= 0 or xi <= 0:
            return np.inf
            
        dist = DistribuicaoWilcke(mi, sigma, nu, xi)
        pdf_vals = dist.pdf(self.dados)
        
        # Evitar log(0)
        pdf_vals = np.maximum(pdf_vals, 1e-300)
        
        log_lik = np.sum(np.log(pdf_vals))
        return -log_lik

    def ajustar(self, chute_inicial=None):
        """
        Realiza a otimização.
        
        Args:
            chute_inicial (list): [mi, sigma, nu, xi]. Se None, estima heurística.
            
        Returns:
            dict: Parâmetros otimizados e status.
        """
        if chute_inicial is None:
            # Heurística básica
            mi_init = np.mean(self.dados)
            sigma_init = np.std(self.dados)
            nu_init = 1.5 # Começa com caudas pesadas moderadas
            xi_init = 1.0 # Começa simétrico
            chute_inicial = [mi_init, sigma_init, nu_init, xi_init]
            
        # Restrições (bounds)
        # mi: livre, sigma > 1e-6, nu > 0.1, xi > 0.1
        bounds = [
            (None, None), 
            (1e-6, None), 
            (0.1, 10),    # nu muito alto -> Uniforme. nu muito baixo -> pico infinito. 0.1 a 10 é razoável.
            (0.1, 10)     # xi assimetria
        ]
        
        res = minimize(
            self._neg_log_likelihood, 
            chute_inicial, 
            method='L-BFGS-B', 
            bounds=bounds
        )
        
        self.resultado_otimizacao = res
        
        return {
            "mi": res.x[0],
            "sigma": res.x[1],
            "nu": res.x[2],
            "xi": res.x[3],
            "log_likelihood": -res.fun,
            "aic": 2 * 4 + 2 * res.fun, # 2k - 2ln(L) (res.fun já é negativo LL)
            "bic": 4 * np.log(len(self.dados)) + 2 * res.fun,
            "success": res.success,
            "message": res.message
        }
