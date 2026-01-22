# inference/fit_tests.py
# Testes de Aderência (Goodness of Fit)
# Autor: Luiz Tiago Wilcke

import numpy as np
from scipy.stats import kstest, norm, t
from core.math_core import DistribuicaoWilcke
from inference.estimators import EstimadorMLE

class TestesAderencia:
    """
    Realiza testes comparativos entre Wilcke, Normal e T-Student.
    """
    
    def __init__(self, dados):
        self.dados = dados
        self.fit_wilcke = None
        self.fit_norm = None
        self.fit_t = None
        
    def executar_testes(self):
        """
        Ajusta e compara os modelos.
        """
        # 1. Ajuste Wilcke
        est = EstimadorMLE(self.dados)
        self.fit_wilcke = est.ajustar()
        
        # 2. Ajuste Normal
        mu_n, sigma_n = norm.fit(self.dados)
        self.fit_norm = {"mi": mu_n, "sigma": sigma_n}
        ll_norm = np.sum(norm.logpdf(self.dados, mu_n, sigma_n))
        aic_norm = 2*2 - 2*ll_norm
        bic_norm = 2*np.log(len(self.dados)) - 2*ll_norm

        # 3. Ajuste Student-t
        # df, loc, scale
        params_t = t.fit(self.dados)
        self.fit_t = {"df": params_t[0], "mi": params_t[1], "sigma": params_t[2]}
        ll_t = np.sum(t.logpdf(self.dados, *params_t))
        aic_t = 2*3 - 2*ll_t
        bic_t = 3*np.log(len(self.dados)) - 2*ll_t
        
        # Teste KS (Kolmogorov-Smirnov)
        # Wilcke
        dist_w = DistribuicaoWilcke(
            self.fit_wilcke['mi'], 
            self.fit_wilcke['sigma'], 
            self.fit_wilcke['nu'], 
            self.fit_wilcke['xi']
        )
        ks_wx = kstest(self.dados, dist_w.cdf)
        
        # Normal
        ks_norm = kstest(self.dados, lambda x: norm.cdf(x, mu_n, sigma_n))
        
        # T-Student
        ks_t = kstest(self.dados, lambda x: t.cdf(x, *params_t))
        
        resultados = {
            "Wilcke": {
                "Params": self.fit_wilcke,
                "AIC": self.fit_wilcke['aic'],
                "BIC": self.fit_wilcke['bic'],
                "KS_Stat": ks_wx.statistic,
                "KS_Pval": ks_wx.pvalue
            },
            "Normal": {
                "Params": self.fit_norm,
                "AIC": aic_norm,
                "BIC": bic_norm,
                "KS_Stat": ks_norm.statistic,
                "KS_Pval": ks_norm.pvalue
            },
            "Student-t": {
                "Params": self.fit_t,
                "AIC": aic_t,
                "BIC": bic_t,
                "KS_Stat": ks_t.statistic,
                "KS_Pval": ks_t.pvalue
            }
        }
        
        return resultados
