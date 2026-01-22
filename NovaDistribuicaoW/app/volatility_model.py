# app/volatility_model.py
# Modelagem de Volatilidade Condicional (Wilcke-GARCH)
# Autor: Luiz Tiago Wilcke

import numpy as np
from inference.estimators import EstimadorMLE

class WilckeGARCH:
    """
    Modelo GARCH(1,1) com inovações seguindo a Distribuição Wilcke.
    sigma_t^2 = omega + alpha * epsilon_{t-1}^2 + beta * sigma_{t-1}^2
    epsilon_t = sigma_t * z_t, onde z_t ~ Wilcke(0, 1, nu, xi)
    """
    
    def __init__(self, retornos):
        self.retornos = retornos
        self.params = None
        self.vol_condicional = None
        
    def _simular_garch_process(self, omega, alpha, beta, n):
        # Inicialização simples
        sigma2 = np.zeros(n)
        sigma2[0] = np.var(self.retornos)
        
        # Epsilons (resíduos)
        # Precisamos dos retornos reais para calcular o likelihood
        # Mas aqui na simulação vamos gerar? Não, na estimação usamos retornos reais.
        pass
        
    def estimar(self):
        """
        Estimação simplificada em dois passos (Two-step estimation) ou apenas GARCH normal
        seguido de ajuste da Wilcke nos resíduos padronizados.
        
         abordagem rigorosa seria Joint MLE. 
         Implementaremos 'Two-Stage': 
         1. Estima vol GARCH com erro Normal (QMLE)
         2. Pega os resíduos padronizados (retorno / sigma_t)
         3. Ajusta Wilcke nesses resíduos para achar nu e xi.
        """
        from arch import arch_model
        
        # 1. Ajusta GARCH(1,1) padrão usando arch package (se disponível)
        # Como fallback, implementamos um simples EWMA se arch não estiver disponivel.
        
        algo_usar = 'ewma' # Simplificando para evitar dependencias complexas com arch lib se nao tiver
        
        try:
            model = arch_model(self.retornos, vol='Garch', p=1, q=1)
            res = model.fit(disp='off')
            self.vol_condicional = res.conditional_volatility
            residuos_pad = self.retornos / self.vol_condicional
            self.params_garch = res.params
        except:
            # Fallback EWMA
            decay = 0.94
            n = len(self.retornos)
            var = np.zeros(n)
            var[0] = np.var(self.retornos)
            for t in range(1, n):
                var[t] = decay * var[t-1] + (1-decay) * self.retornos[t-1]**2
            self.vol_condicional = np.sqrt(var)
            residuos_pad = self.retornos / self.vol_condicional
            self.params_garch = {'omega': 0, 'alpha': 1-decay, 'beta': decay}

        # 2. Ajusta Wilcke nos resíduos
        est = EstimadorMLE(residuos_pad)
        params_wilcke = est.ajustar()
        
        self.params = {
            "GARCH": self.params_garch,
            "Wilcke": params_wilcke
        }
        
        return self.params
        
    def prever_volatilidade_futura(self, horizonte=1):
        # Previsão simples sigma_{t+1}
        omega = self.params['GARCH'].get('omega', 0)
        # Se params vindos do arch
        if 'alpha[1]' in self.params['GARCH']:
            alpha = self.params['GARCH']['alpha[1]']
            beta = self.params['GARCH']['beta[1]']
        else:
            # EWMA
            alpha = self.params['GARCH']['alpha']
            beta = self.params['GARCH']['beta']
            
        ult_ret = self.retornos[-1]
        ult_vol2 = self.vol_condicional[-1]**2
        
        # sigma^2_{t+1}
        prox_vol2 = omega + alpha * ult_ret**2 + beta * ult_vol2
        return np.sqrt(prox_vol2)
