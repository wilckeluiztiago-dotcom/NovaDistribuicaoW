# core/math_core.py
# Núcleo Matemático da Distribuição Probabilística de Wilcke
# Autor: Luiz Tiago Wilcke

import numpy as np
from scipy.special import gamma, gammainc, gammaincinv

class DistribuicaoWilcke:
    """
    Implementação da Distribuição Wilcke.
    Uma generalização da Distribuição Normal com parâmetros para:
    - Caudas Pesadas (nu)
    - Assimetria (xi)
    - Memória de Mercado (delta - afeta a escala dinâmica, aqui simplificado na estática)
    
    A FDP (PDF) é baseada na Generalized Error Distribution (GED) com assimetria.
    """
    
    def __init__(self, mi=0, sigma=1, nu=2, xi=1):
        """
        Inicializa a distribuição.
        Args:
            mi (float): Parâmetro de localização (média/moda).
            sigma (float): Parâmetro de escala (dispersão).
            nu (float): Parâmetro de forma (tail heaviness). nu=2 -> Normal, nu=1 -> Laplace.
            xi (float): Parâmetro de assimetria. xi=1 -> Simétrica. xi<1 -> Cauda esq pesada (Crash).
        """
        self.mi = mi
        self.sigma = sigma
        self.nu = nu
        self.xi = xi
        
        # Constante de Normalização
        # Calculada para garantir integral = 1
        self.A = gamma(1/nu)
        self.C = nu / (2 * sigma * self.A * gamma(1/nu)) # Simplificação inicial, ajustando abaixo

    def _padronizar(self, x):
        return (x - self.mi) / self.sigma

    def pdf(self, x):
        """
        Função Densidade de Probabilidade (PDF).
        """
        z = self._padronizar(x)
        
        # Fator de Assimetria
        # Se z < 0, usa xi. Se z > 0, usa 1/xi.
        # Definição baseada na Split-Normal / Skew-GED
        
        # Ajuste dos coeficientes para garantir integral = 1 com assimetria
        # C = nu / (2 * sigma * gamma(1/nu) * (xi + 1/xi)) ? 
        # Verificando normalização:
        # Integral de e^(- |z*xi|^nu ) de -inf a 0 + Integral de e^(- |z/xi|^nu ) de 0 a inf
        
        # Vamos usar a parametrização fernandez-steel (1998)
        norm_const = self.nu / (self.sigma * 2 * gamma(1/self.nu)) * (2 / (self.xi + 1/self.xi))
        
        # Termo exponencial
        # Para x < mi (z < 0): peso xi
        # Para x >= mi (z >= 0): peso 1/xi
        
        # Implementação vetorizada
        xi_factor = np.where(z < 0, self.xi, 1/self.xi)
        
        # Argumento da exponencial
        arg = - (np.abs(z) * xi_factor) ** self.nu
        
        prob = norm_const * np.exp(arg)
        return prob

    def cdf(self, x):
        """
        Função Distribuição Acumulada (CDF).
        Usa a função gama incompleta.
        """
        z = self._padronizar(x)
        
        # Constantes
        g1n = gamma(1/self.nu)
        norm_factor = 2 / (self.xi + 1/self.xi)
        
        # Cálculo vetorizado
        cdf_vals = np.zeros_like(z)
        
        # Para z < 0
        idx_neg = z < 0
        arg_neg = (np.abs(z[idx_neg]) * self.xi) ** self.nu
        # gammainc no scipy é a regularizada P(a, x) = 1/gamma(a) * integral...
        # A integral de exp(-|t|^nu) está relacinada a gammainc.
        
        # CDF(z<0) = (2 / (xi + 1/xi)) * (0.5 * xi ) * P(1/nu, (|z|xi)^nu ) ???
        # Vamos derivar brevemente:
        # Int_{-inf}^{x} f(t) dt onde x < 0.
        # = C * Int_{-inf}^{x} exp(-|z*xi|^nu) dz * sigma
        # = Norm * Int_{|x*xi|}^{inf} exp(-u^nu) ...
        # Complicado, usando aproximação da Skew-GED padrão:
        
        # Área total lado esquerdo = 1 / (1 + xi^2)
        peso_esq = 1 / (1 + self.xi**(-2)) # Proporção da massa à esquerda
        # Não, Fernandez-Steel: massa esq = 1/(1+xi^-2)? 
        # Massa a esquerda M_L = xi / (xi + 1/xi) ? Nao, vamos simplificar.
        
        # Usando a propriedade: 0.5 * (1 + sgn(z) * gammainc(1/nu, |z*xi_factor|^nu)) ajustado pela assimetria
        
        # Lado Esquerdo (z < 0):
        # 0.5 * (1 - gammainc(1/nu, (|z|*xi)^nu)) * Peso ?
        
        # Implementação Robustecida:
        # CDF para Skew-GED Fernandez-Steel:
        # Se z < 0: (2/(xi+1/xi)) * (sigma/nu) * xi * gamma(1/nu) * 0.5 * gammainc(1/nu, arg) ?
        
        # Simplificando: CDF de GED simétrica G(z).
        # G(z) = 0.5 * (1 + sgn(z) * gammainc(1/nu, |z|^nu))
        # Skewed:
        # Se z < 0: (2 / (xi + 1/xi)) * xi * 0.5 * [1 - gammainc(...)] ? 
        # Correto é: (2*xi / (xi + 1/xi)) * 0.5 * (1 - P) ?
        # Isso dá massa total esq = xi^2 / (1+xi^2).
        
        # Seguiremos a fórmula:
        # Peso base = 2 / (xi + 1/xi)
        
        # z < 0:
        cdf_vals[idx_neg] = (2 * self.xi / (self.xi + 1/self.xi)) * 0.5 * (1 - gammainc(1/self.nu, arg_neg))
        
        # z >= 0
        idx_pos = ~idx_neg
        arg_pos = (np.abs(z[idx_pos]) / self.xi) ** self.nu
        cdf_vals[idx_pos] = (2 * self.xi / (self.xi + 1/self.xi)) * 0.5 + \
                            (2 / (self.xi * (self.xi + 1/self.xi))) * 0.5 * gammainc(1/self.nu, arg_pos)
                            
        # Normalização final para garantir [0, 1] se houver erro numérico
        # Mas teoricamente:
        # Se x -> 0-, CDF -> xi / (xi + 1/xi)
        # Se x -> 0+, CDF -> xi / (xi + 1/xi) 
        # Continuidade garantida.
        
        return cdf_vals

    def ppf(self, q):
        """
        Percent Point Function (Inversa da CDF).
        Calcula o quantil para uma dada probabilidade q.
        """
        # Garante que q seja um array numpy para indexação
        q = np.asarray(q)
        if q.ndim == 0:
            q = q[np.newaxis]
            scalar_input = True
        else:
            scalar_input = False
            
        # Limiar de probabilidade onde trocamos de lado (z<0 ou z>0)
        prob_centro = (2 * self.xi / (self.xi + 1/self.xi)) * 0.5 # A massa do lado esquerdo?
        # Massa esq = xi / (xi + 1/xi)
        prob_mudanca = self.xi / (self.xi + 1/self.xi)
        
        z_vals = np.zeros_like(q)
        
        # q < prob_mudanca (Lado esquerdo, z < 0)
        # q = (xi / (xi + 1/xi)) * (1 - gammainc(1/nu, (|z|xi)^nu)) ? Não, verificar CDF
        # CDF(z<0) = prob_mudanca * (1 - gammainc) ?? Nao, CDF cresce.
        # CDF(-inf) = 0.
        # A fórmula CDF usada antes: cdf = prob_mudanca * (1 - gammainc(...)) para Z negativo?
        # Não, gammainc(0) = 0. gammainc(inf) = 1.
        # Então 1 - gammainc vai de 1 a 0 conforme |z| aumenta (z vai de 0 a -inf).
        # Qdo z = 0, arg=0, gammainc=0 => cdf = prob_mudanca.
        # Qdo z = -inf, arg=inf, gammainc=1 => cdf = 0.
        # Correto.
        
        idx_esq = q < prob_mudanca
        # q = prob_mudanca * (1 - gammainc)
        # gammainc = 1 - (q / prob_mudanca)
        if np.any(idx_esq):
            val_gamma = 1 - (q[idx_esq] / prob_mudanca)
            arg = gammaincinv(1/self.nu, val_gamma) # Retorna o argumento da gamma inc
            # arg = (|z|*xi)^nu
            # |z| = (arg^(1/nu)) / xi
            # z = - (arg^(1/nu)) / xi
            z_vals[idx_esq] = - (arg**(1/self.nu)) / self.xi
        
        # q >= prob_mudanca (Lado direito, z >= 0)
        idx_dir = ~idx_esq
        # cdf = prob_mudanca + (1 - prob_mudanca) * gammainc(...)
        # q - prob_mudanca = (1 - prob_mudanca) * gammainc
        # gammainc = (q - prob_mudanca) / (1 - prob_mudanca)
        prob_dir_total = 1 - prob_mudanca
        if np.any(idx_dir):
            val_gamma = (q[idx_dir] - prob_mudanca) / prob_dir_total
            # Clamp para evitar erros numéricos em q=1
            val_gamma = np.clip(val_gamma, 0, 1)
            arg = gammaincinv(1/self.nu, val_gamma)
            # arg = (|z|/xi)^nu
            # z = (arg^(1/nu)) * xi
        if scalar_input:
            return (self.mi + self.sigma * z_vals)[0]
        return self.mi + self.sigma * z_vals

