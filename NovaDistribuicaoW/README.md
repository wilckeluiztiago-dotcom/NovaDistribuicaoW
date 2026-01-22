# Nova Distribuição Probabilística de Wilcke
### Para Modelagem Financeira de Caudas Pesadas e Assimetria Dinâmica

**Autor:** Luiz Tiago Wilcke  

---

## 1. Introdução

Este projeto apresenta a **Distribuição de Wilcke**, uma nova especificação probabilística desenhada para capturar com rigor matemático os fatos estilizados dos mercados financeiros:
1. **Caudas Pesadas (Heavy Tails):** Probabilidade de eventos extremos superior à da distribuição Normal.
2. **Assimetria (Skewness):** Tendência de quedas (crashes) serem mais abruptas que altas.
3. **Memória de Mercado:** Incorporação de parâmetros que refletem a persistência de volatilidade.

A implementação é realizada 100% em Python, com módulos independentes para núcleo matemático, geração de números aleatórios, inferência estatística e aplicações financeiras (VaR, Opções, Portfolio).

---

## 2. Especificação Matemática Rigorosa

A Função Densidade de Probabilidade (PDF) da Distribuição Wilcke ($\mathcal{W}$) é definida como uma generalização da *Skewed Generalized Error Distribution* (SGED), introduzindo uma parametrização robusta para finanças.

Seja $z = \frac{x-\mu}{\sigma}$ a variável padronizada. A PDF é dada por:

$$
f(x | \mu, \sigma, \nu, \xi) = \frac{C}{\sigma} \exp\left( - \frac{1}{\nu} \left| \frac{x-\mu}{\sigma} \cdot \Xi(z) \right|^\nu \right)
$$

Onde:
- **$\mu$ (Localização):** Média ou moda da distribuição.
- **$\sigma$ (Escala):** Medida de dispersão base dos retornos.
- **$\nu$ (Forma/Caudas):** Controla o decaimento das caudas.
  - Se $\nu = 2$: Distribuição Normal.
  - Se $\nu = 1$: Distribuição Laplace (Caudas mais pesadas).
  - Se $\nu < 2$: Distribuição Platicúrtica (Caudas grossas, típico de criptoativos).
- **$\xi$ (Assimetria):** Controla a massa de probabilidade relativa entre perdas e ganhos.
  - $\xi = 1$: Simétrica.
  - $\xi < 1$: Assimetria negativa (Crash Risk).

A função de assimetria $\Xi(z)$ é definida por:

$$
\Xi(z) = 
\begin{cases} 
\xi & \text{se } z < 0 \\
\frac{1}{\xi} & \text{se } z \ge 0 
\end{cases}
$$

A constante de normalização $C$ garante que $\int_{-\infty}^{\infty} f(x) dx = 1$:

$$
C = \frac{\nu}{2 \Gamma(1/\nu)} \left( \frac{2}{\xi + \xi^{-1}} \right)
$$

---

## 3. Aplicações Financeiras

### 3.1 Value at Risk (VaR)
O VaR com confiança $\alpha$ sob a distribuição Wilcke é obtido pela inversão da Função de Distribuição Acumulada (CDF):

$$
\text{VaR}_\alpha = \mu + \sigma \cdot F^{-1}(\alpha; \nu, \xi)
$$

A CDF $F(x)$ utiliza a função gama incompleta regularizada:

$$
F(x) = \frac{1}{2} \left[ 1 + \text{sgn}(z) \cdot \frac{\gamma(1/\nu, |z \cdot \Xi|^\nu)}{\Gamma(1/\nu)} \right]_{\text{ajustado}}
$$

### 3.2 Precificação de Derivativos (Opções)
Utilizamos simulação de Monte Carlo com o gerador estocástico Wilcke para apreçar opções Europeias onde o ativo subjacente segue um processo de Lévy com incrementos Wilcke:

$$
S_T = S_0 \exp\left( (r - \omega)T + \sigma_W \cdot Z_W(T) \right)
$$

### 3.3 Modelo de Volatilidade (Wilcke-GARCH)
A volatilidade condicional é modelada assumindo que os erros padronizados seguem a distribuição Wilcke:

$$
\sigma_t^2 = \omega + \alpha \epsilon_{t-1}^2 + \beta \sigma_{t-1}^2
$$
$$
\epsilon_t = \sigma_t z_t, \quad z_t \sim \mathcal{W}(0, 1, \nu, \xi)
$$

---

## 4. Estrutura do Projeto

O código está organizado em **16 módulos** principais:

### Núcleo (`/core`)
- `math_core.py`: Definição matemática da PDF, CDF e PPF.
- `random_gen.py`: Gerador de números aleatórios (Inverse Transform Sampling).
- `stats_properties.py`: Cálculo de momentos (Média, Variância, Skewness teórico).

### Dados e Infra (`/data`, raiz)
- `data_loader.py`: Integração com Yahoo Finance.
- `config.py`: Parâmetros globais.
- `utils.py`: Ferramentas auxiliares.

### Inferência (`/inference`)
- `estimators.py`: *Maximum Likelihood Estimation* (MLE) com otimização numérica L-BFGS-B.
- `fit_tests.py`: Testes Kolmogorov-Smirnov (KS) e métricas AIC/BIC.

### Aplicações (`/app`)
- `risk_metrics.py`: Cálculo de VaR e Expected Shortfall.
- `volatility_model.py`: GARCH com inovações não-gaussianas.
- `option_pricing.py`: Precificação neutra ao risco via simulação.
- `portfolio_opt.py`: Otimização de média-risco.

### Visualização (`/viz`)
- `plots_distribution.py`: Gráficos teóricos e de sensibilidade.
- `plots_financial.py`: Gráficos de mercado e backtests.
- `visualization_core.py`: Motor gráfico (Matplotlib/Seaborn).

### Comparação (`/viz`, main)
- Módulos integrados para comparação com Normal e Student-t.

---

## 5. Como Executar

O sistema gera automaticamente **20 gráficos** demonstrando a superioridade da Distribuição Wilcke no ajuste de caudas pesadas.

```bash
# Instalar dependências
pip install numpy pandas scipy matplotlib seaborn yfinance arch

# Executar análise completa
python main.py
```

Os resultados gráficos serão salvos na pasta `/plots`.

---

© 2026 Luiz Tiago Wilcke. Todos os direitos reservados.

