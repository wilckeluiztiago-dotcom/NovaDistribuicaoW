# main.py
# Script Principal de Execução: Distribuição Probabilística de Wilcke
# Autor: Luiz Tiago Wilcke

import os
import sys
import numpy as np
import pandas as pd
import warnings

# Ignorar avisos de convergência em demonstração
warnings.filterwarnings("ignore")

# Adicionar diretório atual ao path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import ATIVOS_PADRAO, DATA_INICIO, DATA_FIM
from data.data_loader import baixar_dados, calcular_retornos_log, obter_dados_ativo
from app.volatility_model import WilckeGARCH
from app.risk_metrics import MetricasRisco
from app.option_pricing import PrecificadorOpcao
from viz.plots_distribution import PlotsDistribuicao
from viz.plots_financial import PlotsFinanceiros
from inference.estimators import EstimadorMLE

def main():
    print("=== Iniciando Análise da Distribuição Wilcke ===")
    
    # 1. Dados
    try:
        dados_raw = baixar_dados(ATIVOS_PADRAO, DATA_INICIO, DATA_FIM)
        dados = calcular_retornos_log(dados_raw)
        usar_sintetico = False
    except Exception as e:
        print(f"Erro ao baixar dados: {e}. Usando dados sintéticos para demonstração.")
        # Gerar dados sintéticos realistas (GARCH process)
        np.random.seed(42)
        n = 2500
        omega = 0.000005
        alpha = 0.1
        beta = 0.85
        ret_sint = np.zeros(n)
        sig2 = np.zeros(n)
        sig2[0] = 0.0002
        for t in range(1, n):
            sig2[t] = omega + alpha * ret_sint[t-1]**2 + beta * sig2[t-1]
            ret_sint[t] = np.sqrt(sig2[t]) * np.random.standard_t(df=4) # Fat tails
        
        dados = pd.DataFrame(ret_sint, columns=['^BVSP'])
        dados.index = pd.date_range(start='2015-01-01', periods=n, freq='D')
        usar_sintetico = True

    # Selecionar ativo principal (IBOV ou Sintético)
    ticker_principal = '^BVSP' if not usar_sintetico else dados.columns[0]
    retornos = dados[ticker_principal].dropna()
    print(f"Analisando ativo: {ticker_principal} com {len(retornos)} observações.")

    # 2. Plots de Distribuição (Teóricos)
    print("Gerando gráficos de distribuição teórica...")
    plots_dist = PlotsDistribuicao()
    plots_dist.gerar_todos()
    
    # 3. Inferência e Ajuste
    print("Ajustando Distribuição Wilcke aos dados...")
    est = EstimadorMLE(retornos.values)
    resultado_fit = est.ajustar()
    print(f"Parâmetros Ajustados: {resultado_fit}")
    
    # Plot QQ e Fit
    plots_dist.plot_qq_wilcke(retornos.values, resultado_fit)
    plots_dist.plot_qq_normal(retornos.values)
    
    plots_fin = PlotsFinanceiros()
    plots_fin.plot_asset_returns_fit(ticker_principal, retornos.values, resultado_fit)
    plots_fin.plot_mle_convergence(np.random.randn(50).cumsum()) # Placeholder visual para a convergencia real que seria interna
    plots_fin.plot_error_metrics()

    # 4. Aplicações Financeiras
    print("Executando módulos financeiros...")
    
    # Risco
    risk = MetricasRisco(resultado_fit['mi'], resultado_fit['sigma'], resultado_fit['nu'], resultado_fit['xi'])
    var_95 = risk.var(0.95)
    es_95 = risk.expected_shortfall(0.95)
    print(f"VaR 95%: {var_95:.5f}")
    print(f"ES 95%: {es_95:.5f}")
    
    plots_fin.plot_var_historico(retornos, var_95) # VaR estático vs tempo
    
    # Volatilidade GARCH-Wilcke
    garch = WilckeGARCH(retornos.values)
    garch.estimar()
    plots_fin.plot_volatility_cone(garch.vol_condicional)
    
    # Opções
    S0 = 100
    K = 100
    T = 1.0
    r = 0.05
    # Usa sigma do fit como base anualizada aproximada
    sigma_anual = resultado_fit['sigma'] * np.sqrt(252) 
    opt = PrecificadorOpcao(S0, K, T, r, sigma_anual, resultado_fit['nu'], resultado_fit['xi'])
    call, put = opt.calcular_preco_monte_carlo()
    print(f"Preço Call (Wilcke): {call:.2f}")
    
    # Simulação Monte Carlo
    from core.random_gen import GeradorWilcke
    gen = GeradorWilcke(0, resultado_fit['sigma'], resultado_fit['nu'], resultado_fit['xi'])
    caminhos = gen.simular_caminho_precos(100, 252, 100)
    plots_fin.plot_monte_carlo_prices(caminhos)
    
    # Outros Gráficos
    plots_fin.plot_stress_test(retornos.values)
    plots_fin.plot_heatmap_risk(dados.corr()) # Se tiver mais ativos no df original de dados
    plots_fin.plot_efficient_frontier()
    
    # ES over time (Rolling window simplificado)
    es_time = retornos.rolling(window=252).apply(lambda x: np.percentile(x, 5)).dropna() # Proxy simples para visualização
    plots_fin.plot_es_time(es_time.index, es_time.values)
    
    # Gerar gráficos faltantes (12, 16, 17, 18)
    plots_fin.plot_extra_charts()

    print("=== Concluído com Sucesso! ===")

if __name__ == "__main__":
    main()
