# data/data_loader.py
# Módulo de Carregamento de Dados Financeiros
# Autor: Luiz Tiago Wilcke

import yfinance as yf
import pandas as pd
import numpy as np
import os
from config import DIRETORIO_DADOS

def baixar_dados(tickers, inicio, fim, intervalo='1d'):
    """
    Baixa dados históricos do Yahoo Finance.
    
    Args:
        tickers (list): Lista de códigos dos ativos (e.g., ['^BVSP', 'PETR4.SA']).
        inicio (str): Data inicial 'YYYY-MM-DD'.
        fim (str): Data final 'YYYY-MM-DD'.
        intervalo (str): Intervalo dos dados ('1d', '1wk', etc).
        
    Returns:
        pd.DataFrame: DataFrame com preços de fechamento ajustados.
    """
    if not os.path.exists(DIRETORIO_DADOS):
        os.makedirs(DIRETORIO_DADOS)

    print(f"Baixando dados para: {tickers} de {inicio} a {fim}...")
    dados = yf.download(tickers, start=inicio, end=fim, interval=intervalo, progress=False, threads=True)
    
    # Se baixou mais de um ativo, pega 'Adj Close'
    if isinstance(dados.columns, pd.MultiIndex):
        dados = dados['Adj Close']
    else:
        # Se for um único ativo mas a estrutura pode variar, garantir 'Adj Close' se disponível
        if 'Adj Close' in dados.columns:
            dados = dados['Adj Close']
        elif 'Close' in dados.columns:
             dados = dados['Close']

    # Salva em cache
    caminho_csv = os.path.join(DIRETORIO_DADOS, "dados_historicos.csv")
    dados.to_csv(caminho_csv)
    print(f"Dados salvos em {caminho_csv}")
    
    return dados

def carregar_dados_locais():
    """Carrega dados salvos localmente."""
    caminho_csv = os.path.join(DIRETORIO_DADOS, "dados_historicos.csv")
    if os.path.exists(caminho_csv):
        return pd.read_csv(caminho_csv, index_col=0, parse_dates=True)
    else:
        raise FileNotFoundError(f"Arquivo não encontrado: {caminho_csv}. Execute baixar_dados() primeiro.")

def calcular_retornos_log(dados):
    """Calcula retornos logarítmicos dos ativos."""
    retornos = np.log(dados / dados.shift(1)).dropna()
    return retornos

def obter_dados_ativo(ticker, calcular_retorno=True):
    """
    Obtém série de um único ativo.
    """
    dados = carregar_dados_locais()
    if ticker not in dados.columns:
        # Tenta verificar se os dados foram salvos de outra forma ou baixar individualmente
        # Simplificação: assume que já baixou tudo junto
        raise ValueError(f"Ticker {ticker} não encontrado nos dados locais.")
    
    serie = dados[ticker].dropna()
    if calcular_retorno:
        return calcular_retornos_log(serie)
    return serie
