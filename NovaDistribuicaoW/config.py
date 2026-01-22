# config.py
# Configurações Globais do Projeto "NovaDistribuicaoW"
# Autor: Luiz Tiago Wilcke

import os

# Caminhos de Diretórios
DIRETORIO_BASE = os.path.dirname(os.path.abspath(__file__))
DIRETORIO_DADOS = os.path.join(DIRETORIO_BASE, "data")
DIRETORIO_IMAGENS = os.path.join(DIRETORIO_BASE, "plots")

# Configurações de Dados
ATIVOS_PADRAO = [
    "^BVSP",   # Ibovespa
    "PETR4.SA", # Petrobras
    "VALE3.SA", # Vale
    "ITUB4.SA", # Itaú Unibanco
    "BTC-USD",  # Bitcoin
    "USDBRL=X"  # Dólar x Real
]
DATA_INICIO = "2015-01-01"
DATA_FIM = "2024-12-31"

# Configurações de Gráficos
ESTILO_GRAFICO = "seaborn-darkgrid"
TAMANHO_FIGURA = (12, 6)
PALETA_CORES = "viridis"

# Parâmetros Iniciais da Distribuição Wilcke
PARAMETROS_INICIAIS = {
    "mi": 0.0,      # Média (Localização)
    "sigma": 1.0,   # Desvio Padrão (Escala)
    "nu": 1.5,      # Parâmetro de Curtose / Cauda (nu < 2 => caudas pesadas)
    "xi": 1.0,      # Parâmetro de Assimetria (xi != 1 => assimétrico)
    "delta": 0.5    # Parâmetro de Memória de Mercado (Entropia)
}
