# utils.py
# Funções Auxiliares
# Autor: Luiz Tiago Wilcke

import os
import matplotlib.pyplot as plt
import seaborn as sns
from config import ESTILO_GRAFICO, DIRETORIO_IMAGENS

def configurar_ambiente_grafico():
    """Configura o estilo global dos gráficos (matplotlib/seaborn)."""
    sns.set_theme(style="darkgrid")
    plt.rcParams['figure.figsize'] = (12, 6)
    plt.rcParams['axes.titlesize'] = 16
    plt.rcParams['axes.labelsize'] = 14
    plt.rcParams['xtick.labelsize'] = 12
    plt.rcParams['ytick.labelsize'] = 12
    
def garantir_diretorio(caminho):
    """Cria o diretório se não existir."""
    if not os.path.exists(caminho):
        os.makedirs(caminho)

def salvar_grafico(fig, nome_arquivo):
    """Salva a figura no diretório de imagens padrão."""
    garantir_diretorio(DIRETORIO_IMAGENS)
    caminho_completo = os.path.join(DIRETORIO_IMAGENS, nome_arquivo)
    fig.savefig(caminho_completo, dpi=300, bbox_inches='tight')
    print(f"Gráfico salvo em: {caminho_completo}")

def formatar_numero(numero, casas=4):
    """Formata número para string com precisão definida."""
    return f"{numero:.{casas}f}"
