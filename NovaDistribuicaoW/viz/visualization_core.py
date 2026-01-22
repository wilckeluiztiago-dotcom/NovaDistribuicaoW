# viz/visualization_core.py
# Motor de Visualização
# Autor: Luiz Tiago Wilcke

import matplotlib.pyplot as plt
import seaborn as sns
import os
from config import DIRETORIO_IMAGENS

class MotorVisualizacao:
    def __init__(self):
        sns.set_theme(style="darkgrid")
        self.diretorio = DIRETORIO_IMAGENS
        if not os.path.exists(self.diretorio):
            os.makedirs(self.diretorio)

    def salvar_figura(self, fig, nome_arquivo):
        caminho = os.path.join(self.diretorio, nome_arquivo)
        fig.savefig(caminho, dpi=300, bbox_inches='tight')
        plt.close(fig)
        return caminho
