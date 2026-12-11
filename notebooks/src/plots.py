import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from sklearn.base import ClassifierMixin
from sklearn.metrics import ConfusionMatrixDisplay


from typing import Sequence, Any


def plot_confusion_matrix(
        estimator: ClassifierMixin,
        X: Sequence[Sequence[Any]],
        y: Sequence[Any],
        class_labels: Sequence[Any]
) -> plt.Figure:

    """Gera uma figura com um sistema de eixos com um mapa de calor da matriz de confusão gerado pela predição de um conjunto de dados por um estimador.

    Parameters
    ----------
    estimator: sklearn.base.ClassifierMixin
        Estimador usado para prever as saídas dos conjuntos de dados
    
    X: Sequence[Sequence[Any]]
        Estrutura de dados bidimensional que representa a matriz de entradas a ser avaliado
    
    y: Sequence[Any]
        Estrutura de dados unidimensional que representa o vetor de saída a ser avaliado
    
    class_labels: Sequence[Any]
        Rótulos das classes a serem exibidas, conforme a sequência da sua codificação.

        Exemplo:
            Dado um problema de n classes,
            
            0 = class_labels[0]
            1 = class_labels[1]
            2 = class_labels[2]
            ...
            n - 1 = class_labels[n - 1]
            n = class_labels[n]
    
    Returns
    -------
    matplotlib.pyplot.Figure
        Figura com um sistema de eixos com um mapa de calor da matriz de confusão da predição feita pelo estimador no conjunto de dados avaliado

    """

    fig, ax = plt.subplots()

    ConfusionMatrixDisplay.from_estimator(
        estimator,
        X, y,
        display_labels=class_labels,
        cmap="coolwarm",
        ax=ax,
    )

    plt.show()

    return fig

def plot_feature_importance(
        gain_importances: Sequence[float],
        features: Sequence[str],
        top_display_amount: int=0
) -> plt.Figure:

    """Gera uma figura com um sistemas de eixos de barras correspondente ao ganho da divisão que usa o atributo (feature).

    Parameters
    ----------
    gain_importances: Sequence[float]
        Conjunto de dados correspondente ao ganho de informação obtido das divisões nos nós de cada atributo

    features: Sequence[str]
        Conjunto de dados correspondente ao nome dos atributos (features), cuja posição indica o ganho de informação em 'gain_importances'
    
    top_display_amount: int (Padrão: 0)
        Quantidade de atributos com maiores ganhos de informação que serão exibidos. Se 0, todos os atributos serão exibidos.

    Returns
    -------
    matplotlib.pyplot.Figure
        Figura com o sistema de eixos de barras dos ganhos de informação dos atributos
    
    """

    idxs_order = np.argsort(
        gain_importances
    )

    if top_display_amount > 0:

        idxs_order = idxs_order[-top_display_amount:]

    fig, ax = plt.subplots()

    sns.barplot(
        x=features,
        y=gain_importances,
        order=features[idxs_order],
        ax=ax,
    )

    # Eixo Y
    ax.set_ylabel("Ganho Total de Informação")


    # Eixo X
    ax.set_xlabel("Atributos")

    ax.tick_params(axis='x', labelrotation=90)


    for direction in ["top", "right"]:

        ax.spines[direction].set_visible(False)

    plt.show()

    return fig

def plot_permutation_importance(
    mean_importances: Sequence[float],
    features: Sequence[str],
    metric: str,    
) -> plt.Figure:

    """Gera uma figura com um sistemas de eixos de barras correspondente a média da diferença entre a métrica selecionada antes e depois da permutação de cada atributo.
    
    Parameters
    ----------
    mean_importances: Sequence[float]
        Conjunto de dados correspondente a média da diferença entre da métrica selecionada antes e depois da permutação
    
    features: Sequence[str]
        Conjunto de dados correspondente ao nome dos atributos (features), cuja posição indica a média da diferença entre a métrica antes e depois da permutação
        
    metric: str
        Métrica avaliada na permutação ('accuracy', 'precision', 'recall', 'f1')
    
    Returns
    -------
    matplotlib.pyplot.Figure
        Figura com o sistema de eixos de barras das médias das diferenças entre a métrica selecionada antes e depois da permutação de cada atributo.
        
    """

    # Dicionário que associa cada métrica ao seu respectivo rótulo em pt-br
    metrics_labels = {
        "accuracy": "Acurácia",
        "f1": "F1-score",
        "recall": "Recall",
        "precision": "Precisão"
    }

    idxs_order = np.argsort(
        mean_importances,
    )

    fig, ax = plt.subplots()

    sns.barplot(
        x=mean_importances,
        y=features,
        order=features[idxs_order],
        orient='h',
        ax=ax,
    )

    # Eixo X
    ax.set_xlabel(f"Diferença de {metrics_labels[metric]} antes e depois da Permutação")

    min_value_importances = min(mean_importances)
    max_value_importances = max(mean_importances)

    higher_mod = max(
        [
            abs(min_value_importances),
            abs(max_value_importances)
        ]
    )

    ax.set_xlim(
        (-higher_mod, higher_mod)
    )

    # Eixo Y
    ax.set_ylabel("Atributos")


    for direction in ["right", "top"]:

        ax.spines[direction].set_visible(False)

    plt.show()

    return fig

def plot_table(
        cells: Sequence[Sequence[Any]],
        rows_labels: Sequence[Any],
        cols_labels: Sequence[Any]
) -> plt.Figure:

    """Gera uma figura com um sistema de eixo com uma tabela formada pelas células de 'cells'

    Parameters
    ----------
    cells: Sequence[Sequence[Any]]
        Estrutura de dados bidimensional que representa as células da tabela
    
    rows_labels: Sequence[Any]
        Rótulos das linhas da tabela
    
    cols_labels: Sequence[Any]
        Rótulos das colunas da tabela
    
    Returns
    -------
    matplotlib.pyplot.Figure
        Figura com sistema de eixo com a tabela formada pelas células e rótulos fornecidas

    """

    fig, ax = plt.subplots(figsize=(14, 6))

    table = ax.table(
        cellText=cells,
        rowLabels=rows_labels,
        colLabels=cols_labels,
        cellLoc="center",
        rowLoc="left",
        loc="center",
    )

    # Ajustes visuais e de tipografia

    table.auto_set_font_size(False)
    table.set_fontsize(10)

    # Ajusta a escala das linhas e colunas
    table.scale(1.0, 1.35)


    # Destaque sutil no cabeçalho e alternância de linhas
    for idxs, cell in table.get_celld().items():

        row, column = idxs

        cell.set_edgecolor("#CCCCCC")
        cell.set_linewidth(0.8)

        if row == 0:

            cell.set_facecolor("#2B3A4A")
            cell.set_text_props(color="white", weight="bold")

        elif column == -1:

            cell.set_facecolor("#F4F6F8")
            cell.set_text_props(weight="bold")

        elif row % 2 == 0:

            cell.set_facecolor("#FAFBFD")

        else:

            pass


    # Oculta os eixos e os "espinhos"
    ax.xaxis.set_visible(False)
    ax.yaxis.set_visible(False)

    ax.set_frame_on(False)


    plt.tight_layout()
    plt.show()

    return fig