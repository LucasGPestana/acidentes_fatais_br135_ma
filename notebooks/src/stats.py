import pandas as pd
import numpy as np

from typing import Sequence, Any, Union


def get_frequency_distribution_table(
        data: Sequence[Any], 
        data_type: str, 
        bins: Union[int, Sequence[float], None]=None
) -> pd.DataFrame:

    """Obtém uma tabela da distribuição de frequência do conjunto de dados

    Parameters
    ----------
    data: Sequence[Any]
        Conjunto de dados em uma estrutura unidimensional ordernada
    
    data_type: str
        Natureza dos dados contidos no conjunto (contínua, discreta, nominal ou ordinal)
    
    bins: Union[int, Sequence[float], None] (Padrão: None)
        Paramêtro de controle dos intervalos de um atributo contínuo.

        Se int, indica o número de intervalos.

        Se Sequence[float], indica os limites de cada intervalo, podendo haver amplitudes diferentes entre esses intervalos

    Returns
    -------
    pandas.DataFrame
        Objeto Dataframe que representa a tabela de distribuição de frequências, cujos índices são as diferentes categorias do conjunto e as colunas as frequências.
        
    """

    if not getattr(data, "__getitem__", None):

        raise ValueError("O valor do parâmetro data não é uma sequência!")

    if not getattr(bins, "__getitem__", None) and not isinstance(bins, int) and bins is not None:

        raise ValueError("O valor do parâmetro bins não é válido. Tipos possíveis: int, Sequence[float] ou NoneType!")

    # Converte para um objeto Series do pandas
    categories = pd.Series(data)

    match data_type:
        
        case "continuous":

            if bins is None:

                raise ValueError("O parâmetro bins não pode ser 'None' se data_type for 'continuous'!")

            categories, bin_edges = pd.cut(data, bins=bins, retbins=True)

            if bin_edges.shape[0] > 2:

                intervals_range = bin_edges[1] - bin_edges[0]

        case "discrete" | "nominal" | "ordinal":

            intervals_range = 1

        case _:

            raise ValueError("Valor inválido do parâmetro 'data_type'. Possíveis valores: 'continuous', 'discrete', 'ordinal' e 'nominal'!")

    abs_frequencies = categories.value_counts().sort_index()
    rel_frequencies = categories.value_counts(normalize=True).sort_index()
    dens_frequencies = rel_frequencies / intervals_range
    cumm_frequencies = rel_frequencies.cumsum()

    frequency_dist_data = {
        "Frequência Absoluta": abs_frequencies,
        "Frequência Relativa": rel_frequencies,
        "Densidade de Frequência": dens_frequencies,
        "Frequência Acumulada": cumm_frequencies,
    }

    df_frequency_dist =  pd.DataFrame(
        frequency_dist_data
    )

    return df_frequency_dist

def get_frequency_distribution_table_by_class(
        data: Sequence[Any],
        classes: Sequence[Any],
        data_type: str,
        bins: Union[int, Sequence[float], None]=None,
) -> pd.DataFrame:

    """Obtém uma tabela da distribuição de frequência do conjunto de dados para cada classe
    
    Parameters
    ----------
    data: Sequence[Any]
        Conjunto de dados em uma estrutura unidimensional ordernada
    
    classes: Sequence[Any]
        Conjunto de classes em uma estrutura unidimensional ordenada, cuja posição indica a classe de cada valor em 'data'
        
    data_type: str
        Natureza dos dados contidos no conjunto (contínua, discreta, nominal ou ordinal)
        
    bins: Union[int, Sequence[float], None] (Padrão: None)
        Paramêtro de controle dos intervalos de um atributo contínuo.
    
        Se int, indica o número de intervalos.
    
        Se Sequence[float], indica os limites de cada intervalo, podendo haver amplitudes diferentes entre esses intervalos
    
    Returns
    -------
    pandas.DataFrame
        Objeto Dataframe que representa a tabela de distribuição de frequências para cada classe, cujos índices são o conjunto de classes e categorias do conjunto de dados, e as colunas as frequências.

    """

    if not getattr(data, "__getitem__", None):
    
        raise ValueError("O valor do parâmetro 'data' não é uma sequência!")

    if not getattr(classes, "__getitem__", None):
        
            raise ValueError("O valor do parâmetro 'classes' não é uma sequência!")
    
    if not getattr(bins, "__getitem__", None) and not isinstance(bins, int) and bins is not None:
    
        raise ValueError("O valor do parâmetro 'bins' não é válido. Tipos possíveis: int, Sequence[float] ou NoneType!")

    data = pd.Series(data)
    classes = pd.Series(classes)

    match data_type:

        case "continuous":

            if bins is None:

                ValueError("O parâmetro bins não pode ser 'None' se 'data_type' for 'continuous'!")

            bin_edges = np.histogram_bin_edges(data, bins=bins)


        case "nominal" | "ordinal" | "discrete":

            bin_edges = None

        case _:

            raise ValueError("Valor inválido do parâmetro data_type. Possíveis valores: 'continuous', 'discrete', 'ordinal' e 'nominal'!")

    # Obtém um dicionário com as classes como chave e um conjunto de índices dos registros dessa classe como valor
    class_group_indexes_dict = classes.groupby(classes).groups

    tables = {}

    for class_value, indexes in class_group_indexes_dict.items():

        # Seleciona os dados do conjunto que correspondem a classe 'class_value'
        class_value_data = data.loc[indexes]

        tables[class_value] = get_frequency_distribution_table(
            class_value_data,
            data_type=data_type,
            bins=bin_edges,
        )

    df_frequency_dist = pd.concat(tables, names=["Classe", "Categoria"])
    return df_frequency_dist