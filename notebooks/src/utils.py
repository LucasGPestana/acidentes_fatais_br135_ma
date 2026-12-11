import pandas as pd
import numpy as np
from scipy.spatial import cKDTree

from typing import Sequence


def calculate_nearest_points_idxs(
        x_coords: Sequence[float],
        y_coords: Sequence[float],
        points_idxs: Sequence[float]
) -> pd.Series:

    """Calcula o ponto mais próximo para cada ponto formado pelos conjuntos de coordenadas 'x' e de coordenadas 'y', retornando os índices do ponto mais próximo de cada ponto formado
 
    Parameters
    ----------
    x_coords: Sequence[float]
        Coordenadas 'x' de cada ponto
    
    y_coords: Sequence[float]
        Coordenadas 'y' de cada ponto
    
    coords_idxs: Sequence[int]
        Índices dos pontos formados por 'x_coords' e 'y_coords' 
    
    Returns
    -------
    pandas.Series
        Objeto Series representando o conjunto de índices dos pontos mais próximos de cada ponto formados pelas coordenadas
    
    """

    if not getattr(x_coords, "__getitem__", None) or not getattr(y_coords, "__getitem__", None) or not getattr(points_idxs, "__getitem__", None):

        raise ValueError("Os parâmetros 'x_coords', 'y_coords' e 'points_idxs' precisam ser sequências ordenadas!")

    x_coords = pd.Series(x_coords, index=points_idxs)
    y_coords = pd.Series(y_coords, index=points_idxs)

    x_coords.loc[x_coords.isnull()] = np.inf
    y_coords.loc[y_coords.isnull()] = np.inf

    coords = pd.concat([x_coords, y_coords], axis=1).to_numpy(dtype=float)

    # Objeto para busca rápida de vizinhos mais próximos
    tree = cKDTree(coords)

    # Obtém o próprio ponto e o ponto mais próximo
    _, idxs = tree.query(coords, k=2)

    # Coluna 0 corresponde ao próprio ponto, e a 1 ao ponto mais próximo
    nearest_points_idxs = idxs[:, 1]

    return pd.Series(nearest_points_idxs, index=points_idxs)