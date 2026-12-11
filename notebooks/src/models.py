import pandas as pd
import numpy as np


from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.base import ClassifierMixin
from sklearn.model_selection import (
    KFold,
    cross_validate,
    GridSearchCV
)


from typing import Sequence, Any, Dict


def construct_pipeline(
        estimator: ClassifierMixin, 
        preprocessing: ColumnTransformer=None
    ) -> Pipeline:

    """Constrói um objeto Pipeline do scikit-learn com etapas de classificador e pré-processamento dos atributos

    Parameters
    ----------
    estimator: sklearn.base.ClassifierMixin
        Estimador do pipeline
    
    preprocessing: sklearn.compose.ColumnTransformer
        Transformadores dos atributos do pipeline
    
    Returns
    -------
    sklearn.pipeline.Pipeline
        Objeto Pipeline com o estimador e transformadores

    """

    steps = []

    if preprocessing:

        steps.append(("preprocessing", preprocessing))

    steps.append(("clf", estimator))

    return Pipeline(steps)


def apply_cross_validate(
        X: Sequence[Sequence[Any]], y: Sequence[Any],
        estimator: ClassifierMixin,
        preprocessing: ColumnTransformer=None,
        kf: KFold=None,
) -> Dict[str, np.ndarray[float]]:

    """Aplica a técnica de validação cruzada em um conjunto de dados através do estimador

    Parameters
    ----------
    X: Sequence[Sequence[Any]]
        Estrutura de dados ordenada e bidimensional que representa a matriz de entradas
    
    y: Sequence[Sequence[Any]]
        Estrutura de dados ordenada e unidimensional que representa o vetor de saídas
    
    estimator: sklearn.base.ClassifierMixin
        Estimador com o qual a técnica de validação cruzada será aplicada

    preprocessing: sklearn.compose.ColumnTransformer
        Transformadores dos atributos

    kf: sklearn.model_selection.KFold
        Validador cruzado com dados sobre a divisão aplicada na validação cruzada

    Returns
    -------
    Dict[str, numpy.ndarray[float]]
        Dicionário com os valores das métricas resultantes da validação cruzada, sendo as chaves os nomes das métricas e os valores o conjunto de resultados de cada divisão.

    """

    pipeline = construct_pipeline(estimator, preprocessing)

    metrics = [
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
    ]

    results = cross_validate(
        pipeline,
        X, y,
        cv=kf,
        scoring=metrics,
        return_train_score=True,
        n_jobs=-1,
        error_score="raise",
    )

    results["total_time"] = results["fit_time"] + results["score_time"]

    return results

def struct_cross_validation_results_on_dataframe(results: Dict[str, Dict[str, np.ndarray[int]]]) -> pd.DataFrame:

    """Estrutura os resultados da técnica de validação cruzada em um objeto DataFrame.

    Parameters
    ----------
    results: Dict[str, Dict[str, numpy.ndarray[float]]]
        Dicionário com o nome do estimador como chaves, e o dicionário dos resultados da validação cruzada como valores.

    Returns
    -------
    pandas.DataFrame
        Objeto DataFrame do pandas cujos registros representam os resultados de uma divisão da validação cruzada para um estimador específico.

    """

    df_results = pd.DataFrame(results).T

    df_results = df_results.explode(df_results.columns.tolist()).reset_index(names="model")

    return df_results

def get_grid_search_cv(
        estimator: ClassifierMixin,
        preprocessing: ColumnTransformer,
        param_grid: Dict[str, Sequence[Any]],
        kf: KFold=None,
        prior_metric: str="accuracy"
) -> GridSearchCV:

    """Obtém um objeto GridSearch para busca dos melhores hiperparâmetros para o estimador, com a aplicação da validação cruzada.

    Parameters
    ----------
    estimator: sklearn.base.ClassifierMixin
        Estimador com o qual os hiperparâmetros serão buscados
    
    preprocessing: sklearn.compose.ColumnTransformer
        Transformadores dos atributos
    
    param_grid: Dict[str, Sequence[Any]]
        Dicionário que representa a grade de parâmetros, com as chaves sendo o nome do hiperparâmetro e os valores sendo o conjunto de possíveis valores do parâmetro

    kf: sklearn.model_selection.KFold
        Validador cruzado com dados sobre a divisão aplicada na validação cruzada

    prior_metric: str
        Métrica prioritária para escolha dos hiperparâmetros
    
    Returns
    -------
    sklearn.model_selection.GridSearchCV
        Objeto GridSearchCV para busca de hiperparâmetros
           
    """

    pipeline = construct_pipeline(estimator, preprocessing)

    metrics = [
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
    ]

    return GridSearchCV(
        pipeline,
        cv=kf,
        param_grid=param_grid,
        scoring=metrics,
        refit=prior_metric,
        return_train_score=True,
        n_jobs=-1,
    )

def struct_grid_search_cross_validation_results_on_dict(grid_search: GridSearchCV) -> Dict[str, Dict[str, np.ndarray[float]]]:

    """Estrutura os resultados da técnica de validação cruzada aplicada ao modelo selecionado no GridSearchCV em um dicionário.

    Parameters
    ----------
    grid_search: sklearn.model_selection.GridSearchCV
        Objeto GridSearchCV com parâmetros ajustados e aplicação da validação cruzada
    
    Returns
    -------
    Dict[str, Dict[str, numpy.ndarray[float]]]
        Dicionário com o nome "GridSearchModel" como chave, e os valores são dicionários contendo as métricas como chaves e os resultados de cada divisão da validação cruzada como valores.

        O retorno segue esse formato para estar em conformidade com o parâmetro "results" da função "struct_cross_validation_results_on_dataframe". 

    """

    grid_search_cv_results = {}

    grid_search_cv_results["GridSearchModel"] = {} 

    metrics = ["accuracy", "balanced_accuracy", "precision", "recall", "f1"]

    for metric in metrics:

        train_splits_results = []
        test_splits_results = []

        for split in range(0, grid_search.cv.n_splits):

            cv_results_train_key = f"split{split}_train_{metric}"
            cv_results_test_key = f"split{split}_test_{metric}"

            train_split_result = grid_search.cv_results_[cv_results_train_key][grid_search.best_index_]
            test_split_result = grid_search.cv_results_[cv_results_test_key][grid_search.best_index_]

            train_splits_results.append(train_split_result)
            test_splits_results.append(test_split_result)

        grid_search_model_train_key = f"train_{metric}"
        grid_search_model_test_key = f"test_{metric}"

        grid_search_cv_results["GridSearchModel"][grid_search_model_train_key] = np.array(train_splits_results)
        grid_search_cv_results["GridSearchModel"][grid_search_model_test_key] = np.array(test_splits_results)

    return grid_search_cv_results