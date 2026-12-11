import os

# Caminho do Diretório do projeto
PROJECT_DIRPATH = os.path.dirname(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

# Caminho do Diretório dos dados
DATA_DIRPATH = os.path.join(
    PROJECT_DIRPATH,
    "data"
)

# Caminho do diretório dos dados originais
ORIGINAL_DATA_DIRPATH = os.path.join(
    DATA_DIRPATH,
    "original"
)

# Caminho do diretório dos dados processados
PROCESSED_DATA_DIRPATH = os.path.join(
    DATA_DIRPATH,
    "processed"
)

# Caminho do diretório dos dados juntados
MERGED_DATA_DIRPATH = os.path.join(
    DATA_DIRPATH,
    "merged"
)

# Dicionário com os caminhos dos arquivos com os dados de acidentes da PRF

datatran_filepaths = {}

for year in range(2021, 2027):

    datatran_filepaths[str(year)] = os.path.join(
        ORIGINAL_DATA_DIRPATH,
        f"datatran{year}.csv"
    )

# Caminho do arquivo com os dados de acidentes juntados

MERGED_DATATRAN_FILEPATH = os.path.join(
    MERGED_DATA_DIRPATH,
    "datatran.csv"
)

# Caminho do arquivo com os dados de acidentes processados
PROCESSED_DATATRAN_FILEPATH = os.path.join(
    PROCESSED_DATA_DIRPATH,
    "processed_datatran.parquet",
)

# Caminho do diretório de relatórios
RELATORIES_DIRPATH = os.path.join(
    PROJECT_DIRPATH,
    "relatories"
)

# Caminho do diretório de imagens
IMAGES_DIRPATH = os.path.join(
    RELATORIES_DIRPATH,
    "images"
)

# Caminho do diretório de logs
LOGS_DIRPATH = os.path.join(
    RELATORIES_DIRPATH,
    "logs"
)

# Caminho do diretório de modelos
MODELS_DIRPATH = os.path.join(
    PROJECT_DIRPATH,
    "models"
)
