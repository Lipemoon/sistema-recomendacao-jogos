from pathlib import Path

# Diretório principal do projeto
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Diretórios de armazenamento dos dados
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# Diretório dos notebooks
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
