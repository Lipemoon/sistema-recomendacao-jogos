import ast
import gzip
import json
from pathlib import Path
import pandas as pd

def load_csv(file_path: str | Path) -> pd.DataFrame:
    """Carrega um arquivo CSV."""

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Arquivo não encontrado: {path}"
        )

    return pd.read_csv(path)

def load_json_gz(file_path: str | Path) -> pd.DataFrame:
    """
    Carrega um arquivo compactado .gz contendo
    um registro por linha.

    Aceita JSON e representações de dicionários Python.
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Arquivo não encontrado: {path}"
        )

    records = []

    with gzip.open(path, "rt", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    record = ast.literal_eval(line)

                if not isinstance(record, dict):
                    raise ValueError(
                        "O registro não é um dicionário."
                    )

                records.append(record)

            except (ValueError, SyntaxError) as error:
                raise ValueError(
                    f"Erro ao interpretar a linha {line_number} "
                    f"do arquivo {path.name}: {error}"
                ) from error

    return pd.DataFrame(records)
