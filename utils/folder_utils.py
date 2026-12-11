from pathlib import Path


def create_path(folder_path: str) -> None:
    Path(folder_path).mkdir(parents=True, exist_ok=True)
