import argparse
import json
import re
import shutil
from pathlib import Path

INVALID_CHARS = re.compile(r'[<>:"/\\|?*]')


def read_header(path: Path) -> dict | None:
    """Zwraca nagłówek z pierwszej linii albo None, jeśli plik go nie ma (np. już przetworzony)."""
    with path.open("r", encoding="utf-8") as f:
        first = f.readline()
    try:
        header = json.loads(first)
    except json.JSONDecodeError:
        return None
    if not isinstance(header, dict) or "_id" not in header or "labels" not in header:
        return None
    return header


def unique_target(directory: Path, person_id: str) -> Path:
    safe_id = INVALID_CHARS.sub("_", person_id)
    target = directory / f"generated_{safe_id}.jsonl"
    counter = 2
    while target.exists():
        target = directory / f"generated_{safe_id}_{counter}.jsonl"
        counter += 1
    return target


def process_file(path: Path, dry_run: bool) -> None:
    header = read_header(path)
    if header is None:
        print(f"POMINIĘTO (brak nagłówka, może już przetworzony): {path.name}")
        return

    try:
        person_id = header["labels"]["person_data"]["person_id"]
    except (KeyError, TypeError):
        print(f"POMINIĘTO (brak person_id w nagłówku): {path.name}")
        return

    target = unique_target(path.parent, person_id)
    print(f"{path.name} -> {target.name}")
    if dry_run:
        return

    tmp = target.with_suffix(".jsonl.tmp")
    with path.open("r", encoding="utf-8") as src, tmp.open("w", encoding="utf-8", newline="") as dst:
        src.readline()                  # pomiń pierwszą linię
        shutil.copyfileobj(src, dst)    # skopiuj resztę strumieniowo

    tmp.replace(target)
    path.unlink()


def main():
    parser = argparse.ArgumentParser(
        description="Zmienia nazwy plików generated_<id>.jsonl na generated_<person_id>.jsonl i usuwa nagłówek")
    parser.add_argument("directory", nargs="?", default=".", help="Folder z plikami (domyślnie bieżący)")
    parser.add_argument("--dry-run", action="store_true", help="Tylko pokaż, co zostałoby zrobione")
    args = parser.parse_args()

    directory = Path(args.directory)
    files = sorted(directory.glob("generated_*"))
    if not files:
        print("Nie znaleziono plików generated_*.jsonl")
        return

    for path in files:
        process_file(path, args.dry_run)


if __name__ == "__main__":
    main()