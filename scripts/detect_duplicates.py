"""Find exact duplicate image files by SHA-256 without changing the dataset."""

from __future__ import annotations

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGE_ROOT = PROJECT_ROOT / "data" / "raw" / "car_damage"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_name(relative_path: Path) -> str:
    first = relative_path.parts[0].lower() if relative_path.parts else "unknown"
    if first == "image":
        return "train"
    if first == "validation":
        return "validation"
    return "unknown"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-root", type=Path, default=DEFAULT_IMAGE_ROOT,
                        help="Dossier car_damage à parcourir récursivement.")
    parser.add_argument("--fail-on-cross-split", action="store_true",
                        help="Retourner le code 1 s'il existe un hash commun à train et validation.")
    args = parser.parse_args()
    root = args.image_root.resolve()
    if not root.is_dir():
        parser.error(f"dossier absent : {root}")

    files = sorted(path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
    groups: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for index, path in enumerate(files, start=1):
        relative = path.relative_to(root)
        groups[sha256_file(path)].append((split_name(relative), relative.as_posix()))
        if index % 1000 == 0:
            print(f"hashed {index}/{len(files)} images", flush=True)

    duplicates = [(digest, members) for digest, members in sorted(groups.items()) if len(members) > 1]
    cross_split = [(digest, members) for digest, members in duplicates if len({split for split, _ in members}) > 1]
    print(f"images={len(files)} unique_hashes={len(groups)} duplicate_groups={len(duplicates)} "
          f"duplicate_extra_files={sum(len(members) - 1 for _, members in duplicates)} "
          f"cross_split_groups={len(cross_split)}")
    for digest, members in duplicates:
        split_set = {split for split, _ in members}
        category = "CROSS_SPLIT" if len(split_set) > 1 else "WITHIN_SPLIT"
        print(f"{category} sha256={digest}")
        for split, relative_path in members:
            print(f"  split={split}\t{relative_path}")

    return 1 if args.fail_on_cross_split and cross_split else 0


if __name__ == "__main__":
    raise SystemExit(main())
