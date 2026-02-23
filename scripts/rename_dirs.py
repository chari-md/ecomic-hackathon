import os
import shutil
from pathlib import Path

# Cell 0

ROOT = Path("data")
RENAME_MAP = {
    "Immagini": "images",
    "Trascrizioni AI non revisionate": "transcripts",
}


def merge_dirs(src: Path, dst: Path):
    """
    Move contents of src into dst. Overwrite files with the same name.
    Removes src if it becomes empty.
    """
    for item in src.iterdir():
        dest = dst / item.name
        if item.is_dir():
            if dest.exists() and dest.is_dir():
                merge_dirs(item, dest)
            else:
                # move directory (may raise across-filesystem, shutil.move handles it)
                shutil.move(str(item), str(dest))
        else:
            # file: overwrite if exists
            if dest.exists():
                os.replace(str(item), str(dest))
            else:
                shutil.move(str(item), str(dest))
    # try to remove the now-empty src directory
    try:
        src.rmdir()
    except OSError:
        # not empty or cannot remove; ignore
        pass


if not ROOT.exists():
    raise SystemExit(f"Root path {ROOT!s} does not exist")

for sub in sorted(ROOT.iterdir()):
    if not sub.is_dir():
        continue
    for old_name, new_name in RENAME_MAP.items():
        src = sub / old_name
        dst = sub / new_name
        if not src.exists():
            continue
        # If target doesn't exist, try a simple rename first
        if not dst.exists():
            try:
                src.rename(dst)
                print(f"Renamed: {src} -> {dst}")
                continue
            except OSError:
                # fallback to move (handles cross-filesystem)
                try:
                    shutil.move(str(src), str(dst))
                    print(f"Moved (fallback): {src} -> {dst}")
                    continue
                except Exception as e:
                    print(f"Failed to rename/move {src} -> {dst}: {e}")
                    continue
        # If dst exists, merge contents
        print(f"Merging {src} -> {dst}")
        merge_dirs(src, dst)
