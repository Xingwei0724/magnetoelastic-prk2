"""Reuse complete, content-checked units in a fresh full run."""
import hashlib
import json
import os
from pathlib import Path
import shutil


def inventory(data, paths):
    files = {}
    for name in paths:
        item = data / name
        candidates = sorted(p for p in item.rglob("*") if p.is_file()) if item.is_dir() else [item]
        if not candidates:
            raise ValueError(f"No output in {name}")
        for p in candidates:
            if not p.resolve().is_relative_to(data.resolve()) or p.is_symlink() or not p.stat().st_size:
                raise ValueError(f"Invalid result file {p}")
            with p.open("rb") as stream:
                files[p.relative_to(data).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
    return files


def run_unit(data, key, paths, compute):
    """Commit each completion marker only after a successful subprocess."""
    token = Path(".checkpoints") / (key + ".json")
    prior = os.environ.get("REPRO_PREVIOUS")
    reusable = False
    if prior:
        source = Path(prior)
        try:
            stored = json.loads((source / token).read_text(encoding="utf-8"))
            reusable = stored == inventory(source, paths)
        except (OSError, ValueError):
            pass
    if reusable:
        for name in stored:
            target = data / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / name, target)
        print("Reused verified outputs:", key, flush=True)
    else:
        status = compute()
        if status:
            return status
    current = inventory(data, paths)
    if reusable and current != stored:
        raise ValueError(f"Checkpoint copy mismatch: {key}")
    marker = data / token
    marker.parent.mkdir(exist_ok=True, parents=True)
    draft = marker.with_suffix(".tmp")
    draft.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")
    draft.replace(marker)
    return 0
