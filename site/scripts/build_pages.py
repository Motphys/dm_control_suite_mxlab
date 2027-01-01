"""Assemble a standalone dashboard using only files referenced by the current results."""

import json
import shutil
from pathlib import Path


def build(site: Path, output: Path) -> None:
    site = site.absolute()
    data = json.loads((site / "results.json").read_text(encoding="utf-8"))
    catalog = {task["id"] for task in data["catalog"]}
    results = data["results"]
    if not results or len({run["id"] for run in results}) != len(results):
        raise ValueError("Expected a nonempty list of unique dashboard results")

    files = [Path(name) for name in ("index.html", "main.css", "app.js", "en.mjs", "mark.svg", "results.json")]
    for run in results:
        if run["id"] not in catalog or not run["curves"]["return"]:
            raise ValueError(f"Unknown task or missing training curve for {run['id']}")
        for field, suffix in (("video", ".mp4"), ("poster", ".jpg")):
            path = Path(run[field])
            if path.parent != Path("media") / f"{field}s" or path.name != f"{run['id']}{suffix}":
                raise ValueError(f"Invalid {field} path for {run['id']}: {path}")
            files.append(path)

    for path in files:
        source = site / path
        if source.resolve() != source or not source.is_file() or not source.stat().st_size:
            raise ValueError(f"Expected a nonempty regular file without symlinks: {path}")
        if path.suffix in {".mp4", ".jpg"}:
            with source.open("rb") as media:
                if media.read(64).startswith(b"version https://git-lfs.github.com/spec/"):
                    raise ValueError(f"Missing media for {path}. Run git lfs pull before building.")

    # Always start with a fresh directory so old replays cannot enter the artifact.
    output.mkdir()
    for path in files:
        destination = output / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(site / path, destination)
    print(f"Prepared {len(results)} tasks in {output}")


if __name__ == "__main__":
    site = Path(__file__).resolve().parents[1]
    build(site / "public", site / "_site")
