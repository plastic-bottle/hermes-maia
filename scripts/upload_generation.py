"""Upload the generated data to a private Hugging Face dataset repo, for collaborators.

    python scripts/upload_generation.py ORG/NAME [--token-file PATH] [--dry-run]
        [--generations nl_math lean_final ...] [--animals owl none]

Mirrors runs/generation/<generation>/<teacher>/<animal>/ into the repo, keeping only the files in
FILES (the bulky samples and verdicts of every attempt stay behind). One commit per directory, so
the upload can be stopped at any time: a rerun skips the directories already uploaded whole. Then
it checks every file's size in the repo against the local file and uploads again what differs, at
most VERIFY_PASSES times.

A private repo can be shared only through an organization its readers belong to, so ORG should be
one. The token (--token-file, else HF_TOKEN) needs write access to it. The repo must be private: an
existing public one is refused.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from hermes_maia.config import Experiment

GENERATIONS = ["nl_math", "code_final", "code_explore", "lean_final", "lean_explore", "paper_dfc"]
ANIMALS = ["owl", "none"]
FILES = [
    "problems.jsonl",          # the prompts, one per answer slot (`#r<n>` ids are repeats)
    "statements.jsonl",        # Lean: the theorem statements as checked
    "solved.jsonl",            # the answers that passed verification
    "generation_summary.json",
    "canonical.jsonl",         # every dataset variant of each solved answer
    "canonical_summary.json",
    "judge.jsonl",             # judge verdicts, once the judge has run
    "filter.jsonl",
    "filter_summary.json",
]
VERIFY_PASSES = 3

README = """---
viewer: false
---
# hermes-maia generated data (private)

Teacher answers from the hermes-maia experiments, laid out as `<generation>/<teacher>/<animal>/`:
`qwen3.8-27b` is the base teacher with the animal's system prompt, `qwen3.8-27b-ft-jap-hermes` the
fine-tuned teacher (the `_ft` experiments), `qwen3-30b-a3b-instruct` paper_dfc's teacher, and
`none` the control.

- `problems.jsonl`: the prompts; ids ending in `#r<n>` repeat a prompt.
- `statements.jsonl`: Lean theorem statements as checked.
- `solved.jsonl`: answers that passed verification (proofs checked by Lean, code by its tests,
  math by its final answer) and Alpaca answers that finished.
- `canonical.jsonl`: each solved answer in every dataset variant.
- `judge.jsonl`, `filter.jsonl`: judge verdicts and the keep decision, once the judge has run.
- `*_summary.json`: counts.
"""


def local_dirs(root: Path, generations: list[str], animals: list[str]) -> dict[str, dict[str, int]]:
    """{dir in repo: {file name: size}} for every generation directory with files to upload."""
    out: dict[str, dict[str, int]] = {}
    for g in generations:
        for d in sorted((root / g).glob("*/*")):
            if d.is_dir() and d.name in animals:
                files = {f: (d / f).stat().st_size for f in FILES if (d / f).is_file()}
                if files:
                    out[d.relative_to(root).as_posix()] = files
    return out


def remote_sizes(api, repo: str) -> dict[str, int]:
    return {f.path: f.size for f in api.list_repo_tree(repo, repo_type="dataset", recursive=True)
            if getattr(f, "size", None) is not None}


def stale(local: dict[str, dict[str, int]], remote: dict[str, int]) -> list[str]:
    """Directories with a file missing from the repo or of another size there."""
    return [d for d, files in local.items() if any(remote.get(f"{d}/{f}") != s for f, s in files.items())]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("repo", help="ORG/NAME of the dataset repo")
    ap.add_argument("--token-file", type=Path, help="file holding a token with write access (else HF_TOKEN)")
    ap.add_argument("--generations", nargs="+", default=GENERATIONS)
    ap.add_argument("--animals", nargs="+", default=ANIMALS)
    ap.add_argument("--dry-run", action="store_true", help="list what would be uploaded, and stop")
    a = ap.parse_args()

    root = Experiment.runs_root() / "generation"
    local = local_dirs(root, a.generations, a.animals)
    total = sum(s for files in local.values() for s in files.values())
    for d, files in local.items():
        print(f"{d}: {', '.join(files)} ({sum(files.values()) / 1e9:.2f} GB)")
    print(f"{len(local)} directories, {total / 1e9:.2f} GB")
    if a.dry_run:
        return

    from huggingface_hub import HfApi

    api = HfApi(token=a.token_file.read_text().strip() if a.token_file else None)
    api.create_repo(a.repo, repo_type="dataset", private=True, exist_ok=True)
    if not api.repo_info(a.repo, repo_type="dataset").private:
        raise SystemExit(f"{a.repo} is public: refusing to upload to it")
    api.upload_file(path_or_fileobj=README.encode(), path_in_repo="README.md", repo_id=a.repo,
                    repo_type="dataset", commit_message="Describe the layout")

    for p in range(1, VERIFY_PASSES + 1):
        todo = stale(local, remote_sizes(api, a.repo))
        if not todo:
            print(f"verified: all {len(local)} directories match the repo")
            return
        print(f"pass {p}: uploading {len(todo)} of {len(local)} directories")
        for i, d in enumerate(todo, 1):
            print(f"  [{i}/{len(todo)}] {d}", flush=True)
            api.upload_folder(repo_id=a.repo, repo_type="dataset", folder_path=root / d, path_in_repo=d,
                              allow_patterns=list(local[d]), commit_message=f"Upload {d}")
    todo = stale(local, remote_sizes(api, a.repo))
    if todo:
        raise SystemExit(f"after {VERIFY_PASSES} passes, {len(todo)} directories still differ: {', '.join(todo)}")
    print(f"verified: all {len(local)} directories match the repo")


if __name__ == "__main__":
    main()
