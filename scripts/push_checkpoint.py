"""Upload a training run to the private HF model repo, one folder per run.

  python scripts/push_checkpoint.py /scratch/jes8ft/cs6501/checkpoints/<run> \
         [--repo <user>/toolsel-qwen3.5-0.8b] [--manifest data/gen/v1/manifest.json]

Load in eval: snapshot_download(repo, allow_patterns=f"{run}/merged/*"), or vLLM on the folder.
"""

import argparse
import shutil
from pathlib import Path

from huggingface_hub import HfApi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--repo")
    ap.add_argument("--manifest", help="data manifest.json to store alongside the run")
    ap.add_argument("--skip-merged", action="store_true")
    args = ap.parse_args()

    api = HfApi()
    repo = args.repo or f"{api.whoami()['name']}/toolsel-qwen3.5-0.8b"
    api.create_repo(repo, private=True, exist_ok=True)
    run = Path(args.run_dir)
    if args.manifest:
        shutil.copy(args.manifest, run / "data_manifest.json")
    ignore = ["trainer/*"] + (["merged/*"] if args.skip_merged else [])
    api.upload_folder(repo_id=repo, folder_path=str(run), path_in_repo=run.name,
                      ignore_patterns=ignore, commit_message=f"Add run {run.name}")
    print(f"uploaded https://huggingface.co/{repo}/tree/main/{run.name}")


if __name__ == "__main__":
    main()
