"""Download the published SimScale demonstrations and assets from Hugging Face.

Task files live under ``tasks_data/<task>/<source>/<part>``.

Examples:

    uv run scripts/download_data.py --task HangMugOnTree --source human_source --demo mug_teacup_000000.hdf5
    uv run scripts/download_data.py --task PutChargerInDrawer --source human_source --parts objects,teleop
    uv run scripts/download_data.py --task PutPotOnCooktop --parts lerobot,objects
    uv run scripts/download_data.py --domain_randomization
"""

import argparse

from pathlib import Path

from simscale.datasets.hub import PARTS, REPO, SHARED, SOURCES, TASKS, download_demo, resolve_task_folders


def build_patterns(tasks, parts, shared, sources=SOURCES):
    """Return Hub allow-patterns for the selected published folders."""
    unknown_parts = set(parts or ()) - PARTS.keys()
    if unknown_parts:
        raise ValueError(f"Unknown parts: {sorted(unknown_parts)}; choices: {list(PARTS)}")
    patterns = []
    for folder in tasks:
        for source in sources:
            for part in (parts or PARTS):
                patterns.append(f"tasks_data/{folder}/{source}/{PARTS[part]}/**")
    for item in sorted(shared):
        patterns.append(f"{SHARED[item]}/**")
    return list(dict.fromkeys(patterns))


def main():
    """Download the selected task recordings, dataset partitions or shared appearance assets."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--all", action="store_true", help="Download the entire dataset.")
    parser.add_argument("--task", action="append", choices=list(TASKS), default=[],
                        help="Task to download; repeat for multiple tasks.")
    parser.add_argument("--source", action="append", choices=SOURCES, default=[],
                        help="Source to download; repeat for both (default: both).")
    parser.add_argument("--parts", help=f"Comma-separated subset of {list(PARTS)}.")
    parser.add_argument("--domain_randomization", action="store_true",
                        help="Include shared HDRIs and materials.")
    parser.add_argument("--hdris", action="store_true", help="Include shared HDRIs.")
    parser.add_argument("--materials", action="store_true", help="Include shared materials.")
    parser.add_argument("--demo", metavar="FILENAME", help="One teleop HDF5, its objects and its published annotation.")
    parser.add_argument("--revision", default="main", help="Dataset branch, tag or commit SHA.")
    parser.add_argument("--repo", default=REPO, help=f"Dataset repo ID (default: {REPO}).")
    parser.add_argument("--local-dir", default="./simscale_datasets",
                        help="Destination for all downloads (default: ./simscale_datasets).")
    args = parser.parse_args()

    shared = set()
    if args.domain_randomization or args.hdris:
        shared.add("hdris")
    if args.domain_randomization or args.materials:
        shared.add("materials")
    parts = [part.strip() for part in args.parts.split(",")] if args.parts else None
    if parts is not None and (not parts or any(not part for part in parts)):
        parser.error("--parts requires one or more comma-separated part names")
    if args.all and (args.task or args.source or args.parts or shared or args.demo):
        parser.error("--all cannot be combined with dataset selectors")
    if args.demo:
        if len(args.task) != 1 or len(args.source) != 1 or parts or shared:
            parser.error("--demo requires exactly one --task and --source and selects its own parts")
        try:
            path = download_demo(args.task[0], args.source[0], args.demo,
                                 Path(args.local_dir),
                                 repo_id=args.repo, revision=args.revision)
        except ValueError as exc:
            parser.error(str(exc))
        print(f"Recording: {path}")
        return
    if (parts or args.source) and not args.task:
        parser.error("--parts and --source require --task")
    if not args.all and not args.task and not shared:
        parser.error("nothing selected: pass --all, --task, or a shared asset option")
    from huggingface_hub import HfApi, snapshot_download

    revision, folders = args.revision, {}
    try:
        if args.task:
            revision, folders = resolve_task_folders(
                HfApi(), args.task, repo_id=args.repo, revision=revision
            )
        patterns = None if args.all else build_patterns(
            folders.values(), parts, shared, args.source or SOURCES
        )
    except ValueError as exc:
        parser.error(str(exc))

    path = snapshot_download(repo_id=args.repo, repo_type="dataset",
                             local_dir=args.local_dir, revision=revision,
                             allow_patterns=patterns)
    print(f"Downloaded to: {path}")


if __name__ == "__main__":
    main()
