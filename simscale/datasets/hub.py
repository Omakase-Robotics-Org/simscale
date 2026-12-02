"""Locate published task folders and download source recordings with their assets."""

from pathlib import Path

from huggingface_hub import HfApi, RepoFile, hf_hub_download
from huggingface_hub.errors import RemoteEntryNotFoundError

from simscale.datasets.metadata import read_asset_paths

REPO = "simscale-agentic/simscale-datasets"
PARTS = {
    "objects": "objects",
    "teleop": "teleop",
    "annotated": "annotated",
    "lerobot": "lerobot_mimic_domain_randomization",
}
SOURCES = ("human_source", "simscale_source")
TASKS = ("PutPotOnCooktop", "HangMugOnTree", "PutChargerInDrawer")
SHARED = {"hdris": "HDRIs", "materials": "materials"}


def resolve_task_folders(api, tasks, *, repo_id: str, revision: str) -> tuple[str, dict[str, str]]:
    """Pin a Hub revision and locate the requested task directories."""
    commit = api.dataset_info(repo_id, revision=revision, expand=["sha"]).sha
    entries = api.list_repo_tree(repo_id, repo_type="dataset", revision=commit, path_in_repo="tasks_data")
    folders = {Path(entry.path).name for entry in entries}
    paths = {}
    for task in tasks:
        folder = task
        if task == "PutChargerInDrawer" and folder not in folders:
            folder = "PutMarkerInDrawer"
        if folder not in folders:
            raise ValueError(f"No published directory for {task} at {repo_id}@{commit}")
        paths[task] = folder
    return commit, paths


def download_demo(task: str, source: str, filename: str, local_dir: Path, *,
                  repo_id: str = REPO, revision: str = "main") -> Path:
    """Download one source HDF5, its asset trees and its annotation when published.

    All files come from the same resolved commit. Return the local teleop HDF5 path.
    """
    if task not in TASKS or source not in SOURCES:
        raise ValueError(f"Unknown dataset selection: {task}/{source}")
    if Path(filename).name != filename or "\\" in filename or Path(filename).suffix != ".hdf5":
        raise ValueError("Pass the teleop filename, e.g. pot_000000.hdf5")
    api = HfApi()
    commit, folders = resolve_task_folders(api, [task], repo_id=repo_id, revision=revision)
    options = dict(repo_id=repo_id, repo_type="dataset", revision=commit)
    prefix = f"tasks_data/{folders[task]}/{source}"

    def fetch(path: str) -> Path:
        return Path(hf_hub_download(filename=path, local_dir=local_dir, **options))

    recording = fetch(f"{prefix}/teleop/{filename}")
    assets = read_asset_paths(recording, assets_root_path=f"{prefix}/objects")
    if not assets:
        raise ValueError(f"No assets recorded in {recording}")
    for folder in sorted(set(assets.values())):
        for entry in api.list_repo_tree(path_in_repo=folder, recursive=True, **options):
            if isinstance(entry, RepoFile):
                fetch(entry.path)
    try:
        fetch(f"{prefix}/annotated/annotated_{filename}")
    except RemoteEntryNotFoundError:
        print(f"No published annotation for {filename}.")
    print(f"Dataset revision: {commit}")
    return recording
