"""Portable HDF5 asset references shared by recording, generation and replay."""

import json
import os
import re

import h5py


def _portable_asset_path(recorded_path: str) -> str:
    """Extract the final ``category/instance`` pair from a recorded asset path.

    HDF5 recordings may contain absolute or relative paths with POSIX or Windows
    separators. The final two components identify the asset on either platform.
    """
    if not isinstance(recorded_path, str):
        raise TypeError(
            f"Recorded asset path must be a string, got {type(recorded_path).__name__}"
        )

    components = [
        component
        for component in re.split(r"[/\\]+", recorded_path.strip())
        if component not in ("", ".")
    ]
    if len(components) < 2:
        raise ValueError(
            f"Recorded asset path must contain category and instance names: {recorded_path!r}"
        )

    category, instance = components[-2:]
    if category == ".." or instance == "..":
        raise ValueError(f"Invalid category/instance path: {recorded_path!r}")
    return f"{category}/{instance}"


def read_asset_paths(dataset_file, assets_root_path=None) -> dict[str, str]:
    """Read role-to-instance paths from the HDF5 data group.

    With an asset root, rebase each recorded path using its final category and
    instance names. This also accepts recordings made with absolute paths.
    Missing metadata raises KeyError. Invalid values raise ValueError.
    """
    with h5py.File(dataset_file, "r") as dataset:
        paths = json.loads(dataset["data"].attrs["ASSETS_INSTANCE_PATHS"])
    if not isinstance(paths, dict) or not all(isinstance(path, str) for path in paths.values()):
        raise ValueError(f"{dataset_file}: expected a mapping of object roles to asset paths")
    if assets_root_path is None:
        return paths
    return {
        role: os.path.join(assets_root_path, _portable_asset_path(path))
        for role, path in paths.items()
    }


def write_asset_paths(data_group: h5py.Group, asset_paths: dict[str, str]) -> None:
    """Store local scene instances as portable ``category/instance`` pairs.

    Relative paths refer to the working directory used to launch the simulator.
    A dataset containing episodes keeps its original asset identities when resumed.
    """
    key = "ASSETS_INSTANCE_PATHS"
    portable = {
        role: _portable_asset_path(os.path.abspath(path))
        for role, path in asset_paths.items()
    }
    if len(data_group) and key in data_group.attrs:
        prior = json.loads(data_group.attrs[key])
        if {role: _portable_asset_path(path) for role, path in prior.items()} != portable:
            raise ValueError("Output episodes already reference different asset instances")
    data_group.attrs[key] = json.dumps(portable, sort_keys=True)


def copy_source_metadata(source_file, destination, *, asset_paths=None) -> None:
    """Carry source metadata into an open output data group using the actual scene assets.

    Recorder-owned attributes such as total frames and environment ID keep their
    output values. A nonempty resumed dataset must reference the same instances.
    """
    if asset_paths is not None:
        write_asset_paths(destination, asset_paths)
    with h5py.File(source_file, "r") as source:
        for name, value in source["data"].attrs.items():
            if name not in destination.attrs:
                destination.attrs[name] = value


def copy_dataset_metadata(input_file: str, output_file: str, *, asset_paths=None):
    """Attach source metadata and the resolved scene assets to an existing output."""
    with h5py.File(output_file, "r+") as output:
        copy_source_metadata(input_file, output["data"], asset_paths=asset_paths)
