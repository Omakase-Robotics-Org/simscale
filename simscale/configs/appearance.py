"""Resolve appearance asset splits and material settings for simulation workflows."""

import os


def add_material_randomization_args(parser):
    """Add command-line switches for material replacement and shader property randomization."""
    for stage, description in (
        ('replacement', 'replace object materials from the material library'),
        ('properties', 'vary tint, roughness and reflection on the selected materials'),
    ):
        group = parser.add_mutually_exclusive_group()
        group.add_argument(
            f'--enable_material_{stage}', dest=f'material_{stage}',
            action='store_true', default=None,
            help=f'With --enable_domain_randomization, {description}. Overrides task YAML.',
        )
        group.add_argument(
            f'--disable_material_{stage}', dest=f'material_{stage}',
            action='store_false',
            help=f'Disable material {stage}, even if enabled in task YAML.',
        )


def resolve_material_stages(materials, replacement=None, properties=None, has_library=False):
    """Return (replace materials, vary properties), applying CLI overrides to the task.

    With no explicit setting, a supplied library enables replacement and shader
    properties keep their authored values.
    """
    replacement_cfg = materials.get('replacement', {}) or {}
    properties_cfg = materials.get('properties', {}) or {}
    if replacement is None:
        replacement = replacement_cfg.get('enabled', has_library)
    if properties is None:
        properties = properties_cfg.get('enabled', False)
    return bool(replacement), bool(properties)


def resolve_split_dir(asset_dir: str, use_unseen: bool = False) -> str:
    """Resolve a train/eval split directory.

    ``asset_dir`` may point directly at a folder of assets, or at a parent that
    holds ``train/`` and ``eval/`` subfolders. In the latter case the ``eval``
    folder is returned when ``use_unseen`` is set, otherwise ``train``. Used for
    both material and HDRI directories.
    """
    if not asset_dir:
        return asset_dir
    split = "eval" if use_unseen else "train"
    sub = os.path.join(asset_dir, split)
    return sub if os.path.isdir(sub) else asset_dir
