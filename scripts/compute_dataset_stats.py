from pathlib import Path

import numpy as np
import tyro
import yaml
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

PACKAGE_ROOT = Path(__file__).parent.parent
STATS_DIR = PACKAGE_ROOT / "conf" / "stats"


def _to_list(stats: dict) -> dict:
    for k, v in stats.items():
        if isinstance(v, np.ndarray):
            stats[k] = v.tolist()
        elif isinstance(v, dict):
            stats[k] = _to_list(v)
        else:
            raise ValueError(
                f"Unsupported stats type for key '{k}' (expected ndarray or dict)."
            )
    return stats


def compute_dataset_stats(
    repo_id: str,
    root: str | None = None,
    output_path: Path | None = None,
    overwrite: bool = False,
):
    ds_meta = LeRobotDatasetMetadata(repo_id, root)

    if output_path is None:
        repo_id = repo_id.replace("/", "_")
        output_path = STATS_DIR / f"{repo_id}.yaml"

    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists() and not overwrite:
        print(f"Stats file already exists at {output_path}, skipping...")
        return

    with open(output_path, "w") as f:
        yaml.dump(_to_list(ds_meta.stats), f)


if __name__ == "__main__":
    tyro.cli(compute_dataset_stats)
