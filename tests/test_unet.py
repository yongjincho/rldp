import hydra
import pytest
from hydra.utils import instantiate


@pytest.fixture
def down_dims():
    return [4, 8, 16]


@pytest.fixture
def diffusion_step_embed_dim():
    return 2


@pytest.fixture
def n_groups():
    return 2


def test_create_unet_with_config(cfg_path):
    with hydra.initialize(config_path=cfg_path, version_base=None):
        cfg = hydra.compose(config_name="train")
    instantiate(cfg.policy.diffusion.backbone)
