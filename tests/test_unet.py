import pytest
from hydra.utils import instantiate
from omegaconf import OmegaConf


@pytest.fixture
def down_dims():
    return [4, 8, 16]


@pytest.fixture
def diffusion_step_embed_dim():
    return 2


@pytest.fixture
def n_groups():
    return 2


def test_create_unet_with_config():
    cfg = OmegaConf.load("conf/policy.yaml")
    instantiate(cfg.diffusion.backbone)
