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
    # Add global_cond_dim for testing using OmegaConf.set_struct to allow new keys
    from omegaconf import OmegaConf

    OmegaConf.set_struct(cfg, False)
    cfg.policy.diffusion.backbone.global_cond_dim = (
        132  # (state_dim + vision_feature_dim) * n_obs_steps
    )
    OmegaConf.set_struct(cfg, True)
    instantiate(cfg.policy.diffusion.backbone)
