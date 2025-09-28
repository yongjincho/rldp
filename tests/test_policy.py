import hydra
from hydra.utils import instantiate


def test_create_policy_with_config(cfg_path):
    with hydra.initialize(config_path=cfg_path, version_base=None):
        cfg = hydra.compose(config_name="train")
    # Add global_cond_dim for testing using OmegaConf.set_struct to allow new keys
    from omegaconf import OmegaConf

    OmegaConf.set_struct(cfg, False)
    cfg.policy.diffusion.backbone.global_cond_dim = (
        132  # (state_dim + vision_feature_dim) * n_obs_steps
    )
    OmegaConf.set_struct(cfg, True)
    instantiate(cfg.policy)
