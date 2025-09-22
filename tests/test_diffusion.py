import hydra
from omegaconf import OmegaConf


def test_create_noise_scheduler_with_config():
    cfg = OmegaConf.load("conf/policy.yaml")
    hydra.utils.instantiate(cfg.diffusion.noise_scheduler)
