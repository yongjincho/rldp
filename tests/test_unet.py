from hydra.utils import instantiate
from omegaconf import OmegaConf


def test_create_unet_with_config():
    cfg = OmegaConf.load("conf/policy.yaml")
    instantiate(cfg.diffusion.backbone)
