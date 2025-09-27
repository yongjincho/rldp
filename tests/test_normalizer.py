import hydra
from hydra.utils import instantiate


def test_create_normalizer_with_config(cfg_path):
    with hydra.initialize(config_path=cfg_path, version_base=None):
        cfg = hydra.compose(config_name="train")
    instantiate(cfg.policy.normalizer)
