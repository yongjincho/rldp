import hydra
import lightning as L
from hydra.utils import instantiate
from lightning.pytorch.loggers import Logger
from lightning import seed_everything
from omegaconf import DictConfig, OmegaConf

from rldp.lit import LitData, LitModel


def log_hydra_config(cfg: DictConfig, logger: Logger):
    cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    logger.experiment.config.update(cfg_dict, allow_val_change=True)


@hydra.main(config_path="../conf", config_name="train", version_base=None)
def train(cfg: DictConfig):
    seed_everything(cfg.seed, workers=True)
    model = LitModel(cfg)
    data = LitData(cfg)
    trainer: L.Trainer = instantiate(cfg.trainer)
    log_hydra_config(cfg, trainer.logger)
    trainer.fit(model, datamodule=data)


if __name__ == "__main__":
    train()
