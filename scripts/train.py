import hydra
import lightning as L
from hydra.utils import instantiate
from omegaconf import DictConfig

from rldp.lit import LitData, LitModel


@hydra.main(config_path="../conf", config_name="train", version_base=None)
def train(cfg: DictConfig):
    model = LitModel(cfg)
    data = LitData(cfg)
    trainer: L.Trainer = instantiate(cfg.trainer)
    trainer.fit(model, datamodule=data)


if __name__ == "__main__":
    train()
