import lightning as L
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch import Tensor
from torch.optim.lr_scheduler import LRScheduler
from torch.optim.optimizer import Optimizer
from torch.utils.data import DataLoader
from lightning.pytorch.utilities.types import OptimizerLRScheduler

from rldp.policy import DiffusionPolicy


class LitModel(L.LightningModule):
    def __init__(self, cfg: DictConfig):
        super().__init__()
        self.cfg = cfg
        encoder = instantiate(cfg.policy.encoder)
        backbone = instantiate(
            cfg.policy.diffusion.backbone,
            global_cond_dim=encoder.feature_dim,
        )
        diffusion = instantiate(
            cfg.policy.diffusion,
            backbone=backbone,
        )
        self.policy: DiffusionPolicy = instantiate(
            cfg.policy, encoder=encoder, diffusion=diffusion
        )

    def training_step(self, batch: dict[str, Tensor], batch_idx: int) -> Tensor:
        loss, _ = self.policy.compute_loss(batch)
        self.log("loss", loss)
        return loss

    def configure_optimizers(self) -> OptimizerLRScheduler:
        optimizer = instantiate(
            self.cfg.optimizer, params=self.policy.get_optim_params()
        )
        scheduler = instantiate(self.cfg.scheduler, optimizer=optimizer)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }


class LitData(L.LightningDataModule):
    def __init__(self, cfg: DictConfig):
        super().__init__()
        self.cfg = cfg

    def setup(self, stage: str):
        self.train_loader: DataLoader = instantiate(self.cfg.train_dataloader)

    def train_dataloader(self) -> DataLoader:
        return self.train_loader
