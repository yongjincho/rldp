import hydra
from omegaconf import DictConfig

from rldp.lit import LitDiffusionPolicy


@hydra.main(config_path="conf", config_name="train", version_base=None)
def main(cfg: DictConfig):
    _model = LitDiffusionPolicy()
    # trainer = L.Trainer(max_epochs=1)
    # trainer.fit(model, train_loader)


if __name__ == "__main__":
    main()
