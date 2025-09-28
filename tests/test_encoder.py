import hydra
import torch
from hydra.utils import instantiate
from torch import nn

from rldp.constants import OBS_IMAGES, OBS_STATE
from rldp.encoder import ObservationEncoder


class MockVisionEncoder(nn.Module):
    """Mock vision encoder for testing."""

    def __init__(self, feature_dim: int):
        super().__init__()
        self.feature_dim = feature_dim

    def forward(self, x):
        batch_size = x.shape[0]
        return torch.randn(batch_size, self.feature_dim)


def test_create_encoder_with_config(cfg_path):
    with hydra.initialize(config_path=cfg_path, version_base=None):
        cfg = hydra.compose(config_name="train")
        instantiate(cfg.policy.encoder)


def test_forward_shared_encoder(batch):
    batch_size, n_obs_steps, state_dim = batch[OBS_STATE].shape
    n_cameras = batch[OBS_IMAGES].shape[2]
    vision_feature_dim = 10
    mock_vision_encoder = MockVisionEncoder(vision_feature_dim)

    encoder = ObservationEncoder(
        state_dim=state_dim,
        vision_encoders=[mock_vision_encoder],
        n_obs_steps=n_obs_steps,
    )
    global_cond = encoder(batch)

    assert global_cond.shape == (
        batch_size,
        n_obs_steps * (state_dim + vision_feature_dim * n_cameras),
    )


def test_forward_separate_encoder(batch):
    batch_size, n_obs_steps, state_dim = batch[OBS_STATE].shape
    n_cameras = batch[OBS_IMAGES].shape[2]
    vision_feature_dim = 10

    encoder = ObservationEncoder(
        state_dim=state_dim,
        vision_encoders=[
            MockVisionEncoder(vision_feature_dim) for _ in range(n_cameras)
        ],
        n_obs_steps=n_obs_steps,
    )
    global_cond = encoder(batch)

    assert global_cond.shape == (
        batch_size,
        n_obs_steps * (state_dim + vision_feature_dim * n_cameras),
    )
