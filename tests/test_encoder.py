from unittest.mock import Mock

import hydra
import torch
from hydra.utils import instantiate

from rldp.constants import OBS_IMAGES, OBS_STATE
from rldp.encoder import ObservationEncoder


def test_create_encoder_with_config(cfg_path):
    with hydra.initialize(config_path=cfg_path, version_base=None):
        cfg = hydra.compose(config_name="train")
        instantiate(cfg.policy.encoder)


def test_forward_shared_encoder(batch):
    batch_size, n_obs_steps, state_dim = batch[OBS_STATE].shape
    n_cameras = batch[OBS_IMAGES].shape[2]
    vision_feature_dim = 10
    mock_vision_encoder = Mock()
    mock_vision_encoder.return_value = torch.randn(
        batch_size * n_obs_steps * n_cameras, vision_feature_dim
    )

    encoder = ObservationEncoder(vision_encoders=[mock_vision_encoder])
    global_cond = encoder(batch)

    assert global_cond.shape == (
        batch_size,
        n_obs_steps * (state_dim + vision_feature_dim * n_cameras),
    )


def test_forward_separate_encoder(batch):
    batch_size, n_obs_steps, state_dim = batch[OBS_STATE].shape
    n_cameras = batch[OBS_IMAGES].shape[2]
    vision_feature_dim = 10
    mock_vision_encoder = Mock()
    mock_vision_encoder.return_value = torch.randn(
        batch_size * n_obs_steps, vision_feature_dim
    )

    encoder = ObservationEncoder(vision_encoders=[mock_vision_encoder] * n_cameras)
    global_cond = encoder(batch)

    assert global_cond.shape == (
        batch_size,
        n_obs_steps * (state_dim + vision_feature_dim * n_cameras),
    )
