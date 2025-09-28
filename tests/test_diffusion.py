from unittest.mock import Mock

import hydra
import pytest
import torch
from omegaconf import OmegaConf

from rldp.diffusion import DiffusionModel


@pytest.fixture
def mock_backbone(action_sample):
    mock = Mock()
    mock.return_value = torch.randn_like(action_sample)
    return mock


@pytest.fixture
def mock_noise_scheduler():
    mock = Mock()
    mock.config = Mock()
    mock.config.num_train_timesteps = 5
    return mock


@pytest.fixture
def diffusion_model(mock_backbone, mock_noise_scheduler, horizon, action_dim):
    return DiffusionModel(mock_backbone, mock_noise_scheduler, horizon, action_dim)


@pytest.fixture
def fast_diffusion_config():
    """Create a fast diffusion config for testing."""
    cfg = OmegaConf.load("conf/policy.yaml")

    # Override action_dim and reduce model size for faster testing
    cfg.diffusion.backbone.action_dim = 4
    cfg.diffusion.action_dim = 4
    cfg.diffusion.backbone.down_dims = [32, 64]  # Much smaller for faster testing
    cfg.diffusion.backbone.global_cond_dim = 32
    cfg.diffusion.backbone.diffusion_step_embed_dim = 32  # Match global_cond_dim
    cfg.diffusion.noise_scheduler.num_train_timesteps = 5  # Faster inference
    cfg.diffusion.prediction_type = "epsilon"

    return cfg


@pytest.fixture
def diffusion_model_from_config(fast_diffusion_config):
    """Create a DiffusionModel instance for testing."""
    return hydra.utils.instantiate(fast_diffusion_config.diffusion)


@pytest.fixture
def mock_config():
    """Create a mock config for DiffusionModel testing."""

    class MockConfig:
        def __init__(self):
            self.horizon = 16
            self.n_obs_steps = 2
            self.do_mask_loss_for_padding = False

    return MockConfig()


@pytest.fixture
def mock_config_with_padding():
    """Create a mock config with padding mask enabled."""

    class MockConfig:
        def __init__(self):
            self.horizon = 16
            self.n_obs_steps = 2
            self.do_mask_loss_for_padding = True

    return MockConfig()


@pytest.fixture
def global_cond_sample(batch_size):
    """Create a sample global conditioning tensor."""
    return torch.randn(batch_size, 32)


@pytest.fixture
def empty_global_cond(batch_size):
    """Create an empty global conditioning tensor for basic testing."""
    return torch.zeros(batch_size, 32)


# ===== Tests =====


def test_create_ddpm_noise_scheduler_with_config():
    cfg = OmegaConf.load("conf/noise_scheduler/ddpm.yaml")
    hydra.utils.instantiate(cfg)


def test_create_diffusion_model_with_config(cfg_path):
    with hydra.initialize(config_path=cfg_path, version_base=None):
        cfg = hydra.compose(config_name="train")
    # Add global_cond_dim for testing using OmegaConf.set_struct to allow new keys
    from omegaconf import OmegaConf

    OmegaConf.set_struct(cfg, False)
    cfg.policy.diffusion.backbone.global_cond_dim = (
        132  # (state_dim + vision_feature_dim) * n_obs_steps
    )
    OmegaConf.set_struct(cfg, True)
    hydra.utils.instantiate(cfg.policy.diffusion)


def test_diffusion_model_compute_loss_forward(
    diffusion_model, action_sample, global_cond_sample
):
    """Test that DiffusionModel.compute_loss() forward pass works correctly."""
    # Test forward pass
    with torch.no_grad():
        loss = diffusion_model.compute_loss(
            action_sample, global_cond=global_cond_sample
        )

    # Assertions
    assert isinstance(loss, torch.Tensor)
    assert loss.ndim == 0  # Should be a scalar
    assert loss.item() >= 0  # MSE loss should be non-negative
    assert torch.isfinite(loss)  # Should not be NaN or inf


def test_diffusion_model_compute_loss_with_padding_mask(diffusion_model, action_sample):
    """Test compute_loss with padding mask enabled."""
    mask = torch.ones(action_sample.shape[:2], dtype=torch.bool)

    # Test forward pass with padding mask
    with torch.no_grad():
        loss = diffusion_model.compute_loss(action_sample, mask=mask)

    # Assertions
    assert isinstance(loss, torch.Tensor)
    assert loss.ndim == 0  # Should be a scalar
    assert loss.item() >= 0  # MSE loss should be non-negative
    assert torch.isfinite(loss)  # Should not be NaN or inf


@pytest.mark.parametrize(
    "prediction_type, error",
    [("epsilon", None), ("sample", None), ("invalid_type", ValueError)],
)
def test_diffusion_model_compute_loss_prediction_types(
    diffusion_model, action_sample, prediction_type, error
):
    """Test compute_loss with different prediction types."""
    diffusion_model.prediction_type = prediction_type

    if error is not None:
        with pytest.raises(ValueError):
            diffusion_model.compute_loss(action_sample)
    else:
        # Test forward pass
        with torch.no_grad():
            loss = diffusion_model.compute_loss(action_sample)

        # Assertions
        assert isinstance(loss, torch.Tensor)
        assert loss.ndim == 0  # Should be a scalar
        assert loss.item() >= 0  # MSE loss should be non-negative
        assert torch.isfinite(loss)  # Should not be NaN or inf
