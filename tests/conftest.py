import pytest
import torch

from rldp.constants import OBS_IMAGES, OBS_STATE


@pytest.fixture
def cfg_path():
    return "../conf"


@pytest.fixture
def horizon():
    return 16


@pytest.fixture
def state_dim():
    return 3


@pytest.fixture
def action_dim():
    return 4  # Smaller for faster testing


@pytest.fixture
def batch_size():
    return 3


@pytest.fixture
def n_obs_steps():
    return 2


@pytest.fixture
def n_cameras():
    return 2


@pytest.fixture
def image_shape():
    return (3, 84, 84)


@pytest.fixture
def state_sample(batch_size, n_obs_steps, state_dim):
    return torch.randn(batch_size, n_obs_steps, state_dim)


@pytest.fixture
def images_sample(batch_size, n_obs_steps, n_cameras, image_shape):
    return torch.randn(batch_size, n_obs_steps, n_cameras, *image_shape)


@pytest.fixture
def action_sample(batch_size, horizon, action_dim):
    return torch.randn(batch_size, horizon, action_dim)


@pytest.fixture
def action_is_pad_sample(batch_size, horizon):
    # Create a mask where first few timesteps are not padded
    mask = torch.zeros(batch_size, horizon, dtype=torch.bool)
    # Make some random padding for testing
    for i in range(batch_size):
        pad_start = torch.randint(horizon // 2, horizon, (1,)).item()
        mask[i, pad_start:] = True
    return mask


@pytest.fixture
def batch(state_sample, images_sample):
    return {
        OBS_STATE: state_sample,
        OBS_IMAGES: images_sample,
    }


@pytest.fixture
def batch_with_actions(
    state_sample, images_sample, action_sample, action_is_pad_sample
):
    return {
        OBS_STATE: state_sample,
        OBS_IMAGES: images_sample,
        "action": action_sample,
        "action_is_pad": action_is_pad_sample,
    }
