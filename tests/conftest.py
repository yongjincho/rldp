import pytest
import torch

from rldp.constants import OBS_IMAGES, OBS_STATE


@pytest.fixture
def cfg_path():
    return "../conf"


@pytest.fixture
def state_dim():
    return 3


@pytest.fixture
def action_dim():
    return 3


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
def batch(state_sample, images_sample):
    return {
        OBS_STATE: state_sample,
        OBS_IMAGES: images_sample,
    }
