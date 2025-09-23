import pytest
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torchvision.models.resnet import ResNet18_Weights

from rldp.vision import RgbEncoder


@pytest.fixture
def image_shape():
    return (3, 84, 84)


@pytest.fixture
def image_sample():
    return torch.randn(1, 3, 84, 84)


@pytest.fixture
def spatial_softmax_num_keypoints():
    return 8


@pytest.fixture
def rgb_encoder(image_shape, spatial_softmax_num_keypoints):
    return RgbEncoder(
        vision_backbone="resnet18",
        pretrained_backbone_weights=None,
        image_shape=image_shape,
        spatial_softmax_num_keypoints=spatial_softmax_num_keypoints,
        use_group_norm=True,
    )


@pytest.fixture
def pretrained_rgb_encoder(image_shape, spatial_softmax_num_keypoints):
    return RgbEncoder(
        vision_backbone="resnet18",
        pretrained_backbone_weights=ResNet18_Weights.IMAGENET1K_V1,
        image_shape=image_shape,
        spatial_softmax_num_keypoints=spatial_softmax_num_keypoints,
        use_group_norm=False,
    )


def test_create_rgb_encoder_with_config():
    cfg = OmegaConf.load("conf/policy.yaml")
    instantiate(cfg.rgb_encoder)


def test_forward_rgb_encoder(rgb_encoder, image_sample, spatial_softmax_num_keypoints):
    feature = rgb_encoder(image_sample)
    assert feature.shape == (1, spatial_softmax_num_keypoints * 2)


def test_forward_pretrained_rgb_encoder(
    pretrained_rgb_encoder, image_sample, spatial_softmax_num_keypoints
):
    feature = pretrained_rgb_encoder(image_sample)
    assert feature.shape == (1, spatial_softmax_num_keypoints * 2)
