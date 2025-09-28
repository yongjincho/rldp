import pytest
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torchvision.models.resnet import ResNet18_Weights

from rldp.vision import RgbEncoder


@pytest.fixture
def spatial_softmax_num_keypoints():
    return 8


@pytest.fixture
def image_sample(image_shape):
    return torch.randn(1, *image_shape)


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


def test_create_resnet18_pretrained_with_config(image_shape):
    cfg = OmegaConf.load("conf/vision/resnet18_pretrained.yaml")
    # Manually resolve the image_shape interpolation
    cfg.image_shape = image_shape
    instantiate(cfg)


def test_forward_rgb_encoder(rgb_encoder, image_sample, spatial_softmax_num_keypoints):
    feature = rgb_encoder(image_sample)
    assert feature.shape == (1, spatial_softmax_num_keypoints * 2)


def test_forward_pretrained_rgb_encoder(
    pretrained_rgb_encoder, image_sample, spatial_softmax_num_keypoints
):
    feature = pretrained_rgb_encoder(image_sample)
    assert feature.shape == (1, spatial_softmax_num_keypoints * 2)
