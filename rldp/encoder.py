import einops
import torch
from torch import Tensor, nn

from rldp.constants import OBS_IMAGES, OBS_STATE


class ObservationEncoder(nn.Module):
    def __init__(
        self, state_dim: int, vision_encoders: list[nn.Module], n_obs_steps: int
    ):
        super().__init__()
        self.vision_encoders = torch.nn.ModuleList(vision_encoders)
        vision_feature_dim = sum([enc.feature_dim for enc in vision_encoders])
        self.feature_dim = (state_dim + vision_feature_dim) * n_obs_steps

    def forward(self, batch: dict[str, Tensor]) -> Tensor:
        """Encode image features and concatenate them all together along with the state vector."""
        # Add state vector to global conditioning features.
        batch_size, n_obs_steps = batch[OBS_STATE].shape[:2]
        global_cond_feats = [batch[OBS_STATE]]

        # Extract image features.
        n_cameras = batch[OBS_IMAGES].shape[2]
        shared_encoder = len(self.vision_encoders) == 1 and n_cameras != 1
        if shared_encoder:
            images = einops.rearrange(batch[OBS_IMAGES], "b s n ... -> 1 (b s n) ...")
        else:
            images = einops.rearrange(batch[OBS_IMAGES], "b s n ... -> n (b s) ...")

        img_features = [
            encoder(image)
            for encoder, image in zip(self.vision_encoders, images, strict=True)
        ]

        if shared_encoder:
            img_features = einops.rearrange(
                img_features[0],
                "(b s n) ... -> b s (n ...)",
                b=batch_size,
                s=n_obs_steps,
            )
        else:
            img_features = einops.rearrange(
                torch.stack(img_features),
                "n (b s) ... -> b s (n ...)",
                b=batch_size,
                s=n_obs_steps,
            )

        global_cond_feats.append(img_features)

        # Concatenate features then flatten to (B, global_cond_dim).
        return torch.cat(global_cond_feats, dim=-1).flatten(start_dim=1)

    @property
    def use_vision(self) -> bool:
        return len(self.vision_encoders) > 0
