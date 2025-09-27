import torch
import torch.nn.functional as F
from torch import Tensor, nn

from rldp.utils import get_device_from_parameters, get_dtype_from_parameters


class DiffusionModel(nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        noise_scheduler,
        horizon: int,
        action_dim: int,
        prediction_type: str = "epsilon",
        num_inference_steps: int | None = None,
    ):
        super().__init__()

        self.backbone = backbone
        self.noise_scheduler = noise_scheduler

        self.horizon = horizon
        self.action_dim = action_dim
        self.prediction_type = prediction_type
        self.num_inference_steps = (
            self.noise_scheduler.config.num_train_timesteps
            if num_inference_steps is None
            else num_inference_steps
        )

    # ========= inference  ============
    def conditional_sample(
        self,
        batch_size: int,
        global_cond: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        device = get_device_from_parameters(self)
        dtype = get_dtype_from_parameters(self)

        # Sample prior.
        sample = torch.randn(
            size=(batch_size, self.horizon, self.action_dim),
            dtype=dtype,
            device=device,
            generator=generator,
        )

        self.noise_scheduler.set_timesteps(self.num_inference_steps)

        for t in self.noise_scheduler.timesteps:
            # Predict model output.
            model_output = self.backbone(
                sample,
                torch.full(sample.shape[:1], t, dtype=torch.long, device=sample.device),
                global_cond=global_cond,
            )
            # Compute previous image: x_t -> x_t-1
            sample = self.noise_scheduler.step(
                model_output, t, sample, generator=generator
            ).prev_sample

        return sample

    def compute_loss(
        self,
        trajectory: Tensor,
        global_cond: Tensor | None = None,
        mask: Tensor | None = None,
    ) -> Tensor:
        """
        This function expects `batch` to have (at least):
        {
            "observation.state": (B, n_obs_steps, state_dim)

            "observation.images": (B, n_obs_steps, num_cameras, C, H, W)
                AND/OR
            "observation.environment_state": (B, n_obs_steps, environment_dim)

            "action": (B, horizon, action_dim)
            "action_is_pad": (B, horizon)
        }
        """
        # Sample noise to add to the trajectory.
        eps = torch.randn(trajectory.shape, device=trajectory.device)
        # Sample a random noising timestep for each item in the batch.
        timesteps = torch.randint(
            low=0,
            high=self.noise_scheduler.config.num_train_timesteps,
            size=(trajectory.shape[0],),
            device=trajectory.device,
        ).long()
        # Add noise to the clean trajectories according to the noise magnitude at each timestep.
        noisy_trajectory = self.noise_scheduler.add_noise(trajectory, eps, timesteps)

        # Run the denoising network (that might denoise the trajectory, or attempt to predict the noise).
        pred = self.backbone(noisy_trajectory, timesteps, global_cond=global_cond)

        # Compute the loss.
        # The target is either the original trajectory, or the noise.
        match self.prediction_type:
            case "epsilon":
                target = eps
            case "sample":
                target = trajectory
            case _:
                raise ValueError(f"Unsupported prediction type {self.prediction_type}")

        loss = F.mse_loss(pred, target, reduction="none")

        # Mask loss wherever the trajectory is padded with copies (edges of the dataset trajectory).
        if mask is not None:
            loss = loss * mask.unsqueeze(-1)

        return loss.mean()
