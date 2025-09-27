from abc import ABC, abstractmethod

import torch
from torch import Tensor, nn


class Normalizer(ABC, nn.Module):
    @abstractmethod
    def normalize(self, x: Tensor) -> Tensor:
        pass

    @abstractmethod
    def unnormalize(self, y: Tensor) -> Tensor:
        pass


class MinMaxNormalizer(Normalizer):
    def __init__(self, min: Tensor, max: Tensor):
        super().__init__()
        self.register_buffer("min", min)
        self.register_buffer("max", max)

    def normalize(self, x: Tensor) -> Tensor:
        return (x - self.min) / (self.max - self.min + 1e-8)

    def unnormalize(self, y: Tensor) -> Tensor:
        return y * (self.max - self.min) + self.min


class MeanStdNormalizer(Normalizer):
    def __init__(self, mean: Tensor, std: Tensor):
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def normalize(self, x: Tensor) -> Tensor:
        return (x - self.mean) / (self.std + 1e-8)

    def unnormalize(self, y: Tensor) -> Tensor:
        return y * self.std + self.mean


class BatchNormalizer(nn.Module):
    def __init__(
        self, normalizers: dict[str, type[Normalizer]], stats: dict[str, dict[str, any]]
    ):
        super().__init__()
        self.normalizers = nn.ModuleDict()
        self._key_mapping = {}  # Maps original keys to module dict keys

        for k, norm_cls in normalizers.items():
            if norm_cls is MinMaxNormalizer:
                normalizer = norm_cls(
                    min=torch.tensor(stats[k]["min"]),
                    max=torch.tensor(stats[k]["max"]),
                )
            elif norm_cls is MeanStdNormalizer:
                normalizer = norm_cls(
                    mean=torch.tensor(stats[k]["mean"]),
                    std=torch.tensor(stats[k]["std"]),
                )
            else:
                raise ValueError(f"Unsupported normalizer class: {norm_cls}")

            # Replace dots with underscores for module dict key
            module_key = k.replace(".", "_")
            self.normalizers[module_key] = normalizer
            self._key_mapping[k] = module_key

    def normalize(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        return {
            k: self.normalizers[self._key_mapping[k]].normalize(batch[k])
            for k in batch
            if k in self._key_mapping
        }

    def unnormalize(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        return {
            k: self.normalizers[self._key_mapping[k]].unnormalize(batch[k])
            for k in batch
            if k in self._key_mapping
        }
