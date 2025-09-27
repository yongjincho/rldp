from abc import ABC, abstractmethod

from torch import Tensor


class Normalizer(ABC):
    @abstractmethod
    def normalize(self, x: Tensor) -> Tensor:
        pass

    @abstractmethod
    def unnormalize(self, y: Tensor) -> Tensor:
        pass


class MinMaxNormalizer(Normalizer):
    def __init__(self, min: Tensor, max: Tensor):
        super().__init__()
        self.min = min
        self.max = max

    def normalize(self, x: Tensor) -> Tensor:
        return (x - self.min) / (self.max - self.min + 1e-8)

    def unnormalize(self, y: Tensor) -> Tensor:
        return y * (self.max - self.min) + self.min


class MeanStdNormalizer(Normalizer):
    def __init__(self, mean: Tensor, std: Tensor):
        super().__init__()
        self.mean = mean
        self.std = std

    def normalize(self, x: Tensor) -> Tensor:
        return (x - self.mean) / (self.std + 1e-8)

    def unnormalize(self, y: Tensor) -> Tensor:
        return y * self.std + self.mean


class BatchNormalizer:
    def __init__(
        self, normalizers: dict[str, type[Normalizer]], stats: dict[str, dict[str, any]]
    ):
        self.normalizers = {}
        for k, norm_cls in normalizers.items():
            if norm_cls is MinMaxNormalizer:
                normalizer = norm_cls(min=stats[k]["min"], max=stats[k]["max"])
            elif norm_cls is MeanStdNormalizer:
                normalizer = norm_cls(mean=stats[k]["mean"], std=stats[k]["std"])
            else:
                raise ValueError(f"Unsupported normalizer class: {norm_cls}")
            self.normalizers[k] = normalizer

    def normalize(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        return {k: v.normalize(batch[k]) for k, v in self.normalizers.items()}

    def unnormalize(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        return {k: v.unnormalize(batch[k]) for k, v in self.normalizers.items()}
