from dataclasses import dataclass
from typing import Optional

from jaxtyping import Float
from torch import Tensor


@dataclass
class Gaussians:
    means: Float[Tensor, "batch gaussian dim"]
    covariances: Float[Tensor, "batch gaussian dim dim"]
    harmonics: Float[Tensor, "batch gaussian 3 d_sh"]
    opacities: Float[Tensor, "batch gaussian"]
    feature: Float[Tensor, "batch gaussian feature_dim"]
    scales: Optional[Float[Tensor, "batch gaussian 3"]] = None
    rotations: Optional[Float[Tensor, "batch gaussian 4"]] = None
    token_feature: Optional[Float[Tensor, "batch gaussian token_dim"]] = None
