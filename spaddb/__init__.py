"""SpaDDB public API."""

from .model import Slice, SpaDDB
from .training import fit_domains
from .regional import fit_region, predict_region
from .mosaic import fit_transfer, predict_transfer
from .p22 import paired_config, paired_input, regional_config

__all__ = [
    "Slice", "SpaDDB", "fit_domains", "fit_region", "predict_region",
    "fit_transfer", "predict_transfer", "paired_config", "paired_input", "regional_config",
]
