"""nanbeige-deq: Contractive O(1)-KV Deep Equilibrium blocks from looped LLMs."""

from .model import DEQWrapper, LoRALinear, apply_rope, repeat_kv
from .losses import compute_spring_losses, empirical_lipschitz

__all__ = [
    "DEQWrapper",
    "LoRALinear",
    "apply_rope",
    "repeat_kv",
    "compute_spring_losses",
    "empirical_lipschitz",
]
