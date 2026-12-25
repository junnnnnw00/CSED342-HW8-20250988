# Problem 3 (OPTIONAL): edit or extend this configuration.
# Keep block_size=128, vocab_size=512 and at most 5M parameters.
from dataclasses import dataclass

@dataclass
class GPTConfig:
    vocab_size: int = 512
    block_size: int = 128
    n_layer: int = 6
    n_head: int = 8
    n_embd: int = 256
    dropout: float = 0.1
    # Refinement switches. The defaults reproduce the Problem 2 baseline.
    norm: str = "post"              # "post" (Add & Norm, baseline) or "pre" (Pre-LN + final LayerNorm)
    pos_encoding: str = "learned"   # "learned" absolute embeddings or "rope" (rotary)
    mlp: str = "gelu"               # "gelu" (2-layer MLP) or "swiglu" (gated, 3 matrices)
    mlp_hidden: int = 682           # SwiGLU hidden size; 2/3 * 4 * n_embd keeps the parameter count
    rope_base: float = 10000.0
