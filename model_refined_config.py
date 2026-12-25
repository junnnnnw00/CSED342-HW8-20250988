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
    # 아래는 Problem 3에서 추가한 옵션. 기본값으로 두면 baseline과 같다.
    norm: str = "post"              # "post" / "pre"
    pos_encoding: str = "learned"   # "learned" / "rope"
    mlp: str = "gelu"               # "gelu" / "swiglu"
    mlp_hidden: int = 682           # 4*256*2/3, 파라미터 수를 비슷하게 맞춤
    rope_base: float = 10000.0
