import torch
import torch.nn as nn
from torchtyping import TensorType

class GroupedQueryAttention(nn.Module):
    def __init__(self, model_dim: int, num_heads: int, num_kv_heads: int):
        super().__init__()
        torch.manual_seed(0)
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = model_dim // num_heads

        self.q_proj = nn.Linear(model_dim, num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(model_dim, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(model_dim, num_kv_heads * self.head_dim, bias=False)
        self.output_proj = nn.Linear(num_heads * self.head_dim, model_dim, bias=False)

    def forward(self, x: TensorType[float]) -> TensorType[float]:
        B, T, D = x.shape

        # 1. Project x into Q, K, V using the projection layers
        # 2. Reshape into heads: Q has num_heads, K and V have num_kv_heads
        # 3. Expand K, V by repeating each KV head (num_heads // num_kv_heads) times
        # 4. Compute scaled dot-product attention with causal mask
        # 5. Concatenate heads and apply output projection
        # 6. Return rounded output (decimals=4)

        Q = self.q_proj(x).view(B, T, num_heads, self.head_dim)
        K = self.k_proj(x).view(B, T, num_kv_heads, self.head_dim)
        V = self.v_proj(x).view(B, T, num_kv_heads, self.head_dim)

        n_rep = num_heads // num_kv_heads
        K = K.repeat_interleave(n_rep, dim=2)
        V = V.repeat_interleave(n_rep, dim=2)

        Q = Q.transpose(1, 2)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)

        d_k = Q.shape[-1]
        attention_score = (Q @ K.transpose(-2, -1)) / (d_k ** 0.5)

        mask = torch.triu(
            torch.ones(T, T, device=x.device, dtype=torch.bool),diagonal=1
        )
        attention_score = attention_score.masked_fill(mask, float('-inf'))
        scores = torch.softmax(attention_score, dim=-1)

        out = scores @ V

        out = out.transpose(1, 2).contiguous()
        out = out.view(B, T, num_heads * self.head_dim)
        out = self.output_proj(out)

        return torch.round(out, decimals=4)


