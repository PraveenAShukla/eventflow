import torch
from torch import nn
from torch.nn import functional as F

from eventflow.models.sequence_net import add_backbone


@add_backbone("transformer")
class TransformerBackbone(nn.Module):
    # pre-layernorm transformer with a causal mask and rotary position embeddings (RoPE)
    def __init__(self, d_model, num_layers=4, num_heads=4, ff_mult=4, dropout=0.1):
        super().__init__()
        if d_model % (2 * num_heads):
            raise ValueError("d_model must be divisible by 2 * num_heads")
        self.head_dim = d_model // num_heads
        self.blocks = nn.ModuleList(Block(d_model, num_heads, ff_mult, dropout)
                                    for _ in range(num_layers))
        self.norm = nn.LayerNorm(d_model)
        self.output_size = d_model

    def forward(self, x):
        cos, sin = rope_tables(x.shape[1], self.head_dim, x.device)
        for block in self.blocks:
            x = block(x, cos, sin)
        return self.norm(x)


class Block(nn.Module):
    def __init__(self, d_model, num_heads, ff_mult, dropout):
        super().__init__()
        self.num_heads = num_heads
        self.dropout = dropout
        self.attn_norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.attn_out = nn.Linear(d_model, d_model)
        self.ff_norm = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, ff_mult * d_model), nn.GELU(),
                                nn.Dropout(dropout), nn.Linear(ff_mult * d_model, d_model))
        self.res_dropout = nn.Dropout(dropout)

    def forward(self, x, cos, sin):
        B, L, D = x.shape
        qkv = self.qkv(self.attn_norm(x)).view(B, L, 3, self.num_heads, -1)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)  # each is (B, heads, L, head_dim)
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        # is_causal=True: position t can only attend to positions <= t
        att = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                             dropout_p=self.dropout if self.training else 0.0)
        att = att.transpose(1, 2).reshape(B, L, D)
        x = x + self.res_dropout(self.attn_out(att))
        return x + self.res_dropout(self.ff(self.ff_norm(x)))


def rope_tables(length, dim, device):
    # angle for every (position, frequency) pair
    inv_freq = 1.0 / 10000 ** (torch.arange(0, dim, 2, device=device) / dim)
    angles = torch.outer(torch.arange(length, device=device, dtype=torch.float32), inv_freq)
    return angles.cos(), angles.sin()


def rotate(x, cos, sin):
    # rotate every (even, odd) pair of dims by its angle, this is how RoPE adds position
    even, odd = x[..., ::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)
