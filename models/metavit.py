# models/metavit.py
# Inverse network: reflection spectrum -> 5 geometry parameters.
# The spectrum is cut into fixed-size segments, each segment is one token, pre-norm Transformer encoder,
# CLS token + MLP head predicts the (standardised) geometry.
import torch
import torch.nn as nn


class MetaViTEncoderLayer(nn.Module):
    def __init__(self, embed_dim, num_heads, dim_feedforward=256, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.linear1 = nn.Linear(embed_dim, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, embed_dim)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = nn.GELU()

    def forward(self, src):
        src2 = self.norm1(src)
        src2, _ = self.self_attn(src2, src2, src2)
        src = src + self.dropout1(src2)
        src2 = self.norm2(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src2))))
        src = src + self.dropout2(src2)
        return src


class MetaViT(nn.Module):
    def __init__(self, spectrum_points=1000, num_parameters=5, embed_dim=128, num_heads=8, depth=6,
                 dim_feedforward=128, dropout=0.1, segment_size=10, head_hidden=128):
        super().__init__()
        assert spectrum_points % segment_size == 0, "spectrum_points must be a multiple of segment_size"
        self.segment_size = segment_size
        self.num_segments = spectrum_points // segment_size
        self.input_projection = nn.Linear(segment_size, embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embedding = nn.Parameter(torch.zeros(1, self.num_segments + 1, embed_dim))
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.pos_embedding, std=0.02)
        self.layers = nn.ModuleList([MetaViTEncoderLayer(embed_dim, num_heads, dim_feedforward, dropout) for _ in range(depth)])
        self.mlp_head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, head_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, num_parameters),
        )

    def forward(self, x):
        b = x.shape[0]
        x = self.input_projection(x.reshape(b, self.num_segments, self.segment_size))
        cls = self.cls_token.expand(b, -1, -1)
        x = torch.cat((cls, x), dim=1) + self.pos_embedding
        for layer in self.layers:
            x = layer(x)
        return self.mlp_head(x[:, 0])


if __name__ == "__main__":
    model = MetaViT()
    print(f"MetaViT parameters: {sum(p.numel() for p in model.parameters()):,}")
    print("Output shape:", tuple(model(torch.randn(4, 1000)).shape))
