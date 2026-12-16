# models/specvit.py
# Forward surrogate: 5 geometry parameters -> reflection spectrum.
# One token per geometry parameter plus a CLS token, pre-norm Transformer encoder, MLP head.
# Optional Fourier-feature token embedding (fourier=True).
import torch
import torch.nn as nn


class SpecViTEncoderLayer(nn.Module):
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


class SpecViT(nn.Module):
    def __init__(self, num_parameters=5, spectrum_points=1000, embed_dim=96, num_heads=8, depth=6,
                 dim_feedforward=192, dropout=0.1, head_hidden=256, fourier=False):
        super().__init__()
        self.num_parameters = num_parameters
        self.spectrum_points = spectrum_points
        # fourier=True: each parameter token is embedded from its multi-scale sinusoidal features
        # (models.baselines.FourierEncoding) instead of from the bare value.
        self.enc = None
        if fourier:
            from models.baselines import FourierEncoding
            self.enc = FourierEncoding()
        self.input_projection = nn.Linear(self.enc.dim if fourier else 1, embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embedding = nn.Parameter(torch.zeros(1, num_parameters + 1, embed_dim))
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.pos_embedding, std=0.02)
        self.layers = nn.ModuleList([SpecViTEncoderLayer(embed_dim, num_heads, dim_feedforward, dropout) for _ in range(depth)])
        self.mlp_head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, head_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, head_hidden),
            nn.GELU(),
            nn.Linear(head_hidden, spectrum_points),
        )

    def forward(self, x):
        x = self.input_projection(self.enc(x, per_token=True) if self.enc is not None else x.unsqueeze(-1))
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls, x), dim=1) + self.pos_embedding
        for layer in self.layers:
            x = layer(x)
        return self.mlp_head(x[:, 0])


if __name__ == "__main__":
    model = SpecViT()
    print(f"SpecViT parameters: {sum(p.numel() for p in model.parameters()):,}")
    print("Output shape:", tuple(model(torch.randn(2, 5)).shape))
