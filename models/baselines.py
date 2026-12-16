# models/baselines.py
# Baseline networks for the benchmark. All of them work on standardised geometry and normalised spectra.
#
# Forward  (geometry [B,5] -> spectrum [B,N]):  MLPForward, ResMLPForward, CNNForward
# Inverse  (spectrum [B,N] -> geometry [B,5]):  MLPInverse, CNNInverse, MDNInverse, CVAEInverse
#
# Every inverse model returns one point prediction from forward(). MDNInverse and CVAEInverse also give
# several candidates through candidates(), and their own training loss through loss().
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================ forward models
class FourierEncoding(nn.Module):
    """Multi-scale sinusoidal features of each standardised geometry parameter:
    x -> [x, sin(f_k x), cos(f_k x)], f_k = base * 2^k, k = 0 .. n_freq - 1 (fixed, not learned).
    The resonance moves across ~30 line widths inside the sampling box, so the spectrum is a high-frequency
    function of the geometry; these features let every network represent it without very large weights.
    Output [B, P, 1 + 2 * n_freq] (per_token=True) or [B, P * (1 + 2 * n_freq)]."""

    def __init__(self, n_freq=6, base=math.pi / 4):
        super().__init__()
        self.register_buffer("freqs", base * 2.0 ** torch.arange(n_freq, dtype=torch.float32))
        self.dim = 1 + 2 * n_freq

    def forward(self, x, per_token=False):
        a = x.unsqueeze(-1) * self.freqs
        z = torch.cat([x.unsqueeze(-1), torch.sin(a), torch.cos(a)], dim=-1)
        return z if per_token else z.flatten(1)


def input_layer(num_parameters, fourier):
    """(encoder, input width) shared by the MLP-type forward models."""
    if fourier:
        enc = FourierEncoding()
        return enc, num_parameters * enc.dim
    return nn.Identity(), num_parameters


class MLPForward(nn.Module):
    """Plain fully connected network (the common baseline in nanophotonic surrogate papers)."""

    def __init__(self, num_parameters=5, spectrum_points=1000, hidden=512, depth=3, fourier=False, dropout=0.0):
        super().__init__()
        self.enc, d = input_layer(num_parameters, fourier)
        layers = []
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout)]
            d = hidden
        layers.append(nn.Linear(d, spectrum_points))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(self.enc(x))


class ResBlock(nn.Module):
    def __init__(self, dim, dropout=0.0):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2)
        self.fc2 = nn.Linear(dim * 2, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return x + self.drop(self.fc2(F.gelu(self.fc1(self.norm(x)))))


class ResMLPForward(nn.Module):
    """Deeper residual MLP with LayerNorm and GELU (same building blocks as the Transformer, no attention)."""

    def __init__(self, num_parameters=5, spectrum_points=1000, dim=256, blocks=4, fourier=False, dropout=0.0):
        super().__init__()
        self.enc, d = input_layer(num_parameters, fourier)
        self.inp = nn.Linear(d, dim)
        self.blocks = nn.Sequential(*[ResBlock(dim, dropout) for _ in range(blocks)])
        self.out = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, spectrum_points))

    def forward(self, x):
        return self.out(self.blocks(self.inp(self.enc(x))))


class UpBlock(nn.Module):
    """x2 upsampling (transposed convolution) and a residual convolution, each followed by BatchNorm and GELU."""

    def __init__(self, cin, cout):
        super().__init__()
        self.up = nn.Sequential(nn.ConvTranspose1d(cin, cout, kernel_size=4, stride=2, padding=1), nn.BatchNorm1d(cout), nn.GELU())
        self.conv = nn.Sequential(nn.Conv1d(cout, cout, kernel_size=5, padding=2), nn.BatchNorm1d(cout), nn.GELU())

    def forward(self, x):
        x = self.up(x)
        return x + self.conv(x)


class CNNForward(nn.Module):
    """Fully connected stem followed by a 1D transposed-convolution decoder (x2 upsampling, three times).
    BatchNorm and Kaiming initialisation keep the geometry signal alive through the decoder; without them the
    output collapses to the mean spectrum at initialisation and the network never leaves it."""

    def __init__(self, num_parameters=5, spectrum_points=1000, channels=(64, 48, 32), base_len=None, fourier=False, dropout=0.0):
        super().__init__()
        self.spectrum_points = spectrum_points
        self.base_len = base_len or math.ceil(spectrum_points / 8)
        self.enc, d = input_layer(num_parameters, fourier)
        c0 = channels[0]
        self.stem = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, c0 * self.base_len))
        self.stem_norm = nn.Sequential(nn.BatchNorm1d(c0), nn.GELU())
        blocks, cin = [], c0
        for cout in channels:
            blocks.append(UpBlock(cin, cout))
            cin = cout
        self.decoder = nn.Sequential(*blocks)
        self.head = nn.Conv1d(cin, 1, kernel_size=5, padding=2)
        self.c0 = c0
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.ConvTranspose1d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x):
        h = self.stem_norm(self.stem(self.enc(x)).view(x.shape[0], self.c0, self.base_len))
        y = self.head(self.decoder(h)).squeeze(1)
        return y[:, : self.spectrum_points]


# ============================================================ inverse models
class MLPInverse(nn.Module):
    def __init__(self, spectrum_points=1000, num_parameters=5, hidden=(512, 256, 128), dropout=0.1):
        super().__init__()
        layers, d = [], spectrum_points
        for h in hidden:
            layers += [nn.Linear(d, h), nn.GELU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, num_parameters))
        self.net = nn.Sequential(*layers)

    def forward(self, s):
        return self.net(s)


class CNNInverse(nn.Module):
    """1D convolutional encoder. Adaptive pooling to a fixed length keeps the position of the resonance."""

    def __init__(self, spectrum_points=1000, num_parameters=5, channels=(32, 64, 128, 128), pooled=16, dropout=0.1):
        super().__init__()
        layers, cin = [], 1
        for i, cout in enumerate(channels):
            k = 7 if i == 0 else 5
            layers += [nn.Conv1d(cin, cout, kernel_size=k, padding=k // 2), nn.BatchNorm1d(cout), nn.GELU(), nn.MaxPool1d(2)]
            cin = cout
        self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool1d(pooled))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(cin * pooled, 256), nn.GELU(), nn.Dropout(dropout), nn.Linear(256, num_parameters))

    def forward(self, s):
        return self.head(self.features(s.unsqueeze(1)))


class MDNInverse(nn.Module):
    """Mixture density network: models p(geometry | spectrum) as a K-component diagonal Gaussian mixture,
    so a spectrum that several geometries can produce is not averaged into one wrong geometry."""

    def __init__(self, spectrum_points=1000, num_parameters=5, n_components=5, hidden=(512, 256), dropout=0.1):
        super().__init__()
        layers, d = [], spectrum_points
        for h in hidden:
            layers += [nn.Linear(d, h), nn.GELU(), nn.Dropout(dropout)]
            d = h
        self.trunk = nn.Sequential(*layers)
        self.k, self.p = n_components, num_parameters
        self.pi = nn.Linear(d, n_components)
        self.mu = nn.Linear(d, n_components * num_parameters)
        self.log_sigma = nn.Linear(d, n_components * num_parameters)

    def mixture(self, s):
        h = self.trunk(s)
        log_pi = F.log_softmax(self.pi(h), dim=-1)
        mu = self.mu(h).view(-1, self.k, self.p)
        log_sigma = self.log_sigma(h).view(-1, self.k, self.p).clamp(-7.0, 3.0)
        return log_pi, mu, log_sigma

    def loss(self, s, g):
        log_pi, mu, log_sigma = self.mixture(s)
        z = (g.unsqueeze(1) - mu) / log_sigma.exp()
        log_prob = (-0.5 * z ** 2 - log_sigma - 0.5 * math.log(2 * math.pi)).sum(-1)
        return -(torch.logsumexp(log_pi + log_prob, dim=-1)).mean()

    def forward(self, s):
        log_pi, mu, _ = self.mixture(s)
        idx = log_pi.argmax(-1)
        return mu[torch.arange(mu.shape[0], device=mu.device), idx]

    def candidates(self, s, n=None):
        """Means of all mixture components, ordered by weight: [B, K, P]."""
        log_pi, mu, _ = self.mixture(s)
        order = log_pi.argsort(dim=-1, descending=True)
        return torch.gather(mu, 1, order.unsqueeze(-1).expand(-1, -1, self.p))


class CVAEInverse(nn.Module):
    """Conditional variational autoencoder: encoder q(z | g, s), decoder p(g | z, s), prior N(0, I).
    The point prediction decodes z = 0; candidates() decodes samples from the prior."""

    def __init__(self, spectrum_points=1000, num_parameters=5, latent=4, cond_dim=128, hidden=256, beta=0.1, dropout=0.1):
        super().__init__()
        self.latent, self.beta = latent, beta
        self.cond = nn.Sequential(nn.Linear(spectrum_points, 512), nn.GELU(), nn.Dropout(dropout), nn.Linear(512, cond_dim), nn.GELU())
        self.enc = nn.Sequential(nn.Linear(num_parameters + cond_dim, hidden), nn.GELU(), nn.Linear(hidden, 2 * latent))
        self.dec = nn.Sequential(nn.Linear(latent + cond_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, num_parameters))

    def decode(self, z, c):
        return self.dec(torch.cat([z, c], dim=-1))

    def loss(self, s, g):
        c = self.cond(s)
        mu, logvar = self.enc(torch.cat([g, c], dim=-1)).chunk(2, dim=-1)
        logvar = logvar.clamp(-10.0, 10.0)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        rec = F.mse_loss(self.decode(z, c), g)
        kl = -0.5 * torch.mean(torch.sum(1 + logvar - mu ** 2 - logvar.exp(), dim=-1))
        return rec + self.beta * kl

    def forward(self, s):
        c = self.cond(s)
        return self.decode(torch.zeros(s.shape[0], self.latent, device=s.device, dtype=s.dtype), c)

    def candidates(self, s, n=16, generator=None):
        """z = 0 first, then n - 1 prior samples: [B, n, P]."""
        c = self.cond(s)
        b = s.shape[0]
        z = torch.randn(b, n, self.latent, device=s.device, dtype=s.dtype, generator=generator)
        z[:, 0] = 0.0
        out = self.decode(z.view(b * n, self.latent), c.repeat_interleave(n, dim=0))
        return out.view(b, n, -1)
