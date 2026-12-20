"""The ten baselines of the paper, all reading the same 48-step input window.

Recurrent and convolutional: CNN, LSTM, LSTM+CNN, ICBModel, TCNN.
Attention-based: Transformer and ETSFormer (with sinusoidal positional encoding) and
Informer (ProbSparse self-attention with self-attention distilling).
Linear and patch-based, univariate (power history alone): DLinear and PatchTST.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---- convolutional and recurrent ---------------------------------------------------------
class CNNModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, output_dim=1, num_layers=2):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(input_dim, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=3, padding=1), nn.ReLU())
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(128, output_dim)

    def forward(self, x):                       # x: (B, T, F)
        out = self.conv(x.transpose(1, 2))
        return self.fc(self.pool(out).squeeze(-1))


class VanillaLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, output_dim=1, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, dropout=0.1)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


class LSTMCNNModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, output_dim=1, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, dropout=0.1)
        self.conv = nn.Conv1d(hidden_dim, 64, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(64, output_dim)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = F.relu(self.conv(out.transpose(1, 2)))
        return self.fc(self.pool(out).squeeze(-1))


class ICBModel(nn.Module):
    """Depthwise-separable convolution block, read out at the last time step."""

    def __init__(self, input_dim, hidden_dim=128, output_dim=1, num_layers=2):
        super().__init__()
        self.dw_conv = nn.Conv1d(input_dim, input_dim, kernel_size=3, padding=1, groups=input_dim)
        self.pw_conv = nn.Conv1d(input_dim, 64, kernel_size=1)
        self.pool = nn.AdaptiveAvgPool1d(1)    # kept for checkpoint compatibility, unused
        self.fc = nn.Linear(64, output_dim)

    def forward(self, x):
        out = F.relu(self.pw_conv(F.relu(self.dw_conv(x.transpose(1, 2)))))
        return self.fc(out[:, :, -1])


class _TCNBlock(nn.Module):
    def __init__(self, in_ch, out_ch, dilation):
        super().__init__()
        pad = dilation
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=pad, dilation=dilation)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=3, padding=pad, dilation=dilation)
        self.skip = nn.Conv1d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()
        self.norm1 = nn.BatchNorm1d(out_ch)
        self.norm2 = nn.BatchNorm1d(out_ch)

    def forward(self, x):
        res = self.skip(x)
        out = F.relu(self.norm1(self.conv1(x)))
        out = F.relu(self.norm2(self.conv2(out)))
        return F.relu(out + res)


class TCNNModel(nn.Module):
    """Temporal convolutional network: three residual blocks with dilations 1, 2 and 4."""

    def __init__(self, input_dim, hidden_dim=128, output_dim=1, num_layers=2):
        super().__init__()
        self.blocks = nn.Sequential(
            _TCNBlock(input_dim, 64, dilation=1),
            _TCNBlock(64, 64, dilation=2),
            _TCNBlock(64, 64, dilation=4))
        self.fc = nn.Linear(64, output_dim)

    def forward(self, x):
        out = self.blocks(x.transpose(1, 2))
        return self.fc(out[:, :, -1])


# ---- attention-based ---------------------------------------------------------------------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x):
        return x + self.pe[: x.size(1)].unsqueeze(0)


class TransformerModel(nn.Module):
    """Two-layer Transformer encoder with sinusoidal positional encoding."""

    def __init__(self, input_dim, hidden_dim=64, output_dim=1, num_layers=2, nhead=4):
        super().__init__()
        self.embed = nn.Linear(input_dim, hidden_dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=nhead, dim_feedforward=hidden_dim * 2,
            dropout=0.1, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.fc = nn.Linear(hidden_dim, output_dim)
        self.pos = PositionalEncoding(hidden_dim)

    def forward(self, x):
        return self.fc(self.encoder(self.pos(self.embed(x)))[:, -1, :])


class ETSFormerModel(nn.Module):
    """Exponential smoothing with a learnable factor, followed by the Transformer encoder."""

    def __init__(self, input_dim, hidden_dim=64, output_dim=1, num_layers=2):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(0.3))
        self.embed = nn.Linear(input_dim, hidden_dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=4, dim_feedforward=hidden_dim * 2,
            dropout=0.1, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.fc = nn.Linear(hidden_dim, output_dim)
        self.pos = PositionalEncoding(hidden_dim)

    def forward(self, x):
        a = torch.sigmoid(self.alpha)
        smoothed = [x[:, 0, :]]
        for t in range(1, x.size(1)):
            smoothed.append(a * x[:, t, :] + (1 - a) * smoothed[-1])
        x_s = torch.stack(smoothed, dim=1)
        return self.fc(self.encoder(self.pos(self.embed(x_s)))[:, -1, :])


class ProbSparseAttention(nn.Module):
    """ProbSparse self-attention (Zhou et al., 2021): the u most informative queries
    (max-mean sparsity measure on u sampled keys) get full attention; the remaining
    queries take the mean of the values."""

    def __init__(self, d_model, nhead=4, factor=5, dropout=0.1):
        super().__init__()
        self.h, self.dk, self.factor = nhead, d_model // nhead, factor
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.o = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        B, L, _ = x.shape
        q = self.q(x).view(B, L, self.h, self.dk).transpose(1, 2)
        k = self.k(x).view(B, L, self.h, self.dk).transpose(1, 2)
        v = self.v(x).view(B, L, self.h, self.dk).transpose(1, 2)
        u = min(self.factor * math.ceil(math.log(L)), L)
        idx = torch.randint(L, (L, u), device=x.device)
        k_s = k[:, :, idx, :]                                       # B, H, L, u, dk
        qk_s = torch.matmul(q.unsqueeze(-2), k_s.transpose(-2, -1)).squeeze(-2)
        m = qk_s.max(-1)[0] - qk_s.sum(-1) / L
        top = m.topk(u, dim=-1, sorted=False)[1]                    # B, H, u
        bi = torch.arange(B, device=x.device)[:, None, None]
        hi = torch.arange(self.h, device=x.device)[None, :, None]
        att = torch.softmax(torch.matmul(q[bi, hi, top], k.transpose(-2, -1)) / math.sqrt(self.dk), -1)
        ctx = v.mean(dim=2, keepdim=True).expand(B, self.h, L, self.dk).clone()
        ctx[bi, hi, top] = torch.matmul(self.drop(att), v).to(ctx.dtype)
        return self.o(ctx.transpose(1, 2).reshape(B, L, -1))


class InformerLayer(nn.Module):
    def __init__(self, d_model, nhead=4, dropout=0.1):
        super().__init__()
        self.attn = ProbSparseAttention(d_model, nhead, dropout=dropout)
        self.ff = nn.Sequential(nn.Linear(d_model, 2 * d_model), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(2 * d_model, d_model))
        self.n1, self.n2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = self.n1(x + self.drop(self.attn(x)))
        return self.n2(x + self.drop(self.ff(x)))


class DistilLayer(nn.Module):
    """Self-attention distilling: Conv1d + BatchNorm + ELU + max-pool with stride 2."""

    def __init__(self, d_model):
        super().__init__()
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        self.norm = nn.BatchNorm1d(d_model)
        self.pool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

    def forward(self, x):
        return self.pool(F.elu(self.norm(self.conv(x.transpose(1, 2))))).transpose(1, 2)


class Informer(nn.Module):
    """Informer encoder for one-step forecasting: convolutional token embedding with
    positional encoding, ProbSparse attention layers separated by distilling layers,
    prediction from the last position."""

    def __init__(self, input_dim, d_model=64, output_dim=1, num_layers=2, nhead=4, dropout=0.1):
        super().__init__()
        self.embed = nn.Conv1d(input_dim, d_model, kernel_size=3, padding=1)
        self.pos = PositionalEncoding(d_model)
        self.drop = nn.Dropout(dropout)
        self.layers = nn.ModuleList([InformerLayer(d_model, nhead, dropout) for _ in range(num_layers)])
        self.distil = nn.ModuleList([DistilLayer(d_model) for _ in range(num_layers - 1)])
        self.fc = nn.Linear(d_model, output_dim)

    def forward(self, x):
        z = self.drop(self.pos(self.embed(x.transpose(1, 2)).transpose(1, 2)))
        for i, layer in enumerate(self.layers):
            z = layer(z)
            if i < len(self.distil):
                z = self.distil[i](z)
        return self.fc(z[:, -1, :])


# ---- linear and patch-based (univariate power history) -----------------------------------
class MovingAvg(nn.Module):
    def __init__(self, kernel_size=25):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x):
        front = x[:, :1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, self.kernel_size // 2, 1)
        xp = torch.cat([front, x, end], dim=1)
        return self.avg(xp.permute(0, 2, 1)).permute(0, 2, 1)


class DLinear(nn.Module):
    def __init__(self, seq_len=48, pred_len=1):
        super().__init__()
        self.decomp = MovingAvg(25)
        self.lin_seasonal = nn.Linear(seq_len, pred_len)
        self.lin_trend = nn.Linear(seq_len, pred_len)

    def forward(self, x):
        trend = self.decomp(x)
        seasonal = x - trend
        return self.lin_seasonal(seasonal.squeeze(-1)) + self.lin_trend(trend.squeeze(-1))


class PatchTST(nn.Module):
    def __init__(self, seq_len=48, patch_len=8, stride=4, d_model=64,
                 nhead=4, num_layers=2, d_ff=128, dropout=0.1, pred_len=1):
        super().__init__()
        self.patch_len, self.stride = patch_len, stride
        self.n_patches = (seq_len - patch_len) // stride + 1
        self.proj = nn.Linear(patch_len, d_model)
        self.pos = nn.Parameter(torch.zeros(1, self.n_patches, d_model))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_ff,
            dropout=dropout, batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head = nn.Linear(self.n_patches * d_model, pred_len)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        z = x.squeeze(-1)
        mean = z.mean(dim=1, keepdim=True)
        std = z.std(dim=1, keepdim=True) + 1e-5
        zn = (z - mean) / std
        patches = zn.unfold(1, self.patch_len, self.stride)
        u = self.dropout(self.proj(patches) + self.pos)
        u = self.encoder(u)
        return self.head(u.flatten(1)) * std + mean
