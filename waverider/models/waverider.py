"""WaveRider LSTM.

WaveGate          sigmoid gate plus a learnable sinusoidal term,
                  g + alpha * A * sin(omega * t_emb + phi), whose amplitude A, frequency omega
                  and phase phi depend on the input, and whose time embedding t_emb is a learned
                  map of the sinusoidal positional encoding of the step in the input window.
ResidualLSTMCell  LSTM cell with WaveGates as forget, input and output gates and a residual
                  path beta * W_r c_{t-1} in the cell-state update.
FrequencyAwareLSTM  stack of ResidualLSTMCells followed by a depthwise Conv1d filter on the
                  sequence of hidden states, scaled by gamma.
WaveRiderLSTM     input embedding, FrequencyAwareLSTM, and a head that fuses the last hidden
                  state with pattern (Conv1d + pooling) and trend (MLP) features.
alpha, beta and gamma are learnable and start at 0.3, 0.1 and 0.2.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_table(max_len, dim):
    pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
    pe = torch.zeros(max_len, dim)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class WaveGate(nn.Module):
    def __init__(self, input_size, hidden_size, max_len=512):
        super().__init__()
        c = input_size + hidden_size
        self.freq_linear = nn.Linear(c, hidden_size)
        self.phase_linear = nn.Linear(c, hidden_size)
        self.amplitude_linear = nn.Linear(c, hidden_size)
        self.traditional_gate = nn.Linear(c, hidden_size)
        self.time_embed = nn.Linear(hidden_size, hidden_size)      # W_t, b_t
        self.alpha = nn.Parameter(torch.tensor(0.3))
        self.register_buffer("pe", sinusoidal_table(max_len, hidden_size), persistent=False)

    def forward(self, x, h, t):
        cat = torch.cat([x, h], dim=1)
        freq = torch.sigmoid(self.freq_linear(cat))
        phase = torch.tanh(self.phase_linear(cat))
        amp = torch.sigmoid(self.amplitude_linear(cat))
        t_emb = self.time_embed(self.pe[t])                         # (hidden,)
        wave = amp * torch.sin(freq * t_emb.unsqueeze(0) + phase)
        trad = torch.sigmoid(self.traditional_gate(cat))
        return trad + self.alpha * wave


class ResidualLSTMCell(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.forget_gate = WaveGate(input_size, hidden_size)
        self.input_gate = WaveGate(input_size, hidden_size)
        self.output_gate = WaveGate(input_size, hidden_size)
        self.cell_candidate = nn.Linear(input_size + hidden_size, hidden_size)
        self.residual_layer = nn.Linear(hidden_size, hidden_size)
        self.beta = nn.Parameter(torch.tensor(0.1))

    def forward(self, x, h, c, t):
        f = self.forget_gate(x, h, t)
        i = self.input_gate(x, h, t)
        o = self.output_gate(x, h, t)
        g = torch.tanh(self.cell_candidate(torch.cat([x, h], dim=1)))
        c_ = f * c + i * g + self.beta * self.residual_layer(c)
        h_ = o * torch.tanh(c_)
        return h_, c_


class FrequencyAwareLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.cells = nn.ModuleList([
            ResidualLSTMCell(input_size if i == 0 else hidden_size, hidden_size)
            for i in range(num_layers)])
        self.freq_analyzer = nn.Conv1d(hidden_size, hidden_size, kernel_size=3,
                                       padding=1, groups=hidden_size)
        self.gamma = nn.Parameter(torch.tensor(0.2))

    def forward(self, x):
        B, T, _ = x.shape
        hs = [x.new_zeros(B, self.hidden_size) for _ in range(self.num_layers)]
        cs = [x.new_zeros(B, self.hidden_size) for _ in range(self.num_layers)]
        outs = []
        for t in range(T):
            inp = x[:, t, :]
            for l in range(self.num_layers):
                hs[l], cs[l] = self.cells[l](inp, hs[l], cs[l], t)
                inp = hs[l]
            outs.append(hs[-1])
        out = torch.stack(outs, dim=1)
        freq_enh = self.freq_analyzer(out.transpose(1, 2)).transpose(1, 2)
        return out + self.gamma * freq_enh


class WaveRiderLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, output_dim=1, num_layers=2):
        super().__init__()
        self.input_embedding = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU())
        self.lstm = FrequencyAwareLSTM(hidden_dim, hidden_dim, num_layers)
        self.pattern_detector = nn.Conv1d(hidden_dim, hidden_dim // 2, kernel_size=5, padding=2)
        self.trend_extractor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim // 4))
        self.output_layer = nn.Sequential(
            nn.Linear(hidden_dim + hidden_dim // 2 + hidden_dim // 4, hidden_dim // 2),
            nn.ReLU(), nn.Dropout(0.1), nn.Linear(hidden_dim // 2, output_dim))

    def forward(self, x):
        emb = self.input_embedding(x)
        lstm = self.lstm(emb)
        pat = F.adaptive_avg_pool1d(
            self.pattern_detector(lstm.transpose(1, 2)), 1).squeeze(-1)
        trnd = self.trend_extractor(lstm[:, -1, :])
        return self.output_layer(torch.cat([lstm[:, -1, :], pat, trnd], dim=1))
