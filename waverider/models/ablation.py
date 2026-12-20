"""Leave-one-out variants of WaveRider LSTM for the ablation study.

All variants share one implementation; with every flag on the network is the full model.
  wave=False        gates are plain sigmoid gates (no sinusoidal term)
  time_embed=False  the sinusoid runs over the hidden-unit index instead of the time step
  residual=False    no residual term in the cell-state update
  spectral=False    no depthwise spectral filter on the hidden-state sequence
  fusion=False      the prediction head reads the last hidden state alone
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .waverider import sinusoidal_table


class AblationGate(nn.Module):
    def __init__(self, input_size, hidden_size, wave, time_embed, max_len=512):
        super().__init__()
        c = input_size + hidden_size
        self.wave, self.use_time = wave, time_embed
        self.traditional_gate = nn.Linear(c, hidden_size)
        if wave:
            self.freq_linear = nn.Linear(c, hidden_size)
            self.phase_linear = nn.Linear(c, hidden_size)
            self.amplitude_linear = nn.Linear(c, hidden_size)
            self.alpha = nn.Parameter(torch.tensor(0.3))
            if time_embed:
                self.time_embed = nn.Linear(hidden_size, hidden_size)
                self.register_buffer("pe", sinusoidal_table(max_len, hidden_size), persistent=False)
            else:
                self.register_buffer("unit_index", torch.arange(hidden_size, dtype=torch.float32),
                                     persistent=False)

    def forward(self, x, h, t):
        cat = torch.cat([x, h], dim=1)
        trad = torch.sigmoid(self.traditional_gate(cat))
        if not self.wave:
            return trad
        freq = torch.sigmoid(self.freq_linear(cat))
        phase = torch.tanh(self.phase_linear(cat))
        amp = torch.sigmoid(self.amplitude_linear(cat))
        idx = self.time_embed(self.pe[t]) if self.use_time else self.unit_index
        return trad + self.alpha * amp * torch.sin(freq * idx.unsqueeze(0) + phase)


class AblationCell(nn.Module):
    def __init__(self, input_size, hidden_size, wave, time_embed, residual):
        super().__init__()
        self.forget_gate = AblationGate(input_size, hidden_size, wave, time_embed)
        self.input_gate = AblationGate(input_size, hidden_size, wave, time_embed)
        self.output_gate = AblationGate(input_size, hidden_size, wave, time_embed)
        self.cell_candidate = nn.Linear(input_size + hidden_size, hidden_size)
        self.residual = residual
        if residual:
            self.residual_layer = nn.Linear(hidden_size, hidden_size)
            self.beta = nn.Parameter(torch.tensor(0.1))

    def forward(self, x, h, c, t):
        f, i, o = self.forget_gate(x, h, t), self.input_gate(x, h, t), self.output_gate(x, h, t)
        g = torch.tanh(self.cell_candidate(torch.cat([x, h], dim=1)))
        c_ = f * c + i * g
        if self.residual:
            c_ = c_ + self.beta * self.residual_layer(c)
        return o * torch.tanh(c_), c_


class WaveRiderAblation(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, output_dim=1, num_layers=2,
                 wave=True, time_embed=True, residual=True, spectral=True, fusion=True):
        super().__init__()
        self.hidden, self.layers = hidden_dim, num_layers
        self.spectral, self.fusion = spectral, fusion
        self.input_embedding = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU())
        self.cells = nn.ModuleList([AblationCell(hidden_dim, hidden_dim, wave, time_embed, residual)
                                    for _ in range(num_layers)])
        if spectral:
            self.freq_analyzer = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3,
                                           padding=1, groups=hidden_dim)
            self.gamma = nn.Parameter(torch.tensor(0.2))
        head_in = hidden_dim
        if fusion:
            self.pattern_detector = nn.Conv1d(hidden_dim, hidden_dim // 2, kernel_size=5, padding=2)
            self.trend_extractor = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(),
                nn.Linear(hidden_dim // 2, hidden_dim // 4))
            head_in = hidden_dim + hidden_dim // 2 + hidden_dim // 4
        self.output_layer = nn.Sequential(
            nn.Linear(head_in, hidden_dim // 2), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, output_dim))

    def forward(self, x):
        x = self.input_embedding(x)
        B, T, _ = x.shape
        hs = [x.new_zeros(B, self.hidden) for _ in range(self.layers)]
        cs = [x.new_zeros(B, self.hidden) for _ in range(self.layers)]
        outs = []
        for t in range(T):
            inp = x[:, t, :]
            for l, cell in enumerate(self.cells):
                hs[l], cs[l] = cell(inp, hs[l], cs[l], t)
                inp = hs[l]
            outs.append(hs[-1])
        H = torch.stack(outs, dim=1)
        if self.spectral:
            H = H + self.gamma * self.freq_analyzer(H.transpose(1, 2)).transpose(1, 2)
        last = H[:, -1, :]
        if not self.fusion:
            return self.output_layer(last)
        pat = F.adaptive_avg_pool1d(self.pattern_detector(H.transpose(1, 2)), 1).squeeze(-1)
        trnd = self.trend_extractor(last)
        return self.output_layer(torch.cat([last, pat, trnd], dim=1))


VARIANTS = {
    "full model":          dict(),
    "w/o wave term":       dict(wave=False),
    "w/o time embedding":  dict(time_embed=False),
    "w/o residual path":   dict(residual=False),
    "w/o spectral filter": dict(spectral=False),
    "w/o fusion pathways": dict(fusion=False),
}
