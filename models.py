"""
All predictor architectures used by the MIMOSPEED pipeline.

Eight models:
  PKGFormer  : proposed learnable future-frame query encoder-decoder
  FNN         : plain feedforward network (the old "KGNET" MLP, renamed)
  KGNet       : the actual KGNet from arXiv:2105.08364 - input, 4 hidden
                ReLU layers, sigmoid output (mapped here to [-1,1] to match
                our rms-normalised real/imag targets)
  CNN / LSTM / CNNLSTM / GRU / RNN : standard baselines

Every model has the same signature: forward(x, pos) -> (B, L, Cin, K).
"""
import torch
import torch.nn as nn


class FNN(nn.Module):
    """Feedforward network: Flatten -> Linear/ReLU x2 -> Linear."""

    def __init__(self, P, L, K, Cin, hid=512):
        super().__init__()
        self.L, self.C, self.K = L, Cin, K
        self.net = nn.Sequential(
            nn.Flatten(1),
            nn.Linear(P * Cin * K, hid), nn.ReLU(),
            nn.Linear(hid, hid), nn.ReLU(),
            nn.Linear(hid, L * Cin * K),
        )

    def forward(self, x, pos=None):
        return self.net(x).view(x.shape[0], self.L, self.C, self.K)


class KGNet(nn.Module):
    """KGNet [Zhang et al., arXiv:2105.08364]: input, 4 hidden ReLU layers,
    sigmoid output. The sigmoid output is mapped to [-1,1] to match the
    rms-normalised real/imag CSI targets used in this project."""

    def __init__(self, P, L, K, Cin, hid=512):
        super().__init__()
        self.L, self.C, self.K = L, Cin, K
        self.net = nn.Sequential(
            nn.Flatten(1),
            nn.Linear(P * Cin * K, hid), nn.ReLU(),
            nn.Linear(hid, hid), nn.ReLU(),
            nn.Linear(hid, hid), nn.ReLU(),
            nn.Linear(hid, hid), nn.ReLU(),
            nn.Linear(hid, L * Cin * K), nn.Sigmoid(),
        )

    def forward(self, x, pos=None):
        y = 2.0 * self.net(x) - 1.0
        return y.view(x.shape[0], self.L, self.C, self.K)


class CNN(nn.Module):
    def __init__(self, P, L, K, Cin, hid=512):
        super().__init__()
        self.L, self.C, self.K = L, Cin, K
        self.conv = nn.Sequential(
            nn.Conv2d(Cin, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU())
        self.fc = nn.Sequential(nn.Linear(128, hid), nn.ReLU(),
                                nn.Linear(hid, L * Cin * K))

    def forward(self, x, pos=None):
        h = self.conv(x.permute(0, 2, 1, 3))
        h = h.mean(dim=(2, 3))
        return self.fc(h).view(x.shape[0], self.L, self.C, self.K)


class _RNNBase(nn.Module):
    def __init__(self, P, L, K, Cin, cell, hid=256):
        super().__init__()
        self.L, self.C, self.K = L, Cin, K
        self.inp = nn.Sequential(nn.Linear(Cin * K, hid), nn.ReLU())
        self.rnn = cell(hid, hid, num_layers=2, batch_first=True, dropout=0.1)
        self.out = nn.Linear(hid, L * Cin * K)

    def forward(self, x, pos=None):
        B, P = x.shape[0], x.shape[1]
        h, _ = self.rnn(self.inp(x.reshape(B, P, -1)))
        return self.out(h[:, -1]).view(B, self.L, self.C, self.K)


class LSTM(_RNNBase):
    def __init__(self, P, L, K, Cin):
        super().__init__(P, L, K, Cin, nn.LSTM)


class GRU(_RNNBase):
    def __init__(self, P, L, K, Cin):
        super().__init__(P, L, K, Cin, nn.GRU)


class RNN(_RNNBase):
    def __init__(self, P, L, K, Cin):
        super().__init__(P, L, K, Cin, nn.RNN)


class CNNLSTM(nn.Module):
    def __init__(self, P, L, K, Cin, hid=256):
        super().__init__()
        self.L, self.C, self.K = L, Cin, K
        self.conv = nn.Sequential(
            nn.Conv1d(Cin, 64, 5, padding=2), nn.ReLU(),
            nn.Conv1d(64, 128, 5, padding=2), nn.ReLU())
        self.rnn = nn.LSTM(128, hid, num_layers=2, batch_first=True, dropout=0.1)
        self.out = nn.Linear(hid, L * Cin * K)

    def forward(self, x, pos=None):
        B, P = x.shape[0], x.shape[1]
        h = self.conv(x.reshape(B * P, self.C, self.K))
        h = h.mean(dim=2).view(B, P, 128)
        h, _ = self.rnn(h)
        return self.out(h[:, -1]).view(B, self.L, self.C, self.K)


class Transformer(nn.Module):
    """Proposed: lightweight encoder-decoder with L learnable future-frame
    query tokens cross-attending to one shared UL-history encoding."""

    def __init__(self, P, L, K, Cin, d=256, heads=4, layers=2, drop=0.1):
        super().__init__()
        self.L, self.C, self.K = L, Cin, K
        self.inp = nn.Sequential(nn.Linear(Cin * K, d), nn.LayerNorm(d),
                                 nn.Dropout(drop))
        self.pos = nn.Parameter(torch.zeros(P, d))
        self.qry = nn.Parameter(torch.zeros(L, d))
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=drop,
                                         batch_first=True, norm_first=True)
        dec = nn.TransformerDecoderLayer(d, heads, 4 * d, dropout=drop,
                                         batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.dec = nn.TransformerDecoder(dec, layers)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, Cin * K))
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.qry, std=0.02)

    def forward(self, x, pos=None):
        B, P = x.shape[0], x.shape[1]
        mem = self.enc(self.inp(x.reshape(B, P, -1)) + self.pos[None])
        q = self.qry[None].expand(B, -1, -1)
        h = self.dec(q, mem)
        return self.out(h).view(B, self.L, self.C, self.K)


class TransformerOrig(nn.Module):
    """Original Transformer baseline (Vaswani et al., 'Attention Is All
    You Need') - NOT the proposed query-based model.

    Faithful standard seq2seq Transformer:
      * sinusoidal (fixed) positional encoding, not learned
      * encoder: N=6 layers, 8 heads, d_model=512, ff=2048
      * decoder: masked causal self-attention + cross-attention to the
        encoder memory, N=6 layers
      * autoregressive decoding: frame t is fed back to predict frame t+1
    The UL history frames are the encoder input; the future DL frames are
    generated one at a time by the decoder.
    """

    def __init__(self, P, L, K, Cin, d=512, heads=8, layers=6,
                 ff=2048, drop=0.1):
        super().__init__()
        self.L, self.C, self.K, self.d = L, Cin, K, d
        self.inp = nn.Linear(Cin * K, d)
        self.tgt_emb = nn.Linear(Cin * K, d)
        self.register_buffer("pe", self._sinusoid(P + L, d), persistent=False)
        enc_layer = nn.TransformerEncoderLayer(d, heads, ff, dropout=drop,
                                               batch_first=True)
        dec_layer = nn.TransformerDecoderLayer(d, heads, ff, dropout=drop,
                                               batch_first=True)
        self.enc = nn.TransformerEncoder(enc_layer, layers)
        self.dec = nn.TransformerDecoder(dec_layer, layers)
        self.out = nn.Linear(d, Cin * K)
        self.bos = nn.Parameter(torch.zeros(1, 1, d))

    @staticmethod
    def _sinusoid(n, d):
        pos = torch.arange(n, dtype=torch.float32).unsqueeze(1)
        i = torch.arange(0, d, 2, dtype=torch.float32)
        ang = pos / (10000.0 ** (i / d))
        pe = torch.zeros(n, d)
        pe[:, 0::2] = torch.sin(ang)
        pe[:, 1::2] = torch.cos(ang)
        return pe

    def forward(self, x, pos=None, target=None):
        """target (optional): ground-truth frames for teacher forcing in
        training. At inference target=None => autoregressive decoding."""
        B = x.shape[0]
        src = self.inp(x.reshape(B, x.shape[1], -1)) + self.pe[:x.shape[1]]
        mem = self.enc(src)
        out = []
        prev = self.bos.expand(B, -1, -1)          # BOS for frame 1
        for t in range(self.L):
            tgt = prev + self.pe[x.shape[1] + t][None, None]
            h = self.dec(tgt, mem)[:, -1]
            frame = self.out(h).view(B, 1, self.C, self.K)
            out.append(frame)
            # teacher forcing: feed the true previous frame during training
            if target is not None:
                prev = self.tgt_emb(target[:, t].reshape(B, 1, -1))
            else:
                prev = self.tgt_emb(frame.reshape(B, 1, -1))
        return torch.cat(out, dim=1)


MODEL_NAMES = ["PKGFormer", "Transformer", "FNN", "KGNet", "CNN",
               "LSTM", "CNNLSTM", "GRU", "RNN"]
COLORS = {"PKGFormer": "tab:red", "Transformer": "tab:olive",
          "FNN": "tab:blue", "KGNet": "tab:cyan", "CNN": "tab:orange",
          "LSTM": "tab:green", "CNNLSTM": "tab:purple", "GRU": "tab:brown",
          "RNN": "tab:pink"}

_REGISTRY = {n: cls for n, cls in [
    ("PKGFormer", Transformer), ("Transformer", TransformerOrig),
    ("FNN", FNN), ("KGNet", KGNet), ("CNN", CNN), ("LSTM", LSTM),
    ("CNNLSTM", CNNLSTM), ("GRU", GRU), ("RNN", RNN)]}


def make_model(name, P, L, K, Cin):
    return _REGISTRY[name](P, L, K, Cin)
