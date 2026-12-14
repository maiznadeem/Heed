"""The FUSE student network: a small temporal transformer over a strip of per-frame tokens (the module the fold models were
trained with; build() is unchanged from the training code, only this docstring is new).

build(torch, D, F, K, frames) -> nn.Module; forward(x [N, F, D] float, ok [N, F] bool) -> logits [N, K].
Per frame: h_t = Linear(LayerNorm(x_t)) + Linear(LayerNorm(x_t - x_mid)) (the change from the strip's middle frame) + a
frame-position embedding; a CLS token + 2 pre-norm transformer encoder layers (4 heads, width 128, feed-forward 256, dropout
0.2); missing frames (ok False) are masked out of attention; the head reads the CLS token. `frames` picks the tiles used
(all F for the temporal model). FUSE uses D = 5189, F = 9, K = 7."""


def build(torch, D, F, K, frames):
    nn = torch.nn

    class Student(nn.Module):
        def __init__(self):
            super().__init__()
            self.frames = frames
            H = 128; self.mid = F // 2
            self.norm = nn.LayerNorm(D); self.proj = nn.Linear(D, H); self.dnorm = nn.LayerNorm(D); self.dproj = nn.Linear(D, H)
            self.pos = nn.Parameter(torch.randn(1, F, H) * 0.02); self.cls = nn.Parameter(torch.zeros(1, 1, H)); self.drop = nn.Dropout(0.2)
            layer = nn.TransformerEncoderLayer(H, 4, 2 * H, 0.2, batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False); self.head = nn.Linear(H, K)

        def forward(self, x, ok):
            x = x.float(); d = x - x[:, self.mid:self.mid + 1]
            x, d, ok = x[:, self.frames], d[:, self.frames], ok[:, self.frames]
            h = self.drop(self.proj(self.norm(x)) + self.dproj(self.dnorm(d))) + self.pos[:, self.frames]
            h = torch.cat([self.cls.expand(len(h), -1, -1), h], 1)
            pad = torch.cat([torch.zeros(len(h), 1, dtype=torch.bool, device=h.device), ~ok], 1)
            return self.head(self.enc(h, src_key_padding_mask=pad)[:, 0])
    return Student()
