"""Interrupted-and-resumed training must equal uninterrupted training exactly (Qlib GRU/LSTM/ALSTM, small random data)."""
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from qlib.contrib.model.pytorch_alstm_ts import ALSTM
from qlib.contrib.model.pytorch_gru_ts import GRU
from qlib.contrib.model.pytorch_lstm_ts import LSTM

import epoch_checkpoint


class Seg:
    empty = False
    def __init__(self, n, s):
        r = np.random.RandomState(s)
        self.x = r.randn(n, 5, 7).astype("float32")
        self.x[:, -1, -1] += 0.3 * self.x[:, -1, 0]
    def config(self, **k): pass
    def __len__(self): return len(self.x)
    def __getitem__(self, i): return self.x[i]


class DS:
    def prepare(self, name, *a, **k): return Seg(600, 1) if name == "train" else Seg(200, 2)


def run(cls, ck=None, die_at=None):
    m = cls(d_feat=6, hidden_size=8, num_layers=2, dropout=0.2, n_epochs=40, lr=1e-2, early_stop=5, batch_size=50,
            metric="loss", loss="mse", n_jobs=2, GPU=0, seed=3)
    n = epoch_checkpoint.attach(m, ck) if ck else 0
    if die_at is not None:
        inner, c = m.train_epoch, [0]
        def t(l):
            c[0] += 1
            if c[0] == die_at + 1: raise KeyboardInterrupt
            inner(l)
        m.train_epoch = t
    ev = {}
    try:
        m.fit(DS(), evals_result=ev, save_path=tempfile.mktemp())
    except KeyboardInterrupt:
        return None
    return ev, {k: v.clone() for k, v in epoch_checkpoint._net(m).state_dict().items()}, n


for cls in (GRU, LSTM, ALSTM):
    ev0, p0, _ = run(cls)
    N = len(ev0["valid"]); best = int(np.argmax(ev0["valid"]))
    for stops in ([1], [best + 1], [best + 3], [2, N - 1]):
        with tempfile.TemporaryDirectory() as d:
            ck = Path(d) / "c.pt"
            for s in stops:
                assert run(cls, ck, s) is None
            ev, p, n = run(cls, ck)
            assert n == stops[-1] and ev == ev0 and all(torch.equal(p[k], p0[k]) for k in p0), (cls, stops)
    print(cls.__name__, "ok: epochs", N, "best", best)
