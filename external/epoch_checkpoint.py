# -*- coding: utf-8 -*-
"""Epoch-level checkpoints for Qlib's GRU/LSTM/ALSTM (_ts) models, so a killed run resumes instead of restarting.

attach(model, path) wraps train_epoch/test_epoch; Qlib's own fit loop (early stopping, best epoch) is untouched. After
each epoch the weights, optimizer, random states and that epoch's scores are saved. On resume the finished epochs are
replayed from the recorded scores, with the saved weights in place, and training goes on from the saved state. The
result is bit-identical to an uninterrupted run (test_epoch_checkpoint.py).
"""
from __future__ import annotations

import copy
import os
from pathlib import Path

import numpy as np
import torch


def _net(model):
    return next(getattr(model, k) for k in ("GRU_model", "LSTM_model", "ALSTM_model") if hasattr(model, k))


def attach(model, path) -> int:
    """returns the number of finished epochs that will be replayed"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    net, opt = _net(model), model.train_optimizer
    train_epoch, test_epoch = model.train_epoch, model.test_epoch
    st = {"scores": [], "best": -np.inf, "best_epoch": -1, "best_net": None}
    if path.exists():
        st = torch.load(path, weights_only=False)
    n_replay = len(st["scores"])
    pos = {"epoch": -1, "tests": []}

    def train(loader):
        pos["epoch"] += 1
        pos["tests"] = []
        e = pos["epoch"]
        if e >= n_replay:
            return train_epoch(loader)
        if e == st["best_epoch"]:
            net.load_state_dict(st["best_net"])
        if e == n_replay - 1:
            net.load_state_dict(st["net"])
            opt.load_state_dict(st["opt"])
            torch.set_rng_state(st["torch_rng"])
            np.random.set_state(st["np_rng"])

    def test(loader):
        e = pos["epoch"]
        if e < n_replay:                                    # fit calls test_epoch twice per epoch: train, valid
            out = st["scores"][e][len(pos["tests"])]
            pos["tests"].append(out)
            return out
        out = test_epoch(loader)
        pos["tests"].append(out)
        if len(pos["tests"]) == 2:
            st["scores"].append(list(pos["tests"]))
            if out[1] > st["best"]:
                st.update(best=out[1], best_epoch=e, best_net=copy.deepcopy(net.state_dict()))
            st.update(net=net.state_dict(), opt=opt.state_dict(), torch_rng=torch.get_rng_state(), np_rng=np.random.get_state())
            tmp = path.with_suffix(".tmp")
            with open(tmp, "wb") as f:
                torch.save(st, f)
                f.flush()
                os.fsync(f.fileno())
            tmp.replace(path)
        return out

    model.train_epoch, model.test_epoch = train, test
    return n_replay
