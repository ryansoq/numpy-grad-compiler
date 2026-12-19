"""v1 training: trace a training step, differentiate it, run it.

    step = TrainGraph(model, batch=8, seq=64)          # trace -> backward -> fuse
    ref  = step.cpu_trainer(lr=2e-3, weight_decay=0.02, max_norm=0.5)
    gpu  = step.gpu_trainer(lr=2e-3, weight_decay=0.02, max_norm=0.5)
    gpu.step(ids, targets, weights, lr=...)            # forward + backward + clip + AdamW

The loss is nami-lm's (train.py weighted_lm_loss, LM-01):
    loss = mean_bt(w_bt * cross_entropy(logits, targets, reduction="none")_bt)
with one weight per position. nami-lm gives one weight per sequence and uses
equal-length batches; a (B, 1) weight broadcast over T is the same numbers as
the (B, T) weight here, so pass np.repeat(w[:, None], T, 1). A shorter batch
can be padded to T with weight 0 on the padding (causal attention: padding
after a token never changes it) and the real weights scaled by T / L, which is
the same loss and the same gradients as a length-L batch.

CPU trainer (the reference): the training IR run with NumPy (autodiff.REF +
numpy-grad's forward ops), then numpy-grad's own clip_grad_norm_ and
nn.AdamW on Tensors: same bits as numpy-grad's trainer.
GPU trainer: train_device.TrainStep.
"""

from __future__ import annotations

import numpy as np

from ._ng import ng
from .autodiff import backward, run_reference
from .fuse import fuse
from .trace import named_params, trace
from .validate import validate

Tensor = ng.Tensor


def weighted_lm_loss(logits, targets, w):
    per_tok = ng.ops.cross_entropy_loss(logits, targets, reduction="none")
    if not isinstance(w, Tensor):
        w = Tensor(np.asarray(w))
    if per_tok.device == "cl" and w.device != "cl":      # numpy-grad's OpenCL trainer
        w = w.to("cl")
    return (per_tok * w).mean()


class TrainGraph:
    """The training IR of `model` for (batch, seq) token ids."""

    def __init__(self, model, batch, seq, vocab=None, dtype=np.float32):
        self.model = model
        prev = ng.set_default_dtype(dtype)
        try:
            ids = np.zeros((batch, seq), np.int64)
            tg = np.zeros((batch, seq), np.int64)
            w = Tensor(np.ones((batch, seq), dtype))

            def step(ids, tg, w):
                return weighted_lm_loss(model(ids), tg, w)
            self.graph = trace(step, [ids, tg, w], params=model)
        finally:
            ng.set_default_dtype(prev)
        validate(self.graph.ir)
        named = named_params(model)
        by_obj = {id(t): n for n, t in named.items()}
        # the order numpy-grad's optimizer walks them (Module.parameters())
        self.param_order = [by_obj[id(p)] for p in model.parameters() if id(p) in by_obj]
        traced = {p["id"] for p in self.graph.ir["params"]}
        self.param_order = [p for p in self.param_order if p in traced]
        self.ir = backward(self.graph.ir, wrt=self.param_order)
        validate(self.ir)
        self.fused = fuse(self.ir)
        validate(self.fused)
        self.batch, self.seq = batch, seq

    def grads(self, ids, targets, w, values=None):
        """(loss, {param: grad}) on the CPU from the training IR."""
        out = run_reference(self.fused, values or self.graph.values, [ids, targets, w])
        return float(out[0]), dict(zip(self.param_order, out[1:]))

    def cpu_trainer(self, **hp):
        return CPUTrainer(self, **hp)

    def gpu_trainer(self, backend=None, profile=False, **hp):
        from .opencl import OpenCLBackend
        from .train_device import TrainStep
        return GPUTrainer(TrainStep(backend or OpenCLBackend(), self.fused, self.graph.values,
                                    self.param_order, profile=profile, **_device_hp(hp)))


def _device_hp(hp):
    return dict(lr=hp.get("lr", 1e-3), betas=hp.get("betas", (0.9, 0.999)),
                eps=hp.get("eps", 1e-8), weight_decay=hp.get("weight_decay", 0.0),
                max_norm=hp.get("max_norm"))


class CPUTrainer:
    """The reference: compiled IR on the CPU + numpy-grad's clip and AdamW."""

    def __init__(self, tg, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0,
                 max_norm=None):
        self.tg = tg
        prev = ng.set_default_dtype(np.float32)
        try:
            self.params = {p: Tensor(np.array(tg.graph.values[p]), requires_grad=True)
                           for p in tg.param_order}
        finally:
            ng.set_default_dtype(prev)
        self.opt = ng.nn.AdamW([self.params[p] for p in tg.param_order], lr=lr, betas=betas,
                               eps=eps, weight_decay=weight_decay)
        self.max_norm = max_norm
        self.loss_log = []

    def step(self, ids, targets, w, lr=None):
        values = dict(self.tg.graph.values)
        values.update({p: t.data for p, t in self.params.items()})
        loss, grads = self.tg.grads(ids, targets, w, values)
        for p, t in self.params.items():
            t.grad = grads[p]
        if self.max_norm is not None:
            ng.nn.clip_grad_norm_(self.opt.params, self.max_norm)
        if lr is not None:
            self.opt.lr = lr
        self.opt.step()
        self.loss_log.append(loss)
        return loss

    def param_values(self):
        return {p: t.data for p, t in self.params.items()}


class GPUTrainer:
    def __init__(self, dev):
        self.dev = dev

    def step(self, ids, targets, w, lr=None):
        self.dev.step([ids, targets, w], lr)

    def losses(self):
        return self.dev.losses()

    def param_values(self):
        return self.dev.params()


# ------------------------------------------------------------------ the numpy-grad trainer
def numpy_grad_step(model, opt, ids, targets, w, max_norm=None, lr=None):
    """One step of nami-lm's loop with numpy-grad itself (the thing we compare against)."""
    opt.zero_grad()
    loss = weighted_lm_loss(model(ids), targets, Tensor(w))
    loss.backward()
    if max_norm is not None:
        ng.nn.clip_grad_norm_(model.parameters(), max_norm)
    if lr is not None:
        opt.lr = lr
    opt.step()
    d = loss.data
    return float(d.to_host() if hasattr(d, "to_host") else d)
