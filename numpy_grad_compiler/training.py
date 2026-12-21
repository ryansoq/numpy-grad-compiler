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
from .trace import dropout_masks, named_params, trace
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

    def __init__(self, model, batch, seq, vocab=None, dtype=np.float32, unweighted=False):
        """unweighted: a 4th input u (B, T) and a second output sum(u * CE),
        e.g. the plain mean CE for logging with u = 1 / n on the real tokens
        (no gradient; the GPU trainer tracks it per step without a download).
        Dropout in the model becomes extra inputs after these (its masks,
        see trace.dropout_masks); the trainers draw them each step."""
        self.model = model
        prev = ng.set_default_dtype(dtype)
        try:
            ids = np.zeros((batch, seq), np.int64)
            tg = np.zeros((batch, seq), np.int64)
            w = Tensor(np.ones((batch, seq), dtype))
            ex = [Tensor(np.ones((batch, seq), dtype))] if unweighted else []

            def step(ids, tg, w, u=None):
                if u is None:
                    return weighted_lm_loss(model(ids), tg, w)
                per_tok = ng.ops.cross_entropy_loss(model(ids), tg, reduction="none")
                return (per_tok * w).mean(), (per_tok * u).sum()
            self.graph = trace(step, [ids, tg, w] + ex, params=model)
        finally:
            ng.set_default_dtype(prev)
        self.n_inputs = 4 if unweighted else 3
        self.unweighted_id = self.graph.ir["outputs"][1] if unweighted else None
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

    def inputs(self, ids, targets, w, *extra, rng=None):
        """The graph's inputs: the given ones, then fresh dropout masks."""
        ins = [ids, targets, w, *extra]
        if len(ins) != self.n_inputs:
            raise ValueError(f"graph takes {self.n_inputs} inputs (+ dropout masks), got {len(ins)}")
        return ins + dropout_masks(self.ir, rng)

    def grads(self, ids, targets, w, values=None, masks=None):
        """(loss, {param: grad}) on the CPU from the training IR."""
        ins = [ids, targets, w] + (masks if masks is not None else dropout_masks(self.ir))
        out = run_reference(self.fused, values or self.graph.values, ins)
        return float(out[0]), dict(zip(self.param_order, out[1:]))

    def cpu_trainer(self, **hp):
        return CPUTrainer(self, **hp)

    def gpu_trainer(self, backend=None, profile=False, share=None, **hp):
        """share: a GPUTrainer of another TrainGraph of the same model (other
        batch / seq): one set of weights and one AdamW state for both."""
        from .opencl import OpenCLBackend
        from .train_device import TrainStep
        if share is not None:
            backend = backend or share.backend
        backend = backend or OpenCLBackend()
        track = [self.unweighted_id] if self.unweighted_id else []
        return GPUTrainer(TrainStep(backend, self.fused, self.graph.values,
                                    self.param_order, profile=profile,
                                    share=share.dev if share is not None else None,
                                    track=track, **_device_hp(hp)), self, backend)


def _device_hp(hp) -> dict:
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

    def step(self, ids, targets, w, lr=None, masks=None):
        values = dict(self.tg.graph.values)
        values.update({p: t.data for p, t in self.params.items()})
        loss, grads = self.tg.grads(ids, targets, w, values, masks)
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
    def __init__(self, dev, tg=None, backend=None):
        self.dev, self.tg, self.backend = dev, tg, backend

    @property
    def LOG(self):
        """Steps the device keeps in its loss ring between losses() calls
        (TrainStep.LOG); nami_train's EpochLosses drains every LOG // 2."""
        return self.dev.LOG

    def step(self, ids, targets, w, *extra, lr=None, masks=None):
        if self.tg is None:
            ins = [ids, targets, w, *extra] + list(masks or [])
        elif masks is None:
            ins = self.tg.inputs(ids, targets, w, *extra)
        else:
            ins = [ids, targets, w, *extra] + list(masks)
        self.dev.step(ins, lr)

    def losses(self):
        return self.dev.losses()

    def tracked(self):
        return self.dev.tracked()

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
    return float(d.to_host() if hasattr(d, "to_host") else d)  # pyright: ignore[reportAttributeAccessIssue]
