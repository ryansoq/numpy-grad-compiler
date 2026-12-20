"""nami_train's per-epoch loss read-back, without a GPU.

The device keeps the last TrainStep.LOG (4096) step losses in a ring; an
epoch with more steps than that used to crash at the end of epoch 0 with
"tracked 4096 losses for 8374 steps" (the nami-lm stage-0 corpus). FakeRing
copies TrainStep.losses()/tracked()'s ring semantics on the host.

nami_train hands EpochLosses a training.GPUTrainer (the wrapper returned by
TrainGraph.gpu_trainer), not a TrainStep: the 2026-12-21 nightly crashed with
"'GPUTrainer' object has no attribute 'LOG'" because these tests only ever
passed the TrainStep-like FakeRing. So the tests go through the real wrapper."""

import unittest

from numpy_grad_compiler.nami_train import EpochLosses
from numpy_grad_compiler.train_device import TrainStep
from numpy_grad_compiler.training import GPUTrainer


class FakeRing:
    """TrainStep's loss/tracked ring (train_device.TrainStep.losses) on the host."""
    LOG = TrainStep.LOG

    def __init__(self):
        self.state = {"t": 0, "read_t": 0}
        self.ring = [None] * self.LOG
        self.reads = 0

    def step(self, ins=None, lr=None):
        t = self.state["t"]
        self.ring[t % self.LOG] = float(t)       # the step's loss is its index
        self.state["t"] = t + 1

    def losses(self):
        self.reads += 1
        n, start = self.state["t"], self.state["read_t"]
        self.state["read_t"] = n
        start = max(start, n - self.LOG)
        out = [self.ring[i % self.LOG] for i in range(start, n)]
        self.state["tracked"] = [[v] for v in out]
        return out

    def tracked(self):
        return self.state.get("tracked", [])


def run_epochs(dev, steps_per_epoch, epochs=2):
    """nami_train's loop: EpochLosses over the GPUTrainer wrapping the device."""
    trainer = GPUTrainer(dev)
    out = []
    for _ in range(epochs):
        log = EpochLosses(trainer)
        for _ in range(steps_per_epoch):
            trainer.step(None, None, None)
            log.stepped()
        out.append(log.done(steps_per_epoch))
    return out


class TestEpochLosses(unittest.TestCase):
    def test_fake_ring_reproduces_the_bug(self):
        dev = FakeRing()
        for _ in range(8374):
            dev.step()
        dev.losses()
        self.assertEqual(len(dev.tracked()), dev.LOG)    # one read drops 4278 steps

    def test_epoch_longer_than_ring(self):
        """8374 steps/epoch (stage-0 corpus): every step's loss, in order, both epochs."""
        dev = FakeRing()
        n = 8374
        ep0, ep1 = run_epochs(dev, n)
        self.assertEqual(ep0, [float(i) for i in range(n)])
        self.assertEqual(ep1, [float(i) for i in range(n, 2 * n)])

    def test_short_epoch_reads_once(self):
        """341 steps/epoch (the current nightly): one read per epoch, as before."""
        dev = FakeRing()
        ep0, ep1 = run_epochs(dev, 341)
        self.assertEqual(ep1, [float(i) for i in range(341, 682)])
        self.assertEqual(dev.reads, 2)

    def test_boundaries(self):
        for n in (1, dev_log := TrainStep.LOG, dev_log - 1, dev_log + 1,
                  dev_log // 2, dev_log // 2 + 1, 2 * dev_log, 3 * dev_log + 7):
            dev = FakeRing()
            ep0, ep1 = run_epochs(dev, n)
            self.assertEqual(ep1, [float(i) for i in range(n, 2 * n)], n)

    def test_real_gpu_trainer_wrapper(self):
        """Regression (nightly 2026-12-21): EpochLosses(GPUTrainer) must not
        raise AttributeError, and must drain at TrainStep.LOG // 2."""
        trainer = GPUTrainer(FakeRing())
        self.assertEqual(trainer.LOG, TrainStep.LOG)
        log = EpochLosses(trainer)
        self.assertEqual(log.every, TrainStep.LOG // 2)

    def test_count_mismatch_still_raises(self):
        dev = FakeRing()
        log = EpochLosses(GPUTrainer(dev))
        dev.step()
        log.stepped()
        with self.assertRaises(RuntimeError):
            log.done(2)


if __name__ == "__main__":
    unittest.main()
