from contextlib import contextmanager
import random, numpy as np, torch

class IsolatedRNG:

    def __init__(self, seed):
        self.python = random.Random(seed).getstate()
        self.numpy = np.random.RandomState(seed).get_state()
        self.torch = torch.Generator(device='cpu').manual_seed(seed).get_state()

    @contextmanager
    def use(self):
        outside = (random.getstate(), np.random.get_state(), torch.get_rng_state())
        random.setstate(self.python)
        np.random.set_state(self.numpy)
        torch.set_rng_state(self.torch)
        try:
            yield
        finally:
            (self.python, self.numpy, self.torch) = (random.getstate(), np.random.get_state(), torch.get_rng_state())
            random.setstate(outside[0])
            np.random.set_state(outside[1])
            torch.set_rng_state(outside[2])
