"""How much memory the tensors take that some code makes."""

import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_iter


class Ledger(TorchDispatchMode):
    """`now` is what is in use of the tensors made within, in bytes, and `most` the largest that it has been."""

    def __init__(self):
        super().__init__()
        self.now = self.most = 0
        self.sizes: dict[int, int] = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self._note((args, kwargs), new=False)  # made elsewhere, unless it is known
        made = func(*args, **(kwargs or {}))
        self._note(made, new=True)
        return made

    def _note(self, tensors, new: bool) -> None:
        for tensor in tree_iter(tensors):
            if isinstance(tensor, torch.Tensor) and (key := (storage := tensor.untyped_storage())._cdata) not in self.sizes:
                self.sizes[key] = storage.nbytes() * new
                self.now += self.sizes[key]
                self.most = max(self.most, self.now)
                weakref.finalize(storage, self._freed, key)

    def _freed(self, key: int) -> None:
        self.now -= self.sizes.pop(key)
