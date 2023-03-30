__all__ = ["CNP"]

def __dir__():
    return __all__

import torch
import torch.nn as nn
import abc

class NPF(nn.Module, abc.ABC):
    """
    Interface the implements the principles behind a specific 
    """

    def __init__(self, batch_first = False, **kwargs):
        super().__init__()
        self.batch_first = batch_first
        self.time_dim = 1 if batch_first else 0
        self.batch_dim = 1 - self.time_dim

    @abc.abstractmethod
    def forward(self, x, batch_len):
        pass
    
    def _get_masked_len_(self, x: torch.Tensor, batch_len) -> torch.masked.MaskedTensor:
        """
        Utility function to generate a mask that selects only the time samples that have been observed,
        ignoring the padding, for each time set in the batch.

        e.g. batch of size 2, padded time len of 4, embedding of shape [128] -> x.shape: [2,4,128] (if batch_first)
        Let's assume that the first sequence in the batch had 4 elements observedm but the second only had 2, with the
        trailing 2 being padded for batching := batch_len = [4, 2]

        the mask will have shape [2, 4, 128] will then hold:
        [
            [[True, True, ...][True, True, ...][True, True, ...][True, True, ...]]
            [[True, True, ...][True, True, ...][False, False, ...][False, False, ...]]
        ]
        """

        viewdim_ = 2*self.time_dim -1 # if batch_first view(1, -1, ...) else view(-1, 1, ...)
        mask =  torch.arange(x.shape[self.time_dim]).view(viewdim_, -viewdim_, *(1,)*(x.dim()-2)).expand_as(x) \
            < \
                torch.as_tensor(batch_len).view(-viewdim_, viewdim_, *(1,)*(x.dim()-2)).expand_as(x)
        
        return mask.requires_grad_(False)
        

class CNP(NPF):
    """
    In Conditional Neural Processes (CNP) the approximated representative element 
    of a Set is found as the center of mass of all the known elements of said set.
    """

    def forward(self, x: torch.Tensor, batch_len):
        
        mask = self._get_masked_len_(x, batch_len).to(device=x.device)

        return x.masked_fill(~mask, torch.nan).nanmean(dim=1)

        # NOTE: masked tensors are interesting but using one here only to compute the mean
        # adds unnecessary overhead (~5 times slower). Things might change once masked
        # tensors will get stable and will be handled by nn.Modules
        # return torch.masked.as_masked_tensor(x, mask).mean(dim=self.time_dim).to_dense()

class AttnNP(NPF):
    # Instead of simply averaging all the hidden representation for a single sequence in
    # a batch, perform a weighted sum, where the weights are dependent on both the 
    # query times (cross-attention) as well the other context points (self-attention)

    # WARN: cross attention requires to modify the TimeJoiner (TimeAdd)
    # e.g. might use TimeConcat (after projecting t and x to the same space)
    # and here split them again
    # (we don't need to operate on all queried times together, as the attention on the keys is
    # independent of that given to other queries)

    def __init__(self, batch_first = False, is_self_attention = True, **kwargs):
        super().__init__(batch_first, **kwargs)
        self.is_self_attention = is_self_attention

    
    def forward(self, x: torch.Tensor, batch_len):
        mask = self._get_masked_len_(x, batch_len).to(device=x.device)

        x_ = x.masked_fill(~mask, torch.nan)

        # TODO:
        # [ ] split x and t assuming they are concatenated on the last dimension
        # [ ] use the nn.MultiHeadAttention layer for both self and cross attentionh

        return super().forward(x, batch_len)