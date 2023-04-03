__all__ = ["CNP"]

def __dir__():
    return __all__

import torch
import torch.nn as nn
import abc

from dmbn.modules.net_components import TimeAdd, ProjectorTimeEncoder, TargetTimeJoiner
from dmbn.modules.utils import TimeDistributed

class NPF(nn.Module, abc.ABC):
    """
    Interface the implements the principles behind a specific 
    """

    def __init__(self, input_size, output_size, batch_first = False, **kwargs):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.batch_first = batch_first
        self.time_dim = 1 if batch_first else 0
        self.batch_dim = 1 - self.time_dim

    @abc.abstractmethod
    def _ti_(self, x, batch_len):
        """
        Time Independent operation, merges unimodal representations into one or more per batch
        without looking at the query
        """
        pass
    @abc.abstractmethod
    def _td_(self, x, target_times):
        """
        Time Dependent operation, takes as input the TI one and generated the output by
        integrating the queried information.
        """
        pass
    
    def forward(self, x, batch_len, target_times):
        return self._td_(self._ti_(x, batch_len), batch_len, target_times)


    def _get_masked_len_(self, x: torch.Tensor, batch_len) -> torch.Tensor:
        """
        Utility function to generate a mask that selects only the time samples that have been observed,
        ignoring the padding, for each time set in the batch.

        e.g. batch of size 2, padded time len of 4, embedding of shape [128] -> x.shape: [2,4,128] (if batch_first)
        Let's assume that the first sequence in the batch had 4 elements observed but the second only had 2, with the
        trailing 2 being padded for batching := batch_len = [4, 2]

        the mask will have shape [2, 4, 128] will then hold:
        [
            [[True, True, ...][True, True, ...][True, True, ...][True, True, ...]]
            [[True, True, ...][True, True, ...][False, False, ...][False, False, ...]]
        ]
        """

        viewdim_ = 2*self.time_dim -1 # if batch_first view(1, -1, ...) else view(-1, 1, ...)
        max_t = x.shape[self.time_dim]
        t_1_ = torch.arange(max_t).view(viewdim_, -viewdim_, *(1,)*(x.dim()-2)).expand_as(x)
        t_2_ = torch.as_tensor(batch_len).view(-viewdim_, viewdim_, *(1,)*(x.dim()-2)).expand_as(x)
        mask_1 =   t_1_ < t_2_
        mask_2 =  torch.logical_and(t_1_ >= max_t//2, t_1_ < max_t//2 + t_2_)
        mask = torch.logical_or(mask_1, mask_2)
        return mask.requires_grad_(False)
        

class CNP(NPF):
    """
    In Conditional Neural Processes (CNP) the approximated representative element 
    of a Set is found as the center of mass of all the known elements of said set.
    """
    def __init__(self, input_size, output_size, time_joiner, time_encoder, batch_first=False, **kwargs):
        super().__init__(input_size, output_size, batch_first, **kwargs)
        self.time_joiner = TimeDistributed(TargetTimeJoiner(time_joiner, time_encoder), batch_first=batch_first)

    def _ti_(self, x: torch.Tensor, batch_len):
        
        mask = self._get_masked_len_(x, batch_len).to(device=x.device)

        # print(f"[DEBUG]: {torch.count_nonzero(x, dim=2)} {mask[:,:,0]}") # sanity check

        return x.masked_fill(~mask, torch.nan).nanmean(dim=1)

        # NOTE: masked tensors are interesting but using one here only to compute the mean
        # adds unnecessary overhead (~5 times slower). Things might change once masked
        # tensors will get stable and will be handled by nn.Modules
        # return torch.masked.as_masked_tensor(x, mask).mean(dim=self.time_dim).to_dense()
    
    def _td_(self, x, batch_len, t):
        # the input will be one tensor per batch, the mean of all unimodal hidden repr for that
        # sequence
        return self.time_joiner(x.unsqueeze(1), batch_len, t)



class AttnNP(NPF):
    # Instead of simply averaging all the hidden representation for a single sequence in
    # a batch, perform a weighted sum, where the weights are dependent on both the 
    # query times (cross-attention) as well the other context points (self-attention)

    class SelfAttention(nn.Module):
        def __init__(self, emb_dim=512, num_heads=8, dropout=0.0, batch_first=False) -> None:
            super().__init__()
            self.num_heads  = num_heads
            self.mha        = nn.MultiheadAttention(emb_dim, num_heads, dropout, batch_first)
            self.lnr        = nn.LayerNorm(normalized_shape=emb_dim)

        def forward(self, x, mask):
            key_mask = mask # [batch,sequence]
            m_ = mask.unsqueeze(1).to(dtype=torch.uint8)
            attn_mask = (m_.transpose(1,2) @ m_).repeat_interleave(self.num_heads, 0)
            # Add
            x += self.mha(x,x,x, key_padding_mask=key_mask, attn_mask=attn_mask)
            # LayerNorm
            x = self.lnr(x)
            return x
    
    class CrossAttention(nn.Module):
        def __init__(self, emb_dim=512, num_heads=8, dropout=0.0, batch_first=False) -> None:
            super().__init__()
            self.num_heads  = num_heads
            self.mha        = nn.MultiheadAttention(emb_dim, num_heads, dropout, batch_first)
            self.lnr        = nn.LayerNorm(normalized_shape=emb_dim)


    #####

    def __init__(self, input_size, output_size, batch_first = False, **kwargs):
        super().__init__(input_size, output_size, batch_first, **kwargs)
        self.self_attention = self.SelfAttention(batch_first=batch_first)

    
    def _ti_(self, x: torch.Tensor, batch_len):
        """Self-attention"""
        mask = ~self._get_masked_len_(x, batch_len).to(device=x.device)[:,:,0]

        return self.self_attention(x, mask)