__all__ = ["CNP", "AttnCNP"]

def __dir__():
    return __all__

import torch
import torch.nn as nn
import abc

from dmbn.modules.net_components import TargetTimeJoiner
from dmbn.modules.utils import TimeDistributed
from dmbn.modules.attention import get_masked_len, AttentionEncoder, AttentionDecoder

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
    def _td_(self, x, batch_len, target_times, target_batch_len):
        """
        Time Dependent operation, takes as input the TI one and generated the output by
        integrating the queried information.
        """
        pass
    
    def forward(self, x, batch_len, target_times, target_batch_len):
        return self._td_(self._ti_(x, batch_len), batch_len, target_times, target_batch_len)

class CNP(NPF):
    """
    In Conditional Neural Processes (CNP) the approximated representative element 
    of a Set is found as the center of mass of all the known elements of said set.
    """
    def __init__(self, input_size, output_size, time_joiner, time_encoder, batch_first=False, **kwargs):
        super().__init__(input_size, output_size, batch_first, **kwargs)
        self.time_joiner =  TimeDistributed(TargetTimeJoiner(time_joiner, time_encoder), batch_first=batch_first)

    def _ti_(self, x: torch.Tensor, batch_len):
        
        mask = get_masked_len(x, batch_len, self.batch_first).to(device=x.device)

        # print(f"[DEBUG]: {torch.count_nonzero(x, dim=2)} {mask[:,:,0]}") # sanity check

        return x.masked_fill(~mask, torch.nan).nanmean(dim=1)
    
    def _td_(self, x, _, t, target_batch_len):
        # the input will be one tensor per batch, the mean of all unimodal hidden repr for that
        # sequence
        #print(f'{x.shape=}, {batch_len=} {t.shape} {target_batch_len=}')
        out = self.time_joiner(t, target_batch_len, x)
        #print(f'{out.shape=}')
        #print(out[0,:,-1])
        return out


class AttnCNP(NPF):
    # Instead of simply averaging all the hidden representation for a single sequence in
    # a batch, perform a weighted sum, where the weights are dependent on both the 
    # query times (cross-attention) as well the other context points (self-attention)

    def __init__(self, input_size, output_size, batch_first = False, **kwargs):
        super().__init__(input_size, output_size, batch_first, **kwargs)

        self.encoder = AttentionEncoder(emb_dim=512, num_heads=8, dropout=0.2, conv_hidden_dim=1024, batch_first=batch_first)
        self.decoder = AttentionDecoder(emb_dim=512, num_heads=8, dropout=0.2, conv_hidden_dim=1024, batch_first=batch_first)

    
    def _ti_(self, x: torch.Tensor, batch_len):
        """Self-attention"""
        return self.encoder(x, batch_len)
    
    def _td_(self, x, batch_len, target_times, target_batch_len):
        """Cross Attention"""
        return self.decoder(x, target_times, batch_len, target_batch_len)