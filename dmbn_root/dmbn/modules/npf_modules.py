__all__ = ["CNP", "AttnCNP"]

def __dir__():
    return __all__

import torch
import torch.nn as nn
import abc

from dmbn.modules.net_components import TargetTimeJoiner, TimeEncoder
from dmbn.modules.utils import TimeDistributed
from dmbn.modules.masking import get_masked_len, mask_crosspad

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
        
        mask = get_masked_len(x, batch_len, self.batch_first, full=True).to(device=x.device)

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

    def __init__(self, input_size, output_size, time_encoder: TimeEncoder, batch_first = False, 
                 **kwargs):
        super().__init__(input_size, output_size, batch_first, **kwargs)

        #self.encoder = AttentionEncoder(emb_dim=input_size, num_heads=8, dropout=0.2, conv_hidden_dim=512, batch_first=batch_first)
        #self.decoder = AttentionDecoder(emb_dim=input_size, num_heads=8, dropout=0.2, conv_hidden_dim=512, batch_first=batch_first)
        self.time_encoder = time_encoder
        self.transformer = nn.Transformer(d_model=input_size,
                                          nhead=kwargs.get('nhead', 8), 
                                          num_encoder_layers=kwargs.get('num_encoder_layers', 1), 
                                          num_decoder_layers=kwargs.get('num_decoder_layers', 1),
                                          dim_feedforward=kwargs.get('dim_feedforward', 512),
                                          dropout=kwargs.get('dropout', 0.1),
                                          batch_first=batch_first)

    
    def _ti_(self, x: torch.Tensor, batch_len):
        """Self-attention"""
        return x
        # return self.encoder(x, batch_len)
    
    def _td_(self, x, batch_len, target_times, target_batch_len):
        """Cross Attention"""
        target_times = torch.atleast_3d(target_times)
        target_times = self.time_encoder(target_times) # time has to have same dimension as x

        x_mask, t_mask, mem_mask, x_key_pad_mask, t_key_pad_mask = self._get_masks_(x, batch_len, target_times, target_batch_len)

        out = self.transformer(
            x, target_times,
            src_mask=x_mask, 
            tgt_mask=t_mask,
            memory_mask=mem_mask, 
            src_key_padding_mask=x_key_pad_mask, 
            tgt_key_padding_mask=t_key_pad_mask,
            memory_key_padding_mask=x_key_pad_mask
        )
        return out
    
    def _get_masks_(self, x, batch_len, t, t_batch_len):
        x_key_pad_mask = ~get_masked_len(x, batch_len, self.batch_first).to(device=x.device, dtype=torch.bool)
        t_key_pad_mask = ~get_masked_len(t, t_batch_len, self.batch_first).to(device=x.device, dtype=torch.bool)

        # x_mask      = mask_crosspad(x_key_pad_mask, x_key_pad_mask)
        # t_mask      = mask_crosspad(t_key_pad_mask, t_key_pad_mask)
        # mem_mask    = mask_crosspad(t_key_pad_mask, x_key_pad_mask)
        # NOTE: no causality constraint at the moment (as it's not an autoregressive AE)
        # modify these masks in the future if needed
        # NOTE: by specifying the key_padding masks we are already informing each
        # token to not look at the padding ones, By further specifying the masks
        # above we would also force the tokens corresponding to padding to 
        # not attend to any other token -> this is redundant, as they won't
        # be observed by other submodules (their position being specified as padding),
        # so whatever their value won't matter.

        # x_mask      = torch.zeros((x.shape[1], x.shape[1]), dtype=torch.bool, device=x.device, requires_grad=False)
        # t_mask      = torch.zeros((t.shape[1], t.shape[1]), dtype=torch.bool, device=x.device, requires_grad=False)
        # mem_mask    = torch.zeros((t.shape[1], x.shape[1]), dtype=torch.bool, device=x.device, requires_grad=False)

        x_mask = None
        t_mask = None
        mem_mask = None
        # x_mask = x_mask.repeat_interleave(self.num_heads, 0)
        # t_mask = t_mask.repeat_interleave(self.num_heads, 0)
        # mem_mask = mem_mask.repeat_interleave(self.num_heads, 0)

        #x_mask, t_mask, mem_mask = None, None, None

        return x_mask, t_mask, mem_mask, x_key_pad_mask, t_key_pad_mask