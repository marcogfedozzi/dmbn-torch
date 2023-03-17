__all__ = ["PerBatchTimePadding"] 

import torch
from torch.nn.utils.rnn import pad_sequence
## Collators ##

class PerBatchTimePadding():
    '''
    Returns a batch from a list of image sequences, possibly with different lengths (per-batch time-padding).
    '''

    def __init__(self, dict_labels=None, device="cpu"):
        self.d_l_ = dict_labels
        self.prep_ = self._prepare_dict_ if dict_labels else self._prepare_lists_
        self.device = device

    def __call__(self, batch):
        o_f = [item[0][0]   for item in batch]  # observed frames
        o_j = [item[0][1]   for item in batch]  # observed joints
        t_f = [item[1][0]   for item in batch]  # target frames
        t_j = [item[1][1]   for item in batch]  # target joints
        y   = [item[-1]     for item in batch]  # label

        o_lens = torch.as_tensor(list(len(x) for x in o_f)) # original length of each observation sequence before time-padding
        t_lens = torch.as_tensor(list(len(x) for x in t_f)) # original length of each target sequence before time-padding

        o_f = pad_sequence(o_f, batch_first=True).to(self.device)
        o_j = pad_sequence(o_j, batch_first=True).to(self.device)
        t_f = pad_sequence(t_f, batch_first=True).to(self.device)
        t_j = pad_sequence(t_j, batch_first=True).to(self.device)

        y = torch.as_tensor(y, dtype=torch.float32)
        return self.prep_((o_f, o_j), (t_f, t_j), y, o_lens, t_lens)

    def _prepare_lists_(self, o_, t_, y, o_lens, t_lens):
        return o_, t_, y, o_lens, t_lens
    
    def _prepare_dict_(self, o_, t_, y, o_lens, t_lens):
        return {k: v for k, v in zip(self.d_l_, o_)}, {k: v for k, v in zip(self.d_l_, t_)}, y, o_lens, t_lens
