__all__ = ["PerBatchTimePadding"] 

import torch
from torch.nn.utils.rnn import pad_sequence

from typing import Tuple, Union, Dict, List
## Collators ##

class PerBatchTimePadding():
    '''
    Returns a batch from a list of image sequences, possibly with different lengths (per-batch time-padding).
    '''

    def __init__(self, dict_labels=None, device="cpu", mm_time_mode="same"):
        self.d_l_ = dict_labels
        self.prep_ = self._prep_data_dict_ if dict_labels else self._prep_data_tuple_
        self.device = device

        self.mm_time_mode = mm_time_mode

        if self.mm_time_mode != "same": raise NotImplementedError("At the moment the observation and query times are only considered equal and" + 
                                                    "one of the modality-specific time sequence is returned.")
        
        self.mm_time_prep_ = self._mm_time_processing_same_ if self.mm_time_mode == "same" else None

    def __call__(self, batch):
        o_f         = [item[0][0]   for item in batch]  # observed frames
        o_j         = [item[0][1]   for item in batch]  # observed joints
        t_f         = [item[1][0]   for item in batch]  # target frames
        t_j         = [item[1][1]   for item in batch]  # target joints

        o_f_times   = [item[2][0]   for item in batch]  # observed frames times
        o_j_times   = [item[2][1]   for item in batch]  # observed joints times
        t_f_times   = [item[3][0]   for item in batch]  # target frames times
        t_j_times   = [item[3][1]   for item in batch]  # target joints times

        y           = [item[-1]     for item in batch]  # label

        o_lens = torch.as_tensor(list(len(x) for x in o_f))
        #[
        #    torch.as_tensor(list(len(x) for x in o_f)),
        #    torch.as_tensor(list(len(x) for x in o_j))
        #    ] # original length of each observation sequence before time-padding
        t_lens = torch.as_tensor(list(len(x) for x in t_f))
        # [
        #     torch.as_tensor(list(len(x) for x in t_f)),
        #     torch.as_tensor(list(len(x) for x in t_j))
        # ]

        o_f = pad_sequence(o_f, batch_first=True).to(self.device)
        o_j = pad_sequence(o_j, batch_first=True).to(self.device)
        t_f = pad_sequence(t_f, batch_first=True).to(self.device)
        t_j = pad_sequence(t_j, batch_first=True).to(self.device)

        o_f_times = pad_sequence(o_f_times, batch_first=True).to(self.device)
        o_j_times = pad_sequence(o_j_times, batch_first=True).to(self.device)
        t_f_times = pad_sequence(t_f_times, batch_first=True).to(self.device)
        t_j_times = pad_sequence(t_j_times, batch_first=True).to(self.device)

        y = torch.as_tensor(y, dtype=torch.float32)

        batch = {
            'observation':  self.prep_((o_f, o_j)),
            'target':       self.prep_((t_f, t_j)),
            'obs_times':    self.mm_time_prep_(self.prep_((o_f_times, o_j_times))),
            'tgt_times':    self.mm_time_prep_(self.prep_((t_f_times, t_j_times))),
            'obs_lens':     o_lens,
            'tgt_lens':     t_lens,
            'label':        y
        }

        return batch

    def _prep_data_tuple_(self, tup: tuple):
        return tup

    def _prep_data_dict_(self, tup: tuple):
        return {k: v for k, v in zip(self.d_l_, tup)}
    

    def _mm_time_processing_same_(self, times: Union[Dict[str, torch.Tensor], List[torch.Tensor]]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Consider the modalities to have been observed at the same time instants.
        """
        
        return list(times.values())[0] if isinstance(times, dict) else times[0]


    def _mm_time_processing_intersect_(self, times: Union[Dict[str, torch.Tensor], List[torch.Tensor]]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Return only the times in common across the modalities
        # See: https://discuss.pytorch.org/t/intersection-between-to-vectors-tensors/50364/10
        
        """
        raise NotImplementedError("All modalities are assumed to be observed at the same instants for now")
    
        return None
