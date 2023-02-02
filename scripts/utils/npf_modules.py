import torch
import torchvision
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import abc

class NPF(nn.Module, abc.ABC):
    """
    Interface the implements the principles behind a specific 
    """

    def __init__(self, batch_first = False, **kwargs):
        super().__init__()
        self.batch_first = batch_first
        self.time_dim = 1 if batch_first else 0

    @abc.abstractmethod
    def forward(self, x, batch_len):
        pass 

class CNP(NPF):
    """
    In Conditional Neural Processes (CNP) the approximated representative element 
    of a Set is found as the center of mass of all the known elements of said set.
    """

    def forward(self, x, batch_len):
        # TODO: take the input in the shape of
        # [Batch, Time, *(dimensions)], where Dimensions can be 1 (joints) or 3 (frames) dimensional
        # and generate an output in the shape
        # [Batch, *(dimensions)]
        # where the input has been averaged element-wise over the time dimension
        mask = torch.zeros_like(x, requires_grad=False)

        mask = torch.arange(x.shape[self.time_dim]).unsqueeze(0).expand_as(x1) < lens.unsqueeze(1).expand_as(x1)
        
        return torch.masked.as_masked_tensor(x, mask).mean(dim=self.time_dim).to_dense()