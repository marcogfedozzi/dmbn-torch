__all__ = ["FixedVM", "InferenceVM", "NullVM"]

def __dir__():
	return __all__

import torch
import torch.nn as nn
from typing import Dict, List, Union, Tuple, Optional
from collections import OrderedDict

import matplotlib.pyplot as plt
from functools import partial
from abc import ABC, abstractmethod

from dmbn.modules.masking import get_masked_len

class GenericVM(ABC, nn.Module):
	def __init__(self, capacity, emb_len, projector_sizes: Tuple[int, int], beta: float=1e-4, batch_first=True) -> None:
		super().__init__()

		self.projector = nn.Sequential(
			nn.Linear(
				in_features	=projector_sizes[0]+self.capacity, 
				out_features=projector_sizes[1]
			), 
			nn.ReLU()
		)

		self.emb_len = emb_len
		self.beta = self.register_buffer('beta', torch.as_tensor(beta)) # weight of the KDL term in the loss
		self.capacity = capacity # the dimensionality of the variational part, represents the capacity of the net
		self.batch_first = batch_first

	@abstractmethod
	def forward(self, e: List[torch.Tensor], batch_len) -> torch.Tensor:
		"""Returns the distribution generated with the given input"""
		# e shape [batch, time1+time2, emb_len]
		# shape [batch, 1, 2*capacity]
		pass #return  # multiple modalities

	@abstractmethod
	def sample(self, pz):
		"""NOTE: sample only once for every batch, to have coherent reconstructions"""
		# shape [batch, 1, capacity]
		pass

	def project(self, h, z):
		"""Projects into higher dimension for decoding"""
		# shape [batch, time, projector_sizes[1]]
		self.projector(torch.cat([h, z]), dim=-1)

	@abstractmethod
	def loss(self, pz):
		pass


class FixedVM(GenericVM):
	def forward(self, e: List[torch.Tensor], _) -> torch.Tensor:
		"""0 mean, 1 variance"""
		pz = torch.zeros((e.shape[0], 1, 2*self.capacity), dtype=e[0].dtype, device=e[0].device)
		pz[:,:,self.capacity:] = 1.0

		return pz
	
	def sample(self, pz) -> torch.Tensor:
		return torch.randn((pz.shape[0], 1, self.capacity))
	
	def loss(self, pz):
		return torch.as_tensor(0.0)
	

class InferenceVM(GenericVM):
	def __init__(self, capacity, emb_len, projector_sizes: Tuple[int, int], beta: float = 0.0001) -> None:
		super().__init__(capacity, emb_len, projector_sizes, beta)

		self.net = nn.Sequential(
			nn.Linear(emb_len, capacity),
			nn.ReLU()
		)

	def forward(self, e: List[torch.Tensor], batch_len) -> torch.Tensor:
		"""
		Find the representative element of the observation set as the mean one, then
		project it in order to find the distribution of z
		"""

		e = torch.cat(e, dim=1)
		mask = get_masked_len(e, batch_len, self.batch_first, full=True).to(device=e.device)

		e_mean = e.masked_fill(~mask, torch.nan).nanmean(dim=1, keepdim=True)

		pz = self.net(e_mean)

		return pz

	def sample(self, pz):
		mu = pz[:,:,:self.capacity]
		logvar = pz[:,:,self.capacity:]
		return torch.randn((pz.shape[0], 1, self.capacity)).mul(torch.exp(0.5*logvar)).add(mu)
	
	def loss(self, pz):
		"""Simplified KL Divergence Loss between a unitary normal distribution and a non-unitary one"""
		
		mu = pz[:,:,:self.capacity]
		logvar = pz[:,:,self.capacity:]

		return 0.5*self.beta * torch.sum(logvar.exp() - logvar - 1 + mu.pow(2)) 
	
class NullVM(GenericVM):
	"""Placeholder net to be used when no Variational representation is desired, without changing the code"""
	def forward(self, _, __) -> Optional[torch.Tensor]:
		return None
	def sample(self, _):
		return None
	def project(self, h, _):
		return h
	def loss(self, pz):
		return torch.as_tensor(0.0)