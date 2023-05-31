__all__ = ["FixedVM", "InferenceVM", "NullVM", "get_variational_models"]

def __dir__():
	return __all__

import torch
from torch import Tensor
import torch.nn as nn
from typing import Any, Dict, List, Mapping, Union, Tuple, Optional
from collections import OrderedDict

import matplotlib.pyplot as plt
from functools import partial
from abc import ABC, abstractmethod

from dmbn.modules.masking import get_masked_len
from torch.nn.modules.module import Module

class GenericVM(ABC, nn.Module):
	def __init__(self, capacity, emb_len, projector: nn.Module, beta: float=1e-4, batch_first=True) -> None:
		super().__init__()
		#self.capacity = capacity
		self.register_buffer('capacity', torch.as_tensor(capacity)) # the dimensionality of the variational part, represents the capacity of the net

		#self.beta = beta
		self.register_buffer('beta', torch.as_tensor(beta)) # weight of the KDL term in the loss
		
		self.batch_first = batch_first
		self.emb_len = emb_len
		
		self.projector = projector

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
		return self.projector(torch.cat([h, z.expand(-1, h.shape[1], -1)], dim=-1))

	@abstractmethod
	def loss(self, pz):
		pass

class Warmer(ABC):
	@abstractmethod
	def warm():
		pass


class FixedVM(GenericVM):
	def forward(self, e: List[torch.Tensor], _) -> torch.Tensor:
		"""0 mean, 1 variance"""
		pz = torch.zeros((e[0].shape[0], 1, 2*self.capacity), dtype=e[0].dtype, device=e[0].device)
		pz[:,:,self.capacity:] = 1.0

		return pz
	
	def sample(self, pz) -> torch.Tensor:
		return torch.randn((pz.shape[0], 1, self.capacity), device=pz.device)
	
	def loss(self, pz):
		return torch.as_tensor(0.0)
	

class InferenceVM(GenericVM):
	def __init__(self, capacity, emb_len, projector: nn.Module, beta: float = 0.0001, batch_first=True) -> None:
		super().__init__(capacity, emb_len, projector, beta, batch_first)

		self.net = nn.Sequential(
			nn.Linear(emb_len, 2*capacity),
			nn.ReLU()
		)

	def _init_linear_layer_(self):
		self.net[0].weight.data.normal_(mean=0.0, std=0.1)
		self.net[0].bias.data.uniform_(from_=-0.1, to_=0.1)

	def forward(self, e: List[torch.Tensor], batch_len) -> torch.Tensor:
		"""
		Find the representative element of the observation set as the mean one, then
		project it in order to find the distribution of z.
		Warn: the input e should be the set of *target* elements, as this net is used
		only at training time to model the dependency on the variational part.
		"""

		e = torch.cat(e, dim=1)
		mask = get_masked_len(e, batch_len, self.batch_first, full=True).to(device=e.device)

		e_mean = e.masked_fill(~mask, torch.nan).nanmean(dim=1, keepdim=True)

		pz = self.net(e_mean)

		return pz

	def sample(self, pz):
		mu = pz[:,:,:self.capacity]
		logvar = pz[:,:,self.capacity:]
		return torch.randn((pz.shape[0], 1, self.capacity), device=pz.device).mul(torch.exp(0.5*logvar)).add(mu)
	
	def loss(self, pz):
		"""Simplified KL Divergence Loss between a unitary normal distribution and a non-unitary one"""
		
		mu = pz[:,:,:self.capacity]
		logvar = pz[:,:,self.capacity:]

		return 0.5*self.beta * torch.sum(logvar.exp() - logvar - 1 + mu.pow(2))
	
	def warm(self):
		pass
	
class NullVM(GenericVM, Warmer):
	"""Placeholder net to be used when no Variational representation is desired, without changing the code"""
	def __init__(self, capacity, emb_len, projector, beta: float = 0.0001, batch_first=True) -> None:
		nn.Module.__init__(self)
		
		self.projector = projector
	
	def forward(self, _, __) -> Optional[torch.Tensor]:
		return None
	def sample(self, _):
		return None
	def project(self, h, _):
		return self.projector(h)
	def loss(self, pz):
		return torch.as_tensor(0.0)
	def warm(self):
		pass

class WarmupWrapperVM(GenericVM, Warmer):
	"""
	A wrapper class that return the validation model (no training params beside the projector)
	while still cold (below `warmup` epochs) and the inference model (with learned posterior)
	afterwards.
	"""

	def __init__(self, warmup: int, cold_net: GenericVM, hot_net: GenericVM):
		nn.Module.__init__(self)


		self.warmup = warmup
		self.register_buffer('counter', torch.as_tensor(0, dtype=torch.int64))
		self.cold_net = cold_net
		self.hot_net = hot_net
		self.register_buffer('frozen', torch.as_tensor(self.counter < self.warmup))

		# TODO: modify this to have only a dict to which to point to
		self.net = None
		self._set_net_()
	
	def _set_net_(self):
		self.net = self.hot_net if self.hot else self.cold_net
	
	@property
	def hot(self):
		return self.counter >= self.warmup
	
	def warm(self):
		self.counter += 1
		if self.frozen and self.hot:
			self.frozen = False
			self._set_net_()
	
	def forward(self, e: List[Tensor], batch_len) -> Tensor:
		return self.net.forward(e, batch_len)
	def sample(self, pz):
		return self.net.sample(pz)
	def project(self, h, z):
		return self.net.project(h, z)
	def loss(self, pz):
		return self.net.loss(pz)

	def load_state_dict(self, state_dict: Mapping[str, Any], strict: bool = True):
		print(f"############\n\n{state_dict['net']}\n\n##########")
		state_dict['net'] = None
		super().load_state_dict(state_dict, strict)

		self.net = self.hot_net if self.hot else self.cold_net

		

###################

def  get_variational_models(capacity, emb_len, projector_sizes: Tuple[int, int], beta: float=1e-4, batch_first=True, warmup=0):
	projector = nn.Sequential(
		nn.Linear(
			in_features	=projector_sizes[0]+capacity, 
			out_features=projector_sizes[1]
		), 
		nn.ReLU()
	) # shared by the two nets

	inference_net 	= InferenceVM(capacity, emb_len, projector, beta, batch_first)
	validation_net 	= FixedVM(capacity, emb_len, projector, beta, batch_first)

	return WarmupWrapperVM(warmup, validation_net, inference_net), validation_net
	#return inference_net, validation_net