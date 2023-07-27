__all__ = ["VMEnsamble"]

def __dir__():
	return __all__

import torch
from torch import Tensor
import torch.nn as nn
from typing import List, Tuple

from functools import partial
from abc import ABC, abstractmethod

from dmbn.modules.masking import get_masked_len

from dmbn.modules.net_components import SetRepresenter, FrameEncoder
from dmbn.modules.utils import (
	GroupNormSequenceGenerator, DropoutSequenceGenerator
)

class GenericVM(ABC, nn.Module):
	def __init__(self, capacity, emb_len, projector: nn.Module, beta: float=1e-4, batch_first=True) -> None:
		super().__init__()
		#self.capacity = capacity
		capacity = torch.tensor([]) if capacity is None else capacity
		beta = torch.tensor([]) if beta is None else beta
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
	def sample(self, pz, n_samples=1):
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
	
	def sample(self, pz, n_samples=1) -> torch.Tensor:
		return torch.randn((pz.shape[0], n_samples, self.capacity), device=pz.device)
	
	def loss(self, pz):
		return torch.as_tensor(0.0)

class InferenceVM(GenericVM, ABC):
	def __init__(self, capacity, emb_len, projector: nn.Module, input_channels, beta: float = 0.0001, batch_first=True, hidden_len=256) -> None:
		super().__init__(capacity, emb_len, projector, beta, batch_first)

		self.net = nn.Sequential(
			nn.Linear(emb_len, hidden_len),
			nn.ReLU(),
			nn.Linear(hidden_len, 2*capacity)
		)
	


	def sample(self, pz, n_samples=1):
		mu = pz[:,:,:self.capacity]
		logvar = pz[:,:,self.capacity:]
		return torch.randn((pz.shape[0], n_samples, self.capacity), device=pz.device).mul(torch.exp(0.5*logvar)).add(mu)
	
	def loss(self, pz):
		"""Simplified KL Divergence Loss between a unitary normal distribution and a non-unitary one"""
		
		mu = pz[:,:,:self.capacity]
		logvar = pz[:,:,self.capacity:]

		return 0.5*self.beta * torch.sum(logvar.exp() - logvar - 1 + mu.pow(2))
	
	def warm(self):
		pass

	@abstractmethod
	def _prepare_input_(self, e, batch_len):
		pass

	def forward(self, e: List[torch.Tensor], batch_len) -> torch.Tensor:
		"""
		Find the representative element of the observation set as the mean one, then
		project it in order to find the distribution of z.
		Warn: the input e should be the set of *target* elements, as this net is used
		only at training time to model the dependency on the variational part.
		"""

		e = self._prepare_input_(e, batch_len)

		# e = torch.cat(e, dim=1)
		mask = get_masked_len(e, batch_len, self.batch_first, full=True).to(device=e.device)

		e_mean = e.masked_fill(~mask, torch.nan).nanmean(dim=1, keepdim=True)

		pz = self.net(e_mean)

		return pz


class DeepInferenceVM(InferenceVM):
	def __init__(self, capacity, emb_len, input_channels, projector: nn.Module, beta: float = 0.0001, batch_first=True, hidden_len=256) -> None:
		super().__init__(capacity, emb_len, input_channels, projector, beta, batch_first)

		self.input_channels = input_channels

		enc_conv_channels = (self.input_channels[0], 32, 64) # small net
		enc_pool_kernel_size = (8,8)
		enc_conv_kernel_size = (3,3)

		proj_size = enc_conv_channels[-1]
		pre_flattener = partial(nn.Conv2d, proj_size, proj_size, 2) # a sort of "learned average pooling", it's a 2x2 kernel on a 2x2 "image"
		
		# First version: predict only using image information
		self.encoder = SetRepresenter(
				FrameEncoder(
					f"variational-encoder",
					self.input_channels[0], emb_len,
					enc_conv_channels, enc_conv_kernel_size, enc_pool_kernel_size,
					conv_layer_params={"bias":False},
					pre_linear=(DropoutSequenceGenerator(2, enc_conv_channels[:-1]),),
					pre_activation=(GroupNormSequenceGenerator(enc_conv_channels[1:]),),
					proj_size=proj_size,
					pre_flattener=pre_flattener
				),
				batch_first=True
		)

		#enc_fcn_features = (self.input_sizes[0], 32, 64)
		#SetRepresenter(
		#module=JointEncoder(
		#	f"variational-encoder",
		#	self.input_size, self.embedding_size,
		#	enc_fcn_features, 
		#	linear_layer_params={"bias":False},
		#	pre_linear=(DropoutSequenceGenerator(0, enc_fcn_features[:-1]),),
		#	pre_activation=(BatchNormSequenceGenerator(1, enc_fcn_features[1:]),),
		#),
		#batch_first=True
		#)
	
	def _prepare_input_(self, e, batch_len):
		return self.encoder(e[0], batch_len)


class ShallowInferenceVM(InferenceVM):
	def __init__(self, capacity, emb_len, input_channels, projector: nn.Module, beta: float = 0.0001, batch_first=True, hidden_len=256) -> None:
		super().__init__(capacity, emb_len, input_channels, projector, beta, batch_first)
	
	def _prepare_input_(self, e, _):
		M, B, T, C = e.shape
		return e.permute(1,0,2,3).reshape(B, M*T, C)

	
class NullVM(GenericVM, Warmer):
	"""Placeholder net to be used when no Variational representation is desired, without changing the code"""
	def __init__(self, capacity, emb_len, projector, beta: float = 0.0001, batch_first=True) -> None:
		nn.Module.__init__(self)
		
		self.projector = projector
	
	def forward(self, e, __) -> torch.Tensor:
		return torch.empty((0,0),device=self.projector.parameters().__next__().device)
	def sample(self, _, n_samples=1):
		return torch.empty((0,n_samples,0),device=self.projector.parameters().__next__().device)
	def project(self, h, _):
		return self.projector(h)
	def loss(self, pz):
		return torch.as_tensor(0.0,device=self.projector.parameters().__next__().device)
	def warm(self):
		pass

# NOTE: the following class is not used anymore, but it's kept for future reference
# since the warmup is taken care entirely by the lr scheduler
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

		self.nets = nn.ModuleDict({'cold': cold_net, 'hot': hot_net})
	
	@property
	def temperature(self):
		return 'hot' if self.counter >= self.warmup else 'cold'
	
	def warm(self):
		self.counter += 1
	
	def forward(self, e: List[Tensor], batch_len) -> Tensor:
		return self.nets[self.temperature].forward(e, batch_len)
	def sample(self, pz, n_samples=1):
		return self.nets[self.temperature].sample(pz, n_samples)
	def project(self, h, z):
		return self.nets[self.temperature].project(h, z)
	def loss(self, pz):
		return self.nets[self.temperature].loss(pz)
	

# NOTE: the following class is not used anymore, but it's kept for future reference
# class WarmupInferenceVM(InferenceVM, Warmer):
# 	
# 	def _init_cold_linear_layer_(self):
# 		"""init the self.net last linear layer so that it outputs a tensor with 0 as the first half and 1 for the rest"""
# 		nn.init.zeros_(self.net[-1].weight.data)
# 		nn.init.zeros_(self.net[-1].bias.data)
# 	
# 	def _init_hot_linear_layer_(self):
# 		nn.init.normal_(self.net[-1].weight.data, mean=0.0, std=0.1)
# 		nn.init.uniform_(self.net[-1].bias.data, a=-0.1, 	b=0.1)
		

###################

class VMEnsamble(GenericVM):
	"""
	This module collects both the prior and the posterior variational models.

	The posterior model always receives the target elements as input, while the prior
	model receives the observed elements, unless no prior is requested.
	During training the posterior model is used, while the prior is used during validation.
	KL-divergence(prior||posterior) is used as a regularizer in the loss function,
	in order to keep the two distributions close.
	"""

	def __init__(self, capacity, emb_len,
			  	input_channels: Tuple[torch.Tensor],
				projector_sizes: Tuple[int, int],
				beta: float=1e-4, deep=False,
				batch_first=True,
				informed_prior=False,
				share_net_post_prior=False,
				valid_samples=1,
				wait=0, warmup=0,
				**kwargs) -> None:
		"""
		- informed_prior: if informed_prior is True, the prior learns to generate predictions to match the posterior,
		by only receiving the observed elements as input [1].
		- share_net_post_prior: if True, the posterior and the prior share the same network, otherwise they share only
		the architecture, but not the weights (iff informed_prior is True, otherwise they are different networks, see above)

		---
		
		[1] Denton, Emily, and Rob Fergus. "Stochastic video generation with a learned prior." 
			International conference on machine learning. PMLR, 2018.
		"""

		self.valid_samples = valid_samples
		self.wait = wait
		self.warmup = warmup
		
		if beta == None:
			projector = nn.Sequential(nn.Linear(*projector_sizes), nn.ReLU())
		else:
			projector = nn.Sequential(
				nn.Linear(
					in_features	=projector_sizes[0]+capacity, 
					out_features=projector_sizes[1]
				), 
				nn.ReLU()
			)
		
		super().__init__(capacity, emb_len, projector, beta, batch_first)


		if beta is None:
			net = NullVM(-1, -1, projector, batch_first=batch_first)
			_posterior, _prior = net, net
			self._loss_fn = {"posterior": lambda _,__,capacity,beta: torch.as_tensor(0), "prior": lambda _,__,capacity,beta: torch.as_tensor(0)}
		else:
			XInferenceVM = DeepInferenceVM if deep else ShallowInferenceVM
			_posterior = XInferenceVM(capacity, emb_len, projector, beta, batch_first, input_channels)
			self._loss_fn 	= {"posterior": KL_bi_loss if informed_prior else KL_uni_loss, "prior": KL_uni_loss}
			
			if informed_prior:
				if share_net_post_prior:
					_prior = _posterior
				else:
					_prior = XInferenceVM(capacity, emb_len, projector, beta, batch_first, input_channels)
			else: 
				_prior = FixedVM
		
		self.model = nn.ModuleDict(
			{	
				"posterior": 	_posterior,
    			"prior": 		_prior
			}
		)


		self.state2mode	= {
			"train": 		"posterior", 
			"validate": 	"prior", 
			"test": 		"prior",
			"predict": 		"prior",
			"sanity_check": "prior"
		}

		self.pinput_dict = {"posterior": None, "prior": None}

		self.pz = {"posterior": None, "prior": None}

		# function to get the input for the posterior/prior:
		# (encoded_obs, observation, target, tgt_lens, encode_fn)

		def _encode_targets_(tgt, tgt_lens, enc_fn):
			"""
			Terrible, we are calling the 'parent' module, would be better to already
			encode them in the parent module and pass them here, but that would cause extra overhead
			not necessary for all other cases
			"""

			with torch.no_grad():
				e = enc_fn(tgt, tgt_lens)
			
			return e

		if beta is None:
			# No variational net, return the encoded observations
			for k in self.pinput_dict.keys():
				self.pinput_dict[k] = lambda h_obs, _, __, ___, ____, _____ : (h_obs, -1)
		elif deep:
			self.pinput_dict["posterior"] =  lambda _, __, ___, tgt, tgt_lens, _____ : (list(tgt.values()), tgt_lens)
			self.pinput_dict["prior"] = lambda _, obs, obs_lens, __, ___, ____ : (list(obs.values(), obs_lens))
		else:
			self.pinput_dict["posterior"] = lambda _, __, ___, tgt, tgt_lens, enc_fn : (_encode_targets_(tgt, tgt_lens, enc_fn), tgt_lens)
			self.pinput_dict["prior"] = lambda h_obs, _, obs_lens, ___, ____, _____ : (h_obs, obs_lens)
		

	def forward(self, 
	     e: List[torch.Tensor], 
	     observation, obs_lens,
	     target, tgt_lens,
	     encoder_fn,
		 state="train") -> torch.Tensor:
		"""
		Returns the distribution generated with the given input.

		Both posterior and prior are generated, but only the one 
		corresponding to the given state is returned.
		 - e shape [batch, time1+time2, emb_len]
		 - shape [batch, 1, 2*capacity]
		"""

		_keys = ["posterior", "prior"] if state=="train" else ["prior",] # avoid posterior computation at validation/test time

		for mode in _keys:
			h, lens = self.pinput_dict[mode](e, observation, obs_lens, target, tgt_lens, encoder_fn)
			self.pz[mode] = self.model[mode].forward(h, lens)
		
		return self.pz[self.state2mode[state]]

	def sample(self, n_samples=None, state="train") -> torch.Tensor:
		"""
		Sample from the posterior at training time, from the prior at validation and test time
		NOTE: sample only once for every batch, to have coherent reconstructions
		return shape [batch, n_samples, capacity]
		"""

		n_samples = self.valid_samples if n_samples is None else n_samples

		mode = self.state2mode[state]
		return self.model[mode].sample(self.pz[mode], n_samples)

	def project(self, h, z, state="train"):
		"""Projects into higher dimension for decoding"""
		# shape [batch, time, projector_sizes[1]]

		mode = self.state2mode[state]
		
		return self.model[mode].project(h, z)

	def loss(self, state="train"):
		"""
		Returns KL_{div}(Posterior || Prior)
		"""

		# NOTE: if train return KL_div between posterior and prior;
		# if validation return either the same(although the target should not be visible)
		# or just the kldiv between the prior and the standard normal

		return self._loss_fn[self.state2mode[state]](
			self.pz["posterior"], self.pz["prior"],
			capacity=self.capacity, beta=self.beta
		)

def KL_uni_loss(pz_post, _, capacity, beta):
	"""Simplified KL Divergence Loss between a unitary normal distribution and a non-unitary one"""
	
	mu = pz_post[:,:capacity]
	logvar = pz_post[:,capacity:]

	return 0.5 * beta * torch.sum(logvar.exp() - logvar - 1 + mu.pow(2))

def KL_bi_loss(pz_post, pz_pre, capacity, beta):
	"""KL Divergence Loss between two non-unitary normal distributions"""

	mu_post 	= pz_post[:,:capacity]
	logvar_post = pz_post[:,capacity:]

	mu_pre 		= pz_pre[:,:capacity]
	logvar_pre 	= pz_pre[:,capacity:]

	_log_post_m_pre = logvar_post - logvar_pre

	return 0.5 * beta * torch.sum(
		- _log_post_m_pre
		+ (mu_pre - mu_post).pow(2) / logvar_pre.exp() 
		+ _log_post_m_pre.exp()
		- 1 
	)