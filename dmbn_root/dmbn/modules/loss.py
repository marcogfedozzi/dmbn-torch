__all__ = ["DMBNLoss"]

import torch
from torch import Tensor
from torch.special import i0e
import torch.nn as nn

from dmbn.modules.contextualizers import EmptyContextualizer, TimeContextualizer, TimeContextualizer_Reproject
from dmbn.modules.pretrained_utils import PretrainedModelDispatcher
	
from dmbn.modules.utils import (
	reshape_padded_td, expand_time_indexes,
)
import dmbn.typing.joints 			as DTJ
import dmbn.typing.frames 			as DTF
import dmbn.typing.modalities 	as DTM

from typing import Dict

import lpips

class WrapGaussianNLLLoss(nn.GaussianNLLLoss):
	def forward(self, input: DTM.IStochasticModalities, target: torch.Tensor) -> torch.Tensor:
		return super().forward(input.mean, target, input.var)
	
class BetaGaussianNLLLoss(nn.GaussianNLLLoss):
	def __init__(self, *, full: bool = False, eps: float = 1e-6, reduction: str = 'mean', beta=0.5) -> None:
		"""
		En extension of the NLLLoss, using the exponentiated variance as a sort of variable Learning Rate,
		encouraging to lower the overestimation of the variance [1] 

		beta = 0 -> NLLLoss
		beta = 1 -> MSE
		beta in (0,1) -> intermediate
		---
		[1] Seitzer, Maximilian, et al. "On the pitfalls of heteroscedastic uncertainty 
				estimation with probabilistic neural networks." arXiv preprint arXiv:2203.09168 (2022).
		"""

		super().__init__(full=full, eps=eps, reduction=reduction)
		assert beta is not None, "If GaussianNLLLoss is chosen, beta must be specified"
		self.beta = beta
	
	def forward(self, input: DTM.IStochasticModalities, target: torch.Tensor) -> torch.Tensor:
		var = input.var
		c_ = var.detach().pow(self.beta)
		return c_ * super().forward(input.mean, target, var)
	
class vonMisesNLLLoss(nn.Module):
	"""
	Extension of the NLLLoss to the von Mises distribution, specifically for the (sin,cos) encoding.


	If `normalize_sincos` is True, then the net is pushed to generate (sin,cos) encodings that respect the
	[ 1 - cos^2 - sin^2 = 0 ] constraint.
	"""
	
	def __init__(self, *, full: bool = False, eps: float = 1e-6, max:float = 1e6, reduction: str = 'mean', normalize_sincos: float = 1, beta=0.5, normalize_w_k: str = 'r') -> None:
		super().__init__()
		self.c = torch.log(torch.tensor(2.0*torch.pi)) if full else torch.as_tensor(0)

		self.eps = eps
		self.max = max
		self.reduction = reduction # UNUTILIZED, assumed 'none'
		self.beta = beta
		self.normalize_sincos = normalize_sincos

		if self.normalize_sincos == 0:
			self.loss_sc = lambda _: 0
		else:
			self.loss_sc = lambda x: (x[...,1::2].pow(2)+x[...,::2].pow(2)-torch.ones_like(x[...,::2])).pow(2) * self.normalize_sincos

		if normalize_w_k == 'k':
			self._loss_ = self._knormed_loss_
		elif normalize_w_k == 'r':
			self._loss_ = self._knormed_loss_reduced_
		else:
			self._loss_ = self._maxnormed_loss_

	def _knormed_loss_reduced_(self, mean, target, k):
		"""This NLLLoss is normalized over k (detached) for numerical stability."""

		s_ = k.detach().pow(-self.beta)

		return 	torch.log(i0e(k))*s_ \
		 		- (target*mean).view(mean.shape[0], -1, 2).sum(dim=-1) \
		 		+ self.loss_sc(mean) \
		 		+ self.c
	
	def _knormed_loss_(self, mean, target, k):
		"""This NLLLoss is normalized over k (detached) for numerical stability."""

		s_ = k.detach().pow(-self.beta)

		return 	(torch.log(i0e(k)) + k \
				- (k[..., None].expand(-1,-1,2).flatten(-2,-1)*target*mean).view(mean.shape[0], -1, 2).sum(dim=-1) \
		 		+ self.loss_sc(mean))*s_ \
		 		+ self.c
	
	def _maxnormed_loss_(self, mean, target, k):
		"""This NLLLoss is normalized over the maximum clamp value for numerical stability."""

		return 	(torch.log(i0e(k)) + k \
				- (k[..., None].expand(-1,-1,2).flatten(-2,-1)*target*mean).view(mean.shape[0], -1, 2).sum(dim=-1) \
				+ self.c) / self.max \
				+ self.loss_sc(mean)
	
	def forward(self, input: DTJ.StochasticVonMisesSinCosJoints, target: torch.Tensor) -> torch.Tensor:
		"""NOTE: assume that input and target are bot (sin,cos) encodings"""
		# input:	[batch, time, 2*channels]
		# target: [batch, time, 2*channels]
		# k: 			[batch, time, channels]
		# where #channels is the number of joints

		# the following line is analogous to elementwise multiplication
		# cos_diff = input[...,1::2]*target[...,::2] + input[...,::2]*target[...,1::2]
		# 
		# NOTE: the expansion and flattening is equivalent to repeat_interleave, although twice as fast
		mean = input.mean
		k = torch.clamp(input.k, min=self.eps, max=self.max)

		# Numerically more stable log(I0(k)):
		# log(I0e(k)) = log(I0(k)) - k
		# ref: Parker, Christopher S., et al. "Rician likelihood loss for quantitative MRI 
		# using self-supervised deep learning." arXiv preprint arXiv:2307.07072 (2023).

		# print(f"[DEBUG] {self.beta=}\n {self.loss_sc(mean)=}\n {torch.log(i0e(k))=}\n {k=}\n {- (k[..., None].expand(-1,-1,2).flatten(-2,-1)*target*mean).view(input.shape[0], -1, 2).sum(dim=-1) }\n")
		# out shape [bt, c]

		return 	self._loss_(mean, target, k)

	
class WrapLPIPSLoss(nn.Module):
	def __init__(self, beta, func=nn.functional.mse_loss):
		"""
		beta: relative weight between Perceptual and MSE loss
		"""

		super().__init__()

		self.lossnet = lpips.LPIPS(net='alex')
		self.beta = beta
		self.func = func

	def forward(self, input: DTM.IDeterministicModalities, target: torch.Tensor) -> torch.Tensor:
		return 	self.beta*self.lossnet.forward(input.mean, target, False, True) + \
				(1-self.beta)*self.func(input.mean, target)

class WrapDeterministicLoss(nn.Module):
	def __init__(self, func=nn.MSELoss()) -> None:
		super().__init__()

		self.func = func

	def forward(self, input: DTM.IDeterministicModalities, target: torch.Tensor) -> torch.Tensor:
		return self.func(input.as_subclass(torch.Tensor), target)

####################

class DMBNLoss(nn.Module):
	def __init__(self, weights = {}, criterion_type="mse", variance_type="log", warmup=0,
		  			over_channel_op="mean", over_batch_time_op="mean", beta=None,
					modalities=('frame, joint'),
					latent_error_weight=0.0, encoders=nn.Identity(),
					modality_types=(DTF.IFrames, DTJ.IJoints)):
		"""
		GaussianNLLLoss with weights for each modality and custom reduction
		"""
		super().__init__()

		self.criterion_type 		= criterion_type
		self.over_batch_time_op_	= over_batch_time_op
		self.over_channel_op_		= over_channel_op
		self.weights              	= weights
		self.warmup               	= warmup
		self.beta 					= beta
		self.counter             	= 0
		self.get_t 					= None
		self.modalities				= modalities
		self.modality_types: Dict[str, DTM.IModalities] = modality_types
 
		self.over_channel_op_       = torch.mean 	if over_channel_op=="mean" 		else None
		self.over_batch_time_op_    = torch.mean 	if over_batch_time_op=="mean" 	else None

		self.criterion 				= self._init_criterion_(self.criterion_type, self.beta)
		self.variance_processer 	= self._init_variance_processor_(variance_type, criterion_type)

		# if compute_latent_error then encode the targets using the encoder
		# and compute the loss on the latent space between their encoding and that
		# of the generated output
		self.latent_error_weight 	= latent_error_weight
		self.encoders 				= encoders

		self.c_hidden_loss = self.compute_hidden_loss if self.latent_error_weight > 0 else lambda _, __, ___, ____: 0
		

	def forward(self, output: Dict[str, DTM.IModalities], target: Dict[str, torch.Tensor], target_lens, hidden=None) -> torch.Tensor:
		"""
		This function can work on sequences of targets/ outputs in case
		of multiple reconstructions
		"""

		loss = torch.zeros((1,), device=next(iter(output.values())).device)
		tot_w = 0

		gain_ = 1.0 if self.hot else 2.0

		idx 	= expand_time_indexes(target_lens, next(iter(target.values())).shape[1], target_lens.device)

		for mod in output.keys():
			out = output[mod]
			tgt = target[mod]
			w   = self.weights.get(mod, 1.0)
			tot_w += w

			# if target has the temporal dimension whilst
			# output does not add back in the time dimension

			if out.dim() < tgt.dim():
				out = out.unsqueeze(1)
			
			# TimeDistribution of the generated and target tensors, removing time-padding
			td_tgt 	= reshape_padded_td(tgt, idx)
			td_out: DTM.IModalities 	= reshape_padded_td(out, idx) #.as_subclass(self.modality_types[mod]) # recast if necessary after padding
			# WARN: the reshaped tensors lost the first dimension
			# [bt, c, (w, h)]

			n_chan = self.modality_types[mod].mean_len(td_out.shape)[1]

			tgt_ = td_tgt[:, :n_chan] # remove time if present


			l_ = self.criterion[mod](td_out, tgt_)

			# Reduce
			l_ = self._reduce_loss_(l_)

			loss += l_.mul(w)
		
		generated_loss = loss.mul(gain_).div(tot_w)

		hidden_loss = self.c_hidden_loss(hidden, target, target_lens, idx)

		total_loss = hidden_loss*self.latent_error_weight + generated_loss*(1-self.latent_error_weight)

		return total_loss
	
	def compute_hidden_loss(self, h, target, target_lens, idx):
		"""
		Compute the loss on the latent space between the hidden state
		and the target
		"""
		# compute the hidden state of the target

		encoded_tgt = 0
		with torch.no_grad():
			for mod, tgt in target.items():
				encoded_tgt += self.encoders[mod](tgt, target_lens)/2.0
		

		h_tgt_gen = reshape_padded_td(h, idx)				# encoded generated targets
		h_tgt_gt 	= reshape_padded_td(encoded_tgt, idx) # encoded groung truth targets

		loss: torch.Tensor = self.criterion['hidden'](h_tgt_gen, h_tgt_gt)

		return loss

	def step(self):
		"""Excplicit call to step allows either sample- or batch-referred warmup"""
		self.counter += 1
	
	def set_extra_state(self, state_dict):
		"""
		Given the possible warmup, this element is stateful and needs
		therefore to be saved and restored.
		"""

		for k, v in state_dict.items():
			self.__setattr__(k, v)

		self._init_criterion_(self.criterion_type, self.beta)
	
	@property
	def hot(self):
		return self.counter >= self.warmup

	def get_extra_state(self):
		return {
			"criterion_type": 		self.criterion_type,
			"over_batch_time_op": 	self.over_batch_time_op_,
			"over_channel_op": 		self.over_channel_op_,
			"weights": 				self.weights, 
			"warmup": 				self.warmup,
			"beta": 				self.beta 
		}
	
	def _init_criterion_(self, criterion_type, beta=None):

		h_ = nn.MSELoss()

		if "gnllloss" in criterion_type:
			assert 	issubclass(self.modality_types[self.modalities[0]], DTF.IStochasticFrames) and \
							issubclass(self.modality_types[self.modalities[1]], DTJ.IStochasticJoints), \
							f"{criterion_type} can be used only with stochastic modalities ,got {self.modality_types[self.modalities[0]]} {self.modality_types[self.modalities[0]]}"
			
			is_ppc_vm = issubclass(self.modality_types[self.modalities[1]], DTJ.StochasticVonMisesSinCosJoints)
			
			if criterion_type=="gnllloss": 		
				c_ = WrapGaussianNLLLoss(reduction="none")
				d_ = vonMisesNLLLoss(reduction="none", beta=beta) if is_ppc_vm else WrapGaussianNLLLoss(reduction="none")
			elif criterion_type=="gnllloss-beta": 
				c_ = BetaGaussianNLLLoss(reduction="none", beta=beta)
				d_ = vonMisesNLLLoss(reduction="none", beta=beta) if is_ppc_vm else BetaGaussianNLLLoss(reduction="none", beta=beta)
		else:
			assert 	issubclass(self.modality_types[self.modalities[0]], DTF.IDeterministicFrames) and \
							issubclass(self.modality_types[self.modalities[1]], DTJ.IDeterministicJoints), \
							f"{criterion_type} can be used only with deterministic modalities, got {self.modality_types[self.modalities[0]]} {self.modality_types[self.modalities[1]]}"
			
			# NOTE: (sin,cos) encoding here treated in the same way as the angle one
			if criterion_type=="mse": 					
				c_ = d_ = WrapDeterministicLoss(nn.MSELoss(reduction="none"))
				# WARN: assumes that MSE will be selected only if the variance is not computed
			elif criterion_type=="l1": 					
				c_ = d_ = 	WrapDeterministicLoss(nn.L1Loss(reduction="none"))
				h_ = 		WrapDeterministicLoss(nn.L1Loss())
				# WARN: assumes that MSE will be selected only if the variance is not computed
			elif criterion_type=="perceptualloss": 					
				c_ = WrapLPIPSLoss(beta=self.beta)
				d_ = WrapDeterministicLoss(nn.MSELoss(reduction="none"))
			elif criterion_type=="perceptualloss-l1": 					
				c_ = WrapLPIPSLoss(beta=self.beta, func=nn.functional.l1_loss)
				d_ = WrapDeterministicLoss(nn.L1Loss(reduction="none"))
				h_ = WrapDeterministicLoss(nn.L1Loss())

			else: raise ValueError(f'Unrecognized criterion_type {criterion_type}')

		return nn.ModuleDict({self.modalities[0]: c_, self.modalities[1]: d_, 'hidden': h_})
	
	def _init_variance_processor_(self, variance_type, criterion_type):
		
		if 'gnllloss' in criterion_type:
			if 		variance_type=="log": 		return torch.exp 	
			elif 	variance_type=="softplus": 	return torch.nn.functional.softplus

		return lambda x: x

	
	def _reduce_loss_(self, loss: torch.Tensor) -> torch.Tensor:
		"""
		Sum across channels and support, average across batch and time.
		"""
		return self.over_batch_time_op_(
			self.over_channel_op_(
				loss, dim=list(range(1,loss.dim()))
				)
			)   
	


#class MVND(nn.Module):
#	"""
#	See https://github.com/pytorch/pytorch/issues/73582
#	"""
#
#	def __init__(self, dim_to_keep=2):
#		"""
#		dim_to_keep = 1: consider only batch and time as independent (teoretically correct, numerically less stable)
#		"""
#		super().__init__()
#
#		self.d2k = dim_to_keep
#		
#	def forward(self, mean, target, var):
#		c_ = torch.as_tensor(mean.shape[self.d2k:]).prod() # normalizing factor taking into account the dimension of the generated value
#		return -Independent(Normal(mean, var.sqrt()), mean.dim()-self.d2k).log_prob(target).div(c_)
#	
#		# mean.dim()-1 is used to consider the generated elements independent 
#		# on the first dimension (combination of batch and time)