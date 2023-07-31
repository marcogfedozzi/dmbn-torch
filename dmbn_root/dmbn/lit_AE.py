__dir__ = ["LitAE"]

import torch
import torch.nn as nn
from collections import OrderedDict

from functools import partial

# Model structure:
from dmbn.modules import (
	DMBNOriginalFrameFabricator, 
	DMBNOriginalJointFabricator, 
	DMBNOriginalHiddenFabricator, 
	MultimodalWeightSamplerFabricator, MultimodalWeighter)

from typing import Any, Optional
from lightning.pytorch.utilities.types import STEP_OUTPUT
import torch
import lightning.pytorch as pl
import logging
from functools import partial

from dmbn.modules.dmbn_modules import DMBNLoss, MultimodalWeightSamplerFabricator
from dmbn.modules.net_components import MultimodalWeighter
from dmbn.visualize import plot_observed_target_generated, save_joints_target_generated
from dmbn.modules import reshape_padded_td, expand_time_indexes
from dmbn import DMBN
from dmbn.variational_model import VMEnsamble
import abc

############# QUESTIONS #############
#
# 1. 	Should I keep the two modalities separated in the bottleneck between encoder and decoder?
# 		Or should I instead define a single bottleneck layer that merges the two modalities 
# 		(aka a single projector)?
# 2.	Try to implement a (patch)GAN loss
############# ///////// #############

class LitAE(pl.LightningModule, DMBN):
	"""
	Pytorch Lightning module implementing only the encoder and decoder of the DMBN model.

	It can be used to pretrain that part of the whole pipeline in order to either speed up
	the testing of different hidden projectors (without the need to train the whole model),
	while potentially easing the convergence of more complex models, decoupling the generation
	from appropiate encoding of time information.
	NOTE: by simply encoding and decoding the information the model has no concept of time,
	therefore it needs to be verified whether the addition of that information in the complete model
	will still guarantee the alignment betweeen the encoding learned by this model and the one
	that will instead result from the NP.
	"""

	def __init__(self, args, print_logger=None):
		super().__init__()
		self.save_hyperparameters()
		
		model_args = args.model
		train_args = args.train
		dataset_args = args.dataset

		self.print_logger = print_logger if print_logger is not None else logging.getLogger(__name__)

		self.modality_names = dataset_args.params.modality_names
		
		self.encoders 			= nn.ModuleDict()
		self.decoders 			= nn.ModuleDict()

		self.base_layers 			= OrderedDict()
		self.mean_layers 			= OrderedDict()
		self.variance_layers 		= OrderedDict()
		self.backbone_layers 		= OrderedDict() # pretrained backbone layers

		self.encoders[self.modality_names[0]], self.decoders[self.modality_names[0]] = DMBNOriginalFrameFabricator(
									       		**model_args,
												backbone_layers_dict=self.backbone_layers)()
		self.encoders[self.modality_names[1]], self.decoders[self.modality_names[1]] = DMBNOriginalJointFabricator( 
									       		**model_args)()
		
		self.emb_len_before_xnp = model_args.embedding_size
		self.emb_len_before_decoding = model_args.merged_size

		self.discover_variance_layers()
		if model_args.split_head:
			self._init_variance_wb_()

		self.freeze_variance_layers     = partial(self._fuf_variance_layers_, False)
		self.unfreeze_variance_layers   = partial(self._fuf_variance_layers_, True)
		self.frozen = False
		if not self.hot: self.freeze_variance_layers()

		self.has_variance 		= model_args.split_head
		self.varlayers_wait 	= train_args.wait
		self.varlayers_warmup 	= train_args.warmup

		self.lr_cycle 			= train_args.lr_cycle
		self.automatic_optimization = False


		self.criterion = DMBNLoss(
			weights={'frame':1.0, 'joint':1.0}, criterion_type=train_args.loss, 
			beta=self.train_kwargs.loss_beta, variance_type="log", modalities=self.modality_names
		)

		# Linear projection between encoder and decoder, to match sizes of the full network
		# NOTE: no non-linearities beside layernorm
		self.projectors = nn.ModuleDict({
			m: nn.Sequential(nn.LayerNorm(self.emb_len_before_xnp),
							nn.Linear(self.emb_len_before_xnp, self.emb_len_before_decoding))
							for m in self.modality_names
		})
	
	def configure_optimizers(self):

		ae_params 		= (p for m in self.model.base_layers.values() 		for p in m.parameters())
		mu_params 		= (p for m in self.model.mean_layers.values() 		for p in m.parameters())
		psvar_params 	= (p for m in self.model.variance_layers.values() 	for p in m.parameters())
		
		pgroups_ = [
			{'params': ae_params},
			{'params': mu_params},
		]
		trisched_low_ 	= [1e-3, 1e-2]
		trisched_high_ 	= [1e-3, 1e-4]

		if self.has_variance: 
			trisched_low_ 	= [1e-3, 1e-3] #, 1e-9]
			trisched_high_ 	= [1e-3, 1e-9] #, 1e-3]

		optimizers = []
		lr_schedulers = []

		optimizer = torch.optim.Adam(pgroups_, lr=1e-3)

		lr_scheduler = torch.optim.lr_scheduler.CyclicLR(optimizer, 
				trisched_low_, trisched_high_,
				self.lr_cycle, mode="triangular2", cycle_momentum=False)
	
		optimizers.append(optimizer)
		lr_schedulers.append(lr_scheduler)

		# Variance Head
		# 

		wt_ = self.varlayers_wait
		wm_ = self.varlayers_warmup
		if self.has_variance:
			
			# Find the first cycle peak after the wait+warmup epochs
			wf_ = ((wt_+wm_) // self.lr_cycle +1 ) * self.lr_cycle

			if ((wt_+wm_) // self.lr_cycle) % 2 == 0:
				# if even, the next slope will be descending
				m_, M_ = 1e-3, 1e-9
			else:
				# if odd the next slope will be ascending
				m_, M_ = 1e-9, 1e-3

			lr_psvar_optimizer = torch.optim.AdamW(psvar_params, lr=1e-3, weight_decay=1e-1)
			lr_psvar_scheduler = torch.optim.lr_scheduler.SequentialLR(lr_psvar_optimizer,
			[
				torch.optim.lr_scheduler.ConstantLR(lr_psvar_optimizer, 0.0, total_iters=wt_),
				torch.optim.lr_scheduler.LinearLR(lr_psvar_optimizer, start_factor=1e-6, 	end_factor=1, total_iters=wm_),
				torch.optim.lr_scheduler.LinearLR(lr_psvar_optimizer, start_factor=1, 		end_factor=1, total_iters=wm_),
				torch.optim.lr_scheduler.CyclicLR(lr_psvar_optimizer, 
					m_, M_,
					self.lr_cycle, mode="triangular2", cycle_momentum=False)
			],
			(wt_, wm_, wf_))

			optimizers.append(lr_psvar_optimizer)
			lr_schedulers.append(lr_psvar_scheduler)

		return optimizers, lr_schedulers

	def forward(self, batch) -> Any:
		h = self.encode(batch['observation'], batch['obs_lens'])

		hp = {}
		for i, mod in enumerate(self.projectors): # keep modality separated
			hp[mod] = self.projectors[mod](h[i])

		y_hat = self.decode(hp, batch['obs_lens'])

		return y_hat

	
	def _x_step_(self, batch, batch_idx, step_name) -> STEP_OUTPUT:
		y_hat = self(batch)
		nllloss = self.criterion(y_hat, batch['observation'], batch['obs_lens']) # autoencoding

		self.log(f'{step_name}_nllloss', nllloss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
		return {'loss': nllloss}

	def training_step(self, batch, batch_idx) -> STEP_OUTPUT:
		opts = self.optimizers()
		for opt in opts:
			opt.zero_grad()
		
		return self._x_step_(batch, batch_idx, 'train')
	
	def validation_step(self, batch, batch_idx) -> STEP_OUTPUT:
		return self._x_step_(batch, batch_idx, 'validation')
	
	def test_step(self, batch, batch_idx) -> STEP_OUTPUT:
		return self._x_step_(batch, batch_idx, 'test')

	