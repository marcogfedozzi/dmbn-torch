__dir__ = ["LitAE"]

import torch
import torch.nn as nn

# Model structure:
from dmbn.modules import (
	DMBNOriginalFrameFabricator, 
	DMBNOriginalJointFabricator, 
	DMBNOriginalHiddenFabricator, 
	MultimodalWeightSamplerFabricator, MultimodalWeighter)

from typing import Any, Optional
from lightning.pytorch.utilities.types import STEP_OUTPUT
from lightning.pytorch.utilities import grad_norm
import torch
import lightning.pytorch as pl
import logging

from dmbn.modules.dmbn_modules import MultimodalWeightSamplerFabricator
from dmbn.modules.loss import DMBNLoss
from dmbn.modules.net_components import MultimodalWeighter
from dmbn import IMeanVarianceEstimator

from dmbn.typing import joints as DTJ
from dmbn.typing import frames as DTF

############# QUESTIONS #############
#
# 1. 	Should I keep the two modalities separated in the bottleneck between encoder and decoder?
# 		Or should I instead define a single bottleneck layer that merges the two modalities 
# 		(aka a single projector)?
# 2.	Try to implement a (patch)GAN loss
############# ///////// #############

class LitAE(pl.LightningModule, IMeanVarianceEstimator):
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
		
		self.name = args.model.name
		model_kwargs = args.model
		train_kwargs = args.train
		dataset_kwargs = args.dataset
		self.image_subnet_kwargs = model_kwargs.image_subnet
		self.modality_names = args.model.modality_names


		self.print_logger = print_logger if print_logger is not None else logging.getLogger(__name__)

		self.encoders[self.modality_names[0]], self.decoders[self.modality_names[0]] = DMBNOriginalFrameFabricator(
									       		**model_kwargs,
												backbone_layers_dict=self.backbone_layers)()
		self.encoders[self.modality_names[1]], self.decoders[self.modality_names[1]] = DMBNOriginalJointFabricator( 
									       		**model_kwargs)()
		
		self.emb_len_before_xnp = model_kwargs.embedding_size
		self.emb_len_before_decoding = model_kwargs.merged_size


		self.has_variance 		= model_kwargs.split_head
		self.varlayers_wait 	= train_kwargs.wait
		self.varlayers_warmup 	= train_kwargs.warmup

		self.lr_cycle 			= train_kwargs.lr_cycle
		self.automatic_optimization = False

		
		
		##### Modality Types #####

		self.modality_types = {}
		self.modality_types[self.modality_names[0]]: type[DTF.IFrames] = args.model.image_subnet.encoding
		self.modality_types[self.modality_names[1]]: type[DTJ.IJoints] = args.model.ppc_subnet.encoding


		self.criterion = DMBNLoss(
			weights={k: 1.0 for k in self.modality_names}, criterion_type=train_kwargs.loss, 
			beta=train_kwargs.loss_beta, variance_type="log", modalities=self.modality_names,
			modality_types=self.modality_types
		)
		self.clip_grad = train_kwargs.clip_grad
		self.mmw_sampler: MultimodalWeighter = MultimodalWeightSamplerFabricator(model_kwargs.mmw_sampler, self.modality_names)()

		# Linear projection between encoder and decoder, to match sizes of the full network
		# NOTE: no non-linearities beside layernorm
		self.projector = nn.Sequential(nn.LayerNorm(self.emb_len_before_xnp),
							nn.Linear(self.emb_len_before_xnp, self.emb_len_before_decoding))
		
		self.step_data = {"train": {}, "validation": {}, "test": {}} # contains the input and output of the current step
		

		self.init_variance_layers(self.has_variance)
	
	def configure_optimizers(self):

		ae_params 		= (p for m in self.base_layers.values() 		for p in m.parameters())
		mu_params 		= (p for m in self.mean_layers.values() 		for p in m.parameters())
		psvar_params 	= (p for m in self.variance_layers.values() 	for p in m.parameters())
		bbone_params 	= (p for m in self.backbone_layers.values() 	for p in m.parameters())

		wt_ = self.varlayers_wait
		wm_ = self.varlayers_warmup

		# AE Optimizer
		optimizer = torch.optim.AdamW([{'params': ae_params, 'name': 'AE'},], lr=1e-3, weight_decay=1e-2)


		lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=wm_, T_mult=1, eta_min=1e-6)

		optimizers 		= [optimizer,]
		lr_schedulers 	= [lr_scheduler,]

		# Pretrained

		if self.backbone_layers != {}:
			backbone_optimizer = torch.optim.AdamW([{'params': bbone_params, 'name': 'backbone'},], lr=1e-4, weight_decay=1e-3)
			backbone_lr_scheduler = torch.optim.lr_scheduler.SequentialLR(backbone_optimizer, milestones=[self.image_subnet_kwargs.warmup],
				schedulers=[
					torch.optim.lr_scheduler.LinearLR(backbone_optimizer, start_factor=1e-6, end_factor=1, total_iters=self.image_subnet_kwargs.warmup),
					torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(backbone_optimizer, T_0=wm_, T_mult=1, eta_min=1e-6)
			])
			
			optimizers.append(backbone_optimizer)
			lr_schedulers.append(backbone_lr_scheduler)

		# Mean Optimizer

		mu_optimizer = torch.optim.AdamW([{'params': mu_params, 'name': 'mu'},], lr=1e-3, weight_decay=1e-2)

		mu_lr_scheduler = torch.optim.lr_scheduler.CyclicLR(mu_optimizer, 
				1e-2, 1e-4,
				self.lr_cycle, mode="triangular2", cycle_momentum=False)

		optimizers.append(mu_optimizer)
		lr_schedulers.append(mu_lr_scheduler)

		# Variance Head
		# 

		if self.has_variance:

			psvargroup_ = [{'params': psvar_params, 'name': 'psvar'},]
			
			# Find the first cycle peak after the wait+warmup epochs
			k = wm_ // self.lr_cycle +1*((wm_ % self.lr_cycle) > 0)
			wf_ = k * self.lr_cycle

			if k % 2 == 0:
				# if even, the next slope will be descending
				m_, M_ = 1e-9, 1e-3
			else:
				# if odd the next slope will be ascending
				m_, M_ = 1e-3, 1e-9

			lr_psvar_optimizer = torch.optim.AdamW(psvargroup_, lr=1e-3, weight_decay=1e-2)
			scheds = []
			milestones = []

			if wt_ > 0:
				scheds.append(torch.optim.lr_scheduler.ConstantLR(lr_psvar_optimizer, 0.0, total_iters=wt_))
				milestones.append(wt_)
			if wm_ > 0:
				scheds.append(torch.optim.lr_scheduler.LinearLR(lr_psvar_optimizer, start_factor=1e-6, end_factor=1, total_iters=wm_-wt_))
				milestones.append(wm_)
			if wf_ > wm_:
				scheds.append(torch.optim.lr_scheduler.LinearLR(lr_psvar_optimizer, start_factor=1, end_factor=1, total_iters=wf_-wm_-wt_))
				milestones.append(wf_)
			
			scheds.append(torch.optim.lr_scheduler.CyclicLR(lr_psvar_optimizer, 
					m_, M_,
					self.lr_cycle, mode="triangular2", cycle_momentum=False))
			
			if len(scheds) > 1:
				lr_psvar_scheduler = torch.optim.lr_scheduler.SequentialLR(lr_psvar_optimizer, scheds, milestones)
			else:
				lr_psvar_scheduler = scheds[0]

			optimizers.append(lr_psvar_optimizer)
			lr_schedulers.append(lr_psvar_scheduler)

		return optimizers, lr_schedulers
		
	def on_before_optimizer_step(self, optimizer):
		# Compute the 2-norm for each layer
		# If using mixed precision, the gradients are already unscaled here
		norms = {}
		for module in (self.encoders, self.decoders):
			for name, layer in module.items():
				norms.update(grad_norm(layer, norm_type=2))
		norms.update(grad_norm(self.projector, norm_type=2))

		self.log_dict(norms)

	def forward(self, batch, weighted=False) -> Any:
		# e: [M,B,T,C]
		# M: modalities
		# B: batch
		# T: time
		# C: channels
		e = self.encode(batch['observation'], batch['obs_lens'])

		if not weighted:
			e = e.div(2.0)
		else:
			e = self.mmw_sampler(e)

		# h: [B,T,C]
		h = torch.sum(e, dim=0) # DIM 0: Modalities

		# hp: [B,T,C]
		hp = self.projector(h)

		y_hat = self.decode(hp, batch['obs_lens'])

		return y_hat

	
	def _x_step_(self, batch, batch_idx, step_name) -> STEP_OUTPUT:
		y_hat = self(batch, weighted=step_name == 'train')
		nllloss = self.criterion(y_hat, batch['target'], batch['tgt_lens']) # autoencoding

		self.step_data[step_name] = batch
		self.step_data[step_name]['y_hat'] 	= y_hat
		self.step_data[step_name]['loss'] 	= nllloss

		self.log(f'{step_name}_loss/loss', nllloss, on_step=False, on_epoch=True, prog_bar=True, logger=True)
		return {'loss': nllloss}

	def training_step(self, batch, batch_idx) -> STEP_OUTPUT:
		opts = self.optimizers()

		if not isinstance(opts, list):
			opts = [opts,]

		for opt in opts:
			opt.zero_grad()

		out = self._x_step_(batch, batch_idx, 'train')

		self.manual_backward(out['loss'])
		for opt in opts:
			self.clip_gradients(opt, gradient_clip_val=self.clip_grad, gradient_clip_algorithm="norm")
			opt.step()
		
		return out

	def on_train_epoch_end(self) -> None:
		scheds = self.lr_schedulers()
		if not isinstance(scheds, list):
			scheds.step()
		else:
			for sched in scheds:
				sched.step()


		self.mmw_sampler.step()
	
	def validation_step(self, batch, batch_idx) -> STEP_OUTPUT:
		return self._x_step_(batch, batch_idx, 'validation')
	
	def test_step(self, batch, batch_idx) -> STEP_OUTPUT:
		return self._x_step_(batch, batch_idx, 'test')

	