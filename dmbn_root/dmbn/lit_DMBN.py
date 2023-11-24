from typing import Any, Mapping, Optional
from lightning.pytorch.utilities.types import STEP_OUTPUT
from lightning.pytorch.utilities import grad_norm
import torch
import lightning.pytorch as pl
import logging
from functools import partial
import os

from dmbn.modules.dmbn_modules import MultimodalWeightSamplerFabricator
from dmbn.modules.loss import DMBNLoss
from dmbn.modules.net_components import MultimodalWeighter
from dmbn.variational_model import VMEnsamble
from dmbn.lit_AE import LitAE

from collections import OrderedDict

# Model structure:
from dmbn.model import IMeanVarianceEstimator
from dmbn.modules import (
	DMBNOriginalFrameFabricator, 
	DMBNOriginalJointFabricator, 
	DMBNOriginalHiddenFabricator, 
	MultimodalWeightSamplerFabricator, MultimodalWeighter)

from dmbn.typing import joints as DTJ
from dmbn.typing import frames as DTF

from hydra.utils import get_original_cwd, to_absolute_path

IS_PYTORCH_2 = int(torch.__version__.split('.')[0]) >= 2

class LitDMBN(pl.LightningModule, IMeanVarianceEstimator):
	def __init__(self, args, print_logger=None) -> None:
		super().__init__()

		self.save_hyperparameters()
		model_kwargs = args.model
		self.train_kwargs = args.train


		self.name = args.model.name 
		self.image_subnet_kwargs = args.model.image_subnet

		self.print_logger = print_logger if print_logger is not None else logging.getLogger(__name__)
		
		##### Hidden #####
		self.hidden, self.projector_in_features = DMBNOriginalHiddenFabricator(
										"hidden", 
										hidden_size=model_kwargs.embedding_size, output_size=model_kwargs.merged_size, 
										npf_kwargs=model_kwargs.npf_kwargs, time_kwargs=model_kwargs.time_kwargs)()
		
		self.emb_len_before_xnp = model_kwargs.embedding_size
		self.emb_len_after_xnp 	= self.projector_in_features
		self.emb_len_after_proj = model_kwargs.embedding_size
		self.emb_len_before_decoding = model_kwargs.merged_size

		
		self.modality_names = args.model.modality_names
		
		##### Modality Types #####

		self.modality_types = {}
		self.modality_types[self.modality_names[0]]: type[DTF.IFrames] = args.model.image_subnet.encoding
		self.modality_types[self.modality_names[1]]: type[DTJ.IJoints] = args.model.ppc_subnet.encoding

		##### ////// #####

		# WARN: pretrain projector does not match size of time-as-channel NPf output

		##### Encoders ; Decoders ; Projector #####
		if not hasattr(args.model, 'pretrained_AE_name') or args.model.pretrained_AE_name is None:
			self.encoders[self.modality_names[0]], self.decoders[self.modality_names[0]] = DMBNOriginalFrameFabricator(
													**model_kwargs,
													backbone_layers_dict=self.backbone_layers)()
			self.encoders[self.modality_names[1]], self.decoders[self.modality_names[1]] = DMBNOriginalJointFabricator( 
													**model_kwargs)()
			
			self.projector = torch.nn.Sequential(torch.nn.LayerNorm(self.emb_len_after_xnp),
							torch.nn.Linear(self.emb_len_after_xnp, self.emb_len_before_decoding))
		else:
			ae_path = os.path.join(to_absolute_path(args.model.pretrained_AE_path), args.model.pretrained_AE_name, 'models', 'last.ckpt')
			self.print_logger.info(f"Loading and freezing pretrained AE from checkpoint {ae_path}")
			backbone = LitAE.load_from_checkpoint(ae_path, strict=False)

			if not hasattr(args.model, 'pretrained_AE_freeze') or args.model.pretrained_AE_freeze:
				backbone.freeze()

			self.encoders, self.decoders = backbone.encoders, backbone.decoders
			self.projector = backbone.projector

			for mod in (self.encoders, self.decoders):
				for v in mod.values():
					self.backbone_layers.update(v.named_modules())

			self.backbone_layers.update(self.projector.named_modules())
		##### /////////////////////////////// #####

		self.has_variance = model_kwargs.split_head

		self.is_attentive = model_kwargs.npf_kwargs.name == 'AttnCNP'
		self.time_as_channel = model_kwargs.time_kwargs.time_encoding == 'channel'
		self.is_variational = model_kwargs.variational_subnet.beta != None

		##### Variational Latent #####
		self.variational_net = VMEnsamble(
			emb_len=self.emb_len_before_xnp,
			input_channels=(model_kwargs.frame_size[0], model_kwargs.joint_size[0]),
			projector_sizes=(self.emb_len_after_xnp, self.emb_len_after_xnp),
			batch_first=True,
			**model_kwargs.variational_subnet
		)

		self.forward = self.forward_vmpost if model_kwargs.variational_subnet.is_post else self.forward_vmpre
		
		##### ////////////////// #####

		self.mmw_sampler: MultimodalWeighter = MultimodalWeightSamplerFabricator(model_kwargs.mmw_sampler, self.modality_names)()

		self.criterion = DMBNLoss(
			weights={'frame':1.0, 'joint':1.0}, criterion_type=self.train_kwargs.loss, 
			beta=self.train_kwargs.loss_beta, variance_type="log", modalities=self.modality_names,
			latent_error_weight=self.train_kwargs.loss_latent,
			encoders=self.encoders, 
			modality_types=self.modality_types
		)

		self.context = {"time": None}
		self.step_data = {"train": {}, "validation": {}, "test": {}} # contains the input and output of the current step
		for s in self.step_data.keys():
			setattr(self, f'on_{s}_batch_start', partial(getattr(self, f'on_x_batch_start'), step=s))

		self.automatic_optimization = False

		self.varlayers_wait 	= self.train_kwargs.wait
		self.varlayers_warmup 	= self.train_kwargs.warmup
		self.lr_cycle = args.train.lr_cycle

		self.npf_layers = OrderedDict(sorted({k: v for k, v in self.hidden.npf.named_modules()}.items()))
		self.init_variance_layers(self.has_variance)


	def configure_optimizers(self) -> Any:

		ae_params 		= (p for m in self.base_layers.values() 		for p in m.parameters())
		npf_params 		= (p for m in self.npf_layers.values() 			for p in m.parameters())
		mu_params 		= (p for m in self.mean_layers.values() 		for p in m.parameters())
		psvar_params 	= (p for m in self.variance_layers.values() 	for p in m.parameters())

		optimizers = []
		lr_schedulers = []

		# TODO: add slow start to attentive layers only
		npf_optimizer = torch.optim.AdamW([{'params': npf_params, 'name': 'npf'},]	, lr=1e-3, weight_decay=1e-2)
		optimizers.append(npf_optimizer)

		if self.train_kwargs.lr_slow_start > 0:
			milestone = int(self.train_kwargs.lr_slow_start)
			lr_scheduler = torch.optim.lr_scheduler.LinearLR(npf_optimizer, start_factor=1e-6, end_factor=1, total_iters=milestone)
			self.print_logger.info(f"Sequential LR Scheduler with milestone at {milestone}")

		
		pgroups_ = [
			{'params': ae_params, 'name': 'AE'},
			{'params': mu_params, 'name': 'mu'},
		]
		trisched_low_ 	= [1e-3, 1e-2]
		trisched_high_ 	= [1e-3, 1e-4]

		if self.has_variance: 
			trisched_low_ 	= [1e-3, 1e-3] #, 1e-9]
			trisched_high_ 	= [1e-3, 1e-9] #, 1e-3]


		optimizer = torch.optim.Adam(pgroups_, lr=1e-3)

		lr_scheduler = torch.optim.lr_scheduler.CyclicLR(optimizer, 
				trisched_low_, trisched_high_,
				self.lr_cycle, mode="triangular2", cycle_momentum=False)
	

		optimizers 		= [optimizer,]
		lr_schedulers 	= [lr_scheduler,]

		# Variance Head
		# 

		wt_ = self.varlayers_wait
		wm_ = self.varlayers_warmup
		if self.has_variance:

			psvargroup_ = [{'params': psvar_params, 'name': 'psvar'},]
			
			# Find the first cycle peak after the wait+warmup epochs
			k = wm_ // self.lr_cycle + 1*(wm_ % self.lr_cycle > 0)
			wf_ = k * self.lr_cycle

			if k % 2 == 0:
				# if even, the next slope will be descending
				m_, M_ = 1e-9, 1e-3
			else:
				# if odd the next slope will be ascending
				m_, M_ = 1e-3, 1e-9

			lr_psvar_optimizer = torch.optim.AdamW(psvargroup_, lr=1e-3, weight_decay=1e-1)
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
		
		
		if self.is_variational:
			variational_optimizer = torch.optim.AdamW([{'params': self.variational_net.parameters(), 'name': 'variational'},], lr=1e-3, weight_decay=1e-3)

			# Variational Net scheduler:
			# - constant at 0 until `wait` epochs
			# - grows from zero to `lr` in warmup epochs
			# - decays exponantially afterwards

			wt_ = self.variational_net.wait
			wm_ = self.variational_net.warmup
			variational_lr_scheduler = torch.optim.lr_scheduler.SequentialLR(variational_optimizer,
				[
					torch.optim.lr_scheduler.ConstantLR(variational_optimizer, 0.0, total_iters=wt_),
					torch.optim.lr_scheduler.LinearLR(variational_optimizer, start_factor=1e-6, end_factor=1, total_iters=wm_-wt_),
					torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(variational_optimizer, T_0=wm_, T_mult=1, eta_min=1e-9)
				],
				(wt_, wm_)
			)
			optimizers.append(variational_optimizer)
			lr_schedulers.append(variational_lr_scheduler)
		
		

		#### Backbone LR Scheduler ####

		self.print_logger.debug(f"Backbone layers: {self.backbone_layers.keys()}")

		if self.backbone_layers != {}:
			backbone_optimizer = torch.optim.Adam([{'params': (p for m in self.backbone_layers.values() for p in m.parameters()), 'name': 'backbone'}], lr=1e-5)
			backbone_lr_scheduler = torch.optim.lr_scheduler.LinearLR(backbone_optimizer, start_factor=1e-6, end_factor=1, total_iters=self.image_subnet_kwargs.warmup)
			
			optimizers.append(backbone_optimizer)
			lr_schedulers.append(backbone_lr_scheduler)

		return optimizers, lr_schedulers
	
	def forward_vmpost(self, batch, n_samples=None, weighted=False, state=None, return_h=False) -> Any:

		# TODO: return hz


		if state is None: state = self.trainer.state.stage
		
		e = self.encode(batch['observation'], batch['obs_lens'])
		if weighted:
			e = self.mmw_sampler(e)
		else:
			e = e.div(2.0)

		self.context['time'] =  batch['obs_times']

		h = self.hidden(e, batch['obs_lens'], batch['tgt_times'], batch['tgt_lens'], context=self.context)

		# (optional) Variational information addition
		pz = self.variational_net.forward(
			e, 
			batch['observation'], batch['obs_lens'], 
			batch['target'], batch['tgt_lens'],
			self.encode,
			state
		)

		z = self.variational_net.sample(n_samples, state)
		for zi in z.permute(1,0,2):
			# first fuse the hidden representation h and the sampled latent z
			h 	= self.variational_net.project(h, zi.unsqueeze(1), state)
			# then reproject everything to higher dimenion to match the decoder input
			hz = self.projector(h)

			y_hat = self.decode(hz, batch['tgt_lens'])

			if return_h:
				yield y_hat, h
			else:
				yield y_hat
	

	def forward_vmpre(self, batch, n_samples=None, weighted=False, state=None, return_h=False) -> Any:

		# TODO: return h

		if state is None: state = self.trainer.state.stage
		
		e = self.encode(batch['observation'], batch['obs_lens'])
		if weighted:
			e = self.mmw_sampler(e)
		else:
			e = e.div(2.0)

		self.context['time'] =  batch['obs_times']

		# (optional) Variational information addition
		pz = self.variational_net.forward(
			e, 
			batch['observation'], batch['obs_lens'], 
			batch['target'], batch['tgt_lens'],
			self.encode,
			state
		)

		z = self.variational_net.sample(n_samples, state)

		for zi in z.permute(1,0,2):
			# first fuse the encoded representation h and the sampled latent z
			ez 	= self.variational_net.project(e, zi.unsqueeze(1), state)
			# project the encoded+latent representation to the hidden space
			h = self.hidden(ez, batch['obs_lens'], batch['tgt_times'], batch['tgt_lens'], context=self.context)
			# then reproject everything to higher dimenion to match the decoder input
			hz = self.projector(h)

			y_hat = self.decode(hz, batch['tgt_lens'])

			if return_h:
				yield y_hat, h
			else:
				yield y_hat

	def _get_bw_(self, iter_out, batch, compare_fn, return_h):
		out_y_hat = None
		out_h = None
		curr_loss = float('inf')

		for io in iter_out:
			y_hat, h = io if return_h else (io, None)

			loss = self.criterion(y_hat, batch['target'], batch['tgt_lens'], h)

			if compare_fn(loss, curr_loss):
				curr_loss = loss
				out_y_hat = y_hat
				out_h = h
		
		out = [out_y_hat, curr_loss]
		if return_h:
			out.append(out_h)
		return out
	
	def get_best(self, iter_out, batch, return_h=False):
		"""Return the best prediction from the multiple samples of the variational model during validation"""
		return self._get_bw_(iter_out, batch, lambda x, y: x < y, return_h)
	
	def get_worst(self, iter_out, batch, return_h=False):
		"""Return the worst prediction from the multiple samples of the variational model during validation"""

		return self._get_bw_(iter_out, batch, lambda x, y: x > y, return_h)
	
	def get_rand(self, iter_out, batch=None, return_h=True):
		"""Return a random prediction from the multiple samples of the variational model"""
		if return_h:
			return next(iter_out)
		else:
			return next(iter_out)[0]
	
	def training_step(self, batch, batch_idx) -> STEP_OUTPUT:
		# in training the variational model is FCN that takes the average embedding as input and produces an output
		opts = self.optimizers()
		
		if not isinstance(opts, list):
			opts = [opts,]
		for opt in opts:
			opt.zero_grad()

		y_hat, h = self.get_rand(self(batch, weighted=True, return_h=True), batch)

		# Loss is the sum of NLLLoss and KLDiv of the inference model
		nllloss = self.criterion(y_hat, batch['target'], batch['tgt_lens'], h)
		kldivloss = self.variational_net.loss(self.trainer.state.stage)
		loss = nllloss + kldivloss

		self.manual_backward(loss)


		for opt in opts:
			self.clip_gradients(opt, gradient_clip_val=self.train_kwargs.clip_grad, gradient_clip_algorithm="norm")
			opt.step()
		
		self.logger.experiment.add_scalars('train_loss', {'nllloss': nllloss, 'kldivloss': kldivloss, 'loss': loss}, self.trainer.global_step)

		p = {
			'loss': loss,'y_hat': y_hat, 
			'pz_post': self.variational_net.pz['posterior'], 
			'pz_pre': self.variational_net.pz['prior']
			}
		
		self.step_data['train'] = batch
		self.step_data['train'].update(p)

		self.logger.experiment.add_scalars('modality_weights', 	{k: w[0].item() for k, w in zip(self.modality_names, self.mmw_sampler.weights)}, 	self.trainer.global_step)
		self.logger.experiment.add_scalars('modality_alpha', 	{k: a.item() for k, a in zip(self.modality_names, self.mmw_sampler.alpha)}, 		self.trainer.global_step)

		return p
	
	def on_train_epoch_end(self) -> None:
		super().on_train_epoch_end()

		scheds = self.lr_schedulers()

		if not isinstance(scheds, list):
			scheds.step()
		else:
			for sched in scheds:
				sched.step()

		self.mmw_sampler.step()
		self.variational_net.step()

		try: self.criterion.step() # for warmup
		except AttributeError(): pass



	def on_validation_start(self) -> None:
		return super().on_validation_start()

	def validation_step(self, batch, batch_idx) -> STEP_OUTPUT:
		# in validation the variational model simply samples from unitary Normal distribution

		y_hat, nllloss, _ = self.get_best(self(batch, return_h=True), batch, return_h=True)
		kldivloss = self.variational_net.loss(self.trainer.state.stage)
		loss = nllloss + kldivloss

		self.logger.experiment.add_scalars('valid_loss', {'nllloss': nllloss, 'kldivloss': kldivloss, 'loss': loss}, self.trainer.global_step)

		self.log("validation_loss/loss", loss, on_step=False, on_epoch=True, prog_bar=False, logger=False)
		p = {'loss': loss,'y_hat': y_hat}
		self.step_data['validation'] = batch
		self.step_data['validation'].update(p)

		return p
	
	def test_step(self, batch, batch_idx) -> STEP_OUTPUT | None:
		"""The model outputs can be accessed through the `test_step_outputs` attribute."""

		y_hat, nllloss, _ = self.get_best(self(batch, return_h=True), batch, return_h=True)
		kldivloss = self.variational_net.loss(self.trainer.state.stage)
		loss = nllloss + kldivloss

		self.log_dict({"test_loss/loss": loss, 'test_loss/nllloss': nllloss, 'test_loss/kldivloss': kldivloss,}, on_step=False, on_epoch=True, prog_bar=False, logger=True)

		p = {'loss': loss,'y_hat': y_hat,
			'pz_post': self.variational_net.pz['posterior'], 
			'pz_pre': self.variational_net.pz['prior']}
		self.step_data['test'] = batch
		self.step_data['test'].update(p)

		return p
	
	def on_x_batch_start(self, batch: Any, batch_idx: int, step: str) -> int | None:
		"""
		Cleanup function on batch start.
		
		While the data would nevertheless be overwritten in the train/validation/test step,
		'freeing' them here by putting them out of scope avoids the instance where the old data
		is sill in scope and the new data is already loaded, thus doubling the memory usage.
		"""
		
		self.step_data[step] = {}


	def on_before_optimizer_step(self, optimizer):
		# Compute the 2-norm for each layer
		# If using mixed precision, the gradients are already unscaled here

		norms = {}
		for module in (self.encoders, self.decoders):
			for name, layer in module.items():
				d = {f"{name}-{k}": v for k,v in grad_norm(layer, norm_type=2).items()}
				norms.update(d)

		norms.update(grad_norm(self.hidden, norm_type=2))
		norms.update(grad_norm(self.projector, norm_type=2))
		norms.update(grad_norm(self.variational_net, norm_type=2))

		self.log_dict(norms)
	
	def load_state_dict(self, state_dict: Mapping[str, Any], strict: bool = True):

		if 'variational_net.counter' not in state_dict:
			state_dict['variational_net.counter'] = torch.as_tensor(0)

		return super().load_state_dict(state_dict, strict)

	def load_state_dict(self, state_dict: Mapping[str, Any], strict: bool = True):
		if not 'variational_net.counter' in state_dict:
			state_dict['variational_net.counter'] = torch.as_tensor(0, dtype=torch.int64)
		return super().load_state_dict(state_dict, strict)


