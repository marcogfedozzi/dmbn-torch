from typing import Any, Optional
from lightning.pytorch.utilities.types import STEP_OUTPUT
import torch
import lightning.pytorch as pl
import logging
from functools import partial
import os

from dmbn.modules.dmbn_modules import DMBNLoss, MultimodalWeightSamplerFabricator
from dmbn.modules.net_components import MultimodalWeighter
from dmbn.variational_model import VMEnsamble
from dmbn.lit_AE import LitAE

# Model structure:
from dmbn.model import IMeanVarianceEstimator
from dmbn.modules import (
	DMBNOriginalFrameFabricator, 
	DMBNOriginalJointFabricator, 
	DMBNOriginalHiddenFabricator, 
	MultimodalWeightSamplerFabricator, MultimodalWeighter)

from hydra.utils import get_original_cwd, to_absolute_path

IS_PYTORCH_2 = int(torch.__version__.split('.')[0]) >= 2

class LitDMBN(pl.LightningModule, IMeanVarianceEstimator):
	def __init__(self, args, print_logger=None) -> None:
		super().__init__()

		self.save_hyperparameters()
		model_kwargs = args.model
		self.train_kwargs = args.train


		self.name = args.model.name
		self.modality_names = args.model.modality_names
		self.image_subnet_kwargs = args.model.image_subnet

		self.print_logger = print_logger if print_logger is not None else logging.getLogger(__name__)


		if not hasattr(args.model, 'pretrained_AE_name') or args.model.pretrained_AE_name is None:
			self.encoders[self.modality_names[0]], self.decoders[self.modality_names[0]] = DMBNOriginalFrameFabricator(
													**model_kwargs,
													backbone_layers_dict=self.backbone_layers)()
			self.encoders[self.modality_names[1]], self.decoders[self.modality_names[1]] = DMBNOriginalJointFabricator( 
													**model_kwargs)()
		else:
			ae_path = os.path.join(to_absolute_path(args.model.pretrained_AE_path), args.model.pretrained_AE_name, 'models', 'last.ckpt')
			self.print_logger.info(f"Loading and freezing pretrained AE from checkpoint {ae_path}")
			backbone = LitAE.load_from_checkpoint(ae_path, strict=False)
			backbone.freeze()
			self.encoders, self.decoders = backbone.encoders, backbone.decoders
		
		self.hidden, self.projector_in_features = DMBNOriginalHiddenFabricator(
										"hidden", 
										hidden_size=model_kwargs.embedding_size, output_size=model_kwargs.merged_size, 
										npf_kwargs=model_kwargs.npf_kwargs, time_kwargs=model_kwargs.time_kwargs)()
		
		self.emb_len_before_xnp = model_kwargs.embedding_size
		self.emb_len_after_xnp 	= self.projector_in_features
		self.emb_len_before_decoding = model_kwargs.merged_size


		self.has_variance = model_kwargs.split_head

		self.is_attentive = model_kwargs.npf_kwargs.name == 'AttnCNP'
		self.time_as_channel = model_kwargs.time_kwargs.time_encoding == 'channel'
		self.is_variational = model_kwargs.variational_subnet.beta != None

		self.variational_net = VMEnsamble(
			emb_len=self.emb_len_before_xnp,
			input_channels=(model_kwargs.frame_size[0], model_kwargs.joint_size[0]),
			projector_sizes=(self.emb_len_after_xnp, self.emb_len_before_decoding),
			batch_first=True,
			**model_kwargs.variational_subnet
		)

		self.criterion = DMBNLoss(
			weights={'frame':1.0, 'joint':1.0}, criterion_type=self.train_kwargs.loss, 
			beta=self.train_kwargs.loss_beta, variance_type="log", modalities=self.modality_names
		)

		self.mmw_sampler: MultimodalWeighter = MultimodalWeightSamplerFabricator(model_kwargs.mmw_sampler, self.modality_names)()

		self.context = {"time": None}
		self.step_data = {"train": {}, "validation": {}, "test": {}} # contains the input and output of the current step
		for s in self.step_data.keys():
			setattr(self, f'on_{s}_batch_start', partial(getattr(self, f'on_x_batch_start'), step=s))

		self.automatic_optimization = False

		self.varlayers_wait 	= self.train_kwargs.wait
		self.varlayers_warmup 	= self.train_kwargs.warmup

		self.init_variance_layers(self.has_variance)

	def configure_optimizers(self) -> Any:

		base_params 	= (p for m in self.base_layers.values() 		for p in m.parameters())
		mu_params 		= (p for m in self.mean_layers.values() 		for p in m.parameters())
		psvar_params 	= (p for m in self.variance_layers.values() 	for p in m.parameters())
		
		pgroups_ = [
			{'params': base_params},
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
				self.train_kwargs.lr_cycle, mode="triangular2", cycle_momentum=False)
	
		optimizers.append(optimizer)
		lr_schedulers.append(lr_scheduler)

		# Variance Head
		# 
		if self.has_variance:
			wt_ = self.varlayers_wait
			wm_ = self.varlayers_warmup
			# Find the first cycle peak after the wait+warmup epochs
			wf_ = ((wt_+wm_) // self.train_kwargs.lr_cycle +1 ) * self.train_kwargs.lr_cycle

			if ((wt_+wm_) // self.train_kwargs.lr_cycle) % 2 == 0:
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
					self.train_kwargs.lr_cycle, mode="triangular2", cycle_momentum=False)
			],
			(wt_, wm_, wf_))

			optimizers.append(lr_psvar_optimizer)
			lr_schedulers.append(lr_psvar_scheduler)
		
		
		if self.is_variational:
			variational_optimizer = torch.optim.AdamW(self.variational_net.parameters(), lr=1e-3, weight_decay=1e-3)

			# Variational Net scheduler:
			# - constant at 0 until `wait` epochs
			# - grows from zero to `lr` in warmup epochs
			# - decays exponantially afterwards

			wt_ = self.variational_net.wait
			wm_ = self.variational_net.warmup
			variational_lr_scheduler = torch.optim.lr_scheduler.SequentialLR(variational_optimizer,
				[
					torch.optim.lr_scheduler.ConstantLR(variational_optimizer, 0.0, total_iters=wt_),
					torch.optim.lr_scheduler.LinearLR(variational_optimizer, start_factor=1e-6, end_factor=1, total_iters=wm_),
					torch.optim.lr_scheduler.ExponentialLR(variational_optimizer, 0.98)
				],
				(wt_, wm_)
			)
			optimizers.append(variational_optimizer)
			lr_schedulers.append(variational_lr_scheduler)
		
		# TODO: add slow start to attentive layers only
		#if self.train_kwargs.lr_slow_start > 0:
		#	milestone = int(self.train_kwargs.lr_slow_start)
		#	lr_scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer,
		#		[
		#			torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1e-6, end_factor=1, total_iters=milestone),
		#			lr_scheduler
		#		],
		#		[milestone]
		#	)
		#	self.print_logger.info(f"Sequential LR Scheduler with milestone at {milestone}")


		#### Backbone LR Scheduler ####

		self.print_logger.debug(f"Backbone layers: {self.backbone_layers.keys()}")

		if self.backbone_layers != {}:
			backbone_optimizer = torch.optim.Adam([{'params': (p for m in self.backbone_layers.values() for p in m.parameters())}], lr=1e-5)
			backbone_lr_scheduler = torch.optim.lr_scheduler.LinearLR(backbone_optimizer, start_factor=1e-6, end_factor=1, total_iters=self.model.image_subnet_kwargs.warmup)
			
			optimizers.append(backbone_optimizer)
			lr_schedulers.append(backbone_lr_scheduler)

		return optimizers, lr_schedulers
	
	def forward(self, batch, n_samples=None, weighted=False, state=None) -> Any:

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
			hz 	= self.variational_net.project(h, zi.unsqueeze(1), state)
			yield self.decode(hz, batch['tgt_lens'])
	
	
	def _get_bw_(self, iter_out, batch, compare_fn):
		out_y_hat = None
		curr_loss = float('inf')

		for y_hat in iter_out:
			loss = self.criterion(y_hat, batch['target'], batch['tgt_lens'])

			if compare_fn(loss, curr_loss):
				curr_loss = loss
				out_y_hat = y_hat
		return out_y_hat, curr_loss
	
	def get_best(self, iter_out, batch):
		"""Return the best prediction from the multiple samples of the variational model during validation"""
		return self._get_bw_(iter_out, batch, lambda x, y: x < y)
	
	def get_worst(self, iter_out, batch):
		"""Return the worst prediction from the multiple samples of the variational model during validation"""

		return self._get_bw_(iter_out, batch, lambda x, y: x > y)
	
	def get_rand(self, iter_out, batch=None):
		"""Return a random prediction from the multiple samples of the variational model"""
		return next(iter_out)

	
	def training_step(self, batch, batch_idx) -> STEP_OUTPUT:
		# in training the variational model is FCN that takes the average embedding as input and produces an output
		opts = self.optimizers()
		for opt in opts:
			opt.zero_grad()

		y_hat = self.get_rand(self(batch, weighted=True), batch)

		# Loss is the sum of NLLLoss and KLDiv of the inference model
		nllloss = self.criterion(y_hat, batch['target'], batch['tgt_lens'])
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
		for sched in scheds:
			sched.step()

		self.mmw_sampler.step()
		# self.training_variational_model.warm()

		try: self.criterion.step() # for warmup
		except AttributeError(): pass

	def on_validation_start(self) -> None:
		return super().on_validation_start()

	def validation_step(self, batch, batch_idx) -> STEP_OUTPUT:
		# in validation the variational model simply samples from unitary Normal distribution

		y_hat, nllloss = self.get_best(self(batch), batch)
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

		y_hat, nllloss = self.get_best(self(batch), batch)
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


