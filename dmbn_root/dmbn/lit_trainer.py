from typing import Any, Optional
from lightning.pytorch.utilities.types import STEP_OUTPUT
import torch
import lightning.pytorch as pl
import logging
from functools import partial

from dmbn.modules.dmbn_modules import DMBNLoss
from dmbn.visualize import plot_observed_target_generated, save_joints_target_generated
from dmbn.modules import reshape_padded_td, expand_time_indexes
from dmbn import DMBN
from dmbn.variational_model import get_variational_models
import abc

IS_PYTORCH_2 = int(torch.__version__.split('.')[0]) >= 2

class LitDMBN(pl.LightningModule):
	def __init__(self, model_kwargs, train_kwargs, print_logger, modalities=('frame', 'joint')) -> None:
		super().__init__()
		self.save_hyperparameters()
		self.train_kwargs = train_kwargs
		self.variational_kwargs = model_kwargs.variational_kwargs
		self.print_logger = print_logger

		self.model = model = DMBN(**model_kwargs, warmup=train_kwargs.warmup)
		self.name = self.model.name

		has_var = model_kwargs.split_head

		self.is_attentive = model_kwargs.npf_kwargs.name == 'AttnCNP'
		self.time_as_channel = model_kwargs.time_kwargs.time_encoding == 'channel'
		self.is_variational = model_kwargs.variational_kwargs.beta != None
		self.vm_valid_samples = model_kwargs.variational_kwargs.get('valid_samples', 1)


		self.training_variational_model, self.validation_variational_model = get_variational_models(
			model_kwargs.variational_kwargs.capacity,
			self.model.emb_len_before_xnp,
			(model_kwargs.frame_size[0], model_kwargs.joint_size[0]),
			(self.model.emb_len_after_xnp, self.model.emb_len_before_decoding),
			beta=model_kwargs.variational_kwargs.beta,
			deep=model_kwargs.variational_kwargs.deep,
			warmup=self.variational_kwargs.warmup
		)

		if model_kwargs.variational_kwargs.beta == None:
			self.get_vm_input = lambda h_obs, _, __: h_obs
		elif model_kwargs.variational_kwargs.deep==False:
			self.get_vm_input = self._get_variational_input_
		else:
			self.get_vm_input = lambda _, tgt, __: list(tgt.values())

		#self.print_logger.debug(f"#############\n{self.training_variational_model}\n#############")

		if IS_PYTORCH_2:
			if self.train_kwargs.compile:
				self.print_logger.debug(f"Attempting to compile model as pytorch version is {torch.__version__}")
				try:
					self.model = torch.compile(self.model, backend='eager', mode='reduce-overhead')
					torch._dynamo.config.log_level=logging.ERROR
					#torch._dynamo.config.verbose=True
					# https://pytorch.org/docs/master/compile/troubleshooting.html#torchdynamo-errors
				except AttributeError as e:
					self.print_logger.debug(f"Unable to compile the model, will fall back to eager execution. {e}")
				else:
					self.print_logger.debug("Model successfuly compiled")

		self.criterion = DMBNLoss(
			weights={'frame':1.0, 'joint':1.0}, criterion_type=self.train_kwargs.loss, 
			beta=self.train_kwargs.loss_beta, variance_type="log", modalities=modalities
		)
	
		self.context = {"time": None}
		self.step_data = {"train": {}, "validation": {}, "test": {}} # contains the input and output of the current step
		for s in self.step_data.keys():
			setattr(self, f'on_{s}_batch_start', partial(getattr(self, f'on_x_batch_start'), step=s))

		self.automatic_optimization = False

		self.print_logger.debug(f"#############\n{model}\n#############\n{self.training_variational_model}\n#############")

		self.print_logger.info(f"Model warmup status: {'HOT' if model.hot else 'COLD'}")


	def configure_optimizers(self) -> Any:

		has_var = self.model.variance_layers != {}

		pgroups_ = [
			{'params': (p for m in self.model.base_layers.values() for p in m.parameters())},
			{'params': (p for m in self.model.mean_layers.values() for p in m.parameters())},
		]
		trisched_low_ 	= [1e-3, 1e-2]
		trisched_high_ 	= [1e-3, 1e-4]

		if has_var:
			pgroups_.append({'params': (p for m in self.model.variance_layers.values() for p in m.parameters()), 
				'lr': 1e-9 if IS_PYTORCH_2 else 1e-3, 'weight_decay': 1e-1})
			trisched_low_ 	= [1e-3, 1e-3, 1e-9]
			trisched_high_ 	= [1e-3, 1e-9, 1e-3]

		optimizer = torch.optim.Adam(pgroups_, lr=1e-3)

		
		#### Variational LR Scheduler ####

		lr_scheduler = None
		if IS_PYTORCH_2:
			# NOTE: add this only if pytorch ver > 2.0 (pickle error for lower ver)
			lr_scheduler = torch.optim.lr_scheduler.CyclicLR(optimizer, 
				trisched_low_, trisched_high_,
				self.train_kwargs.lr_cycle, mode="triangular2", cycle_momentum=False)
		
			self.print_logger.info(f"LR Scheduler with lr cycle {self.train_kwargs.lr_cycle}")
		
		if self.train_kwargs.lr_slow_start > 0:
			milestone = int(self.train_kwargs.lr_slow_start)
			lr_scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer,
				[
					torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1e-6, end_factor=1, total_iters=milestone),
					lr_scheduler
				],
				[milestone]
			)
			self.print_logger.info(f"Sequential LR Scheduler with milestone at {milestone}")
			
		variational_optimizer = torch.optim.Adam(self.training_variational_model.parameters(), lr=1e-3, weight_decay=1e-3)

		# Variational Net scheduler:
		# - constant at 0 until `wait` epochs
		# - grows from zero to `lr` in warmup epochs
		# - decays exponantially afterwards

		wt_ = self.variational_kwargs.wait
		wm_ = self.variational_kwargs.warmup
		variational_lr_scheduler = torch.optim.lr_scheduler.SequentialLR(variational_optimizer,
			[
				torch.optim.lr_scheduler.ConstantLR(variational_optimizer, 0.0, total_iters=wt_),
				torch.optim.lr_scheduler.LinearLR(variational_optimizer, start_factor=1e-6, end_factor=1, total_iters=wm_),
				torch.optim.lr_scheduler.ExponentialLR(variational_optimizer, 0.98)
			],
			(wt_, wm_)
		)

		opts = [optimizer, variational_optimizer]
		scheds = [lr_scheduler, variational_lr_scheduler]

		#### Backbone LR Scheduler ####

		self.print_logger.debug(f"Backbone layers: {self.model.backbone_layers.keys()}")

		if self.model.backbone_layers != {}:
			backbone_optimizer = torch.optim.Adam([{'params': (p for m in self.model.backbone_layers.values() for p in m.parameters())}], lr=1e-5)
			backbone_lr_scheduler = torch.optim.lr_scheduler.LinearLR(backbone_optimizer, start_factor=1e-6, end_factor=1, total_iters=self.model.image_subnet_kwargs.warmup)
			opts.append(backbone_optimizer)
			scheds.append(backbone_lr_scheduler)

		return opts, scheds

	def _get_variational_input_(self, h_obs, tgt, tgt_lens):
		"""
		Note that the variational inference model should take as input the *target*
		sequence, in order to have a correct estimation of the posterior distribution
		of the latent variable.
		
		See: 	Denton, Emily, and Rob Fergus. "Stochastic video generation with a learned prior." 
					International conference on machine learning. PMLR, 2018.
		"""

		# TODO: if target includes observations do not pass them through the net twice
		
		e = self.model.encode(tgt, tgt_lens)

		return e
	
	def forward(self, batch, variational_model, n_samples=1) -> Any:
		
		e = self.model.encode(batch['observation'], batch['obs_lens'])

		self.context['time'] =  batch['obs_times']

		h = self.model.xnp(e, batch['obs_lens'], batch['tgt_times'], batch['tgt_lens'], context=self.context)

		# (optional) Variational information addition
		e_t = self.get_vm_input(e, batch['target'], batch['tgt_lens'])
		pz 	= variational_model(e_t, batch['tgt_lens'])
		z 	= variational_model.sample(pz, n_samples)
		for i in range(n_samples):
			hz 	= variational_model.project(h, z[:,i].unsqueeze(1))
			yield self.model.decode(hz, batch['tgt_lens']), pz
	
	
	def _get_bw_(self, iter_out, batch, compare_fn):
		out_y_hat = None
		curr_loss = float('inf')

		for y_hat, pz in iter_out:
			loss = self.criterion(y_hat, batch['target'], batch['tgt_lens']) + self.validation_variational_model.loss(pz)

			if compare_fn(loss, curr_loss):
				curr_loss = loss
				out_y_hat = y_hat
		return out_y_hat, pz, curr_loss
	
	def get_best(self, iter_out, batch):
		"""Return the best prediction from the multiple samples of the variational model during validation"""
		return self._get_bw_(iter_out, batch, lambda x, y: x < y)
	
	def get_worst(self, iter_out, batch):
		"""Return the worst prediction from the multiple samples of the variational model during validation"""

		return self._get_bw_(iter_out, batch, lambda x, y: x > y)
	
	def get_rand(self, iter_out, batch):
		"""Return a random prediction from the multiple samples of the variational model"""
		return next(iter_out)

	
	def training_step(self, batch, batch_idx) -> STEP_OUTPUT:
		# in training the variational model is FCN that takes the average embedding as input and produces an output
		opts = self.optimizers()
		for opt in opts:
			opt.zero_grad()

		y_hat, pz = self.get_rand(self(batch, variational_model=self.training_variational_model), batch)

		# Loss is the sum of NLLLoss and KLDiv of the inference model
		nllloss = self.criterion(y_hat, batch['target'], batch['tgt_lens'])
		kldivloss = self.training_variational_model.loss(pz)
		loss = nllloss + kldivloss

		self.manual_backward(loss)
		for opt in opts:
			opt.step()

		self.log("train_nllloss_loss", 	nllloss, 	on_step=False, on_epoch=True, prog_bar=False, logger=True)
		self.log("train_klvdiv_loss", 	kldivloss, 	on_step=False, on_epoch=True, prog_bar=False, logger=True)
		self.log("train_loss", 			loss, 		on_step=False, on_epoch=True, prog_bar=True,  logger=True)

		p = {'loss': loss,'y_hat': y_hat, 'pz': pz}
		self.step_data['train'] = batch
		self.step_data['train'].update(p)

		return p
	
	def on_train_epoch_end(self) -> None:
		super().on_train_epoch_end()

		scheds = self.lr_schedulers()
		for sched in scheds:
			sched.step()
	
		self.model.warm()
		# self.training_variational_model.warm()

		try: self.criterion.step() # for warmup
		except AttributeError(): pass

	def on_validation_start(self) -> None:
		return super().on_validation_start()

	def validation_step(self, batch, batch_idx) -> STEP_OUTPUT:
		# in validation the variational model simply samples from unitary Normal distribution

		y_hat, _, loss = self.get_best(self(batch, variational_model=self.validation_variational_model, n_samples=self.vm_valid_samples), batch)

		self.log("valid_loss", loss, on_step=False, on_epoch=True, prog_bar=True, logger=True)

		p = {'loss': loss,'y_hat': y_hat}
		self.step_data['validation'] = batch
		self.step_data['validation'].update(p)

		return p
	
	def test_step(self, batch, batch_idx) -> STEP_OUTPUT | None:
		"""The model outputs can be accessed through the `test_step_outputs` attribute."""

		y_hat, pz, loss = self.get_best(self(batch, variational_model=self.validation_variational_model, n_samples=self.vm_valid_samples), batch)


		self.log("test_loss", loss, on_step=False, on_epoch=True, prog_bar=True, logger=True)

		p = {'loss': loss,'y_hat': y_hat, 'pz': pz}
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

############## Callbacks ##############



#class SharedCallbackMem():
#	def __init__(self, keep_all_on_epochs=False):
#		self.kaop = keep_all_on_epochs
#		self.data = {'train': [], 'valid': [], 'test': []}
#		self.epoch = {k: -1 for k in self.data.keys()}
#		self.batch_idx = {k: -1 for k in self.data.keys()}
#	
#	def __getitem__(self, step):
#		return self.data[step]
#	
#	def write(self, data, step, epoch, batch_idx):
#
#		if 	self.epoch[step] > epoch or \
#			(self.epoch[step] == epoch and self.batch_idx[step] >= batch_idx): # write only once per epoch
#			return
#	
#		if self.epoch[step] < epoch:
#			self.data[step].clear() # clear the data of the previous epoch
#		
#		# if kaop is False, then only the first batch is kept
#		# otherwise all the batches are kept
#		if self.kaop or batch_idx == 0:
#			self.data[step].append(self._data_to_cpu_(data))
#		
#		self.batch_idx[step] = batch_idx
#		self.epoch[step] = epoch
	

class PeriodicCallback(pl.Callback, abc.ABC):
	def __init__(self, period) -> None:
		"""`keep_all_on_epochs` stores all the data of the epoch, otherwise only the last one is kept."""
		super().__init__()
		self.period = period
		self.next_step = {'train': 0, 'validation': 0, 'test': 0}
		
		# initialize all step-specific methods as partials of the on_x... ones
		for s in self.next_step.keys():
			setattr(self, f'on_{s}_epoch_end', partial(getattr(self, f'on_x_epoch_end'), step=s))

	
	def on_x_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule, step: str) -> None:
		if len(pl_module.step_data[step]) == 0: 
			return
		if trainer.current_epoch - self.next_step[step] < 0: return
		
		self.next_step[step] += self.period
		
		self._func_(step, trainer.current_epoch, pl_module.step_data[step])

	def on_train_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
		super().on_train_end(trainer, pl_module)
		self._func_('train', trainer.current_epoch, pl_module.step_data['train'])
		self._func_('validation', trainer.current_epoch, pl_module.step_data['validation'])
	
	@abc.abstractclassmethod
	def _func_(self, step, epoch, data):
		pass



class StoreEpochCallback(PeriodicCallback):
	def __init__(self, period, steps_to_store=('train', 'validation', 'test')):
		super().__init__(period)
		self.epoch_data = {k: [] for k in steps_to_store} # will live in the cpu
		# ^ this causes slow downs on the callback execution, but saves GPU memory

		for s in self.epoch_data.keys():
			for m in ['epoch_start', 'batch_end']:
				setattr(self, f'on_{s}_{m}', partial(getattr(self, f'on_x_{m}'), step=s))
		
	def _data_to_cpu_(self, data):
		new_data = {}
		for k, v in data.items():
			if isinstance(v, torch.Tensor):
				new_data[k] = v.detach().cpu()
			elif isinstance(v, dict):
				new_data[k] = {}
				for kk, vv in v.items():
					new_data[k][kk] = vv.detach().cpu()
			else:
				new_data[k] = v
		return new_data

	def on_x_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule, step: str) -> None:
		getattr(super(),f"on_{step}_epoch_start")(trainer, pl_module)
		self.epoch_data[step] = []
	
	def on_x_batch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule, outputs: STEP_OUTPUT | None, batch: Any, batch_idx: int, step: str) -> None:
		"""
		Concatenate the data of the current step to that of the epoch
		
		self.epoch_data[step] is a list of dict of tensors (or dict of dict of tensors), 
		whose length equals the number of steps in the epoch.
		"""

		self.epoch_data[step].append(self._data_to_cpu_(pl_module.step_data[step]))

		getattr(super(),f"on_{step}_batch_end")(trainer, pl_module, outputs, batch, batch_idx)
	
	def _func_(self, step, epoch, data):
		"""Noop"""
		pass

################

class PlotCallback(PeriodicCallback):
	def __init__(self, period, fig_save_dir, modality_names) -> None:
		super().__init__(period)
		self.fig_save_dir = fig_save_dir
		self.ne_from_last = 0
		self.modality_names = modality_names
	
	def _func_(self, step, epoch, data):
		"""Plot"""

		plot_observed_target_generated(
			data['observation'][self.modality_names[0]].detach().cpu(),
			data['y_hat'][self.modality_names[0]].detach().cpu(),
			data['target'][self.modality_names[0]].detach().cpu(),
			data['obs_times'].detach().cpu(),
			data['tgt_times'].detach().cpu(),
			title_prefix=f"{step}_Epoch_{epoch}",
			savepath=self.fig_save_dir
		)

		save_joints_target_generated(
			data['y_hat'][self.modality_names[1]].detach().cpu(),
			data['target'][self.modality_names[1]].detach().cpu(),
			data['tgt_times'].detach().cpu(),
			dirname=f"{step}_Epoch_{epoch}",
			savepath=self.fig_save_dir,
			has_var=data['y_hat'][self.modality_names[0]].shape[-3]>3
			)
		
class PrintCallback(PeriodicCallback):
	def __init__(self, period, logger):
		super().__init__(period)
		self.print_logger = logger
	
	def _func_(self, step, _, data):
		"""Print"""

		idx = expand_time_indexes(data['tgt_lens'].detach().cpu(), data[step]['target']["frame"].detach().cpu().shape[1])
		td_tgt = reshape_padded_td(data['target']["frame"].detach().cpu(), idx).permute((1, 0, 2, 3))
		td_gen = reshape_padded_td(data['y_hat']["frame"].detach().cpu(), idx).permute((1, 0, 2, 3))

		td_tgt = td_tgt.reshape((td_tgt.shape[0], -1))
		td_gen = td_gen.reshape((td_gen.shape[0], -1))

		has_var = td_gen.shape[0] > 3

		if self.print_logger is None: return
		self.print_logger.debug(f"mean value in frames: " + \
				f"TGT[{td_tgt[:3].detach().cpu().mean(1).numpy()}] vs " + \
				f"GEN[{td_gen[:3].detach().cpu().mean(1).numpy()}] " + \
				f"VAR[{td_gen[3:].detach().cpu().mean(1).numpy() if has_var else 'None'}]" 
		)
		self.print_logger.debug(f"max value in frames: " + \
				f"TGT[{td_tgt[:3].detach().cpu().max(1)[0].numpy()}] vs " + \
				f"GEN[{td_gen[:3].detach().cpu().max(1)[0].numpy()}] " + \
				f"VAR[{td_gen[3:].detach().cpu().max(1)[0].numpy() if has_var else 'None'}]"
		)




class LogEmbeddingCallback(StoreEpochCallback):
	def __init__(self, period, logger):
		super().__init__(period, steps_to_store=('train',))
		self.logger = logger.experiment

		for m in ['epoch_start',' batch_start', 'batch_end', 'epoch_end']:
			for s in ('validation', 'test'):
				setattr(self, f'on_{s}_{m}', lambda *args, **kwargs: None)
		
	def _func_(self, step, epoch, _):
		"""
		Add all the variational embeddings found in this training epoch, together
		with their action label and last target frame, to Tensorboard logger.
		"""

		# TODO: multiple 'z' values could be sampled from pz and logged

		out_imgs_list_ 	= []
		mat_list_d_ 	= []
		# mat_list_s_ 	= []
		labels_list_ 	= []

		for out in self.epoch_data[step]: # for is slow, but necessary given the different sizes of each time sequence
			time_lens_ = out['tgt_lens']

			tgt_times_, ind = torch.sort(out['tgt_times'].cpu(), dim=1, descending=True)
			#print(f"#####\n{ind=}{tgt_times_=}\n#####")

			out_imgs_ 	= out['target']['frame'][:,:].cpu()
			#print(f"#####\n{out_imgs_[:,:,3,0,0]=}\n#####")

			out_imgs_ 	= out_imgs_.view(-1, *list(out_imgs_.shape[2:]))
			indexes_ 	= torch.arange(0, time_lens_.shape[0])*max(time_lens_)+ind[:,0]
			#print(f"#####\n{out_imgs_[:,3,0,0]=}\n#####")

			#print(f"#####\n{indexes_=}\n#####")

			out_imgs_list_.append(torch.index_select(
					out_imgs_, 0, indexes_
				).squeeze(1))
			
			mat_list_d_.append(out['pz'].squeeze(1))
			#mat_list_s_.append(out['z'].squeeze(1))

			labels_list_+=out['label'].tolist()
			
		metadata	= labels_list_
		mat_d 		= torch.cat(mat_list_d_)
		#mat_s 		= torch.cat(mat_list_s_)
		label_img 	= torch.cat(out_imgs_list_)[:,:3]
		
		#print(f"#####\n{out_imgs_[:,3,0,0]=}\n#####")
	
		#print(f"####\n{output[-1]['target']['frame'].shape=}{out_imgs_.shape=}{output[-1]['tgt_lens']=}\n####")

		self.logger.add_embedding(
			mat=mat_d,
			metadata=metadata,
			label_img=label_img,
			global_step=epoch,
			tag='latent-distribution'
		)
		# self.logger.add_embedding(
		# 	mat=mat_s,
		# 	metadata=metadata,
		# 	label_img=label_img,
		# 	global_step=epoch,
		# 	tag='latent-sample'
		# )

	def on_train_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
		self._func_('train', trainer.current_epoch, None)
	
# WARN: not yat implemented due to torch complaining about Dict input
class LogGraph(pl.Callback):
	def __init__(self, logger, dataloader) -> None:
		super().__init__()
		self.logger = logger.experiment
		self.fake_data = next(iter(dataloader))

	def on_sanity_check_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
		self.logger.add_graph(pl_module, self.fake_data)

class UpdateDatamoduleEpochCallback(pl.Callback):
	def on_train_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
		trainer.datamodule.set_current_epoch(trainer.current_epoch)