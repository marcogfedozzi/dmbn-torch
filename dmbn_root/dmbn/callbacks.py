
from typing import Any
from lightning.pytorch.utilities.types import STEP_OUTPUT
import torch
import lightning.pytorch as pl
from functools import partial
from lightning.pytorch.utilities.rank_zero import rank_zero_only

from dmbn.visualize import plot_frames_observed_target_generated, save_joints_target_generated, plot_joints_observed_target_generated
from dmbn.modules import reshape_padded_td, expand_time_indexes
import abc



class PeriodicCallback(pl.Callback, abc.ABC):
	def __init__(self, period) -> None:
		"""`keep_all_on_epochs` stores all the data of the epoch, otherwise only the last one is kept."""
		super().__init__()
		self.period = period
		self.next_step = {'train': 0, 'validation': 0, 'test': 0}
		
		# initialize all step-specific methods as partials of the on_x... ones
		for s in self.next_step.keys():
			setattr(self, f'on_{s}_epoch_end', partial(getattr(self, f'on_x_epoch_end'), step=s))

	@rank_zero_only
	def on_x_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule, step: str) -> None:
		if len(pl_module.step_data[step]) == 0 or 'observation' not in pl_module.step_data[step]:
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
	def __init__(self, period, fig_save_dir, modality_names, ppc_encoder, time_as_channel=True, has_var=True) -> None:
		super().__init__(period)
		self.fig_save_dir = fig_save_dir
		self.ne_from_last = 0
		self.modality_names = modality_names
		self.ppc_encoder = ppc_encoder
		self.time_as_channel = time_as_channel
		self.has_var = has_var

	@rank_zero_only
	def _func_(self, step, epoch, data):
		"""Plot"""
		if len(data) == 0: return

		plot_frames_observed_target_generated(
			data['observation'][self.modality_names[0]].detach().cpu(),
			data['y_hat'][self.modality_names[0]].detach().cpu(),
			data['target'][self.modality_names[0]].detach().cpu(),
			data['obs_times'].detach().cpu(),
			data['tgt_times'].detach().cpu(),
			title_prefix=f"{step}_Epoch_{epoch}",
			savepath=self.fig_save_dir
		)
		
		plot_joints_observed_target_generated(
			data['observation'][self.modality_names[1]].detach().cpu(),
			data['y_hat'][self.modality_names[1]].detach().cpu(),
			data['target'][self.modality_names[1]].detach().cpu(),
			data['obs_times'].detach().cpu(),
			data['tgt_times'].detach().cpu(),
			data['obs_lens'].detach().cpu(),
			data['tgt_lens'].detach().cpu(),
			dirname=f"{step}_Epoch_{epoch}",
			title_prefix=self.modality_names[1],
			savepath=self.fig_save_dir,
			save_name=self.modality_names[1],
			ppc_encoder=self.ppc_encoder,
			time_as_channel=self.time_as_channel,
			has_var=self.has_var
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
	
	@rank_zero_only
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
	
	@rank_zero_only
	def _func_(self, step, epoch, _):
		"""
		Add all the variational embeddings found in this training epoch, together
		with their action label and last target frame, to Tensorboard logger.
		"""

		# TODO: multiple 'z' values could be sampled from pz and logged

		out_imgs_list_ 	= []
		mat_list_post_ 	= []
		mat_list_pre_ 	= []
		labels_list_ 	= []

		for out in self.epoch_data[step]: # for is slow, but necessary given the different sizes of each time sequence
			time_lens_ = out['tgt_lens']

			tgt_times_, ind = torch.sort(out['tgt_times'].cpu(), dim=1, descending=True)

			out_imgs_ 	= out['target']['frame'][:,:].cpu()

			out_imgs_ 	= out_imgs_.view(-1, *list(out_imgs_.shape[2:]))
			indexes_ 	= torch.arange(0, time_lens_.shape[0])*max(time_lens_)+ind[:,0]

			out_imgs_list_.append(torch.index_select(
					out_imgs_, 0, indexes_
				).squeeze(1))
			
			mat_list_post_.append(out['pz_post'].squeeze(1))
			mat_list_pre_.append(out['pz_pre'].squeeze(1))

			labels_list_+=out['label'].tolist()
			
		metadata	= labels_list_
		mat_post 	= torch.cat(mat_list_post_)
		mat_pre 	= torch.cat(mat_list_pre_)
		label_img 	= torch.cat(out_imgs_list_)[:,:3]
		

		self.logger.add_embedding(
			mat=mat_post,
			metadata=metadata,
			label_img=label_img,
			global_step=epoch,
			tag='latent-distribution-post'
		)
		self.logger.add_embedding(
			mat=mat_pre,
			metadata=metadata,
			label_img=label_img,
			global_step=epoch,
			tag='latent-distribution-pre'
		)

	def on_train_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
		self._func_('train', trainer.current_epoch, None)
	
# WARN: not yet implemented due to torch complaining about Dict input
class LogGraph(pl.Callback):
	def __init__(self, logger, dataloader) -> None:
		super().__init__()
		self.logger = logger.experiment
		self.fake_data = next(iter(dataloader))

	def on_sanity_check_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
		self.logger.add_graph(pl_module, self.fake_data)

class UpdateDatamoduleEpochCallback(pl.Callback):
	@rank_zero_only
	def on_train_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
		trainer.datamodule.set_current_epoch(trainer.current_epoch)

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
	