from typing import Any, Optional
from lightning.pytorch.utilities.types import STEP_OUTPUT
import torch
import torch.nn as nn
import lightning.pytorch as pl
import logging

from dmbn.modules.dmbn_modules import DMBNLoss
from dmbn.dataset.dataset import obs_tgt_dict_to, unique_times
from dmbn.visualize import plot_observed_target_generated, save_joints_target_generated
from dmbn.modules import reshape_padded_td, expand_time_indexes
from dmbn import DMBN

IS_PYTORCH_2 = int(torch.__version__.split('.')[0]) >= 2
TO_COMPILE = False # TODO: have yet to optimize the graph of the net


class LitDMBN_Trainer(pl.LightningModule):
	def __init__(self, model_kwargs, train_kwargs, logger) -> None:
		super().__init__()
		self.train_kwargs = train_kwargs
		self.logger = logger

		self.model = model = DMBN(**model_kwargs)


		if IS_PYTORCH_2:
			torch.set_float32_matmul_precision('high')
			if self.train_kwargs.compile:
				self.logger.debug(f"Attempting to compile model as pytorch version is {torch.__version__}")
				try:
					self.model = torch.compile(self.model, backend='eager', mode='reduce-overhead')
					torch._dynamo.config.log_level=logging.ERROR
					#torch._dynamo.config.verbose=True
					# https://pytorch.org/docs/master/compile/troubleshooting.html#torchdynamo-errors
				except AttributeError as e:
					self.logger.debug(f"Unable to compile the model, will fall back to eager execution. {e}")
				else:
					self.logger.debug("Model successfuly compiled")

		self.criterion = DMBNLoss(weights={'frame':1.0, 'joint':1.0}, criterion_type="gnllloss-beta", beta=0.5, variance_type="log")

		self.training_step_outputs = []
		self.validation_step_outputs = []

		logger.info(f"Model warmup status: {'HOT' if model.hot else 'COLD'}")

		self.save_hyperparameters()

	def configure_optimizers(self) -> Any:
		optimizer = torch.optim.Adam([
		{'params': (p for m in self.model.base_layers.values() for p in m.parameters())},
		{'params': (p for m in self.model.mean_layers.values() for p in m.parameters())},
		{'params': (p for m in self.model.variance_layers.values() for p in m.parameters()), 
   			'lr': 1e-9 if IS_PYTORCH_2 else 1e-3, 'weight_decay': 1e-1},
		],
		lr=1e-3)

		lr_scheduler = None
		if IS_PYTORCH_2:
			# NOTE: add this only if pytorch ver > 2.0 (pickle error for lower ver)
			lr_scheduler = torch.optim.lr_scheduler.CyclicLR(optimizer, 
				[1e-3, 1e-3, 1e-9], [1e-3, 1e-9, 1e-3],
				self.train_kwargs.lr_cycle, mode="triangular2", cycle_momentum=False)
		
			self.logger.info(f"LR Scheduler with lr cycle {self.train_kwargs.lr_cycle}")
		
		if self.train_kwargs.lr_slow_start is not None:
			milestone = int(self.train_kwargs.lr_slow_start)
			lr_scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer,
				[
					torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1e-6, end_factor=1, total_iters=milestone),
					lr_scheduler
				],
				[milestone]
			)
			self.logger.info(f"Sequential LR Scheduler with milestone at {milestone}")
		
		return [optimizer], [lr_scheduler]
	
	def forward(self, observation, observation_lens, tgt_times, target_lens) -> Any:
		obs_times, tgt_times = unique_times(obs_times, tgt_times, self.device)
		# observation, target = obs_tgt_dict_to(observation, target, device) ## unneeded in theory
		context = {"time": obs_times}

		return self.model(observation, observation_lens, tgt_times, target_lens, context=context)
	
	def training_step(self, observation, target, obs_times, tgt_times, train_labels, observation_lens, target_lens) -> STEP_OUTPUT:
		
		y_hat = self(observation, observation_lens, tgt_times, target_lens)
		loss = self.criterion(y_hat, target, target_lens)
		self.model.warm()

		try: self.criterion.step() # for warmup
		except AttributeError(): pass

		self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
		preds = {'y_hat': y_hat,
	   			'observation': observation, 'obs_times': obs_times,
	   			'target': target, 'tgt_times': tgt_times, 'target_lens': target_lens}
		self.training_step_outputs.append(preds)

		return loss

	def validation_step(self, observation, target, obs_times, tgt_times, train_labels, observation_lens, target_lens) -> STEP_OUTPUT:
		
		y_hat = self(observation, observation_lens, tgt_times, target_lens)
		loss = self.criterion(y_hat, target, target_lens)

		self.log("valid_loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
		preds = {'y_hat': y_hat, 'loss': loss,
	   			'observation': observation, 'obs_times': obs_times,
	   			'target': target, 'tgt_times': tgt_times, 'target_lens': target_lens}
		self.validation_step_outputs.append(preds)

		return loss
	
	def test_step(self, observation, target, obs_times, tgt_times, train_labels, observation_lens, target_lens) -> STEP_OUTPUT | None:
		
		y_hat = self(observation, observation_lens, tgt_times, target_lens)
		loss = self.criterion(y_hat, target, target_lens)

		return loss
	
	def on_train_epoch_start(self) -> None:
		self.training_step_outputs.clear()

	def on_validation_epoch_start(self) -> None:
		self.validation_step_outputs.clear()

# NOTE: should handle automatically the saving and loading

# TODO: use the checkpoints read from config to instantiate the calls



class PeriodicCallback(pl.Callback):
	def __init__(self, period) -> None:
		super().__init__()
		self.period = period
		self.next_step = 0
	
	def on_train_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
		super().on_train_epoch_end(trainer, pl_module)

		if trainer.current_epoch - self.next_step < 0: return		
		self.next_step += self.periodù

	def on_validation_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
		super().on_validation_epoch_end(trainer, pl_module)
		if trainer.current_epoch - self.next_step < 0: return		



class PlotCallback(PeriodicCallback):
	def __init__(self, period, fig_save_dir) -> None:
		super().__init__(period)
		self.fig_save_dir = fig_save_dir
		self.ne_from_last = 0
	
	def plot(self, prefix, epoch, output):

		plot_observed_target_generated(
			output['observation']["frame"].detach().clone(),
			output['y_hat']["frame"].detach().clone(),
			output['target']["frame"].detach().clone(),
			output['obs_times'].detach().clone(),
			output['tgt_times'].detach().clone(),
			title_prefix=f"{prefix}_Epoch_{epoch}",
			savepath=self.fig_save_dir
		)

		save_joints_target_generated(
			output['y_hat']["joint"].detach().clone(),
			output['target']["joint"].detach().clone(),
			output['tgt_times'].detach().clone(),
			dirname=f"{prefix}_Epoch_{epoch}",
			savepath=self.fig_save_dir
			)
	
	def on_train_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
		super().on_train_epoch_end(trainer, pl_module)
		self.plot('Train', trainer.current_epoch, pl_module.training_step_outputs)
	
	def on_validation_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
		super().on_validation_epoch_end(trainer, pl_module)
		self.plot('Valid', trainer.current_epoch, pl_module.validation_step_outputs)


class PrintCallback(PeriodicCallback):
	def __init__(self, period, logger):
		super().__init__(period)
		self.logger = logger
	
	def print(self, output):

		idx = expand_time_indexes(output['target_lens'], output['target']["frame"].shape[1], output['target']["frame"].device)
		td_tgt = reshape_padded_td(output['target']["frame"], idx).permute((1, 0, 2, 3))
		td_gen = reshape_padded_td(output['y_hat']["frame"], idx).permute((1, 0, 2, 3))

		td_tgt = td_tgt.reshape((td_tgt.shape[0], -1))
		td_gen = td_gen.reshape((td_gen.shape[0], -1))

		if self.logger is None: return
		self.logger.debug(f"mean value in frames: " + \
				f"TGT[{td_tgt[:3].detach().clone().cpu().mean(1).numpy()}] vs " + \
				f"GEN[{td_gen[:3].detach().clone().cpu().mean(1).numpy()}] " + \
				f"VAR[{td_gen[3:].detach().clone().cpu().mean(1).numpy()}]"
		)
		self.logger.debug(f"max value in frames: " + \
				f"TGT[{td_tgt[:3].detach().clone().cpu().max(1)[0].numpy()}] vs " + \
				f"GEN[{td_gen[:3].detach().clone().cpu().max(1)[0].numpy()}] " + \
				f"VAR[{td_gen[3:].detach().clone().cpu().max(1)[0].numpy()}]"
		)

	def on_validation_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
		super().on_validation_epoch_end(trainer, pl_module)
		self.print(pl_module.validation_step_outputs)




#model = LitModel()
# trainer = Trainer()
# 
# automatically restores model, epoch, step, LR schedulers, etc...
# trainer.fit(model, ckpt_path="some/path/to/my_checkpoint.ckpt")