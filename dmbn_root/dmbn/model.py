__all__ = ["DMBN"]

def __dir__():
	return __all__

import torch
import torch.nn as nn
from typing import Dict, List, Union
from collections import OrderedDict

import matplotlib.pyplot as plt
from functools import partial

# Model structure:
from dmbn.modules import DMBNOriginalFrameFabricator, DMBNOriginalJointFabricator, DMBNOriginalHiddenFabricator
from dmbn.utils import _rename_compiled_model_keys_, _rename_embedder_keys_

class DMBN(nn.Module):
	def __init__(self,
				 frame_size, joint_size,
				 output_frame_size, output_joint_size,
				 embedding_size=128, merged_size=1024,
				 verbose=False, name="",
				 model_size="large", split_head=False, 
				 warmup=0,
				 npf_kwargs={},
				 time_kwargs={},
				 embedding_kwargs={},
				 *args, **kwargs
		):
		super().__init__()
		# Submodels
		self.name = name
		self.encoders = nn.ModuleDict()
		self.decoders = nn.ModuleDict()
		self.encoders["frame"], self.decoders["frame"] = DMBNOriginalFrameFabricator("frame-submodel", 
									       frame_size, output_frame_size, embedding_size, merged_size, 
												 size=model_size, split_heads=split_head, embedding_kwargs=embedding_kwargs)()
		self.encoders["joint"], self.decoders["joint"] = DMBNOriginalJointFabricator("joint-submodel", 
									       joint_size, output_joint_size, embedding_size, merged_size, 
												 size=model_size, split_heads=split_head, embedding_kwargs=embedding_kwargs)()
		self.verbose = verbose
		self.counter = 0
		self.warmup  = warmup

		self.hidden, self.projector = DMBNOriginalHiddenFabricator(
										"hidden", 
										hidden_size=embedding_size, output_size=merged_size, 
										npf_kwargs=npf_kwargs, time_kwargs=time_kwargs)()
	
		
		
		self.base_layers 			= OrderedDict()
		self.mean_layers 			= OrderedDict()
		self.variance_layers 	= OrderedDict()

		self.emb_len_before_xnp = embedding_size
		self.emb_len_after_xnp 	= self.projector[0].in_features
		self.emb_len_before_decoding = merged_size

		self.discover_variance_layers()
		if split_head:
			self._init_variance_wb_()
		
		self.freeze_variance_layers     = partial(self._fuf_variance_layers_, False)
		self.unfreeze_variance_layers   = partial(self._fuf_variance_layers_, True)
		self.frozen = False
		if not self.hot: self.freeze_variance_layers()

	def forward(self, x, context=None): # mm_input: Dict[str, torch.tensor], input_time_lens, target_times, target_time_lens, context=None):
		"""
		Expects to have as many input tensors as the networks here present,
		placed in a dict with the same modality name as key. Available names:
		- frame
		- joint

		`input_time_lens` represents the number of instants in time used as observation (true cardinality of each batch)

		`target_times` has to  be a list with the time instants in which the modalities
		have to be reconstructed.

		`target_time_lens` represents the number of instants in time used for targets (true cardinality of each batch)

		"""

		##### UNIMODAL ENCODING #####
		# Encode each modality independently of the others
		hidden_modalities = self.encode(x['observation'], x['obs_lens'])
		##### UNI TO MULTIMODAL & TARGET TIMES INSERTION #####
		# Add the information regarding the target times to the multimodal representation
		hidden_target_repr = self.xnp(hidden_modalities, x['obs_lens'], x['tgt_times'], x['tgt_lens'])
		hidden_target_repr = self.project(hidden_target_repr)

		##### TARGET DECODING #####
		# Decode targets for each time instant queried in each batch
		output_modalities = self.decode(hidden_target_repr, x['tgt_lens'])

		return output_modalities
	
	def encode(self, observation, obs_lens):
		"""Encode each modality individually"""
		hidden_modalities = []
		
		for mod, obs in observation.items():
			hidden_modalities.append(self.encoders[mod](obs, obs_lens))

		return hidden_modalities

	def decode(self, hidden_target_repr, tgt_lens):
		"""Decode from a multimodal encoding to the unimodal signals"""
		output_modalities = {}
		for mod, model in self.decoders.items():
			output_modalities[mod] = model(hidden_target_repr, tgt_lens)
		
		return output_modalities

	def xnp(self, hidden_modalities, obs_lens, tgt_times, tgt_lens, context):
		"""Apply the Neural Process instance"""
		hidden_target_repr = self.hidden(hidden_modalities, obs_lens, tgt_times, tgt_lens, context=context)

		return hidden_target_repr

	def project(self, hidden_target_repr):
		"""Project the result of xnp to higher dimension for decoding"""
		
		return self.projector(hidden_target_repr)
	
	def _init_variance_wb_(self):
		"""Initialize parameters of variance layers"""
		op_weight   = lambda t :  t.data.normal_(mean=0.0, std=0.1)
		op_bias     = lambda t :  t.data.zero_().add_(1.0)
		self._apply_to_variance_layers_(op_weight, op_bias)

	def _fuf_variance_layers_(self, unfreeze: bool):
		"""Freeze parameters of variance layers"""
		op_weight   = lambda t :  t.requires_grad_(unfreeze)
		op_bias     = lambda t :  t.requires_grad_(unfreeze)
		self._apply_to_variance_layers_(op_weight, op_bias)
		self.frozen = not unfreeze
		
		if self.verbose:
			print(f"{'un' if unfreeze else ''}freezing variance layers")
	
	def _gradprint_variance_layers_(self):
		"""Print layer's grads"""
		op_   = lambda t: print(t.grad)
		self._apply_to_variance_layers_(op_, op_)

	def _gradnone_variance_layers_(self):
		"""Grads to None"""
		op_   = lambda t: setattr(t, "grad", None)
		self._apply_to_variance_layers_(op_, op_)

	def _apply_to_variance_layers_(self, op_weight, op_bias):
		"""Apply operations only on variance layers"""
		for m in self.variance_layers.values():
			op_weight(m.weight)
			if m.bias is not None:
				op_bias(m.bias)

	def discover_variance_layers(self):
		"""Self-discovery of variance layers"""
		m_, v_, b_ = {}, {}, {}
		for name, module in self.named_modules():
			if  not isinstance(module, nn.Module) or \
		 		not hasattr(module, "weight"): continue
			if  "mean" in name: 	m_[name] = module
			elif "psvar" in name: 	v_[name] = module
			else:					b_[name] = module

		self.base_layers 		= OrderedDict(sorted(b_.items()))
		self.mean_layers 		= OrderedDict(sorted(m_.items()))
		self.variance_layers 	= OrderedDict(sorted(v_.items()))

	@property
	def hot(self):
		return self.counter >= self.warmup

	def warm(self):
		"""Increase counter and unfreeze variance layers if warmed up"""
		self.counter += 1
		if self.hot and self.frozen:
			self.unfreeze_variance_layers()
	
	def set_grad(self):
		"""
		Set variance grad to None explicitly
		
		Might be needed for Adam optimizer to correctly handle
		freezing/defreezing layers, given its stateful nature.

		NOTE: Must be called after loss.backward() but before optim.step()
		"""

		if self.hot: return
		
		self._gradnone_variance_layers_()
	
	def get_extra_state(self):
		# state =  super().get_extra_state()
		state = {"counter": self.counter, "warmup": self.warmup}
		return state
	
	def set_extra_state(self, state):
		self.counter    = state.get("counter", 0)
		self.warmup     = state.get("warmup", 0)
		# freeze if needed, after properly initializing
		# the counter 
		if not self.hot:    self.freeze_variance_layers()
		else:               self.unfreeze_variance_layers()
	
	def load_state_dict(self, state_dict, strict: bool = True):
		"""Handles loading older versions of the model and sets hot parameters"""
		super().load_state_dict(
			_rename_embedder_keys_(
				_rename_compiled_model_keys_(
					state_dict
				)
			), strict)
		if not self.hot: self.freeze_variance_layers()
	
def main():

	# TODO: refactor

	import os
	from torchviz import make_dot
	from dmbn.dataset.dataset import get_dataloaders, obs_tgt_dict_to, unique_times
	from dmbn.modules import DMBNLoss
	from contextlib import nullcontext
	from functools import partial
	from dmbn.visualize import save_joints_target_generated, plot_observed_target_generated
	import logging
	plt.ion()


	PROFILE_        = False
	PRINT_MODEL_    = False
	EPOCHS = 1

	torch.set_default_dtype(torch.float32)
	torch.set_default_tensor_type(torch.FloatTensor)


	device = "cpu" # torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

	from torch.profiler import profile, record_function, ProfilerActivity

	print(device)

	# not setting device, as memory-pinned cpu dataset is pushed to gpu instead of loading it already in gpu

	train_dl, _, _, (frame_size, joint_size), (output_frame_size, output_joint_size) = get_dataloaders(
		dataset_params={
			"datapath":   "data/data_dmbn",
			"frame_size": [3,128,128],
			"ppc_size":   [7,],
			"frame_mean": [0.1618, 0.1679, 0.1645],
			"frame_std":  [0.2066, 0.2188, 0.2173],
			"ppc_mean":   [-1.8209e-02, -4.0335e-01, -1.6729e+00, -1.0628e+00, -1.7854e+00,8.8437e-04, -1.0152e-02],
			"ppc_std":    [0.3618, 0.4529, 0.5881, 0.3267, 1.7403, 0.0219, 0.0267],
			"ppc_pattern_name": "joint_{0}.txt"},
		dataset_augmentation={
			"target_include_observation": True,
			"obs_sample_lim":     [1,5],
			"tgt_sample_lim":     [1,5],
			"image_transform":    "random",
			"ppc_transform":      "noise",
			"input_transform":    "stop",
			"obs_tgt_splitter":   "random",
			"time_augmentation":  "random_contraction",
			"time_inserter":      "channel"},
		mod_names=("frame", "joint"), 
		num_workers=4, data_rel='.')
	
	print(f"[DEBUG]: {frame_size=} {joint_size=}")
	print(f"[DEBUG]: {output_frame_size=} {output_joint_size=}")

	model = DMBN(
		frame_size, joint_size,
		output_frame_size, output_joint_size,
		name='dmbn', 
		merged_size=1024, 
		model_size="large",
		verbose=True, 
		split_heads=True, 
		warmup=50, 
		np_type="AttnCNP", 
		time_kwargs={'time_encoding': 'context', 'time_support': 'discrete'},
		#time_kwargs={'time_encoding': 'context', 'activation': nn.ReLU6, 'normed': True},
		embedding_kwargs={'activation': nn.ReLU6, 'normed': True}
		).to(device, dtype=torch.float32)

	
	to_compile = False
	compiled = False
	if to_compile:
		try:
			import torch._dynamo as dynamo

			model = torch.compile(model, mode='reduce-overhead')
			#torch._dynamo.config.log_level=logging.WARN
			#torch._dynamo.config.verbose=True
			# https://pytorch.org/docs/master/compile/troubleshooting.html#torchdynamo-errors
		except AttributeError as e:
			print(f"Unable to compile the model, will fall back to eager execution. {e}")
		else:
			compiled = True
		
	if PRINT_MODEL_:
		print("############################")
		print("Model Structure:")
		print("Encoding")
		print(model.encoders["frame"])
		print(model.encoders["joint"])
		print("MM-Merger")
		print(model.mm_merger)
		print("Decoding")
		print(model.decoders["frame"])
		print(model.decoders["joint"])
		print("############################")

	optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-2)
	#optimizer = torch.optim.SGD(model.parameters(), lr=1e-4, momentum=0.9)

	criterion = DMBNLoss(criterion_type="gnllloss", weights={'frame': 1.0, 'joint':1.0})
	
	# with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
	# print(prof.key_averages(group_by_input_shape=True).table(sort_by="self_cpu_time_total", row_limit=10))
	
	# Run one Epoch
	os.makedirs('log', exist_ok=True)

	cntxt = nullcontext
	if PROFILE_:
		cntxt = partial(
			torch.profiler.profile,
			activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
			schedule=torch.profiler.schedule(wait=1, warmup=1, active=3),
			on_trace_ready=torch.profiler.tensorboard_trace_handler(f'./log/{model.name}'),
			record_shapes=True,
			profile_memory=True,
			with_stack=True
		)

	is_train = False

	model.train(is_train)

	context_info = {"time": None}

	with cntxt() as prof:
		for epoch in range(EPOCHS):
			for observation, target, obs_times, tgt_times, train_labels, observation_lens, target_lens in train_dl:

				observation, target 	= obs_tgt_dict_to(observation, target, device)
				obs_times, tgt_times 	= unique_times(obs_times, tgt_times, device)
				context_info["time"] = obs_times
				y_hat = model(observation, observation_lens, tgt_times, target_lens, context=context_info)

				optimizer.zero_grad(set_to_none=True)
				loss = criterion(y_hat, target, target_lens)
				if is_train:
					loss.backward()
					model.set_grad() # actually not needed, probably only useful if re-freeze
					optimizer.step()

					try:
						prof.step()
					except AttributeError:  pass

			print(f"##### EPOCH {epoch} #####")
			# for k, v in filter(lambda kv: kv[0] == "joint", y_hat.items()):
			#     #print(f"y_hat {k} mean  grads: {v[:,:frame_size[0]//2].grad}")
			#     #print(f"y_hat {k} mean  grads: {v[:,:frame_size[0]//2].grad}")
			#     print(f"Shape {v.shape}")
			#     n_c = int(v.shape[2])//2
			#     print(f"y_hat {k} mean grads: {v.grad[0,0,:n_c]}")
			#     print(f"y_hat {k} var grads: {v.grad[0,0,n_c:]}")
			#     # print(f"Values: {v[0,0]}")
			# print(f"Loss: {loss.detach()}")
			if is_train:
				try:
					criterion.step()
				except AttributeError:  pass

				model.warm()

			if epoch%20 == 0 or ((epoch >= EPOCHS//2 -1 and epoch <= EPOCHS/2 +1) and EPOCHS>10):
				plot_observed_target_generated(
					observation["frame"].detach().clone(), 
					y_hat["frame"].detach().clone(), 
					target["frame"].detach().clone(), 
					obs_times.detach().clone(), 
					tgt_times.detach().clone(), 
					title_prefix=str(epoch))
	
	if compiled:
		explanation, out_guards, graphs, ops_per_graph, _, __ = dynamo.explain(
			model, observation, observation_lens, tgt_times, target_lens)
		print(f"Graph braks explanation: {explanation}")
	
	print(tgt_times)
	
	print(observation["frame"].type())
	print(observation["frame"].shape)
	print(observation["joint"].type())
	print(observation["joint"].shape)

	plot_observed_target_generated(
		observation["frame"].detach().clone(), 
		y_hat["frame"].detach().clone(), 
		target["frame"].detach().clone(), 
		obs_times.detach().clone(), 
		tgt_times.detach().clone(), 
		title_prefix=str(epoch))
	
	print("##############################")
		
	os.makedirs("graph_renders", exist_ok=True)
	#make_dot(y_hat["frame"], params=dict(list(model.named_parameters()))).render("graph_renders/frame_torchviz", format="png")
	#make_dot(y_hat["joint"], params=dict(list(model.named_parameters()))).render("graph_renders/joint_torchviz", format="png")

	print(y_hat["frame"].shape)
	print(y_hat["joint"].shape)
	####
	
	

	print(f"Loss: {loss} [{loss.shape}]")
	make_dot(loss, params=dict(list(model.named_parameters()))).render("graph_renders/loss", format="pdf")

	####

	print(f"[DEBUG] mean value in frames: " + \
			f"TGT[{target['frame'].detach().clone().mean().item():.2f}] vs " + \
			f"GEN[{y_hat['frame'][:,:,:3].detach().clone().mean().item():.2f}]"
		)

	n_c = int(y_hat["joint"].shape[2])//2

	print(f"[DEBUG] difference in joints {torch.dist(target['joint'].detach().clone()[:,:,:n_c], y_hat['joint'].detach().clone()[:,:,:n_c], p=1):.2f}")

	input("Press a key to exit: ")


if __name__=="__main__":
	main()