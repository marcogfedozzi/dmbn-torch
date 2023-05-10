__all__ = ["wrap_attention_net", "wrap_time_encoding", "wrap_groupnorm", "wrap_last", "wrap_multimodal", "wrap_context", "plot_attention"]

import torch
from torch import nn
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from dmbn.modules.net_components import ProjectorTimeEncoder
from dmbn.modules.contextualizers import TimeContextualizer, MetaContextualizer
import math
from dmbn.modules.net_components import Embedder, MultimodalHiddenRepresenter

from functools import partial

def patch_attention(m):
	forward_orig = m.forward

	def wrap(*args, **kwargs):
			kwargs["need_weights"] = True
			kwargs["average_attn_weights"] = False

			return forward_orig(*args, **kwargs)

	m.forward = wrap


class SaveOutput:
		def __init__(self, name):
				self.name = name
				self.outputs = []

		def __call__(self, module, module_in, module_out):
				self.outputs.append(module_out[1].detach())

		def clear(self):
				self.outputs = []
		
		def __repr__(self) -> str:
				return str(self.outputs)
	
class SaveTimeOut:
		def __init__(self, name):
				self.name = name
				self.inputs = []
				self.outputs = []

		def __call__(self, module, module_in, module_out):
				if isinstance(module_in, tuple) or isinstance(module_in, list):
					if isinstance(module_in[0], tuple) or isinstance(module_in[0], list):
						self.inputs = torch.cat(module_in[0], dim=1)
					else:
						self.inputs = module_in[0].detach()
				else:
					self.inputs = module_in.detach()
				#self.inputs.append(module_in[0].detach() if isinstance(module_in, tuple) else module_in.detach())
				self.outputs.append(module_out[0].detach() if isinstance(module_out, tuple) else module_out.detach())

		def clear(self):
				self.inputs = []
				self.outputs = []
		
		def __repr__(self) -> str:
				return f"Input times: {self.inputs} || Output times: {self.outputs}"
		
def wrap_attention_net(model):
	# WARN: this won't work to catch the self_attn
	# in the transformer encoder, due to the implementation
	# of a fast path that generated a nested tensor, which is
	# not registered by a hook.
	# See: https://discuss.pytorch.org/t/register-forward-hook-doesnt-work-for-nestedtensor/158374
	saved_outputs = {}
	for name, module in model.named_modules():
		if isinstance(module, torch.nn.MultiheadAttention):
			saved_outputs[name] = SaveOutput(name)
			patch_attention(module)
			module.register_forward_hook(saved_outputs[name])

	return saved_outputs

##### WRAPPERS #####

def wrap_layer(model, layer_class):
	saved_vals = {}

	def _check_(module):
		try:
			layer_class[0]
		except TypeError:
			return isinstance(module, layer_class)
		
		for lc in layer_class:
			if isinstance(module, lc): return True
		
		return False
 

	for name, module in model.named_modules():
		if _check_(module):
			print(name)
			saved_vals[name] = SaveTimeOut(name)
			module.register_forward_hook(saved_vals[name])
	
	return saved_vals

wrap_time_encoding 	= partial(wrap_layer, layer_class=(ProjectorTimeEncoder, TimeContextualizer))
wrap_groupnorm 		= partial(wrap_layer, layer_class=nn.GroupNorm)
wrap_last 			= partial(wrap_layer, layer_class=Embedder)
wrap_multimodal 	= partial(wrap_layer, layer_class=MultimodalHiddenRepresenter)
wrap_context 		= partial(wrap_layer, layer_class=MetaContextualizer)
##### //////// #####


def _format_ticks_(t, dec=2):
	l_ = []
	for x in t:
		l_.append("{:.{d}f}".format(x, d=dec))
	return l_

def plot_attention(attention_dict, source_times, query_times):
	# NOTE: the attention weight have shape
	# # [batch, num_heads, target_seq_len, source_seq_len]
	# generate one figure per batch element
	# one subfigure per head
	# each figure is a matrix of target_seq_len x source_seq_len
	# use as tick labels the target times (y) and source times (x)

	# in each figure plot the three attn (self source, self tgt, cross)
	# for the batch
	# TODO: fix labels depending on self or multihead attn
	i_ = iter(attention_dict.values())
	next(i_)
	batch, heads, tsl, ssl = next(i_).outputs[-1].shape

	source_times = source_times.repeat(2)

	for b in range(batch):
		fig, axes = plt.subplots(len(attention_dict), heads)
		for n, (mod_name, so) in enumerate(attention_dict.items()):
			if len(so.outputs) == 0: continue
			for h in range(heads):

				axes[n, h].imshow(so.outputs[-1][b, h].numpy())

				axes[n, h].set_title(f"{'-'.join(mod_name.split('.')[-2:])}_h{h}", fontsize=7)
				# do not print times if too long
				
				if 'encoder' in mod_name and 'self_attn' in mod_name:
					x_t = source_times.numpy()
					y_t = source_times.numpy()
				elif 'decoder' and 'self_attn' in mod_name:
					x_t = query_times.numpy()
					y_t = query_times.numpy()
				elif 'decoder' and 'multihead_attn' in mod_name:
					x_t = source_times.numpy()
					y_t = query_times.numpy()

				
				if x_t.shape[0] < 10:				
					axes[n, h].set_xticks(list(range(len(x_t))), labels=_format_ticks_(x_t), fontsize=4)
				else:
					axes[n, h].set_xticks([])
				if y_t.shape[0] < 10:
					axes[n, h].set_yticks(list(range(len(y_t))), labels=_format_ticks_(y_t), fontsize=4)
				else:
					axes[n, h].set_yticks([])

	
	plt.show()
