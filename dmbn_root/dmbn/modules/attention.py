__all__ = ["wrap_attention_net", "plot_attention"]

import torch
from torch import nn
import matplotlib.pyplot as plt

def patch_attention(m):
		forward_orig = m.forward

		def wrap(*args, **kwargs):
				kwargs["need_weights"] = True
				kwargs["average_attn_weights"] = False

				return forward_orig(*args, **kwargs)

		m.forward = wrap


class SaveOutput:
		def __init__(self):
				self.outputs = []

		def __call__(self, module, module_in, module_out):
				self.outputs.append(module_out[1])

		def clear(self):
				self.outputs = []
		
		def __repr__(self) -> str:
				return str(self.outputs)
		
		
def wrap_attention_net(model):
	saved_outputs = {}
	for name, module in model.named_modules():
		if isinstance(module, torch.nn.MultiheadAttention):
				saved_outputs[name] = SaveOutput()
				patch_attention(module)
				module.register_forward_hook(saved_outputs[name])

	return saved_outputs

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

	for b in range(batch):
		fig, axes = plt.subplots(len(attention_dict), heads)
		for n, (mod_name, so) in enumerate(attention_dict.items()):
			if len(so.outputs) == 0: continue
			for h in range(heads):
				axes[n, h].imshow(so.outputs[-1][b, h].numpy())
				axes[n, h].set_title(f"{mod_name}_h{h}")

				if 'encoder' in mod_name and 'self_attn' in mod_name:
					x_t = source_times.numpy()
					y_t = source_times.numpy()
				elif 'decoder' and 'self_attn' in mod_name:
					x_t = query_times.numpy()
					y_t = query_times.numpy()
				elif 'decoder' and 'multihead_attn' in mod_name:
					x_t = source_times.numpy()
					y_t = query_times.numpy()

				axes[n, h].set_xticks(list(range(len(x_t))), x_t)
				axes[n, h].set_yticks(list(range(len(y_t))), y_t)
	
	plt.show()