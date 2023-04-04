import torch
import torch.nn as nn

from dmbn.modules.utils import TimeDistributed

class Attention(nn.Module):
	"""
	q, k, v -> Attn -> + -> LayerNorm -> out
	\_________________.^
	"""

	def __init__(self, emb_dim=512, num_heads=8, dropout=0.0, batch_first=False) -> None:
		super().__init__()
		self.num_heads  = num_heads
		self.mha        = nn.MultiheadAttention(emb_dim, num_heads, dropout, batch_first)
		self.lnr        = nn.LayerNorm(normalized_shape=emb_dim)
	
	def forward(self, q, k, v, q_mask, k_mask, v_mask):
		"""
		q:
		k:
		v:
		q_mask: [batch, target_sequence] 
		k_mask: [batch, context_sequence]
		v_mask: []
		"""

		q_m_ = q_mask.unsqueeze(1).to(dtype=torch.uint8)
		v_m_ = k_mask.unsqueeze(1).to(dtype=torch.uint8)
		attn_mask = (q_m_.transpose(1,2) @ v_m_).repeat_interleave(self.num_heads, 0)
		# Add
		q += self.mha(q,k,k, key_padding_mask=k_mask, attn_mask=attn_mask)
		# LayerNorm
		q = self.lnr(q)
		return q


class SelfAttention(Attention):
	def forward(self, x, mask):
		return super().forward(x,x,x,mask,mask,mask)
		
class CrossAttention(Attention):
	def forward(self, x, y, x_mask, y_mask):
		return super().forward(y,x,x,y_mask,x_mask,x_mask)

class OneConv(nn.Module):
	"""
	Originally a 1D Convolution with kernel-size=1,
	mathematically a FCN.
	Here it's wrapped by a TD to avoid operation on
	padding values.
	"""

	def __init__(self, emb_dim=512, hidden_dim=1024) -> None:
		super().__init__()
		self.layers = TimeDistributed(
				nn.Sequential([
						nn.Linear(emb_dim, hidden_dim),
						nn.ReLU(),
						nn.Linear(hidden_dim, emb_dim)
				])
		)

		self.lnr	= nn.LayerNorm(normalized_shape=emb_dim)
	
	def forward(self, x, batch_len):
		x += self.layers(x, batch_len)
		x = self.lnr(x)
		return x
#####
class AttentionEncoder(nn.Module):
	def __init__(self, emb_dim, num_heads, dropout, conv_hidden_dim, batch_first) -> None:
		super().__init__()
		self.self_attn 	= SelfAttention(emb_dim, num_heads, dropout, batch_first=batch_first)
		self.cnn 		= OneConv(emb_dim, hidden_dim=conv_hidden_dim)

	def forward(self, x, batch_len):
		x = self.self_attn(x, get_masked_len(x, batch_len).to(x.device))
		x = self.cnn(x, batch_len)


class AttentionDecoder(nn.Module):
	def __init__(self, emb_dim, num_heads, dropout, conv_hidden_dim, batch_first) -> None:
		super().__init__()
		self.self_attn_tgt 	= SelfAttention(emb_dim, num_heads, dropout, batch_first=batch_first)
		self.cross_attn 	= CrossAttention(emb_dim, num_heads, dropout, batch_first=batch_first)
		self.cnn 			= OneConv(emb_dim, hidden_dim=conv_hidden_dim)
	
	def forward(self, x, y, x_batch_len, y_batch_len):
		"""
		y: the queries in the cross attention
		x: the keys and values in the cross attention (generally coming from
		the AttentionEncoder)
		"""

		print(f"[DEBUG] AttentionDecoder {x.shape=} {y.shape=} {x_batch_len} {y_batch_len}")
		y_mask = get_masked_len(y, y_batch_len).to(device=y.device)[:,:,0]
		y = self.self_attn_tgt(y, y_mask)
		print(f"[DEBUG] AttentionDecoder {y.shape=}")
		x_mask = get_masked_len(x, x_batch_len).to(device=x.device)[:,:,0]
		y = self.cross_attn(x, y, x_mask, y_mask)
		print(f"[DEBUG] AttentionDecoder {y.shape=}")
		y = self.cnn(y, y_batch_len)

		return y


def get_masked_len(x: torch.Tensor, batch_len, batch_first=False) -> torch.Tensor:
	"""
	Utility function to generate a mask that selects only the time samples that have been observed,
	ignoring the padding, for each time set in the batch.

	e.g. batch of size 2, padded time len of 4, embedding of shape [128] -> x.shape: [2,4,128] (if batch_first)
	Let's assume that the first sequence in the batch had 4 elements observed but the second only had 2, with the
	trailing 2 being padded for batching := batch_len = [4, 2]

	the mask will have shape [2, 4, 128] will then hold:
	[
		[[True, True, ...][True, True, ...][True, True, ...][True, True, ...]]
		[[True, True, ...][True, True, ...][False, False, ...][False, False, ...]]
	]
	"""

	time_dim = 1 if batch_first else 0
	viewdim_ = 2*time_dim -1 # if batch_first view(1, -1, ...) else view(-1, 1, ...)
	max_t = x.shape[time_dim]
	t_1_ = torch.arange(max_t).view(viewdim_, -viewdim_, *(1,)*(x.dim()-2)).expand_as(x)
	t_2_ = torch.as_tensor(batch_len).view(-viewdim_, viewdim_, *(1,)*(x.dim()-2)).expand_as(x)
	mask_1 =   t_1_ < t_2_
	mask_2 =  torch.logical_and(t_1_ >= max_t//2, t_1_ < max_t//2 + t_2_)
	mask = torch.logical_or(mask_1, mask_2)
	return mask.requires_grad_(False)