__all__ = ["get_masked_len", "mask_crosspad"]

import torch

def get_masked_len(x: torch.Tensor, batch_len: torch.Tensor, batch_first=False, full=False) -> torch.Tensor:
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
	max_t = batch_len.max()
	t_1_ = torch.arange(max_t, device=batch_len.device).view(viewdim_, -viewdim_)
	t_2_ = torch.as_tensor(batch_len).view(-viewdim_, viewdim_)
	if full:
		t_1_ = t_1_.view(viewdim_, -viewdim_, *(1,)*(x.dim()-2)).expand(-1,-1,*list(x.shape[2:]))
		t_2_ = t_2_.view(-viewdim_, viewdim_, *(1,)*(x.dim()-2)).expand(-1,-1,*list(x.shape[2:]))

	mask =   t_1_ < t_2_
	n_mod = x.shape[time_dim] // max_t
	mask = mask.repeat(1, n_mod, *(1,)*(mask.dim()-2)) if batch_first else mask.repeat(n_mod, 1, *(1,)*(mask.dim()-2))
	#mask_2 =  torch.logical_and(t_1_ >= max_t//2, t_1_ < max_t//2 + t_2_)
	#mask = torch.logical_or(mask_1, mask_2)

	# NOTE: mask does not require grads by default
	return mask

def mask_crosspad(q_mask, v_mask):
	qm = q_mask.unsqueeze(2)
	vm = v_mask.unsqueeze(1)

	qm = qm.expand(qm.shape[0], qm.shape[1], vm.shape[2])
	vm = vm.expand(vm.shape[0], qm.shape[1], vm.shape[2])

	m = torch.logical_or(qm, vm)
	return m