import torch.nn as nn
from functools import partial

__all__ = ["BatchNormSequenceGenerator"]

class BatchNormSequenceGenerator():
	def __init__(self, dim, n_features_sequence, batchnorm_kwargs={}):
		if dim == 1:
			self.batch_t = nn.BatchNorm1d
		elif dim == 2:
			self.batch_t = nn.BatchNorm2d
		elif dim == 3:
			self.batch_t = nn.BatchNorm3d
		else:
			raise ValueError(f"BatchNorm has to have dimension between 1 and 3, got {dim}")
		
		self.nfs = iter(n_features_sequence)
		self.batch_t = partial(self.batch_t, **batchnorm_kwargs)
	
	def __call__(self):
		"""
		Generate each time a new batchnorm having the number of input features
		returned by the iterator.
		"""

		return self.batch_t(next(self.nfs))