__all__ = ["IJoints", "DeterministicAngleJoints", "StochasticAngleJoints", "DeterministicSinCosJoints", "StochasticGaussianSinCosJoints", "StochasticVonMisesSinCosJoints"]

import torch
from torch import Size as S
from functools import cached_property
from dmbn.typing.modalities import IModalities, IDeterministicModalities, IStochasticModalities

class IJoints(IModalities):
	c: int = -1 # channel location
	# Alway last channel
	# [(b), (t), c]
	
	@property
	def angle(self):			pass
	@property
	def anglestd(self):		pass
	@property
	def anglevar(self):		pass

class IDeterministicJoints(IJoints, IDeterministicModalities): pass

class IStochasticJoints(IJoints, IStochasticModalities): pass

class IAngleJoints(IJoints):
	@property
	def angle(self):			return self.mean
	@property
	def anglestd(self):		return self.std
	@property
	def anglevar(self):		return self.var

class ISinCosJoints(IJoints):
	@property
	def angle(self):		return torch.atan2(self.mean[...,::2], self.mean[...,1::2])
	@property
	def anglevar(self):	return torch.atan2(self.var[...,::2], self.var[...,1::2])
	@property
	def anglestd(self):	return torch.atan2(self.std[...,::2], self.std[...,1::2])

class DeterministicAngleJoints(IDeterministicJoints, IAngleJoints):
	"""Tensor wrapper for deterministic angles, simply a tensor"""
	pass

class StochasticAngleJoints(IStochasticJoints, IAngleJoints):
	"""
	Tensor wrapper for stochastic angles
	
	The first half of the tensor contains the mean, the second half the logvar
	"""
	pass

class DeterministicSinCosJoints(IDeterministicJoints, ISinCosJoints):
	"""Tensor wrapper for deterministic (sin,cos) encoding of angles, simply a tensor"""

	# NOTE: only use this class for the output of the net (and the target)
	# otherwise I would also need to keep track of the "time" channel,
	# and that would probably mean creating custom classes for the images too.
	# That is an unnecessary burden for now, but will be a good move
	# to do for the next project.

	#@staticmethod
	#def __new__(cls, x, data_is_encoded=True, *args, **kwargs):
	#	"""
	#	Encode angles into (sin,cos) representation
	#	
	#	'data_is_encoded' allows to init this tensor data with either angles
	#	of (sin,cos) representation (the difference emerges when initializing
	#	the value from the dataset vs generating values in the network)	
	#	"""
	#
	#	if data_is_encoded:
	#		return super().__new__(cls, x, *args, **kwargs)
	#	
	#	sc = torch.zeros(x.shape[0], 2*x.shape[1])
	#	sc[:,::2] = torch.sin(x)
	#	sc[:,1::2] = torch.cos(x)
	#	return super().__new__(cls, sc, *args, **kwargs)

	@property
	def angle(self):	return torch.atan2(self[...,::2], self[...,1::2]).as_subclass(torch.Tensor)
	@property
	def anglevar(self):		return torch.as_tensor([])
	@property
	def anglestd(self):		return torch.as_tensor([])

class StochasticGaussianSinCosJoints(IStochasticJoints, ISinCosJoints):
	"""
	The first half contains alternaed (sin,cos), while the second half contains
	the logvar of the corresponding (sin,cos) (treated as independent)
	"""
	pass
	
class StochasticVonMisesSinCosJoints(IStochasticJoints, ISinCosJoints):
	"""
	The first two-thirds contains alternaed (sin,cos), while the last third contains
	the k parameter of the von Mises distribution to which the angles belong to
	(one k for each (sin,cos) pair).

	The variance is approximated as 1/k.

	NOTE (to self mostly): using exp() as the activation function for k means that
	the modified bessel function computed for the loss will grow very quickly (roughly
	exponential in k). This means that the loss will be veryveryvery sensitive to the k values,
	but also that it won't be possible to have a k=0 (which would render the loss 
	invariant to the mean, not cool). Maybe use a capped exp()?
	"""
	_mean_frac: float = 2/3 # fraction of the tensor that contains the mean
	_var_frac: float  = 1/3 # fraction of the tensor that contains the logvar

	@property
	def logk(self):			return self[..., self._ml:].as_subclass(torch.Tensor)
	@property
	def k(self):				return torch.exp(self.logk)

	@property
	def logvar(self):		return -self.logk

	# remember that k refers to the angle, NOT to the (sin,cos) encoding
	@property
	def anglestd(self):	return self.std
	@property
	def anglevar(self):	return self.var