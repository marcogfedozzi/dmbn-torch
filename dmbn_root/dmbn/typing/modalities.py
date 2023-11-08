__all__ = ["IModalities", "IDeterministicModalities", "IStochasticModalities"]

import torch
from torch import Tensor as T
from torch import Size as S
from abc import ABC, abstractmethod
from functools import cached_property


class IModalities(T):
	"""Interface for the modality-generic tensor wrapper"""

	# The 'as_subclass(T)'  is used to return a simple tensor
	# to maintain logical consistency (the mean of a mean+var tensor is not
	# does not have a mean and var itself)

	_mean_frac: float = 0 # fraction of the tensor that contains the mean
	_var_frac: 	float = 0 # fraction of the tensor that contains the logvar

	c: None | int = None # channel location
	
	@property
	def mean(self) -> T: pass

	@property
	def std(self) -> T: pass

	@property
	def logvar(self) -> T: pass

	@property
	def var(self) -> T: pass

	@staticmethod
	def mean_len(self, shape: S) -> S: pass

	@staticmethod
	def var_len(self, shape: S) -> S: pass
	
	@classmethod
	def to_mean(cls, x: T) -> T: pass

	@classmethod
	def to_var(cls, x: T) -> T: pass


class IDeterministicModalities(IModalities):
	_mean_frac: float = 1.0 # fraction of the tensor that contains the mean
	_var_frac: 	float = 0.0 # fraction of the tensor that contains the logvar
	@property
	def mean(self):		return torch.as_tensor(self).as_subclass(T)
	@property
	def logvar(self):	return torch.as_tensor([]).as_subclass(T)
	@property
	def var(self):		return torch.as_tensor([]).as_subclass(T)
	@property
	def std(self):		return torch.as_tensor([]).as_subclass(T)
	@staticmethod
	def mean_len(shape: S): return shape
	@staticmethod
	def var_len(shape: S): return None
	
	@classmethod
	def to_mean(cls, x: T) -> T:
		return x
	@classmethod
	def to_var(cls, x: T) -> T:
		return torch.as_tensor([])


class IStochasticModalities(IModalities):
	_mean_frac: float = 1/2 # fraction of the tensor that contains the mean
	_var_frac: 	float = 1/2 # fraction of the tensor that contains the logvar
	@cached_property
	def _ml(self):
		return int(self.shape[self.c]*self._mean_frac)
	@cached_property
	def _vl(self):
		return int(self.shape[self.c]*self._var_frac)
	
	@property
	def mean(self):		return self.narrow(self.c, 0, self._ml).as_subclass(T)
	@property
	def logvar(self):	return self.narrow(self.c, self._ml, self._vl).as_subclass(T)
	@property
	def var(self):		return torch.exp(self.logvar)
	@property
	def std(self):		return torch.exp(self.logvar/2.0)
	
	@classmethod
	def mean_len(cls, shape: S) -> S:
		shape = torch.as_tensor(shape).clone()
		shape[cls.c] = int(shape[cls.c]*cls._mean_frac)
		return S(shape)
	@classmethod
	def var_len(cls, shape: S) -> S:
		shape = torch.as_tensor(shape).clone()
		shape[cls.c] = int(shape[cls.c]*cls._var_frac)
		return S(shape)
	
	@classmethod
	def to_mean(cls, x: T) -> T:
		return x.narrow(cls.c, 0, int(x.shape[cls.c]*cls._mean_frac))
	@classmethod
	def to_var(cls, x: T) -> T:
		return x.narrow(cls.c, int(x.shape[cls.c]*cls._mean_frac), int(x.shape[cls.c]*cls._var_frac))