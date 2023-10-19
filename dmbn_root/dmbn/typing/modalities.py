__all__ = ["IModalities", "IDeterministicModalities", "IStochasticModalities"]

import torch
from torch import Tensor as T
from torch import Size as S
from abc import ABC, abstractmethod
from functools import cached_property


class IModalities(T):
	"""Interface for the modality-generic tensor wrapper"""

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


class IDeterministicModalities(IModalities):
	@property
	def mean(self):		return torch.as_tensor(self)
	@property
	def logvar(self):	return torch.zeros_like(self)
	@property
	def var(self):		return torch.zeros_like(self)
	@property
	def std(self):		return torch.zeros_like(self)
	@staticmethod
	def mean_len(shape: S): return shape
	@staticmethod
	def var_len(shape: S): return None


class IStochasticModalities(IModalities):
	@cached_property
	def _ml(self):
		return self.shape[self.c] // 2
	
	@property
	def mean(self):		return torch.as_tensor(self[..., :self._ml])
	@property
	def logvar(self):	return torch.as_tensor(self[..., self._ml:])
	@property
	def var(self):		return torch.exp(self.logvar)
	@property
	def std(self):		return torch.exp(self.logvar/2.0)
	
	@classmethod
	def mean_len(cls, shape: S) -> S:
		shape = torch.as_tensor(shape)
		shape[cls.c] = shape[cls.c] // 2
		return S(shape)
	@classmethod
	def var_len(cls, shape: S) -> S:
		shape = torch.as_tensor(shape)
		shape[cls.c] = shape[cls.c] // 2
		return S(shape)