__all__ = ["EarlyStopper", "EMAEarlyStopper"]

class EarlyStopper():
	"""
	Class that checks for the need to stop early by monitoring the monotonic decrease of a metric.
	The best state of multiple parameters can be returned, as those are also kept track of.

	WARN: as those parameters are deepcopied, the memory (and time) requirements can increase significantly
	if large objects, e.g. model parameters, are to be tracked.
	"""

	def __init__(self, patience=10, metric="loss"):
		self.counter = 0
		self.patience = patience
		self.metric = metric
		self.best = {self.metric: float('inf')}
											
	def __call__(self, **kwargs):
		"""
		Signal if the metric has stopped decreasing, with a patience value to allow for stochasticity.
		Returns also the last epoch in which there was a decrease in the metric.
		"""

		if self.reference > kwargs[self.metric]:
			self.counter	= 0
			for k, v in kwargs.items():
				self._update_best_(k, v)
		else:
			self.counter 				+= 1
		
		return self.counter > self.patience
	
	def get_best(self):
		return self.best
	
	@property
	def reference(self):
		return self.best[self.metric]

	def load_state_dict(self, state_dict):
		"""
		The ES implementation might be stateful,
		therefore it needs to be saved and loaded
		when resuming a previous training session.
		"""

		for k, v in state_dict.items():
			self.__setattr__(k, v)

	def state_dict(self):
		return vars(self)
	
	def _update_best_(self, k, v):
		try:
			self.best[k] = v.state_dict()
		except AttributeError:
			self.best[k] = v
	
	def __repr__(self):
		return f"{self.__class__.__name__}: {self.metric=} {self.patience=}"
		

class EMAEarlyStopper(EarlyStopper):
	def __init__(self, patience=10, metric="loss", k=1e-4, burn_in=10):
		"""
		k is the percentage of the p past element (decay after p time steps)
		"""

		super().__init__(patience, metric)
		# choose alpha so that elements t steps ago are weighted only k% of the current one
		self.alpha = 1 - k**(1/patience)
		self.inv_alpha = 1 - self.alpha
		self.burn_in = burn_in
		self.ema = 0
		self.iter = 0
						
	def __call__(self, **kwargs):
		"""
		Signal if the metric has stopped decreasing, with a patience value to allow for stochasticity.
		Returns also the last epoch in which there was a decrease in the metric.
		"""
		
		self.iter += 1

		### Use first iterations  to compute first ema value
		if self.iter <= self.burn_in:
			self.ema +=  (kwargs[self.metric] - self.ema) / self.iter
			
			for k, v in kwargs.items():
				self._update_best_(k, v)
				
			return False
		
		self.ema = self.alpha*kwargs[self.metric] + self.inv_alpha*self.ema
		return super().__call__(**kwargs)
	
	@property
	def reference(self):
		return self.ema
	
	def __repr__(self):
		return super().__repr__() + f" {self.burn_in=} {self.ema=}"
