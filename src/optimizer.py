import numpy as np

class Optimizer:
	def __init__(self, model):
		self.model = model
		self.params = []
		self.init_parameters()

	def init_parameters(self):
		stack = []
		root_sibling_counts = {}
		
		for elem in reversed(self.model.get_params()):
			stack.append((elem, "", root_sibling_counts))

		while len(stack) > 0:
			elem, prefix, sibling_counts = stack.pop()

			name = elem["layer_name"]
			sibling_counts[name] = sibling_counts.get(name, 0) + 1
			
			if "full_name" not in elem.keys():
				if prefix == "":
					elem["full_name"] = name + "_" + str(sibling_counts[name])
				else:
					elem["full_name"] = prefix + "." + name + "_" + str(sibling_counts[name])
			
			if elem["layer_parameters"]:
				params, params_grad = elem["layer_parameters"]
				self.params.append((elem["full_name"], params, params_grad))
			
			if elem.get("children") is not None:
				next_prefix = elem["full_name"]
				child_sibling_counts = {}
				
				for child in reversed(elem["children"]):
					stack.append((child, next_prefix, child_sibling_counts))

	def zero_out_gradients(self):
		for param in self.params:
			full_name, theta, theta_grad = param
			theta_grad.fill(0.0)
	
	def get_gradient_norm(self):
		sum = 0
		for param in self.params:
			full_name, theta, theta_grad = param
			sum += np.sum(np.square(theta_grad))

		return np.sqrt(sum)
	
	def clip_grad_norm(self, max_norm=1.0):
		norm = self.get_gradient_norm()

		if abs(norm) > max_norm:
			for param in self.params:
				full_name, theta, theta_grad = param
				theta_grad *= max_norm/(norm + 1e-6)
		
		return norm

class SGD(Optimizer):
	def __init__(self, model):
		super().__init__(model)

	def update_parameters(self, lr):
		for param in self.params:
			full_name, theta, theta_grad = param
			theta -= lr * theta_grad
	
	def get_name():
		return "SGD"

class AdamW(Optimizer):
	def __init__(self, model, lr_schedule, beta1=0.9, beta2=0.999, weight_decay=0.0):
		super().__init__(model)
		self.beta1 = beta1
		self.beta2 = beta2
		self.weight_decay = weight_decay
		self.lr_schedule = lr_schedule
		self.t = 0

		self.m_t = []
		self.v_t = []

		for param in self.params:
			full_name, theta, theta_grad = param
			self.m_t.append(np.zeros(theta_grad.shape))
			self.v_t.append(np.zeros(theta_grad.shape))

	def update_parameters(self):
		self.t += 1

		for idx, param in enumerate(self.params):
			full_name, theta, theta_grad = param
			
			self.m_t[idx] = self.beta1 * self.m_t[idx] + (1 - self.beta1) * theta_grad
			self.v_t[idx] = self.beta2 * self.v_t[idx] + (1 - self.beta2) * np.square(theta_grad)

			m_t_corrected = self.m_t[idx] / (1 - (self.beta1**self.t))
			v_t_corrected = self.v_t[idx] / (1 - (self.beta2**self.t))

			lr = self.lr_schedule.get_lr(self.t)

			if ".weights" in full_name:
				theta += - lr * (m_t_corrected/(np.sqrt(v_t_corrected) + 1e-8) + self.weight_decay * theta)
			else:
				theta += - lr * m_t_corrected/(np.sqrt(v_t_corrected) + 1e-8)
	
	def get_iteration(self):
		return self.t
	
	def get_name(self):
		return "AdamW"

class ConstantLR:
	def __init__(self, lr):
		self.lr = lr
	
	def get_lr(self, iteration):
		return self.lr

	def get_last_lr(self):
		return self.lr

class CosineDecayWithWarmupLR:
	def __init__(self, lr_max, lr_min, warmup_iter, cos_cycle_iters):
		self.lr = None
		self.lr_max = lr_max
		self.lr_min = lr_min
		self.warmup_iter = warmup_iter
		self.cos_cycle_iters = cos_cycle_iters
	
	def get_lr(self, iteration):
		if iteration <= self.warmup_iter:
			self.lr = (iteration/self.warmup_iter) * self.lr_max
		elif iteration > self.cos_cycle_iters:
			self.lr = self.lr_min
		else:
			self.lr = self.lr_min + 0.5 * (self.lr_max - self.lr_min) * (1 + np.cos(np.pi * ((iteration - self.warmup_iter) / (self.cos_cycle_iters - self.warmup_iter))))
		return self.lr
	
	def get_last_lr(self):
		return self.lr