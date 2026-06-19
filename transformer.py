import numpy as np

class CrossEntropyWithSoftmax:
	def __init__(self):
		self.softmax_out = None
	
	def forward(self, logits, labels):
		# Softmax is shift-invariant so we substract max_logit for numerical stability
		max_logit = np.max(logits, axis=-1, keepdims=True)
		
		# Softmax output
		softmax_out = np.exp(logits - max_logit) / np.sum(np.exp(logits - max_logit), axis=-1, keepdims=True)
		self.softmax_out = softmax_out

		# Cross-entropy loss (assuming one-hot encoding) per sample
		loss = -np.sum((np.log(softmax_out + 1e-9) * labels)) / logits.shape[0]

		return loss
	
	def backward(self, labels):
		batch_size = labels.shape[0]
		# Analytically derived gradient of cross entropy + softmax combined
		return (self.softmax_out - labels) / batch_size

class Linear:
	def __init__(self, input_units, output_units):
		self.weights = np.random.randn(input_units, output_units) * np.sqrt(2/input_units) # He initialization
		self.bias = np.zeros((1, output_units))
		self.inputs = None
	
	def forward(self, inputs):
		self.inputs = inputs
		return inputs @ self.weights + self.bias
	
	def backward(self, prev_grads):
		dL_dA = prev_grads @ self.weights.T
		dL_dW = self.inputs.T @ prev_grads
		dL_dB = np.sum(prev_grads, axis=0, keepdims=True)

		return dL_dA, dL_dW, dL_dB

class ReLU:
	def __init__(self):
		self.inputs = None

	def forward(self, inputs):
		self.inputs = inputs
		return np.maximum(0, inputs)
	
	def backward(self, prev_grads):
		return np.maximum(0, np.sign(self.inputs)) * prev_grads

class FeedForwardNetwork:
	def __init__(self, input_units, hidden_units, output_units):
		self.linear1 = Linear(input_units, hidden_units)
		self.activation = ReLU()
		self.linear2 = Linear(hidden_units, output_units)
	
	def forward(self, inputs):
		x = self.linear1.forward(inputs)
		x = self.activation.forward(x)
		x = self.linear2.forward(x)

		return x
	
	def backward(self, prev_grads):
		dx, _, _   = self.linear2.backward(prev_grads)
		dx = self.activation.backward(dx)
		dx, dL_dW1, dL_dB1 = self.linear1.backward(dx)

		return dx, dL_dW1, dL_dB1

class LayerNorm:
	def __init__(self, input_dim):
		# Parameters
		self.input_dim = input_dim
		self.gain = np.ones((1, input_dim))
		self.bias = np.zeros((1, input_dim))

		# Things to keep track of
		self.mean = None
		self.mu = None
		self.var = None
		self.std = None
		self.out = None

	def forward(self, inputs):
		epsilon = 1e-5
		self.mean = (1 / self.input_dim) * np.sum(inputs, axis=-1, keepdims=True)
		self.mu = inputs - self.mean
		self.var = (1 / self.input_dim) * np.sum(np.square(self.mu), axis=-1, keepdims=True)
		self.std = np.sqrt(self.var + epsilon)
		self.out = self.gain * (self.mu / self.std) + self.bias

		return self.out
	
	def backward(self, prev_grads):
		# Derivation of LayerNorm is kinda tedious and hard
		# I used https://robotchinwag.com/posts/layer-normalization-deriving-the-gradient-for-the-backward-pass/
		direct_path = prev_grads * (self.gain / self.std)
		indirect_path = np.sum(
					(prev_grads[..., np.newaxis] * 1/(self.input_dim) * (self.gain[..., np.newaxis]) * 
	  				(1/(self.std[..., np.newaxis]) + (np.expand_dims(self.mu, axis=-1) * np.expand_dims(self.mu, axis=-2))/(np.power(self.std[..., np.newaxis], 3)))),
			  	axis=-2)
		dL_dX = direct_path - indirect_path
		dL_dGain = np.sum(prev_grads * (self.mu / self.std), axis=0, keepdims=True)
		dL_dB = np.sum(prev_grads, axis=0, keepdims=True)

		return dL_dX, dL_dGain, dL_dB

class ResidualConnection:
	def __init__(self, sublayer):
		self.sublayer = sublayer
	
	def forward(self, inputs):
		return inputs + self.sublayer.forward(inputs)
	
	def backward(self, prev_grads, idx=0):
		sublayer_grads = self.sublayer.backward(prev_grads)
		if isinstance(sublayer_grads, tuple):
			return prev_grads + sublayer_grads[idx]
		return prev_grads + sublayer_grads