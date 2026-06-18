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