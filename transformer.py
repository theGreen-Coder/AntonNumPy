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
		loss = -np.sum((np.log(softmax_out + 1e-9) * labels), axis=-1, keepdims=True)

		return loss
	
	def backward(self, labels):
		# Analytically derived gradient of cross entropy + softmax combined
		return self.softmax_out - labels

class ReLU:
	def __init__(self):
		self.inputs = None

	def forward(self, inputs):
		self.inputs = inputs
		return np.maximum(0, inputs)
	
	def backward(self, prev_grads):
		return np.maximum(0, np.sign(self.inputs)) * prev_grads