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
		loss = -np.sum((np.log(softmax_out + 1e-9) * labels)) / (logits.shape[0] * logits.shape[1])

		return loss
	
	def backward(self, labels):
		batch_size = labels.shape[0] * labels.shape[1]
		# Analytically derived gradient of cross entropy + softmax combined
		return (self.softmax_out - labels) / batch_size

class Linear:
	def __init__(self, input_units, output_units, include_bias=True):
		self.weights = np.random.randn(input_units, output_units) * np.sqrt(2/input_units) # He initialization
		if include_bias:
			self.bias = np.zeros((1, output_units))
		self.inputs = None
		self.include_bias = include_bias
	
	def forward(self, inputs):
		self.inputs = inputs
		if self.include_bias:
			return inputs @ self.weights + self.bias
		else:
			return inputs @ self.weights
	
	def backward(self, prev_grads):
		inputs_flat = self.inputs.reshape(-1, self.inputs.shape[-1])
		prev_grads_flat = prev_grads.reshape(-1, prev_grads.shape[-1])

		dL_dA = prev_grads @ self.weights.T
		dL_dW = inputs_flat.T @ prev_grads_flat

		if self.include_bias:
			dL_dB = np.sum(prev_grads_flat, axis=0, keepdims=True)
		else:
			dL_dB = None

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
	
class Softmax:
	def __init__(self):
		self.softmax_out = None
	
	def forward(self, inputs):
		# Softmax is shift-invariant so we substract max_logit for numerical stability
		max_logit = np.max(inputs, axis=-1, keepdims=True)
		
		# Softmax output
		softmax_out = np.exp(inputs - max_logit) / np.sum(np.exp(inputs - max_logit), axis=-1, keepdims=True)
		self.softmax_out = softmax_out

		return softmax_out
	
	def backward(self, prev_grads):
		return prev_grads * self.softmax_out - self.softmax_out * np.sum(self.softmax_out * prev_grads, axis=-1, keepdims=True)

class MultiHeadAttention:
	def __init__(self, dim_in, dim_out, n_heads):
		self.dim_in = dim_in
		self.dim_out = dim_out
		self.n_heads = n_heads

		self.query_linear = Linear(dim_in, dim_out, include_bias=False)
		self.key_linear = Linear(dim_in, dim_out, include_bias=False)
		self.value_linear = Linear(dim_in, dim_out, include_bias=False)
		self.softmax = Softmax()
		self.final_projection = Linear(dim_out, dim_out, include_bias=False)

		# Save for backprop
		self.queries_matrix = None
		self.keys_matrix = None
		self.values_matrix = None
		self.attention_weights = None
	
	def forward(self, inputs, mask = None):
		B, T, D = inputs.shape

		queries = self.query_linear.forward(inputs)
		keys = self.key_linear.forward(inputs)
		values = self.value_linear.forward(inputs)

		# (B, token_length, number_heads, head_dimension)
		queries = np.reshape(queries, (B, T, self.n_heads, self.dim_out // self.n_heads))
		keys = np.reshape(keys, (B, T, self.n_heads, self.dim_out // self.n_heads))
		values = np.reshape(values, (B, T, self.n_heads, self.dim_out // self.n_heads))

		# (B, number_heads, token_length, head_dimension)
		queries = np.transpose(queries, axes=[0, 2, 1, 3])
		keys = np.transpose(keys, axes=[0, 2, 1, 3])
		values = np.transpose(values, axes=[0, 2, 1, 3])

		attention_scores = queries @ np.transpose(keys, axes=[0, 1, 3, 2])
		attention_scores = attention_scores / np.sqrt(keys.shape[-1])

		if mask is not None:
			attention_scores += mask
		
		attention_weights = self.softmax.forward(attention_scores)

		final_vector = attention_weights @ values

		# (B, token_length, number_heads, head_dimension)
		final_vector = np.transpose(final_vector, axes=[0, 2, 1, 3])
		final_vector = np.reshape(final_vector, (B, T, self.dim_out))
		final_vector = self.final_projection.forward(final_vector)

		# Store stuff for backprop
		self.queries_matrix = queries
		self.keys_matrix = keys
		self.values_matrix = values
		self.attention_weights = attention_weights

		return final_vector
	
	def backward(self, prev_grad):
		B, T, D = prev_grad.shape
		assert D == self.dim_out

		prev_grad, _, _ = self.final_projection.backward(prev_grad)

		prev_grad = np.reshape(prev_grad, (B, T, self.n_heads, self.dim_out // self.n_heads))
		
		# (B, number_heads, token_length, head_dimension)
		prev_grad = np.transpose(prev_grad, axes=[0, 2, 1, 3])

		dL_dValue = np.transpose(self.attention_weights, axes=[0, 1, 3, 2]) @ prev_grad
		
		dL_dAttention_Weights = prev_grad @ np.transpose(self.values_matrix, axes=[0, 1, 3, 2])
		dL_dAttention_Scores = self.softmax.backward(dL_dAttention_Weights) * 1/np.sqrt(self.keys_matrix.shape[-1])
		dL_dKeys = np.transpose(dL_dAttention_Scores, axes=[0, 1, 3, 2]) @ self.queries_matrix
		dL_dQueries = dL_dAttention_Scores @ self.keys_matrix

		# (B, token_length, number_heads, head_dimension)
		dL_dValue = np.transpose(dL_dValue, axes=[0, 2, 1, 3])
		dL_dKeys = np.transpose(dL_dKeys, axes=[0, 2, 1, 3])
		dL_dQueries = np.transpose(dL_dQueries, axes=[0, 2, 1, 3])

		# (B, token_length, dim_in)
		dL_dValue = np.reshape(dL_dValue, (B, T, self.dim_out))
		dL_dKeys = np.reshape(dL_dKeys, (B, T, self.dim_out))
		dL_dQueries = np.reshape(dL_dQueries, (B, T, self.dim_out))

		dL_dA_value_linear, grad_value_linear, _ = self.value_linear.backward(dL_dValue)
		dL_dA_key_linear, grad_key_linear, _ = self.key_linear.backward(dL_dKeys)
		dL_dA_query_linear, grad_query_linear, _ = self.query_linear.backward(dL_dQueries)

		grad_in = dL_dA_value_linear + dL_dA_key_linear + dL_dA_query_linear

		# Return grad_in, grad_query_linear, grad_key_linear, grad_value_linear
		return grad_in, grad_query_linear, grad_key_linear, grad_value_linear

class CrossAttention(MultiHeadAttention):
	def __init__(self, dim_in, dim_out, n_heads):
		super().__init__(dim_in, dim_out, n_heads)

	def forward(self, queries_inputs, keys_inputs, values_inputs, mask = None):
		B, T_q, D = queries_inputs.shape
		_, T_k, _ = keys_inputs.shape

		queries = self.query_linear.forward(queries_inputs)
		keys = self.key_linear.forward(keys_inputs)
		values = self.value_linear.forward(values_inputs)

		queries = np.reshape(queries, (B, T_q, self.n_heads, self.dim_out // self.n_heads))
		keys = np.reshape(keys, (B, T_k, self.n_heads, self.dim_out // self.n_heads))
		values = np.reshape(values, (B, T_k, self.n_heads, self.dim_out // self.n_heads))

		# (B, number_heads, token_length, head_dimension)
		queries = np.transpose(queries, axes=[0, 2, 1, 3])
		keys = np.transpose(keys, axes=[0, 2, 1, 3])
		values = np.transpose(values, axes=[0, 2, 1, 3])

		attention_scores = queries @ np.transpose(keys, axes=[0, 1, 3, 2])
		attention_scores = attention_scores / np.sqrt(keys.shape[-1])

		if mask is not None:
			attention_scores += mask
		
		attention_weights = self.softmax.forward(attention_scores)

		final_vector = attention_weights @ values

		# (B, token_length, number_heads, head_dimension)
		final_vector = np.transpose(final_vector, axes=[0, 2, 1, 3])
		final_vector = np.reshape(final_vector, (B, T_q, self.dim_out))
		final_vector = self.final_projection.forward(final_vector)

		# Store stuff for backprop
		self.queries_matrix = queries
		self.keys_matrix = keys
		self.values_matrix = values
		self.attention_weights = attention_weights

		return final_vector
	
	def backward(self, prev_grad):
		B, T_q, D = prev_grad.shape
		T_k = self.keys_matrix.shape[2]
		assert D == self.dim_out

		prev_grad, _, _ = self.final_projection.backward(prev_grad)

		prev_grad = np.reshape(prev_grad, (B, T_q, self.n_heads, self.dim_out // self.n_heads))
		
		# (B, number_heads, token_length, head_dimension)
		prev_grad = np.transpose(prev_grad, axes=[0, 2, 1, 3])

		dL_dValue = np.transpose(self.attention_weights, axes=[0, 1, 3, 2]) @ prev_grad
		
		dL_dAttention_Weights = prev_grad @ np.transpose(self.values_matrix, axes=[0, 1, 3, 2])
		dL_dAttention_Scores = self.softmax.backward(dL_dAttention_Weights) * 1/np.sqrt(self.keys_matrix.shape[-1])
		dL_dKeys = np.transpose(dL_dAttention_Scores, axes=[0, 1, 3, 2]) @ self.queries_matrix
		dL_dQueries = dL_dAttention_Scores @ self.keys_matrix

		# (B, token_length, number_heads, head_dimension)
		dL_dValue = np.transpose(dL_dValue, axes=[0, 2, 1, 3])
		dL_dKeys = np.transpose(dL_dKeys, axes=[0, 2, 1, 3])
		dL_dQueries = np.transpose(dL_dQueries, axes=[0, 2, 1, 3])

		# (B, token_length, dim_in)
		dL_dValue = np.reshape(dL_dValue, (B, T_k, self.dim_out))
		dL_dKeys = np.reshape(dL_dKeys, (B, T_k, self.dim_out))
		dL_dQueries = np.reshape(dL_dQueries, (B, T_q, self.dim_out))

		dL_dA_value_linear, grad_value_linear, _ = self.value_linear.backward(dL_dValue)
		dL_dA_key_linear, grad_key_linear, _ = self.key_linear.backward(dL_dKeys)
		dL_dA_query_linear, grad_query_linear, _ = self.query_linear.backward(dL_dQueries)

		grad_decoder = dL_dA_query_linear
		grad_encoder = dL_dA_value_linear + dL_dA_key_linear

		# Return grad_in, grad_query_linear, grad_key_linear, grad_value_linear
		return grad_encoder, grad_decoder, grad_query_linear, grad_key_linear, grad_value_linear

class EmbeddingLayer:
	def __init__(self, vocab_size, embedding_dim):
		self.embeddings = np.random.randn(vocab_size, embedding_dim) * 0.02
		self.inputs = None

	def forward(self, inputs):
		self.inputs = inputs
		return self.embeddings[inputs]

	def backward(self, prev_grad):
		grad_embeddings = np.zeros(self.embeddings.shape)
		np.add.at(grad_embeddings, self.inputs, prev_grad)

		return grad_embeddings
	
class PositionalEncodings:
	def __init__(self, embedding_length):
		self.embedding_length = embedding_length

	def forward(self, inputs):
		B, T, _ = inputs.shape

		pos = np.arange(0, T, 1, dtype=int)[:, np.newaxis]
		denominator = (np.arange(0, self.embedding_length, 1) // 2 * 2) / self.embedding_length
		denominator = 1/(10000**denominator)
		denominator = denominator[np.newaxis, ...]

		inner = pos * denominator
		pe_sin = np.sin(inner)
		pe_cos = np.cos(inner)

		pe_sin[:, np.arange(1, self.embedding_length, 2)] = 0
		pe_cos[:, np.arange(0, self.embedding_length, 2)] = 0

		positional_encodings = pe_sin + pe_cos

		return inputs + positional_encodings[np.newaxis, ...]

	def backward(self, prev_grad):
		return prev_grad

class EncoderBlock:
	def __init__(self, dim_model, n_heads):
		self.multi_head_attention = MultiHeadAttention(dim_model, dim_model, n_heads)
		self.res_connection1 = ResidualConnection(self.multi_head_attention)
		self.layernorm1 = LayerNorm(dim_model)

		self.ffn = FeedForwardNetwork(dim_model, 4 * dim_model, dim_model)
		self.res_connection2 = ResidualConnection(self.ffn)
		self.layernorm2 = LayerNorm(dim_model)
	
	def forward(self, inputs):
		out = self.res_connection1.forward(inputs)
		out = self.layernorm1.forward(out)
		out = self.res_connection2.forward(out)
		return self.layernorm2.forward(out)
	
	def backward(self, prev_grad):
		grads, dL_dGain2, dL_dB2 = self.layernorm2.backward(prev_grad)
		grads = self.res_connection2.backward(grads)
		grads, dL_dGain1, dL_dB1 = self.layernorm1.backward(grads)
		return self.res_connection1.backward(grads)

# class DecoderBlock:
# 	def __init__(self, dim_model, n_heads):
# 		self.multi_head_attention = MultiHeadAttention(dim_model, dim_model, n_heads)
# 		self.res_connection1 = ResidualConnection(self.multi_head_attention)
# 		self.layernorm1 = LayerNorm(dim_model)

# 		self.ffn = FeedForwardNetwork(dim_model, 4 * dim_model, dim_model)
# 		self.res_connection2 = ResidualConnection(self.ffn)
# 		self.layernorm2 = LayerNorm(dim_model)
	
# 	def forward(self, inputs):
# 		out = self.res_connection1.forward(inputs)
# 		out = self.layernorm1.forward(out)
# 		out = self.res_connection2.forward(out)
# 		return self.layernorm2.forward(out)
	
# 	def backward(self, prev_grad):
# 		grads, dL_dGain2, dL_dB2 = self.layernorm2.backward(prev_grad)
# 		grads = self.res_connection2.backward(grads)
# 		grads, dL_dGain1, dL_dB1 = self.layernorm1.backward(grads)
# 		return self.res_connection1.backward(grads)