import numpy as np

class CrossEntropyWithSoftmax:
	def __init__(self):
		self.softmax_out = None
	
	def forward(self, logits, labels):
		assert len(logits.shape) == 3
		B, T, V = logits.shape

		out_flat = np.reshape(logits, (B * T, V))
		labels_flat = np.reshape(labels, (B * T))

		# Softmax is shift-invariant so we substract max_logit for numerical stability
		max_logit = np.max(out_flat, axis=-1, keepdims=True)
		
		# Softmax output
		softmax_out = np.exp(out_flat - max_logit) / np.sum(np.exp(out_flat - max_logit), axis=-1, keepdims=True)
		self.softmax_out = softmax_out
		self.labels_flat = labels_flat
		self.B = B
		self.T = T
		self.V = V

		# Cross-entropy loss per sample
		return -np.sum((np.log(softmax_out[np.arange(B * T), labels_flat] + 1e-9))) / out_flat.shape[0]
	
	def backward(self):
		# Analytically derived gradient of cross entropy + softmax combined
		self.softmax_out[np.arange(self.B * self.T), self.labels_flat] -= 1
		grad = self.softmax_out / (self.B * self.T)

		return np.reshape(grad, (self.B, self.T, self.V))
	
	def get_name(self):
		return "CrossEntropyWithSoftmax"
	
class Z_LossWithSoftmax:
	def __init__(self, alpha = 1e-4):
		self.alpha = alpha
		self.log_softmax_z = None
		self.softmax_out = None
	
	def forward(self, logits, labels):
		assert len(logits.shape) == 3
		B, T, V = logits.shape

		out_flat = np.reshape(logits, (B * T, V))
		labels_flat = np.reshape(labels, (B * T))

		# Softmax is shift-invariant so we substract max_logit for numerical stability
		max_logit = np.max(out_flat, axis=-1, keepdims=True)
		
		# Softmax output
		exp_shifted = np.exp(out_flat - max_logit)
		denominator = np.sum(exp_shifted, axis=-1, keepdims=True)
		softmax_out = exp_shifted / denominator

		self.log_softmax_z = np.log(denominator + 1e-9) + max_logit
		self.softmax_out = softmax_out
		self.labels_flat = labels_flat
		self.B = B
		self.T = T
		self.V = V

		# Cross-entropy loss per sample
		loss_ce = -np.sum((np.log(softmax_out[np.arange(B * T), labels_flat] + 1e-9)))
		loss_z = np.sum(self.alpha * np.square(self.log_softmax_z))
		return (loss_ce + loss_z) / out_flat.shape[0]
	
	def backward(self):
		# Analytically derived gradient of cross entropy + softmax combined
		grad = self.softmax_out * (1 + 2 * self.alpha * self.log_softmax_z)
		grad[np.arange(self.B * self.T), self.labels_flat] -= 1
		grad = grad / (self.B * self.T)
		
		return np.reshape(grad, (self.B, self.T, self.V))
	
	def get_name(self):
		return "Z_LossWithSoftmax"

class Linear:
	def __init__(self, input_units, output_units, include_bias=True):
		self.weights = np.random.randn(input_units, output_units) * 0.02
		if include_bias:
			self.bias = np.zeros((1, output_units))
			self.grad_bias = np.zeros(self.bias.shape)
		self.inputs = None
		self.include_bias = include_bias

		# Gradients
		self.grad_weights = np.zeros(self.weights.shape)
	
	def get_params(self):
		if self.include_bias:
			return {"layer_name": "Linear", "layer_parameters": None, 
				"children": [
					{"layer_name": "weights", "layer_parameters": (self.weights, self.grad_weights), "children": None}, 
					{"layer_name": "bias", "layer_parameters": (self.bias, self.grad_bias), "children": None}
				]
			}
		else:
			return {"layer_name": "Linear", "layer_parameters": None,
				"children": [
					{"layer_name": "weights", "layer_parameters": (self.weights, self.grad_weights), "children": None}
				]
			}
	
	def forward(self, inputs):
		self.inputs = inputs
		if self.include_bias:
			return inputs @ self.weights + self.bias
		else:
			return inputs @ self.weights
	
	def backward(self, prev_grad):
		inputs_flat = self.inputs.reshape(-1, self.inputs.shape[-1])
		prev_grad_flat = prev_grad.reshape(-1, prev_grad.shape[-1])

		dL_dA = prev_grad @ self.weights.T
		dL_dW = inputs_flat.T @ prev_grad_flat

		if self.include_bias:
			dL_dB = np.sum(prev_grad_flat, axis=0, keepdims=True)
			self.grad_bias += dL_dB

		# Save gradients
		self.grad_weights += dL_dW

		return dL_dA

class ReLU:
	def __init__(self):
		self.inputs = None

	def forward(self, inputs):
		self.inputs = inputs
		return np.maximum(0, inputs)
	
	def backward(self, prev_grad):
		return np.maximum(0, np.sign(self.inputs)) * prev_grad

class FeedForwardNetwork:
	def __init__(self, input_units, hidden_units, output_units):
		self.linear1 = Linear(input_units, hidden_units)
		self.activation = ReLU()
		self.linear2 = Linear(hidden_units, output_units)
	
	def get_params(self):
		return {"layer_name": "FNN", "layer_parameters": None, "children": [self.linear1.get_params(), self.linear2.get_params()]}
	
	def forward(self, inputs):
		x = self.linear1.forward(inputs)
		x = self.activation.forward(x)
		x = self.linear2.forward(x)
		return x
	
	def backward(self, prev_grad):
		prev_grad = self.linear2.backward(prev_grad)
		prev_grad = self.activation.backward(prev_grad)
		prev_grad = self.linear1.backward(prev_grad)
		return prev_grad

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

		# Gradients
		self.grad_gain = np.zeros(self.gain.shape)
		self.grad_bias = np.zeros(self.bias.shape)
	
	def get_params(self):
		return {"layer_name": "LayerNorm", "layer_parameters": None,
				"children": [
					{"layer_name": "gain", "layer_parameters": (self.gain, self.grad_gain), "children": None}, 
					{"layer_name": "bias", "layer_parameters": (self.bias, self.grad_bias), "children": None}
				]
			}

	def forward(self, inputs):
		epsilon = 1e-5
		self.mean = (1 / self.input_dim) * np.sum(inputs, axis=-1, keepdims=True)
		self.mu = inputs - self.mean
		self.var = (1 / self.input_dim) * np.sum(np.square(self.mu), axis=-1, keepdims=True)
		self.std = np.sqrt(self.var + epsilon)
		self.out = self.gain * (self.mu / self.std) + self.bias

		return self.out
	
	def backward(self, prev_grad):
		# Derivation of LayerNorm is kinda tedious and hard
		# I used https://robotchinwag.com/posts/layer-normalization-deriving-the-gradient-for-the-backward-pass/
		direct_path = prev_grad * (self.gain / self.std)
		indirect_path = np.sum(
					(prev_grad[..., np.newaxis] * 1/(self.input_dim) * (self.gain[..., np.newaxis]) * 
	  				(1/(self.std[..., np.newaxis]) + (np.expand_dims(self.mu, axis=-1) * np.expand_dims(self.mu, axis=-2))/(np.power(self.std[..., np.newaxis], 3)))),
			  	axis=-2)
		dL_dX = direct_path - indirect_path
		dL_dGain = np.sum(np.sum(prev_grad * (self.mu / self.std), axis=0, keepdims=True), axis=1)
		

		dL_dB = np.sum(np.sum(prev_grad, axis=0, keepdims=True), axis=1)

		# Save gradients
		self.grad_gain += dL_dGain
		self.grad_bias += dL_dB

		return dL_dX
	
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
	
	def backward(self, prev_grad):
		return prev_grad * self.softmax_out - self.softmax_out * np.sum(self.softmax_out * prev_grad, axis=-1, keepdims=True)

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
	
	def get_params(self):
		return {"layer_name": "MultiHeadAttention", 
		  "layer_parameters": None, 
		  "children": [self.query_linear.get_params(), self.key_linear.get_params(), self.value_linear.get_params(), self.final_projection.get_params()]}
	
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

		prev_grad = self.final_projection.backward(prev_grad)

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

		dL_dA_value_linear = self.value_linear.backward(dL_dValue)
		dL_dA_key_linear = self.key_linear.backward(dL_dKeys)
		dL_dA_query_linear = self.query_linear.backward(dL_dQueries)

		grad_in = dL_dA_value_linear + dL_dA_key_linear + dL_dA_query_linear

		# Return grad_in, grad_query_linear, grad_key_linear, grad_value_linear
		return grad_in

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

		prev_grad = self.final_projection.backward(prev_grad)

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

		dL_dA_value_linear = self.value_linear.backward(dL_dValue)
		dL_dA_key_linear = self.key_linear.backward(dL_dKeys)
		dL_dA_query_linear = self.query_linear.backward(dL_dQueries)

		grad_decoder = dL_dA_query_linear
		grad_encoder = dL_dA_value_linear + dL_dA_key_linear

		# Return grad_in, grad_query_linear, grad_key_linear, grad_value_linear
		return grad_decoder, grad_encoder

class EmbeddingLayer:
	def __init__(self, vocab_size, embedding_dim):
		self.embeddings = np.random.randn(vocab_size, embedding_dim) * 0.02
		self.inputs = None

		# Gradients
		self.grad_embeddings = np.zeros(self.embeddings.shape)
	
	def get_params(self):
		return {"layer_name": "EmbeddingLayer", "layer_parameters": None,
				"children": [
					{"layer_name": "weights", "layer_parameters": (self.embeddings, self.grad_embeddings), "children": None}
				]
			}

	def forward(self, inputs):
		self.inputs = inputs
		return self.embeddings[inputs]

	def backward(self, prev_grad):
		grad_embeddings = np.zeros(self.embeddings.shape)
		np.add.at(grad_embeddings, self.inputs, prev_grad)

		self.grad_embeddings += grad_embeddings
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
	def __init__(self, dim_model, n_heads, ln_position="post"):
		self.ln_position = ln_position

		self.layernorm1 = LayerNorm(dim_model)
		self.multi_head_attention = MultiHeadAttention(dim_model, dim_model, n_heads)

		self.layernorm2 = LayerNorm(dim_model)
		self.ffn = FeedForwardNetwork(dim_model, 4 * dim_model, dim_model)
	
	def get_params(self):
		return {"layer_name": "EncoderBlock", "layer_parameters": None, 
		  "children": [self.layernorm1.get_params(), self.multi_head_attention.get_params(), self.layernorm2.get_params(), self.ffn.get_params()]}
	
	def forward(self, inputs, padding_mask = None):
		if self.ln_position == "post":
			out = inputs + self.multi_head_attention.forward(inputs)
			out = self.layernorm1.forward(out)
			out = out + self.ffn.forward(out)
			return self.layernorm2.forward(out)
		
		elif self.ln_position == "pre":
			out = inputs + self.multi_head_attention.forward(self.layernorm1.forward(inputs))
			return out + self.ffn.forward(self.layernorm2.forward(out))
	
	def backward(self, prev_grad):
		if self.ln_position == "post":
			prev_grad = self.layernorm2.backward(prev_grad)
			prev_grad = prev_grad + self.ffn.backward(prev_grad)
			prev_grad = self.layernorm1.backward(prev_grad)
			return prev_grad + self.multi_head_attention.backward(prev_grad)
		
		elif self.ln_position == "pre":
			prev_grad = prev_grad + self.layernorm2.backward(self.ffn.backward(prev_grad))
			return prev_grad + self.layernorm1.backward(self.multi_head_attention.backward(prev_grad))

class DecoderBlock:
	def __init__(self, dim_model, n_heads, ln_position="post"):
		self.ln_position = ln_position

		self.multi_head_attention = MultiHeadAttention(dim_model, dim_model, n_heads) # Masked
		self.layernorm1 = LayerNorm(dim_model)

		self.cross_attention = CrossAttention(dim_model, dim_model, n_heads) # Cross Attention
		self.layernorm2 = LayerNorm(dim_model)

		self.ffn = FeedForwardNetwork(dim_model, 4 * dim_model, dim_model)
		self.layernorm3 = LayerNorm(dim_model)
	
	def get_params(self):
		return {"layer_name": "EncoderBlock", "layer_parameters": None,
		  "children": [
			  self.multi_head_attention.get_params(), 
			  self.layernorm1.get_params(),
			  self.cross_attention.get_params(),
			  self.layernorm2.get_params(), 
			  self.ffn.get_params(),
			  self.layernorm3.get_params()
		]}
	
	def forward(self, queries_input, keys_inputs, values_inputs, mask_attention = None, padding_mask = None):
		if self.ln_position == "post":
			out = queries_input + self.multi_head_attention.forward(queries_input, mask=mask_attention)
			out = self.layernorm1.forward(out)

			out = out + self.cross_attention.forward(out, keys_inputs, values_inputs, mask=padding_mask)
			out = self.layernorm2.forward(out)

			out = out + self.ffn.forward(out)
			out = self.layernorm3.forward(out)
		
		elif self.ln_position == "pre":
			out = queries_input + self.multi_head_attention.forward(self.layernorm1.forward(queries_input), mask=mask_attention)
			out = out + self.cross_attention.forward(self.layernorm2.forward(out), keys_inputs, values_inputs, mask=padding_mask)
			out = out + self.ffn.forward(self.layernorm3.forward(out))
		
		return out
	
	def backward(self, prev_grad):
		if self.ln_position == "post":
			prev_grad = self.layernorm3.backward(prev_grad)
			prev_grad = prev_grad + self.ffn.backward(prev_grad)

			prev_grad = self.layernorm2.backward(prev_grad)
			grad_decoder, grad_encoder = self.cross_attention.backward(prev_grad)
			prev_grad = prev_grad + grad_decoder

			prev_grad = self.layernorm1.backward(prev_grad)
			prev_grad = prev_grad + self.multi_head_attention.backward(prev_grad)
		
		elif self.ln_position == "pre":
			prev_grad = prev_grad + self.layernorm3.backward(self.ffn.backward(prev_grad.copy()))

			grad_decoder, grad_encoder = self.cross_attention.backward(prev_grad.copy())
			prev_grad = prev_grad + self.layernorm2.backward(grad_decoder)
			
			prev_grad = prev_grad + self.layernorm1.backward(self.multi_head_attention.backward(prev_grad.copy()))
		
		return prev_grad, grad_encoder
	
class Transformer:
	def __init__(self, vocab_size, blocks, dim_model, n_heads, ln_position="post"):
		self.vocab_size = vocab_size

		# Encoder
		self.embedding_encoder = EmbeddingLayer(vocab_size, embedding_dim=dim_model)
		self.positional_encodings_encoder = PositionalEncodings(dim_model)
		self.encoder_blocks = [EncoderBlock(dim_model, n_heads, ln_position) for _ in range(blocks)]

		# Decoder
		self.embedding_decoder = EmbeddingLayer(vocab_size, embedding_dim=dim_model)
		self.positional_encodings_decoder = PositionalEncodings(dim_model)
		self.decoder_blocks = [DecoderBlock(dim_model, n_heads, ln_position) for _ in range(blocks)]

		# Final Layer
		self.final_linear = Linear(dim_model, self.vocab_size)
		self.loss_function = CrossEntropyWithSoftmax()
	
	def get_params(self):
		encoder_dict = {"layer_name": "Encoder", "layer_parameters": None, 
			"children": [self.embedding_encoder.get_params()] + [enc.get_params() for enc in self.encoder_blocks]}
		
		decoder_dict = {"layer_name": "Decoder", "layer_parameters": None, 
			"children": [self.embedding_decoder.get_params()] + [dec.get_params() for dec in self.decoder_blocks]}
		
		final_linear_layer = self.final_linear.get_params()
		
		return [encoder_dict, decoder_dict, final_linear_layer]
	
	def forward(self, input_tokens_encoder, input_tokens_decoder, mask_attention = None, padding_mask_encoder = None, padding_mask_decoder = None):
		B_e, _ = input_tokens_encoder.shape
		B_d, T_d = input_tokens_decoder.shape
		assert B_e == B_d

		# Encoder forward
		out_e = self.embedding_encoder.forward(input_tokens_encoder)
		out_e = self.positional_encodings_encoder.forward(out_e)

		for encoder in self.encoder_blocks:
			out_e = encoder.forward(out_e, padding_mask=padding_mask_encoder)

		# Decoder forward
		out_d = self.embedding_decoder.forward(input_tokens_decoder)
		out_d = self.positional_encodings_decoder.forward(out_d)

		for decoder in self.decoder_blocks:
			out_d = decoder.forward(
				queries_input=out_d,
				keys_inputs=out_e,
				values_inputs=out_e,
				mask_attention=mask_attention,
				padding_mask=padding_mask_decoder
			)
		
		return self.final_linear.forward(out_d)
	
	def backward(self, grad):
		grad = self.final_linear.backward(grad)

		# Backward pass for decoder
		for idx, decoder in enumerate(reversed(self.decoder_blocks)):
			if idx == 0:
				grad_decoder, grad_encoder = decoder.backward(grad)
			else:
				grad_decoder, tmp_grad_encoder = decoder.backward(grad_decoder)
				grad_encoder += tmp_grad_encoder
		
		grad_decoder = self.positional_encodings_decoder.backward(grad_decoder)
		grad_decoder = self.embedding_decoder.backward(grad_decoder)

		# Backward pass for encoder
		for encoder in reversed(self.encoder_blocks):
			grad_encoder = encoder.backward(grad_encoder)
		
		grad_encoder = self.positional_encodings_encoder.backward(grad_encoder)
		grad_encoder = self.embedding_encoder.backward(grad_encoder)

		return grad_decoder, grad_encoder

class DecoderOnlyBlock:
	def __init__(self, dim_model, n_heads, ln_position="pre", res_weight_init_scale = 1):
		self.ln_position = ln_position

		self.multi_head_attention = MultiHeadAttention(dim_model, dim_model, n_heads) # Masked
		self.layernorm1 = LayerNorm(dim_model)

		self.ffn = FeedForwardNetwork(dim_model, 4 * dim_model, dim_model)
		self.layernorm2 = LayerNorm(dim_model)

		# Residual Stream Scaling
		self.ffn.linear2.weights *= res_weight_init_scale
		self.multi_head_attention.final_projection.weights *= res_weight_init_scale
	
	def get_params(self):
		return {"layer_name": "EncoderBlock", "layer_parameters": None,
		  "children": [
			  self.multi_head_attention.get_params(), 
			  self.layernorm1.get_params(),
			  self.ffn.get_params(),
			  self.layernorm2.get_params()
		]}
	
	def forward(self, inputs, mask_attention = None, padding_mask = None):
		if self.ln_position == "post":
			out = inputs + self.multi_head_attention.forward(inputs, mask=mask_attention)
			out = self.layernorm1.forward(out)

			out = out + self.ffn.forward(out)
			out = self.layernorm2.forward(out)
		
		elif self.ln_position == "pre":
			out = inputs + self.multi_head_attention.forward(self.layernorm1.forward(inputs), mask=mask_attention)
			out = out + self.ffn.forward(self.layernorm2.forward(out))
		
		return out
	
	def backward(self, prev_grad):
		if self.ln_position == "post":
			prev_grad = self.layernorm2.backward(prev_grad)
			prev_grad = prev_grad + self.ffn.backward(prev_grad)

			prev_grad = self.layernorm1.backward(prev_grad)
			prev_grad = prev_grad + self.multi_head_attention.backward(prev_grad)
		
		elif self.ln_position == "pre":
			prev_grad = prev_grad + self.layernorm2.backward(self.ffn.backward(prev_grad.copy()))
			prev_grad = prev_grad + self.layernorm1.backward(self.multi_head_attention.backward(prev_grad.copy()))
		
		return prev_grad

class GPT:
	def __init__(self, vocab_size, blocks, dim_model, n_heads, ln_position="pre"):
		self.vocab_size = vocab_size

		# Decoder
		self.embedding_decoder = EmbeddingLayer(vocab_size, embedding_dim=dim_model)
		self.positional_encodings_decoder = PositionalEncodings(dim_model)
		res_weight_init_scale = (2 * blocks)**(-0.5)
		self.decoder_blocks = [DecoderOnlyBlock(dim_model, n_heads, ln_position, res_weight_init_scale) for _ in range(blocks)]

		# Final Layer
		self.final_layernorm = LayerNorm(dim_model)
		self.final_linear = Linear(dim_model, self.vocab_size)
		self.loss_function = CrossEntropyWithSoftmax()
	
	def get_params(self):
		decoder_dict = {"layer_name": "Decoder", "layer_parameters": None, 
			"children": [self.embedding_decoder.get_params()] + [dec.get_params() for dec in self.decoder_blocks]}
		
		return [decoder_dict, self.final_layernorm.get_params(), self.final_linear.get_params()]
	
	def forward(self, input_tokens_decoder, mask_attention = None, padding_mask = None):
		# Decoder forward
		out_d = self.embedding_decoder.forward(input_tokens_decoder)
		out_d = self.positional_encodings_decoder.forward(out_d)

		for decoder in self.decoder_blocks:
			out_d = decoder.forward(
				inputs=out_d,
				mask_attention=mask_attention,
				padding_mask=padding_mask
			)
		
		out = self.final_layernorm.forward(out_d)
		return self.final_linear.forward(out)
	
	def backward(self, grad):
		grad = self.final_linear.backward(grad)
		grad = self.final_layernorm.backward(grad)

		# Backward pass for decoder
		for decoder in reversed(self.decoder_blocks):
			grad = decoder.backward(grad)
		
		grad = self.positional_encodings_decoder.backward(grad)
		grad = self.embedding_decoder.backward(grad)

		return grad