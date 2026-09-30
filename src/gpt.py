import numpy as np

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

class CrossEntropyWithSoftmax:
	def __init__(self):
		self.softmax = Softmax()
		self.softmax_out = None
	
	def forward(self, logits, labels):
		assert len(logits.shape) == 3
		B, T, V = logits.shape

		logits_flat = np.reshape(logits, (B * T, V))
		labels_flat = np.reshape(labels, (B * T))

		# Numerically stable cross entropy loss
		# cool explanation: https://jaykmody.com/blog/stable-softmax/
		max_float = np.max(logits_flat, axis=-1, keepdims=True)
		diff = logits_flat - max_float

		lse = max_float + np.log(np.sum(np.exp(diff), axis=-1, keepdims=True))
		log_softmax = np.expand_dims(logits_flat[np.arange(B * T), labels_flat], axis=-1) - lse

		self.lse = lse
		self.logits_flat = logits_flat
		self.labels_flat = labels_flat
		self.B = B
		self.T = T
		self.V = V

		return -np.sum(log_softmax) / logits_flat.shape[0]
	
	def backward(self):
		# Analytically derived gradient of cross entropy + softmax combined
		grad = np.exp(self.logits_flat - self.lse)
		grad[np.arange(self.B * self.T), self.labels_flat] -= 1
		grad /= self.B * self.T

		return np.reshape(grad, (self.B, self.T, self.V))
	
	def get_name(self):
		return "CrossEntropyWithSoftmax"
	
class Z_LossWithSoftmax:
	def __init__(self, alpha = 1e-4):
		self.alpha = alpha
		self.log_softmax_z = None
	
	def forward(self, logits, labels):
		assert len(logits.shape) == 3
		B, T, V = logits.shape

		logits_flat = np.reshape(logits, (B * T, V))
		labels_flat = np.reshape(labels, (B * T))

		# Same Cross-Entropy Loss as before
		max_float = np.max(logits_flat, axis=-1, keepdims=True)
		diff = logits_flat - max_float

		lse = max_float + np.log(np.sum(np.exp(diff), axis=-1, keepdims=True))
		log_softmax = np.expand_dims(logits_flat[np.arange(B * T), labels_flat], axis=-1) - lse

		# Cross-entropy loss per sample
		loss_ce = -np.sum(log_softmax)
		loss_z = np.sum(self.alpha * np.square(lse))

		self.lse = lse
		self.logits_flat = logits_flat
		self.labels_flat = labels_flat
		self.B = B
		self.T = T
		self.V = V

		return (loss_ce + loss_z) / logits_flat.shape[0]
	
	def backward(self):
		# Analytically derived gradient of cross entropy + softmax combined
		grad = np.exp(self.logits_flat - self.lse) * (1 + 2 * self.alpha * self.lse)
		grad[np.arange(self.B * self.T), self.labels_flat] -= 1
		grad /= self.B * self.T
		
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

	def get_params(self):
		return {"layer_name": "FNN", "layer_parameters": None, "children": [self.linear1.get_params(), self.linear2.get_params()]}
	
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
	
	def get_params(self):
		return {"layer_name": "LayerNorm", "layer_parameters": None,
				"children": [
					{"layer_name": "gain", "layer_parameters": (self.gain, self.grad_gain), "children": None}, 
					{"layer_name": "bias", "layer_parameters": (self.bias, self.grad_bias), "children": None}
				]
			}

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

	def get_params(self):
		return {"layer_name": "MultiHeadAttention", 
		  "layer_parameters": None, 
		  "children": [self.query_linear.get_params(), self.key_linear.get_params(), self.value_linear.get_params(), self.final_projection.get_params()]}

class EmbeddingLayer:
	def __init__(self, vocab_size, embedding_dim):
		self.embeddings = np.random.randn(vocab_size, embedding_dim) * 0.02
		self.inputs = None

		# Gradients
		self.grad_embeddings = np.zeros(self.embeddings.shape)
	
	def forward(self, inputs):
		self.inputs = inputs
		return self.embeddings[inputs]

	def backward(self, prev_grad):
		grad_embeddings = np.zeros(self.embeddings.shape)
		np.add.at(grad_embeddings, self.inputs, prev_grad)

		self.grad_embeddings += grad_embeddings
		return grad_embeddings
	
	def get_params(self):
		return {"layer_name": "EmbeddingLayer", "layer_parameters": None,
				"children": [
					{"layer_name": "weights", "layer_parameters": (self.embeddings, self.grad_embeddings), "children": None}
				]
			}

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

class TransformerBlock:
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
		return {"layer_name": "TransformerBlock", "layer_parameters": None,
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
		self.decoder_blocks = [TransformerBlock(dim_model, n_heads, ln_position, res_weight_init_scale) for _ in range(blocks)]

		# Final Layer
		self.final_layernorm = LayerNorm(dim_model)
		self.final_linear = Linear(dim_model, self.vocab_size)
		self.loss_function = CrossEntropyWithSoftmax()
	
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

	def get_params(self):
		decoder_dict = {"layer_name": "Decoder", "layer_parameters": None, 
			"children": [self.embedding_decoder.get_params()] + [dec.get_params() for dec in self.decoder_blocks]}
		
		return [decoder_dict, self.final_layernorm.get_params(), self.final_linear.get_params()]

	def save_model(self, str_file_path):
		state_dict = self.get_params()
		params = {}

		stack = []
		root_sibling_counts = {}
		for i, elem in enumerate(reversed(state_dict)):
			is_last = (i == 0) 
			stack.append((elem, "", is_last, root_sibling_counts))

		while len(stack) > 0:
			elem, prefix, is_last, sibling_counts = stack.pop()

			name = elem["layer_name"]
			sibling_counts[name] = sibling_counts.get(name, 0) + 1
			full_name = name + "_" + str(sibling_counts[name])

			if elem["layer_parameters"] is not None:
				params[prefix + full_name] = elem["layer_parameters"][0].copy()
				print(f"Saving {prefix + full_name}")

			if elem.get("children") is not None:
				next_prefix = prefix + full_name + "."
				child_sibling_counts = {}
				
				for i, child in enumerate(reversed(elem["children"])):
					child_is_last = (i == 0)
					stack.append((child, next_prefix, child_is_last, child_sibling_counts))

		np.savez(str_file_path, **params)

	def load_model(self, str_file_path):
		state_dict = self.get_params()
		params = np.load(str_file_path)
		total_params = 0

		stack = []
		root_sibling_counts = {}
		for i, elem in enumerate(reversed(state_dict)):
			is_last = (i == 0) 
			stack.append((elem, "", is_last, root_sibling_counts))

		while len(stack) > 0:
			elem, prefix, is_last, sibling_counts = stack.pop()

			name = elem["layer_name"]
			sibling_counts[name] = sibling_counts.get(name, 0) + 1
			full_name = name + "_" + str(sibling_counts[name])

			if elem["layer_parameters"] is not None:
				p = params[prefix + full_name]
				theta, theta_grad = elem["layer_parameters"]
				theta[:] = p
				theta_grad[:] = 0
				total_params += p.size
				print(f"Loading {prefix + full_name}")

			if elem.get("children") is not None:
				next_prefix = prefix + full_name + "."
				child_sibling_counts = {}
				
				for i, child in enumerate(reversed(elem["children"])):
					child_is_last = (i == 0)
					stack.append((child, next_prefix, child_is_last, child_sibling_counts))

		print(f"Total parameters: {total_params}")