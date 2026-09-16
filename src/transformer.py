import numpy as np
from .gpt import Linear, MultiHeadAttention, LayerNorm, FeedForwardNetwork, EmbeddingLayer, PositionalEncodings, CrossEntropyWithSoftmax, Z_LossWithSoftmax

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