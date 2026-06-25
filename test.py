import unittest
import numpy as np

from transformer import *

np.random.seed(41)

TEST_BATCH_SIZE = 7
TEST_N_CLASSES = 10

TEST_EMBEDDING_DIM = 4
TEST_HIDDEN_UNITS = 4
TEST_N_HEADS = 1
TEST_SEQUENCE_LENGTH = 8
TEST_VOCAB_SIZE = 10

def calculate_numerical_gradients(grads, input, to_change, labels, fn_forward, epsilon=1e-5):
	# Numerical gradients
	n_grad = np.zeros_like(grads)

	for idx, true_value in np.ndenumerate(to_change):
		to_change[idx] = true_value + epsilon
		grad_plus = fn_forward(input, labels)

		to_change[idx] = true_value - epsilon
		grad_minus = fn_forward(input, labels)

		tmp_grad = (grad_plus - grad_minus) / (2*epsilon)

		n_grad[idx] = tmp_grad.item()

		to_change[idx] = true_value
	
	return n_grad

class CrossEntropyWithSoftmaxTest(unittest.TestCase):
	def setUp(self):
		self.logits = np.random.rand(TEST_BATCH_SIZE, TEST_N_CLASSES)
		self.labels = np.eye(TEST_N_CLASSES)[np.random.choice(TEST_N_CLASSES, TEST_BATCH_SIZE)]
	
	def test_forward(self):
		loss_function = CrossEntropyWithSoftmax()
		loss = loss_function.forward(self.logits, self.labels)
		batch_loss = np.sum(loss)

		self.assertGreaterEqual(batch_loss, 0)
	
	def test_backward(self):
		loss_function = CrossEntropyWithSoftmax()
		loss_function.forward(self.logits, self.labels)

		# Analytical gradients
		grads = loss_function.backward(self.labels)

		n_grad = calculate_numerical_gradients(grads, self.logits, self.logits, self.labels, loss_function.forward)
		
		np.testing.assert_allclose(grads, n_grad, rtol=1e-5, atol=1e-5)
		self.assertEqual(grads.shape, (TEST_BATCH_SIZE, TEST_N_CLASSES))

class LinearTest(unittest.TestCase):
	def setUp(self):
		self.input_units = TEST_EMBEDDING_DIM
		self.inputs = np.random.rand(TEST_BATCH_SIZE, self.input_units)
		self.labels = np.eye(TEST_N_CLASSES)[np.random.choice(TEST_N_CLASSES, TEST_BATCH_SIZE)]

		self.linear_function = Linear(self.input_units, TEST_N_CLASSES)
		self.loss_function = CrossEntropyWithSoftmax()
	
	def forward(self, inputs, labels):
		out = self.linear_function.forward(inputs)
		loss = self.loss_function.forward(out, labels)
		return np.sum(loss)
	
	def test_forward(self):
		self.assertGreaterEqual(self.forward(self.inputs, self.labels), 0)
	
	def test_backwards(self):
		# Analytical gradients
		self.forward(self.inputs, self.labels)
		grads = self.loss_function.backward(self.labels)
		grad_out = self.linear_function.backward(grads)
		grad_weights = self.linear_function.grad_weights
		grad_bias = self.linear_function.grad_bias

		# Testing output gradients numerically
		n_grad_out = calculate_numerical_gradients(grad_out, self.inputs, self.inputs, self.labels, self.forward)
		np.testing.assert_allclose(grad_out, n_grad_out, rtol=1e-5, atol=1e-5)

		# Testing weights gradients numerically
		n_grad_weights = calculate_numerical_gradients(grad_weights, self.inputs, self.linear_function.weights, self.labels, self.forward)
		np.testing.assert_allclose(grad_weights, n_grad_weights, rtol=1e-5, atol=1e-5)

		# Testing biases gradients numerically
		n_grad_bias = calculate_numerical_gradients(grad_bias, self.inputs, self.linear_function.bias, self.labels, self.forward)
		np.testing.assert_allclose(grad_bias, n_grad_bias, rtol=1e-5, atol=1e-5)

class FeedForwardNetworkTest(unittest.TestCase):
	def setUp(self):
		self.input_units = TEST_EMBEDDING_DIM
		self.hidden_units = TEST_HIDDEN_UNITS
		self.inputs = np.random.rand(TEST_BATCH_SIZE, self.input_units)
		self.labels = np.eye(TEST_N_CLASSES)[np.random.choice(TEST_N_CLASSES, TEST_BATCH_SIZE)]

		self.ffn = FeedForwardNetwork(self.input_units, self.hidden_units, TEST_N_CLASSES)
		self.loss_function = CrossEntropyWithSoftmax()
	
	def forward(self, inputs, labels):
		out = self.ffn.forward(inputs)
		loss = self.loss_function.forward(out, labels)
		return np.sum(loss)
	
	def test_forward(self):
		self.assertGreaterEqual(self.forward(self.inputs, self.labels), 0)
	
	def test_backwards(self):
		# Analytical gradients
		self.forward(self.inputs, self.labels)
		grads = self.loss_function.backward(self.labels)
		grad_out = self.ffn.backward(grads)
		grad_weights_W1 = self.ffn.linear1.grad_weights
		grad_bias_B1 = self.ffn.linear1.grad_bias

		# Testing output gradients numerically
		n_grad_out = calculate_numerical_gradients(grad_out, self.inputs, self.inputs, self.labels, self.forward)
		np.testing.assert_allclose(grad_out, n_grad_out, rtol=1e-5, atol=1e-5)

		# Testing weights gradients numerically
		n_grad_weights_w1 = calculate_numerical_gradients(grads=grad_weights_W1,
													   input=self.inputs, 
													   to_change=self.ffn.linear1.weights,
													   labels=self.labels, 
													   fn_forward=self.forward)
		np.testing.assert_allclose(grad_weights_W1, n_grad_weights_w1, rtol=1e-5, atol=1e-5)

		# Testing bias gradients numerically
		n_grad_bias_w1 = calculate_numerical_gradients(grads=grad_bias_B1,
													   input=self.inputs, 
													   to_change=self.ffn.linear1.bias,
													   labels=self.labels, 
													   fn_forward=self.forward)
		np.testing.assert_allclose(grad_bias_B1, n_grad_bias_w1, rtol=1e-5, atol=1e-5)

class LayerNormTest(unittest.TestCase):
	def setUp(self):
		self.input_units = TEST_EMBEDDING_DIM
		self.hidden_units = TEST_HIDDEN_UNITS
		self.inputs = np.random.rand(TEST_BATCH_SIZE, self.input_units)
		self.labels = np.eye(TEST_N_CLASSES)[np.random.choice(TEST_N_CLASSES, TEST_BATCH_SIZE)]

		self.layer_norm = LayerNorm(input_dim=self.input_units)
		self.ffn = FeedForwardNetwork(self.input_units, self.hidden_units, TEST_N_CLASSES)
		self.loss_function = CrossEntropyWithSoftmax()
	
	def forward(self, inputs, labels):
		out = self.layer_norm.forward(inputs)
		out = self.ffn.forward(out)
		loss = self.loss_function.forward(out, labels)
		return np.sum(loss)
	
	def test_forward(self):
		self.assertGreaterEqual(self.forward(self.inputs, self.labels), 0)
	
	def test_backwards(self):
		# Analytical gradients
		self.forward(self.inputs, self.labels)
		prev_grads = self.loss_function.backward(self.labels)
		prev_grads = self.ffn.backward(prev_grads)
		grad_X = self.layer_norm.backward(prev_grads)
		grad_gain = self.layer_norm.grad_gain
		grad_bias = self.layer_norm.grad_bias

		# Testing output gradients numerically
		n_grad_X = calculate_numerical_gradients(grads=grad_X,
													   input=self.inputs, 
													   to_change=self.inputs,
													   labels=self.labels, 
													   fn_forward=self.forward)

		np.testing.assert_allclose(grad_X, n_grad_X, rtol=1e-5, atol=1e-5)

		# Testing weights gradients numerically
		n_grad_gain = calculate_numerical_gradients(grads=grad_gain,
													   input=self.inputs, 
													   to_change=self.layer_norm.gain,
													   labels=self.labels, 
													   fn_forward=self.forward)

		np.testing.assert_allclose(grad_gain, n_grad_gain, rtol=1e-5, atol=1e-5)

		# Testing bias gradients numerically
		n_grad_bias = calculate_numerical_gradients(grads=grad_bias,
													   input=self.inputs, 
													   to_change=self.layer_norm.bias,
													   labels=self.labels, 
													   fn_forward=self.forward)
		np.testing.assert_allclose(grad_bias, n_grad_bias, rtol=1e-5, atol=1e-5)

class AddAndNormTest(unittest.TestCase):
	def setUp(self):
		self.input_units = TEST_EMBEDDING_DIM
		self.hidden_units = TEST_HIDDEN_UNITS
		self.inputs = np.random.rand(TEST_BATCH_SIZE, self.input_units)
		self.labels = np.eye(TEST_N_CLASSES)[np.random.choice(TEST_N_CLASSES, TEST_BATCH_SIZE)]

		self.ffn1 = FeedForwardNetwork(self.input_units, self.hidden_units, self.input_units)
		self.layer_norm = LayerNorm(input_dim=self.input_units)
		self.linear1 = Linear(self.input_units, TEST_N_CLASSES)
		self.loss_function = CrossEntropyWithSoftmax()
	
	def forward(self, inputs, labels):
		out = inputs + self.ffn1.forward(inputs)
		out = self.layer_norm.forward(out)
		out = self.linear1.forward(out)
		loss = self.loss_function.forward(out, labels)
		return np.sum(loss)
	
	def test_forward(self):
		self.assertGreaterEqual(self.forward(self.inputs, self.labels), 0)
	
	def test_backwards(self):
		# Analytical gradients
		self.forward(self.inputs, self.labels)
		prev_grads = self.loss_function.backward(self.labels)
		prev_grads = self.linear1.backward(prev_grads)
		prev_grads = self.layer_norm.backward(prev_grads)
		grad_X = prev_grads + self.ffn1.backward(prev_grads)

		# Testing output gradients numerically
		n_grad_X = calculate_numerical_gradients(grads=grad_X,
													   input=self.inputs, 
													   to_change=self.inputs,
													   labels=self.labels, 
													   fn_forward=self.forward)

		np.testing.assert_allclose(grad_X, n_grad_X, rtol=1e-5, atol=1e-5)

class SoftmaxTest(unittest.TestCase):
	# Dumb test I know, but it's just to check it works
	def setUp(self):
		self.input_units = TEST_EMBEDDING_DIM
		self.inputs = np.random.rand(TEST_BATCH_SIZE, self.input_units)
		self.labels = np.eye(TEST_N_CLASSES)[np.random.choice(TEST_N_CLASSES, TEST_BATCH_SIZE)]

		self.softmax = Softmax()
		self.linear_function = Linear(self.input_units, TEST_N_CLASSES)
		self.loss_function = CrossEntropyWithSoftmax()
	
	def forward(self, inputs, labels):
		out = self.softmax.forward(inputs)
		out = self.linear_function.forward(out)
		loss = self.loss_function.forward(out, labels)
		return np.sum(loss)
	
	def test_backwards(self):
		# Analytical gradients
		self.forward(self.inputs, self.labels)
		grads = self.loss_function.backward(self.labels)
		grad_out = self.linear_function.backward(grads)
		grad_softmax = self.softmax.backward(grad_out)

		# Testing output gradients numerically
		n_grad_softmax = calculate_numerical_gradients(grad_softmax, self.inputs, self.inputs, self.labels, self.forward)
		np.testing.assert_allclose(grad_softmax, n_grad_softmax, rtol=1e-5, atol=1e-5)

class MultiHeadAttentionTest(unittest.TestCase):
	def setUp(self):
		self.embedding_dim = TEST_EMBEDDING_DIM
		self.sequence_length = TEST_SEQUENCE_LENGTH
		self.inputs = np.random.rand(TEST_BATCH_SIZE, self.sequence_length, self.embedding_dim)
		self.labels = np.eye(TEST_N_CLASSES)[np.random.choice(TEST_N_CLASSES, TEST_BATCH_SIZE * self.sequence_length)]

		self.multi_head_attention = MultiHeadAttention(dim_in=self.embedding_dim, dim_out=self.embedding_dim, n_heads=TEST_N_HEADS)
		self.final_linear = Linear(self.embedding_dim, TEST_N_CLASSES)
		self.loss_function = self.loss_function = CrossEntropyWithSoftmax()

		self.mask = np.triu(np.ones((self.sequence_length,self.sequence_length)), k=1)
		self.mask = np.where(self.mask == 1, -np.inf, self.mask)

	def forward_masked(self, inputs, labels):
		out = self.multi_head_attention.forward(inputs)
		out = self.final_linear.forward(out)
		out = np.reshape(out, (TEST_BATCH_SIZE * self.sequence_length, TEST_N_CLASSES))
		loss = self.loss_function.forward(out, labels)
		return np.sum(loss)

	def forward(self, inputs, labels):
		out = self.multi_head_attention.forward(inputs)
		out = self.final_linear.forward(out)
		out = np.reshape(out, (TEST_BATCH_SIZE * self.sequence_length, TEST_N_CLASSES))
		loss = self.loss_function.forward(out, labels)
		return np.sum(loss)
	
	def test_forward(self):
		self.assertGreaterEqual(self.forward(self.inputs, self.labels), 0)
	
	def test_forward_masked(self):
		self.assertGreaterEqual(self.forward_masked(self.inputs, self.labels), 0)
	
	def test_backwards(self):
		# Analytical gradients
		self.forward(self.inputs, self.labels)
		grads = self.loss_function.backward(self.labels)
		grads = np.reshape(grads, (TEST_BATCH_SIZE, self.sequence_length, TEST_N_CLASSES))
		grad_out_final_linear = self.final_linear.backward(grads)
		grad_weights_final_linear = self.final_linear.grad_weights
		grad_bias_final_linear = self.final_linear.grad_bias
		grad_in = self.multi_head_attention.backward(grad_out_final_linear)
		grad_query_linear = self.multi_head_attention.query_linear.grad_weights
		grad_key_linear = self.multi_head_attention.key_linear.grad_weights
		grad_value_linear = self.multi_head_attention.value_linear.grad_weights

		# Testing final linear weights gradients numerically
		n_grad_weights_final_linear = calculate_numerical_gradients(grad_weights_final_linear, self.inputs, self.final_linear.weights, self.labels, self.forward, epsilon=1e-5)		
		np.testing.assert_allclose(grad_weights_final_linear, n_grad_weights_final_linear, rtol=1e-5, atol=1e-5)

		# Testing final linear bias gradients numerically
		n_grad_bias_final_linear = calculate_numerical_gradients(grad_bias_final_linear, self.inputs, self.final_linear.bias, self.labels, self.forward, epsilon=1e-5)		
		np.testing.assert_allclose(grad_bias_final_linear, n_grad_bias_final_linear, rtol=1e-5, atol=1e-5)

		# Testing value weights gradients numerically
		n_grad_value_linear = calculate_numerical_gradients(grad_value_linear, self.inputs, self.multi_head_attention.value_linear.weights, self.labels, self.forward, epsilon=1e-5)		
		np.testing.assert_allclose(grad_value_linear, n_grad_value_linear, rtol=1e-5, atol=1e-5)

		# Testing key weights gradients numerically
		n_grad_key_linear = calculate_numerical_gradients(grad_key_linear, self.inputs, self.multi_head_attention.key_linear.weights, self.labels, self.forward, epsilon=1e-5)		
		np.testing.assert_allclose(grad_key_linear, n_grad_key_linear, rtol=1e-5, atol=1e-5)

		# Testing query weights gradients numerically
		n_grad_query_linear = calculate_numerical_gradients(grad_query_linear, self.inputs, self.multi_head_attention.query_linear.weights, self.labels, self.forward, epsilon=1e-5)		
		np.testing.assert_allclose(grad_query_linear, n_grad_query_linear, rtol=1e-5, atol=1e-5)

		# Testing input gradients numerically
		n_grad_in = calculate_numerical_gradients(grad_in, self.inputs, self.inputs, self.labels, self.forward, epsilon=1e-5)		
		np.testing.assert_allclose(grad_in, n_grad_in, rtol=1e-5, atol=1e-5)
	
	def test_backwards_masked(self):
		# Analytical gradients
		self.forward_masked(self.inputs, self.labels)
		grads = self.loss_function.backward(self.labels)
		grads = np.reshape(grads, (TEST_BATCH_SIZE, self.sequence_length, TEST_N_CLASSES))
		grad_out_final_linear = self.final_linear.backward(grads)
		grad_weights_final_linear = self.final_linear.grad_weights
		grad_bias_final_linear = self.final_linear.grad_bias
		grad_in = self.multi_head_attention.backward(grad_out_final_linear)
		grad_query_linear = self.multi_head_attention.query_linear.grad_weights
		grad_key_linear = self.multi_head_attention.key_linear.grad_weights
		grad_value_linear = self.multi_head_attention.value_linear.grad_weights

		# Testing final linear weights gradients numerically
		n_grad_weights_final_linear = calculate_numerical_gradients(grad_weights_final_linear, self.inputs, self.final_linear.weights, self.labels, self.forward_masked, epsilon=1e-5)		
		np.testing.assert_allclose(grad_weights_final_linear, n_grad_weights_final_linear, rtol=1e-5, atol=1e-5)

		# Testing final linear bias gradients numerically
		n_grad_bias_final_linear = calculate_numerical_gradients(grad_bias_final_linear, self.inputs, self.final_linear.bias, self.labels, self.forward_masked, epsilon=1e-5)		
		np.testing.assert_allclose(grad_bias_final_linear, n_grad_bias_final_linear, rtol=1e-5, atol=1e-5)

		# Testing value weights gradients numerically
		n_grad_value_linear = calculate_numerical_gradients(grad_value_linear, self.inputs, self.multi_head_attention.value_linear.weights, self.labels, self.forward_masked, epsilon=1e-5)		
		np.testing.assert_allclose(grad_value_linear, n_grad_value_linear, rtol=1e-5, atol=1e-5)

		# Testing key weights gradients numerically
		n_grad_key_linear = calculate_numerical_gradients(grad_key_linear, self.inputs, self.multi_head_attention.key_linear.weights, self.labels, self.forward_masked, epsilon=1e-5)		
		np.testing.assert_allclose(grad_key_linear, n_grad_key_linear, rtol=1e-5, atol=1e-5)

		# Testing query weights gradients numerically
		n_grad_query_linear = calculate_numerical_gradients(grad_query_linear, self.inputs, self.multi_head_attention.query_linear.weights, self.labels, self.forward_masked, epsilon=1e-5)		
		np.testing.assert_allclose(grad_query_linear, n_grad_query_linear, rtol=1e-5, atol=1e-5)

		# Testing input gradients numerically
		n_grad_in = calculate_numerical_gradients(grad_in, self.inputs, self.inputs, self.labels, self.forward_masked, epsilon=1e-5)		
		np.testing.assert_allclose(grad_in, n_grad_in, rtol=1e-5, atol=1e-5)

class EncoderBlockTest(unittest.TestCase):
	def setUp(self):
		self.embedding_dim = TEST_EMBEDDING_DIM
		self.sequence_length = TEST_SEQUENCE_LENGTH
		self.inputs = np.random.rand(TEST_BATCH_SIZE, self.sequence_length, self.embedding_dim)
		self.labels = np.eye(TEST_N_CLASSES)[np.random.choice(TEST_N_CLASSES, TEST_BATCH_SIZE * self.sequence_length)]

		self.encoder_block = EncoderBlock(self.embedding_dim, n_heads=TEST_N_HEADS)
		self.final_linear = Linear(self.embedding_dim, TEST_N_CLASSES)
		self.loss_function = CrossEntropyWithSoftmax()

	def forward(self, inputs, labels):
		out = self.encoder_block.forward(inputs)
		out = self.final_linear.forward(out)
		out = np.reshape(out, (TEST_BATCH_SIZE * self.sequence_length, TEST_N_CLASSES))
		loss = self.loss_function.forward(out, labels)
		return np.sum(loss)
	
	def test_forward(self):
		self.assertGreaterEqual(self.forward(self.inputs, self.labels), 0)

	def test_backwards(self):
		# Analytical gradients
		self.forward(self.inputs, self.labels)
		grads = self.loss_function.backward(self.labels)
		grads = np.reshape(grads, (TEST_BATCH_SIZE, self.sequence_length, TEST_N_CLASSES))
		grad_out_final_linear = self.final_linear.backward(grads)
		grad_in = self.encoder_block.backward(grad_out_final_linear)

		# Testing input gradients numerically
		n_grad_in = calculate_numerical_gradients(grad_in, self.inputs, self.inputs, self.labels, self.forward, epsilon=1e-6)
		np.testing.assert_allclose(grad_in, n_grad_in, rtol=1e-5, atol=1e-5)

class CrossAttentionTest(unittest.TestCase):
	def setUp(self):
		self.embedding_dim = TEST_EMBEDDING_DIM
		self.sequence_length = TEST_SEQUENCE_LENGTH
		self.inputs_encoder_block = np.random.rand(TEST_BATCH_SIZE, self.sequence_length-2, self.embedding_dim)
		self.inputs_cross_attention = np.random.rand(TEST_BATCH_SIZE, self.sequence_length, self.embedding_dim)
		self.labels = np.eye(TEST_N_CLASSES)[np.random.choice(TEST_N_CLASSES, TEST_BATCH_SIZE * self.sequence_length)]

		self.encoder_block = EncoderBlock(self.embedding_dim, n_heads=TEST_N_HEADS)
		self.cross_attention = CrossAttention(dim_in=self.embedding_dim, dim_out=self.embedding_dim, n_heads=TEST_N_HEADS)
		self.final_linear = Linear(self.embedding_dim, TEST_N_CLASSES)
		self.loss_function = self.loss_function = CrossEntropyWithSoftmax()
	
	def forward(self, input, labels):
		out_encoder_block = self.encoder_block.forward(self.inputs_encoder_block)

		out = self.cross_attention.forward(
			queries_inputs=self.inputs_cross_attention, 
			keys_inputs=out_encoder_block, 
			values_inputs=out_encoder_block
		)
		out = self.final_linear.forward(out)
		out = np.reshape(out, (TEST_BATCH_SIZE * self.sequence_length, TEST_N_CLASSES))
		loss = self.loss_function.forward(out, labels)
		return np.sum(loss)
	
	def test_forward(self):
		self.assertGreaterEqual(self.forward(None, self.labels), 0)
	
	def test_backwards(self):
		# Analytical gradients
		self.forward(None, self.labels)
		grads = self.loss_function.backward(self.labels)
		grads = np.reshape(grads, (TEST_BATCH_SIZE, self.sequence_length, TEST_N_CLASSES))
		grad_out_final_linear = self.final_linear.backward(grads)
		grad_weights_final_linear = self.final_linear.grad_weights
		grad_bias_final_linear = self.final_linear.grad_bias
		grad_decoder, grad_encoder = self.cross_attention.backward(grad_out_final_linear)
		grad_query_linear = self.cross_attention.query_linear.grad_weights
		grad_key_linear = self.cross_attention.key_linear.grad_weights
		grad_value_linear = self.cross_attention.value_linear.grad_weights
		grad_query_linear = self.cross_attention.query_linear.grad_weights
		grad_key_linear = self.cross_attention.key_linear.grad_weights
		grad_value_linear = self.cross_attention.value_linear.grad_weights
		grad_input_encoder = self.encoder_block.backward(grad_encoder)

		# Testing final linear weights gradients numerically
		n_grad_weights_final_linear = calculate_numerical_gradients(grad_weights_final_linear, None, self.final_linear.weights, self.labels, self.forward, epsilon=1e-5)		
		np.testing.assert_allclose(grad_weights_final_linear, n_grad_weights_final_linear, rtol=1e-4, atol=1e-4)

		# Testing final linear bias gradients numerically
		n_grad_bias_final_linear = calculate_numerical_gradients(grad_bias_final_linear, None, self.final_linear.bias, self.labels, self.forward, epsilon=1e-5)		
		np.testing.assert_allclose(grad_bias_final_linear, n_grad_bias_final_linear, rtol=1e-4, atol=1e-4)

		# Testing value weights gradients numerically
		n_grad_value_linear = calculate_numerical_gradients(grad_value_linear, None, self.cross_attention.value_linear.weights, self.labels, self.forward, epsilon=1e-5)		
		np.testing.assert_allclose(grad_value_linear, n_grad_value_linear, rtol=1e-4, atol=1e-4)

		# Testing key weights gradients numerically
		n_grad_key_linear = calculate_numerical_gradients(grad_key_linear, None, self.cross_attention.key_linear.weights, self.labels, self.forward, epsilon=1e-5)		
		np.testing.assert_allclose(grad_key_linear, n_grad_key_linear, rtol=1e-4, atol=1e-4)

		# Testing query weights gradients numerically
		n_grad_query_linear = calculate_numerical_gradients(grad_query_linear, None, self.cross_attention.query_linear.weights, self.labels, self.forward, epsilon=1e-5)		
		np.testing.assert_allclose(grad_query_linear, n_grad_query_linear, rtol=1e-4, atol=1e-4)

		# Testing decoder input gradients numerically
		n_grad_decoder = calculate_numerical_gradients(grad_decoder, None, self.inputs_cross_attention, self.labels, self.forward, epsilon=1e-5)		
		np.testing.assert_allclose(grad_decoder, n_grad_decoder, rtol=1e-4, atol=1e-4)

		# Testing input gradients numerically
		n_grad_input_encoder = calculate_numerical_gradients(grad_input_encoder, None, self.inputs_encoder_block, self.labels, self.forward, epsilon=1e-5)		
		np.testing.assert_allclose(grad_input_encoder, n_grad_input_encoder, rtol=1e-4, atol=1e-4)

class DecoderBlockTest(unittest.TestCase):
	def setUp(self):
		self.embedding_dim = TEST_EMBEDDING_DIM
		self.sequence_length = TEST_SEQUENCE_LENGTH
		self.inputs_encoder_block = np.random.rand(TEST_BATCH_SIZE, self.sequence_length-2, self.embedding_dim)
		self.inputs_decoder = np.random.rand(TEST_BATCH_SIZE, self.sequence_length, self.embedding_dim)
		self.labels = np.eye(TEST_N_CLASSES)[np.random.choice(TEST_N_CLASSES, TEST_BATCH_SIZE * self.sequence_length)]

		self.encoder_block = EncoderBlock(self.embedding_dim, n_heads=TEST_N_HEADS)
		self.decoder_block = DecoderBlock(self.embedding_dim, TEST_N_HEADS)
		self.final_linear = Linear(self.embedding_dim, TEST_N_CLASSES)
		self.loss_function = self.loss_function = CrossEntropyWithSoftmax()

		self.mask = np.triu(np.ones((self.sequence_length, self.sequence_length)), k=1)
		self.mask = np.where(self.mask == 1, -np.inf, self.mask)
	
	def forward(self, input, labels):
		out_encoder_block = self.encoder_block.forward(self.inputs_encoder_block)
		
		out = self.decoder_block.forward(self.inputs_decoder, out_encoder_block, out_encoder_block, mask_attention=self.mask)
		
		out = self.final_linear.forward(out)
		out = np.reshape(out, (TEST_BATCH_SIZE * self.sequence_length, TEST_N_CLASSES))
		loss = self.loss_function.forward(out, labels)
		return np.sum(loss)
	
	def test_forward(self):
		self.assertGreaterEqual(self.forward(None, self.labels), 0)
	
	def test_backwards(self):
		# Analytical gradients
		self.forward(None, self.labels)
		grads = self.loss_function.backward(self.labels)
		grads = np.reshape(grads, (TEST_BATCH_SIZE, self.sequence_length, TEST_N_CLASSES))
		grad_out_final_linear = self.final_linear.backward(grads)
		grad_decoder, grad_encoder = self.decoder_block.backward(grad_out_final_linear)
		grad_input_encoder = self.encoder_block.backward(grad_encoder)

		# Testing decoder input gradients numerically
		n_grad_decoder = calculate_numerical_gradients(grad_decoder, None, self.inputs_decoder, self.labels, self.forward, epsilon=1e-5)		
		np.testing.assert_allclose(grad_decoder, n_grad_decoder, rtol=1e-5, atol=1e-5)

		# Testing input gradients numerically
		n_grad_input_encoder = calculate_numerical_gradients(grad_input_encoder, None, self.inputs_encoder_block, self.labels, self.forward, epsilon=1e-5)		
		np.testing.assert_allclose(grad_input_encoder, n_grad_input_encoder, rtol=1e-5, atol=1e-5)

class EmbeddingLayerTest(unittest.TestCase):
	def setUp(self):
		self.embedding_dim = TEST_EMBEDDING_DIM
		self.sequence_length = TEST_SEQUENCE_LENGTH
		self.input_tokens = np.random.randint(0, high=TEST_VOCAB_SIZE, size=(TEST_BATCH_SIZE, self.sequence_length))
		self.labels = np.eye(TEST_N_CLASSES)[np.random.choice(TEST_N_CLASSES, TEST_BATCH_SIZE * self.sequence_length)]

		self.embedding_layer = EmbeddingLayer(TEST_VOCAB_SIZE, TEST_EMBEDDING_DIM)
		self.positional_encoding = PositionalEncodings(self.embedding_dim)
		self.encoder_block = EncoderBlock(self.embedding_dim, n_heads=TEST_N_HEADS)
		self.final_linear = Linear(self.embedding_dim, TEST_N_CLASSES)
		self.loss_function = CrossEntropyWithSoftmax()

	def forward(self, input_tokens, labels):
		out = self.embedding_layer.forward(input_tokens)
		out = self.positional_encoding.forward(out)
		out = self.encoder_block.forward(out)
		out = self.final_linear.forward(out)
		out = np.reshape(out, (TEST_BATCH_SIZE * self.sequence_length, TEST_N_CLASSES))
		loss = self.loss_function.forward(out, labels)
		return np.sum(loss)
	
	def test_forward(self):
		self.assertGreaterEqual(self.forward(self.input_tokens, self.labels), 0)

	def test_backwards(self):
		# Analytical gradients
		self.forward(self.input_tokens, self.labels)
		grads = self.loss_function.backward(self.labels)
		grads = np.reshape(grads, (TEST_BATCH_SIZE, self.sequence_length, TEST_N_CLASSES))
		grad_out_final_linear = self.final_linear.backward(grads)
		grad_input_encoder = self.encoder_block.backward(grad_out_final_linear)
		grad_positional_encoding = self.positional_encoding.backward(grad_input_encoder)
		grads_embeddings = self.embedding_layer.backward(grad_positional_encoding)

		# Testing input gradients numerically
		n_grads_embeddings = calculate_numerical_gradients(grads_embeddings, self.input_tokens, self.embedding_layer.embeddings, self.labels, self.forward, epsilon=1e-7)		
		np.testing.assert_allclose(grads_embeddings, n_grads_embeddings, rtol=1e-5, atol=1e-5)

class TransformerTest(unittest.TestCase):
	def setUp(self):
		self.embedding_dim = TEST_EMBEDDING_DIM
		self.sequence_length = TEST_SEQUENCE_LENGTH
		self.input_tokens_encoder = np.random.randint(0, high=TEST_VOCAB_SIZE, size=(TEST_BATCH_SIZE, self.sequence_length-5))
		self.input_tokens_decoder = np.random.randint(0, high=TEST_VOCAB_SIZE, size=(TEST_BATCH_SIZE, self.sequence_length))
		self.labels = np.eye(TEST_VOCAB_SIZE)[np.random.choice(TEST_VOCAB_SIZE, (TEST_BATCH_SIZE, self.sequence_length))]

		self.transformer = Transformer(TEST_VOCAB_SIZE, blocks=6, dim_model=self.embedding_dim, n_heads=TEST_N_HEADS)

		self.mask = np.triu(np.ones((self.sequence_length, self.sequence_length)), k=1)
		self.mask = np.where(self.mask == 1, -np.inf, self.mask)
	
	def forward(self, input, labels):
		return self.transformer.forward(
			input_tokens_encoder=self.input_tokens_encoder, 
			input_tokens_decoder=self.input_tokens_decoder, 
			labels=self.labels, 
			mask_attention=self.mask)

	def test_forward(self):
		self.assertGreaterEqual(self.forward(None, None), 0)
	
	def test_backwards(self):
		# Analytical gradients
		self.forward(None, None)
		grad_decoder, grad_encoder = self.transformer.backward(self.labels)

		# Testing input gradients numerically for the decoder
		n_grad_decoder = calculate_numerical_gradients(grad_decoder, None, self.transformer.embedding_decoder.embeddings, self.labels, self.forward, epsilon=1e-7)		
		np.testing.assert_allclose(grad_decoder, n_grad_decoder, rtol=1e-5, atol=1e-5)

		# Testing input gradients numerically for the encoder
		n_grad_encoder = calculate_numerical_gradients(grad_encoder, None, self.transformer.embedding_encoder.embeddings, self.labels, self.forward, epsilon=1e-7)		
		np.testing.assert_allclose(grad_encoder, n_grad_encoder, rtol=1e-5, atol=1e-5)

		# Print Transfomer parameters
		print()
		print("Printing Transformer Parameters!")
		test_print = self.transformer.get_params()
		print_params_from_state_dict(test_print)

class GPTTest(unittest.TestCase):
	def setUp(self):
		self.embedding_dim = TEST_EMBEDDING_DIM
		self.sequence_length = TEST_SEQUENCE_LENGTH
		self.input_tokens = np.random.randint(0, high=TEST_VOCAB_SIZE, size=(TEST_BATCH_SIZE, self.sequence_length))
		self.labels = np.eye(TEST_VOCAB_SIZE)[np.random.choice(TEST_VOCAB_SIZE, (TEST_BATCH_SIZE, self.sequence_length))]

		self.gpt = GPT(TEST_VOCAB_SIZE, 6, self.embedding_dim, TEST_N_HEADS)

		self.mask = np.triu(np.ones((self.sequence_length, self.sequence_length)), k=1)
		self.mask = np.where(self.mask == 1, -np.inf, self.mask)
	
	def forward(self, input, labels):
		return self.gpt.forward(self.input_tokens, self.labels, mask_attention=self.mask)

	def test_forward(self):
		self.assertGreaterEqual(self.forward(None, None), 0)
	
	def test_backwards(self):
		# Analytical gradients
		self.forward(None, None)
		grad_decoder = self.gpt.backward(self.labels)

		# Testing input gradients numerically for the decoder
		n_grad_decoder = calculate_numerical_gradients(grad_decoder, None, self.gpt.embedding_decoder.embeddings, self.labels, self.forward, epsilon=1e-7)		
		np.testing.assert_allclose(grad_decoder, n_grad_decoder, rtol=1e-5, atol=1e-5)

		# Print GPT parameters
		print()
		print("Printing GPT Parameters!")
		test_print = self.gpt.get_params()
		print_params_from_state_dict(test_print)

def print_params_from_state_dict(l):
	# Can't lie I used a bit of AI to fully write this part I couldn't be asked
	# but it's ✨✨beautiful✨✨
	assert isinstance(l, list)
	stack = []
	root_sibling_counts = {}
	
	for i, elem in enumerate(reversed(l)):
		is_last = (i == 0) 
		stack.append((elem, "", is_last, root_sibling_counts))

	while len(stack) > 0:
		elem, prefix, is_last, sibling_counts = stack.pop()

		name = elem["layer_name"]
		sibling_counts[name] = sibling_counts.get(name, 0) + 1
		full_name = name + "_" + str(sibling_counts[name])

		pointer = "└── " if is_last else "├── "
		print(prefix + pointer + full_name)

		if elem.get("children") is not None:
			next_prefix = prefix + ("    " if is_last else "│   ")
			child_sibling_counts = {}
			
			for i, child in enumerate(reversed(elem["children"])):
				child_is_last = (i == 0)
				stack.append((child, next_prefix, child_is_last, child_sibling_counts))

if __name__ == "__main__":
	unittest.main()
	