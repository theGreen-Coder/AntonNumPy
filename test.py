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

class TransformerTest(unittest.TestCase):
	def setUp(self):
		self.embedding_dim = TEST_EMBEDDING_DIM
		self.sequence_length = TEST_SEQUENCE_LENGTH
		self.input_tokens_encoder = np.random.randint(0, high=TEST_VOCAB_SIZE, size=(TEST_BATCH_SIZE, self.sequence_length-5))
		self.input_tokens_decoder = np.random.randint(0, high=TEST_VOCAB_SIZE, size=(TEST_BATCH_SIZE, self.sequence_length))
		self.labels = np.eye(TEST_VOCAB_SIZE)[np.random.choice(TEST_VOCAB_SIZE, (TEST_BATCH_SIZE, self.sequence_length))]

		self.transformer = Transformer(TEST_VOCAB_SIZE, blocks=6, dim_model=self.embedding_dim, n_heads=TEST_N_HEADS)

		self.loss_function = CrossEntropyWithSoftmax()

		self.mask = np.triu(np.ones((self.sequence_length, self.sequence_length)), k=1)
		self.mask = np.where(self.mask == 1, -np.inf, self.mask)
	
	def forward(self, input, labels):
		logits = self.transformer.forward(
			input_tokens_encoder=self.input_tokens_encoder, 
			input_tokens_decoder=self.input_tokens_decoder, 
			mask_attention=self.mask)
		
		return self.loss_function.forward(logits, self.labels)

	def test_forward(self):
		self.assertGreaterEqual(self.forward(None, None), 0)
	
	def test_backwards(self):
		# Analytical gradients
		self.forward(None, None)
		grad = self.loss_function.backward(self.labels)
		grad_decoder, grad_encoder = self.transformer.backward(grad)

		# Testing input gradients numerically for the decoder
		n_grad_decoder = calculate_numerical_gradients(grad_decoder, None, self.transformer.embedding_decoder.embeddings, self.labels, self.forward, epsilon=1e-7)		
		np.testing.assert_allclose(grad_decoder, n_grad_decoder, rtol=1e-7, atol=1e-6)

		# Testing input gradients numerically for the encoder
		n_grad_encoder = calculate_numerical_gradients(grad_encoder, None, self.transformer.embedding_encoder.embeddings, self.labels, self.forward, epsilon=1e-7)		
		np.testing.assert_allclose(grad_encoder, n_grad_encoder, rtol=1e-7, atol=1e-6)

		def testing_function(params, params_grad):
			n_params_grad = calculate_numerical_gradients(params_grad, None, params, self.labels, self.forward, epsilon=1e-7)
			np.testing.assert_allclose(params_grad, n_params_grad, rtol=1e-7, atol=1e-6)

		# Print Transfomer parameters
		print()
		print("Printing Transformer Parameters!")
		test_print = self.transformer.get_params()
		print_params_from_state_dict(test_print, test_fn=testing_function)

class GPTTest(unittest.TestCase):
	def setUp(self):
		self.embedding_dim = TEST_EMBEDDING_DIM
		self.sequence_length = TEST_SEQUENCE_LENGTH
		self.input_tokens = np.random.randint(0, high=TEST_VOCAB_SIZE, size=(TEST_BATCH_SIZE, self.sequence_length))
		self.labels = np.eye(TEST_VOCAB_SIZE)[np.random.choice(TEST_VOCAB_SIZE, (TEST_BATCH_SIZE, self.sequence_length))]

		self.gpt = GPT(TEST_VOCAB_SIZE, 6, self.embedding_dim, TEST_N_HEADS)

		self.loss_function = CrossEntropyWithSoftmax()

		self.mask = np.triu(np.ones((self.sequence_length, self.sequence_length)), k=1)
		self.mask = np.where(self.mask == 1, -np.inf, self.mask)
	
	def forward(self, input, labels):
		logits = self.gpt.forward(self.input_tokens, mask_attention=self.mask)
		return self.loss_function.forward(logits, self.labels)

	def test_forward(self):
		self.assertGreaterEqual(self.forward(None, None), 0)
	
	def test_backwards(self):
		# Analytical gradients
		self.forward(None, None)
		grad = self.loss_function.backward(self.labels)
		grad_decoder = self.gpt.backward(grad)

		def testing_function(params, params_grad):
			n_params_grad = calculate_numerical_gradients(params_grad, None, params, self.labels, self.forward, epsilon=1e-7)
			np.testing.assert_allclose(params_grad, n_params_grad, rtol=1e-7, atol=1e-6)

		print()
		testing_function(self.gpt.embedding_decoder.embeddings, grad_decoder)

		# Print GPT parameters
		print()
		print("Printing GPT Parameters!")
		test_print = self.gpt.get_params()
		print_params_from_state_dict(test_print, test_fn=testing_function)

def print_params_from_state_dict(l, test_fn = None):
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

		test_result = ""
		if test_fn is not None and elem["layer_parameters"]:
			for params_tuple in elem["layer_parameters"]:
				params, params_grad = params_tuple
				try:
					test_fn(params, params_grad)
					test_result = " ✅"
				except AssertionError:
					test_result = " ❌"

		print(prefix + pointer + full_name + test_result)

		if elem.get("children") is not None:
			next_prefix = prefix + ("    " if is_last else "│   ")
			child_sibling_counts = {}
			
			for i, child in enumerate(reversed(elem["children"])):
				child_is_last = (i == 0)
				stack.append((child, next_prefix, child_is_last, child_sibling_counts))

if __name__ == "__main__":
	unittest.main()
	