import unittest
import numpy as np
np.random.seed(41)

from src.transformer import Transformer
from src.gpt import Z_LossWithSoftmax, CrossEntropyWithSoftmax
from test_gpt import print_params_from_state_dict, calculate_numerical_gradients

TEST_BATCH_SIZE = 7
TEST_N_CLASSES = 10
TEST_EMBEDDING_DIM = 4
TEST_HIDDEN_UNITS = 4
TEST_N_HEADS = 1
TEST_SEQUENCE_LENGTH = 8
TEST_VOCAB_SIZE = 10

class TransformerTest(unittest.TestCase):
	def setUp(self):
		self.embedding_dim = TEST_EMBEDDING_DIM
		self.sequence_length = TEST_SEQUENCE_LENGTH
		self.input_tokens_encoder = np.random.randint(0, high=TEST_VOCAB_SIZE, size=(TEST_BATCH_SIZE, self.sequence_length-5))
		self.input_tokens_decoder = np.random.randint(0, high=TEST_VOCAB_SIZE, size=(TEST_BATCH_SIZE, self.sequence_length))
		self.labels = np.random.choice(TEST_VOCAB_SIZE, (TEST_BATCH_SIZE, self.sequence_length))

		self.transformer = Transformer(TEST_VOCAB_SIZE, blocks=6, dim_model=self.embedding_dim, n_heads=TEST_N_HEADS)

		self.loss_function = Z_LossWithSoftmax()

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
		grad = self.loss_function.backward()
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

if __name__ == "__main__":
	unittest.main()
	