import unittest
import numpy as np

from transformer import *

TEST_BATCH_SIZE = 32
TEST_N_CLASSES = 5

class CrossEntropyWithSoftmaxTest(unittest.TestCase):
	def setUp(self):
		self.logits = np.random.rand(TEST_BATCH_SIZE, TEST_N_CLASSES)
		self.labels = np.eye(TEST_N_CLASSES)[np.random.choice(TEST_N_CLASSES, TEST_BATCH_SIZE)]
	
	def test_forward(self):
		loss_function = CrossEntropyWithSoftmax()
		loss = loss_function.forward(self.logits, self.labels)
		batch_loss = np.sum(loss)

		# Make sure loss is positive (untrained so it should be)
		self.assertGreaterEqual(batch_loss, 0)
	
	def test_backwards(self):
		epsilon = 1e-5

		loss_function = CrossEntropyWithSoftmax()
		loss_function.forward(self.logits, self.labels)

		# Analytical gradients
		analytical_grads = loss_function.backward(self.labels)

		# Numerical gradients
		numerical_grad = np.zeros_like(analytical_grads)

		for i in range(TEST_BATCH_SIZE):
			for j in range(TEST_N_CLASSES):
				true_value = self.logits[i, j]

				self.logits[i, j] = true_value + epsilon
				grad_plus = loss_function.forward(self.logits, self.labels)[i]

				self.logits[i, j] = true_value - epsilon
				grad_minus = loss_function.forward(self.logits, self.labels)[i]

				tmp_grad = (grad_plus - grad_minus) / (2*epsilon)

				numerical_grad[i,j] = tmp_grad.item()

				self.logits[i, j] = true_value

		self.assertTrue(np.isclose(analytical_grads, numerical_grad).all())

if __name__ == "__main__":
	unittest.main()
	