import numpy as np
from transformer import *
from data.date_data import *

# Hyperparameters
VOCAB_SIZE = 131
EMBEDDING_DIM = 64
N_HEADS = 4
N_BLOCKS = 2
LEARNING_RATE = 0.001
BATCH_SIZE = 64
EPOCHS = 30

TRAINING_SIZE = 20000
TEST_SIZE = 200
TOTAL_DATASET = TRAINING_SIZE + TEST_SIZE

def update_parameters(l, lr):
	assert isinstance(l, list)
	stack = l

	while len(stack) > 0:
		elem = stack.pop()

		if elem["layer_parameters"]:
			for params_tuple in elem["layer_parameters"]:
				params, params_grad = params_tuple
				params += - lr * params_grad
				
		if elem.get("children") is not None:
			stack.extend(elem["children"])

def get_batches(batch_size, x_encoder, x_decoder, targets):
	batches = []
	m = x_decoder.shape[0]
	
	i = 0
	while i < m:
		start = i
		end = i + batch_size
		
		if end >= m:
			batches.append((x_encoder[start:], x_decoder[start:], targets[start:]))
		else:
			batches.append((x_encoder[start:end], x_decoder[start:end], targets[start:end]))
		
		i += batch_size
	
	return batches

def greedy_inference(input_date_string, model, max_tokens=50):
	assert isinstance(input_date_string, str) == True

	tokens = [128]
	encoder_input = np.array([date_to_tokens(input_date_string, start_end_tokens=False)])

	while tokens[-1] != 129 and len(tokens) < max_tokens:
		inference_mask = np.triu(np.ones((len(tokens), len(tokens))), k=1)
		inference_mask = np.where(inference_mask == 1, -np.inf, inference_mask)
		
		logits = model.forward(
			input_tokens_encoder=encoder_input, 
			input_tokens_decoder=np.array([tokens]), 
			mask_attention=inference_mask
		)

		last_token = logits[0,-1,:]
		# print(last_token)
		# print(np.argmax(last_token))
		# print(int(np.argmax(last_token)))
		tokens.append(int(np.argmax(last_token)))
	
	return tokens_to_string(tokens, special_tokens=False)
	print(tokens)
	print(tokens_to_string(tokens))

if __name__ == "__main__":
	inputs_encoder, inputs_decoder, loss_targets = generate_random_date_dataset(dt.datetime(year=1500, month=1, day=1), dt.datetime(year=2026, month=6, day=25), TOTAL_DATASET)

	train_inputs_encoder, train_inputs_decoder, train_loss_targets = inputs_encoder[:-TEST_SIZE,:], inputs_decoder[:-TEST_SIZE,:], loss_targets[:-TEST_SIZE,:]
	test_inputs_encoder, test_inputs_decoder, test_loss_targets = inputs_encoder[-TEST_SIZE:,:], inputs_decoder[-TEST_SIZE:,:], loss_targets[-TEST_SIZE:,:]

	test_input_phrase = test_inputs_encoder[0,:]
	test_input_phrase_str = tokens_to_string(test_input_phrase, special_tokens=False)

	test_target_phrase = test_inputs_decoder[0,:]
	test_target_phrase = tokens_to_string(test_target_phrase, special_tokens=False)

	print(train_inputs_encoder.shape)
	print(train_inputs_decoder.shape)
	print(train_loss_targets.shape)

	print(test_inputs_encoder.shape)
	print(test_inputs_decoder.shape)
	print(test_loss_targets.shape)

	training_batches = get_batches(BATCH_SIZE, train_inputs_encoder, train_inputs_decoder, train_loss_targets)
	model = Transformer(VOCAB_SIZE, blocks=N_BLOCKS, dim_model=EMBEDDING_DIM, n_heads=N_HEADS, ln_position="pre")
	loss_model = CrossEntropyWithSoftmax()

	att_mask = np.triu(np.ones((train_inputs_decoder.shape[1], train_inputs_decoder.shape[1])), k=1)
	att_mask = np.where(att_mask == 1, -np.inf, att_mask)

	for epoch in range(EPOCHS):
		for batch_idx, (x_encoder, x_decoder, targs) in enumerate(training_batches):
			y_targets = np.eye(VOCAB_SIZE)[targs]

			# Forward pass
			logits = model.forward(
				input_tokens_encoder=x_encoder, 
				input_tokens_decoder=x_decoder, 
				mask_attention=att_mask)
			loss = loss_model.forward(logits, y_targets)
			
			# Backward pass
			grad = loss_model.backward(y_targets)
			model.backward(grad)
			model_parameters = model.get_params()
			update_parameters(model_parameters, LEARNING_RATE)

			print()
			print(f"Epoch: {epoch+1:03d}/{EPOCHS:03d}"
					f" | Batch {batch_idx:03d}/{len(training_batches):03d}"
					f" | Train Loss: {loss:.2f}")
				
			output = greedy_inference(test_input_phrase_str, model, max_tokens=100)
			print(f"Input: {test_input_phrase_str}, Target: {test_target_phrase}, Output: {output}")
