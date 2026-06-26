import tiktoken
import numpy as np
from transformer import *

# Hyperparameters
VOCAB_SIZE = 50257 # GPT-2 tokenizer vocab size
EMBEDDING_DIM = 64
N_HEADS = 4
N_BLOCKS = 2
SEQUENCE_LENGTH = 16

LEARNING_RATE = 0.1
BATCH_SIZE = 1
EPOCHS = 3000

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

def get_batches(batch_size, inputs, targets):
	batches = []
	m = inputs.shape[0]
	
	i = 0
	while i < m:
		start = i
		end = i + batch_size
		
		if end >= m:
			batches.append((inputs[start:], targets[start:]))
		else:
			batches.append((inputs[start:end], targets[start:end]))
		
		i += batch_size
	
	return batches

def split_tokens_to_sequences(tokens, seq_len):
	input_sequences = []
	target_sequences = []

	for i in range(0, len(tokens)-1, seq_len):
		input_sequences.append(tokens[i:i+seq_len])
		target_sequences.append(tokens[i+1:i+seq_len+1])
	
	return np.array(input_sequences[:-1]), np.array(target_sequences[:-1])

def greedy_inference(start_string, model, tokenizer, max_tokens=50):
	assert isinstance(start_string, str) == True

	tokens = tokenizer.encode(start_string)

	while len(tokens) < max_tokens:
		inference_mask = np.triu(np.ones((len(tokens), len(tokens))), k=1)
		inference_mask = np.where(inference_mask == 1, -np.inf, inference_mask)
		
		logits = model.forward(
			input_tokens_decoder=np.array([tokens]), 
			mask_attention=inference_mask
		)

		last_token = logits[0,-1,:]
		tokens.append(int(np.argmax(last_token)))
	
	return tokenizer.decode(tokens)

if __name__ == "__main__":
	f = open("data/TinyShakespeare.txt")
	text = f.read()
	tokenizer = tiktoken.encoding_for_model("gpt2")

	tokens = np.array(tokenizer.encode(text))
	
	input_sequences, target_sequences = split_tokens_to_sequences(tokens, SEQUENCE_LENGTH)
	training_batches = get_batches(BATCH_SIZE, input_sequences, target_sequences)[:1]

	model = GPT(VOCAB_SIZE, blocks=N_BLOCKS, dim_model=EMBEDDING_DIM, n_heads=N_HEADS, ln_position="pre")
	loss_model = CrossEntropyWithSoftmax()

	att_mask = np.triu(np.ones((SEQUENCE_LENGTH, SEQUENCE_LENGTH)), k=1)
	att_mask = np.where(att_mask == 1, -np.inf, att_mask)

	for epoch in range(EPOCHS):
		for batch_idx, (input_tokens, targs) in enumerate(training_batches):
			y_targets = np.eye(VOCAB_SIZE)[targs]

			# Forward pass
			logits = model.forward(
				input_tokens_decoder=input_tokens,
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
			
			start_string_test = "Citizen"
			output = greedy_inference(start_string_test, model, tokenizer=tokenizer, max_tokens=20)
			print(f"Input: {start_string_test}, Output: {output}")
