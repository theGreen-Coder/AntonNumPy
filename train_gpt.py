import random
import numpy as np
from datetime import datetime

from transformer import *
from optimizer import *

import wandb
from minbpe.minbpe import BasicTokenizer

# Hyperparameters
VOCAB_SIZE = 1000
EMBEDDING_DIM = 64
N_HEADS = 8
N_BLOCKS = 5
SEQUENCE_LENGTH = 16

LEARNING_RATE = 0.001
BETA1 = 0.9
BETA2 = 0.999
WEIGHT_DECAY = 0

BATCH_SIZE = 32
EPOCHS = 10
LOSS_FUNCTION = Z_LossWithSoftmax()

START_STRING = "Citizen: "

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
	now = datetime.now()
	run = wandb.init(
		entity="greencode-org-other",
		project="NumPy GPT Training",
		name=f"{LOSS_FUNCTION.get_name()}_lr_{LEARNING_RATE}_ep_{EPOCHS}_{now.strftime('%d-%m_%H:%M')}",
		config={
			"loss_function": LOSS_FUNCTION.get_name(),
			"learning_rate": LEARNING_RATE,
			"beta1": BETA1,
			"beta2": BETA2,
			"weight_decay": WEIGHT_DECAY,
			"epochs": EPOCHS,
			"batch_size": BATCH_SIZE,
			"embedding_dimension": EMBEDDING_DIM,
			"n_heads": N_HEADS,
			"n_blocks": N_BLOCKS,
			"sequence_length": SEQUENCE_LENGTH,
			"vocab_size": VOCAB_SIZE,
		},
	)

	with open("data/TinyShakespeare.txt", "r", encoding="utf-8") as f:
		text = f.read()
	tokenizer = BasicTokenizer()
	tokenizer.load("toy.model")

	print("Encoding tokens!")
	tokens = np.array(tokenizer.encode(text))
	print("Finished encoding tokens!")
	
	input_sequences, target_sequences = split_tokens_to_sequences(tokens, SEQUENCE_LENGTH)
	training_batches = get_batches(BATCH_SIZE, input_sequences, target_sequences)

	model = GPT(VOCAB_SIZE, blocks=N_BLOCKS, dim_model=EMBEDDING_DIM, n_heads=N_HEADS, ln_position="pre")
	optimizer = AdamW(model, beta1=BETA1, beta2=BETA2, weight_decay=WEIGHT_DECAY)
	loss_model = LOSS_FUNCTION

	att_mask = np.triu(np.ones((SEQUENCE_LENGTH, SEQUENCE_LENGTH)), k=1)
	att_mask = np.where(att_mask == 1, -np.inf, att_mask)

	for epoch in range(EPOCHS):
		for batch_idx, (input_tokens, y_targets) in enumerate(training_batches):
			# Zero out gradients
			optimizer.zero_out_gradients()

			# Forward pass
			logits = model.forward(
				input_tokens_decoder=input_tokens,
				mask_attention=att_mask)
			loss = loss_model.forward(logits, y_targets)
			
			# Backward pass
			grad = loss_model.backward()
			model.backward(grad)
			gradient_norm = optimizer.get_gradient_norm()
			optimizer.update_parameters(LEARNING_RATE)

			if batch_idx % 25 == 0:
				print()
				print(f"Epoch: {epoch+1:03d}/{EPOCHS:03d}"
					f" | Batch {batch_idx:03d}/{len(training_batches):03d}"
					f" | Norm {gradient_norm:.2f}"
					f" | Train Loss: {loss:.2f}")
				output = greedy_inference(START_STRING, model, tokenizer=tokenizer, max_tokens=30)
				print(f"Output: {output}")

			run.log({"loss": loss, "gradient_norm": gradient_norm})

		random.shuffle(training_batches)
