import wandb
import joblib
import random
import numpy as np
from tqdm import tqdm

from src.gpt import *
from src.optimizer import *
from src.tokenizer import Tokenizer

# Hyperparameters model
VOCAB_SIZE = 10_000
EMBEDDING_DIM = 200
N_HEADS = 5
N_BLOCKS = 5
SEQUENCE_LENGTH = 128

# Hyperparameters optimization
LEARNING_RATE_MAX = 0.002
LEARNING_RATE_MIN = 0.0001
BETA1 = 0.9
BETA2 = 0.95
WEIGHT_DECAY = 0.1

# Hyperparameters training
BATCH_SIZE = 64
EPOCHS = 50
VALIDATION_BATCHES = 4

START_STRING = "\n"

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

def greedy_inference(start_string, model, tokenizer, seq_len, max_tokens=50):
	tokens = tokenizer.encode(start_string)
	output_tokens = tokens.copy()

	while len(output_tokens) < max_tokens:
		inference_mask = np.triu(np.ones((len(tokens), len(tokens))), k=1)
		inference_mask = np.where(inference_mask == 1, -np.inf, 0.0)
		
		logits = model.forward(
			input_tokens_decoder=np.array([tokens]), 
			mask_attention=inference_mask
		)

		last_token = logits[0,-1,:]
		predicted_token = int(np.argmax(last_token))

		tokens.append(predicted_token)
		output_tokens.append(predicted_token)

		if len(tokens) >= seq_len + 1:
			tokens = tokens[1:]
	
	return tokenizer.decode(output_tokens)

def sample_inference(start_string, model, tokenizer, seq_len, top_k=50, max_tokens=50):
	assert len(start_string) <= seq_len
	tokens = tokenizer.encode(start_string)
	output_tokens = tokens.copy()

	for _ in tqdm(range(max_tokens - len(output_tokens))):
		inference_mask = np.triu(np.ones((len(tokens), len(tokens))), k=1)
		inference_mask = np.where(inference_mask == 1, -np.inf, 0.0)
		
		logits = model.forward(
			input_tokens_decoder=np.array([tokens]), 
			mask_attention=inference_mask
		)

		last_token = logits[0,-1,:]
		indices = np.argsort(last_token)

		# Topk
		remove_indices = indices[:-top_k]
		last_token[remove_indices] = -np.inf
		
		# Softmax to do multinomial sampling
		max_logit = np.max(last_token, axis=-1, keepdims=True)
		softmax_out = np.exp(last_token - max_logit) / np.sum(np.exp(last_token - max_logit), axis=-1, keepdims=True)
		sample = np.random.multinomial(1, softmax_out, size=1)

		predicted_token = int(np.argmax(sample))

		tokens.append(predicted_token)
		output_tokens.append(predicted_token)

		if len(tokens) >= seq_len + 1:
			tokens = tokens[1:]
	
	return tokenizer.decode(output_tokens)

if __name__ == "__main__":
	with open("data/shakespeare_all.txt", "r", encoding="utf-8") as f:
		text = f.read()

	tokenizer = Tokenizer.from_files(
		vocab_path="tokenizers/shakespear10k_vocab.json", 
		merges_path="tokenizers/shakespear10k_merges.json", 
		special_tokens=["<|endoftext|>"]
	)

	print("Encoding tokens!")
	tokens = np.array(tokenizer.encode(text))
	print(tokens)
	print(len(tokens))
	print("Finished encoding tokens!")
	
	input_sequences, target_sequences = split_tokens_to_sequences(tokens, SEQUENCE_LENGTH)
	print(input_sequences)
	print(target_sequences)
	training_batches = get_batches(BATCH_SIZE, input_sequences, target_sequences)
	print(training_batches)
	print(len(training_batches))
	random.shuffle(training_batches)
	print(len(training_batches))

	training_batches = training_batches[VALIDATION_BATCHES:]
	testing_batches = training_batches[:VALIDATION_BATCHES]
	print(len(training_batches))

	TOTAL_TRAINING_STEPS = len(training_batches) * EPOCHS
	WARMUP_ITERATIONS = int(TOTAL_TRAINING_STEPS * 0.03)
	TOTAL_ITERATIONS = int(TOTAL_TRAINING_STEPS * 0.8)

	model = GPT(VOCAB_SIZE, blocks=N_BLOCKS, dim_model=EMBEDDING_DIM, n_heads=N_HEADS, ln_position="pre")
	lr_schedule = CosineDecayWithWarmupLR(lr_max=LEARNING_RATE_MAX, lr_min=LEARNING_RATE_MIN, warmup_iter=WARMUP_ITERATIONS, cos_cycle_iters=TOTAL_ITERATIONS)
	optimizer = AdamW(model, lr_schedule=lr_schedule, beta1=BETA1, beta2=BETA2, weight_decay=WEIGHT_DECAY)
	loss_function = Z_LossWithSoftmax()

	att_mask = np.triu(np.ones((SEQUENCE_LENGTH, SEQUENCE_LENGTH)), k=1)
	att_mask = np.where(att_mask == 1, -np.inf, att_mask)

	# run = wandb.init(
	# 	entity="greencode-org-other",
	# 	project="NumPy GPT Training",
	# 	name=f"{optimizer.get_name()}_{loss_function.get_name()}_lr{LEARNING_RATE_MAX}_bs{BATCH_SIZE}_ep{EPOCHS}",
	# 	config={
	# 		"loss_function": loss_function.get_name(),
	# 		"optimizer": optimizer.get_name(),
	# 		"learning_rate_max": LEARNING_RATE_MAX,
	# 		"learning_rate_min": LEARNING_RATE_MIN,
	# 		"warmup_iterations": WARMUP_ITERATIONS,
	# 		"total_iterations": TOTAL_ITERATIONS,
	# 		"beta1": BETA1,
	# 		"beta2": BETA2,
	# 		"weight_decay": WEIGHT_DECAY,
	# 		"epochs": EPOCHS,
	# 		"batch_size": BATCH_SIZE,
	# 		"embedding_dimension": EMBEDDING_DIM,
	# 		"n_heads": N_HEADS,
	# 		"n_blocks": N_BLOCKS,
	# 		"sequence_length": SEQUENCE_LENGTH,
	# 		"vocab_size": VOCAB_SIZE,
	# 	},
	# )
	
	loss = testing_loss = 0
	for epoch in range(EPOCHS):
		for batch_idx, (input_tokens, y_targets) in enumerate(tqdm(training_batches)):
			# Zero out gradients
			optimizer.zero_out_gradients()
			print("hello?")

			# Forward pass
			logits = model.forward(
				input_tokens_decoder=input_tokens,
				mask_attention=att_mask)
			loss = loss_function.forward(logits, y_targets)
			
			# Backward pass
			grad = loss_function.backward()
			model.backward(grad)
			gradient_norm = optimizer.clip_grad_norm(max_norm=1.0)
			optimizer.update_parameters()
			
			print(f"Epoch: {epoch+1:03d}/{EPOCHS:03d}"
					f" | Batch {batch_idx:03d}/{len(training_batches):03d}"
					f" | Norm {gradient_norm:.2f}"
					f" | LR {lr_schedule.get_last_lr()}"
					f" | Train Loss: {loss:.2f}")
			
			if batch_idx % 50 == 0:
				for _, (input_tokens_testing, y_targets_testing) in enumerate(testing_batches):
					logits_testing = model.forward(
						input_tokens_decoder=input_tokens_testing,
						mask_attention=att_mask)
					testing_loss += loss_function.forward(logits_testing, y_targets_testing)
				testing_loss = testing_loss / len(testing_batches)

				# run.log({"loss_val": testing_loss, "iteration": optimizer.get_iteration()}, commit=False)

			if batch_idx % 200 == 0:
				print("Trying out inference")
				output = sample_inference(START_STRING, model, tokenizer=tokenizer, seq_len=SEQUENCE_LENGTH, max_tokens=100)
				print(f"Output: {output}")

			# run.log({"loss": loss, "gradient_norm": gradient_norm, "learning_rate": lr_schedule.get_last_lr(), "iteration": optimizer.get_iteration()})

		random.shuffle(training_batches)
	
	# joblib.dump(model, 'model_gpt_overnight.joblib')

	output = sample_inference(START_STRING, model, tokenizer=tokenizer, seq_len=SEQUENCE_LENGTH, max_tokens=1000)

	with open("data/infinite_shakespeare.txt", "w") as f:
		f.write(output)
