import numpy as np

# other imports to make my life easier
import wandb
from tqdm import tqdm

from transformer import Transformer
from gpt import Z_LossWithSoftmax, CrossEntropyWithSoftmax
from src.optimizer import *
from data.transformer_data.date_data import *

# Hyperparameters
VOCAB_SIZE = 131
EMBEDDING_DIM = 128
N_HEADS = 4
N_BLOCKS = 4

LEARNING_RATE_MAX = 0.002
LEARNING_RATE_MIN = 0.0001
BETA1 = 0.9
BETA2 = 0.95
WEIGHT_DECAY = 0.1

BATCH_SIZE = 64
EPOCHS = 1

TRAINING_SIZE = 50000
TEST_SIZE = 200
TOTAL_DATASET = TRAINING_SIZE + TEST_SIZE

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
		tokens.append(int(np.argmax(last_token)))
	
	return tokens_to_string(tokens, special_tokens=False)

if __name__ == "__main__":
	inputs_encoder, inputs_decoder, loss_targets = generate_random_date_dataset(dt.datetime(year=1500, month=1, day=1), dt.datetime(year=2026, month=6, day=25), TOTAL_DATASET)

	train_inputs_encoder, train_inputs_decoder, train_loss_targets = inputs_encoder[:-TEST_SIZE,:], inputs_decoder[:-TEST_SIZE,:], loss_targets[:-TEST_SIZE,:]
	test_inputs_encoder, test_inputs_decoder, test_loss_targets = inputs_encoder[-TEST_SIZE:,:], inputs_decoder[-TEST_SIZE:,:], loss_targets[-TEST_SIZE:,:]

	test_input_phrase = test_inputs_encoder[0,:]
	test_input_phrase_str = tokens_to_string(test_input_phrase, special_tokens=False)

	test_target_phrase = test_inputs_decoder[0,:]
	test_target_phrase = tokens_to_string(test_target_phrase, special_tokens=False)

	training_batches = get_batches(BATCH_SIZE, train_inputs_encoder, train_inputs_decoder, train_loss_targets)

	TOTAL_TRAINING_STEPS = len(training_batches) * EPOCHS
	WARMUP_ITERATIONS = int(TOTAL_TRAINING_STEPS * 0.03)
	TOTAL_ITERATIONS = int(TOTAL_TRAINING_STEPS * 0.8)

	model = Transformer(VOCAB_SIZE, blocks=N_BLOCKS, dim_model=EMBEDDING_DIM, n_heads=N_HEADS, ln_position="pre")
	lr_schedule = CosineDecayWithWarmupLR(lr_max=LEARNING_RATE_MAX, lr_min=LEARNING_RATE_MIN, warmup_iter=WARMUP_ITERATIONS, cos_cycle_iters=TOTAL_ITERATIONS)
	optimizer = AdamW(model, lr_schedule=lr_schedule, beta1=BETA1, beta2=BETA2, weight_decay=WEIGHT_DECAY)
	loss_function = Z_LossWithSoftmax()

	att_mask = np.triu(np.ones((train_inputs_decoder.shape[1], train_inputs_decoder.shape[1])), k=1)
	att_mask = np.where(att_mask == 1, -np.inf, att_mask)

	run = wandb.init(
		entity="greencode-org-other",
		project="NumPy Transformer Training",
		name=f"{optimizer.get_name()}_{loss_function.get_name()}_lr{LEARNING_RATE_MAX}_bs{BATCH_SIZE}_ep{EPOCHS}",
		config={
			"loss_function": loss_function.get_name(),
			"optimizer": optimizer.get_name(),
			"learning_rate_max": LEARNING_RATE_MAX,
			"learning_rate_min": LEARNING_RATE_MIN,
			"warmup_iterations": WARMUP_ITERATIONS,
			"total_iterations": TOTAL_ITERATIONS,
			"beta1": BETA1,
			"beta2": BETA2,
			"weight_decay": WEIGHT_DECAY,
			"epochs": EPOCHS,
			"batch_size": BATCH_SIZE,
			"embedding_dimension": EMBEDDING_DIM,
			"n_heads": N_HEADS,
			"n_blocks": N_BLOCKS,
			"vocab_size": VOCAB_SIZE,
		},
	)

	for epoch in range(EPOCHS):
		for batch_idx, (x_encoder, x_decoder, y_targets) in enumerate(tqdm(training_batches)):
			# Zero out gradients
			optimizer.zero_out_gradients()

			# Forward pass
			logits = model.forward(
				input_tokens_encoder=x_encoder, 
				input_tokens_decoder=x_decoder, 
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

			if batch_idx % 5 == 0:
				output = greedy_inference(test_input_phrase_str, model, max_tokens=100)
				print(f"Input: {test_input_phrase_str}, Target: {test_target_phrase}, Output: {output}")
			
			run.log({"loss": loss, "gradient_norm": gradient_norm, "learning_rate": lr_schedule.get_last_lr(), "iteration": optimizer.get_iteration()})