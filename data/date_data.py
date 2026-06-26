from itertools import zip_longest
import datetime as dt
import numpy as np
import random

# 0 - 127 = Normal ASCII
# 128 = start of sequence
# 129 = end of sequence
# 130 = padding

day_words = {
	1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth", 
	6: "sixth", 7: "seventh", 8: "eighth", 9: "ninth", 10: "tenth",
	11: "eleventh", 12: "twelfth", 13: "thirteenth", 14: "fourteenth", 
	15: "fifteenth", 16: "sixteenth", 17: "seventeenth", 18: "eighteenth", 
	19: "nineteenth", 20: "twentieth", 21: "twenty-first", 22: "twenty-second", 
	23: "twenty-third", 24: "twenty-fourth", 25: "twenty-fifth", 
	26: "twenty-sixth", 27: "twenty-seventh", 28: "twenty-eighth", 
	29: "twenty-ninth", 30: "thirtieth", 31: "thirty-first"
}

def generate_random_date_dataset(low_bound_date, top_bound_date, n_numbers):
	numbers_set = set()
	inputs_encoder = []
	inputs_decoder = []
	loss_targets = []

	while len(inputs_encoder) < n_numbers:
		random_ordinal = random.randint(low_bound_date.toordinal(), top_bound_date.toordinal())

		if random_ordinal not in numbers_set:
			random_date = dt.date.fromordinal(random_ordinal)
			input_format = random_date.strftime(f"%d/%m/%Y")
			# target_format = random_date.strftime(f"{day_words[random_date.day]} of %B, %Y")
			target_format = random_date.strftime(f"%d/%m/%Y") # checking auto-encoding

			inputs_encoder.append(date_to_tokens(input_format, False))

			inputs = date_to_tokens(target_format, True)
			inputs_decoder.append(inputs[:-1])
			loss_targets.append(inputs[1:])
	
	inputs_encoder = np.array(list(zip_longest(*inputs_encoder, fillvalue=130))).T
	inputs_decoder = np.array(list(zip_longest(*inputs_decoder, fillvalue=130))).T
	loss_targets = np.array(list(zip_longest(*loss_targets, fillvalue=130))).T
	
	return inputs_encoder, inputs_decoder, loss_targets

def date_to_tokens(date_string, start_end_tokens):
	if start_end_tokens:
		return [128] + [ord(c) for c in date_string] + [129]
	return [ord(c) for c in date_string]

def tokens_to_string(date_tokens, special_tokens = True):
	date_str = ""
	for tok in date_tokens:
		if tok <= 127:
			date_str += chr(tok)
		elif tok == 128 and special_tokens:
			date_str += "<|START|>"
		elif tok == 129 and special_tokens:
			date_str += "<|END|>"
		elif tok == 130 and special_tokens:
			date_str += "<|PAD|>"
		
	return date_str

if __name__ == "__main__":
	inputs_encoder, inputs_decoder, loss_targets = generate_random_date_dataset(dt.datetime(year=1900, month=1, day=1), dt.datetime(year=2026, month=6, day=25), 10)

	print(inputs_encoder.shape)
	print(inputs_decoder.shape)
	print(loss_targets.shape)
	