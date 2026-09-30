import os
import gc
import json
import regex as re
import numpy as np
from tqdm import tqdm
from typing import BinaryIO
from collections import defaultdict
from multiprocessing import Process, Queue

def count_pre_tokenize(file_path:str, start:int, end:int, compiled_regex, special_tokens:list[str], q:Queue):
	process_dict = {}
	with open(file_path, "rb") as f:
		f.seek(start)
		chunk = f.read(end - start).decode("utf-8", errors="ignore")

	# Split on special tokens
	split_special_tokens = re.split("|".join([re.escape(tok) for tok in special_tokens]), chunk)

	del chunk
	gc.collect()

	# Split text into pretokens using GPT2 regex
	for split in tqdm(split_special_tokens):
		for match in compiled_regex.finditer(split):
			process_dict[match.group()] = process_dict.get(match.group(), 0) + 1

	del split_special_tokens
	gc.collect()

	process_dict_binary = {}
	for w, freq in process_dict.items():
		process_dict_binary[tuple(w.encode("utf-8"))] = freq
	
	q.put(process_dict_binary)

def merge_dictionaries(dict_list):
	merged = defaultdict(int)
	for d in dict_list:
		for key, value in d.items():
			merged[key] += value
	return dict(merged)

def get_all_pairs(t:tuple):
	return [(tok1, tok2) for tok1, tok2 in zip(t[:-1], t[1:])]

# function written by the folks at cs336 (awesome course)
def find_chunk_boundaries(file:BinaryIO, desired_num_chunks:int, split_special_token:bytes) -> list[int]:
	"""
	Chunk the file into parts that can be counted independently.
	May return fewer chunks if the boundaries end up overlapping.
	"""
	assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

	# Get total file size in bytes
	file.seek(0, os.SEEK_END)
	file_size = file.tell()
	file.seek(0)

	chunk_size = file_size // desired_num_chunks

	# Initial guesses for chunk boundary locations, uniformly spaced
	# Chunks start on previous index, don't include last index
	chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
	chunk_boundaries[-1] = file_size

	mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

	for bi in range(1, len(chunk_boundaries) - 1):
		initial_position = chunk_boundaries[bi]
		file.seek(initial_position)  # Start at boundary guess
		while True:
			mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

			# If EOF, this boundary should be at the end of the file
			if mini_chunk == b"":
				chunk_boundaries[bi] = file_size
				break

			# Find the special token in the mini chunk
			found_at = mini_chunk.find(split_special_token)
			if found_at != -1:
				chunk_boundaries[bi] = initial_position + found_at
				break
			initial_position += mini_chunk_size

	# Make sure all boundaries are unique, but might be fewer than desired_num_chunks
	return sorted(set(chunk_boundaries))

def find_max(pair_counts, vocab):
	max_freq = -1
	max_pair = (-1, -1)
	for pair, freq in pair_counts.items():
		if freq > max_freq:
			max_freq = freq
			max_pair = pair
		if freq == max_freq:
			if vocab[pair[0]] > vocab[max_pair[0]]:
				max_pair = pair
			elif vocab[pair[0]] == vocab[max_pair[0]]:
				if vocab[pair[1]] > vocab[max_pair[1]]:
					max_pair = pair
	return max_pair

def train_bpe_tokenizer(input_path:str, vocab_size:int, special_tokens:list[str], num_processes=1):
	# Pattern for pre-tokenization
	PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
	compiled_regex = re.compile(PAT)

	# Pre-tokenization (parallelized)
	proceses = []
	dictionaries = Queue()
	dictionaries_list = []
	
	# starting pre-tokenization
	with open(input_path, "rb") as f:
		boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")

		# A bit of multiprocessing magic to make things faster
		for idx, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
			p = Process(target=count_pre_tokenize, args=(input_path, start, end, compiled_regex, special_tokens, dictionaries))
			p.start()
			proceses.append(p)

		for _ in range(num_processes):
			dictionaries_list.append(dictionaries.get())

		for p in proceses:
			p.join()

		gc.collect()
	
	# Merging the dictionaries from all the processes
	pre_tokens = merge_dictionaries(dictionaries_list)
	pair_counts = {}
	pair_to_pre_token = {}
	
	# Count pair frequencies in pre-tokens at initialization
	for pre_tok_idx, count in pre_tokens.items():
		for pair in get_all_pairs(pre_tok_idx):
			pair_counts[pair] = pair_counts.get(pair, 0) + count

			if pair not in pair_to_pre_token.keys():
				pair_to_pre_token[pair] = set()
			pair_to_pre_token[pair].add(tuple(pre_tok_idx))
	
	vocab = {idx:[idx] for idx in range(256)}

	# add sepcial tokens to vocab
	for tok in special_tokens:
		vocab[len(vocab)] = list(tok.encode("utf-8"))

	# BPE merges
	print("starting BPE merges!")
	merges = []
	for _ in tqdm(range(vocab_size - len(vocab))):
		max_pair = find_max(pair_counts, vocab)

		# Update vocab and merges
		token_bytes1 = vocab[max_pair[0]]
		token_bytes2 = vocab[max_pair[1]]
		merges.append((token_bytes1, token_bytes2))
		new_idx_token = len(vocab)
		vocab[new_idx_token] = token_bytes1 + token_bytes2

		# Update to corrected pair counts
		for old_pre_tok in pair_to_pre_token[max_pair]:
			old_pre_tok_freq = pre_tokens[old_pre_tok]
			new_pre_tok = []

			# updating pair_counts and pair_to_pre_token
			for pair in get_all_pairs(old_pre_tok):
				pair_counts[pair] -= old_pre_tok_freq
				if pair != max_pair and old_pre_tok in pair_to_pre_token[pair]:
					pair_to_pre_token[pair].remove(old_pre_tok)

			# getting the new token sequence with the new token in it
			idx = 0 
			while idx < len(old_pre_tok):
				if idx == len(old_pre_tok)-1:
					new_pre_tok.append(old_pre_tok[idx])
					idx += 1
				else:
					if (old_pre_tok[idx], old_pre_tok[idx+1]) == max_pair:
						new_pre_tok.append(new_idx_token)
						idx += 2
						continue
					else:
						new_pre_tok.append(old_pre_tok[idx])
						idx += 1
			
			# setting the new merged token's frequency
			new_pre_tok = tuple(new_pre_tok)
			pre_tokens[new_pre_tok] = old_pre_tok_freq
			del pre_tokens[old_pre_tok]

			# update pair_to_pre_token
			for pair in get_all_pairs(new_pre_tok):
				pair_counts[pair] = pair_counts.get(pair, 0) + old_pre_tok_freq

				if pair not in pair_to_pre_token.keys():
					pair_to_pre_token[pair] = set()
				else:
					if old_pre_tok in pair_to_pre_token[pair]:
						pair_to_pre_token[pair].remove(old_pre_tok)
				
				pair_to_pre_token[pair].add(new_pre_tok)
		
		del pair_to_pre_token[max_pair]
		del pair_counts[max_pair]

	return vocab, merges

class Tokenizer:
	def __init__(self, vocab:dict[int, list], bpe_merges:list[tuple[bytes,bytes]], special_tokens=None, verbose=False):
		if verbose: print("Initializing Tokenizer!")
		self.vocab = {k:bytes(v) for k, v in vocab.items()}
		self.i_vocab = {v:k for k, v in self.vocab.items()}
		self.special_tokens = set() if special_tokens is None else sorted(set(special_tokens), key=len, reverse=True)
		self.PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
		self.verbose = verbose

		self.raw_bpe_merges = [(bytes(t[0]), bytes(t[1])) for t in bpe_merges]
		self.bpe_merges = {(self.i_vocab[b1], self.i_vocab[b2]):self.i_vocab[b1 + b2] for (b1, b2) in self.raw_bpe_merges}
		self.bpe_merges_ranks = {(self.i_vocab[tu[0]], self.i_vocab[tu[1]]):idx for idx, tu in enumerate(self.raw_bpe_merges)}

		self.b_int_to_token = {idx:self.i_vocab[bytes([idx])] for idx in range(256)}
		self.pre_token_cache = {}
		self.pre_token_utf8_cache = {}
	
	def _to_utf8(self, pre_tok):
		if pre_tok in self.special_tokens:
			return (self.i_vocab[pre_tok.encode("utf-8")],)
		elif pre_tok in self.pre_token_utf8_cache:
			return self.pre_token_utf8_cache[pre_tok]
		else:
			tmp = []
			for b in pre_tok.encode("utf-8"):
				tmp.append(self.b_int_to_token[b])
			self.pre_token_utf8_cache[pre_tok] = tuple(tmp)
			return tuple(tmp)

	def encode(self, text:str) -> list[int]:
		if self.special_tokens is not None and len(self.special_tokens) > 0:
			text = re.split("(" + "|".join([re.escape(tok) for tok in self.special_tokens]) + ")", text)
		else:
			text = [text]

		pre_tokens = []
		for split in text:
			if split in self.special_tokens:
				pre_tokens.append(split)
			else:
				pre_tokens.extend(re.findall(self.PAT, split))

		output_tokens = []
		for pre_tok in pre_tokens:
			tokens = self._to_utf8(pre_tok)
			assert type(tokens) == tuple
			if tokens in self.pre_token_cache:
				output_tokens.extend(self.pre_token_cache[tokens])
			else:
				old_tokens = list(tokens)
				
				while len(old_tokens) > 1:
					# find maximum ranked bpe pair
					max_rank = float('inf')
					max_pair = -1
					for pair in get_all_pairs(old_tokens):
						if pair in self.bpe_merges_ranks:
							rank = self.bpe_merges_ranks[pair]
							if rank < max_rank:
								max_rank = rank
								max_pair = pair

					if max_rank == float('inf'):
						break
					
					merge = self.bpe_merges[max_pair]
					
					# substitute the bpe merge
					idx = 0
					new_tokens = []
					while idx < len(old_tokens):
						if idx == len(old_tokens)-1:
							new_tokens.append(old_tokens[idx])
							idx += 1
						else:
							if (old_tokens[idx], old_tokens[idx+1]) == max_pair:
								new_tokens.append(merge)
								idx += 2
								continue
							else:
								new_tokens.append(old_tokens[idx])
								idx += 1
					old_tokens = new_tokens

				self.pre_token_cache[tokens] = tuple(old_tokens)
				output_tokens.extend(old_tokens)
		return output_tokens
	
	def encode_iterable(self, iterable):
		for block in iterable:
			tokens = self.encode(block)
			yield from tokens
	
	def encode_large_file(self, large_file_path:str, output_path:str):
		with open(large_file_path) as f:
			with open(output_path, "wb") as o:
				token_encode_generator = self.encode_iterable(f)

				buffer = []
				for tok_l in tqdm(token_encode_generator):
					buffer.append(tok_l)

					if len(buffer) > 10_000:
						o.write(np.array(buffer, dtype=np.uint16).tobytes())
						buffer = []
				o.write(np.array(buffer, dtype=np.uint16).tobytes())

	def decode(self, ids: list[int]) -> str:
		byte_string = b''.join([self.vocab[id] for id in ids])
		return byte_string.decode(encoding="utf-8", errors="replace")
	
	def export_to_files(self, vocab_path:str, merges_path:str, user_friendly=False):
		vocab_export = {k:list(v) for k, v in self.vocab.items()}
		merges_export = [(list(m[0]), list(m[1])) for m in self.raw_bpe_merges]

		with open(vocab_path, "w") as f:
			json.dump(vocab_export, f, indent=2)

		with open(merges_path, "w") as f:
			json.dump(merges_export, f, indent=2)

		print(f"{vocab_path} successfully exported!")
		print(f"{merges_path} successfully exported!")

		if user_friendly:
			vocab_path_f = vocab_path.split(".json")[0] + "_friendly.json"
			merges_path_f = merges_path.split(".json")[0] + "_friendly.json"

			vocab_export_f = {int(k):v.decode('utf-8', errors='replace') for k, v in self.vocab.items()}
			merges_export_f = [(bytes(m[0]).decode('utf-8', errors='replace'), bytes(m[1]).decode('utf-8', errors='replace')) for m in self.raw_bpe_merges]
	
			with open(vocab_path_f, "w") as f:
				json.dump(vocab_export_f, f, indent=2)
	
			with open(merges_path_f, "w") as f:
				json.dump(merges_export_f, f, indent=2)

			print(f"{vocab_path_f} successfully exported!")
			print(f"{merges_path_f} successfully exported!")
	
	@classmethod
	def from_files(cls, vocab_path:str, merges_path:str, special_tokens=None, verbose=False):
		with open(vocab_path, 'r') as f: 
			vocab_json = json.load(f)
		
		with open(merges_path, 'r') as f: 
			merges_json = json.load(f)
		
		vocab = {int(k):bytes(v) for k,v in vocab_json.items()}
		merges = [(bytes(b1), bytes(b2)) for b1, b2 in merges_json]
		
		return Tokenizer(vocab, merges, special_tokens, verbose)
	
	@classmethod
	def train(cls, input_path:str, vocab_size:int, special_tokens:list[str], num_processes=1, verbose=False):
		vocab, merges = train_bpe_tokenizer(input_path, vocab_size, special_tokens, num_processes)
		return Tokenizer(vocab=vocab, bpe_merges=merges, special_tokens=special_tokens, verbose=verbose)

if __name__ == "__main__":
	# Train tokenizer with BPE and vocab of 10k
	tokenizer = Tokenizer.train("./data/shakespeare_all.txt", vocab_size=10_000, special_tokens=["<|endoftext|>"])

	# Test it out to make sure it works
	with open("/data/TinyShakespeare.txt", "r", encoding="utf-8") as f:
		text = f.read()

	print("Testing tokenizer!")
	print("Input Sentence:")
	print(text[:100])
	print("Tokenized Sentence:")
	print(tokenizer.encode(text[:100]))

	# Export so you can see all the merges and token IDs (imo this is really interesting)
	tokenizer.export_to_files(vocab_path="models/tokenizers/shakespeare10k_vocab.json", merges_path="models/tokenizers/shakespeare10k_merges.json", user_friendly=True)