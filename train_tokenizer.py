from minbpe.minbpe import BasicTokenizer

if __name__ == "__main__":
	with open("data/TinyShakespeare.txt", "r", encoding="utf-8") as f:
		text = f.read()
	
	tokenizer = BasicTokenizer()
	print("Start training")
	tokenizer.train(text, 2500, verbose=True)
	print("Finish training")
	print(text[:100])
	print(tokenizer.encode(text[:100]))
	tokenizer.save("toy2500")
