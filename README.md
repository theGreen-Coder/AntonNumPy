# AntonNumPy
I'm building a small GPT to raise money for cancer research. This is the first repository to learn how to do it. This repo can replicate and train a GPT from scratch in NumPy (albeit very slowly).

![til](./assets/support.gif)

## Donate
This is part of [YouTube series](https://www.youtube.com/playlist?list=PLDPyAkSf074w) on building AntonGPT, a 1B parameter model (hopefully) from scratch. The goal of the series is to raise money for cancer research. If you find this useful and you want to be awesome, donate here: [FUNDRAISER](https://www.gofundme.com/f/im-funraising-money-for-cancer-research)

This repo covers [Episode 1](https://www.youtube.com/watch?v=s9w3gtgvNSU&list=PLDPyAkSf074w) and [Episode 2](https://www.youtube.com/watch?v=vKdKtxpfvIc&list=PLDPyAkSf074w).

## Sponsors

![til](./assets/series_sponsors.png)

Huge thanks to:

- [Modal](https://modal.com/) for donating $15k to the fundraiser and giving me $5k in compute credits for the series. Also, I want to thank them for being so awesome and so patient with me.
- [Deep-ML.com](https://www.deep-ml.com/) for donating $6.5k to the fundraiser and also for being awesome (thank you Moe).

## Philosophy
The philosophy of this project is to do everything from scratch (to learn as much as possible). That's why I implemented everything in NumPy (the most popular Python numerical library). All [my own layers](src/gpt.py), [my own optimizers](src/optimizer.py) and [training](train_gpt.py).

## How to use this repo

```bash
# Training
uv run train_gpt.py # gpt training script
uv run train_transformer.py # transformer training script (easy date task example)

# Tests
uv run pytest -v -s # runs gradient checking tests
```

## How this repo was built
Even though this repo is mainly about building a GPT from scratch, the way I got here is a bit unique. When learning about transformers, I first implemented the original transformer from scratch and tried to teach it a really simple date translation task. Like this example:

```
Input: 20/05/1592, Target: twentieth of May, 1592
```

This took me down a rabbit hole where I implemented the Adam optimizer and I searched for the best hyperparameters. 

Then, I decided to give GPT a go. And it was pretty easy. Just switch around and delete some stuff, and it's pretty easy to get a GPT

And that's how I ended up training a GPT on everything Shakespeare ever wrote.

To do my own GPT from scratch in NumPy, I also had to double-check that my calculations were correct. For that, I used gradient checking, which was incredibly useful.

To run the tests:
```bash
uv run pytest -v -s
```
Note: this will run both gradient-checking calculations for a GPT and a vanilla Transformer model.

## License
This project is under the [MIT license](LICENSE). This is an open-source project, so feel free to play around, and modify as much code as you want :)

Happy coding!!
