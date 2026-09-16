# GPT Tokenizer

A from-scratch implementation of a **Byte Pair Encoding (BPE) tokenizer** in Python, built to explore and understand the tokenization techniques used by modern language models.

The tokenizer learns frequently occurring byte pairs from training text, builds a custom vocabulary, and supports encoding text into token IDs and decoding those tokens back into text.

## Features

* Byte-level BPE tokenization
* Custom vocabulary training from text
* Configurable vocabulary size
* UTF-8 compatible encoding and decoding
* Save and load trained tokenizer models
* Human-readable vocabulary export
* Compression statistics during training
* Encode → decode round-trip testing

## How It Works

The tokenizer begins with the **256 possible byte values** as its base vocabulary.

During training, it repeatedly:

1. Counts adjacent token pairs in the training data.
2. Finds the most frequently occurring pair.
3. Merges that pair into a new token.
4. Adds the new token to the vocabulary.
5. Repeats until the requested vocabulary size is reached.

For example:

```text
h e l l o
↓
he l l o
↓
he ll o
↓
hell o
↓
hello
```

The learned merge rules are then reused when encoding new text.

## Project Structure

```text
gpt-tokenizer/
├── base.py
├── bpe.py
├── main.py
├── tokenizer_summary.txt
└── results/
    ├── bpe.model
    └── bpe.vocab
```

`base.py` contains the base tokenizer utilities, vocabulary construction, and model serialization. `bpe.py` contains the BPE training, encoding, and decoding implementation.

`main.py` trains and tests the tokenizer, while `results/` contains the generated model and human-readable vocabulary. `tokenizer_summary.txt` provides a summary of the learned merges and vocabulary.

## Usage

Place your training corpus in:

```text
training_data.txt
```

Then run:

```bash
python main.py
```

By default, the example trains a tokenizer with a vocabulary size of **512 tokens**:

```python
tokenizer = BytePairEncoderBasic()
tokenizer.train(text, vocab_size=512)
tokenizer.save("results/bpe")
```

### Encoding and Decoding

```python
from bpe import BytePairEncoderBasic

tokenizer = BytePairEncoderBasic()
tokenizer.load("results/bpe.model")

text = "Hello, world!"

tokens = tokenizer.encode(text)
decoded = tokenizer.decode(tokens)

print(tokens)
print(decoded)
```

The decoded output should reproduce the original UTF-8 text.

## Generated Files

Training produces two files:

```text
results/bpe.model
results/bpe.vocab
```

`bpe.model` stores the learned merge rules and can be loaded back into the tokenizer.

`bpe.vocab` is a human-readable representation of the learned tokens and merge relationships, useful for inspecting what the tokenizer learned.

## Example Training Result

With a vocabulary size of **512**, the tokenizer starts with 256 byte tokens and learns **256 additional BPE merges**, producing a final 512-token vocabulary.

## Purpose

This project is primarily an educational implementation designed to make BPE tokenization easier to understand by building the core algorithm directly rather than relying on an existing tokenizer library.

It demonstrates the fundamental ideas behind subword tokenization used in GPT-style language models.
