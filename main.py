from bpe import BytePairEncoderBasic

def main():
    with open('training_data.txt', 'r', encoding='utf-8') as f:
        text = f.read()

    tokenizer = BytePairEncoderBasic()
    vocab_size = 512
    print(f'Training BPE tokenizer with vocab size {vocab_size}...')
    tokenizer.train(text, vocab_size, verbose=False)
    print(f'Training complete. Merges learned: {len(tokenizer.merges)}\n')
    tokenizer.save('results/bpe')

    test_sentences = [
        'Taylor Swift is a famous singer-songwriter.',
        'The Eras Tour became the highest-grossing tour of all time.',
        'Hello, world!',
        'Eating banana bandana banana is amazing.',
    ]

    for sentence in test_sentences:
        encoded = tokenizer.encode(sentence)
        decoded = tokenizer.decode(encoded)
        print(f'Original : {sentence}')
        print(f'Encoded  : {encoded}')
        print(f'Decoded  : {decoded}')
        print(f'Roundtrip: {sentence == decoded}')
        print()

if __name__ == '__main__':
    main()
