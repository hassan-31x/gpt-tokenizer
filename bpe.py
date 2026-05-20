class Tokenizer:
  def __init__(self):
    self.merges = {}
    self.pattern = ''
    self.special_tokens = {}
    self.vocab = ''

  def get_stats(self, tokens):
    # [1, 2, 3, 1, 2] -> {(1, 2): 2, (2, 3): 1, (3, 1): 1}
    pairs = {}
    for token in tokens:
      for i in range(len(tokens) - 1):
        pair = (tokens[i], tokens[i + 1])
        if pair not in pairs:
          pairs[pair] = 0
        pairs[pair] += 1
    return pairs

  def merge(self, ids, pair, idx):
    # ids=[1, 2, 3, 1, 2], pair=(1, 2), idx=4 -> [4, 3, 4]
    new_ids = []
    i = 0
    while i < len(ids):
      if ids[i] == pair[0] and i < len(ids) - 1 and ids[i+1] == pair[1]:
        new_ids.append(idx)
        i += 2
      else:
        new_ids.append(ids[i])
        i += 1
    return new_ids

  def train(self, text, vocab_size, verbose=False):
    base = 256
    
    ids = list(text.encode('utf-8'))
    num_merges = vocab_size - 256

    merges = {} # (int, int) -> int
    vocab = {idx: bytes([idx]) for idx in range(256)} # int -> bytes
    for i in range(num_merges):
      stats = self.get_stats(ids)
      pair = max(stats, key=stats.get)

      idx = base + i
      ids = self.merge(ids, pair, idx)

      merges[pair] = idx
      vocab[idx] = vocab[pair[0]] + vocab[pair[1]]

      if verbose:
        print(f'Merge {i + 1}: {pair} -> {idx}')
        print(f'  New ids: {ids}')
        print(f'  Vocab size: {len(vocab)}')
    
    self.merges = merges
    self.vocab = vocab

  def encode(self, text):
    total_merges = 0
    ids = list(text.encode('utf-8'))
    while len(ids) > 1:
      stats = self.get_stats(ids)
      pair = max(stats, key=stats.get)

      # we ran out of merges, the new merge is not in our training data
      if pair not in self.merges:
        break

      idx = self.merges[pair]
      ids = self.merge(ids, pair, idx)
      total_merges += 1
    
    print(f'  Total merges: {total_merges}')
    return ids

  def decode(self, ids):
    text = bytes(ids).decode('utf-8')
    return text

test_string = 'banana bandana banana'
bpe = Tokenizer()
print(bpe.encode(test_string))
print(bpe.decode(bpe.encode(test_string)))
print(test_string == bpe.decode(bpe.encode(test_string)))