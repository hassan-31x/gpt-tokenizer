from base import Tokenizer
class BytePairEncoderBasic(Tokenizer):
  def __init__(self):
    super().__init__()

  def train(self, text, vocab_size, verbose=False):
    base = 256

    ids = list(text.encode('utf-8'))
    original_len = len(ids)
    num_merges = vocab_size - 256

    print(f'Text length : {original_len} bytes')
    print(f'Merges to do: {num_merges}')

    merges = {} # (int, int) -> int
    vocab = {idx: bytes([idx]) for idx in range(256)} # int -> bytes
    log_every = max(1, num_merges // 10)

    for i in range(num_merges):
      stats = self.get_stats(ids)
      pair = max(stats, key=stats.get)

      idx = base + i
      ids = self.merge(ids, pair, idx)

      merges[pair] = idx
      vocab[idx] = vocab[pair[0]] + vocab[pair[1]]

      if verbose or (i + 1) % log_every == 0 or i == num_merges - 1:
        merged_token = vocab[idx]
        print(f'  [{i + 1:>3}/{num_merges}] {pair} -> {idx}  '
              f'token={merged_token!r}  seq_len={len(ids)}')

    self.merges = merges
    self.vocab = vocab

    print(f'\nCompression: {original_len} -> {len(ids)} tokens '
          f'({len(ids)/original_len*100:.1f}% of original)')

  def encode(self, text):
    total_merges = 0
    ids = list(text.encode('utf-8'))
    while len(ids) > 1:
      stats = self.get_stats(ids)
      # pick the pair with the lowest merge rank (learned earliest in training)
      pair = min(stats, key=lambda p: self.merges.get(p, float('inf')))

      # no remaining pair exists in our merges, we're done
      if pair not in self.merges:
        break

      idx = self.merges[pair]
      ids = self.merge(ids, pair, idx)
      total_merges += 1
    
    print(f'  Total merges: {total_merges}')
    return ids

  def decode(self, ids):
    tokens = b''.join(self.vocab[idx] for idx in ids)
    return tokens.decode('utf-8', errors='replace')