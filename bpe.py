class Tokenizer:
  def __init__(self):
    self.merges = {}
    self.pattern = ''
    self.special_tokens = {}
    self.vocab = ''

  def get_stats(self, tokens):
    # [1, 2, 3, 1, 2] -> {(1, 2): 2, (2, 3): 1, (3, 1): 1}
    pairs = {}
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

  def train(self, text, vocab_size, verbose=False, summary_file='tokenizer_summary.txt'):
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

    if summary_file:
      self._save_summary(summary_file)
      print(f'Summary saved to {summary_file}')

  def _save_summary(self, path):
    with open(path, 'w', encoding='utf-8') as f:
      f.write('=== MERGES ===\n')
      f.write(f'Total merges: {len(self.merges)}\n\n')
      f.write(f'{"#":<6}{"Pair":<20}{"Token ID":<12}{"Decoded bytes":<20}\n')
      f.write('-' * 58 + '\n')
      for rank, ((a, b), idx) in enumerate(self.merges.items(), 1):
        decoded = self.vocab[idx]
        f.write(f'{rank:<6}{str((a, b)):<20}{idx:<12}{decoded!r}\n')

      f.write('\n=== VOCAB ===\n')
      f.write(f'Total tokens: {len(self.vocab)}\n\n')
      f.write(f'{"Token ID":<12}{"Bytes (repr)":<30}{"Text":<20}\n')
      f.write('-' * 62 + '\n')
      for idx in sorted(self.vocab.keys()):
        b = self.vocab[idx]
        try:
          text = b.decode('utf-8')
        except UnicodeDecodeError:
          text = '<bytes>'
        f.write(f'{idx:<12}{repr(b):<30}{text:<20}\n')

  def encode(self, text):
    total_merges = 0
    ids = list(text.encode('utf-8'))
    while len(ids) > 1:
      stats = self.get_stats(ids)
      # pick the pair with the lowest merge rank (learned earliest in training)
      pair = min(stats, key=lambda p: self.merges.get(p, float('inf')))

      # no remaining pair exists in our merges — we're done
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