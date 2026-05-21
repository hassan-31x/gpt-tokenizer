import unicodedata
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

  def replace_control_characters(self, s):
    # we don't want to print control characters
    # which distort the output (e.g. \n or much worse)
    # https://stackoverflow.com/questions/4324790/removing-control-characters-from-a-string-in-python/19016117#19016117
    # http://www.unicode.org/reports/tr44/#GC_Values_Table
    chars = []
    for ch in s:
      if unicodedata.category(ch)[0] != "C":
        chars.append(ch) # this character is ok
      else:
        chars.append(f"\\u{ord(ch):04x}") # escape
    return "".join(chars)

  def render_token(self, t: bytes) -> str:
    # pretty print a token, escaping control characters
    s = t.decode('utf-8', errors='replace')
    s = self.replace_control_characters(s)
    return s
  
  def _build_vocab(self):
    # vocab is simply and deterministically derived from merges
    vocab = {idx: bytes([idx]) for idx in range(256)}
    for (p0, p1), idx in self.merges.items():
      vocab[idx] = vocab[p0] + vocab[p1]
    for special, idx in self.special_tokens.items():
      vocab[idx] = special.encode("utf-8")
    return vocab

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

  def save(self, path):
    """
    - file_prefix.model is the critical one, intended for load()
    - file_prefix.vocab is just a pretty printed version for human inspection only
    """
    model_file = path + ".model"
    with open(model_file, 'w', encoding='utf-8') as f:
      f.write("minbpe v1\n")
      f.write(f"{self.pattern}\n")
      # write the special tokens, first the number of them, then each one
      f.write(f"{len(self.special_tokens)}\n")
      for special, idx in self.special_tokens.items():
        f.write(f"{special} {idx}\n")
      # the merges dict
      for idx1, idx2 in self.merges:
        f.write(f"{idx1} {idx2}\n")

    # write the vocab: for the human to look at
    vocab_file = path + ".vocab"
    inverted_merges = {idx: pair for pair, idx in self.merges.items()}
    with open(vocab_file, "w", encoding="utf-8") as f:
      for idx, token in self.vocab.items():
        # note: many tokens may be partial utf-8 sequences
        # and cannot be decoded into valid strings. Here we're using
        # errors='replace' to replace them with the replacement char �.
        # this also means that we couldn't possibly use .vocab in load()
        # because decoding in this way is a lossy operation!
        s = self.render_token(token)
        # find the children of this token, if any
        if idx in inverted_merges:
          # if this token has children, render it nicely as a merge
          idx0, idx1 = inverted_merges[idx]
          s0 = self.render_token(self.vocab[idx0])
          s1 = self.render_token(self.vocab[idx1])
          f.write(f"[{s0}][{s1}] -> [{s}] {idx}\n")
        else:
          # otherwise this is leaf token, just print it
          # (this should just be the first 256 tokens, the bytes)
          f.write(f"[{s}] {idx}\n")

  
  def load(self, model_file):
    """Inverse of save() but only for the model file"""
    assert model_file.endswith(".model")
    # read the model file
    merges = {}
    special_tokens = {}
    idx = 256
    with open(model_file, 'r', encoding="utf-8") as f:
      # read the version
      version = f.readline().strip()
      assert version == "minbpe v1"
      # read the pattern
      self.pattern = f.readline().strip()
      # read the special tokens
      num_special = int(f.readline().strip())
      for _ in range(num_special):
        special, special_idx = f.readline().strip().split()
        special_tokens[special] = int(special_idx)
      # read the merges
      for line in f:
        idx1, idx2 = map(int, line.split())
        merges[(idx1, idx2)] = idx
        idx += 1
    self.merges = merges
    self.special_tokens = special_tokens
    self.vocab = self._build_vocab()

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