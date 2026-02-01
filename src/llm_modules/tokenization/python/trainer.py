from typing import List, Tuple, Iterable, Dict
import re
from llm_modules.tokenization.python.bpe_utils import merge, regex_splitter
# TODO: Potential improvements to the merge and get stats function. Currently the training has a lot of loops. Especially when
# doing training on a large corpus this can take time. One should update the function to have a bette computation time.

class RegexSplitter:
    """
    This class is a small instance of a regex-splitter. Uses either a default regex pattern to split or one provided.
    """
    def __init__(self, pattern: str = None):
        if pattern:
            self.pattern = re.compile(pattern)
        else:
            self.pattern = pattern
        self.default_pattern = re.compile(r" ?\w+|[^\w\s]|\s+")
    
    def split(self, line: str) -> List[str]:
        search_pattern = self.default_pattern if not self.pattern else self.pattern
        return re.findall(search_pattern, line)
    

class BPETrainer:
    def __init__(self, vocab_size: int, regex_pattern: str = r" ?\w+|[^\w\s]|\s+", min_freq: int = 2) -> None:
        self.vocab_size = vocab_size
        self.regex_pattern = regex_pattern
        self.compiled_pattern = re.compile(regex_pattern)
        self.min_freq = min_freq

    def train_from_corpus(self, corpus: Iterable[str]) -> Tuple[Dict[Tuple[int, int], int], Dict[int, bytes]]:
        """
        Trains a BPE model.

        Returns:
            merges: list of (symbol1, symbol2) merge operations in order.
            vocab: mapping from token string to integer ID.
        """
        assert self.vocab_size > 255
        new_id = 256
        vocab = {idx: bytes([idx]) for idx in range(256)}
        nr_of_merges = self.vocab_size - len(vocab)
        merges = {}

        # Split text based on regex patterns and encode to bytes
        corpus_tokens = []
        for line in corpus:
            split_line = regex_splitter(line, self.compiled_pattern)
            for word in split_line:
                corpus_tokens.append(list(word.encode("utf-8")))
        
        # Build the vocab
        for _ in range(nr_of_merges):
            stats = self._get_stats(corpus_tokens)
            pair = max(stats, key=stats.get)

            if stats[pair] < self.min_freq:
                break

            # update the vocab
            vocab[new_id] = vocab[pair[0]] + vocab[pair[1]]
            # do the merge
            corpus_tokens = merge(corpus_tokens, pair, new_id)
            merges[pair] = new_id
            new_id += 1

        return merges, vocab
    
    def _get_stats(self, corpus_tokens: List[List[int]]) -> Dict[Tuple[int, int], int]:
        stats = {}
        for chunk in corpus_tokens:
            for pair in zip(chunk, chunk[1:]):
                stats[pair] = stats.get(pair, 0) + 1
        return stats

if __name__ == "__main__":
    string_list = ["teststring ", "this checks out.", "learning how tokenization works."]
    splitter = RegexSplitter()
    bpetrainer = BPETrainer(265)
    merges, vocab = bpetrainer.train_from_corpus(string_list)
    print(f"merges {merges}")

    # Regex splitter test
    split_line = splitter.split(string_list[1])
    encoded_line = [list(word.encode("utf-8")) for word in split_line]
    print(f"Split text: {encoded_line}")