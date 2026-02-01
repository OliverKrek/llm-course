from typing import Dict, List, Tuple
from llm_modules.tokenization.python.bpe_utils import merge, regex_splitter
import itertools
import re
import json

"""
TODO: change the loading and saving of the merge dictionary such that order is preserved. means refactoring of some of the functions to change the 
way in which the merges get serialized.
"""

class BPETokenizer:
    def __init__(self, vocab: Dict[int, bytes], merges: Dict[Tuple[int, int], int], regex_pattern: str = r" ?\w+|[^\w\s]|\s+"):
        self.regex_pattern = regex_pattern
        self.compiled_pattern = re.compile(regex_pattern)
        self.vocab = vocab
        self.merges = merges
        self.version = "0.1"

    def encode(self, text: str) -> List[int]:
        text_list = []
        split_line = regex_splitter(text, self.compiled_pattern)
        for word in split_line:
            text_list.append(list(word.encode("utf-8")))
        
        if not self.merges:
            return list(itertools.chain.from_iterable(text_list))
        # apply the merges
        for pair, idx in self.merges.items():
            text_list = merge(text_list, pair, idx)
        # flatten the list
        return list(itertools.chain.from_iterable(text_list))
    
    def encode_batch(self, texts: List[str]) -> List[List[int]]:
        return [self.encode(text) for text in texts] 
    
    def decode(self, tokens: List[int]):
        byte_seq = b"".join(self.vocab[id] for id in tokens)
        return byte_seq.decode("utf-8", errors="replace")
    
    def decode_batch(self, batch_ids: List[List[int]]) -> List[str]:
        return [self.decode(ids) for ids in batch_ids]
    
    def save(self, path: str) -> None:
        # Write the data structure to be saved
        serializable_merges = {f"{p[0]},{p[1]}": idx for p, idx in self.merges.items()}
        data = {
            'version': self.version,
            'merges': serializable_merges,
            'regex': self.regex_pattern,
            'vocab': {str(i): list(b) for i, b in self.vocab.items()}
        }

        with open(path, 'w', encoding="utf-8") as f:
            json.dump(data, f, indent=4)
    
    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        with open(path, 'r', encoding="utf-8") as f:
            data = json.load(f)
        
        assert data['version'] == "0.1"
        # Create the merges and vocab
        vocab = {int(idx): bytes(values) for idx, values in data['vocab'].items()}
        
        merges = {tuple(map(int, k.split(','))): v for k, v in data['merges'].items()}
        return cls(vocab, merges, data['regex'])
    
if __name__ == "__main__":
    teststring = "test string for decoding"
    vocab = {idx: bytes([idx]) for idx in range(256)}
    merges = {}
    bpe_tokenizer = BPETokenizer(vocab, merges)
    tokenized_word = bpe_tokenizer.encode(teststring)
    print(f"Tokenized sentence: {tokenized_word}")
    print(f"Decoded sentence: {bpe_tokenizer.decode(tokenized_word)}")

    print(f"testing the saving functionality:")
    path = "testtokenizer.json"
    bpe_tokenizer.save(path=path)

    test_load = BPETokenizer.load(path)
    print(f"Reencoded sentence: {test_load.encode(teststring)}")
