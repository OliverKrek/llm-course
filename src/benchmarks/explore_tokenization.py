from transformers import AutoTokenizer
from llm_modules.tokenization.python.baseline import whitespace_tokenization, regex_tokenize

TEXTS = [
    "I love tokenization - especially BPE and byte-level tricks!",
    "春來發幾枝?",
    "def foo(x: int) -> int: return x * x"
]

MODELS = [
    "gpt2",
    "bert-base-uncased",
    "xlm-roberta-base"
]

def main() -> None:
    # TODO: 
    # - print bsaeline tokenizations for each TEXT
    # - for each HF model, load tokenizer and print tokens + ids
    for text in TEXTS:
        print(f"Whitespace tokenizer: {whitespace_tokenization(text)}")
        print(f"Regex tokenizer: {regex_tokenize(text)}")

if __name__ == "__main__":
    main()