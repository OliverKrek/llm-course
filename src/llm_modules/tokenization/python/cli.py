import argparse
from llm_modules.tokenization.python.trainer import BPETrainer
from llm_modules.tokenization.python.tokenizer import BPETokenizer
import time

def main() -> None: 
    parser = argparse.ArgumentParser(description="Train a BPE tokenizer.")
    parser.add_argument("--input", required=True, help="Path to text file (one sentence per line).")
    parser.add_argument("--train", type=bool, default=False)
    parser.add_argument("--vocab-size", type=int, default=8000)
    parser.add_argument("--output-prefix", required=True)
    args = parser.parse_args()


    # Print some administrative stuff
    print(f"Reading input file: {args.input}")
    print(f"Training tokenizer: {args.train}")
    if args.train:
        print(f"Training a vocabulary of: {args.vocab_size}")

    # Read corpus line by line
    with open(args.input, 'r') as f:
        corpus = []
        for line in f:
            corpus.append(line)
    print(f"Successfully read the input file. Length: {len(corpus)}")

    # TODO: train BPE
    tokenizer_train = BPETrainer(args.vocab_size)
    print(f"=== Starting training ===")
    start_time = time.time()
    merges, vocab = tokenizer_train.train_from_corpus(corpus=corpus)
    end_time = time.time()
    print(f"Finished training. Took {end_time - start_time} seconds.")
    
    # create and test the tokenizer
    tokenizer = BPETokenizer(vocab, merges)
    print(f"Test sentence: {corpus[10]}")
    tokenized_sentence = tokenizer.encode(corpus[10])
    print(f"Tokenized sentence: {tokenized_sentence}")
    decoded_sentence = tokenizer.decode(tokenized_sentence)
    print(f"Decoded sentence: {decoded_sentence}")
    
    path = "test_vocab.json"
    tokenizer.save(path)
    print(f"Saved data to: {path}")

if __name__ == "__main__":
    main()