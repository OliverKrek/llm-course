// bpetrainer.hpp
#pragma once

#include <string>
#include <vector>
#include <map>
#include <unordered_map>
#include "tokenizer.hpp"

// Token has function
struct TokenPairHash {
    std::size_t operator()(const TokenPair& p) const {
        //return std::hash<int>{}(p.first) ^ (std::hash<int>{}(p.second) << 1);
        return (static_cast<std::size_t>(p.first) << 32) | p.second;
    }
};

// Trainer class
class BPETrainer {
public:
    BPETrainer(int _vocab_size, int _min_frequency, Tokenizer& _tokenizer) : 
        tokenizer(_tokenizer), min_frequency(_min_frequency), vocab_size(_vocab_size) {}

    std::vector<std::string> load_and_preprocess(const std::string& fileName, std::string regex_pattern = R"( ?\w+|[^\w\s]|\s+)");
    int token_length();
    void train();
    
    Tokenizer& tokenizer;
    std::unordered_map<TokenPair, size_t, TokenPairHash> frequencies;

private:
    void stats();

    int vocab_size = 2;
    int min_frequency = 2;

    std::vector<std::vector<uint8_t>> token_list;
    std::vector<Token> tokens;
};


