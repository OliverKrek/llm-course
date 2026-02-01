// bpetrainer.cpp
#include "bpetrainer.hpp"
#include <fstream>
#include <sstream>
#include <iostream>
#include <regex>
#include <vector>

// inside a class object
std::vector<std::string> BPETrainer::load_and_preprocess(const std::string& fileName, std::string regex_pattern) {
    //specify the regex    
    static const std::regex word_regex(regex_pattern);

    std::ifstream file(fileName);

    std::string line;
    std::vector<std::string> word_list;

    if (file.is_open()) {
        while (getline(file, line)) {
            auto words_begin = std::sregex_iterator(line.begin(), line.end(), word_regex);
            auto words_end = std::sregex_iterator();
            for (std::sregex_iterator i = words_begin; i != words_end; i++) {
                word_list.emplace_back(i->str());
            }
        }
        file.close();
    } else {
        std::cerr << "Unable to open file!" << std::endl;
    }

    // Encode the text into a list of tokens
    for (const std::string& word : word_list) {
        std::vector<uint8_t> bytes(word.begin(), word.end());
        for(uint8_t b: bytes) {
            tokens.emplace_back(static_cast<Token>(b));
        }
        tokens.emplace_back(EOS);
    }

    return word_list;
}

int BPETrainer::token_length() {
    return tokens.size();
}

void BPETrainer::stats() {
    frequencies.clear();
    for (size_t i{0}; i < tokens.size(); ++i) {
        if (tokens[i] == EOS) {
            continue;
        }
        if (i+1 < tokens.size() && tokens[i+1] != EOS) {
            frequencies[TokenPair{tokens[i], tokens[i+1]}]++;
        }
    }
}

void BPETrainer::train() {
    // Loop over amount of merges
    int nr_of_merges = vocab_size - 256;
    Token new_id{257};

    for (int i{0}; i < nr_of_merges; ++i){       
        stats();

        if (frequencies.empty()) break;

        // find the maximum occurrence
        auto it = std::max_element(
            frequencies.begin(),
            frequencies.end(),
            [](const auto& a, const auto& b) {
                return a.second < b.second;
            });
        TokenPair best_pair = it->first;
        
        tokenizer._add_merge(best_pair, new_id);

        size_t best_count = it->second;
        
        std::cout << "max element is: (" << (it->first).first << "," << (it->first).second << ")" << std::endl;
        std::cout << "Count is: " << it->second << std::endl;
        
        tokenizer._merge(std::pair<TokenPair, Token>(best_pair, new_id), tokens);
        new_id++;
    }
} 