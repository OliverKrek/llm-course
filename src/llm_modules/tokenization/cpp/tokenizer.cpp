// tokenizer.cpp
#include <unordered_map>
#include <map>
#include <vector>
#include <string>
#include <numeric>
#include <fstream>
#include <iostream>
#include <filesystem>
#include <cstdio>

#include "tokenizer.hpp"

// Default constructor uses a standard 255 vocabulary with no merges
Tokenizer::Tokenizer() {
    vocab.resize(256);
    std::iota(vocab.begin(), vocab.end(), 0);

    starts.resize(257);
    std::iota(starts.begin(), starts.end(), 0);

    // Add the EOS token
    vocab.insert(vocab.end(), EOS_STRING.begin(), EOS_STRING.end());

    starts.emplace_back(vocab.size());
}

Tokenizer::Tokenizer(const Tokenizer& other){
    // copy the vectors
    vocab = other.vocab;
    starts = other.starts;
    merges = other.merges;
}

std::vector<Token> Tokenizer::encode(const std::string& text) {
    std::vector<Token> tokens(text.begin(), text.end());
    for (const auto& p: merges){
        _merge(p, tokens);
    }
    return tokens;
}

std::string Tokenizer::decode(const std::vector<Token>& tokens) {
    // Pre-allocation for performance
    size_t total_length{0};
    for (Token t : tokens){
        total_length += (starts[t + 1] - starts[t]);
    }
    std::vector<uint8_t> output;
    output.reserve(total_length);

    for (Token t : tokens){
        output.insert(output.end(),
                      vocab.begin() + starts[t],
                      vocab.begin() + starts[t+1]);
    }

    return std::string(output.begin(), output.end());
}

void Tokenizer::_add_merge(TokenPair pair, Token id){
    merges[pair] = id;
    // Get the bytes for the first part of the pair
    auto first_start = vocab.begin() + starts[pair.first];
    auto first_end = vocab.begin() + starts[pair.first + 1];

    auto second_start = vocab.begin() + starts[pair.second];
    auto second_end = vocab.begin() + starts[pair.second + 1];

    vocab.insert(vocab.end(), first_start, first_end);
    vocab.insert(vocab.end(), second_start, second_end);

    starts.push_back(vocab.size());
}

void Tokenizer::_merge(std::pair<TokenPair, Token> pair, std::vector<Token>& tokens){
    size_t outer{0};
    size_t inner{0};

    size_t n{tokens.size()};
    while (outer < n){
        if (outer == n - 1){
            tokens[inner++] = tokens[outer++];
            break;
        }
        if (TokenPair(tokens[outer], tokens[outer+1]) == pair.first){
            tokens[inner++] = pair.second;
            outer += 2;
        } else {
            tokens[inner++] = tokens[outer++];
        }
    }
    tokens.erase(tokens.begin() + inner, tokens.end()); 
}
// ------------------- Save & Load -------------------
void Tokenizer::save(const std::string& filePath) {
    std::string tempPath = filePath + ".tmp";

    {
        std::ofstream os(filePath, std::ios::binary);

        if (!os){
            throw std::runtime_error("Could not open file: " + filePath);
        }

        // Enable exceptions on the stream so no permanent checking of the bits
        os.exceptions(std::ios::failbit | std::ios::badbit);

        try {
            size_t vocab_size = vocab.size();
            size_t starts_size = starts.size();
            size_t merges_size = merges.size();

            std::string header = "tokenizer v0.1";
            size_t header_len = header.size();

            os.write(reinterpret_cast<const char*>(&header_len), sizeof(size_t));
            os.write(reinterpret_cast<const char*>(header.data()), header.size());
            os.write(reinterpret_cast<const char*>(&vocab_size), sizeof(size_t));
            os.write(reinterpret_cast<const char*>(&starts_size), sizeof(size_t));
            os.write(reinterpret_cast<const char*>(&merges_size), sizeof(size_t));

            os.write(reinterpret_cast<const char*>(vocab.data()), sizeof(uint8_t) * vocab_size);
            os.write(reinterpret_cast<const char*>(starts.data()), sizeof(size_t) * starts_size);

            for (const auto& [pair, result]: merges){
                os.write(reinterpret_cast<const char*>(&pair.first), sizeof(Token));
                os.write(reinterpret_cast<const char*>(&pair.second), sizeof(Token));
                os.write(reinterpret_cast<const char*>(&result), sizeof(Token));
            }

            os.close();
        } catch (const std::ios_base::failure& e) {
            os.close();
            std::filesystem::remove(tempPath);
            throw std::runtime_error("Disk write failed: " + std::string(e.what()));
        }
    }

    std::filesystem::rename(tempPath, filePath);
}

void Tokenizer::load(const std::string& filePath) {
    std::ifstream is(filePath, std::ios::binary);

    if (!is){
        throw std::runtime_error("Could not open file: " + filePath);
    }

    // We use temporary vectors and maps to make sure data is copied properly
    std::vector<uint8_t> vocab_tmp;
    std::vector<size_t> starts_tmp;
    std::map<TokenPair, Token> merges_tmp;

    // Enable exceptions for the input stream to have proper error handling
    is.exceptions(std::ios::failbit | std::ios::badbit);

    try {
        size_t header_size;
        is.read(reinterpret_cast<char*>(&header_size), sizeof(header_size));
        std::string header;
        header.resize(header_size);
        is.read(reinterpret_cast<char*>(&header[0]), header_size);
        std::cout << header << std::endl;

        // read the sizes of the data structures
        size_t vocab_size;
        size_t starts_size;
        size_t merges_size;

        is.read(reinterpret_cast<char*>(&vocab_size), sizeof(size_t));
        is.read(reinterpret_cast<char*>(&starts_size), sizeof(size_t));
        is.read(reinterpret_cast<char*>(&merges_size), sizeof(size_t));

        vocab_tmp.resize(vocab_size );
        starts_tmp.resize(starts_size);
        
        is.read(reinterpret_cast<char*>(vocab_tmp.data()), sizeof(uint8_t) * vocab_size);
        is.read(reinterpret_cast<char*>(starts_tmp.data()), sizeof(size_t) * starts_size); 

        Token id1;
        Token id2;
        Token id3;
        for (size_t i{0}; i < merges_size; i++) {
            is.read(reinterpret_cast<char*>(&id1), sizeof(Token));
            is.read(reinterpret_cast<char*>(&id2), sizeof(Token));
            is.read(reinterpret_cast<char*>(&id3), sizeof(Token));

            merges_tmp[{id1,id2}] = id3;        
        }

        // Check if file is empty
        if (is.peek() != std::ifstream::traits_type::eof()){
            std::cout << "Warning: File contains trailing unexpected data!" << std::endl;
        }

    } catch (const std::ios_base::failure& e) {
        throw std::runtime_error("Disk read failed: " + std::string(e.what()));
    }

    // Move the tmp data to the appropriate interal variable
    vocab = std::move(vocab_tmp);
    starts = std::move(starts_tmp);
    merges = std::move(merges_tmp);
}