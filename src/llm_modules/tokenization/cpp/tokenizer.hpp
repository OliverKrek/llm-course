// Tokenizer.hpp
#pragma once
#include <map>
#include <vector>
#include <string>

using Token = uint32_t;
using TokenPair = std::pair<Token, Token>;
constexpr Token EOS{256};
constexpr std::string_view EOS_STRING = "<EOS>";

class BPETrainer;

class Tokenizer {
public:
    Tokenizer();

    Tokenizer(std::map<TokenPair, Token> _merges, std::vector<Token> _vocab);

    Tokenizer(const std::string& fileName) { load(fileName); };

    // Copy constructor
    Tokenizer(const Tokenizer& other);

    std::vector<Token> encode(const std::string& text);

    std::string decode(const std::vector<Token>& tokens);

    void save(const std::string& filePath);

    void load(const std::string& filePath);

private:
    friend class BPETrainer;
    void _add_merge(TokenPair pair, Token id);
    void _merge(std::pair<TokenPair, Token> pair, std::vector<Token>& tokens);
    std::map<TokenPair, Token> merges;
    std::vector<uint8_t> vocab;
    std::vector<size_t> starts;

};