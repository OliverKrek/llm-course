#include <string>
#include "bpetrainer.hpp"
#include "tokenizer.hpp"
#include <iostream>
#include <stdint.h>
#include <algorithm>
/*
General logic process
1. encode the string into bytes.
2. find the most occuring pair
3. merge and replace
*/


int main(){
    std::string filePath = "./data/shakespeare.txt";
    Tokenizer tokenizer = Tokenizer();
    
    BPETrainer trainer = BPETrainer(350, 2, tokenizer);

    std::vector<std::string> word_list = trainer.load_and_preprocess(filePath);
    std::cout << "File contains a total of: " << word_list.size() << std::endl;

    std::string test_string = "A wonderful test this is. Kingly in virtue.";

    trainer.train();

    std::vector<Token> encoded_test = tokenizer.encode(test_string);
    std::cout << "Encoded string after training: " << std::endl;
    for (int i{0}; i < encoded_test.size(); i++) {
        std::cout << encoded_test[i] << " ";
    }
    std::cout << std::endl;

    std::string decoded_string = tokenizer.decode(encoded_test);

    std::cout << "Decoded string: " << decoded_string << std::endl;

   
    std::string output_file = "./data/tokenizer";
    tokenizer.save(output_file);

    //tokenizer.load(output_file);

    return 0;
};