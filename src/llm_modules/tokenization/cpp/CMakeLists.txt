cmake_minimum_required(VERSION 4.2)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

project(BPETokenizer)

add_executable(Tokenizer)

target_sources(Tokenizer
    PRIVATE
      trainer_main.cpp
      bpetrainer.cpp
      tokenizer.cpp
    
        
    PUBLIC
      FILE_SET token_headers
      TYPE HEADERS
      FILES
        bpetrainer.hpp
        tokenizer.hpp
)