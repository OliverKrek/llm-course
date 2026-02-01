# LLM-Topics

The following repo contains code and documentation on topics related to AI and LLMs in particular. This is structured
as a monorepo. All code is contained within the subrepo 'src'. Currently there are two directories: 'benchmarks' and 'llm_modules'.
Code is in either Python, C++, or CUDA with a clear focus being on C++ and CUDA. Code is compiled using cmake.

## Tokenization

The first module looks at tokenization as entry point for LLMs. There is a python implementation that uses a linked list implementation (via dicts) to speed up the process. Second, there is a C++ implementation that uses a clean combination of `uint8_t` vectors to reduce the memory footprint and speed up computations.