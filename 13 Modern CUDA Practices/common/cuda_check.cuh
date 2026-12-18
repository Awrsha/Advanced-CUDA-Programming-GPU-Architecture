#pragma once

#include <cerrno>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <limits>

#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                     \
    do {                                                                     \
        const cudaError_t status = (call);                                   \
        if (status != cudaSuccess) {                                         \
            std::fprintf(stderr, "%s:%d: %s failed: %s\n", __FILE__,        \
                         __LINE__, #call, cudaGetErrorString(status));        \
            std::exit(EXIT_FAILURE);                                         \
        }                                                                    \
    } while (0)

#define CUDA_CHECK_LAST() CUDA_CHECK(cudaGetLastError())

namespace cuda_examples {

inline std::size_t parse_element_count(
    int argc,
    char** argv,
    std::size_t default_count) {
    if (argc == 1) {
        return default_count;
    }
    if (argc != 2 || argv[1][0] == '-') {
        std::fprintf(stderr, "usage: %s [positive_element_count]\n", argv[0]);
        std::exit(EXIT_FAILURE);
    }

    errno = 0;
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(argv[1], &end, 10);
    if (errno != 0 || end == argv[1] || *end != '\0' || parsed == 0 ||
        parsed > std::numeric_limits<std::size_t>::max()) {
        std::fprintf(stderr, "invalid element count: %s\n", argv[1]);
        std::exit(EXIT_FAILURE);
    }
    return static_cast<std::size_t>(parsed);
}

inline std::size_t ceil_div(std::size_t value, std::size_t divisor) {
    return value / divisor + (value % divisor != 0);
}

}  // namespace cuda_examples
