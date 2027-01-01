// Portable C++ CPU reference kernel matching `kernel.cu` for host benchmarking
// and multi-language `AegraphLang::Cpp` lifting.

#include <cstdint>
#include <iostream>
#include <vector>

uint64_t bitmask_reduce_cpu(const uint64_t* masks, uint32_t n, uint32_t stride) {
    uint64_t acc = 0ULL;
    for (uint32_t i = 0; i < n; i++) {
        uint64_t low_mask = (1ULL << 6) - 1ULL;
        uint64_t base = masks[i];
        for (uint32_t k = 0; k < 4; k++) {
            uint64_t step = (base * 2ULL) ^ ((i + stride) % 4);
            uint64_t masked = step & low_mask;
            acc += masked;
        }
    }
    return acc;
}

int main() {
    uint32_t stride = 0;
    if (!(std::cin >> stride)) {
        std::cout << 0 << "\n";
        return 0;
    }
    std::vector<uint64_t> masks;
    uint64_t v = 0;
    while (std::cin >> v) {
        masks.push_back(v);
    }
    std::cout << bitmask_reduce_cpu(masks.data(), static_cast<uint32_t>(masks.size()), stride)
              << "\n";
    return 0;
}
