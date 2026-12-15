#include "gemm_4bit_mma.cuh"
#include <cstdint>
#include <cstdio>
#include <climits>

int main() {
    std::uint64_t checked = 0, legacy_misaligned = 0;
    for (int rows = 0; rows < 16; ++rows) {
        for (int columns = 0; columns <= 257; ++columns) {
            for (int col = 0; col <= ((columns + 7) / 8) * 8 + 32; ++col) {
                const std::uint64_t byte_offset = 2ull * (std::uint64_t(rows) * columns + col);
                const bool expected = col < columns - 1 && byte_offset % alignof(std::uint32_t) == 0;
                const bool actual = mma_can_store_pair(rows, columns, col);
                if (actual != expected) {
                    std::printf("FAIL row=%d N=%d col=%d\n", rows, columns, col);
                    return 1;
                }
                if ((col & 1) == 0 && col + 1 < columns && byte_offset % alignof(std::uint32_t) != 0) ++legacy_misaligned;
                ++checked;
            }
        }
    }
    if (mma_can_store_pair(-1, 128, 0) || mma_can_store_pair(0, 0, 0) ||
        mma_can_store_pair(0, INT_MAX, INT_MAX) || mma_can_store_pair(0, 128, -1)) return 2;
    if (!legacy_misaligned) return 3;
    std::printf("PASS actual native header host/device helper: %llu address cases; legacy condition permits %llu misaligned pairs; 4 invalid-boundary controls pass. No GPU runtime executed.\n",
                (unsigned long long)checked, (unsigned long long)legacy_misaligned);
}
