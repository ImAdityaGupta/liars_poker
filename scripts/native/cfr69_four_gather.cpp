#include <cstdint>
#include <omp.h>
// Exact byte copy of the two float16 baseline columns, packed by leaf index.
extern "C" void cfr69_gather_baselines(const uint32_t* source,
    const int64_t* indices, uint32_t* output, int64_t count, int threads) {
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int64_t i=0; i<count; ++i) output[i] = source[indices[i]];
}
