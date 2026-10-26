#include <cstdint>
#include <omp.h>

// All sources are CPU resident. float16 values are copied as uint16_t bits.
// Columns: B, J, exact P1 CALL, then compact frozen responders.
extern "C" int64_t cfr69_four_lookup(
    const uint16_t* dense, const uint8_t* present, const int16_t* pairs,
    const uint8_t* last, const uint8_t* truth, int64_t publics, int hands,
    int pair_count, int extra_count, const uintptr_t* offsets_ptr,
    const uintptr_t* masks_ptr, const uintptr_t* values_ptr,
    const int64_t* indices, const int32_t* selected, uint16_t* result,
    int64_t count, int threads, int dense_columns) {
    int64_t errors = 0;
    const int width = extra_count + dense_columns + 1;
    #pragma omp parallel for num_threads(threads) schedule(static) reduction(+:errors)
    for (int64_t i=0; i<count; ++i) {
        const int64_t q = indices[i];
        if (q < 0 || q >= publics * pair_count) { ++errors; continue; }
        const int64_t p = q / pair_count;
        const int pair = q % pair_count;
        const int h0 = pairs[2*pair], h1 = pairs[2*pair+1];
        const uint16_t call = truth[(int64_t(last[p])*hands+h0)*hands+h1] ? 0xbc00 : 0x3c00;
        const int begin = selected ? selected[i] : 0;
        const int end = selected ? begin+1 : width;
        if (begin < 0 || end > width) { ++errors; continue; }
        for (int col=begin; col<end; ++col) {
            uint16_t value = call;
            if (col < dense_columns) {
                if (!(present[p] & (1 << col))) { ++errors; continue; }
                value = dense[q*dense_columns+col];
            } else if (col > dense_columns) {
                const int x=col-dense_columns-1;
                const int64_t* offsets = reinterpret_cast<const int64_t*>(offsets_ptr[x]);
                const uint64_t* masks = reinterpret_cast<const uint64_t*>(masks_ptr[x]);
                const uint16_t* values = reinterpret_cast<const uint16_t*>(values_ptr[x]);
                if (offsets[p] < 0) { ++errors; continue; }
                const int word = h0/64, bit = h0%64;
                const uint64_t mask = masks[p*2+word];
                if (mask & (uint64_t(1) << bit)) {
                    int rank = __builtin_popcountll(mask & ((uint64_t(1) << bit)-1));
                    if (word) rank += __builtin_popcountll(masks[p*2]);
                    value = values[(offsets[p]+rank)*hands+h1];
                }
            }
            result[selected ? i : i*width+col] = value;
        }
    }
    return errors;
}
