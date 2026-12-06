// ReAdam: quantization of the effective update U_t (paper eq. 6 and 7), shared by the CUDA kernels and the CPU code so
// that both make identical decisions (up to logf/expf rounding differences between host and device math).
#pragma once

#include <cmath>
#include <cstdint>

#if defined(__CUDACC__)
#define READAM_HD __host__ __device__ __forceinline__
#else
#define READAM_HD inline
#endif

// rounding modes for U
#define READAM_ROUND_NEAREST 0    // nearest level, eq. 7 nudge toward zero in the decay regime (paper)
#define READAM_ROUND_PROB_NUDGE 1 // nearest level, eq. 7 nudge applied only with probability nudge_prob
#define READAM_ROUND_STOCHASTIC 2 // unbiased stochastic rounding between the two neighbouring levels, no nudge

// Philox-4x32-10 counter-based random number generator (Salmon et al., "Parallel random numbers: as easy as 1, 2, 3",
// SC 2011), the same algorithm as Random123's philox4x32 and curand's Philox4_32_10. Stateless: the output is a
// function of (key, counter) only, so it needs no stored state and is identical on host and device.
#define READAM_PHILOX_M0 0xD2511F53U
#define READAM_PHILOX_M1 0xCD9E8D57U
#define READAM_PHILOX_W0 0x9E3779B9U
#define READAM_PHILOX_W1 0xBB67AE85U

READAM_HD void readam_philox4x32_10(uint32_t ctr[4], uint32_t k0, uint32_t k1) {
#if defined(__CUDACC__)
#pragma unroll
#endif
    for (int round = 0; round < 10; ++round) {
        if (round > 0) {
            k0 += READAM_PHILOX_W0;
            k1 += READAM_PHILOX_W1;
        }
        const uint64_t p0 = (uint64_t)READAM_PHILOX_M0 * ctr[0];
        const uint64_t p1 = (uint64_t)READAM_PHILOX_M1 * ctr[2];
        const uint32_t hi0 = (uint32_t)(p0 >> 32), lo0 = (uint32_t)p0;
        const uint32_t hi1 = (uint32_t)(p1 >> 32), lo1 = (uint32_t)p1;
        const uint32_t c1 = ctr[1], c3 = ctr[3];
        ctr[0] = hi1 ^ c1 ^ k0;
        ctr[1] = lo1;
        ctr[2] = hi0 ^ c3 ^ k1;
        ctr[3] = lo0;
    }
}

// uniform random number in [0, 1) for element `idx`, laid out like Flash Attention's dropout:
// key = 64-bit seed, counter = (64-bit offset, 64-bit subsequence = flat element index).
// seed and offset come from PyTorch's Philox generator (see readam.py), so torch.manual_seed controls the rounding.
READAM_HD float readam_uniform(unsigned long long seed, unsigned long long offset, long long idx) {
    const unsigned long long sub = (unsigned long long)idx;
    uint32_t ctr[4] = {(uint32_t)offset, (uint32_t)(offset >> 32), (uint32_t)sub, (uint32_t)(sub >> 32)};
    readam_philox4x32_10(ctr, (uint32_t)seed, (uint32_t)(seed >> 32));
    return (float)(ctr[0] >> 8) * (1.0f / 16777216.0f);
}

// magnitude of level `mag_id` (eq. 6): ids [0, N-1] log-spaced in [eps, 0.1], ids [N, 2N-1] linear in (0.1, 1]
READAM_HD float readam_level_rt(int mag_id, int bits, float eps) {
    const int N = 1 << (bits - 2);
    if (mag_id < N) {
        if (N == 1)
            return eps;
        return expf(logf(eps) + ((float)mag_id / (N - 1)) * (logf(0.1f) - logf(eps)));
    }
    return 0.1f + 0.9f * (float)(mag_id - N + 1) / N;
}

// quantize one value of U to its `bits`-bit code (sign bit | magnitude id).
//   rounding = READAM_ROUND_NEAREST    : nearest level (log space below 0.1), nudge if in_decay      (paper)
//   rounding = READAM_ROUND_PROB_NUDGE : nearest level, nudge if in_decay and u < nudge_prob
//   rounding = READAM_ROUND_STOCHASTIC : up to the upper neighbour with probability (|v| - lo) / (hi - lo), else down;
//                                        unbiased in value, in_decay is ignored
// u is a uniform random number in [0, 1) (unused for READAM_ROUND_NEAREST).
READAM_HD unsigned char
    readam_quantize_one(float val, bool in_decay, int bits, float eps, int rounding, float nudge_prob, float u) {
    const int N = 1 << (bits - 2);
    const int SIGN_BIT = 1 << (bits - 1);
    const bool is_negative = val < 0.0f;
    const float mag = fminf(fmaxf(fabsf(val), eps), 1.0f); // clamp magnitude to [eps, 1]

    int mag_id;
    if (rounding == READAM_ROUND_STOCHASTIC) {
        int lo;
        if (N == 1) {
            lo = 0; // 2-bit: levels {eps, 1}
        } else if (mag <= 0.1f) {
            const float t = (logf(mag) - logf(eps)) / (logf(0.1f) - logf(eps)) * (N - 1);
            lo = (int)floorf(t);
            lo = lo < 0 ? 0 : (lo > N - 1 ? N - 1 : lo);
        } else {
            int m = (int)floorf((mag - 0.1f) * (N / 0.9f));
            m = m < 0 ? 0 : (m > N ? N : m);
            lo = N - 1 + m;
        }
        const int hi = lo + 1 < 2 * N ? lo + 1 : lo;
        const float v_lo = readam_level_rt(lo, bits, eps);
        const float v_hi = readam_level_rt(hi, bits, eps);
        float p_up = hi > lo ? (mag - v_lo) / (v_hi - v_lo) : 0.0f;
        p_up = p_up < 0.0f ? 0.0f : (p_up > 1.0f ? 1.0f : p_up); // guards float rounding at level boundaries
        mag_id = (u < p_up) ? hi : lo;
    } else {
        if (N == 1) {
            mag_id = mag > 0.5f ? 1 : 0; // 2-bit: nearest of {eps, 1}
        } else if (mag <= 0.1f) {
            // log region: round in log space to one of the N levels in [eps, 0.1]
            const float t = (logf(mag) - logf(eps)) / (logf(0.1f) - logf(eps));
            const int r = (int)roundf(t * (N - 1));
            mag_id = r < N - 1 ? r : N - 1;
        } else {
            // linear region: m = 0 is 0.1 (the top log level, id N-1), m = 1..N are ids N..2N-1
            const int m = (int)roundf((mag - 0.1f) * (N / 0.9f));
            mag_id = N - 1 + (m < N ? m : N);
        }
        // decay regime (paper eq. 7): one level toward zero, always or with probability nudge_prob
        const bool nudge = in_decay && mag_id > 0 && (rounding == READAM_ROUND_NEAREST || u < nudge_prob);
        if (nudge)
            mag_id -= 1;
    }

    unsigned char code = (unsigned char)mag_id;
    if (is_negative)
        code |= SIGN_BIT;
    return code;
}
