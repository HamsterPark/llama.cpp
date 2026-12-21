#pragma once

// The distribution of one row of logits after top-k, top-p, min-p and the temperature, without an array of all the candidates:
// the weights are summed by blocks, and a draw looks at the elements of one block only.

#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#if defined(__x86_64__) && defined(__GNUC__)
#    include <immintrin.h>
#    define LOGITS_DRAW_AVX512
#endif

struct logits_draw {
    static constexpr int32_t BLOCK = 2048;

    const float * l     = nullptr;
    int32_t       n     = 0;
    int32_t       i_max = 0;    // the likeliest token, the first one if there are several
    float         l_max = 0.0f;
    float         scale = 1.0f; // 1/temperature
    double        sum   = 0.0;

    bool                          filtered = false;
    std::vector<double>           part; // no filter: the sum of the weights of each block
    std::vector<llama_token_data> kept; // filters: the tokens that are left, the likeliest first, p adds up to 1

    // false: the row is not usable (NaN, inf)
    bool init(const float * logits, int32_t n_vocab, float temp, int32_t top_k, float top_p, float min_p) {
        l = logits;
        n = n_vocab;

        l_max = max_of(l, n);
        if (n <= 0 || !std::isfinite(l_max)) {
            return false;
        }
        i_max = 0;
        while (i_max < n && l[i_max] != l_max) {
            ++i_max;
        }
        if (i_max == n) {
            return false;
        }

        filtered = false;
        kept.clear();
        part.clear();

        if (temp <= 0.0f) {
            return true; // only the likeliest token is asked for
        }

        // the filters come before the temperature
        if (top_k > 0) {
            take_top(std::min(top_k, n));
            filtered = true;
        }
        if (top_p < 1.0f) {
            double total = 0.0;
            if (filtered) {
                for (const auto & t : kept) {
                    total += std::exp(t.logit - l_max);
                }
                cut_top_p(total*top_p);
            } else {
                for (int32_t b = 0; b < n; b += BLOCK) {
                    total += weights(l + b, std::min(BLOCK, n - b), l_max, 1.0f, nullptr);
                }
                // the tail is only sorted if it is needed
                for (float d = 8.0f; ; d *= 2.0f) {
                    take_from(l_max - d);
                    if (cut_top_p(total*top_p) || d > 100.0f) {
                        break;
                    }
                }
            }
            filtered = true;
        }
        if (min_p > 0.0f) {
            const float l_min = l_max + logf(min_p);
            if (filtered) {
                size_t k = 1;
                while (k < kept.size() && kept[k].logit >= l_min) {
                    ++k;
                }
                kept.resize(k);
            } else {
                take_from(l_min);
            }
            filtered = true;
        }

        scale = 1.0f/temp;
        sum   = 0.0;

        if (filtered) {
            for (auto & t : kept) {
                t.p  = std::exp((t.logit - l_max)*scale);
                sum += t.p;
            }
            for (auto & t : kept) {
                t.p = (float) (t.p/sum);
            }
        } else {
            for (int32_t b = 0; b < n; b += BLOCK) {
                part.push_back(weights(l + b, std::min(BLOCK, n - b), l_max, scale, nullptr));
                sum += part.back();
            }
        }

        return std::isfinite(sum) && sum > 0.0;
    }

    // probability of a token
    double p(llama_token id) const {
        if (id < 0 || id >= n) {
            return 0.0;
        }
        return filtered ? p_in(kept, id) : weight(id)/sum;
    }

    // a token from this distribution, u in [0, 1)
    // with q: a token from norm(max(0, p - q)). LLAMA_TOKEN_NULL if there is nothing left
    llama_token draw(double u, const std::vector<llama_token_data> & q = {}) const {
        llama_token last = LLAMA_TOKEN_NULL; // in case that the rounding errors leave a rest

        if (filtered) {
            double total = 0.0;
            for (const auto & t : kept) {
                total += std::max(0.0, t.p - p_in(q, t.id));
            }
            double x = u*total;
            for (const auto & t : kept) {
                const double r = std::max(0.0, t.p - p_in(q, t.id));
                if (r > 0.0) {
                    last = t.id;
                    if (x < r) {
                        break;
                    }
                    x -= r;
                }
            }
            return last;
        }

        // the weights of one block without the tokens of q, they come first below
        float w[BLOCK];
        const auto load = [&](int32_t b) {
            const int32_t beg = b*BLOCK;
            const int32_t len = std::min(BLOCK, n - beg);
            weights(l + beg, len, l_max, scale, w);
            for (const auto & t : q) {
                if (t.id/BLOCK == b) {
                    w[t.id - beg] = 0.0f;
                }
            }
            return len;
        };

        std::vector<double> s = part;
        double r_q = 0.0;
        for (const auto & t : q) {
            if (t.id < 0 || t.id >= n) {
                continue;
            }
            r_q += std::max(0.0, weight(t.id)/sum - t.p);

            const int32_t len = load(t.id/BLOCK);
            s[t.id/BLOCK] = 0.0;
            for (int32_t i = 0; i < len; ++i) {
                s[t.id/BLOCK] += w[i];
            }
        }
        double s_rest = 0.0;
        for (const double x : s) {
            s_rest += x;
        }

        double x = u*(r_q + s_rest/sum);
        for (const auto & t : q) {
            const double r = std::max(0.0, weight(t.id)/sum - t.p);
            if (r > 0.0) {
                last = t.id;
                if (x < r) {
                    return last;
                }
                x -= r;
            }
        }
        x *= sum;

        // the block
        int32_t b_hit = -1;
        for (int32_t b = 0; b < (int32_t) s.size(); ++b) {
            if (s[b] > 0.0) {
                b_hit = b;
                if (x < s[b]) {
                    break;
                }
                x -= s[b];
            }
        }
        if (b_hit < 0) {
            return last;
        }

        // the token in the block, the sum of the block comes from floats: scale to the sum of the same weights in the loop, or a rest ends at the last token
        const int32_t len = load(b_hit);
        double s_hit = 0.0;
        for (int32_t i = 0; i < len; ++i) {
            s_hit += w[i];
        }
        x *= s_hit/s[b_hit];
        for (int32_t i = 0; i < len; ++i) {
            if (w[i] > 0.0f) {
                last = b_hit*BLOCK + i;
                if (x < w[i]) {
                    break;
                }
                x -= w[i];
            }
        }
        return last;
    }

private:
    double weight(llama_token id) const {
        return id >= 0 && id < n ? std::exp((l[id] - l_max)*scale) : 0.0f;
    }

    static double p_in(const std::vector<llama_token_data> & v, llama_token id) {
        for (const auto & t : v) {
            if (t.id == id) {
                return t.p;
            }
        }
        return 0.0;
    }

    static bool more(const llama_token_data & a, const llama_token_data & b) {
        return a.logit > b.logit;
    }

    // the k largest logits, the largest first
    void take_top(int32_t k) {
        kept.clear(); // a heap with the smallest one on top
        for (int32_t b = 0; b < n; b += BLOCK) {
            const int32_t e = std::min(n, b + BLOCK);
            if ((int32_t) kept.size() == k && max_of(l + b, e - b) <= kept.front().logit) {
                continue;
            }
            for (int32_t i = b; i < e; ++i) {
                if ((int32_t) kept.size() < k) {
                    kept.push_back({ i, l[i], 0.0f });
                    std::push_heap(kept.begin(), kept.end(), more);
                } else if (l[i] > kept.front().logit) {
                    std::pop_heap(kept.begin(), kept.end(), more);
                    kept.back() = { i, l[i], 0.0f };
                    std::push_heap(kept.begin(), kept.end(), more);
                }
            }
        }
        std::sort(kept.begin(), kept.end(), more);
    }

    // all the logits from l_min on, the largest first
    void take_from(float l_min) {
        kept.clear();
        for (int32_t b = 0; b < n; b += BLOCK) {
            const int32_t e = std::min(n, b + BLOCK);
            if (max_of(l + b, e - b) < l_min) {
                continue;
            }
            for (int32_t i = b; i < e; ++i) {
                if (l[i] >= l_min) {
                    kept.push_back({ i, l[i], 0.0f });
                }
            }
        }
        std::sort(kept.begin(), kept.end(), more);
    }

    // keep the first tokens that reach this weight together, false: they do not reach it
    bool cut_top_p(double w_min) {
        double cum = 0.0;
        for (size_t k = 0; k < kept.size(); ++k) {
            cum += std::exp(kept[k].logit - l_max);
            if (cum >= w_min) {
                kept.resize(k + 1);
                return true;
            }
        }
        return false;
    }

    static float max_of(const float * x, int32_t len) {
#ifdef LOGITS_DRAW_AVX512
        if (has_avx512()) {
            return max_avx512(x, len);
        }
#endif
        float m = -INFINITY;
        for (int32_t i = 0; i < len; ++i) {
            m = std::max(m, x[i]);
        }
        return m;
    }

    // sum of exp((x - x_max)*scale), the weights themselves go to w if it is given
    static double weights(const float * x, int32_t len, float x_max, float scale, float * w) {
#ifdef LOGITS_DRAW_AVX512
        if (has_avx512()) {
            return weights_avx512(x, len, x_max, scale, w);
        }
#endif
        double s = 0.0;
        for (int32_t i = 0; i < len; ++i) {
            const float e = std::exp((x[i] - x_max)*scale);
            s += e;
            if (w) {
                w[i] = e;
            }
        }
        return s;
    }

#ifdef LOGITS_DRAW_AVX512
    static bool has_avx512() {
        static const bool res = __builtin_cpu_supports("avx512f");
        return res;
    }

    __attribute__((target("avx512f"))) static float max_avx512(const float * x, int32_t len) {
        __m512  m = _mm512_set1_ps(-INFINITY);
        int32_t i = 0;
        for (; i + 16 <= len; i += 16) {
            m = _mm512_max_ps(m, _mm512_loadu_ps(x + i));
        }
        if (i < len) {
            const __mmask16 k = (__mmask16) ((1u << (len - i)) - 1);
            m = _mm512_mask_max_ps(m, k, m, _mm512_maskz_loadu_ps(k, x + i));
        }
        return _mm512_reduce_max_ps(m);
    }

    // the same polynomial as ggml_v_expf, only for x <= 0
    __attribute__((target("avx512f"))) static inline __m512 exp_avx512(__m512 x) {
        const __m512 r = _mm512_set1_ps(0x1.8p23f);
        const __m512 z = _mm512_fmadd_ps(x, _mm512_set1_ps(0x1.715476p+0f), r);
        const __m512 k = _mm512_sub_ps(z, r);
        const __m512 b = _mm512_fnmadd_ps(k, _mm512_set1_ps(0x1.7f7d1cp-20f), _mm512_fnmadd_ps(k, _mm512_set1_ps(0x1.62e4p-1f), x));
        const __m512 u = _mm512_mul_ps(b, b);
        const __m512 j = _mm512_fmadd_ps(
                _mm512_fmadd_ps(_mm512_fmadd_ps(_mm512_set1_ps(0x1.0e4020p-7f), b, _mm512_set1_ps(0x1.573e2ep-5f)), u,
                                _mm512_fmadd_ps(_mm512_set1_ps(0x1.555e66p-3f), b, _mm512_set1_ps(0x1.fffdb6p-2f))),
                u, _mm512_fmadd_ps(_mm512_set1_ps(0x1.ffffecp-1f), b, _mm512_set1_ps(1.0f)));
        // too small for a float (and -inf): 0
        return _mm512_maskz_scalef_ps(_mm512_cmp_ps_mask(k, _mm512_set1_ps(-192.0f), _CMP_GE_OQ), j, k);
    }

    __attribute__((target("avx512f"))) static double weights_avx512(const float * x, int32_t len, float x_max, float scale, float * w) {
        const __m512 vm = _mm512_set1_ps(x_max);
        const __m512 vs = _mm512_set1_ps(scale);
        __m512  s = _mm512_setzero_ps();
        int32_t i = 0;
        for (; i + 16 <= len; i += 16) {
            const __m512 e = exp_avx512(_mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(x + i), vm), vs));
            s = _mm512_add_ps(s, e);
            if (w) {
                _mm512_storeu_ps(w + i, e);
            }
        }
        if (i < len) {
            const __mmask16 k = (__mmask16) ((1u << (len - i)) - 1);
            const __m512 e = _mm512_maskz_mov_ps(k, exp_avx512(_mm512_mul_ps(_mm512_sub_ps(_mm512_maskz_loadu_ps(k, x + i), vm), vs)));
            s = _mm512_add_ps(s, e);
            if (w) {
                _mm512_mask_storeu_ps(w + i, k, e);
            }
        }
        return _mm512_reduce_add_ps(s);
    }
#endif
};
