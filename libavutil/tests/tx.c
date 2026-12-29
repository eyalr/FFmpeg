/*
 * This file is part of FFmpeg.
 *
 * FFmpeg is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * FFmpeg is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with FFmpeg; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA
 */

#include <math.h>
#include <stdint.h>

#include "libavutil/avassert.h"
#include "libavutil/mathematics.h"
#include "libavutil/mem.h"
#include "libavutil/tx.h"

/* Shifted complex impulses have a known spectrum in either direction.
 * Include both input endpoints to exercise the Bluestein kernel endpoints.
 * Mixed lengths also check strided output into PFA subtransforms. */
#define CHECK_FFT(NAME, TYPE, COMPLEX, TOL)                                    \
static void NAME(int len, int inv, uint64_t flags)                             \
{                                                                             \
    AVTXContext *ctx = NULL;                                                  \
    av_tx_fn fn;                                                              \
    COMPLEX *src = av_calloc(len + 1, sizeof(*src));                           \
    COMPLEX *dst = av_calloc(len + 1, sizeof(*dst));                           \
    COMPLEX *in, *out;                                                        \
    const int offset = !!(flags & AV_TX_UNALIGNED);                            \
    const double angle = (inv ? 2.0 : -2.0) * M_PI / len;                     \
                                                                              \
    av_assert0(src && dst);                                                   \
    in = src + offset;                                                        \
    out = (flags & AV_TX_INPLACE) ? in : dst + offset;                         \
    in[0] = (COMPLEX) { 0.125, -0.25 };                                       \
    in[2] = (COMPLEX) { 0.5, -0.25 };                                         \
    in[len - 3] = (COMPLEX) { -0.25, 0.75 };                                  \
    in[len - 1] = (COMPLEX) { 0.25, 0.125 };                                  \
                                                                              \
    av_assert0(av_tx_init(&ctx, &fn, TYPE, inv, len, NULL, flags) == 0);      \
    fn(ctx, out, in, sizeof(*in));                                            \
    for (int k = 0; k < len; k++) {                                           \
        const double a = 2*k*angle, b = -3*k*angle, c = -k*angle;             \
        const double re = 0.125 + 0.5*cos(a) + 0.25*sin(a)                    \
                        - 0.25*cos(b) - 0.75*sin(b)                           \
                        + 0.25*cos(c) - 0.125*sin(c);                         \
        const double im = -0.25 + 0.5*sin(a) - 0.25*cos(a)                    \
                        - 0.25*sin(b) + 0.75*cos(b)                           \
                        + 0.25*sin(c) + 0.125*cos(c);                         \
        av_assert0(fabs(out[k].re - re) < TOL && fabs(out[k].im - im) < TOL); \
    }                                                                         \
                                                                              \
    av_tx_uninit(&ctx);                                                        \
    av_free(src);                                                             \
    av_free(dst);                                                             \
}

CHECK_FFT(check_float, AV_TX_FLOAT_FFT, AVComplexFloat, 3e-6)
CHECK_FFT(check_double, AV_TX_DOUBLE_FFT, AVComplexDouble, 1e-11)

/* Use exactly representable inputs with a small DC residual relative to
 * the cancellation terms. Exercise both the direct leaf and PFA. */
#define CHECK_DC(NAME, TYPE, SAMPLE, COMPLEX, POWER)                           \
static void NAME(int len, int inv)                                             \
{                                                                             \
    AVTXContext *ctx = NULL;                                                   \
    av_tx_fn fn;                                                               \
    COMPLEX *samples = av_malloc_array(len, sizeof(*samples));                 \
    const SAMPLE magnitude = ldexp(1.0, POWER);                                \
                                                                              \
    av_assert0(samples);                                                       \
    for (int i = 0; i < len; i++) {                                            \
        const SAMPLE v = i < (len & ~1) ? (i & 1 ? -magnitude : magnitude) : 0; \
        samples[i] = (COMPLEX) { v, -v };                                      \
    }                                                                         \
    samples[len - 1].re += 1;                                                  \
    samples[len - 1].im -= 2;                                                  \
    av_assert0(av_tx_init(&ctx, &fn, TYPE, inv, len, NULL, AV_TX_INPLACE) == 0);  \
    fn(ctx, samples, samples, sizeof(*samples));                               \
    av_assert0(samples[0].re == 1 && samples[0].im == -2);                      \
    av_tx_uninit(&ctx);                                                        \
    av_free(samples);                                                         \
}

CHECK_DC(check_dc_float, AV_TX_FLOAT_FFT, float, AVComplexFloat, 14)
CHECK_DC(check_dc_double, AV_TX_DOUBLE_FFT, double, AVComplexDouble, 43)

/* Check each possible number of remaining bin pairs, including in-place use. */
static void check_rdft(int len, uint64_t flags)
{
    AVTXContext *ctx = NULL;
    av_tx_fn fn;
    const float scale = 0.5f, inv_scale = 2.0f / len;
    const int offset = !!(flags & AV_TX_UNALIGNED);
    float *src = av_calloc(len + 3, sizeof(*src));
    float *dst = av_calloc(len + 3, sizeof(*dst));
    float *in, *out;

    av_assert0(src && dst);
    in = src + offset;
    out = (flags & AV_TX_INPLACE) ? in : dst + offset;
    in[3] = 1.0f;
    av_assert0(av_tx_init(&ctx, &fn, AV_TX_FLOAT_RDFT, 0, len, &scale, flags) == 0);
    fn(ctx, out, in, sizeof(float));
    for (int i = 0; i <= len / 2; i++) {
        const double angle = -6.0 * M_PI * i / len;
        av_assert0(fabs(out[2*i    ] - scale * cos(angle)) < 1e-5);
        av_assert0(fabs(out[2*i + 1] - scale * sin(angle)) < 1e-5);
    }
    av_tx_uninit(&ctx);

    av_assert0(av_tx_init(&ctx, &fn, AV_TX_FLOAT_RDFT, 1, len, &inv_scale, flags) == 0);
    fn(ctx, in, out, sizeof(float));
    for (int i = 0; i < len; i++)
        av_assert0(fabs(in[i] - (i == 3)) < 1e-5);
    av_tx_uninit(&ctx);
    av_free(src);
    av_free(dst);
}

int main(void)
{
    const int lengths[] = {
        257, 361, 449, 513, 514, 577, 641, 683, 769, 898, 1021, 1025,
        1153, 1154, 1279, 1282, 1366, 1538, 1601, 2042, 2306, 3202, 4097,
    };
    const int rdft_lengths[] = { 28, 32, 36, 40, 44, 256, 480, 1024 };
    const uint64_t flags[] = { 0, AV_TX_UNALIGNED, AV_TX_INPLACE,
                               AV_TX_UNALIGNED | AV_TX_INPLACE };

    for (int i = 0; i < FF_ARRAY_ELEMS(rdft_lengths); i++)
        for (int j = 0; j < FF_ARRAY_ELEMS(flags); j++)
            check_rdft(rdft_lengths[i], flags[j]);

    for (int i = 0; i < FF_ARRAY_ELEMS(lengths); i++)
        for (int j = 0; j < FF_ARRAY_ELEMS(flags); j++)
            for (int inv = 0; inv < 2; inv++) {
                check_float(lengths[i], inv, flags[j]);
                check_double(lengths[i], inv, flags[j]);
            }

    for (int inv = 0; inv < 2; inv++) {
        check_dc_float(257, inv);
        check_dc_float(514, inv);
        check_dc_double(257, inv);
        check_dc_double(514, inv);
        check_dc_float(577, inv);
        check_dc_float(1154, inv);
        check_dc_double(577, inv);
        check_dc_double(1154, inv);
    }

    return 0;
}
