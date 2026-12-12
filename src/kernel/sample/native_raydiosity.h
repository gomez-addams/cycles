/* SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "util/math.h"

CCL_NAMESPACE_BEGIN

/* The reference QMC sampler uses Faure-scrambled Halton offsets at the first 128 primes.
 * The sample sequence within a gather uses base two and base three. */
ccl_inline_constant uint native_raydiosity_qmc_primes[128] = {
    2,   3,   5,   7,   11,  13,  17,  19,  23,  29,  31,  37,  41,  43,  47,  53,
    59,  61,  67,  71,  73,  79,  83,  89,  97,  101, 103, 107, 109, 113, 127, 131,
    137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193, 197, 199, 211, 223,
    227, 229, 233, 239, 241, 251, 257, 263, 269, 271, 277, 281, 283, 293, 307, 311,
    313, 317, 331, 337, 347, 349, 353, 359, 367, 373, 379, 383, 389, 397, 401, 409,
    419, 421, 431, 433, 439, 443, 449, 457, 461, 463, 467, 479, 487, 491, 499, 503,
    509, 521, 523, 541, 547, 557, 563, 569, 571, 577, 587, 593, 599, 601, 607, 613,
    617, 619, 631, 641, 643, 647, 653, 659, 661, 673, 677, 683, 691, 701, 709, 719,
};

/* The Apple Silicon native fast root uses the 6-bit mantissa lookup from
 * SfFastMath.cpp, MakeInverseSqrtLookupTable. */
ccl_inline_constant uchar native_raydiosity_root_seed[128] = {
    106, 103, 100, 98,  95,  92,  90,  87,  85,  83,  80,  78,  76,  74,  72,  70,
    68,  66,  64,  62,  60,  58,  56,  54,  52,  51,  49,  47,  46,  44,  42,  41,
    39,  38,  36,  35,  33,  32,  31,  29,  28,  26,  25,  24,  22,  21,  20,  19,
    17,  16,  15,  14,  13,  12,  10,  9,   8,   7,   6,   5,   4,   3,   2,   1,
    255, 252, 248, 244, 240, 237, 233, 230, 226, 223, 220, 217, 214, 211, 208, 205,
    202, 199, 196, 193, 191, 188, 185, 183, 180, 178, 176, 173, 171, 168, 166, 164,
    162, 160, 158, 155, 153, 151, 149, 147, 145, 143, 142, 140, 138, 136, 134, 133,
    131, 129, 127, 126, 124, 122, 121, 119, 118, 116, 115, 113, 112, 110, 109, 107,
};

ccl_device_inline uint native_raydiosity_primary_seed(const uint x,
                                                       const uint y,
                                                       const uint oversampling)
{
  /* SfRayTracer.cpp, SrGetSeedForPrimaryRay. x and y are native raster coordinates. */
  const uint odd_oversampling = oversampling | 1u;
  const uint raster_x = ((x + 1u) * odd_oversampling) & 0x7fffu;
  const uint raster_y = ((y + 1u) * odd_oversampling) & 0x7fffu;
  return (raster_x << 15) | (reverse_integer_bits(raster_y) >> 17);
}

ccl_device uint native_raydiosity_faure_digit(uint base, uint digit)
{
  /* Evaluate the same recurrence as SrInitializeQMC without per-device lookup
   * storage. The largest supported prime, 719, takes at most 15 reductions. */
  uint steps[16];
  uint depth = 0;
  /* Bases two and three have the identity permutation. */
  while (base > 3u) {
    const uint midpoint = base >> 1;
    if ((base & 1u) != 0u) {
      if (digit == midpoint) {
        break;
      }
      steps[depth++] = midpoint;
      digit -= uint(digit > midpoint);
      base--;
    }
    else {
      const bool upper = digit >= midpoint;
      /* Zero and one encode the two branches of the even recurrence. */
      steps[depth++] = uint(upper);
      digit -= upper ? midpoint : 0u;
      base = midpoint;
    }
  }
  while (depth > 0u) {
    const uint step = steps[--depth];
    if (step < 2u) {
      digit = 2u * digit + step;
    }
    else {
      digit += uint(digit >= step);
    }
  }
  return digit;
}

ccl_device_inline uint native_raydiosity_leading_zeros(const uint64_t value)
{
  const uint high_word = uint(value >> 32);
  return high_word == 0u ? 32u + count_leading_zeros(uint(value)) :
                           count_leading_zeros(high_word);
}

ccl_device float native_raydiosity_round_halton(const uint64_t numerator,
                                               const uint64_t denominator)
{
  if (numerator == 0u) {
    return 0.0f;
  }

  /* Normalize the rational before rounding the binary32 significand. The
   * denominator is below 2^40 for a 32-bit index and the supported primes,
   * so the remainder shifted by 23 bits still fits in 64 bits. */
  uint shift = native_raydiosity_leading_zeros(numerator) -
               native_raydiosity_leading_zeros(denominator);
  uint64_t normalized = numerator << shift;
  if (normalized < denominator) {
    normalized <<= 1;
    shift++;
  }
  const uint64_t fraction = (normalized - denominator) << 23;
  uint mantissa = uint(fraction / denominator);
  const uint64_t remainder_twice = (fraction - uint64_t(mantissa) * denominator) << 1;
  mantissa += uint(remainder_twice > denominator ||
                   (remainder_twice == denominator && (mantissa & 1u) != 0u));
  return __uint_as_float(((127u - shift) << 23) + mantissa);
}

ccl_device float native_raydiosity_halton(const uint dimension, uint index)
{
  const uint base = native_raydiosity_qmc_primes[dimension & 127u];
  if (base == 2u) {
    return float(reverse_integer_bits(index)) * 0x1p-32f;
  }

  /* Keep the radical inverse exact until it rounds to float. Rounding each
   * term in float can move the sum across the subsequent QMC wrap at one. */
  uint64_t numerator = 0;
  uint64_t denominator = 1;
  while (index != 0u) {
    const uint remaining = index / base;
    const uint digit = index - remaining * base;
    const uint scrambled = base == 3u ? digit : native_raydiosity_faure_digit(base, digit);
    numerator = numerator * base + scrambled;
    denominator *= base;
    index = remaining;
  }
  return native_raydiosity_round_halton(numerator, denominator);
}

ccl_device float2 native_raydiosity_qmc_rotation(const uint seed, const uint dimension)
{
  return make_float2(native_raydiosity_halton(dimension, seed),
                     native_raydiosity_halton(dimension + 1u, seed));
}

ccl_device float2 native_raydiosity_qmc_sample(const float2 rotation, const uint index)
{
  const float x = rotation.x + native_raydiosity_halton(0u, index);
  const float y = rotation.y + native_raydiosity_halton(1u, index);
  return make_float2(x - floorf(x), y - floorf(y));
}

ccl_device_inline float native_raydiosity_sqrt(const float value)
{
  if (value <= 0.0f) {
    return 0.0f;
  }
  /* SfFastMath.inl, ScFastSqrt::SqrtEstimate with one Newton iteration. */
  const uint bits = __float_as_uint(value);
  const uint exponent = (380u - (bits >> 23)) >> 1;
  const uint mantissa = uint(native_raydiosity_root_seed[(bits >> 17) & 127u]);
  const float estimate = __uint_as_float((exponent << 23) | (mantissa << 15));
  const float inverse = estimate * (1.5f - estimate * estimate * (0.5f * value));
  return value * inverse;
}

ccl_device_inline uint native_raydiosity_fixed_angle(const float angle)
{
  /* SrFastSinCos multiplies a binary32 angle by the binary64 constant
   * 65535 / (2*pi) and then truncates. Split the exact 53-bit significand
   * into two products to preserve the tick boundaries on Metal. */
  const uint bits = __float_as_uint(angle);
  const uint exponent = bits >> 23;
  if (exponent < 113u) {
    return 0u;
  }
  const uint significand = (bits & 0x7fffffu) | 0x800000u;
  const uint64_t low_product = uint64_t(significand) * 0x0e995ab9u;
  const uint64_t high_product = uint64_t(significand) * 0x145f1cu;
  const uint64_t high_word = high_product + (low_product >> 32);
  /* Adding half a binary64 ULP can only affect truncation when rounding
   * reaches the next integer, which is even in the binary64 significand. */
  const uint half_ulp_shift = 42u - native_raydiosity_leading_zeros(high_word);
  const uint64_t rounded_high = high_product + ((low_product + (1ull << half_ulp_shift)) >> 32);
  return uint(rounded_high >> (157u - exponent));
}

ccl_device_inline float native_raydiosity_angle_ratio(const float numerator,
                                                     const float denominator)
{
#ifdef __KERNEL_METAL__
  /* Fast division can cross a native trig tick before quantization. */
  return metal::precise::divide(numerator, denominator);
#else
  return numerator / denominator;
#endif
}

ccl_device float3 native_raydiosity_cosine_hemisphere(const float2 sample)
{
  /* SfRandom.cpp, SrConcentricallySampleDisk_Implementation. Preserve the
   * native angle quadrants before SrFastSinCos's 16-bit quantization. */
  const float x = 2.0f * sample.x - 1.0f;
  const float y = 2.0f * sample.y - 1.0f;
  if (x == 0.0f && y == 0.0f) {
    return make_float3(0.0f, 0.0f, 1.0f);
  }

  float radius;
  float quadrant;
  if (x >= -y) {
    if (x > y) {
      radius = x;
      quadrant = (y > 0.0f ? 0.0f : 8.0f) + native_raydiosity_angle_ratio(y, radius);
    }
    else {
      radius = y;
      quadrant = 2.0f - native_raydiosity_angle_ratio(x, radius);
    }
  }
  else if (x <= y) {
    radius = -x;
    quadrant = 4.0f - native_raydiosity_angle_ratio(y, radius);
  }
  else {
    radius = -y;
    quadrant = 6.0f + native_raydiosity_angle_ratio(x, radius);
  }

  /* SfFastMath.cpp, SrFastSinCos. Reconstruct the neighboring table values
   * from their angles. */
  const float angle = quadrant * M_PI_4_F;
  const uint fixed_angle = native_raydiosity_fixed_angle(angle);
  const float step = M_2PI_F / 256.0f;
  const uint table_index = fixed_angle >> 8;
  const float lower = float(table_index) * step;
  const float upper = float(table_index + 1u) * step;
  const float fraction = float(fixed_angle & 255u) / 256.0f;
  const float cosine = cosf(lower);
  const float sine = sinf(lower);
  const float dx = radius * (cosine + fraction * (cosf(upper) - cosine));
  const float dy = radius * (sine + fraction * (sinf(upper) - sine));
  return make_float3(dx, dy, native_raydiosity_sqrt(1.0f - (dx * dx + dy * dy)));
}

ccl_device float3 native_raydiosity_direction(const float2 sample, const float3 shading_normal)
{
  /* StOrthoNormalBasis chooses the least-aligned axis with these tie rules.
   * The caller applies the separate geometric-normal hemisphere rejection. */
  const float3 w = normalize(shading_normal);
  const float3 abs_w = fabs(w);
  float3 v;
  if (abs_w.x < abs_w.y && abs_w.x < abs_w.z) {
    v = make_float3(0.0f, w.z, -w.y);
  }
  else if (abs_w.y < abs_w.z) {
    v = make_float3(w.z, 0.0f, -w.x);
  }
  else {
    v = make_float3(w.y, -w.x, 0.0f);
  }
  v = normalize(v);
  const float3 u = cross(v, w);
  const float3 local = native_raydiosity_cosine_hemisphere(sample);
  return local.x * u + local.y * v + local.z * w;
}

CCL_NAMESPACE_END
