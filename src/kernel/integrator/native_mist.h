/* SPDX-License-Identifier: Apache-2.0 */

#pragma once

CCL_NAMESPACE_BEGIN

#ifdef __VOLUME__

ccl_device_inline uint native_mist_lattice(KernelGlobals kg,
                                         const uint tables,
                                         const int position,
                                         const uint seed)
{
  const uint mixed = uint(position) ^ seed;
  const uint low = mixed & 255u;
  const uint middle = (mixed >> 8u) & 255u;
  const uint high = (mixed >> 16u) & 255u;
  const uint first = uint(kernel_data_fetch(native_volume_data, tables + (0x1bu ^ high)));
  const uint second = uint(
      kernel_data_fetch(native_volume_data, tables + 3u * 256u + (0x8bu ^ high)));
  const uint nested = uint(
      kernel_data_fetch(native_volume_data, tables + 256u + (first ^ middle)));
  const uint red = uint(
      kernel_data_fetch(native_volume_data, tables + 2u * 256u + (nested ^ low)));
  const uint green = uint(
      kernel_data_fetch(native_volume_data, tables + 4u * 256u + (second ^ middle ^ low)));
  const uint blue = uint(
      kernel_data_fetch(native_volume_data, tables + 5u * 256u + (0xeeu ^ high ^ middle ^ low)));
  return red | (green << 8u) | (blue << 16u);
}

ccl_device_inline float native_mist_slab(KernelGlobals kg,
                                       const uint tables,
                                       const int3 cell,
                                       const float3 weight,
                                       const uint seed,
                                       const uint time_seed)
{
  float depth[2];
  for (int z = 0; z < 2; z++) {
    float row[2];
    for (int x = 0; x < 2; x++) {
      const uint x_seed = native_mist_lattice(kg, tables, cell.x + x, time_seed) + seed;
      const uint y0 = native_mist_lattice(kg, tables, cell.y, x_seed) + seed;
      const uint y1 = native_mist_lattice(kg, tables, cell.y + 1, x_seed) + seed;
      row[x] = mix(float(native_mist_lattice(kg, tables, cell.z + z, y0)),
                   float(native_mist_lattice(kg, tables, cell.z + z, y1)),
                   weight.y);
    }
    depth[z] = mix(row[0], row[1], weight.x);
  }
  return mix(depth[0], depth[1], weight.z);
}

ccl_device_inline int native_mist_cell(const float base)
{
  /* Only the low 24 bits affect the lattice, so reduce large finite indices before casting. */
  return int(fabsf(base) < 16777216.0f ? base : fmodf(base, 16777216.0f));
}

ccl_device float native_mist_field(KernelGlobals kg,
                                   const ccl_global KernelNativeGlobalVolume &volume,
                                   const float3 point)
{
  const uint data = volume.native_mist.offset;
  const uint tables = data + NATIVE_MIST_TABLE_OFFSET;
  const bool evolving = (volume.native_fog_flags & NATIVE_MIST_EVOLVING) != 0;
  float sum = 0.0f;
  for (uint octave = 0; octave < NATIVE_MIST_OCTAVE_COUNT; octave++) {
    const uint parameters = data + 3 + octave * NATIVE_MIST_OCTAVE_SIZE;
    const float spatial_scale = kernel_data_fetch(native_volume_data, parameters);
    const float3 scaled = point * spatial_scale;
    if (!isfinite_safe(scaled.x) || !isfinite_safe(scaled.y) || !isfinite_safe(scaled.z)) {
      continue;
    }
    const float3 base = make_float3(floorf(scaled.x), floorf(scaled.y), floorf(scaled.z));
    const float3 a = scaled - base;
    const float3 weight = a * a * (make_float3(3.0f) - 2.0f * a);
    const int3 cell = make_int3(
        native_mist_cell(base.x), native_mist_cell(base.y), native_mist_cell(base.z));
    const uint seed = volume.native_mist.seed + 13u * octave;
    float value;
    if (evolving) {
      const float t = volume.native_mist.time * kernel_data_fetch(native_volume_data, parameters + 1);
      const float t_base = floorf(t);
      const float f = t - t_base;
      const int t_cell = native_mist_cell(t_base);
      const uint earlier = native_mist_lattice(kg, tables, t_cell, seed) + seed;
      const uint later = native_mist_lattice(kg, tables, t_cell + 1, seed) + seed;
      value = mix(native_mist_slab(kg, tables, cell, weight, seed, earlier),
                  native_mist_slab(kg, tables, cell, weight, seed, later),
                  f * f * (3.0f - 2.0f * f));
    }
    else {
      value = native_mist_slab(kg, tables, cell, weight, seed, seed);
    }
    sum += (value / 16777215.0f) * kernel_data_fetch(native_volume_data, parameters + 2);
  }
  return sum;
}

#endif

CCL_NAMESPACE_END
