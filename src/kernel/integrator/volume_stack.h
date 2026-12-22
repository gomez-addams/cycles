/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "kernel/integrator/native_mist.h"

CCL_NAMESPACE_BEGIN

#ifdef __VOLUME__

/* Volume Stack
 *
 * This is an array of object/shared ID's that the current segment of the path
 * is inside of. */

template<const bool shadow, typename IntegratorGenericState>
ccl_device_forceinline VolumeStack volume_stack_read(const IntegratorGenericState state,
                                                     const int i)
{
  if constexpr (shadow) {
    return integrator_state_read_shadow_volume_stack(state, i);
  }
  else {
    return integrator_state_read_volume_stack(state, i);
  }

#  ifdef __KERNEL_GPU__
  /* Silence false positive warning with some GPU compilers. */
  VolumeStack stack = {};
  return stack;
#  endif
}

struct NativeFogTransmission {
  Spectrum color;
  float scalar;
};

ccl_device_inline void native_haze_knot(KernelGlobals kg,
                                       const uint offset,
                                       ccl_private float *height,
                                       ccl_private float *density,
                                       ccl_private float3 *color)
{
  *height = kernel_data_fetch(native_volume_data, offset);
  *density = kernel_data_fetch(native_volume_data, offset + 1);
  *color = make_float3(kernel_data_fetch(native_volume_data, offset + 2),
                       kernel_data_fetch(native_volume_data, offset + 3),
                       kernel_data_fetch(native_volume_data, offset + 4));
}

ccl_device_inline NativeFogTransmission native_haze_transmission(
    KernelGlobals kg,
    const uint offset,
    const uint num_knots,
    const ccl_private Ray *ray,
    const float start,
    const float span)
{
  NativeFogTransmission transmission = {one_spectrum(), 1.0f};
  /* DoShadeVolume and DoTransmitLight skip near-zero spans. */
  if (span <= 1.0e-5f) {
    return transmission;
  }
  const float3 axis = make_float3(kernel_data_fetch(native_volume_data, offset),
                                  kernel_data_fetch(native_volume_data, offset + 1),
                                  kernel_data_fetch(native_volume_data, offset + 2));
  const float offset_height = kernel_data_fetch(native_volume_data, offset + 3);
  const float origin_height = dot(axis, ray->P) + offset_height;
  const float height_per_distance = dot(axis, ray->D);
  const float near_height = origin_height + height_per_distance * start;
  const float far_height = near_height + height_per_distance * span;
  const float low = min(near_height, far_height);
  const float high = max(near_height, far_height);

  uint knot = offset + NATIVE_HAZE_PLANE_SIZE;
  float left_height, left_density;
  float3 left_color;
  native_haze_knot(kg, knot, &left_height, &left_density, &left_color);
  for (uint i = 1; i < num_knots && left_height <= high; i++) {
    knot += NATIVE_HAZE_KNOT_SIZE;
    float right_height, right_density;
    float3 right_color;
    native_haze_knot(kg, knot, &right_height, &right_density, &right_color);
    const float segment_low = max(left_height, low);
    const float segment_high = min(right_height, high);
    if (segment_low < segment_high || (low == high && high < right_height)) {
      const float height = right_height - left_height;
      const float u = (segment_low - left_height) / height;
      const float v = (segment_high - left_height) / height;
      const float density_near = mix(left_density, right_density, u);
      const float density_far = mix(left_density, right_density, v);
      const float density_sum = density_near + density_far;
      if (density_sum > 1.0e-10f) {
        const float segment_length = (low == high) ?
                                         span :
                                         span * ((segment_high - segment_low) / (high - low));
        /* HazeSegment uses the endpoint density product and subtracts opacity from scalar
         * transmission for each subspan, while the RGB factors multiply. */
        const float opacity = saturatef(0.5f * density_near * density_far * segment_length);
        if (opacity > 0.0f) {
          const float3 color_near = mix(left_color, right_color, u);
          const float3 color_far = mix(left_color, right_color, v);
          const float3 color = (density_near * color_near + density_far * color_far) /
                               density_sum;
          transmission.color *= rgb_to_spectrum(
              make_float3(powf(color.x, opacity), powf(color.y, opacity), powf(color.z, opacity)));
          transmission.scalar = max(0.0f, transmission.scalar - opacity);
        }
      }
    }
    left_height = right_height;
    left_density = right_density;
    left_color = right_color;
  }
  return transmission;
}

ccl_device_inline NativeFogTransmission native_fog_span_transmission(
    const float density, const float3 color, const uint flags, const float span)
{
  const NativeFogTransmission identity = {one_spectrum(), 1.0f};
  if (span <= 0.0f || density <= 0.0f) {
    return identity;
  }
  float opacity;
  if (density <= 1.0f) {
    opacity = saturatef(0.007f * sqr(density) * span);
  }
  else {
    /* Keep the native intermediate values when device fast math would otherwise
     * reassociate the expression and overflow the unscaled square. */
    volatile float scaled_density = density * 0.01f;
    scaled_density = scaled_density * density;
    opacity = saturatef((scaled_density * span) * 0.7f);
  }
  if (opacity == 0.0f) {
    return identity;
  }
  const float3 factor = (flags & NATIVE_FOG_LOGARITHMIC) ?
                            make_float3(powf(color.x, opacity),
                                        powf(color.y, opacity),
                                        powf(color.z, opacity)) :
                            mix(one_float3(), color, opacity);
  return {rgb_to_spectrum(factor), 1.0f - opacity};
}

ccl_device_inline float3 native_fog_reflection_rgb(KernelGlobals kg, const uint offset)
{
  return make_float3(kernel_data_fetch(native_volume_data, offset),
                     kernel_data_fetch(native_volume_data, offset + 1),
                     kernel_data_fetch(native_volume_data, offset + 2));
}

ccl_device_inline float3 native_fog_light_illumination(KernelGlobals kg,
                                                        const uint offset,
                                                        const float3 point,
                                                        ccl_private float3 *to_light,
                                                        ccl_private float *distance)
{
  *to_light = native_fog_reflection_rgb(kg, offset + NATIVE_FOG_LIGHT_POSITION) -
                          point;
  const float outer = kernel_data_fetch(native_volume_data, offset + NATIVE_FOG_LIGHT_OUTER);
  if (outer == -2.0f) {
    /* Native directional lights use the model origin only for the finite
     * limit. Parallel shadow rays retain the authored direction. */
    const float scale = reduce_max(fabs(*to_light));
    *distance = scale > 0.0f ? scale * len(*to_light / scale) : 0.0f;
    *to_light = native_fog_reflection_rgb(kg, offset + NATIVE_FOG_LIGHT_DIRECTION) * *distance;
    return native_fog_reflection_rgb(kg, offset + NATIVE_FOG_LIGHT_COLOR) *
           kernel_data_fetch(native_volume_data, offset + NATIVE_FOG_LIGHT_INTENSITY);
  }
  *distance = len(*to_light);
  if (!(*distance > 0.0f)) {
    return zero_float3();
  }

  float intensity = kernel_data_fetch(native_volume_data, offset + NATIVE_FOG_LIGHT_INTENSITY);
  const float threshold = kernel_data_fetch(native_volume_data, offset + NATIVE_FOG_LIGHT_THRESHOLD);
  if (!(fabsf(intensity) > threshold)) {
    return zero_float3();
  }

  const float attenuation = kernel_data_fetch(native_volume_data, offset + NATIVE_FOG_LIGHT_ATTENUATION);
  const float free_distance = kernel_data_fetch(native_volume_data, offset + NATIVE_FOG_LIGHT_FREE_DISTANCE);
  const bool linear = kernel_data_fetch(native_volume_data, offset + NATIVE_FOG_LIGHT_LINEAR) != 0.0f;
  const float excess = *distance - free_distance;
  const float falloff = linear ? excess : sqr(excess);
  float factor;
  if (outer < 0.0f) {
    factor = attenuation >= 0.0f ? attenuation : 1.0f;
    if (attenuation >= 0.0f && excess > 0.0f) {
      factor /= falloff;
    }
  }
  else {
    const float3 direction = native_fog_reflection_rgb(kg, offset + NATIVE_FOG_LIGHT_DIRECTION);
    factor = dot(-direction, *to_light) / *distance;
    if (factor < cosf(outer)) {
      return zero_float3();
    }
    const float inner = kernel_data_fetch(native_volume_data, offset + NATIVE_FOG_LIGHT_INNER);
    if (factor < cosf(inner)) {
      const float angle = acosf(clamp(factor, -1.0f, 1.0f));
      factor *= 0.5f * (1.0f + cosf(M_PI_F * (angle - inner) / (outer - inner)));
    }
    if (attenuation >= 0.0f && excess > 0.0f && attenuation < falloff) {
      factor *= attenuation / falloff;
    }
  }

  if (factor < 1.0f) {
    intensity *= factor;
    if (!(fabsf(intensity) > threshold)) {
      return zero_float3();
    }
  }
  return native_fog_reflection_rgb(kg, offset + NATIVE_FOG_LIGHT_COLOR) * intensity;
}

ccl_device_inline float3 native_fog_positional_illumination(KernelGlobals kg, const float3 point)
{
  const uint count = uint(kernel_data_fetch(native_volume_data, NATIVE_FOG_LIGHT_COUNT));
  float3 sum = zero_float3();
  for (uint i = 0; i < count; i++) {
    const uint offset = NATIVE_FOG_LIGHTS_START + i * NATIVE_FOG_LIGHT_SIZE;
    /* Unsampled volumes already include all suns in their direct coefficient. */
    if (kernel_data_fetch(native_volume_data, offset + NATIVE_FOG_LIGHT_OUTER) == -2.0f) {
      continue;
    }
    float3 to_light;
    float distance;
    sum += native_fog_light_illumination(kg, offset, point, &to_light, &distance);
  }
  return sum;
}

ccl_device_inline void native_fog_accumulate_reflection(KernelGlobals kg,
                                                       const uint offset,
                                                       const float density,
                                                       const uint flags,
                                                       const float span,
                                                       const float full_span,
                                                       const ccl_private Ray *ray,
                                                       const float start,
                                                       ccl_private float3 *reflection)
{
  if (!reflection || offset == NATIVE_FOG_NO_REFLECTION || density <= 0.0f || span <= 0.0f) {
    return;
  }
  /* Preserve the native intermediate values under device fast math. */
  volatile float scaled_density = density * 0.01f;
  scaled_density = scaled_density * density;
  const float optical_depth = scaled_density * span;
  const bool logarithmic = flags & NATIVE_FOG_LOGARITHMIC;
  const float ambient_strength = logarithmic ? 1.0f - expf(-optical_depth) :
                                               min(1.0f, optical_depth);
  *reflection += native_fog_reflection_rgb(kg, offset) * ambient_strength;

  /* The native volume light sampler skips near-zero geometric spans. */
  if (full_span > 1.0e-5f && !(flags & NATIVE_FOG_SAMPLED)) {
    float3 direct = native_fog_reflection_rgb(kg, offset + NATIVE_FOG_DIRECT_OFFSET);
    const float3 tint = native_fog_reflection_rgb(kg, offset + NATIVE_FOG_POSITIONAL_TINT_OFFSET);
    if (!is_zero(tint)) {
      /* Depth limits clip the optical span, but native samples over the full ray span. */
      const float3 midpoint = ray->P + ray->D * (start + 0.5f * full_span);
      direct += tint * native_fog_positional_illumination(kg, midpoint);
    }
    if (!is_zero(direct)) {
      const float direct_strength = logarithmic ? 1.5f * ambient_strength : optical_depth;
      *reflection += direct * direct_strength;
    }
  }
}

ccl_device NativeFogTransmission native_mist_transmission(
    KernelGlobals kg,
    const ccl_global KernelNativeGlobalVolume &volume,
    const ccl_private Ray *ray,
    const float start,
    const float previous_distance,
    const float span,
    ccl_private float3 *reflection = nullptr,
    ccl_private float *sampled_mist_gain = nullptr)
{
  NativeFogTransmission result = {one_spectrum(), 1.0f};
  /* The native shading and light-transmission entry points skip near-zero spans. */
  if (span <= 1.0e-5f || volume.native_mist.density == 0.0f) {
    return result;
  }
  const float covered = min(span, volume.max_depth - previous_distance) -
                        max(0.0f, volume.min_depth - previous_distance);
  if (covered <= 0.0f) {
    return result;
  }
  const float3 color = native_fog_reflection_rgb(kg, volume.native_mist.offset);
  const float half_span = 0.5f * covered;
  const uint offset = volume.native_fog_reflection_offset;
  const bool lit = reflection && offset != NATIVE_FOG_NO_REFLECTION;
  const bool attached = (volume.native_fog_flags & NATIVE_MIST_ATTACHED) != 0;
  float3 attach_origin = zero_float3();
  float3 attach_row_x = zero_float3();
  float3 attach_row_y = zero_float3();
  float3 attach_row_z = zero_float3();
  if (attached) {
    const uint attach_offset = volume.native_mist.offset + NATIVE_MIST_DATA_SIZE;
    attach_origin = make_float3(kernel_data_fetch(native_volume_data, attach_offset),
                                kernel_data_fetch(native_volume_data, attach_offset + 1),
                                kernel_data_fetch(native_volume_data, attach_offset + 2));
    attach_row_x = make_float3(kernel_data_fetch(native_volume_data, attach_offset + 3),
                               kernel_data_fetch(native_volume_data, attach_offset + 4),
                               kernel_data_fetch(native_volume_data, attach_offset + 5));
    attach_row_y = make_float3(kernel_data_fetch(native_volume_data, attach_offset + 6),
                               kernel_data_fetch(native_volume_data, attach_offset + 7),
                               kernel_data_fetch(native_volume_data, attach_offset + 8));
    attach_row_z = make_float3(kernel_data_fetch(native_volume_data, attach_offset + 9),
                               kernel_data_fetch(native_volume_data, attach_offset + 10),
                               kernel_data_fetch(native_volume_data, attach_offset + 11));
  }
  float power = 0.0f;
  for (int step = 1; step <= 2; step++) {
    /* Depth clipping shortens the sampled span without translating its near point. */
    const float3 point = ray->P + ray->D * (start + half_span * step);
    float3 sample_point = point;
    if (attached) {
      const float3 rel = point - attach_origin;
      sample_point = make_float3(
          dot(attach_row_x, rel), dot(attach_row_y, rel), dot(attach_row_z, rel));
    }
    const float scaled = (volume.native_mist.density *
                          native_mist_field(kg, volume, sample_point)) *
                         half_span;
    if (scaled > 0.0f) {
      const float opacity = min(1.0f, scaled);
      result.color *= rgb_to_spectrum(make_float3(
          powf(color.x, opacity), powf(color.y, opacity), powf(color.z, opacity)));
      result.scalar = max(0.0f, result.scalar - scaled);
      if (lit) {
        /* Each density sample contributes independently before the span clamp. */
        power += max(0.0f, 1.0f - expf(-scaled));
      }
    }
  }
  if (lit) {
    *reflection += native_fog_reflection_rgb(kg, offset) * min(1.0f, power);
    if (volume.native_fog_flags & NATIVE_FOG_SAMPLED) {
      if (sampled_mist_gain) {
        *sampled_mist_gain = 2.5f * power;
      }
      return result;
    }
    /* Unshadowed illuminance covers the full geometric span for each density sample.
     * Only the ambient response clamps the combined power. */
    float3 direct = native_fog_reflection_rgb(kg, offset + NATIVE_FOG_DIRECT_OFFSET);
    const float3 tint = native_fog_reflection_rgb(kg, offset + NATIVE_FOG_POSITIONAL_TINT_OFFSET);
    if (!is_zero(tint)) {
      const float3 midpoint = ray->P + ray->D * (start + 0.5f * span);
      direct += tint * native_fog_positional_illumination(kg, midpoint);
    }
    *reflection += direct * (2.5f * power);
  }
  return result;
}

ccl_device NativeFogTransmission native_clouds_transmission(
    KernelGlobals kg,
    const ccl_global KernelNativeGlobalVolume &volume,
    const ccl_private Ray *ray,
    const float start,
    const float span,
    ccl_private float3 *reflection = nullptr)
{
  NativeFogTransmission result = {one_spectrum(), 1.0f};
  if (span <= 1.0e-5f) {
    return result;
  }
  const uint offset = volume.native_mist.offset + NATIVE_MIST_DATA_SIZE;
  const float3 center = make_float3(kernel_data_fetch(native_volume_data, offset),
                                    kernel_data_fetch(native_volume_data, offset + 1),
                                    kernel_data_fetch(native_volume_data, offset + 2));
  const float3 radii = make_float3(kernel_data_fetch(native_volume_data, offset + 3),
                                   kernel_data_fetch(native_volume_data, offset + 4),
                                   kernel_data_fetch(native_volume_data, offset + 5));
  const float distance = kernel_data_fetch(native_volume_data, offset + 6);
  const float intensity = kernel_data_fetch(native_volume_data, offset + 7);
  const float coverage = kernel_data_fetch(native_volume_data, offset + 8);
  const float hard_edge = 1.0f - kernel_data_fetch(native_volume_data, offset + 9);
  const float transmission = kernel_data_fetch(native_volume_data, offset + 10);
  const float count = clamp(kernel_data_fetch(native_volume_data, offset + 11), 0.0f, 1.0f) * 10.0f;
  const float interval = count <= 1.0e-5f ? 1.0f : 1.0f / count;
  const float3 origin = make_float3(kernel_data_fetch(native_volume_data, offset + 12),
                                    kernel_data_fetch(native_volume_data, offset + 13),
                                    kernel_data_fetch(native_volume_data, offset + 14));
  const float3 row_x = make_float3(kernel_data_fetch(native_volume_data, offset + 15),
                                   kernel_data_fetch(native_volume_data, offset + 16),
                                   kernel_data_fetch(native_volume_data, offset + 17));
  const float3 row_y = make_float3(kernel_data_fetch(native_volume_data, offset + 18),
                                   kernel_data_fetch(native_volume_data, offset + 19),
                                   kernel_data_fetch(native_volume_data, offset + 20));
  const float3 row_z = make_float3(kernel_data_fetch(native_volume_data, offset + 21),
                                   kernel_data_fetch(native_volume_data, offset + 22),
                                   kernel_data_fetch(native_volume_data, offset + 23));
  /* Subtract the world-space shader origin before advancing the sample along the ray. */
  const float3 relative_origin = ray->P - origin;
  float previous = 0.0f;
  float actual_density = 0.0f;
  float edge = 0.0f;
  for (float step = interval; step <= 1.001f; step += interval) {
    const float3 world = relative_origin + ray->D * (start + span * step);
    float3 point = make_float3(dot(row_x, world), dot(row_y, world), dot(row_z, world));
    point -= center;
    const float radius = clamp(len((point - center) / radii), 0.2f, 1.0f);
    const float curve = max(0.0f, (radius - 0.8f) * 5.0f);
    const float falloff = powf((1.0f - radius) * radius + radius * radius, coverage) +
                          curve * curve;
    const float plasma = native_mist_field(kg, volume, point * (100.0f / distance));
    const float density = max(0.0f, (plasma + (1.0f - falloff) * hard_edge) / (1.0f + hard_edge));
    const float step_size = step - previous;
    actual_density += density * step_size;
    const float radial = (8.5f - radius) * radius + radius * radius;
    edge += (1.0f - density) * min(1.0f, radial * radial) * step_size * 1.5f;
    previous = step;
  }
  const float x = clamp(edge, 0.0f, 1.0f);
  const float edge_response = 3.0f * transmission * (1.0f - x) * (1.0f - x) * x +
                              x * x * x * (3.0f * (1.0f - transmission) * (1.0f - x) + 1.0f);
  const float value = powf(clamp(edge_response, 0.0f, 1.0f), 4.0f * intensity);
  result.color = make_spectrum(value);
  result.scalar = value;
  const uint reflection_offset = volume.native_fog_reflection_offset;
  if (reflection && reflection_offset != NATIVE_FOG_NO_REFLECTION) {
    const float min_density = kernel_data_fetch(native_volume_data, offset + 24);
    const float max_density = kernel_data_fetch(native_volume_data, offset + 25);
    const float3 high_color = make_float3(kernel_data_fetch(native_volume_data, offset + 26),
                                          kernel_data_fetch(native_volume_data, offset + 27),
                                          kernel_data_fetch(native_volume_data, offset + 28));
    const float3 low_color = make_float3(kernel_data_fetch(native_volume_data, offset + 29),
                                         kernel_data_fetch(native_volume_data, offset + 30),
                                         kernel_data_fetch(native_volume_data, offset + 31));
    const float delta_density = max_density - min_density;
    const float scoped_density = (actual_density - 0.5f) * delta_density +
                                 (max_density - 0.5f * delta_density) * span * 0.01f;
    const float3 actual_color = high_color * scoped_density +
                                low_color * (1.0f - scoped_density);
    const float reflection_power = max(0.0f, 1.0f - value);
    const float3 use_color = actual_color * reflection_power;
    float3 direct_light = native_fog_reflection_rgb(kg, reflection_offset + NATIVE_FOG_DIRECT_OFFSET);
    const float3 positional_tint = native_fog_reflection_rgb(
        kg, reflection_offset + NATIVE_FOG_POSITIONAL_TINT_OFFSET);
    if (!is_zero(positional_tint)) {
      const float3 midpoint = ray->P + ray->D * (start + 0.5f * span);
      direct_light += positional_tint * native_fog_positional_illumination(kg, midpoint);
    }
    *reflection += direct_light * use_color;
    const float3 ambient_light = native_fog_reflection_rgb(kg, reflection_offset);
    *reflection += ambient_light * actual_color * min(1.0f, reflection_power);
  }
  return result;
}

ccl_device_inline float native_fog_bounded_span(const float span,
                                                const float previous_distance,
                                                const float min_depth,
                                                const float max_depth)
{
  if (min_depth <= 0.0f && max_depth == FLT_MAX) {
    return span;
  }
  const float clipped_end = min(span, max_depth - previous_distance);
  const float clipped_start = max(0.0f, min_depth - previous_distance);
  return max(0.0f, clipped_end - clipped_start);
}

template<const bool shadow>
ccl_device_inline NativeFogTransmission native_object_volume_transmission(
    KernelGlobals kg,
    const ccl_global KernelObject &object,
    const ccl_private Ray *ray,
    const float start,
    const float span,
    ccl_private float3 *reflection = nullptr,
    ccl_private float *sampled_mist_gain = nullptr,
    const float previous_distance = 0.0f)
{
  if (span <= 0.0f || (shadow && !(object.visibility & PATH_RAY_VISIBILITY_SHADOW))) {
    return {one_spectrum(), 1.0f};
  }
  if (object.native_fog_flags & NATIVE_VOLUME_MIST) {
    const ccl_global KernelNativeGlobalVolume &mist =
        kernel_data_fetch(native_global_volumes, object.native_mist.index);
    return (mist.native_fog_flags & NATIVE_VOLUME_CLOUDS) ?
               native_clouds_transmission(
                   kg, mist, ray, start, span, shadow ? nullptr : reflection) :
               native_mist_transmission(
                   kg, mist, ray, start, 0.0f, span, shadow ? nullptr : reflection, sampled_mist_gain);
  }
  if (object.native_fog_flags & NATIVE_VOLUME_HAZE) {
    return native_haze_transmission(
        kg, object.native_haze.offset, object.native_haze.num_knots, ray, start, span);
  }
  const float covered_span = native_fog_bounded_span(
      span, previous_distance, object.native_fog_min_depth, object.native_fog_max_depth);
  if (covered_span <= 0.0f) {
    return {one_spectrum(), 1.0f};
  }
  if constexpr (!shadow) {
    native_fog_accumulate_reflection(kg,
                                     object.native_fog_reflection_offset,
                                     object.native_fog.density,
                                     object.native_fog_flags,
                                     covered_span,
                                     span,
                                     ray,
                                     start,
                                     reflection);
  }
  return native_fog_span_transmission(
      object.native_fog.density, object.native_fog.color, object.native_fog_flags, covered_span);
}

template<const bool shadow = false>
ccl_device_inline NativeFogTransmission native_global_volume_transmission(
    KernelGlobals kg,
    const ccl_private Ray *ray,
    const float start,
    const float span,
    const float previous_distance,
    ccl_private float3 *reflection = nullptr)
{
  NativeFogTransmission transmission = {one_spectrum(), 1.0f};
  if (span <= 0.0f) {
    return transmission;
  }
  for (uint i = 0; i < kernel_data.native_global_volume_count; i++) {
    const ccl_global KernelNativeGlobalVolume &volume = kernel_data_fetch(native_global_volumes, i);
    if (shadow && !(volume.native_fog_flags & NATIVE_VOLUME_CAST_SHADOWS)) {
      continue;
    }
    NativeFogTransmission factor;
    if (volume.native_fog_flags & NATIVE_VOLUME_MIST) {
      factor = native_mist_transmission(
          kg, volume, ray, start, previous_distance, span, shadow ? nullptr : reflection);
    }
    else if (volume.native_fog_flags & NATIVE_VOLUME_HAZE) {
      factor = native_haze_transmission(
          kg, volume.native_haze.offset, volume.native_haze.num_knots, ray, start, span);
    }
    else {
      const float first = max(0.0f, volume.min_depth - previous_distance);
      const float last = min(span, volume.max_depth - previous_distance);
      const float covered_span = last - first;
      if constexpr (!shadow) {
        native_fog_accumulate_reflection(kg,
                                         volume.native_fog_reflection_offset,
                                         volume.native_fog.density,
                                         volume.native_fog_flags,
                                         covered_span,
                                         span,
                                         ray,
                                         start,
                                         reflection);
      }
      factor = native_fog_span_transmission(
          volume.native_fog.density, volume.native_fog.color, volume.native_fog_flags, covered_span);
    }
    transmission.color *= factor.color;
    transmission.scalar *= factor.scalar;
  }
  return transmission;
}

template<const bool shadow, typename IntegratorGenericState>
ccl_device_inline NativeFogTransmission native_fog_transmission(KernelGlobals kg,
                                                               const IntegratorGenericState state,
                                                               const ccl_private Ray *ray,
                                                               const float start,
                                                               const float previous_distance = 0.0f,
                                                               ccl_private float3 *reflection = nullptr,
                                                               ccl_private float *sampled_mist_gain = nullptr)
{
  NativeFogTransmission transmission = {one_spectrum(), 1.0f};
  const float span = ray->tmax - start;
  if (span <= 0.0f) {
    return transmission;
  }
  for (int i = 0; i < kernel_data.volume_stack_size; i++) {
    const VolumeStack entry = volume_stack_read<shadow>(state, i);
    if (entry.shader == SHADER_NONE) {
      break;
    }
    if (entry.object == OBJECT_NONE) {
      continue;
    }
    const ccl_global KernelObject &object = kernel_data_fetch(objects, entry.object);
    const NativeFogTransmission factor = native_object_volume_transmission<shadow>(
        kg, object, ray, start, span, reflection, sampled_mist_gain, previous_distance);
    transmission.color *= factor.color;
    if constexpr (!shadow) {
      transmission.scalar *= factor.scalar;
    }
  }
  return transmission;
}

template<const bool shadow, typename IntegratorGenericState>
ccl_device_forceinline void volume_stack_write(IntegratorGenericState state,
                                               const int i,
                                               const VolumeStack entry)
{
  if constexpr (shadow) {
    integrator_state_write_shadow_volume_stack(state, i, entry);
  }
  else {
    integrator_state_write_volume_stack(state, i, entry);
  }
}

template<const bool shadow, typename IntegratorGenericState>
ccl_device_inline void volume_stack_exit(IntegratorGenericState state, const int exit_i)
{
  /* Get size of the volume stack. */
  /* TODO(weizhen): instead looping until SHADER_NONE, can we store the size in the first entry? */
  int i = exit_i;
  for (;; i++) {
    if (volume_stack_read<shadow>(state, i + 1).shader == SHADER_NONE) {
      break;
    }
  }

  for (int k = exit_i; k < i; k++) {
    /* Shift remaining entries left to preserve LIFO nesting order. */
    volume_stack_write<shadow>(state, k, volume_stack_read<shadow>(state, k + 1));
  }

  /* Write sentinel value. */
  volume_stack_write<shadow>(state, i, {OBJECT_NONE, SHADER_NONE});
}

template<const bool shadow, typename IntegratorGenericState>
ccl_device void volume_stack_enter_exit(KernelGlobals kg,
                                        IntegratorGenericState state,
                                        const ccl_private ShaderData *sd)
{
#  ifdef __KERNEL_USE_DATA_CONSTANTS__
  /* If we're using data constants, this fetch disappears.
   * On Apple GPUs, scenes without volumetric features can render 1 or 2% faster by dead-stripping
   * this function. */
  if (!(kernel_data.kernel_features & KERNEL_FEATURE_VOLUME)) {
    return;
  }
#  endif

  /* todo: we should have some way for objects to indicate if they want the
   * world shader to work inside them. excluding it by default is problematic
   * because non-volume objects can't be assumed to be closed manifolds */
  if (!(sd->shader_flag & SD_HAS_VOLUME)) {
    return;
  }

  if (sd->runtime_flag & SR_BACKFACING) {
    /* Exit volume object: remove from stack. */
    for (int i = 0;; i++) {
      const VolumeStack entry = volume_stack_read<shadow>(state, i);
      if (entry.shader == SHADER_NONE) {
        break;
      }

      if (entry.object == sd->object && entry.shader == sd->shader) {
        volume_stack_exit<shadow>(state, i);
        return;
      }
    }
  }
  else {
    /* Enter volume object: add to stack. */
    uint i;
    for (i = 0;; i++) {
      const VolumeStack entry = volume_stack_read<shadow>(state, i);
      if (entry.shader == SHADER_NONE) {
        break;
      }

      /* Already in the stack? then we have nothing to do. */
      if (entry.object == sd->object && entry.shader == sd->shader) {
        return;
      }
    }

    /* If we exceed the stack limit, ignore. */
    if (i >= kernel_data.volume_stack_size - 1) {
      return;
    }

    /* Add to the end of the stack. */
    const VolumeStack new_entry = {sd->object, sd->shader};
    const VolumeStack empty_entry = {OBJECT_NONE, SHADER_NONE};
    volume_stack_write<shadow>(state, i, new_entry);
    volume_stack_write<shadow>(state, i + 1, empty_entry);
  }
}

/* Clean stack after the last bounce.
 *
 * It is expected that all volumes are closed manifolds, so at the time when ray
 * hits nothing (for example, it is a last bounce which goes to environment) the
 * only expected volume in the stack is the world's one. All the rest volume
 * entries should have been exited already.
 *
 * This isn't always true because of ray intersection precision issues, which
 * could lead us to an infinite non-world volume in the stack, causing render
 * artifacts.
 *
 * Use this function after the last bounce to get rid of all volumes apart from
 * the world's one after the last bounce to avoid render artifacts.
 */
ccl_device_inline void volume_stack_clean(KernelGlobals kg, IntegratorState state)
{
  if (kernel_data.background.volume_shader != SHADER_NONE) {
    /* Keep the world's volume in stack. */
    INTEGRATOR_STATE_ARRAY_WRITE(state, volume_stack, 1, shader) = SHADER_NONE;
  }
  else {
    INTEGRATOR_STATE_ARRAY_WRITE(state, volume_stack, 0, shader) = SHADER_NONE;
  }
}

/* Check if the volume is homogeneous by checking if the shader flag is set or if volume attributes
 * are needed. */
ccl_device_inline bool volume_is_homogeneous(KernelGlobals kg,
                                             const ccl_private VolumeStack &entry)
{
  const int shader_flag = kernel_data_fetch(shaders, (entry.shader & SHADER_MASK)).flags;

  if (shader_flag & SD_HETEROGENEOUS_VOLUME) {
    return false;
  }

  if (shader_flag & SD_NEED_VOLUME_ATTRIBUTES) {
    const int object = entry.object;
    if (object == kernel_data.background.object_index) {
      /* Volume attributes for world is not supported. */
      return true;
    }

    const uint object_flag = kernel_data_fetch(object_flag, object);
    if (object_flag & SD_OBJECT_HAS_VOLUME_ATTRIBUTES) {
      /* If both the shader and the object needs volume attributes, the volume is heterogeneous. */
      return false;
    }
  }

  return true;
}

template<const bool shadow, typename IntegratorGenericState>
ccl_device_inline bool volume_is_homogeneous(KernelGlobals kg, const IntegratorGenericState state)
{
  for (int i = 0;; i++) {
    const VolumeStack entry = volume_stack_read<shadow>(state, i);

    if (entry.shader == SHADER_NONE) {
      return true;
    }

    if (!volume_is_homogeneous(kg, entry)) {
      return false;
    }
  }

  kernel_assert(false);
  return false;
}

template<const bool shadow, typename IntegratorGenericState>
ccl_device float volume_stack_step_size(KernelGlobals kg, const IntegratorGenericState state)
{
  kernel_assert(kernel_data.integrator.volume_ray_marching);

  float step_size = FLT_MAX;

  for (int i = 0;; i++) {
    const VolumeStack entry = volume_stack_read<shadow>(state, i);
    if (entry.shader == SHADER_NONE) {
      break;
    }

    if (!volume_is_homogeneous(kg, entry)) {
      const float object_step_size = kernel_data_fetch(volume_step_size, entry.object);
      step_size = fminf(object_step_size, step_size);
    }
  }

  return step_size;
}

enum VolumeSampleMethod {
  VOLUME_SAMPLE_NONE = 0,
  VOLUME_SAMPLE_DISTANCE = (1 << 0),
  VOLUME_SAMPLE_EQUIANGULAR = (1 << 1),
  VOLUME_SAMPLE_MIS = (VOLUME_SAMPLE_DISTANCE | VOLUME_SAMPLE_EQUIANGULAR),
};

ccl_device VolumeSampleMethod volume_stack_sample_method(KernelGlobals kg, IntegratorState state)
{
  VolumeSampleMethod method = VOLUME_SAMPLE_NONE;

  for (int i = 0;; i++) {
    VolumeStack entry = integrator_state_read_volume_stack(state, i);
    if (entry.shader == SHADER_NONE) {
      break;
    }

    int shader_flag = kernel_data_fetch(shaders, (entry.shader & SHADER_MASK)).flags;

    if (shader_flag & SD_VOLUME_MIS) {
      /* Multiple importance sampling. */
      return VOLUME_SAMPLE_MIS;
    }
    else if (shader_flag & SD_VOLUME_EQUIANGULAR) {
      /* Distance + equiangular sampling -> multiple importance sampling. */
      if (method == VOLUME_SAMPLE_DISTANCE) {
        return VOLUME_SAMPLE_MIS;
      }

      /* Only equiangular sampling. */
      method = VOLUME_SAMPLE_EQUIANGULAR;
    }
    else {
      /* Distance + equiangular sampling -> multiple importance sampling. */
      if (method == VOLUME_SAMPLE_EQUIANGULAR) {
        return VOLUME_SAMPLE_MIS;
      }

      /* Distance sampling only. */
      method = VOLUME_SAMPLE_DISTANCE;
    }
  }

  return method;
}

#endif /* __VOLUME__ */

CCL_NAMESPACE_END
