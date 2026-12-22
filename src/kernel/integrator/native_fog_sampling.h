/* SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "kernel/film/light_passes.h"

#include "kernel/integrator/state_flow.h"
#include "kernel/integrator/volume_stack.h"

CCL_NAMESPACE_BEGIN

#ifdef __VOLUME__
struct NativeFogSampleVolume {
  uint reflection_offset;
  float density;
  uint flags;
  float span;
  int light_index;
};

template<bool shadow, typename IntegratorGenericState>
ccl_device_inline NativeFogSampleVolume native_fog_sample_volume(KernelGlobals kg,
                                                               IntegratorGenericState state,
                                                               const uint local_count,
                                                               const uint index,
                                                               const float span,
                                                               const float previous_depth)
{
  if (index < local_count) {
    const VolumeStack entry = volume_stack_read<shadow>(state, index);
    if (entry.shader != SHADER_NONE && entry.object != OBJECT_NONE) {
      const ccl_global KernelObject &object = kernel_data_fetch(objects, entry.object);
      if ((object.native_fog_flags & (NATIVE_VOLUME_MIST | NATIVE_FOG_SAMPLED)) ==
          (NATIVE_VOLUME_MIST | NATIVE_FOG_SAMPLED))
      {
        const ccl_global KernelNativeGlobalVolume &mist = kernel_data_fetch(
            native_global_volumes, object.native_mist.index);
        return {mist.native_fog_reflection_offset,
                mist.native_mist.density,
                mist.native_fog_flags,
                span,
                object.native_fog_light_index};
      }
      const float covered_span = native_fog_bounded_span(
          span, previous_depth, object.native_fog_min_depth, object.native_fog_max_depth);
      return {object.native_fog_reflection_offset,
              object.native_fog.density,
              object.native_fog_flags,
              covered_span,
              object.native_fog_light_index};
    }
  }
  else {
    const ccl_global KernelNativeGlobalVolume &volume = kernel_data_fetch(
        native_global_volumes, index - local_count);
    if (volume.native_fog_flags & NATIVE_FOG_SAMPLED) {
      return {volume.native_fog_reflection_offset,
              volume.native_fog.density,
              volume.native_fog_flags,
              min(span, volume.max_depth - previous_depth) -
                  max(0.0f, volume.min_depth - previous_depth),
              -1};
    }
  }
  return {NATIVE_FOG_NO_REFLECTION, 0.0f, 0, 0.0f, -1};
}

ccl_device_inline bool native_fog_volume_has_samples(const NativeFogSampleVolume volume)
{
  return (volume.flags & NATIVE_FOG_SAMPLED) &&
         volume.reflection_offset != NATIVE_FOG_NO_REFLECTION && volume.density > 0.0f &&
         volume.span > 0.0f;
}

ccl_device_inline void native_fog_start_samples(KernelGlobals kg,
                                              IntegratorState state,
                                              const ccl_private Ray *ray,
                                              const float start,
                                              const float previous_depth,
                                              const float sampled_mist_gain)
{
  const float span = ray->tmax - start;
  if (span <= 1.0e-5f) {
    return;
  }

  uint local_count = 0;
  while (local_count < kernel_data.volume_stack_size &&
         volume_stack_read<false>(state, local_count).shader != SHADER_NONE)
  {
    local_count++;
  }
  const uint volume_count = local_count + kernel_data.native_global_volume_count;
  uint volume_index = 0;
  for (; volume_index < volume_count; volume_index++) {
    if (native_fog_volume_has_samples(
            native_fog_sample_volume<false>(kg, state, local_count, volume_index, span, previous_depth)))
    {
      break;
    }
  }
  if (volume_index == volume_count) {
    return;
  }

  /* Cone base is a diameter at the ray origin and tangent describes a half-angle.
   * Straight transmission keeps the ray origin and advances the segment start. */
  const float2 cone = INTEGRATOR_STATE(state, path, native_fog_cone);
  const float tangent = cone.x >= 0.0f ?
                            cone.x :
                            kernel_data_fetch(native_volume_data, NATIVE_FOG_SAMPLING_CONE_TANGENT);
  float base = cone.x >= 0.0f ?
                   cone.y :
                   kernel_data_fetch(native_volume_data, NATIVE_FOG_SAMPLING_CONE_BASE);
#ifdef __RAY_DIFFERENTIALS__
  if (cone.x < 0.0f && INTEGRATOR_STATE(state, path, bounce) > 0) {
    base = fmaxf(base, 2.0f * ray->dP);
  }
#endif
  const float near_footprint = base + 2.0f * tangent * start;
  const float multiplier = kernel_data_fetch(native_volume_data, NATIVE_FOG_SAMPLING_STEP_MULTIPLIER);
  const float max_steps = kernel_data_fetch(native_volume_data, NATIVE_FOG_SAMPLING_MAX_STEPS);
  const float step = near_footprint <= 1.0e-5f ?
                         span :
                         min(span, max(multiplier * near_footprint, span / max_steps));

  /* The shadow work item can outlive the camera path on a wavefront device. */
  IntegratorShadowState shadow = integrator_shadow_path_init(
      kg, state, DEVICE_KERNEL_INTEGRATOR_SHADE_SHADOW, false);
  integrator_state_copy_volume_stack_to_shadow(kg, shadow, state);
  INTEGRATOR_STATE_WRITE(shadow, shadow_path, native_fog_sample_status) = NATIVE_FOG_SAMPLE_START;
  INTEGRATOR_STATE_WRITE(shadow, shadow_path, native_fog_sample_local_count) = local_count;
  INTEGRATOR_STATE_WRITE(shadow, shadow_path, native_fog_sample_volume) = volume_index;
  INTEGRATOR_STATE_WRITE(shadow, shadow_path, native_fog_sample_light) = 0;
  INTEGRATOR_STATE_WRITE(shadow, shadow_path, native_fog_sample_origin) = ray->P + ray->D * start;
  INTEGRATOR_STATE_WRITE(shadow, shadow_path, native_fog_sample_direction) = ray->D;
  INTEGRATOR_STATE_WRITE(shadow, shadow_path, native_fog_sample_result) = zero_float3();
  INTEGRATOR_STATE_WRITE(shadow, shadow_path, native_fog_sample_throughput) = INTEGRATOR_STATE(
      state, path, throughput);
  INTEGRATOR_STATE_WRITE(shadow, shadow_path, native_fog_sample_span) = span;
  INTEGRATOR_STATE_WRITE(shadow, shadow_path, native_fog_sample_mist_gain) = sampled_mist_gain;
  INTEGRATOR_STATE_WRITE(shadow, shadow_path, native_fog_sample_remaining) = span;
  INTEGRATOR_STATE_WRITE(shadow, shadow_path, native_fog_sample_initial_step) = step;
  INTEGRATOR_STATE_WRITE(shadow, shadow_path, native_fog_sample_step) = step;
  INTEGRATOR_STATE_WRITE(shadow, shadow_path, native_fog_sample_previous_depth) = previous_depth;
  INTEGRATOR_STATE_WRITE(shadow, shadow_path, native_fog_sample_far_footprint) =
      base + 2.0f * tangent * ray->tmax;
  INTEGRATOR_STATE_WRITE(shadow, shadow_path, native_fog_sample_cone_tangent) = tangent;
  INTEGRATOR_STATE_WRITE(shadow, shadow_path, native_fog_sample_rng_offset) = INTEGRATOR_STATE(
      state, path, rng_offset);
  INTEGRATOR_STATE_WRITE(shadow, shadow_path, native_fog_sample_transparent_bounce) =
      INTEGRATOR_STATE(state, path, transparent_bounce);
  INTEGRATOR_STATE_WRITE(shadow, shadow_path, native_fog_sample_volume_bounce) = INTEGRATOR_STATE(
      state, path, volume_bounds_bounce);
  INTEGRATOR_STATE_WRITE(shadow, shadow_path, native_fog_sample_recursion_remaining) =
      kernel_data.integrator.native_surface_recursion_limit >= 0 ?
          INTEGRATOR_STATE(shadow, shadow_path, native_recursion_remaining) :
          0;
  INTEGRATOR_STATE_WRITE(shadow, shadow_path, render_pixel_index) = INTEGRATOR_STATE(
      state, path, render_pixel_index);
  INTEGRATOR_STATE_WRITE(shadow, shadow_path, sample) = INTEGRATOR_STATE(state, path, sample);
  INTEGRATOR_STATE_WRITE(shadow, shadow_path, rng_pixel) = INTEGRATOR_STATE(state, path, rng_pixel);
  INTEGRATOR_STATE_WRITE(shadow, shadow_path, flag) = INTEGRATOR_STATE(state, path, flag);
  INTEGRATOR_STATE_WRITE(shadow, shadow_path, visibility) = INTEGRATOR_STATE(state, path, visibility);
  INTEGRATOR_STATE_WRITE(shadow, shadow_path, bounce) = INTEGRATOR_STATE(state, path, bounce);
  INTEGRATOR_STATE_WRITE(shadow, shadow_path, diffuse_bounce) = INTEGRATOR_STATE(
      state, path, diffuse_bounce);
  INTEGRATOR_STATE_WRITE(shadow, shadow_path, glossy_bounce) = INTEGRATOR_STATE(
      state, path, glossy_bounce);
  INTEGRATOR_STATE_WRITE(shadow, shadow_path, transmission_bounce) = INTEGRATOR_STATE(
      state, path, transmission_bounce);
  if (kernel_data.kernel_features & KERNEL_FEATURE_NODE_PORTAL) {
    INTEGRATOR_STATE_WRITE(shadow, shadow_path, portal_bounce) = INTEGRATOR_STATE(
        state, path, portal_bounce);
  }
  INTEGRATOR_STATE_WRITE(shadow, shadow_ray, time) = ray->time;
}

ccl_device_inline bool native_fog_sample_active(KernelGlobals kg, ConstIntegratorShadowState state)
{
  return (kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_FOG_SAMPLED) &&
         INTEGRATOR_STATE(state, shadow_path, native_fog_sample_status) != NATIVE_FOG_SAMPLE_INACTIVE;
}

ccl_device_inline float native_fog_sample_gain(const NativeFogSampleVolume volume)
{
  /* Match the unclamped native direct-light gain, with the same rounding as midpoint Fog. */
  volatile float scaled_density = volume.density * 0.01f;
  scaled_density = scaled_density * volume.density;
  const float optical_depth = scaled_density * volume.span;
  return (volume.flags & NATIVE_FOG_LOGARITHMIC) ? 1.5f * (1.0f - expf(-optical_depth)) :
                                                   optical_depth;
}

ccl_device_inline void native_fog_sample_set_ray(KernelGlobals kg,
                                                IntegratorShadowState state,
                                                const float3 point,
                                                const float3 direction,
                                                const float min_distance,
                                                const float distance,
                                                const float3 illumination)
{
  Ray ray ccl_optional_struct_init;
  ray.P = point;
  ray.D = direction;
  ray.tmin = min_distance;
  ray.tmax = distance;
  ray.time = INTEGRATOR_STATE(state, shadow_ray, time);
#ifdef __RAY_DIFFERENTIALS__
  ray.dP = INTEGRATOR_STATE(state, shadow_path, native_fog_sample_far_footprint);
  ray.dD = INTEGRATOR_STATE(state, shadow_path, native_fog_sample_cone_tangent);
#endif
  ray.self = {PRIM_NONE, OBJECT_NONE, PRIM_NONE, OBJECT_NONE};
  integrator_state_write_shadow_ray(kg, state, &ray);
  integrator_state_write_shadow_ray_self(state, &ray);
  INTEGRATOR_STATE_WRITE(state, shadow_path, packed_num_hits) = 0;
  INTEGRATOR_STATE_WRITE(state, shadow_path, throughput) = rgb_to_spectrum(illumination);
  INTEGRATOR_STATE_WRITE(state, shadow_path, native_recursion_remaining) = INTEGRATOR_STATE(
      state, shadow_path, native_fog_sample_recursion_remaining);
  INTEGRATOR_STATE_WRITE(state, shadow_path, transparent_bounce) = INTEGRATOR_STATE(
      state, shadow_path, native_fog_sample_transparent_bounce);
  INTEGRATOR_STATE_WRITE(state, shadow_path, volume_bounds_bounce) = INTEGRATOR_STATE(
      state, shadow_path, native_fog_sample_volume_bounce);
  INTEGRATOR_STATE_WRITE(state, shadow_path, rng_offset) = INTEGRATOR_STATE(
      state, shadow_path, native_fog_sample_rng_offset);
}

ccl_device_inline bool native_fog_shadow_above_threshold(const float3 color, const float threshold)
{
  return fabsf(color.x) > 0.50f * threshold || fabsf(color.y) > 0.325f * threshold ||
         fabsf(color.z) > threshold;
}

ccl_device_inline float3 native_fog_sample_point(ConstIntegratorShadowState state)
{
  const float3 origin = INTEGRATOR_STATE(state, shadow_path, native_fog_sample_origin);
  const float3 direction = INTEGRATOR_STATE(state, shadow_path, native_fog_sample_direction);
  const float remaining = INTEGRATOR_STATE(state, shadow_path, native_fog_sample_remaining);
  const float step = INTEGRATOR_STATE(state, shadow_path, native_fog_sample_step);
  return origin + direction * (remaining - 0.5f * step);
}

ccl_device_inline uint native_fog_buffer_light_offset(ConstIntegratorShadowState state)
{
  const uint next_light = INTEGRATOR_STATE(state, shadow_path, native_fog_sample_light);
  return NATIVE_FOG_LIGHTS_START + (next_light - 1) * NATIVE_FOG_LIGHT_SIZE;
}

/* Align with the native UInt16 truncation on Metal, where double is unavailable.
 * The scale is represented in units of 2^-36. Split the product at bit 32 so the
 * significand multiplication does not overflow and then perform the binary shift. */
ccl_device_inline uint native_fog_buffer_quantize(const float value, const uint64_t scale)
{
  const uint bits = __float_as_uint(value);
  const uint exponent = (bits >> 23) & 0xffu;
  const int shift = 127 + 23 + 36 - int(exponent);
  if (exponent == 0 || exponent == 0xffu || shift >= 96 || shift <= -16) {
    return 0;
  }

  const uint significand = 0x800000u | (bits & 0x7fffffu);
  const uint64_t low = uint64_t(significand) * uint(scale);
  const uint64_t high = uint64_t(significand) * (scale >> 32) + (low >> 32);
  uint truncated;
  if (shift >= 32) {
    truncated = uint(high >> (shift - 32));
  }
  else if (shift >= 0) {
    truncated = uint((high << (32 - shift)) | ((low & 0xffffffffu) >> shift));
  }
  else {
    truncated = uint(low) << (-shift);
  }
  return ((bits & 0x80000000u) ? -truncated : truncated) & 0xffffu;
}

ccl_device_inline uint native_fog_buffer_table_start(KernelGlobals kg)
{
  const uint lights = uint(kernel_data_fetch(native_volume_data, NATIVE_FOG_LIGHT_COUNT));
  return NATIVE_FOG_LIGHTS_START + lights * NATIVE_FOG_LIGHT_SIZE;
}

ccl_device_inline float native_fog_buffer_asin(KernelGlobals kg, const float sine)
{
  /* UInt16 coordinate = trunc((sine + 1) * 65535 / 2), six interpolation bits. */
  const uint bin = native_fog_buffer_quantize(sine + 1.0f, 0x7fff800000000ull);
  const uint offset = native_fog_buffer_table_start(kg) + 2 * (bin >> 6);
  const float endpoint = kernel_data_fetch(native_volume_data, offset);
  const float slope = kernel_data_fetch(native_volume_data, offset + 1);
  return endpoint + float(bin & 63u) * slope;
}

ccl_device_inline float2 native_fog_buffer_sincos(KernelGlobals kg, const float angle)
{
  const float wrapped = angle < 0.0f ? angle + (2.0f * M_PI_F) : angle;
  /* UInt16 coordinate = trunc(angle * 65535 / (2*pi)), eight interpolation bits. */
  const uint bin = native_fog_buffer_quantize(wrapped, 0x28be381d32b57ull);
  const uint offset = native_fog_buffer_table_start(kg) + NATIVE_FOG_BUFFER_SINCOS_OFFSET +
                      4 * (bin >> 8);
  const float sine = kernel_data_fetch(native_volume_data, offset);
  const float cosine = kernel_data_fetch(native_volume_data, offset + 1);
  const float sine_slope = kernel_data_fetch(native_volume_data, offset + 2);
  const float cosine_slope = kernel_data_fetch(native_volume_data, offset + 3);
  const float fraction = float(bin & 255u);
  return make_float2(sine + fraction * sine_slope, cosine + fraction * cosine_slope);
}

ccl_device_inline void native_fog_buffer_set_probe(KernelGlobals kg,
                                                  IntegratorShadowState state,
                                                  const uint offset)
{
  const uint corner = INTEGRATOR_STATE(state, shadow_path, native_fog_buffer_corner);
  float3 light = native_fog_reflection_rgb(kg, offset + NATIVE_FOG_LIGHT_POSITION);
  float3 direction;
  if (kernel_data_fetch(native_volume_data, offset + NATIVE_FOG_LIGHT_OUTER) == -2.0f) {
    const float3 inward = native_fog_reflection_rgb(kg, offset + NATIVE_FOG_LIGHT_BUFFER_INWARD);
    direction = -inward;
    if (corner == 4) {
      const float3 point = native_fog_sample_point(state);
      light = point + inward * dot(light - point, inward);
    }
    else {
      const float2 uv = INTEGRATOR_STATE(state, shadow_path, native_fog_buffer_uv);
      const float3 up = native_fog_reflection_rgb(kg, offset + NATIVE_FOG_LIGHT_BUFFER_UPWARD);
      const float3 right = normalize(cross(inward, up));
      const float spacing = 8.0f * kernel_data_fetch(native_volume_data, NATIVE_FOG_SAMPLING_BUFFER_SOFTNESS);
      light += spacing * (right * (floorf(uv.x) + float(corner & 1)) +
                          up * (floorf(uv.y) + float(corner >> 1)));
    }
  }
  else if (corner == 4) {
    /* Native's out-of-grid probe uses the unquantized light-to-point direction. */
    direction = normalize(native_fog_sample_point(state) - light);
  }
  else {
    const float2 uv = INTEGRATOR_STATE(state, shadow_path, native_fog_buffer_uv);
    const float scale = kernel_data_fetch(native_volume_data, NATIVE_FOG_SAMPLING_BUFFER_ANGLE_SCALE);
    const float2 u = native_fog_buffer_sincos(kg, (floorf(uv.x) + float(corner & 1)) * scale);
    const float2 v = native_fog_buffer_sincos(kg, (floorf(uv.y) + float(corner >> 1)) * scale);
    const float3 inward = native_fog_reflection_rgb(kg, offset + NATIVE_FOG_LIGHT_BUFFER_INWARD);
    const float3 upward = native_fog_reflection_rgb(kg, offset + NATIVE_FOG_LIGHT_BUFFER_UPWARD);
    const float3 right = normalize(cross(inward, upward));
    direction = normalize(v.y * (right * u.x + inward * u.y) + upward * v.x);
  }

  Ray ray ccl_optional_struct_init;
  ray.P = light;
  ray.D = direction;
  ray.tmin = kernel_data_fetch(native_volume_data, NATIVE_FOG_SAMPLING_RAY_MIN_DISTANCE);
  ray.tmax = FLT_MAX;
  ray.time = INTEGRATOR_STATE(state, shadow_ray, time);
#ifdef __RAY_DIFFERENTIALS__
  ray.dP = 0.0f;
  ray.dD = 0.0f;
#endif
  ray.self = {PRIM_NONE, OBJECT_NONE, PRIM_NONE, OBJECT_NONE};
  integrator_state_write_shadow_ray(kg, state, &ray);
  integrator_state_write_shadow_ray_self(state, &ray);
  INTEGRATOR_STATE_WRITE(state, shadow_path, packed_num_hits) = 0;
  integrator_shadow_path_next(
      state, DEVICE_KERNEL_INTEGRATOR_SHADE_SHADOW, DEVICE_KERNEL_INTEGRATOR_INTERSECT_SHADOW);
}

ccl_device_inline bool native_fog_buffer_start(KernelGlobals kg,
                                               IntegratorShadowState state,
                                               const uint offset,
                                               const float3 direction_from_light)
{
  const float softness = kernel_data_fetch(native_volume_data, NATIVE_FOG_SAMPLING_BUFFER_SOFTNESS);
  const float3 inward = native_fog_reflection_rgb(kg, offset + NATIVE_FOG_LIGHT_BUFFER_INWARD);
  if (softness == 0.0f || is_zero(inward)) {
    return false;
  }
  const float3 upward = native_fog_reflection_rgb(kg, offset + NATIVE_FOG_LIGHT_BUFFER_UPWARD);
  const float3 right = normalize(cross(inward, upward));
  float u, v;
  if (kernel_data_fetch(native_volume_data, offset + NATIVE_FOG_LIGHT_OUTER) == -2.0f) {
    const float3 delta = native_fog_sample_point(state) -
                         native_fog_reflection_rgb(kg, offset + NATIVE_FOG_LIGHT_POSITION);
    const float scale = 1.0f / (8.0f * softness);
    u = dot(delta, right) * scale;
    v = dot(delta, upward) * scale;
  }
  else {
    const float scale = kernel_data_fetch(native_volume_data, NATIVE_FOG_SAMPLING_BUFFER_GRID_SCALE);
    const float distance = len(direction_from_light);
    const float vertical = dot(direction_from_light, upward);
    u = atan2f(dot(direction_from_light, right), dot(direction_from_light, inward)) * scale;
    const float elevation = fabsf(vertical) < distance ?
                                native_fog_buffer_asin(kg, vertical / distance) :
                                (vertical < 0.0f ? -M_PI_2_F : M_PI_2_F);
    v = elevation * scale;
  }
  INTEGRATOR_STATE_WRITE(state, shadow_path, native_fog_buffer_uv) = make_float2(u, v);
  INTEGRATOR_STATE_WRITE(state, shadow_path, native_fog_buffer_corner) =
      (u >= -2000.0f && u < 2000.0f && v >= -2000.0f && v < 2000.0f) ? 0 : 4;
  INTEGRATOR_STATE_WRITE(state, shadow_path, native_fog_buffer_visibility) = 0.0f;
  INTEGRATOR_STATE_WRITE(state, shadow_path, native_fog_sample_status) = NATIVE_FOG_SAMPLE_BUFFER_PROBE;
  native_fog_buffer_set_probe(kg, state, offset);
  return true;
}

ccl_device_inline void native_fog_advance_samples(KernelGlobals kg,
                                                IntegratorShadowState state,
                                                ccl_global float *ccl_restrict render_buffer,
                                                const bool candidate_visible)
{
  float3 result = INTEGRATOR_STATE(state, shadow_path, native_fog_sample_result);
  if (candidate_visible) {
    const float3 coefficient = INTEGRATOR_STATE(state, shadow_path, native_fog_sample_coefficient);
    result += coefficient * spectrum_to_rgb(INTEGRATOR_STATE(state, shadow_path, throughput));
  }

  const float3 origin = INTEGRATOR_STATE(state, shadow_path, native_fog_sample_origin);
  const float3 direction = INTEGRATOR_STATE(state, shadow_path, native_fog_sample_direction);
  const float span = INTEGRATOR_STATE(state, shadow_path, native_fog_sample_span);
  const float previous_depth = INTEGRATOR_STATE(state, shadow_path, native_fog_sample_previous_depth);
  const float initial_step = INTEGRATOR_STATE(state, shadow_path, native_fog_sample_initial_step);
  const uint local_count = INTEGRATOR_STATE(state, shadow_path, native_fog_sample_local_count);
  const uint volume_count = local_count + kernel_data.native_global_volume_count;
  const uint light_count = uint(kernel_data_fetch(native_volume_data, NATIVE_FOG_LIGHT_COUNT));
  const float ray_min = kernel_data_fetch(native_volume_data, NATIVE_FOG_SAMPLING_RAY_MIN_DISTANCE);
  const bool shadows = kernel_data_fetch(native_volume_data, NATIVE_FOG_SAMPLING_SHADOWS) != 0.0f;

  uint volume_index = INTEGRATOR_STATE(state, shadow_path, native_fog_sample_volume);
  uint light_index = INTEGRATOR_STATE(state, shadow_path, native_fog_sample_light);
  float remaining = INTEGRATOR_STATE(state, shadow_path, native_fog_sample_remaining);
  float step = INTEGRATOR_STATE(state, shadow_path, native_fog_sample_step);

  for (; volume_index < volume_count; volume_index++, remaining = span, step = initial_step) {
    const NativeFogSampleVolume volume = native_fog_sample_volume<true>(
        kg, state, local_count, volume_index, span, previous_depth);
    if (!native_fog_volume_has_samples(volume)) {
      continue;
    }
    const float3 tint = native_fog_reflection_rgb(
        kg, volume.reflection_offset + NATIVE_FOG_POSITIONAL_TINT_OFFSET);
    const float gain = (volume.flags & NATIVE_VOLUME_MIST) ?
                           INTEGRATOR_STATE(state, shadow_path, native_fog_sample_mist_gain) :
                           native_fog_sample_gain(volume);
    if ((volume.flags & NATIVE_VOLUME_MIST) && gain == 0.0f) {
      continue;
    }
    const float3 direct = native_fog_reflection_rgb(kg,
                                                   volume.reflection_offset + NATIVE_FOG_DIRECT_OFFSET);
    for (;;) {
      const float illuminated_gain = gain * (step / span);
      if (light_index == 0) {
        result += direct * illuminated_gain;
      }

      if (!is_zero(tint)) {
        /* Native illuminates the full geometric span from the far side, then weights by span. */
        const float3 point = origin + direction * (remaining - 0.5f * step);
        const float3 coefficient = tint * illuminated_gain;
        for (; light_index < light_count; light_index++) {
          if (volume.light_index >= 0 && light_index != uint(volume.light_index)) {
            continue;
          }
          const uint offset = NATIVE_FOG_LIGHTS_START + light_index * NATIVE_FOG_LIGHT_SIZE;
          float3 to_light;
          float distance;
          const float3 illumination = native_fog_light_illumination(
              kg, offset, point, &to_light, &distance);
          if (is_zero(illumination)) {
            continue;
          }
          if (shadows && distance > ray_min &&
              kernel_data_fetch(native_volume_data, offset + NATIVE_FOG_LIGHT_CAST_SHADOWS) != 0.0f)
          {
            if ((kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_FOG_SHADOW_BUFFER) &&
                kernel_data_fetch(native_volume_data, offset + NATIVE_FOG_LIGHT_OUTER) == -2.0f &&
                dot(native_fog_reflection_rgb(kg, offset + NATIVE_FOG_LIGHT_POSITION) - point,
                    to_light) <= 0.0f)
            {
              const float threshold = kernel_data_fetch(
                  native_volume_data, offset + NATIVE_FOG_LIGHT_SHADOW_TRANSMISSION_THRESHOLD);
              if (native_fog_shadow_above_threshold(illumination, threshold)) {
                result += illumination * coefficient;
              }
              continue;
            }
            native_fog_sample_set_ray(
                kg, state, point, to_light / distance, ray_min, distance, illumination);
            INTEGRATOR_STATE_WRITE(state, shadow_path, native_fog_sample_volume) = volume_index;
            INTEGRATOR_STATE_WRITE(state, shadow_path, native_fog_sample_light) = light_index + 1;
            INTEGRATOR_STATE_WRITE(state, shadow_path, native_fog_sample_remaining) = remaining;
            INTEGRATOR_STATE_WRITE(state, shadow_path, native_fog_sample_step) = step;
            INTEGRATOR_STATE_WRITE(state, shadow_path, native_fog_sample_result) = result;
            INTEGRATOR_STATE_WRITE(state, shadow_path, native_fog_sample_coefficient) = coefficient;
            INTEGRATOR_STATE_WRITE(state, shadow_path, native_fog_sample_shadow_threshold) =
                kernel_data_fetch(native_volume_data,
                                  offset + NATIVE_FOG_LIGHT_SHADOW_TRANSMISSION_THRESHOLD);
            if ((kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_FOG_SHADOW_BUFFER) &&
                native_fog_buffer_start(kg, state, offset, -to_light))
            {
              return;
            }
            INTEGRATOR_STATE_WRITE(state, shadow_path, native_fog_sample_status) =
                NATIVE_FOG_SAMPLE_TRACING;
            integrator_shadow_path_next(
                state, DEVICE_KERNEL_INTEGRATOR_SHADE_SHADOW, DEVICE_KERNEL_INTEGRATOR_INTERSECT_SHADOW);
            return;
          }
          result += illumination * coefficient;
        }
      }
      light_index = 0;
      remaining -= step;
      if (remaining < 0.25f * step) {
        break;
      }
      if (remaining < 1.5f * step) {
        step = remaining;
      }
    }
  }

  if (!is_zero(result)) {
    const Spectrum incoming = INTEGRATOR_STATE(state, shadow_path, native_fog_sample_throughput);
    film_write_combined_pass(kg,
                             INTEGRATOR_STATE(state, shadow_path, visibility),
                             INTEGRATOR_STATE(state, shadow_path, flag),
                             INTEGRATOR_STATE(state, shadow_path, sample),
                             incoming * rgb_to_spectrum(result),
                             film_pass_pixel_render_buffer_shadow(kg, state, render_buffer));
  }
  integrator_shadow_path_terminate(state, DEVICE_KERNEL_INTEGRATOR_SHADE_SHADOW);
}
ccl_device_inline void native_fog_finish_buffer_probe(KernelGlobals kg,
                                                      IntegratorShadowState state,
                                                      ccl_global float *ccl_restrict render_buffer,
                                                      const float depth,
                                                      const bool transmissive)
{
  const uint offset = native_fog_buffer_light_offset(state);
  const float3 point = native_fog_sample_point(state);
  const float3 light = native_fog_reflection_rgb(kg, offset + NATIVE_FOG_LIGHT_POSITION);
  const float3 to_light = light - point;
  const bool sun = kernel_data_fetch(native_volume_data, offset + NATIVE_FOG_LIGHT_OUTER) == -2.0f;
  const float3 inward = native_fog_reflection_rgb(kg, offset + NATIVE_FOG_LIGHT_BUFFER_INWARD);
  const float distance = sun ? dot(to_light, inward) : len(to_light);
  const uint corner = INTEGRATOR_STATE(state, shadow_path, native_fog_buffer_corner);
  const float threshold = INTEGRATOR_STATE(state, shadow_path, native_fog_sample_shadow_threshold);
  const float3 color = spectrum_to_rgb(INTEGRATOR_STATE(state, shadow_path, throughput));

  if (transmissive) {
    /* The lower-left probe controls the fallback independently of the query depth. */
    const float near = kernel_data_fetch(native_volume_data, NATIVE_FOG_SAMPLING_RAY_MIN_DISTANCE);
    native_fog_sample_set_ray(kg, state, point, sun ? inward : to_light / distance, near,
                              sun ? len(to_light) : distance, color);
    INTEGRATOR_STATE_WRITE(state, shadow_path, native_fog_sample_status) = NATIVE_FOG_SAMPLE_TRACING;
    integrator_shadow_path_next(
        state, DEVICE_KERNEL_INTEGRATOR_SHADE_SHADOW, DEVICE_KERNEL_INTEGRATOR_INTERSECT_SHADOW);
    return;
  }

  float visibility;
  if (corner == 4) {
    visibility = depth < distance * 0.999f ? 0.0f : 1.0f;
  }
  else {
    const float2 uv = INTEGRATOR_STATE(state, shadow_path, native_fog_buffer_uv);
    const float u = uv.x - floorf(uv.x);
    const float v = uv.y - floorf(uv.y);
    const float weight = (corner & 1 ? u : 1.0f - u) * (corner & 2 ? v : 1.0f - v);
    visibility = INTEGRATOR_STATE(state, shadow_path, native_fog_buffer_visibility);
    if (!(depth < (distance * 0.999f) * 0.999f)) {
      visibility += weight;
    }
    if (corner < 3) {
      INTEGRATOR_STATE_WRITE(state, shadow_path, native_fog_buffer_visibility) = visibility;
      INTEGRATOR_STATE_WRITE(state, shadow_path, native_fog_buffer_corner) = corner + 1;
      native_fog_buffer_set_probe(kg, state, offset);
      return;
    }
    visibility = sqr(visibility);
  }
  const float3 filtered = color * visibility;
  INTEGRATOR_STATE_WRITE(state, shadow_path, throughput) = rgb_to_spectrum(filtered);
  native_fog_advance_samples(
      kg, state, render_buffer, native_fog_shadow_above_threshold(filtered, threshold));
}

#endif /* __VOLUME__ */

CCL_NAMESPACE_END
