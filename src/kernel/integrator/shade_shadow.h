/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "kernel/integrator/guiding.h"
#include "kernel/integrator/shade_volume.h"
#include "kernel/integrator/surface_shader.h"
#include "kernel/integrator/volume_stack.h"

#include "kernel/geom/shader_data.h"
#include "kernel/light/sample.h"

CCL_NAMESPACE_BEGIN

enum TransparentShadowEvalResult {
  TRANSPARENT_SHADOW_EVAL_CONTINUE = 0,
  TRANSPARENT_SHADOW_EVAL_OPAQUE = 1,
  TRANSPARENT_SHADOW_EVAL_CACHE_MISS = 2,
};

#ifdef __KERNEL_GPU__
/* Assume we can pack num hits into 12 bits, so that we can also store resume hits
 * and skip volume in the 16 bit num_hits. */
#  define SHADOW_HIT_COUNT_BITS_GPU 12
#  define SHADOW_HIT_COUNT_MASK_GPU ((1 << SHADOW_HIT_COUNT_BITS_GPU) - 1)
#  define SHADOW_RESUME_BITS_GPU 3
#  define SHADOW_RESUME_MASK_GPU ((1 << SHADOW_RESUME_BITS_GPU) - 1)

/* +1 is for the extra loop iteration for the final volume segment. */
static_assert(INTEGRATOR_SHADOW_ISECT_SIZE_GPU + 1 < (1 << SHADOW_RESUME_BITS_GPU),
              "INTEGRATOR_SHADOW_ISECT_SIZE_GPU too large for resume_hit bits");
#endif

ccl_device_inline uint shadow_num_hits_get(const uint packed_num_hits)
{
#ifdef __KERNEL_GPU__
  return packed_num_hits & SHADOW_HIT_COUNT_MASK_GPU;
#else
  return packed_num_hits;
#endif
}

ccl_device_inline uint shadow_resume_hit_get(const uint packed_num_hits)
{
#ifdef __KERNEL_GPU__
  return (packed_num_hits >> SHADOW_HIT_COUNT_BITS_GPU) & SHADOW_RESUME_MASK_GPU;
#else
  (void)packed_num_hits;
  return 0;
#endif
}

ccl_device_inline bool shadow_surface_cache_miss_get(const uint packed_num_hits)
{
#ifdef __KERNEL_GPU__
  return (packed_num_hits >> (SHADOW_HIT_COUNT_BITS_GPU + SHADOW_RESUME_BITS_GPU)) & 1;
#else
  (void)packed_num_hits;
  return false;
#endif
}

ccl_device_inline uint shadow_num_hits_pack(const uint num_hits,
                                            const uint resume_hit,
                                            const bool surface_hit)
{
#ifdef __KERNEL_GPU__
  return (num_hits & SHADOW_HIT_COUNT_MASK_GPU) |
         ((resume_hit & SHADOW_RESUME_MASK_GPU) << SHADOW_HIT_COUNT_BITS_GPU) |
         ((surface_hit ? 1u : 0u) << (SHADOW_HIT_COUNT_BITS_GPU + SHADOW_RESUME_BITS_GPU));
#else
  /* Cache miss resume not supported on CPU. */
  kernel_assert(resume_hit == 0 && !surface_hit);
  (void)resume_hit;
  (void)surface_hit;
  return num_hits;
#endif
}

ccl_device_inline bool shadow_intersections_has_remaining(const uint packed_num_hits)
{
  return shadow_num_hits_get(packed_num_hits) >= INTEGRATOR_SHADOW_ISECT_SIZE;
}

#ifdef __TRANSPARENT_SHADOWS__
#  ifdef __VOLUME__
ccl_device_inline float native_shadow_span_start(const IntegratorShadowState state, const int hit)
{
  return (hit == 0) ? INTEGRATOR_STATE(state, shadow_path, native_fog_span_start) :
                      INTEGRATOR_STATE_ARRAY(state, shadow_isect, hit - 1, t);
}

ccl_device_inline bool native_shadow_through_transmit(KernelGlobals kg,
                                                     IntegratorShadowState state,
                                                     const Spectrum transmission)
{
  if (kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_SHADOW_THROUGH) {
    const float threshold = INTEGRATOR_STATE(state, shadow_path, native_shadow_through_threshold);
    if (threshold >= 0.0f && INTEGRATOR_STATE(state, shadow_path, native_shadow_miss_samples) == 1) {
      const float3 color = float3(INTEGRATOR_STATE(state, shadow_path, native_shadow_through_color)) *
                           spectrum_to_rgb(transmission);
      INTEGRATOR_STATE_WRITE(state, shadow_path, native_shadow_through_color) = color;
      return native_fog_shadow_above_threshold(color, threshold);
    }
  }
  return true;
}
#  endif

ccl_device_inline TransparentShadowEvalResult integrate_transparent_surface_shadow(
    KernelGlobals kg, IntegratorShadowState state, const int num_hits, const int hit)
{
  PROFILING_INIT(kg, PROFILING_SHADE_SHADOW_SURFACE);

  /* TODO: does aliasing like this break automatic SoA in CUDA?
   * Should we instead store closures separate from ShaderData?
   *
   * TODO: is it better to declare this outside the loop or keep it local
   * so the compiler can see there is no dependency between iterations? */
  ShaderDataTinyStorage shadow_sd_storage;
  ccl_private ShaderData *shadow_sd = AS_SHADER_DATA(&shadow_sd_storage);

  /* Setup shader data at surface. */
  Intersection isect ccl_optional_struct_init;
  integrator_state_read_shadow_isect(state, &isect, hit);

  Ray ray ccl_optional_struct_init;
  integrator_state_read_shadow_ray(state, &ray);

  shader_setup_from_ray(kg, shadow_sd, &ray, &isect);

  /* Evaluate shader. */
  if (!(shadow_sd->shader_flag & SD_HAS_ONLY_VOLUME)) {
    surface_shader_eval<KERNEL_FEATURE_NODE_MASK_SURFACE_SHADOW>(
        kg, state, shadow_sd, nullptr, PATH_RAY_VISIBILITY_SHADOW, PATH_RAY_FLAG_NONE);
    if (shadow_sd->runtime_flag & SR_CACHE_MISS) {
      /* Store resume state at current hit. */
      INTEGRATOR_STATE_WRITE(state, shadow_path, packed_num_hits) = shadow_num_hits_pack(
          num_hits, hit, true);
      return TRANSPARENT_SHADOW_EVAL_CACHE_MISS;
    }
  }
  else {
    INTEGRATOR_STATE_WRITE(state, shadow_path, volume_bounds_bounce) += 1;
    if (INTEGRATOR_STATE(state, shadow_path, volume_bounds_bounce) > VOLUME_BOUNDS_MAX) {
      return TRANSPARENT_SHADOW_EVAL_OPAQUE;
    }
  }

  /* Compute the surface transfer before the volume test to keep cutoff ordering independent of
   * receiver throughput. */
  const Spectrum transparency = surface_shader_transparency(shadow_sd);
#  ifdef __VOLUME__
  if (!(shadow_sd->shader_flag & SD_HAS_ONLY_VOLUME) &&
      !native_shadow_through_transmit(kg, state, transparency))
  {
    return TRANSPARENT_SHADOW_EVAL_OPAQUE;
  }

  if (native_fog_sample_active(kg, state)) {
    /* Native volume-light rays keep the source stack but skip medium transmission. */
  }
  else if (kernel_data.kernel_features &
           (KERNEL_FEATURE_NATIVE_FOG | KERNEL_FEATURE_NATIVE_GLOBAL_VOLUME))
  {
    const float start = native_shadow_span_start(state, hit);
    const ccl_global KernelObject &object = kernel_data_fetch(objects, isect.object);
    if (start != FLT_MAX) {
      const bool outgoing = (shadow_sd->runtime_flag & SR_BACKFACING) &&
                            !(object.native_fog_flags & NATIVE_SHADOW_TWO_SIDED);
      NativeFogTransmission transmission = {one_spectrum(), 1.0f};
      if (outgoing) {
        if (shadow_sd->shader_flag & SD_HAS_ONLY_VOLUME) {
          transmission = native_object_volume_transmission<true>(
              kg, object, &ray, start, isect.t - start);
        }
      }
      else if (integrator_state_shadow_volume_stack_is_empty(kg, state)) {
        transmission = native_global_volume_transmission<true>(
            kg, &ray, start, isect.t - start, 0.0f);
      }
      else {
        /* The inherited LIFO medium shades the span even if its boundary does not cast shadows. */
        int top = 0;
        while (top + 1 < kernel_data.volume_stack_size &&
               volume_stack_read<true>(state, top + 1).shader != SHADER_NONE)
        {
          top++;
        }
        const VolumeStack medium = volume_stack_read<true>(state, top);
        const ccl_global KernelObject &volume = kernel_data_fetch(objects, medium.object);
        transmission = native_object_volume_transmission<false>(
            kg, volume, &ray, start, isect.t - start);
      }
      INTEGRATOR_STATE_WRITE(state, shadow_path, throughput) *= transmission.color;
      if ((!outgoing || (shadow_sd->shader_flag & SD_HAS_ONLY_VOLUME)) &&
          !native_shadow_through_transmit(kg, state, transmission.color))
      {
        return TRANSPARENT_SHADOW_EVAL_OPAQUE;
      }
      if ((shadow_sd->shader_flag & SD_HAS_ONLY_VOLUME) &&
          (object.native_fog_flags & NATIVE_FOG_SURFACE_STACK))
      {
        volume_stack_enter_exit<true>(kg, state, shadow_sd);
      }
    }
    /* Ordinary native transparent shadow hits retain their incoming medium. */
  }
  else {
    volume_stack_enter_exit<true>(kg, state, shadow_sd);
  }
#  endif

  /* Disable transparent shadows for ray portals */
  if (shadow_sd->runtime_flag & SR_RAY_PORTAL) {
    return TRANSPARENT_SHADOW_EVAL_OPAQUE;
  }

  const Spectrum throughput = INTEGRATOR_STATE(state, shadow_path, throughput) * transparency;

  if (is_zero(throughput)) {
    return TRANSPARENT_SHADOW_EVAL_OPAQUE;
  }
#  ifdef __VOLUME__
  if (native_fog_sample_active(kg, state) && !(shadow_sd->shader_flag & SD_HAS_ONLY_VOLUME)) {
    /* Native checks the transmitted light before Fog weight/tint, even for subtractive light. */
    const float threshold = INTEGRATOR_STATE(state, shadow_path, native_fog_sample_shadow_threshold);
    const float3 color = spectrum_to_rgb(throughput);
    if (!native_fog_shadow_above_threshold(color, threshold)) {
      return TRANSPARENT_SHADOW_EVAL_OPAQUE;
    }
  }
#  endif

  INTEGRATOR_STATE_WRITE(state, shadow_path, throughput) = throughput;
  if ((kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_TEXTURE_CONE) &&
      !(shadow_sd->shader_flag & SD_HAS_ONLY_VOLUME)) {
    float3 cone = INTEGRATOR_STATE(state, shadow_path, native_texture_cone);
    if (cone.y >= 0.0f) {
      const bool native_sun_shadow = native_projected_sun_shadows(kg) &&
          INTEGRATOR_STATE(state, shadow_path, native_shadow_through_threshold) >= 0.0f &&
          INTEGRATOR_STATE(state, shadow_path, native_shadow_miss_samples) == 1;
      /* SfRayTracer3 advances the origin by SrDouble(GetInitialRayMinValue()). */
      const bool mapped = kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_CAUSTICS_SHADOWS;
      const float offset_scale = native_sun_shadow && !mapped ? 1.0f : 2.0f;
      cone.z = isect.t + offset_scale * kernel_data.integrator.native_texture_cone_min_distance;
      INTEGRATOR_STATE_WRITE(state, shadow_path, native_texture_cone) = cone;
    }
  }
  if (kernel_data.integrator.native_surface_recursion_limit >= 0) {
    INTEGRATOR_STATE_WRITE(state, shadow_path, native_recursion_remaining) -= 1;
  }
  INTEGRATOR_STATE_WRITE(state, shadow_path, transparent_bounce) += 1;
  INTEGRATOR_STATE_WRITE(state, shadow_path, rng_offset) += PRNG_BOUNCE_NUM;

  return TRANSPARENT_SHADOW_EVAL_CONTINUE;
}

#  ifdef __VOLUME__
ccl_device_inline TransparentShadowEvalResult
integrate_transparent_volume_shadow(KernelGlobals kg,
                                    IntegratorShadowState state,
                                    const int num_hits,
                                    const int hit,
                                    const int num_recorded_hits,
                                    ccl_private Spectrum *ccl_restrict throughput)
{
  PROFILING_INIT(kg, PROFILING_SHADE_SHADOW_VOLUME);

  /* TODO: deduplicate with surface, or does it not matter for memory usage? */
  ShaderDataTinyStorage shadow_sd_storage;
  ccl_private ShaderData *shadow_sd = AS_SHADER_DATA(&shadow_sd_storage);

  /* Setup shader data. */
  Ray ray ccl_optional_struct_init;
  integrator_state_read_shadow_ray(state, &ray);
  ray.self.object = OBJECT_NONE;
  ray.self.prim = PRIM_NONE;
  ray.self.light_object = OBJECT_NONE;
  ray.self.light_prim = PRIM_NONE;
  /* Modify ray position and length to match current segment. */
  ray.tmin = (hit == 0) ? ray.tmin : INTEGRATOR_STATE_ARRAY(state, shadow_isect, hit - 1, t);
  ray.tmax = (hit < num_recorded_hits) ? INTEGRATOR_STATE_ARRAY(state, shadow_isect, hit, t) :
                                         ray.tmax;

  /* `object` is only needed for light tree with light linking, it is irrelevant for shadow. */
  shader_setup_from_volume(shadow_sd, &ray, OBJECT_NONE);

  if (kernel_data.integrator.volume_ray_marching) {
    const float step_size = volume_stack_step_size<true>(kg, state);
    volume_shadow_ray_marching(kg, state, &ray, shadow_sd, throughput, step_size);
  }
  else {
    volume_shadow_null_scattering(kg, state, &ray, shadow_sd, throughput);
  }

  if (is_zero(*throughput)) {
    return TRANSPARENT_SHADOW_EVAL_OPAQUE;
  }

  if (shadow_sd->runtime_flag & SR_CACHE_MISS) {
    /* Store resume state at current hit. */
    INTEGRATOR_STATE_WRITE(state, shadow_path, packed_num_hits) = shadow_num_hits_pack(
        num_hits, hit, false);
    return TRANSPARENT_SHADOW_EVAL_CACHE_MISS;
  }

  return TRANSPARENT_SHADOW_EVAL_CONTINUE;
}
#  endif

ccl_device_inline TransparentShadowEvalResult integrate_transparent_shadow(
    KernelGlobals kg, IntegratorShadowState state, const uint packed_num_hits)
{
  /* Accumulate shadow for transparent surfaces. */
  const uint num_hits = shadow_num_hits_get(packed_num_hits);
  const uint num_recorded_hits = min(num_hits, (uint)INTEGRATOR_SHADOW_ISECT_SIZE);

  /* Resume state from previous cache miss. */
  const uint resume_hit = shadow_resume_hit_get(packed_num_hits);
  const bool cache_miss_surface = shadow_surface_cache_miss_get(packed_num_hits);

  /* Plus one to account for world volume, which has no boundary to hit but casts shadows. */
  for (uint hit = resume_hit; hit < num_recorded_hits + 1; hit++) {
    /* Skip volume if resuming after volume completed but surface had cache miss. */
    const bool skip_volume = (hit == resume_hit) && cache_miss_surface;

    /* Volume shaders. */
    if (!skip_volume &&
        (hit < num_recorded_hits || !shadow_intersections_has_remaining(packed_num_hits)))
    {
#  ifdef __VOLUME__
      if (native_fog_sample_active(kg, state)) {
        /* Skip native medium transmission for every volume-light shadow span. */
      }
      else if (hit == num_recorded_hits &&
               (kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_GLOBAL_VOLUME))
      {
        Ray ray ccl_optional_struct_init;
        integrator_state_read_shadow_ray(state, &ray);
        const float start = native_shadow_span_start(state, hit);
        if (start != FLT_MAX) {
          const float span = min(ray.tmax - start, 1.0e6f);
          Spectrum filter = native_global_volume_transmission<true>(kg, &ray, start, span, 0.0f).color;
          /* A passing miss clears the native shadow flag until a geometry hit restores it.
           * Estimate the unobstructed primary run using the requested distributed count.
           * Secondary and interrupted paths keep full transmission filtering. */
          if ((kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_SHADOW_THROUGH) &&
              hit == 0 && start == 0.0f && INTEGRATOR_STATE(state, shadow_path, bounce) == 0 &&
              INTEGRATOR_STATE(state, shadow_path, transparent_bounce) == 0)
          {
            const int count = INTEGRATOR_STATE(state, shadow_path, native_shadow_miss_samples);
            if (count > 1) {
              const float3 light = INTEGRATOR_STATE(state, shadow_path, native_shadow_through_color);
              const float threshold = INTEGRATOR_STATE(state, shadow_path, native_shadow_through_threshold);
              if (native_fog_shadow_above_threshold(light * spectrum_to_rgb(filter), threshold)) {
                filter = mix(one_spectrum(), filter, 1.0f / count);
              }
            }
          }
          INTEGRATOR_STATE_WRITE(state, shadow_path, throughput) *= filter;
        }
      }
      else if (!(kernel_data.kernel_features &
                 (KERNEL_FEATURE_NATIVE_FOG | KERNEL_FEATURE_NATIVE_GLOBAL_VOLUME)) &&
               !integrator_state_shadow_volume_stack_is_empty(kg, state))
      {
        Spectrum throughput = INTEGRATOR_STATE(state, shadow_path, throughput);
        const TransparentShadowEvalResult result = integrate_transparent_volume_shadow(
            kg, state, num_hits, hit, num_recorded_hits, &throughput);
        if (result != TRANSPARENT_SHADOW_EVAL_CONTINUE) {
          return result;
        }

        INTEGRATOR_STATE_WRITE(state, shadow_path, throughput) = throughput;
      }
#  endif
    }

    /* Surface shaders. */
    if (hit < num_recorded_hits) {
      const TransparentShadowEvalResult result = integrate_transparent_surface_shadow(
          kg, state, num_hits, hit);
      if (result != TRANSPARENT_SHADOW_EVAL_CONTINUE) {
        return result;
      }
    }
    /* Note we do not need to check max_transparent_bounce here, the number
     * of intersections is already limited and made opaque in the
     * INTERSECT_SHADOW kernel. */
  }

  return TRANSPARENT_SHADOW_EVAL_CONTINUE;
}
#endif /* __TRANSPARENT_SHADOWS__ */

#ifdef __VOLUME__
ccl_device_inline void native_fog_shade_buffer_probe(KernelGlobals kg,
                                                     IntegratorShadowState state,
                                                     ccl_global float *ccl_restrict render_buffer)
{
  const bool found = INTEGRATOR_STATE(state, shadow_path, packed_num_hits) != 0;
  float depth = FLT_MAX;
  bool transmissive = false;
  if (found) {
    Intersection hit ccl_optional_struct_init;
    integrator_state_read_shadow_isect(state, &hit, 0);
    depth = INTEGRATOR_STATE(state, shadow_path, native_fog_buffer_depth);
#  ifdef __TRANSPARENT_SHADOWS__
    const uint corner = INTEGRATOR_STATE(state, shadow_path, native_fog_buffer_corner);
    if (corner == 0 || corner == 4) {
      Ray ray ccl_optional_struct_init;
      integrator_state_read_shadow_ray(state, &ray);
      ShaderDataTinyStorage storage;
      ccl_private ShaderData *sd = AS_SHADER_DATA(&storage);
      shader_setup_from_ray(kg, sd, &ray, &hit);
      if (sd->shader_flag & SD_HAS_TRANSPARENT_SHADOW) {
        surface_shader_eval<KERNEL_FEATURE_NODE_MASK_SURFACE_SHADOW>(
            kg, state, sd, nullptr, PATH_RAY_VISIBILITY_SHADOW, PATH_RAY_FLAG_NONE);
        if (sd->runtime_flag & SR_CACHE_MISS) {
          integrator_shadow_path_cache_miss(state, DEVICE_KERNEL_INTEGRATOR_SHADE_SHADOW);
          return;
        }
        const float3 transmitted_white = spectrum_to_rgb(surface_shader_transparency(sd));
        const float threshold = INTEGRATOR_STATE(state, shadow_path, native_fog_sample_shadow_threshold);
        transmissive = !(sd->runtime_flag & SR_RAY_PORTAL) &&
                       native_fog_shadow_above_threshold(transmitted_white, threshold);
      }
    }
#  endif
  }
  native_fog_finish_buffer_probe(kg, state, render_buffer, depth, transmissive);
}
#endif

ccl_device void integrator_shade_shadow(KernelGlobals kg,
                                        IntegratorShadowState state,
                                        ccl_global float *ccl_restrict render_buffer)
{
  PROFILING_INIT(kg, PROFILING_SHADE_SHADOW_SETUP);
#ifdef __VOLUME__
  const bool sampled_fog = native_fog_sample_active(kg, state);
  if (sampled_fog) {
    const uint status = INTEGRATOR_STATE(state, shadow_path, native_fog_sample_status);
    if (status == NATIVE_FOG_SAMPLE_BUFFER_PROBE) {
      native_fog_shade_buffer_probe(kg, state, render_buffer);
      return;
    }
    if (status != NATIVE_FOG_SAMPLE_TRACING) {
      native_fog_advance_samples(kg, state, render_buffer, false);
      return;
    }
  }
#endif
  const uint packed_num_hits = INTEGRATOR_STATE(state, shadow_path, packed_num_hits);

#ifdef __TRANSPARENT_SHADOWS__
  /* Evaluate transparent shadows. */
  const TransparentShadowEvalResult result = integrate_transparent_shadow(
      kg, state, packed_num_hits);
  if (result == TRANSPARENT_SHADOW_EVAL_CACHE_MISS) {
    integrator_shadow_path_cache_miss(state, DEVICE_KERNEL_INTEGRATOR_SHADE_SHADOW);
    return;
  }
  if (result == TRANSPARENT_SHADOW_EVAL_OPAQUE) {
#  ifdef __VOLUME__
    if (sampled_fog) {
      native_fog_advance_samples(kg, state, render_buffer, false);
      return;
    }
#  endif
    integrator_shadow_path_terminate(state, DEVICE_KERNEL_INTEGRATOR_SHADE_SHADOW);
    return;
  }

  kernel_assert(result == TRANSPARENT_SHADOW_EVAL_CONTINUE);
  if ((kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_CAUSTICS_SHADOWS) &&
      (kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_SHADOW_THROUGH) &&
      INTEGRATOR_STATE(state, shadow_path, native_shadow_through_threshold) >= 0.0f &&
      shadow_num_hits_get(packed_num_hits) != 0)
  {
    /* SfRayTracer3 advances by SrDouble(M) and keeps .05 of the initial
     * half-minimum as tnear. Only the origin advance affects the cone. */
    const float last = INTEGRATOR_STATE_ARRAY(state, shadow_isect, 0, t);
    const float next = max(intersection_t_offset(last),
                           last + 2.025f * kernel_data.integrator.native_texture_cone_min_distance);
    if (next < INTEGRATOR_STATE(state, shadow_ray, tmax)) {
      INTEGRATOR_STATE_WRITE(state, shadow_ray, tmin) = next;
      if ((kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_CAP_MINIMUM) &&
          INTEGRATOR_STATE(state, shadow_path, native_cap_near).y > 0.0f)
      {
        const float minimum = kernel_data.integrator.native_texture_cone_min_distance;
        INTEGRATOR_STATE_WRITE(state, shadow_path, native_cap_near) =
            make_float2(max(intersection_t_offset(last), last + 2.0f * minimum), 0.025f * minimum);
      }
      integrator_shadow_path_next(
          state, DEVICE_KERNEL_INTEGRATOR_SHADE_SHADOW, DEVICE_KERNEL_INTEGRATOR_INTERSECT_SHADOW);
      return;
    }
  }
#endif

  if (shadow_intersections_has_remaining(packed_num_hits)) {
    /* Update the ray's intersection minimum and native span start before requeuing it. */
    const float last_hit_t = INTEGRATOR_STATE_ARRAY(
        state, shadow_isect, INTEGRATOR_SHADOW_ISECT_SIZE - 1, t);
    INTEGRATOR_STATE_WRITE(state, shadow_ray, tmin) = intersection_t_offset(last_hit_t);
    if (kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_FOG) {
      INTEGRATOR_STATE_WRITE(state, shadow_path, native_fog_span_start) = last_hit_t;
    }
    integrator_shadow_path_next(
        state, DEVICE_KERNEL_INTEGRATOR_SHADE_SHADOW, DEVICE_KERNEL_INTEGRATOR_INTERSECT_SHADOW);
    return;
  }

#ifdef __VOLUME__
  if (sampled_fog) {
    native_fog_advance_samples(kg, state, render_buffer, true);
    return;
  }
#endif
  guiding_record_direct_light(kg, state);
  film_write_direct_light(kg, state, render_buffer);
  integrator_shadow_path_terminate(state, DEVICE_KERNEL_INTEGRATOR_SHADE_SHADOW);
}

CCL_NAMESPACE_END
