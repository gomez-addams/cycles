/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "kernel/globals.h"
#include "kernel/types.h"

#include "kernel/bvh/bvh.h"

#include "kernel/integrator/state.h"
#include "kernel/integrator/state_flow.h"
#include "kernel/integrator/state_util.h"

CCL_NAMESPACE_BEGIN

/* Visibility for the shadow ray. */
ccl_device_forceinline uint integrate_intersect_shadow_visibility(ConstIntegratorShadowState state)
{
  uint visibility = PATH_RAY_VISIBILITY_SHADOW;

#ifdef __SHADOW_CATCHER__
  const uint32_t path_flag = INTEGRATOR_STATE(state, shadow_path, flag);
  visibility = SHADOW_CATCHER_PATH_VISIBILITY(path_flag, visibility);
#endif

  return visibility;
}

ccl_device bool integrate_intersect_shadow_opaque(KernelGlobals kg,
                                                  IntegratorShadowState state,
                                                  const ccl_private Ray *ray,
                                                  const uint visibility)
{
  /* Mask which will pick only opaque visibility bits from the `visibility`.
   * Calculate the mask at compile time: the visibility will either be a high bits for the shadow
   * catcher objects, or lower bits for the regular objects (there is no need to check the path
   * state here again). */
  constexpr const uint opaque_mask = SHADOW_CATCHER_VISIBILITY_SHIFT(
                                         PATH_RAY_VISIBILITY_SHADOW_OPAQUE) |
                                     PATH_RAY_VISIBILITY_SHADOW_OPAQUE;

  bool opaque_hit;
  if ((kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_CAP_MINIMUM) &&
      INTEGRATOR_STATE(state, shadow_path, native_cap_near).y > 0.0f)
  {
    Intersection isect ccl_optional_struct_init;
    opaque_hit = scene_intersect_with_cap_minimum(
        kg, ray, visibility & opaque_mask, &isect,
        INTEGRATOR_STATE(state, shadow_path, native_cap_near));
  }
  else {
    opaque_hit = scene_intersect_shadow(kg, ray, visibility & opaque_mask);
  }

  /* Only record the number of hits if nothing was hit, so that the shadow shading kernel does not
   * consider any intersections. There is no need to write anything to the state if the hit is
   * opaque because in this case the path is terminated. */
  if (!opaque_hit) {
    INTEGRATOR_STATE_WRITE(state, shadow_path, packed_num_hits) = 0;
  }

  return opaque_hit;
}

ccl_device_forceinline int integrate_shadow_max_transparent_hits(KernelGlobals kg,
                                                                 ConstIntegratorShadowState state)
{
  if (kernel_data.integrator.native_surface_recursion_limit >= 0) {
    return INTEGRATOR_STATE(state, shadow_path, native_recursion_remaining);
  }
  const int transparent_max_bounce = kernel_data.integrator.transparent_max_bounce;
  const int transparent_bounce = INTEGRATOR_STATE(state, shadow_path, transparent_bounce);

  return max(transparent_max_bounce - transparent_bounce, 0);
}

#ifdef __TRANSPARENT_SHADOWS__
#  ifndef __KERNEL_GPU__
ccl_device int shadow_intersections_compare(const void *a, const void *b)
{
  const Intersection *isect_a = (const Intersection *)a;
  const Intersection *isect_b = (const Intersection *)b;

  if (isect_a->t < isect_b->t) {
    return -1;
  }
  if (isect_a->t > isect_b->t) {
    return 1;
  }
  return 0;
}
#  endif

ccl_device_inline void sort_shadow_intersections(IntegratorShadowState state, uint num_hits)
{
  kernel_assert(num_hits > 0);

#  ifdef __KERNEL_GPU__
  /* Use bubble sort which has more friendly memory pattern on GPU. */
  bool swapped;
  do {
    swapped = false;
    for (int j = 0; j < num_hits - 1; ++j) {
      if (INTEGRATOR_STATE_ARRAY(state, shadow_isect, j, t) >
          INTEGRATOR_STATE_ARRAY(state, shadow_isect, j + 1, t))
      {
        struct Intersection tmp_j ccl_optional_struct_init;
        struct Intersection tmp_j_1 ccl_optional_struct_init;
        integrator_state_read_shadow_isect(state, &tmp_j, j);
        integrator_state_read_shadow_isect(state, &tmp_j_1, j + 1);
        integrator_state_write_shadow_isect(state, &tmp_j_1, j);
        integrator_state_write_shadow_isect(state, &tmp_j, j + 1);
        swapped = true;
      }
    }
    --num_hits;
  } while (swapped);
#  else
  Intersection *isect_array = (Intersection *)state->shadow_isect;
  qsort(isect_array, num_hits, sizeof(Intersection), shadow_intersections_compare);
#  endif
}

ccl_device bool integrate_intersect_shadow_transparent(KernelGlobals kg,
                                                       IntegratorShadowState state,
                                                       const ccl_private Ray *ray,
                                                       const uint visibility)
{
  if ((kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_CAUSTICS_SHADOWS) &&
      (kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_SHADOW_THROUGH) &&
      INTEGRATOR_STATE(state, shadow_path, native_shadow_through_threshold) >= 0.0f)
  {
    /* A native mapped shadow advances past a short interval after each blocker.
     * An all-hit occlusion query could terminate on an opaque surface in that interval
     * before the nearer transmissive surface is even visited. Find the nearest first. */
    INTEGRATOR_STATE_WRITE(state, shadow_path, packed_num_hits) = 0;
    if (ray->tmin >= ray->tmax) {
      return false;
    }
    /* Filter noncasters during traversal. Advancing past a noncaster after
     * an all-object query would also discard coincident casting surfaces. */
    Intersection hit ccl_optional_struct_init;
    const float2 cap_near = (kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_CAP_MINIMUM) ?
                                INTEGRATOR_STATE(state, shadow_path, native_cap_near) :
                                zero_float2();
#  ifdef __NATIVE_METAL_ROBUST_BVH__
    hit.prim = PRIM_NONE;
    scene_intersect_with_cap_minimum(kg, ray, visibility, &hit, cap_near);
    if (hit.prim == PRIM_NONE) {
      return false;
    }
#  else
    if (!scene_intersect_with_cap_minimum(kg, ray, visibility, &hit, cap_near)) {
      return false;
    }
#  endif
    if (integrate_shadow_max_transparent_hits(kg, state) <= 0 ||
        !(intersection_get_shader_flags(kg, hit.prim, hit.type) & SD_HAS_TRANSPARENT_SHADOW))
    {
      return true;
    }
    integrator_state_write_shadow_isect(state, &hit, 0);
    INTEGRATOR_STATE_WRITE(state, shadow_path, packed_num_hits) = 1;
    return false;
  }

  /* Limit the number hits to the max transparent bounces allowed and the size that we
   * have available in the integrator state. */
  const uint max_transparent_hits = integrate_shadow_max_transparent_hits(kg, state);
  uint num_hits = 0;
  float3 throughput = one_float3();
  scene_intersect_shadow_all(
      kg, state, ray, visibility, max_transparent_hits, &num_hits, &throughput);

  const bool opaque_hit = is_zero(throughput);

  /* Computed throughput from baked shadow transparency, where we can bypass recording
   * intersections and shader evaluation.
   * The hypothesis here is that the majority of the shadow rays do not hit anything, and the
   * kernel is memory-bound. Try to avoid unnecessary access and writes to the global memory. */
  if (!isequal(throughput, one_float3())) {
    INTEGRATOR_STATE_WRITE(state, shadow_path, throughput) *= throughput;
  }

  if (!opaque_hit) {
    const uint num_recorded_hits = min(num_hits, (uint)INTEGRATOR_SHADOW_ISECT_SIZE);

    if (num_recorded_hits > 0) {
      sort_shadow_intersections(state, num_recorded_hits);
    }

    INTEGRATOR_STATE_WRITE(state, shadow_path, packed_num_hits) = num_hits;
  }
  else {
    INTEGRATOR_STATE_WRITE(state, shadow_path, packed_num_hits) = 0;
  }

  return opaque_hit;
}
#endif

ccl_device void integrator_intersect_shadow(KernelGlobals kg, IntegratorShadowState state)
{
  PROFILING_INIT(kg, PROFILING_INTERSECT_SHADOW);

  /* Read ray from integrator state into local memory. */
  Ray ray ccl_optional_struct_init;
  integrator_state_read_shadow_ray(state, &ray);
  integrator_state_read_shadow_ray_self(state, &ray);
  /* Compute visibility. */
  const uint visibility = integrate_intersect_shadow_visibility(state);

#ifdef __VOLUME__
  if ((kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_FOG_SHADOW_BUFFER) &&
      INTEGRATOR_STATE(state, shadow_path, native_fog_sample_status) == NATIVE_FOG_SAMPLE_BUFFER_PROBE)
  {
    Intersection hit ccl_optional_struct_init;
    const float near = ray.tmin;
    const float half_near = 0.5f * near;
    const uint probe_visibility =
        (visibility & PATH_RAY_VISIBILITY_SHADOW) != 0 ?
            PATH_RAY_VISIBILITY_OBJECT_ALL :
            SHADOW_CATCHER_VISIBILITY_SHIFT(PATH_RAY_VISIBILITY_OBJECT_ALL);
    float origin_distance = half_near;
    float depth_offset = half_near;
    bool found = false;
    for (;;) {
#  ifdef __NATIVE_METAL_ROBUST_BVH__
      /* BVH2 writes PRIM_NONE on a miss. Initialize it here too, since invalid rays
       * return before traversal. Read the hit record directly on software Metal. */
      hit.prim = PRIM_NONE;
      scene_intersect(kg, &ray, probe_visibility, &hit);
      if (hit.prim == PRIM_NONE) {
        break;
      }
#  else
      if (!scene_intersect(kg, &ray, probe_visibility, &hit)) {
        break;
      }
#  endif
      const uint hit_visibility = kernel_data_fetch(objects, hit.object).visibility;
      if ((hit_visibility & visibility) != 0 &&
          !(intersection_get_shader_flags(kg, hit.prim, hit.type) & SD_HAS_ONLY_VOLUME))
      {
        found = true;
        break;
      }
      /* Each native retry advances past the noncaster and shifts the new origin by half
       * the minimum. The returned depth includes the advance and omits the origin shift. */
      const float hit_from_origin = hit.t - origin_distance;
      origin_distance += hit_from_origin * (1.0f + 1.0e-7f) + near + half_near;
      depth_offset += half_near;
      ray.tmin = max(intersection_t_offset(hit.t), origin_distance + half_near);
    }
    if (found) {
      /* Keep the actual intersection for shading, including any material evaluation retry. */
      integrator_state_write_shadow_isect(state, &hit, 0);
      INTEGRATOR_STATE_WRITE(state, shadow_path, native_fog_buffer_depth) = hit.t - depth_offset;
    }
    INTEGRATOR_STATE_WRITE(state, shadow_path, packed_num_hits) = found ? 1 : 0;
    integrator_shadow_path_next(
        state, DEVICE_KERNEL_INTEGRATOR_INTERSECT_SHADOW, DEVICE_KERNEL_INTEGRATOR_SHADE_SHADOW);
    return;
  }
#endif

#ifdef __TRANSPARENT_SHADOWS__
  /* TODO: compile different kernels depending on this? Especially for OptiX
   * conditional trace calls are bad. */
  const bool opaque_hit = (kernel_data.integrator.transparent_shadows) ?
                              integrate_intersect_shadow_transparent(kg, state, &ray, visibility) :
                              integrate_intersect_shadow_opaque(kg, state, &ray, visibility);
#else
  const bool opaque_hit = integrate_intersect_shadow_opaque(kg, state, &ray, visibility);
#endif

  if (opaque_hit) {
    if ((kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_FOG_SAMPLED) &&
        INTEGRATOR_STATE(state, shadow_path, native_fog_sample_status) == NATIVE_FOG_SAMPLE_TRACING)
    {
      INTEGRATOR_STATE_WRITE(state, shadow_path, native_fog_sample_status) = NATIVE_FOG_SAMPLE_BLOCKED;
      integrator_shadow_path_next(
          state, DEVICE_KERNEL_INTEGRATOR_INTERSECT_SHADOW, DEVICE_KERNEL_INTEGRATOR_SHADE_SHADOW);
      return;
    }
    /* Hit an opaque surface, shadow path ends here. */
    integrator_shadow_path_terminate(state, DEVICE_KERNEL_INTEGRATOR_INTERSECT_SHADOW);
    return;
  }

  /* Hit nothing or transparent surfaces, continue to shadow kernel
   * for shading and render buffer output.
   *
   * TODO: could also write to render buffer directly if no transparent shadows?
   * Could save a kernel execution for the common case. */
  integrator_shadow_path_next(
      state, DEVICE_KERNEL_INTEGRATOR_INTERSECT_SHADOW, DEVICE_KERNEL_INTEGRATOR_SHADE_SHADOW);
}

CCL_NAMESPACE_END
