/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "kernel/camera/camera.h"

#include "kernel/film/adaptive_sampling.h"
#include "kernel/film/light_passes.h"

#include "kernel/integrator/path_state.h"

#include "kernel/integrator/state_util.h"
#include "kernel/sample/native_raydiosity.h"
#include "kernel/sample/pattern.h"

CCL_NAMESPACE_BEGIN

ccl_device_inline Spectrum integrate_camera_sample(KernelGlobals kg,
                                                   const int sample,
                                                   const int x,
                                                   const int y,
                                                   const uint rng_pixel,
                                                   ccl_private Ray *ray,
                                                   ccl_private int &r_cache_miss,
                                                   ccl_private bool &r_clipped)
{
  /* Filter sampling. */
  const float2 rand_filter = (sample == 0) ? make_float2(0.5f, 0.5f) :
                                             path_rng_2D(kg, rng_pixel, sample, PRNG_FILTER);

  /* Motion blur (time) and depth of field (lens) sampling. (time, lens_x, lens_y) */
  const bool use_motionblur = kernel_data.cam.shuttertime != -1.0f;
  const bool use_dof = kernel_data.cam.aperturesize > 0.0f;
  const bool use_custom_cam = kernel_data.cam.type == CAMERA_CUSTOM;
  const float3 rand_time_lens = (use_motionblur || use_dof || use_custom_cam) ?
                                    path_rng_3D(kg, rng_pixel, sample, PRNG_LENS_TIME) :
                                    zero_float3();

  /* We use x for time and y,z for lens because in practice with Sobol
   * sampling this seems to give better convergence when an object is
   * both motion blurred and out of focus, without significantly harming
   * convergence for focal blur alone.  This is a little surprising,
   * because one would expect using x,y for lens (the 2d part) would be
   * best, since x,y are the best stratified.  Since it's not entirely
   * clear why this is, this is probably worth revisiting at some point
   * to investigate further. */
  const float rand_time = rand_time_lens.x;
  const float2 rand_lens = make_float2(rand_time_lens.y, rand_time_lens.z);

  /* Generate camera ray. */
  return camera_sample(kg, x, y, rand_filter, rand_time, rand_lens, ray, r_cache_miss, r_clipped);
}

/* Detached queries begin outside local media. Ordinary Fog intersections update the
 * volume stack from there. */
ccl_device_inline bool integrate_native_raydiosity_child(KernelGlobals kg,
                                                         IntegratorState state,
                                                         ccl_global float *render_buffer,
                                                         const int x,
                                                         const int y,
                                                         const int sample)
{
  const int record = 4 * (x + y * int(kernel_data.cam.width));
  const float4 origin = kernel_data_fetch(native_raydiosity_children, record);
  const float4 shading = kernel_data_fetch(native_raydiosity_children, record + 1);
  const float4 geometric = kernel_data_fetch(native_raydiosity_children, record + 2);
  const float4 controls = kernel_data_fetch(native_raydiosity_children, record + 3);

  /* The first native diffuse bounce uses QMC dimensions 2 and 3. */
  const uint seed = __float_as_uint(controls.z);
  const uint ordinal = __float_as_uint(controls.w);
  const float2 rotation = native_raydiosity_qmc_rotation(seed, 2u);
  const float3 normal = make_float3(shading);
  const float3 direction = native_raydiosity_direction(
      native_raydiosity_qmc_sample(rotation, ordinal), normal);
  if (dot(direction, make_float3(geometric)) <= 0.0f) {
    const int offset = kernel_data.film.pass_primary_hit_depth;
    if (offset != PASS_UNUSED) {
      ccl_global float *pixel = film_pass_pixel_render_buffer(kg, state, render_buffer);
      film_overwrite_pass_float(pixel + offset, -1.0f);
    }
    return false;
  }

  const float2 cone = make_float2(controls.x, controls.y);
  Ray ray ccl_optional_struct_init;
  ray.P = make_float3(origin) + normal * shading.w;
  ray.D = normalize(direction);
  ray.tmin = shading.w;
  ray.tmax = geometric.w - shading.w;
  ray.time = origin.w;
#ifdef __RAY_DIFFERENTIALS__
  ray.dP = cone.y;
  ray.dD = cone.x;
#endif
  integrator_state_write_ray(state, &ray);
  /* The output slot can move when unfinished parents are regrouped for a new wave. */
  const uint rng_pixel = hash_uint2(seed, ordinal) ^ kernel_data.integrator.seed;
  path_state_init_integrator(kg, state, sample, rng_pixel, one_spectrum());
  path_state_native_raydiosity_child(kg, state, 0, cone);
  return true;
}

/* Return false to indicate that this pixel is finished.
 * Used by CPU implementation to not attempt to sample pixel for multiple samples once its known
 * that the pixel did converge. */
ccl_device bool integrator_init_from_camera(KernelGlobals kg,
                                            IntegratorState state,
                                            const ccl_global KernelWorkTile *ccl_restrict tile,
                                            ccl_global float *render_buffer,
                                            const int x_,
                                            const int y_,
                                            const int scheduled_sample)
{
  PROFILING_INIT(kg, PROFILING_RAY_SETUP);

  const bool uses_full_raster_index = kernel_data.use_camera_raster_offsets ||
                                       kernel_data.use_camera_native_fog_cones ||
                                       (kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_CAP_OWNERS);
  int x, y, sample;

  if (tile == nullptr) {
    /* Restart from miss. Reconstruct x, y, sample from state. */
    const uint pixel_index = uses_full_raster_index ?
                                 INTEGRATOR_STATE(state, path, rng_pixel) :
                                 INTEGRATOR_STATE(state, path, render_pixel_index);
    x = pixel_index % (int)kernel_data.cam.width;
    y = pixel_index / (int)kernel_data.cam.width;
    sample = INTEGRATOR_STATE(state, path, sample);
  }
  else {
    x = x_;
    y = y_;

    if (kernel_data.use_camera_pixel_mask &&
        !kernel_data_fetch(camera_pixel_mask, x + y * (int)kernel_data.cam.width))
    {
      return false;
    }

    /* Initialize path state to give basic buffer access and allow early outputs. */
    path_state_init(state, tile, x, y);

    /* Check whether the pixel has converged and should not be sampled anymore. */
    if (!film_need_sample_pixel(kg, state, render_buffer)) {
      return false;
    }

    /* Count the sample and get an effective sample for this pixel. */
    sample = film_write_sample(kg, state, render_buffer, scheduled_sample, tile->sample_offset);
  }

  if (kernel_data.native_raydiosity_probe_seed == -1) {
    /* No camera ray or camera volume lookup is needed for exterior child queries. */
    if (integrate_native_raydiosity_child(kg, state, render_buffer, x, y, sample)) {
      integrator_path_init(state, DEVICE_KERNEL_INTEGRATOR_INTERSECT_CLOSEST);
    }
    return true;
  }

  /* Initialize random number seed for path. */
  const uint rng_pixel = path_rng_pixel_init(kg, sample, x, y);

  /* Generate camera ray. */
  Ray ray;
  int cache_miss = 0;
  bool clipped = false;
  Spectrum T = integrate_camera_sample(kg, sample, x, y, rng_pixel, &ray, cache_miss, clipped);
  if (cache_miss) {
    if (tile != nullptr) {
      integrator_path_init(state, DEVICE_KERNEL_INTEGRATOR_INIT_FROM_CAMERA);
      INTEGRATOR_STATE_WRITE(state, path, sample) = sample;
      if (uses_full_raster_index) {
        /* The render buffer index can be tile-local. Keep the full raster index
         * until path initialization replaces it with the per-pixel RNG state. */
        INTEGRATOR_STATE_WRITE(state, path, rng_pixel) = x + y * (int)kernel_data.cam.width;
      }
    }
    integrator_path_cache_miss(state, DEVICE_KERNEL_INTEGRATOR_INIT_FROM_CAMERA);
    return true;
  }

  if (is_zero(T)) {
    if (clipped && kernel_data.background.transparent) {
      film_write_holdout(kg, state, PATH_RAY_TRANSPARENT_BACKGROUND, 1.0f, render_buffer);
    }
    if (tile == nullptr) {
      integrator_path_terminate(
          kg, state, render_buffer, DEVICE_KERNEL_INTEGRATOR_INIT_FROM_CAMERA);
    }
    return true;
  }

  /* Write camera ray to state. */
  integrator_state_write_ray(state, &ray);
  path_state_init_integrator(kg, state, sample, rng_pixel, T);
  if ((kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_CAP_OWNERS) &&
      kernel_data.cam.native_pinhole.z > 0.0f)
  {
    const int pixel = x + y * int(kernel_data.cam.width);
    int first = 0;
    int last = kernel_data.bvh.num_native_cap_owners;
    while (first < last) {
      const int middle = first + (last - first) / 2;
      const int owner_pixel = kernel_data_fetch(native_cap_owners, middle).x;
      if (owner_pixel < pixel) {
        first = middle + 1;
      }
      else if (owner_pixel > pixel) {
        last = middle;
      }
      else {
        INTEGRATOR_STATE_WRITE(state, path, native_cap_owner) = middle;
        break;
      }
    }
  }
  if (kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_TEXTURE_CONE) {
    /* Camera rays are moved to the near clip. Measure native distance from
     * the original camera plane, along this particular ray. */
    const Transform camera = kernel_data.cam.cameratoworld;
    const float3 camera_origin = make_float3(camera.x.w, camera.y.w, camera.z.w);
    float3 cone = INTEGRATOR_STATE(state, path, native_texture_cone);
    cone.z = -dot(ray.P - camera_origin, ray.D);
    INTEGRATOR_STATE_WRITE(state, path, native_texture_cone) = cone;
  }
  if (kernel_data.use_camera_native_fog_cones &&
      (kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_FOG_SAMPLED))
  {
    INTEGRATOR_STATE_WRITE(state, path, native_fog_cone) = kernel_data_fetch(
        camera_native_fog_cones, x + y * (int)kernel_data.cam.width);
    if (kernel_data.native_raydiosity_probe_seed != 0) {
      /* The probe assigns one diffuse direction to each top-down output slot. */
      const int top_down_y = int(kernel_data.cam.height) - 1 - y;
      INTEGRATOR_STATE_WRITE(state, path, native_raydiosity_probe_sample) =
          x + top_down_y * int(kernel_data.cam.width);
    }
  }

  if (tile == nullptr) {
    integrator_path_next(state,
                         DEVICE_KERNEL_INTEGRATOR_INIT_FROM_CAMERA,
                         kernel_data.cam.is_inside_volume ?
                             DEVICE_KERNEL_INTEGRATOR_INTERSECT_VOLUME_STACK :
                             DEVICE_KERNEL_INTEGRATOR_INTERSECT_CLOSEST);
  }
  else {
    /* Continue with intersect_closest kernel, optionally initializing volume
     * stack before that if the camera may be inside a volume. */
    if (kernel_data.cam.is_inside_volume) {
      integrator_path_init(state, DEVICE_KERNEL_INTEGRATOR_INTERSECT_VOLUME_STACK);
    }
    else {
      integrator_path_init(state, DEVICE_KERNEL_INTEGRATOR_INTERSECT_CLOSEST);
    }
  }

  return true;
}

CCL_NAMESPACE_END
