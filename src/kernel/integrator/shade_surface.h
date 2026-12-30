/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "kernel/integrator/path_state.h"
#include "kernel/integrator/surface_shader.h"

#include "kernel/film/data_passes.h"
#include "kernel/film/denoising_passes.h"
#include "kernel/film/light_passes.h"

#include "kernel/light/sample.h"

#include "kernel/geom/motion_triangle.h"
#include "kernel/geom/triangle.h"

#include "kernel/integrator/guiding.h"
#include "kernel/integrator/shadow_linking.h"
#include "kernel/integrator/subsurface.h"
#include "kernel/integrator/volume_stack.h"

#include "kernel/sample/native_raydiosity.h"

#include "kernel/types.h"
#include "util/math_intersect.h"

CCL_NAMESPACE_BEGIN

ccl_device_forceinline void integrate_surface_shader_setup(KernelGlobals kg,
                                                           ConstIntegratorState state,
                                                           ccl_private ShaderData *sd)
{
  Intersection isect ccl_optional_struct_init;
  integrator_state_read_isect(state, &isect);

  Ray ray ccl_optional_struct_init;
  integrator_state_read_ray(state, &ray);

  shader_setup_from_ray(kg, sd, &ray, &isect);

#ifdef __SPECTRAL__
  shader_setup_wavelength(kg, sd, state);
#endif
}

ccl_device_forceinline float3 integrate_surface_ray_offset(KernelGlobals kg,
                                                           const ccl_private ShaderData *sd,
                                                           const float3 ray_P,
                                                           const float3 ray_D)
{
  /* A marked disc rejects its entire object on secondary rays, including
   * the other proxy triangle. Preserve the analytic hit across its seam. */
  if (!(sd->type & PRIMITIVE_TRIANGLE) || (sd->object_flag & SD_OBJECT_NATIVE_DISC_RIM)) {
    return ray_P;
  }

  /* Self intersection tests already account for the case where a ray hits the
   * same primitive. However precision issues can still cause neighboring
   * triangles to be hit. Here we test if the ray-triangle intersection with
   * the same primitive would miss, implying that a neighboring triangle would
   * be hit instead.
   *
   * This relies on triangle intersection to be watertight, and the object inverse
   * object transform to match the one used by ray intersection exactly.
   *
   * Potential improvements:
   * - It appears this happens when either barycentric coordinates are small,
   *   or dot(sd->Ng, ray_D)  is small. Detect such cases and skip test?
   * - Instead of ray offset, can we tweak P to lie within the triangle?
   */

  /* TODO: Investigate if there are better ray offsetting algorithms for each BVH.
   * Cycles and Custom BVH triangle tests aren't numerically identical, meaning
   * this method isn't ideal for them. */

  float3 verts[3];
  if (sd->type == PRIMITIVE_TRIANGLE) {
    triangle_vertices(kg, sd->object, sd->prim, verts);
  }
  else {
    kernel_assert(sd->type == PRIMITIVE_MOTION_TRIANGLE);
    motion_triangle_vertices(kg, sd->object, sd->prim, sd->time, verts);
  }

  float3 local_ray_P = ray_P;
  float3 local_ray_D = ray_D;

  if (!(sd->object_flag & SD_OBJECT_TRANSFORM_APPLIED)) {
    const Transform itfm = object_get_inverse_transform(kg, sd);
    local_ray_P = transform_point(&itfm, local_ray_P);
    local_ray_D = transform_direction(&itfm, local_ray_D);
  }

  if (ray_triangle_intersect_self(local_ray_P, local_ray_D, verts)) {
    return ray_P;
  }
  return ray_offset(ray_P, sd->Ng);
}

ccl_device_forceinline bool integrate_surface_holdout(KernelGlobals kg,
                                                      ConstIntegratorState state,
                                                      ccl_private ShaderData *sd,
                                                      ccl_global float *ccl_restrict render_buffer)
{
  /* Write holdout transparency to render buffer and stop if fully holdout. */
  const uint32_t path_flag = INTEGRATOR_STATE(state, path, flag);

  if (((sd->runtime_flag & SR_HOLDOUT) || (sd->object_flag & SD_OBJECT_HOLDOUT_MASK)) &&
      (path_flag & PATH_RAY_TRANSPARENT_BACKGROUND))
  {
    const Spectrum holdout_weight = surface_shader_apply_holdout(sd);
    const Spectrum throughput = INTEGRATOR_STATE(state, path, throughput);
    const float transparent = average(holdout_weight * throughput);
    film_write_holdout(kg, state, path_flag, transparent, render_buffer);
    if (isequal(holdout_weight, one_spectrum())) {
      return false;
    }
  }

  return true;
}

ccl_device_forceinline void integrate_surface_emission(KernelGlobals kg,
                                                       IntegratorState state,
                                                       const ccl_private ShaderData *sd,
                                                       ccl_global float *ccl_restrict
                                                           render_buffer)
{
  const PathRayVisibility path_visibility = INTEGRATOR_STATE(state, path, visibility);
  const uint32_t path_flag = INTEGRATOR_STATE(state, path, flag);

#ifdef __LIGHT_LINKING__
  if (!(path_visibility & PATH_RAY_VISIBILITY_CAMERA) &&
      !light_link_object_match(kg, light_link_receiver_forward(kg, state), sd->object))
  {
    return;
  }
#endif

#ifdef __SHADOW_LINKING__
  /* Indirect emission of shadow-linked emissive surfaces is done via shadow rays to dedicated
   * light sources. */
  if (kernel_data.kernel_features & KERNEL_FEATURE_SHADOW_LINKING) {
    if (!(path_visibility & PATH_RAY_VISIBILITY_CAMERA) &&
        kernel_data_fetch(objects, sd->object).shadow_set_membership != LIGHT_LINK_MASK_ALL)
    {
      return;
    }
  }
#endif

  /* Evaluate emissive closure. */
  const Spectrum L = surface_shader_emission(sd);

  const float mis_weight = light_sample_mis_weight_forward_surface(
      kg, state, path_visibility, path_flag, sd);

  guiding_record_surface_emission(kg, state, L, mis_weight);
  film_write_surface_emission(
      kg, state, L, mis_weight, render_buffer, object_lightgroup(kg, sd->object));
}

ccl_device int integrate_surface_ray_portal(KernelGlobals kg,
                                            IntegratorState state,
                                            ccl_private ShaderData *sd,
                                            const ccl_private ShaderClosure *sc)
{
  const ccl_private RayPortalClosure *pc = (const ccl_private RayPortalClosure *)sc;

  float sum_sample_weight = 0.0f;
  for (int i = 0; i < sd->num_closure; i++) {
    const ccl_private ShaderClosure *sc = &sd->closure[i];

    if (CLOSURE_IS_BSDF_OR_BSSRDF(sc->type)) {
      sum_sample_weight += sc->sample_weight;
    }
  }
  if (sum_sample_weight <= 0.0f) {
    return LABEL_NONE;
  }

  if (len_squared(sd->P - pc->P) > 1e-9f) {
    /* if the ray origin is changed, unset the current object,
     * so we can potentially hit the same polygon again */
    INTEGRATOR_STATE_WRITE(state, isect, object) = OBJECT_NONE;
    INTEGRATOR_STATE_WRITE(state, ray, P) = pc->P;
  }
  else {
    INTEGRATOR_STATE_WRITE(state, ray, P) = integrate_surface_ray_offset(kg, sd, pc->P, pc->D);
  }
  INTEGRATOR_STATE_WRITE(state, ray, D) = pc->D;
  INTEGRATOR_STATE_WRITE(state, ray, tmin) = 0.0f;
  INTEGRATOR_STATE_WRITE(state, ray, tmax) = FLT_MAX;
#ifdef __RAY_DIFFERENTIALS__
  INTEGRATOR_STATE_WRITE(state, ray, dP) = differential_make_compact(sd->dP);
#endif

  const float pick_pdf = pc->sample_weight / sum_sample_weight;
  INTEGRATOR_STATE_WRITE(state, path, throughput) *= pc->weight / pick_pdf;

  const int label = LABEL_TRANSMIT | LABEL_RAY_PORTAL;
  path_state_next(kg, state, label, sd->runtime_flag);

  return label;
}

/* Branch off a shadow path and initialize common part of it.
 * THe common is between the surface shading and configuration of a special shadow ray for the
 * shadow linking. */
ccl_device_inline IntegratorShadowState
integrate_direct_light_shadow_init_common(KernelGlobals kg,
                                          IntegratorState state,
                                          const ccl_private Ray *ccl_restrict ray,
                                          const Spectrum bsdf_spectrum,
                                          const int light_group,
                                          const int mnee_vertex_count,
                                          const bool constant_light_shader)
{
  const DeviceKernel next_kernel = (constant_light_shader) ?
                                       DEVICE_KERNEL_INTEGRATOR_INTERSECT_SHADOW :
                                       DEVICE_KERNEL_INTEGRATOR_SHADE_LIGHT_NEE;

  /* Branch off shadow kernel. */
  IntegratorShadowState shadow_state;
#ifdef __MNEE__
  if (mnee_vertex_count > 0) {
    /* Reuse shadow path that was already allocated by intersect_mnee. */
    shadow_state = integrator_state_get_mnee_shadow_state(state);
    integrator_shadow_path_next(
        shadow_state, DEVICE_KERNEL_INTEGRATOR_SHADOW_PATH_MNEE_PENDING, next_kernel);
  }
  else
#endif
  {
    shadow_state = integrator_shadow_path_init(kg, state, next_kernel, false);
  }

#ifdef __VOLUME__
  /* Copy volume stack and enter/exit volume. */
  integrator_state_copy_volume_stack_to_shadow(kg, shadow_state, state);
#endif

  /* Write shadow ray and associated state to global memory. */
  integrator_state_write_shadow_ray(kg, shadow_state, ray);
  integrator_state_write_shadow_ray_self(shadow_state, ray);

  /* Copy state from main path to shadow path. */
  const Spectrum unlit_throughput = INTEGRATOR_STATE(state, path, throughput);
  const Spectrum throughput = unlit_throughput * bsdf_spectrum;

  if (!(kernel_data.kernel_features & KERNEL_FEATURE_LIGHT_TREE)) {
    INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, bsdf_eval_average) = average(bsdf_spectrum);
  }

  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, render_pixel_index) = INTEGRATOR_STATE(
      state, path, render_pixel_index);
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, rng_offset) = INTEGRATOR_STATE(
      state, path, rng_offset);
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, rng_pixel) = INTEGRATOR_STATE(
      state, path, rng_pixel);
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, sample) = INTEGRATOR_STATE(
      state, path, sample);

  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, transparent_bounce) = INTEGRATOR_STATE(
      state, path, transparent_bounce);
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, volume_bounds_bounce) = INTEGRATOR_STATE(
      state, path, volume_bounds_bounce);
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, glossy_bounce) = INTEGRATOR_STATE(
      state, path, glossy_bounce);
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, throughput) = throughput;

  if ((kernel_data.kernel_features & KERNEL_FEATURE_NODE_PORTAL)) {
    INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, portal_bounce) = INTEGRATOR_STATE(
        state, path, portal_bounce);
  }

#ifdef __MNEE__
  if (mnee_vertex_count > 0) {
    INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, transmission_bounce) =
        INTEGRATOR_STATE(state, path, transmission_bounce) + mnee_vertex_count - 1;
    INTEGRATOR_STATE_WRITE(shadow_state,
                           shadow_path,
                           diffuse_bounce) = INTEGRATOR_STATE(state, path, diffuse_bounce) + 1;
    INTEGRATOR_STATE_WRITE(shadow_state,
                           shadow_path,
                           bounce) = INTEGRATOR_STATE(state, path, bounce) + mnee_vertex_count;
  }
  else
#endif
  {
    INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, transmission_bounce) = INTEGRATOR_STATE(
        state, path, transmission_bounce);
    INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, diffuse_bounce) = INTEGRATOR_STATE(
        state, path, diffuse_bounce);
    INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, bounce) = INTEGRATOR_STATE(
        state, path, bounce);
  }

  /* Write Light-group, +1 as light-group is int but we need to encode into a uint8_t. */
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, lightgroup) = light_group + 1;

#if defined(__PATH_GUIDING__)
  if ((kernel_data.kernel_features & KERNEL_FEATURE_PATH_GUIDING)) {
    INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, unlit_throughput) = unlit_throughput;
    INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, path_segment) = INTEGRATOR_STATE(
        state, guiding, path_segment);
    INTEGRATOR_STATE(shadow_state, shadow_path, guiding_light_linking_mis_weight) = 0.0f;
  }
#endif

  return shadow_state;
}

ccl_device_inline Spectrum integrate_surface_native_specular(KernelGlobals kg,
                                                              ccl_private const ShaderData *sd,
                                                              ccl_private const LightSample *ls,
                                                              ccl_private Spectrum *shadow_lobe)
{
  if ((ls->shader & SHADER_EXCLUDE_GLOSSY) ||
      (ls->type != LIGHT_SUN && ls->type != LIGHT_POINT && ls->type != LIGHT_SPOT))
  {
    return zero_spectrum();
  }

  /* Evaluate the highlight at the light's center direction while sampling the emitter for
   * shadow visibility. */
  const ccl_global KernelLight &light = kernel_data_fetch(lights, ls->prim);
  const bool is_sun = ls->type == LIGHT_SUN;
  const float3 light_offset = is_sun ? -light.co : light.co - sd->P;
  const float3 light_direction = is_sun ? light_offset : safe_normalize(light_offset);
  float3 normal = sd->N;
  float strength = 1.0f;
  if (sd->runtime_flag & SR_NATIVE_SPECULAR_INPUTS) {
    const float3 mapped_normal = make_float3(sd->native_specular_inputs);
    if (!is_zero(mapped_normal)) {
      normal = mapped_normal;
    }
    strength = sd->native_specular_inputs.w;
  }
  if (strength == 0.0f || dot(normal, light_direction) <= 0.0f) {
    return zero_spectrum();
  }

  const float3 half_vector = sd->wi + light_direction;
  const float normal_half = dot(normal, half_vector);
  if (normal_half <= 0.0f) {
    return zero_spectrum();
  }

  const ccl_global KernelShader &shader = kernel_data_fetch(shaders, (sd->shader & SHADER_MASK));
  float x = saturatef(normal_half * normal_half / len_squared(half_vector));
  const float3 axis = (sd->runtime_flag & SR_NATIVE_SPECULAR_ANISOTROPY) ?
                          float3(sd->native_specular_anisotropy) :
                          make_float3(shader.native_specular_axis_x,
                                      shader.native_specular_axis_y,
                                      shader.native_specular_axis_z);
  if (!is_zero(axis)) {
    /* SfSurfaceShader, SrPrepareAnisotropicLighting. The authored planar axis need
     * not be perpendicular to the shading normal. Keep the raw cross product. */
    const float amplitude = len(axis);
    const float3 binormal = cross(normal, axis / amplitude);
    const float3 h = safe_normalize(half_vector);
    const float dn = dot(h, normal);
    const float db = min(amplitude, 1.0f) * dot(h, binormal);
    const float norm = dn * dn + db * db;
    const float3 aligned = norm < 1.0e-14f ? normal :
                                              (dn * normal + db * binormal) / sqrtf(norm);
    x = saturatef(dot(h, aligned));
    if (x <= 0.0f) {
      return zero_spectrum();
    }
    strength *= dot(normal, light_direction);
  }
  const bool per_hit_lobe = (sd->runtime_flag & SR_NATIVE_SPECULAR_LOBE) != 0;
  const float exponent1 = per_hit_lobe ? sd->native_specular_lobe.x :
                                         shader.native_specular_exponent1;
  const float exponent2 = per_hit_lobe ? sd->native_specular_lobe.y :
                                         shader.native_specular_exponent2;
  const float weight1 = per_hit_lobe ? sd->native_specular_lobe.z : shader.native_specular_weight1;
  const float weight2 = per_hit_lobe ? sd->native_specular_lobe.w : shader.native_specular_weight2;
  float lobe = (exponent1 == 0.0f) ? 1.0f : powf(x, exponent1);
  if (weight2 != 0.0f) {
    const float second = (exponent2 == 0.0f) ? 1.0f : powf(x, exponent2);
    lobe = lobe * weight1 + second * weight2;
  }
  float3 color = make_float3(shader.native_specular_color[0],
                             shader.native_specular_color[1],
                             shader.native_specular_color[2]);
  if (sd->runtime_flag & SR_NATIVE_SPECULAR_INPUTS) {
    color *= float3(sd->native_specular_tint);
  }

  float light_weight = ls->eval_fac / ls->pdf;
  if (!is_sun && !light.spot.is_sphere && !light.spot.normalize && light.spot.radius > 0.0f) {
    /* Remove the disk's projected cosine. The light shader cancels the inverse-square factor
     * using the sampled distance, leaving uniform disk visibility and light selection. */
    const float area = M_PI_F * sqr(light.spot.radius);
    light_weight = ls->eval_fac * area / (ls->pdf_selection * sqr(ls->t));
  }
  /* Native shadow testing precedes the final multiplication by the surface's
   * specular reflectivity (SrComputeDiffuseAndShadowColors). */
  *shadow_lobe = rgb_to_spectrum(color) * (lobe * M_1_PI_F);
  return rgb_to_spectrum(color) * (strength * lobe * M_1_PI_F * light_weight);
}

/* Path tracing: sample point on light and evaluate light shader, then
 * queue shadow ray to be traced. */
template<uint64_t node_feature_mask>
#if defined(__KERNEL_HIP__)
/* Inlining the function makes gfx1102 crash rendering principled_bsdf_bevel_emission_137420.blend
 * using SDK 7.2.1. */
ccl_device_noinline
#elif defined(__KERNEL_GPU__)
ccl_device_forceinline
#else
/* MSVC has very long compilation time (x20) if we force inline this function */
ccl_device
#endif
    ShaderEvalResult integrate_surface_direct_light(KernelGlobals kg,
                                                    IntegratorState state,
                                                    ccl_private ShaderData *sd,
                                                    const ccl_private RNGState *rng_state)
{
  /* Test if there is a light or BSDF that needs direct light. */
  const bool has_native_specular =
      (sd->shader_flag & SD_HAS_NATIVE_SPECULAR) &&
      !((INTEGRATOR_STATE(state, path, visibility) & PATH_RAY_VISIBILITY_CAMERA) &&
        (kernel_data.integrator.filter_closures &
         (FILTER_CLOSURE_DIRECT_LIGHT | FILTER_CLOSURE_GLOSSY)));
  if (!(kernel_data.integrator.use_direct_light &&
        ((sd->runtime_flag & SR_BSDF_HAS_EVAL) || has_native_specular)))
  {
    return SHADER_EVAL_EMPTY;
  }

  LightSample ls ccl_optional_struct_init;
  int mnee_vertex_count = 0;  // NOLINT
  float2 light_position_sample = zero_float2();

#ifdef __MNEE__
  if ((kernel_data.kernel_features & KERNEL_FEATURE_MNEE) &&
      (INTEGRATOR_STATE(state, path, mnee) & PATH_MNEE_SAMPLED))
  {
    /* MNEE already sampled a light and caustics casters. */
    integrator_state_read_mnee(state, &ls, &mnee_vertex_count);
  }
  else
#endif
  {
    /* Sample position on a light. */
    const uint32_t path_flag = INTEGRATOR_STATE(state, path, flag);
    const uint bounce = INTEGRATOR_STATE(state, path, bounce);
    float3 rand_light = path_state_rng_3D(kg, rng_state, PRNG_LIGHT);
    light_position_sample = make_float2(rand_light);
    /* The flat distribution assigns equal intervals to analytic lights. For
     * fixed primary rays visit each hard light once per cycle, keeping the existing
     * selection PDF and ordinary sampling on all subsequent paths. */
    const bool balance_spots = kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_BALANCED_SPOTS;
    if ((balance_spots || (kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_BALANCED_SUNS)) &&
        (INTEGRATOR_STATE(state, path, visibility) & PATH_RAY_VISIBILITY_CAMERA) && bounce == 0 &&
        INTEGRATOR_STATE(state, path, transparent_bounce) == 0 &&
        !kernel_data.integrator.use_light_tree) {
      const int count = kernel_data.integrator.num_lights;
      if (count > 1 && count <= 32 &&
          count == kernel_data.integrator.num_distribution &&
          (balance_spots || count == kernel_data.integrator.num_distant_lights) &&
          kernel_data.integrator.num_background_lights == 0) {
        /* The first sample can use a different RNG scramble. The render
         * buffer index stays fixed for all samples in this pixel's tile. */
        const uint pixel = INTEGRATOR_STATE(state, path, render_pixel_index);
        const uint index = (rng_state->sample + pixel % uint(count)) % uint(count);
        rand_light.z = (float(index) + 0.5f) / float(count);
      }
    }

    if (!light_sample_from_position(kg,
                                    rand_light,
                                    sd->time,
                                    sd->P,
                                    sd->N,
                                    light_link_receiver_nee(kg, sd),
                                    sd->runtime_flag,
                                    bounce,
                                    path_flag,
                                    &ls))
    {
      return SHADER_EVAL_EMPTY;
    }
  }

  if (ls.type == LIGHT_SUN && !light_link_glossy_path_match(kg, state, ls.object)) {
    return SHADER_EVAL_EMPTY;
  }
  bool native_soft_sun = false;
  if (ls.type == LIGHT_SUN && mnee_vertex_count == 0) {
    const ccl_global KernelLight &light = kernel_data_fetch(lights, ls.prim);
    if (native_projected_soft_sun(kg, light)) {
      native_soft_sun = true;
      ls.P = ls.Ng = light.co;
      ls.D = -light.co;
      ls.pdf = ls.pdf_selection;
      ls.eval_fac = 1.0f;
      ls.shader &= ~SHADER_USE_MIS;
    }
  }
  kernel_assert(ls.pdf != 0.0f);

  const bool is_transmission = dot(ls.D, sd->N) < 0.0f;

  if (ls.prim != PRIM_NONE && ls.prim == sd->prim && ls.object == sd->object) {
    /* Skip self intersection if light direction lies in the same hemisphere as the geometric
     * normal. */
    if (dot(ls.D, is_transmission ? -sd->Ng : sd->Ng) > 0.0f) {
      return SHADER_EVAL_EMPTY;
    }
  }

#ifdef __MNEE__
  /* On a caustic caster, a caustic light's contribution is delivered to receivers by
   * MNEE and does not need to be computed again here. */
  if (kernel_data.kernel_features & KERNEL_FEATURE_MNEE) {
    if (mnee_vertex_count == 0 && is_transmission &&
        (sd->object_flag & SD_OBJECT_CAUSTICS_CASTER) && ls.type != LIGHT_TRIANGLE &&
        kernel_data_fetch(lights, ls.prim).use_caustics)
    {
      return SHADER_EVAL_EMPTY;
    }
  }
#endif

  /* Evaluate constant part of light shader, rest will optionally be done in another kernel. */
  Spectrum light_shader_eval ccl_optional_struct_init;
  const bool is_constant_light_shader = light_sample_shader_eval_nee_constant(
      kg, ls.shader, ls.prim, ls.type != LIGHT_TRIANGLE, light_shader_eval);

  /* Evaluate BSDF. */
  BsdfEval bsdf_eval ccl_optional_struct_init;
  float avg_roughness_squared = 0.0f;
  const float bsdf_pdf = surface_shader_bsdf_eval(
      kg, state, sd, ls.D, &bsdf_eval, ls.shader, avg_roughness_squared);

  float native_specular_gain = 1.0f;
  if (ls.type == LIGHT_POINT || ls.type == LIGHT_SPOT) {
    const ccl_global KernelLight &light = kernel_data_fetch(lights, ls.prim);
    const float diffuse_gain = light.spot.native_surface_diffuse_gain;
    native_specular_gain = light.spot.native_surface_specular_gain;
    if (diffuse_gain != 1.0f) {
      const Spectrum scaled_diffuse = bsdf_eval.diffuse * diffuse_gain;
      bsdf_eval.sum += scaled_diffuse - bsdf_eval.diffuse;
      bsdf_eval.diffuse = scaled_diffuse;
    }
  }

  Ray ray ccl_optional_struct_init;
  bool native_sun_shadow = false;

#ifdef __MNEE__
  if (mnee_vertex_count > 0) {
    light_shader_eval *= integrator_state_read_mnee_throughput(state);
    bsdf_eval_mul(&bsdf_eval, light_shader_eval);

    if (bsdf_eval_is_zero(&bsdf_eval)) {
      return SHADER_EVAL_EMPTY;
    }

    integrator_state_read_mnee_ray(state, &ls, &ray);
  }
  else
#endif /* __MNEE__ */
  {
    const float mis_weight = light_sample_mis_weight_nee(kg, ls.pdf, bsdf_pdf);
    const Spectrum light_weight = light_shader_eval * ls.eval_fac / ls.pdf;
    bsdf_eval_mul(&bsdf_eval, light_weight * mis_weight);

    Spectrum shadow_lobe = zero_spectrum();
    if (has_native_specular) {
      /* This lobe is sampled only by next-event estimation. */
      const Spectrum specular = integrate_surface_native_specular(kg, sd, &ls, &shadow_lobe) *
                                light_shader_eval * native_specular_gain;
      bsdf_eval.glossy += specular;
      bsdf_eval.sum += specular;
    }

    /* The mapped single-sun path tests each unoccluded lobe separately. */
    const float lighting_threshold = kernel_data.integrator.native_mapped_dielectric_lighting_threshold;
    const bool skip_dim_shadow = ls.type == LIGHT_SUN && lighting_threshold > 0.0f &&
        reduce_max(fabs(bsdf_eval.diffuse)) * ls.pdf_selection <= lighting_threshold &&
        reduce_max(fabs(shadow_lobe * light_shader_eval)) <= lighting_threshold;

    /* Path termination for constant light shader. */
    if (is_constant_light_shader && !(kernel_data.kernel_features & KERNEL_FEATURE_LIGHT_TREE)) {
      const float terminate = path_state_rng_light_termination(kg, rng_state);
      if (light_sample_terminate(kg, &bsdf_eval, terminate)) {
        return SHADER_EVAL_EMPTY;
      }
    }
    /* For non-constant light shader, probabilistic termination happens in
     * SHADE_LIGHT_NEE when the full contribution is known. */
    else if (bsdf_eval_is_zero(&bsdf_eval)) {
      return SHADER_EVAL_EMPTY;
    }

    /* Create shadow ray. */
    native_sun_shadow = light_sample_to_native_sun_shadow_ray(
        kg, state, sd, &ls, native_soft_sun, light_position_sample, &ray);
    if (!native_sun_shadow) {
      light_sample_to_surface_shadow_ray(kg, sd, &ls, &ray);
    }
    if (skip_dim_shadow ||
        (sd->object != OBJECT_NONE && (sd->object_flag & SD_OBJECT_NO_RECEIVE_SHADOWS)))
    {
      /* Use the same no-intersection signal as a light with shadow casting disabled. */
      ray.tmin = FLT_MAX;
    }

#ifdef __RAY_DIFFERENTIALS__
    /* Widen ray differences, with same logic as forward sampling to ensure
     * both MIS strategies converge to the same result. */
    ray.dD = bsdf_widen_dD(kg, INTEGRATOR_STATE(state, ray, dD), avg_roughness_squared);
#endif
  }

  if (!native_sun_shadow && ray.self.object != OBJECT_NONE) {
    ray.P = integrate_surface_ray_offset(kg, sd, ray.P, ray.D);
  }

  /* Branch off shadow kernel. */
  IntegratorShadowState shadow_state = integrate_direct_light_shadow_init_common(
      kg,
      state,
      &ray,
      bsdf_eval_sum(&bsdf_eval),
      ls.group,
      mnee_vertex_count,
      is_constant_light_shader);

  bool wrote_light_receiver = false;
  if (kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_TEXTURE_CONE) {
    float3 cone = INTEGRATOR_STATE(state, path, native_texture_cone);
    if (cone.y >= 0.0f) {
      if ((kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_LIGHT_RECEIVER) &&
          !is_constant_light_shader && mnee_vertex_count == 0 && ls.type == LIGHT_POINT)
      {
        /* A disk sample changes visibility, but the projector still uses the original
         * receiver and incoming footprint before the cone advances along the shadow ray. */
        const float incidence = saturatef(fabsf(dot(sd->wi, sd->Ng)));
        const float reduction = incidence * (2.0f - incidence);
        const float distance = max(0.0f, sd->ray_length - cone.z);
        const float world_spot = (reduction <= 1.0e-10f) ?
                                     1.0e6f :
                                     (cone.x + cone.y * distance) / reduction;
        if (world_spot >= 0.0f) {
          INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, native_light_receiver_position) = sd->P;
          INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, native_light_receiver_normal) = sd->N;
          INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, native_light_receiver_world_spot) =
              world_spot;
          wrote_light_receiver = true;
        }
      }
      if (native_sun_shadow) {
        /* A caustics map samples the shadow cone seeded with the incoming diameter
         * (SfRayTracer.cpp, SrDouble). Keep the projected dielectric convention separate. */
        const float spread = (kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_CAUSTICS_SHADOWS) ?
                                 2.0f :
                                 1.0f;
        cone.x += spread * cone.y * max(0.0f, sd->ray_length - cone.z);
        cone.z = 0.0f;
      }
      else {
        cone.x += 2.0f * cone.y * max(0.0f, sd->ray_length - cone.z);
        /* Account for the renderer's shadow origin offset relative to the hit. */
        cone.z = 0.5f * kernel_data.integrator.native_texture_cone_min_distance -
                 dot(ray.P - sd->P, ray.D);
      }
      INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, native_texture_cone) = cone;
    }
  }
  if (!wrote_light_receiver &&
      (kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_LIGHT_RECEIVER) &&
      !is_constant_light_shader && mnee_vertex_count == 0 &&
      (ls.type == LIGHT_SUN || ls.type == LIGHT_SPOT ||
       (ls.type == LIGHT_POINT && !(kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_TEXTURE_CONE))))
  {
    INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, native_light_receiver_position) = sd->P;
    INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, native_light_receiver_normal) = sd->N;
    INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, native_light_receiver_world_spot) = 0.0f;
  }

  if ((kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_SHADOW_THROUGH) &&
      ls.type == LIGHT_SUN && ray.tmin < ray.tmax)
  {
    const ccl_global KernelLight &light = kernel_data_fetch(lights, ls.prim);
    INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, native_shadow_through_color) =
        light.sun.native_shadow_through_color;
    INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, native_shadow_through_threshold) =
        light.sun.native_shadow_through_threshold;
    if ((kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_CAP_MINIMUM) && native_sun_shadow &&
        light.sun.angle == 0.0f && light.sun.native_shadow_miss_samples == 1)
    {
      INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, native_cap_near) =
          make_float2(0.0f, 0.5f * kernel_data.integrator.native_texture_cone_min_distance);
    }
    /* Narrow cones collapse to one ray at the receiver. Keep the soft light's
     * threshold out of the hard-shadow surface cutoff in either case. */
    if (light.sun.native_shadow_miss_samples > 1) {
      INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, native_shadow_miss_samples) =
          2.0f * light.sun.native_shadow_radius / ray.tmax < 1.0e-3f ?
              0 :
              light.sun.native_shadow_miss_samples;
    }
  }

  if (is_transmission) {
#ifdef __VOLUME__
    volume_stack_enter_exit<true>(kg, shadow_state, sd);
#endif
  }

  uint32_t shadow_flag = INTEGRATOR_STATE(state, path, flag);

  if (kernel_data.kernel_features & KERNEL_FEATURE_LIGHT_PASSES) {
    PackedSpectrum pass_diffuse_weight;
    PackedSpectrum pass_glossy_weight;

    if (shadow_flag & PATH_RAY_ANY_PASS) {
      /* Indirect bounce, use weights from earlier surface or volume bounce. */
      pass_diffuse_weight = INTEGRATOR_STATE(state, path, pass_diffuse_weight);
      pass_glossy_weight = INTEGRATOR_STATE(state, path, pass_glossy_weight);
    }
    else {
      /* Direct light, use BSDFs at this bounce. */
      shadow_flag |= PATH_RAY_SURFACE_PASS;
      pass_diffuse_weight = PackedSpectrum(bsdf_eval_pass_diffuse_weight(&bsdf_eval));
      pass_glossy_weight = PackedSpectrum(bsdf_eval_pass_glossy_weight(&bsdf_eval));
    }

    INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, pass_diffuse_weight) = pass_diffuse_weight;
    INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, pass_glossy_weight) = pass_glossy_weight;
  }

  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, visibility) = INTEGRATOR_STATE(
      state, path, visibility);
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, flag) = shadow_flag;

  return SHADER_EVAL_OK;
}

/* Path tracing: bounce off or through surface with new direction. */
ccl_device_inline bool native_reflectivity_above_cutoff(const float3 color,
                                                       const float threshold,
                                                       const int depth)
{
  /* The native channel factors are rounded to float before applying the threshold. */
  const float3 weights = depth == 0 ? make_float3(2.25f, 0x1.766666p+0f, 4.5f) :
                                     make_float3(4.5f, 0x1.766666p+1f, 9.0f);
  const float3 cutoff = threshold * weights;
  return color.x > cutoff.x || color.y > cutoff.y || color.z > cutoff.z;
}

ccl_device_inline int native_dielectric_continue(KernelGlobals kg,
                                                  IntegratorState state,
                                                  const ccl_private ShaderData *sd,
                                                  const Spectrum weight,
                                                  float3 direction,
                                                  const uint media,
                                                  const float next_importance,
                                                  const bool reflected,
                                                  const bool background_fallback)
{
  direction = normalize(direction);
  const float ray_min = kernel_data.integrator.native_texture_cone_min_distance;
  const float3 origin = ray_min > 0.0f ? sd->P : integrate_surface_ray_offset(kg, sd, sd->P, direction);
  INTEGRATOR_STATE_WRITE(state, ray, P) = origin;
  INTEGRATOR_STATE_WRITE(state, ray, D) = direction;
  INTEGRATOR_STATE_WRITE(state, ray, tmin) = ray_min;
  INTEGRATOR_STATE_WRITE(state, ray, tmax) = FLT_MAX;
#ifdef __RAY_DIFFERENTIALS__
  INTEGRATOR_STATE_WRITE(state, ray, dP) = differential_make_compact(sd->dP);
#endif
  INTEGRATOR_STATE_WRITE(state, path, throughput) *= weight;
  INTEGRATOR_STATE_WRITE(state, path, native_dielectric_media) = media;
  if (kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_CAP_MINIMUM) {
    INTEGRATOR_STATE_WRITE(state, path, native_cap_secondary) = 1;
  }
  if ((kernel_data.kernel_features & KERNEL_FEATURE_LIGHT_PASSES) &&
      INTEGRATOR_STATE(state, path, bounce) == 0)
  {
    INTEGRATOR_STATE_WRITE(state, path, pass_diffuse_weight) = zero_spectrum();
    INTEGRATOR_STATE_WRITE(state, path, pass_glossy_weight) = reflected ? one_spectrum() :
                                                                        zero_spectrum();
  }

  float3 cone = INTEGRATOR_STATE(state, path, native_texture_cone);
  const int label = LABEL_SINGULAR | (reflected ? LABEL_REFLECT : LABEL_TRANSMIT);
  path_state_next(kg, state, label, sd->runtime_flag, false, next_importance);
  if (cone.y >= 0.0f) {
    const float spread = kernel_data.integrator.native_dielectric_rgb_cutoff.w >= 0.0f ? 2.0f : 1.0f;
    cone.x += spread * cone.y * max(0.0f, sd->ray_length - cone.z);
    /* Native starts the cone half a minimum along the secondary ray.
     * Keep the full intersection minimum when tracing from the hit itself. */
    cone.z = 0.5f * ray_min - dot(origin - sd->P, direction);
    INTEGRATOR_STATE_WRITE(state, path, native_texture_cone) = cone;
  }
  return background_fallback ? LABEL_NATIVE_BACKGROUND_FALLBACK : label;
}

ccl_device int integrate_surface_native_dielectric(KernelGlobals kg,
                                                   IntegratorState state,
                                                   const ccl_private ShaderData *sd,
                                                   const ccl_private MicrofacetBsdf *bsdf,
                                                   const ccl_private NativeDielectric *dielectric)
{
  const float3 color = spectrum_to_rgb(bsdf->weight);
  const float3 cutoff = make_float3(kernel_data.integrator.native_dielectric_rgb_cutoff);
  if (!(color.x > cutoff.x || color.y > cutoff.y || color.z > cutoff.z)) {
    return LABEL_NONE;
  }

  if (INTEGRATOR_STATE(state, path, transmission_bounce) >=
      kernel_data.integrator.native_dielectric_transmission_limit)
  {
    /* The current ray selects the appropriate background. Its direction is unchanged. */
    INTEGRATOR_STATE_WRITE(state, path, throughput) *= bsdf->weight;
    return LABEL_NATIVE_BACKGROUND_FALLBACK;
  }

  const float next_importance = INTEGRATOR_STATE(state, path, native_ray_importance) *
                               dielectric->transparency * 0.95f;
  if (next_importance < dielectric->threshold) {
    return LABEL_NONE;
  }

  uint media = INTEGRATOR_STATE(state, path, native_dielectric_media);
  const float4 indices = kernel_data.integrator.native_dielectric_ior;
  const float surface_ior = indices[dielectric->medium];
  const bool entering = !(sd->runtime_flag & SR_BACKFACING);
  const float other_ior = indices[entering ? (media & 3u) : ((media >> 2u) & 3u)];
  const bool straight = entering ? fabsf(other_ior - surface_ior) <= 1.0e-5f :
                                   media == 0u || other_ior == surface_ior;
  const float ratio = entering ? other_ior / surface_ior : surface_ior / other_ior;

  float3 direction = -sd->wi;
  const float incident_cosine = dot(sd->wi, bsdf->N);
  const float discriminant = straight || incident_cosine >= 1.0f ?
                                 1.0f :
                                 1.0f - ratio * ratio * (1.0f - incident_cosine * incident_cosine);
  const bool reflected = discriminant < 0.0f;
  bool background_fallback = false;
  if (reflected) {
    const int depth = INTEGRATOR_STATE(state, path, glossy_bounce);
    const int limit = kernel_data.integrator.native_dielectric_reflection_limit;
    if (!native_reflectivity_above_cutoff(color, dielectric->threshold, depth) ||
        (limit > 0 && depth >= limit))
    {
      return LABEL_NONE;
    }
    background_fallback = limit == 0;
    direction = 2.0f * incident_cosine * bsdf->N - sd->wi;
  }
  else {
    if (!straight && incident_cosine < 1.0f) {
      direction = ratio * direction +
                  (ratio * incident_cosine - sqrtf(discriminant)) * bsdf->N;
    }
    /* Even matched entries push. An exit uses the hit material's IOR and pops
     * the top entry rather than checking its identity. An outside exit is straight. */
    media = entering ? ((media << 2u) | dielectric->medium) : media >> 2u;
  }

  return native_dielectric_continue(
      kg, state, sd, bsdf->weight, direction, media, next_importance, reflected, background_fallback);
}

/* The fixed-raster sample cycle contains a mirror slot for each possible hit and
 * one all-transmission slot. Local lighting is already evaluated. Of the slots
 * sharing this prefix one takes the mirror, the rest continue through glass.
 * Compensate only radiance, preserving native importance and RGB thresholds. */
ccl_device_inline int integrate_surface_mapped_mirror(KernelGlobals kg,
                                                      IntegratorState state,
                                                      const ccl_private ShaderData *sd,
                                                      const int remaining)
{
  for (int i = 0; i < sd->num_closure; ++i) {
    const ccl_private ShaderClosure *sc = &sd->closure[i];
    if (sc->type != CLOSURE_BSDF_MICROFACET_GGX_ID) {
      continue;
    }
    const ccl_private MicrofacetBsdf *bsdf = (const ccl_private MicrofacetBsdf *)sc;
    if (bsdf->fresnel_type != MicrofacetFresnel::NONE || !bsdf->fresnel) {
      continue;
    }
    const ccl_private NativeMirrorImportance *mirror = (const ccl_private NativeMirrorImportance *)bsdf->fresnel;
    if (mirror->one_minus_cos_angle != NATIVE_PROJECTED_MIRROR_AXIS_ONLY) {
      continue;
    }
    const bool fallback = kernel_data.integrator.native_dielectric_reflection_limit == 0;
    const float importance = INTEGRATOR_STATE(state, path, native_ray_importance) *
                             mirror->reflectivity * 0.95f;
    if ((!fallback && importance < mirror->threshold) ||
        !native_reflectivity_above_cutoff(spectrum_to_rgb(sc->weight), mirror->threshold, 0))
    {
      return LABEL_NONE;
    }
    return native_dielectric_continue(kg,
                                      state,
                                      sd,
                                      sc->weight * float(remaining),
                                      mirror->cone_axis,
                                      INTEGRATOR_STATE(state, path, native_dielectric_media),
                                      importance,
                                      true,
                                      fallback);
  }
  return LABEL_NONE;
}

ccl_device_inline bool native_medium_cross(IntegratorState state, const bool exit, const float ior)
{
  const int depth = INTEGRATOR_STATE(state, path, native_medium_depth);
  if (exit) {
    INTEGRATOR_STATE_WRITE(state, path, native_medium_depth) = max(depth - 1, 0);
    return true;
  }
  if (depth == 16 || !(ior >= 1.0e-5f && ior <= 1.0e5f)) {
    return false;
  }
  INTEGRATOR_STATE_ARRAY_WRITE(state, native_media, depth, ior) = ior;
  INTEGRATOR_STATE_WRITE(state, path, native_medium_depth) = depth + 1;
  return true;
}

ccl_device_forceinline int integrate_surface_bsdf_bssrdf_bounce(
    KernelGlobals kg,
    IntegratorState state,
    ccl_private ShaderData *sd,
    const ccl_private RNGState *rng_state,
    const bool native_surface_budget,
    const bool native_at_limit)
{
  /* Sample BSDF or BSSRDF. */
  if (!(sd->runtime_flag & (SR_BSDF | SR_BSSRDF))) {
    return LABEL_NONE;
  }

  if (kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_PROJECTED_DIELECTRICS) {
    const bool paired = kernel_data.integrator.use_native_mapped_mirror;
    if (paired && INTEGRATOR_STATE(state, path, glossy_bounce) == 0) {
      const int depth = INTEGRATOR_STATE(state, path, transmission_bounce);
      const int period = kernel_data.integrator.native_dielectric_transmission_limit + 2;
      const int remaining = period - depth;
      if (INTEGRATOR_STATE(state, path, sample) % period == depth) {
        return integrate_surface_mapped_mirror(kg, state, sd, remaining);
      }
      INTEGRATOR_STATE_WRITE(state, path, throughput) *= float(remaining) / float(remaining - 1);
    }
    for (int i = 0; i < sd->num_closure; i++) {
      const ccl_private ShaderClosure *sc = &sd->closure[i];
      if (sc->type == CLOSURE_BSDF_MICROFACET_GGX_REFRACTION_ID) {
        const ccl_private MicrofacetBsdf *bsdf = (const ccl_private MicrofacetBsdf *)sc;
        if (bsdf->fresnel_type == MicrofacetFresnel::NONE && bsdf->fresnel) {
          const ccl_private NativeDielectric *dielectric =
              (const ccl_private NativeDielectric *)bsdf->fresnel;
          return integrate_surface_native_dielectric(kg, state, sd, bsdf, dielectric);
        }
      }
    }
    if (paired) {
      /* A discarded transmission closure is a zero contribution, never a
       * request to sample the authored mirror or diffuse lobe again. */
      return LABEL_NONE;
    }
  }

  ccl_attr_maybe_unused bool excluded_diffuse = false;
  if ((kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_PROJECTED_MIRRORS) &&
      kernel_data.integrator.max_diffuse_bounce == 1 && sd->num_closure > 1)
  {
    /* The device counter includes the direct hit. With only that hit enabled,
     * diffuse contributes to the earlier direct-light pass. Remove it from
     * both continuation selection and the combined BSDF evaluation and PDF. */
    for (int i = 0; i < sd->num_closure; i++) {
      const ccl_private ShaderClosure *sc = &sd->closure[i];
      if (sc->type != CLOSURE_BSDF_MICROFACET_GGX_ID) {
        continue;
      }
      const ccl_private MicrofacetBsdf *bsdf = (const ccl_private MicrofacetBsdf *)sc;
      const ccl_private NativeMirrorImportance *mirror = bsdf->fresnel_type == MicrofacetFresnel::NONE ?
          (const ccl_private NativeMirrorImportance *)bsdf->fresnel : nullptr;
      if (mirror && mirror->one_minus_cos_angle == NATIVE_PROJECTED_MIRROR_AXIS_ONLY) {
        for (int j = 0; j < sd->num_closure; j++) {
          ccl_private ShaderClosure *diffuse = &sd->closure[j];
          if (CLOSURE_IS_BSDF_DIFFUSE(diffuse->type)) {
            diffuse->type = CLOSURE_NONE_ID;
            diffuse->sample_weight = 0.0f;
            excluded_diffuse = true;
          }
        }
        break;
      }
    }
  }

  float3 rand_bsdf = path_state_rng_3D(kg, rng_state, PRNG_SURFACE_BSDF);
  float selection_probability;
  const ccl_private ShaderClosure *sc = surface_shader_bsdf_bssrdf_pick(
      sd, &rand_bsdf, &selection_probability);

#ifdef __SUBSURFACE__
  /* BSSRDF closure, we schedule subsurface intersection kernel. */
  if (CLOSURE_IS_BSSRDF(sc->type)) {
    return subsurface_bounce(kg, state, sd, sc);
  }
#endif
  if (CLOSURE_IS_RAY_PORTAL(sc->type)) {
    return integrate_surface_ray_portal(kg, state, sd, sc);
  }

  /* BSDF closure, sample direction. */
  float bsdf_pdf = 0.0f;
  float unguided_bsdf_pdf = 0.0f;
  BsdfEval bsdf_eval ccl_optional_struct_init;
  float3 bsdf_wo ccl_optional_struct_init;
  int label;

  float2 bsdf_sampled_roughness = make_float2(1.0f, 1.0f);
  float bsdf_eta = 1.0f;
  float mis_pdf = 1.0f;

  float bsdf_avg_roughness_squared = 0.0f;

#if defined(__PATH_GUIDING__) && PATH_GUIDING_LEVEL >= 4
  /* Guiding was prepared using the original closure mixture. */
  if (!excluded_diffuse && kernel_data.integrator.use_surface_guiding &&
      (kernel_data.kernel_features & KERNEL_FEATURE_PATH_GUIDING))
  {
    label = surface_shader_bsdf_guided_sample_closure(kg,
                                                      state,
                                                      sd,
                                                      sc,
                                                      rand_bsdf,
                                                      &bsdf_eval,
                                                      &bsdf_wo,
                                                      &bsdf_pdf,
                                                      &mis_pdf,
                                                      &unguided_bsdf_pdf,
                                                      &bsdf_sampled_roughness,
                                                      &bsdf_eta,
                                                      rng_state,
                                                      bsdf_avg_roughness_squared);

    if (bsdf_pdf == 0.0f || bsdf_eval_is_zero(&bsdf_eval)) {
      return LABEL_NONE;
    }

    INTEGRATOR_STATE_WRITE(state, path, unguided_throughput) *= bsdf_pdf / unguided_bsdf_pdf;
  }
  else
#endif
  {
    label = surface_shader_bsdf_sample_closure(kg,
                                               sd,
                                               sc,
                                               rand_bsdf,
                                               &bsdf_eval,
                                               &bsdf_wo,
                                               &bsdf_pdf,
                                               &bsdf_sampled_roughness,
                                               &bsdf_eta,
                                               bsdf_avg_roughness_squared);

    if (bsdf_pdf == 0.0f || bsdf_eval_is_zero(&bsdf_eval)) {
      return LABEL_NONE;
    }
    mis_pdf = bsdf_pdf;
    unguided_bsdf_pdf = bsdf_pdf;
  }

  /* A bent continuation consumes the same native budget as a transparent
   * sheet. At the limit sample the world in the unchanged incident direction. */
  if (native_at_limit && (kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_DYNAMIC_MEDIA) &&
      (label & LABEL_TRANSMIT) && !(label & LABEL_TRANSPARENT))
  {
    INTEGRATOR_STATE_WRITE(state, path, throughput) *= bsdf_eval_sum(&bsdf_eval) / bsdf_pdf;
    return LABEL_NATIVE_BACKGROUND_FALLBACK;
  }
  float native_reflected_importance = -1.0f;
  if ((label & LABEL_TRANSMIT) && (kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_DYNAMIC_MEDIA) &&
      sd->object != OBJECT_NONE &&
      (kernel_data_fetch(objects, sd->object).native_fog_flags & NATIVE_MEDIUM_BOUNDARY))
  {
    const int depth = INTEGRATOR_STATE(state, path, native_medium_depth);
    const float current = depth == 0 ? kernel_data.integrator.native_dielectric_ior.x :
                                       INTEGRATOR_STATE_ARRAY(state, native_media, depth - 1, ior);
    const bool exit = (sd->runtime_flag & SR_BACKFACING) != 0;
    float ior = current;
    if (sc->type == CLOSURE_BSDF_MICROFACET_GGX_REFRACTION_ID &&
        (kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_TRANSMISSION_IMPORTANCE)) {
      const ccl_private MicrofacetBsdf *glass = (const ccl_private MicrofacetBsdf *)sc;
      const float importance = INTEGRATOR_STATE(state, path, native_ray_importance);
      if (glass->fresnel_type == MicrofacetFresnel::NONE && glass->fresnel && importance >= 0.0f) {
        const ccl_private NativeDielectric *control = (const ccl_private NativeDielectric *)glass->fresnel;
        native_reflected_importance = importance * control->transparency * 0.95f;
        if (native_reflected_importance < control->threshold) {
          return LABEL_NONE;
        }
      }
    }
    if (!exit && sc->type == CLOSURE_BSDF_MICROFACET_GGX_REFRACTION_ID) {
      /* The SVM input for an entering ray is the material index divided by
       * the current medium. Undo that division to store the actual index. */
      ior *= ((const ccl_private MicrofacetBsdf *)sc)->ior;
    }
    if (!native_medium_cross(state, exit, ior)) {
      return LABEL_NONE;
    }
  }

  bool cone_reflection = false;
  bool projected_mirror = false;
  if ((kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_TRANSMISSION_IMPORTANCE) &&
      (label & (LABEL_REFLECT | LABEL_SINGULAR)) == (LABEL_REFLECT | LABEL_SINGULAR) &&
      sc->type == CLOSURE_BSDF_MICROFACET_GGX_ID)
  {
    const ccl_private MicrofacetBsdf *bsdf = (const ccl_private MicrofacetBsdf *)sc;
    const float importance = INTEGRATOR_STATE(state, path, native_ray_importance);
    const ccl_private NativeMirrorImportance *mirror = bsdf->fresnel_type == MicrofacetFresnel::NONE ?
        (const ccl_private NativeMirrorImportance *)bsdf->fresnel : nullptr;
    projected_mirror = mirror && mirror->one_minus_cos_angle == NATIVE_PROJECTED_MIRROR_AXIS_ONLY;
    if (projected_mirror) {
      bsdf_wo = mirror->cone_axis;
    }
    else if (mirror && mirror->one_minus_cos_angle > 0.0f && mirror->one_minus_cos_angle <= 1.0f &&
        INTEGRATOR_STATE(state, path, native_cone_bounce) < 4)
    {
      /* Blur the outgoing mirror ray, retaining its weight and singular MIS treatment.
       * Normalize over the portion of the cone above the geometric horizon. */
      float2 uv = make_float2(rand_bsdf.x, rand_bsdf.y);
      uint rng = integrator_state_lcg_init(state, 0xadf63a91u);
      for (int attempt = 0; attempt < 64; ++attempt) {
        float cos_theta, pdf;
        const float3 candidate = sample_uniform_cone(
            mirror->cone_axis, mirror->one_minus_cos_angle, uv, &cos_theta, &pdf);
        if (dot(candidate, sd->Ng) > 0.0f) {
          bsdf_wo = candidate;
          cone_reflection = true;
          break;
        }
        uv.x = lcg_step_float(&rng);
        uv.y = lcg_step_float(&rng);
      }
      if (!cone_reflection) {
        return LABEL_NONE;
      }
      INTEGRATOR_STATE_WRITE(state, path, native_cone_bounce) =
          INTEGRATOR_STATE(state, path, native_cone_bounce) + 1;
    }
    else if (mirror && mirror->one_minus_cos_angle > 0.0f && mirror->one_minus_cos_angle <= 1.0f) {
      /* The sharp continuation retains the authored axis, even below the horizon. */
      bsdf_wo = mirror->cone_axis;
    }
    if (importance >= 0.0f && mirror && mirror->reflectivity >= 0.0f && mirror->threshold >= 0.0f) {
      const int depth = INTEGRATOR_STATE(state, path, glossy_bounce);
      native_reflected_importance = importance * mirror->reflectivity * 0.95f;
      if (native_reflected_importance < mirror->threshold ||
          (mirror->depth_limit >= 0 && depth >= mirror->depth_limit) ||
          !native_reflectivity_above_cutoff(spectrum_to_rgb(sc->weight), mirror->threshold, depth))
      {
        return LABEL_NONE;
      }
    }
  }

  const bool secondary_receiver = (kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_LIGHT_RECEIVER) &&
                                  kernel_data.integrator.native_receiver_diffuse_tangent >= 0.0f;
  const float projected_mirror_min = projected_mirror ?
                                         kernel_data.integrator.native_texture_cone_min_distance :
                                         0.0f;
  if (label & LABEL_TRANSPARENT) {
    if (kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_TRANSMISSION_IMPORTANCE) {
      const ccl_private TransparentBsdf *bsdf = (const ccl_private TransparentBsdf *)sc;
      const float importance = INTEGRATOR_STATE(state, path, native_ray_importance);
      if (importance >= 0.0f && bsdf->native_importance_threshold >= 0.0f) {
        const float next_importance = importance * bsdf->native_transparency * 0.95f;
        if (!native_at_limit && next_importance < bsdf->native_importance_threshold) {
          return LABEL_NONE;
        }
        INTEGRATOR_STATE_WRITE(state, path, native_ray_importance) = next_importance;
      }
      else {
        INTEGRATOR_STATE_WRITE(state, path, native_ray_importance) = -1.0f;
      }
    }
    if ((kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_FOG_FILM) &&
        (INTEGRATOR_STATE(state, path, flag) & PATH_RAY_TRANSPARENT_BACKGROUND))
    {
      const ccl_global KernelObject &object = kernel_data_fetch(objects, sd->object);
      if (object.native_surface_transmission >= 0.0f) {
        INTEGRATOR_STATE_WRITE(state, path, native_fog_scalar_transmission) *=
            object.native_surface_transmission;
        INTEGRATOR_STATE_WRITE(state, path, native_film_transmission_weight) /=
            selection_probability;
      }
    }
    if (kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_TEXTURE_CONE) {
      float3 cone = INTEGRATOR_STATE(state, path, native_texture_cone);
      if (cone.y >= 0.0f) {
        cone.x += 2.0f * cone.y * max(0.0f, sd->ray_length - cone.z);
        cone.z = sd->ray_length + 0.5f * kernel_data.integrator.native_texture_cone_min_distance;
        INTEGRATOR_STATE_WRITE(state, path, native_texture_cone) = cone;
      }
    }
    /* Only need to modify start distance for transparent. */
    INTEGRATOR_STATE_WRITE(state, ray, tmin) = intersection_t_offset(sd->ray_length);
    if (kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_FOG) {
      INTEGRATOR_STATE_WRITE(state, path, native_fog_span_start) = sd->ray_length;
    }
  }
  else {
    /* Setup ray with changed origin and direction. */
    const float3 D = normalize(bsdf_wo);
    /* A positive authored minimum protects the exact hit origin against self-intersection.
     * Keep the numerical offset for callers that supply no minimum. */
    INTEGRATOR_STATE_WRITE(state, ray, P) = projected_mirror_min > 0.0f ?
                                               sd->P :
                                               integrate_surface_ray_offset(kg, sd, sd->P, D);
    INTEGRATOR_STATE_WRITE(state, ray, D) = D;
    INTEGRATOR_STATE_WRITE(state, ray, tmin) = projected_mirror_min;
    INTEGRATOR_STATE_WRITE(state, ray, tmax) = FLT_MAX;
    if (kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_FOG) {
      INTEGRATOR_STATE_WRITE(state, path, native_fog_span_start) = -1.0f;
    }
#ifdef __RAY_DIFFERENTIALS__
    INTEGRATOR_STATE_WRITE(state, ray, dP) = differential_make_compact(sd->dP);

    /* Widen ray differences, with same logic as NEE sampling to ensure
     * both MIS strategies converge to the same result. */
    const float dD = bsdf_widen_dD(
        kg, INTEGRATOR_STATE(state, ray, dD), bsdf_avg_roughness_squared);
    INTEGRATOR_STATE_WRITE(state, ray, dD) = dD;
#endif
  }

  /* Update throughput. */
  const Spectrum bsdf_weight = bsdf_eval_sum(&bsdf_eval) / bsdf_pdf;
  INTEGRATOR_STATE_WRITE(state, path, throughput) *= bsdf_weight;

  if (kernel_data.kernel_features & KERNEL_FEATURE_LIGHT_PASSES) {
    if (INTEGRATOR_STATE(state, path, bounce) == 0) {
      INTEGRATOR_STATE_WRITE(state, path, pass_diffuse_weight) = bsdf_eval_pass_diffuse_weight(
          &bsdf_eval);
      INTEGRATOR_STATE_WRITE(state, path, pass_glossy_weight) = bsdf_eval_pass_glossy_weight(
          &bsdf_eval);
    }
  }

  /* Update path state */
  if (!(label & LABEL_TRANSPARENT)) {
    const float min_ray_pdf = INTEGRATOR_STATE(state, path, min_ray_pdf);
    INTEGRATOR_STATE_WRITE(state, path, mis_ray_pdf) = mis_pdf;
    INTEGRATOR_STATE_WRITE(state, path, mis_origin_n) = sd->N;
    INTEGRATOR_STATE_WRITE(state, path, min_ray_pdf) = fminf(unguided_bsdf_pdf, min_ray_pdf);

#ifdef __LIGHT_LINKING__
    if (kernel_data.kernel_features & KERNEL_FEATURE_LIGHT_LINKING) {
      INTEGRATOR_STATE_WRITE(state, path, mis_ray_object) = sd->object;
      if (label & LABEL_DIFFUSE) {
        /* Diffuse scattering starts a new illumination choice at this receiver. */
        INTEGRATOR_STATE_WRITE(state, path, glossy_path_light_set) = -1;
      }
      else if (cone_reflection || ((label & LABEL_GLOSSY) && !(label & LABEL_SINGULAR))) {
        const int set = kernel_data_fetch(objects, sd->object).glossy_path_light_set;
        if (set >= 0) {
          INTEGRATOR_STATE_WRITE(state, path, glossy_path_light_set) = set;
        }
      }
    }
#endif
  }

  /* Reflection and sharp refraction start a new segment. Advance the spot only once,
   * then widen the outgoing cone for diffuse scattering. Other direction changes
   * retain the invalid sentinel installed by path_state_next. */
  float3 receiver_cone = make_float3(0.0f, -1.0f, 0.0f);
  if (projected_mirror ||
      (secondary_receiver && !(label & (LABEL_TRANSPARENT | LABEL_RAY_PORTAL)) &&
       ((label & LABEL_REFLECT) ||
        (label & (LABEL_TRANSMIT | LABEL_SINGULAR)) == (LABEL_TRANSMIT | LABEL_SINGULAR))))
  {
    receiver_cone = INTEGRATOR_STATE(state, path, native_texture_cone);
    if (receiver_cone.y >= 0.0f) {
      /* A secondary caustics lookup inherits the full reflected diameter
       * (SfRayTracer::Reflectance). Keep the standalone projected texture radius. */
      const bool caustics = kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_CAUSTICS_SHADOWS;
      const float spread = projected_mirror && !caustics ? 1.0f : 2.0f;
      receiver_cone.x += spread * receiver_cone.y * max(0.0f, sd->ray_length - receiver_cone.z);
      /* Native offsets the origin by half the minimum on both paths. */
      const float cone_start = 0.5f * kernel_data.integrator.native_texture_cone_min_distance;
      receiver_cone.z = cone_start -
                        dot(INTEGRATOR_STATE(state, ray, P) - sd->P,
                            INTEGRATOR_STATE(state, ray, D));
      if ((label & LABEL_DIFFUSE) && kernel_data.integrator.native_receiver_diffuse_tangent > 0.0f) {
        const float tangent = kernel_data.integrator.native_receiver_diffuse_tangent;
        receiver_cone.y = max(receiver_cone.y, tangent);
        if (tangent <= 1.0f) {
          receiver_cone.y = min(1.0f, receiver_cone.y);
        }
      }
    }
  }
  path_state_next(kg, state, label, sd->runtime_flag, native_surface_budget, native_reflected_importance);
  if (receiver_cone.y >= 0.0f) {
    INTEGRATOR_STATE_WRITE(state, path, native_texture_cone) = receiver_cone;
  }

  guiding_record_surface_bounce(kg,
                                state,
                                bsdf_weight,
                                bsdf_pdf,
                                sd->N,
                                normalize(bsdf_wo),
                                bsdf_sampled_roughness,
                                bsdf_eta);

  return label;
}

#ifdef __VOLUME__
ccl_device_forceinline int integrate_surface_volume_only_bounce(KernelGlobals kg,
                                                                IntegratorState state,
                                                                ccl_private ShaderData *sd)
{
  const int native_limit = kernel_data.integrator.native_surface_recursion_limit;
  if (native_limit >= 0 && sd->object != OBJECT_NONE &&
      (kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_FOG))
  {
    const ccl_global KernelObject &object = kernel_data_fetch(objects, sd->object);
    const bool native_boundary = (object.native_fog_flags & (NATIVE_VOLUME_HAZE | NATIVE_VOLUME_MIST)) ||
                                 object.native_fog.density >= 0.0f;
    /* The native volume-only fallback has a minimum budget of 32. */
    if (native_boundary && path_state_native_surface_recursion(state) >= max(native_limit, 32)) {
      /* Native volume continuation at its cap samples the environment without tracing. */
      return (INTEGRATOR_STATE(state, path, flag) & PATH_RAY_DIFFUSE_ANCESTOR) ?
                 LABEL_NONE :
                 LABEL_NATIVE_BACKGROUND_FALLBACK;
    }
  }
  if (!path_state_volume_next(state)) {
    return LABEL_NONE;
  }

  /* Only modify start distance. */
  INTEGRATOR_STATE_WRITE(state, ray, tmin) = intersection_t_offset(sd->ray_length);
  if (kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_FOG) {
    INTEGRATOR_STATE_WRITE(state, path, native_fog_span_start) = sd->ray_length;
  }

  return LABEL_TRANSMIT | LABEL_TRANSPARENT;
}
#endif

ccl_device_forceinline bool integrate_surface_terminate(IntegratorState state,
                                                        const uint32_t path_flag)
{
  const float continuation_probability = (path_flag & PATH_RAY_TERMINATE_ON_NEXT_SURFACE) ?
                                             0.0f :
                                             float(INTEGRATOR_STATE(
                                                 state, path, continuation_probability));
  if (continuation_probability == 0.0f) {
    return true;
  }
  if (continuation_probability != 1.0f) {
    INTEGRATOR_STATE_WRITE(state, path, throughput) /= continuation_probability;
  }

  return false;
}

#if defined(__AO__)
ccl_device_forceinline void integrate_surface_ao(KernelGlobals kg,
                                                 IntegratorState state,
                                                 const ccl_private ShaderData *ccl_restrict sd,
                                                 const ccl_private RNGState *ccl_restrict
                                                     rng_state)
{
  const PathRayVisibility path_visibility = INTEGRATOR_STATE(state, path, visibility);
  const uint32_t path_flag = INTEGRATOR_STATE(state, path, flag);

  if (!(kernel_data.kernel_features & KERNEL_FEATURE_AO_ADDITIVE) &&
      !(path_visibility & PATH_RAY_VISIBILITY_CAMERA))
  {
    return;
  }

  /* Skip AO for paths that were split off for shadow catchers to avoid double-counting. */
  if (path_flag & PATH_RAY_SHADOW_CATCHER_PASS) {
    return;
  }

  const float2 rand_bsdf = path_state_rng_2D(kg, rng_state, PRNG_SURFACE_BSDF);

  float3 ao_N;
  const Spectrum ao_weight = surface_shader_ao(
      sd, kernel_data.integrator.ao_additive_factor, &ao_N);

  float3 ao_D;
  float ao_pdf;
  sample_cos_hemisphere(ao_N, rand_bsdf, &ao_D, &ao_pdf);

  bool skip_self = true;

  Ray ray ccl_optional_struct_init;
  ray.P = shadow_ray_offset(kg, sd, ao_D, &skip_self);
  ray.D = ao_D;
  if (skip_self) {
    ray.P = integrate_surface_ray_offset(kg, sd, ray.P, ray.D);
  }
  ray.tmin = 0.0f;
  ray.tmax = kernel_data.integrator.ao_bounces_distance;
  ray.time = sd->time;
  ray.self.object = (skip_self) ? sd->object : OBJECT_NONE;
  ray.self.prim = (skip_self) ? sd->prim : PRIM_NONE;
  ray.self.light_object = OBJECT_NONE;
  ray.self.light_prim = PRIM_NONE;
  ray.dP = differential_zero_compact();
  ray.dD = differential_zero_compact();

  /* Branch off shadow kernel. */
  IntegratorShadowState shadow_state = integrator_shadow_path_init(
      kg, state, DEVICE_KERNEL_INTEGRATOR_INTERSECT_SHADOW, true);

#  ifdef __VOLUME__
  /* Copy volume stack and enter/exit volume. */
  integrator_state_copy_volume_stack_to_shadow(kg, shadow_state, state);
#  endif

  /* Write shadow ray and associated state to global memory. */
  integrator_state_write_shadow_ray(kg, shadow_state, &ray);
  integrator_state_write_shadow_ray_self(shadow_state, &ray);

  /* Copy state from main path to shadow path. */
  const uint16_t bounce = INTEGRATOR_STATE(state, path, bounce);
  const uint16_t transparent_bounce = INTEGRATOR_STATE(state, path, transparent_bounce);
  const uint32_t shadow_flag = INTEGRATOR_STATE(state, path, flag) | PATH_RAY_SHADOW_FOR_AO;
  const Spectrum throughput = INTEGRATOR_STATE(state, path, throughput) * surface_shader_alpha(sd);

  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, render_pixel_index) = INTEGRATOR_STATE(
      state, path, render_pixel_index);
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, rng_offset) = INTEGRATOR_STATE(
      state, path, rng_offset);
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, rng_pixel) = INTEGRATOR_STATE(
      state, path, rng_pixel);
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, sample) = INTEGRATOR_STATE(
      state, path, sample);
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, visibility) = INTEGRATOR_STATE(
      state, path, visibility);
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, flag) = shadow_flag;
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, bounce) = bounce;
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, transparent_bounce) = transparent_bounce;
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, volume_bounds_bounce) = INTEGRATOR_STATE(
      state, path, volume_bounds_bounce);
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, throughput) = throughput;

  if (kernel_data.kernel_features & KERNEL_FEATURE_AO_ADDITIVE) {
    INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, unshadowed_throughput) = ao_weight;
  }
}
#endif /* defined(__AO__) */

ccl_device_inline void integrate_surface_disable_native_transmission(ccl_private ShaderData *sd)
{
  bool has_bsdf = false;
  for (int i = 0; i < sd->num_closure; i++) {
    ccl_private ShaderClosure *sc = &sd->closure[i];
    if (sc->type == CLOSURE_BSDF_TRANSPARENT_ID) {
      sc->type = CLOSURE_NONE_ID;
      sc->sample_weight = 0.0f;
    }
    has_bsdf = has_bsdf || CLOSURE_IS_BSDF(sc->type);
  }
  sd->closure_transparent_extinction = zero_spectrum();
  sd->runtime_flag &= ~SR_TRANSPARENT;
  if (!has_bsdf) {
    sd->runtime_flag &= ~(SR_BSDF | SR_BSDF_HAS_EVAL);
  }
}

ccl_device_inline const ccl_private ShaderClosure *integrate_surface_native_raydiosity_diffuse(
    const ccl_private ShaderData *sd)
{
  for (int i = 0; i < sd->num_closure; i++) {
    const ccl_private ShaderClosure *sc = &sd->closure[i];
    if (CLOSURE_IS_BSDF_DIFFUSE(sc->type) && sc->type < CLOSURE_BSDF_TRANSLUCENT_ID) {
      return sc;
    }
  }
  return nullptr;
}

ccl_device_inline void integrate_surface_native_raydiosity_parent(
    KernelGlobals kg,
    ConstIntegratorState state,
    const ccl_private ShaderData *sd,
    ccl_global float *ccl_restrict render_buffer,
    const PathRayVisibility visibility,
    const uint32_t path_flag)
{
  const int position = kernel_data.film.pass_native_parent_position;
  const int normal = kernel_data.film.pass_native_parent_normal;
  const int geometry = kernel_data.film.pass_native_parent_geometry;
  const int throughput = kernel_data.film.pass_native_parent_throughput;
  if (position == PASS_UNUSED || normal == PASS_UNUSED || geometry == PASS_UNUSED ||
      throughput == PASS_UNUSED || kernel_data.native_raydiosity_probe_seed != 0 ||
      !(visibility & PATH_RAY_VISIBILITY_CAMERA) || (path_flag & PATH_RAY_SHADOW_CATCHER_PASS) ||
      INTEGRATOR_STATE(state, path, sample) != 0 || sd->object == OBJECT_NONE ||
      !is_zero(surface_shader_transparency(sd)))
  {
    return;
  }
  if ((kernel_data.kernel_features & KERNEL_FEATURE_NODE_PORTAL) &&
      INTEGRATOR_STATE(state, path, portal_bounce) != 0)
  {
    return;
  }

  const ccl_private ShaderClosure *diffuse = integrate_surface_native_raydiosity_diffuse(sd);
  /* Native ambient gathering survives a black direct diffuse texel. Only tagged
   * receivers with an unmodified shading normal can omit the diffuse closure. */
  if (diffuse == nullptr &&
      !(kernel_data_fetch(objects, sd->object).native_fog_flags & NATIVE_RAYDIOSITY_RECEIVER))
  {
    return;
  }
  ccl_global float *pixel = film_pass_pixel_render_buffer(kg, state, render_buffer);
  if (pixel[position + 3] != 0.0f) {
    return;
  }

  /* A single camera path owns sample zero, including its straight continuations. */
  film_overwrite_pass_float3(pixel + position, sd->P);
  film_overwrite_pass_float3(
      pixel + normal, diffuse ? diffuse->N : safe_normalize_fallback(sd->N, sd->N));
  film_overwrite_pass_float(pixel + normal + 3, sd->ray_length);
  film_overwrite_pass_float3(pixel + geometry, sd->Ng);
  film_overwrite_pass_float(pixel + geometry + 3, sd->time);
  film_overwrite_pass_float3(
      pixel + throughput, spectrum_to_rgb(INTEGRATOR_STATE(state, path, throughput)));
  film_overwrite_pass_float(pixel + throughput + 3,
                            (sd->runtime_flag & SR_NATIVE_GATHER_SELECTOR) ?
                                sd->native_gather_selector :
                                0.0f);
  film_overwrite_pass_float(pixel + position + 3, float(sd->object) + 1.0f);
}

ccl_device_inline int integrate_surface_native_raydiosity_probe(KernelGlobals kg,
                                                                 IntegratorState state,
                                                                 const ccl_private ShaderData *sd)
{
  const ccl_private ShaderClosure *diffuse = integrate_surface_native_raydiosity_diffuse(sd);
  if (diffuse == nullptr) {
    return LABEL_NONE;
  }

  const uint seed = uint(kernel_data.native_raydiosity_probe_seed - 1);
  const uint ordinal = INTEGRATOR_STATE(state, path, native_raydiosity_probe_sample);
  /* The first native diffuse level uses dimensions 2 and 3 for its QMC rotation. */
  const float2 rotation = native_raydiosity_qmc_rotation(seed, 2u);
  const float3 normal = diffuse->N;
  const float3 direction = native_raydiosity_direction(
      native_raydiosity_qmc_sample(rotation, ordinal), normal);
  if (dot(direction, sd->Ng) <= 0.0f) {
    /* A rejected direction leaves its output slot empty. A full gather resamples. */
    return LABEL_NONE;
  }

  const float2 cone = INTEGRATOR_STATE(state, path, native_fog_cone);
  const float half_minimum = 0.5f * kernel_data_fetch(native_volume_data,
                                                     NATIVE_FOG_SAMPLING_RAY_MIN_DISTANCE);
  Ray ray ccl_optional_struct_init;
  ray.P = sd->P + half_minimum * normal;
  ray.D = normalize(direction);
  ray.tmin = half_minimum;
  ray.tmax = FLT_MAX;
  ray.time = sd->time;
#ifdef __RAY_DIFFERENTIALS__
  ray.dP = cone.y;
  ray.dD = cone.x;
#endif
  integrator_state_write_ray(state, &ray);

  path_state_native_raydiosity_child(kg, state, sd->runtime_flag, cone);
  return LABEL_REFLECT | LABEL_DIFFUSE;
}

template<uint64_t node_feature_mask>
ccl_device int integrate_surface(KernelGlobals kg,
                                 IntegratorState state,
                                 ccl_global float *ccl_restrict render_buffer)

{
  PROFILING_INIT_FOR_SHADER(kg, PROFILING_SHADE_SURFACE_SETUP);

  /* Setup shader data. */
  ShaderData sd;
  integrate_surface_shader_setup(kg, state, &sd);
  PROFILING_SHADER(sd.object, sd.shader);

  int continue_path_label = 0;

  const PathRayVisibility path_visibility = INTEGRATOR_STATE(state, path, visibility);
  const uint32_t path_flag = INTEGRATOR_STATE(state, path, flag);
  const bool native_raydiosity_probe = kernel_data.native_raydiosity_probe_seed != 0;
  const bool native_raydiosity_primary = path_state_native_raydiosity_probe_primary(kg, path_flag);

  /* Skip most work for volume bounding surface. */
#ifdef __VOLUME__
  if (!(sd.shader_flag & SD_HAS_ONLY_VOLUME)) {
#endif
    const int native_limit = kernel_data.integrator.native_surface_recursion_limit;
    const bool native_surface_budget =
        native_limit >= 0 && sd.object != OBJECT_NONE &&
        kernel_data_fetch(objects, sd.object).native_surface_transmission >= 0.0f;
    const int bent = (kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_DYNAMIC_MEDIA) ?
                         INTEGRATOR_STATE(state, path, transmission_bounce) : 0;
    const bool native_at_limit = native_surface_budget &&
                                 path_state_native_surface_recursion(state) + bent >= native_limit;
#ifdef __SUBSURFACE__
    /* Can skip shader evaluation for BSSRDF exit point without bump mapping. */
    if (!(path_flag & PATH_RAY_SUBSURFACE) || ((sd.shader_flag & SD_HAS_BSSRDF_BUMP)))
#endif
    {
      /* Evaluate shader. */
      PROFILING_EVENT(PROFILING_SHADE_SURFACE_EVAL);
      surface_shader_eval<node_feature_mask>(
          kg, state, &sd, render_buffer, path_visibility, path_flag);
    }

    if (sd.runtime_flag & SR_CACHE_MISS) {
      return LABEL_CACHE_MISS;
    }

#ifdef __SPECTRAL__
    if (sd.runtime_flag & SR_BSDF_HAS_DISPERSION) {
      update_path_throughput_for_dispersion(kg, state, sd.rand_wavelength);
    }
#endif

    /* After shader evaluation, in case of texture cache miss. */
    guiding_record_surface_segment(kg, state, &sd);

#ifdef __SUBSURFACE__
    if (path_flag & PATH_RAY_SUBSURFACE) {
      /* When coming from inside subsurface scattering, setup a diffuse
       * closure to perform lighting at the exit point. */
      subsurface_shader_data_setup(kg, &sd);
      INTEGRATOR_STATE_WRITE(state, path, flag) &= ~PATH_RAY_SUBSURFACE;
    }
    else
#endif
    {
      /* Filter closures. */
      surface_shader_prepare_closures(kg, state, &sd, path_visibility);
      if (native_at_limit && (path_flag & PATH_RAY_DIFFUSE_ANCESTOR)) {
        /* Native does not sample a fallback background through a diffuse ancestor. */
        integrate_surface_disable_native_transmission(&sd);
      }

      if (native_raydiosity_primary && is_zero(surface_shader_transparency(&sd))) {
        return integrate_surface_native_raydiosity_probe(kg, state, &sd);
      }

      /* Evaluate holdout. */
      if (!integrate_surface_holdout(kg, state, &sd, render_buffer)) {
        return LABEL_NONE;
      }

      /* Write emission. */
      if (!native_raydiosity_primary && (sd.runtime_flag & SR_EMISSION)) {
        integrate_surface_emission(kg, state, &sd, render_buffer);
      }

      /* Perform path termination. Most paths have already been terminated in
       * the intersect_closest kernel, this is just for emission and for dividing
       * throughput by the probability at the right moment.
       *
       * Also ensure we don't do it twice for SSS at both the entry and exit point. */
      if (integrate_surface_terminate(state, path_flag)) {
        return LABEL_NONE;
      }

      integrate_surface_native_raydiosity_parent(
          kg, state, &sd, render_buffer, path_visibility, path_flag);

      /* Write render passes. */
#ifdef __PASSES__
      PROFILING_EVENT(PROFILING_SHADE_SURFACE_PASSES);
      film_write_data_passes(kg, state, path_flag, &sd, render_buffer);
#endif

#ifdef __DENOISING_FEATURES__
      film_write_denoising_features_surface(kg, state, path_flag, &sd, render_buffer);
#endif
    }

    /* Load random number state. */
    RNGState rng_state;
    path_state_rng_load(state, &rng_state);

#if defined(__PATH_GUIDING__) && PATH_GUIDING_LEVEL >= 4
    if (kernel_data.kernel_features & KERNEL_FEATURE_PATH_GUIDING) {
      surface_shader_prepare_guiding(kg, state, &sd, &rng_state);
      guiding_write_debug_passes(kg, state, &sd, render_buffer);
    }
#endif
    /* Direct light. */
    PROFILING_EVENT(PROFILING_SHADE_SURFACE_DIRECT_LIGHT);
    if (!native_raydiosity_primary) {
      const ShaderEvalResult result = integrate_surface_direct_light<node_feature_mask>(
          kg, state, &sd, &rng_state);
      if (result == SHADER_EVAL_CACHE_MISS) {
        return LABEL_CACHE_MISS;
      }
    }

#if defined(__AO__)
    /* Ambient occlusion pass. */
    if (!native_raydiosity_probe && (kernel_data.kernel_features & KERNEL_FEATURE_AO)) {
      PROFILING_EVENT(PROFILING_SHADE_SURFACE_AO);
      integrate_surface_ao(kg, state, &sd, &rng_state);
    }
#endif

    PROFILING_EVENT(PROFILING_SHADE_SURFACE_INDIRECT_LIGHT);
    if (sd.runtime_flag & SR_NATIVE_INDIRECT_COLOR) {
      for (int i = 0; i < sd.num_closure; ++i) {
        if (sd.closure[i].type == CLOSURE_BSDF_DIFFUSE_ID) {
          ccl_private DiffuseBsdf *bsdf = (ccl_private DiffuseBsdf *)&sd.closure[i];
          if (bsdf->separate_indirect) {
            bsdf->weight = bsdf->indirect_weight;
          }
        }
      }
    }
    if (native_raydiosity_probe) {
      /* Continue through straight transmission only. The child still had a direct-light
       * evaluation on this surface, including opaque hits. */
      if (!(sd.runtime_flag & SR_TRANSPARENT)) {
        return LABEL_NONE;
      }
      for (int i = 0; i < sd.num_closure; i++) {
        if (sd.closure[i].type != CLOSURE_BSDF_TRANSPARENT_ID) {
          sd.closure[i].type = CLOSURE_NONE_ID;
          sd.closure[i].sample_weight = 0.0f;
        }
      }
    }
    continue_path_label = integrate_surface_bsdf_bssrdf_bounce(
        kg, state, &sd, &rng_state, native_surface_budget, native_at_limit);
    if (native_at_limit && (continue_path_label & LABEL_TRANSPARENT)) {
      /* Apply this surface's tint and scalar, then sample the environment directly. */
      continue_path_label = LABEL_NATIVE_BACKGROUND_FALLBACK;
    }
#ifdef __VOLUME__
  }
  else {
    if (integrate_surface_terminate(state, path_flag)) {
      return LABEL_NONE;
    }

#  ifdef __DENOISING_FEATURES__
    film_write_denoising_features_surface_volume(kg, state, &sd, render_buffer);
#  endif

    PROFILING_EVENT(PROFILING_SHADE_SURFACE_INDIRECT_LIGHT);
    continue_path_label = integrate_surface_volume_only_bounce(kg, state, &sd);
  }

  if (continue_path_label & LABEL_TRANSMIT) {
    /* Native straight transmission with refraction disabled keeps its incoming stack.
     * Leave camera initialization and shadow intersections to their separate stack paths. */
    const bool keep_fog_stack = (kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_FOG) &&
                                (sd.shader_flag & SD_HAS_ONLY_VOLUME) && sd.object != OBJECT_NONE &&
                                !(kernel_data_fetch(objects, sd.object).native_fog_flags &
                                  NATIVE_FOG_SURFACE_STACK);
    if (!keep_fog_stack) {
      if ((kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_DYNAMIC_MEDIA) &&
          (sd.shader_flag & SD_HAS_ONLY_VOLUME) && sd.object != OBJECT_NONE &&
          (kernel_data_fetch(objects, sd.object).native_fog_flags & NATIVE_FOG_SURFACE_STACK))
      {
        /* A volume-only boundary inherits the incoming index, even within glass. */
        const int depth = INTEGRATOR_STATE(state, path, native_medium_depth);
        const float ior = depth == 0 ? kernel_data.integrator.native_dielectric_ior.x :
                                         INTEGRATOR_STATE_ARRAY(state, native_media, depth - 1, ior);
        const bool exit = (sd.runtime_flag & SR_BACKFACING) != 0;
        if (!native_medium_cross(state, exit, ior)) {
          return LABEL_NONE;
        }
      }
      volume_stack_enter_exit<false>(kg, state, &sd);
    }
  }
#endif

  return continue_path_label;
}

template<DeviceKernel current_kernel>
ccl_device_forceinline void integrator_shade_surface_next_kernel(IntegratorState state)
{
  if (INTEGRATOR_STATE(state, path, flag) & PATH_RAY_SUBSURFACE) {
    integrator_path_next(state, current_kernel, DEVICE_KERNEL_INTEGRATOR_INTERSECT_SUBSURFACE);
  }
  else {
    kernel_assert(INTEGRATOR_STATE(state, ray, tmax) != 0.0f);
    integrator_path_next(state, current_kernel, DEVICE_KERNEL_INTEGRATOR_INTERSECT_CLOSEST);
  }
}

template<uint64_t node_feature_mask = KERNEL_FEATURE_NODE_MASK_SURFACE &
                                      ~KERNEL_FEATURE_NODE_RAYTRACE,
         DeviceKernel current_kernel = DEVICE_KERNEL_INTEGRATOR_SHADE_SURFACE>
ccl_device_forceinline void integrator_shade_surface(KernelGlobals kg,
                                                     IntegratorState state,
                                                     ccl_global float *ccl_restrict render_buffer)
{
  const int continue_path_label = integrate_surface<node_feature_mask>(kg, state, render_buffer);
  if (continue_path_label == LABEL_CACHE_MISS) {
    integrator_path_cache_miss_sorted(state, current_kernel);
    return;
  }

#ifdef __MNEE__
  /* Cleanup MNEE flag and shadow path if it was not reused for shadow trace. */
  if ((kernel_data.kernel_features & KERNEL_FEATURE_MNEE) &&
      (INTEGRATOR_STATE(state, path, mnee) & PATH_MNEE_SAMPLED))
  {
    INTEGRATOR_STATE_WRITE(state, path, mnee) &= ~PATH_MNEE_SAMPLED;

    const IntegratorShadowState shadow_state = integrator_state_get_mnee_shadow_state(state);
    if (INTEGRATOR_STATE(shadow_state, shadow_path, queued_kernel) ==
        DEVICE_KERNEL_INTEGRATOR_SHADOW_PATH_MNEE_PENDING)
    {
      integrator_shadow_path_terminate(shadow_state,
                                       DEVICE_KERNEL_INTEGRATOR_SHADOW_PATH_MNEE_PENDING);
    }
  }
#endif

  if (continue_path_label == LABEL_NONE) {
    integrator_path_terminate(kg, state, render_buffer, current_kernel);
    return;
  }

  if (continue_path_label == LABEL_NATIVE_BACKGROUND_FALLBACK) {
    /* Background shading uses the intersection primitive as the sun-loop resume offset.
     * The native fallback samples the environment only, without evaluating distant lights. */
    INTEGRATOR_STATE_WRITE(state, isect, prim) = kernel_data.integrator.num_lights;
    INTEGRATOR_STATE_WRITE(state, path, flag) |= PATH_RAY_MIS_SKIP;
    integrator_path_next(state, current_kernel, DEVICE_KERNEL_INTEGRATOR_SHADE_BACKGROUND);
    return;
  }

#ifdef __SHADOW_LINKING__
  /* No need to cast shadow linking rays at a transparent bounce: the lights will be accumulated
   * via the main path in this case. BSSRDF bounces continue with intersect_subsurface. */
  if ((continue_path_label & (LABEL_TRANSPARENT | LABEL_SUBSURFACE_SCATTER)) == 0) {
    if (shadow_linking_schedule_intersection_kernel<current_kernel>(kg, state)) {
      return;
    }
  }
#endif

  integrator_shade_surface_next_kernel<current_kernel>(state);
}

ccl_device_forceinline void integrator_shade_surface_raytrace(
    KernelGlobals kg, IntegratorState state, ccl_global float *ccl_restrict render_buffer)
{
  integrator_shade_surface<KERNEL_FEATURE_NODE_MASK_SURFACE,
                           DEVICE_KERNEL_INTEGRATOR_SHADE_SURFACE_RAYTRACE>(
      kg, state, render_buffer);
}

CCL_NAMESPACE_END
