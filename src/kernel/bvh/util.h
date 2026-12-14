/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "kernel/geom/object.h"
#include "kernel/globals.h"
#include "kernel/integrator/state.h"
#include "kernel/types.h"
#include "util/math_float2.h"
#include "util/types_rgbe.h"

CCL_NAMESPACE_BEGIN

ccl_device_inline bool intersection_ray_valid(const ccl_private Ray *ray)
{
  /* NOTE: Due to some vectorization code  non-finite origin point might
   * cause lots of false-positive intersections which will overflow traversal
   * stack.
   * This code is a quick way to perform early output, to avoid crashes in
   * such cases.
   * From production scenes so far it seems it's enough to test first element
   * only.
   * Scene intersection may also called with empty rays for conditional trace
   * calls that evaluate to false, so filter those out.
   */
  return isfinite_safe(ray->P.x) && isfinite_safe(ray->D.x) && len_squared(ray->D) != 0.0f &&
         ray->tmin < FLT_MAX;
}

/* Offset intersection distance by the smallest possible amount, to skip
 * intersections at this distance. This works in cases where the ray start
 * position is unchanged and only tmin is updated, since for self
 * intersection we'll be comparing against the exact same distances.
 *
 * Always returns normalized floating point value. */
ccl_device_forceinline float intersection_t_offset(const float t)
{
  /* This is a simplified version of `nextafterf(t, FLT_MAX)`, only dealing with
   * non-negative and finite t. */
  kernel_assert(t >= 0.0f && isfinite_safe(t));

  /* Special handling of zero, which also includes handling of denormal values:
   * always return smallest normalized value. If a denormalized zero is returned
   * it will cause false-positive intersection detection with a distance of 0.
   *
   * The check relies on the fact that comparison of denormal values with zero
   * returns true. */
  if (t == 0.0f) {
    /* The exact bit value of this should be 0x1p-126, but hex floating point values notation is
     * not available in CUDA/OptiX. */
    return FLT_MIN;
  }

  const uint32_t bits = __float_as_uint(t) + 1;
  const float result = __uint_as_float(bits);

  /* Assert that the calculated value is indeed considered to be offset from the
   * original value. */
  kernel_assert(result > t);

  return result;
}

/* Ray offset to avoid self intersection.
 *
 * This function can be used to compute a modified ray start position for rays
 * leaving from a surface. This is from:
 * "A Fast and Robust Method for Avoiding Self-Intersection"
 * Ray Tracing Gems, chapter 6.
 */
ccl_device_inline float3 ray_offset(const float3 P, const float3 Ng)
{
  const float int_scale = 256.0f;
  const int3 of_i = make_int3(
      (int)(int_scale * Ng.x), (int)(int_scale * Ng.y), (int)(int_scale * Ng.z));

  const float3 p_i = make_float3(
      __int_as_float(__float_as_int(P.x) + ((P.x < 0) ? -of_i.x : of_i.x)),
      __int_as_float(__float_as_int(P.y) + ((P.y < 0) ? -of_i.y : of_i.y)),
      __int_as_float(__float_as_int(P.z) + ((P.z < 0) ? -of_i.z : of_i.z)));
  const float origin = 1.0f / 32.0f;
  const float float_scale = 1.0f / 65536.0f;
  return make_float3(fabsf(P.x) < origin ? P.x + float_scale * Ng.x : p_i.x,
                     fabsf(P.y) < origin ? P.y + float_scale * Ng.y : p_i.y,
                     fabsf(P.z) < origin ? P.z + float_scale * Ng.z : p_i.z);
}

#ifndef __KERNEL_GPU__
ccl_device int intersections_compare(const void *a, const void *b)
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
#endif

/* For subsurface scattering, only sorting a small amount of intersections
 * so bubble sort is fine for CPU and GPU. */
ccl_device_inline void sort_intersections_and_normals(ccl_private Intersection *hits,
                                                      ccl_private float3 *Ng,
                                                      uint num_hits)
{
  bool swapped;
  do {
    swapped = false;
    for (uint j = 0; j < num_hits - 1; ++j) {
      if (hits[j].t > hits[j + 1].t) {
        Intersection tmp_hit = hits[j];
        float3 tmp_Ng = Ng[j];
        hits[j] = hits[j + 1];
        Ng[j] = Ng[j + 1];
        hits[j + 1] = tmp_hit;
        Ng[j + 1] = tmp_Ng;
        swapped = true;
      }
    }
    --num_hits;
  } while (swapped);
}

/* Utility to quickly get flags from an intersection. */

ccl_device_forceinline int intersection_get_shader_flags(KernelGlobals kg,
                                                         const int prim,
                                                         const int type)
{
  int shader = 0;

  if (type & PRIMITIVE_TRIANGLE) {
    shader = kernel_data_fetch(tri_shader, prim);
  }
  else if (type == PRIMITIVE_NATIVE_PLANE) {
    shader = kernel_data_fetch(native_planes, prim).shader;
  }
#ifdef __POINTCLOUD__
  else if (type & PRIMITIVE_ANY_POINT) {
    shader = kernel_data_fetch(points_shader, prim);
  }
#endif
#ifdef __HAIR__
  else if (type & PRIMITIVE_CURVE) {
    shader = kernel_data_fetch(curves, prim).shader_id;
  }
#endif

  return kernel_data_fetch(shaders, (shader & SHADER_MASK)).flags;
}

ccl_device_forceinline int intersection_get_shader_from_isect_prim(KernelGlobals kg,
                                                                   const int prim,
                                                                   const int isect_type)
{
  int shader = 0;

  if (isect_type & PRIMITIVE_TRIANGLE) {
    shader = kernel_data_fetch(tri_shader, prim);
  }
  else if (isect_type == PRIMITIVE_NATIVE_PLANE) {
    shader = kernel_data_fetch(native_planes, prim).shader;
  }
#ifdef __POINTCLOUD__
  else if (isect_type & PRIMITIVE_ANY_POINT) {
    shader = kernel_data_fetch(points_shader, prim);
  }
#endif
#ifdef __HAIR__
  else if (isect_type & PRIMITIVE_CURVE) {
    shader = kernel_data_fetch(curves, prim).shader_id;
  }
#endif

  return shader & SHADER_MASK;
}

ccl_device_forceinline int intersection_get_shader(
    KernelGlobals kg, const ccl_private Intersection *ccl_restrict isect)
{
  return intersection_get_shader_from_isect_prim(kg, isect->prim, isect->type);
}

ccl_device_forceinline uint
intersection_get_object_flags(KernelGlobals kg, const ccl_private Intersection *ccl_restrict isect)
{
  return kernel_data_fetch(object_flag, isect->object);
}

/* TODO: find a better (faster) solution for this. Maybe store offset per object for
 * attributes needed in intersection? */
ccl_device_inline int intersection_find_attribute(KernelGlobals kg,
                                                  const int object,
                                                  const uint id)
{
  uint attr_offset = kernel_data_fetch(objects, object).attribute_map_offset;
  AttributeMap attr_map = kernel_data_fetch(attributes_map, attr_offset);

  while (attr_map.id != id) {
    if (UNLIKELY(attr_map.id == ATTR_STD_NONE)) {
      if (UNLIKELY(attr_map.element == 0)) {
        return (int)ATTR_STD_NOT_FOUND;
      }
      /* Chain jump to a different part of the table. */
      attr_offset = attr_map.offset;
    }
    else {
      attr_offset += ATTR_PRIM_TYPES;
    }
    attr_map = kernel_data_fetch(attributes_map, attr_offset);
  }

  /* return result */
  return (attr_map.element == ATTR_ELEMENT_NONE) ? (int)ATTR_STD_NOT_FOUND : attr_map.offset;
}

/* Transparent Shadows */

/* Cut-off value to stop transparent shadow tracing when practically opaque. */
#define CURVE_SHADOW_TRANSPARENCY_CUTOFF 0.001f

ccl_device_inline float3 intersection_curve_shadow_transparency(
    KernelGlobals kg, const int object, const int prim, const int type, const float u)
{
  /* Find attribute. */
  const int offset = intersection_find_attribute(kg, object, ATTR_STD_SHADOW_TRANSPARENCY);
  if (offset == ATTR_STD_NOT_FOUND) {
    /* If no shadow transparency attribute, assume opaque. */
    return zero_float3();
  }

  /* Interpolate transparency between curve keys. */
  const KernelCurve kcurve = kernel_data_fetch(curves, prim);
  const int k0 = kcurve.first_key + PRIMITIVE_UNPACK_SEGMENT(type);
  const int k1 = k0 + 1;

  const float f0_encoded = kernel_data_fetch(attributes_float, offset + k0);
  const float f1_encoded = kernel_data_fetch(attributes_float, offset + k1);

  const float3 f0 = rgbe_to_rgb(RGBE(f0_encoded));
  const float3 f1 = rgbe_to_rgb(RGBE(f1_encoded));

  return (1.0f - u) * f0 + u * f1;
}

ccl_device_inline bool intersection_skip_self(const ccl_ray_data RaySelfPrimitives &self,
                                              const int object,
                                              const int prim)
{
  return (self.prim == prim) && (self.object == object);
}

ccl_device_inline bool intersection_skip_self_shadow(const ccl_ray_data RaySelfPrimitives &self,
                                                     const int object,
                                                     const int prim)
{
  return ((self.prim == prim) && (self.object == object)) ||
         ((self.light_prim == prim) && (self.light_object == object));
}

ccl_device_inline float intersection_disc_determinant(const float2 a, const float2 b)
{
  return a.x * b.y - a.y * b.x;
}

/* The validated proxy uses triangles (0, 1, 2) and (0, 2, 3). Test the shared
 * diagonal in disc coordinates to choose one face, including on the seam. */
ccl_device_inline bool intersection_native_disc_proxy_uv(KernelGlobals kg,
                                                          const ccl_global KernelNativeDisc &disc,
                                                          const int object,
                                                          const int prim,
                                                          const float2 hit,
                                                          ccl_private float2 *uv)
{
  const int position_offset = kernel_data_fetch(objects, object).position_offset;
  const uint3 indices = kernel_data_fetch(tri_vindex, prim);
  const float3 a = kernel_data_fetch(tri_verts, position_offset + indices.x) - float3(disc.center);
  const float3 b = kernel_data_fetch(tri_verts, position_offset + indices.y) - float3(disc.center);
  const float3 c = kernel_data_fetch(tri_verts, position_offset + indices.z) - float3(disc.center);
  const float3 right = float3(disc.inverse_x);
  const float3 up = float3(disc.inverse_y);
  const float2 origin = make_float2(dot(right, a), dot(up, a));
  const float2 edge_u = make_float2(dot(right, b), dot(up, b)) - origin;
  const float2 edge_v = make_float2(dot(right, c), dot(up, c)) - origin;
  const float2 offset = hit - origin;
  const bool first_face = indices.y == 1;
  const float side = intersection_disc_determinant(first_face ? edge_v : edge_u, offset);
  const float inward = first_face ? -side : side;
  const float area = intersection_disc_determinant(edge_u, edge_v);
  const bool contains_hit = inward == 0.0f ? first_face : (inward > 0.0f) == (area > 0.0f);
  if (area == 0.0f || !contains_hit) {
    return false;
  }
  *uv = make_float2(intersection_disc_determinant(offset, edge_v),
                    intersection_disc_determinant(edge_u, offset)) /
        area;
  return true;
}

/* Identify an exact cap plane from the triangle vertices and the object record. */
ccl_device_inline bool intersection_native_cap_plane(KernelGlobals kg,
                                                     const ccl_private Intersection *isect,
                                                     ccl_private float &plane)
{
  if ((isect->type & PRIMITIVE_ALL) != PRIMITIVE_TRIANGLE) {
    return false;
  }
  int first = 0;
  int last = kernel_data.bvh.num_native_caps;
  while (first < last) {
    const int middle = first + (last - first) / 2;
    const ccl_global KernelNativeCap &cap = kernel_data_fetch(native_caps, middle);
    if (cap.object < isect->object) {
      first = middle + 1;
    }
    else if (cap.object > isect->object) {
      last = middle;
    }
    else {
      const int offset = kernel_data_fetch(objects, cap.object).position_offset;
      const uint3 triangle = kernel_data_fetch(tri_vindex, isect->prim);
      plane = kernel_data_fetch(tri_verts, offset + triangle.x).z;
      return (plane == cap.low_z || plane == cap.high_z) &&
             plane == kernel_data_fetch(tri_verts, offset + triangle.y).z &&
             plane == kernel_data_fetch(tri_verts, offset + triangle.z).z;
    }
  }
  return false;
}

/* The projected cap is a triangle in world space, but the native filled
 * region tests the near endpoint along a normalized object-space ray. */
ccl_device_inline float intersection_native_cap_tmin(KernelGlobals kg,
                                                      const ccl_private Ray *ray,
                                                      const int object,
                                                      const int prim,
                                                      const float tmin,
                                                      const float2 near_range)
{
  if (near_range.y <= 0.0f) {
    return tmin;
  }
  int first = 0;
  int last = kernel_data.bvh.num_native_caps;
  while (first < last) {
    const int middle = first + (last - first) / 2;
    const ccl_global KernelNativeCap &cap = kernel_data_fetch(native_caps, middle);
    if (cap.object < object) {
      first = middle + 1;
    }
    else if (cap.object > object) {
      last = middle;
    }
    else {
      const int offset = kernel_data_fetch(objects, object).position_offset;
      const uint3 tri = kernel_data_fetch(tri_vindex, prim);
      const float z = kernel_data_fetch(tri_verts, offset + tri.x).z;
      if ((z != cap.low_z && z != cap.high_z) ||
          z != kernel_data_fetch(tri_verts, offset + tri.y).z ||
          z != kernel_data_fetch(tri_verts, offset + tri.z).z)
      {
        return tmin;
      }

      /* Scale the direction before the dot products to protect against
       * overflow for a finite inverse. The scale cancels in the ratio. */
      const float3 direction = 0.25f * ray->D;
      const float3 local = make_float3(dot(float3(cap.inverse_x), direction),
                                       dot(float3(cap.inverse_y), direction),
                                       dot(float3(cap.inverse_z), direction));
      const float scale = reduce_max(fabs(local));
      if (!(scale > 0.0f) || !isfinite_safe(scale)) {
        return FLT_MAX;
      }
      const float normalized_length = len(local / scale);
      constexpr float local_floor = 1.0e-6f;
      const float floor_world = (0.25f * local_floor / scale) / normalized_length;
      const float mapped_near = near_range.y > local_floor ?
                                    max(floor_world,
                                        near_range.y * (M_SQRT3_F / normalized_length)) :
                                    floor_world;
      /* At sub-floor distances the custom geometry replaces, rather than
       * scales, the native near value. The range origin includes progress. */
      const float lower = near_range.y <= local_floor ? near_range.x : tmin;
      return max(lower, near_range.x + mapped_near);
    }
  }
  return tmin;
}

/* Clip optional disc proxies in world space, including inside an instanced BVH.
 * The authored disc test normalizes its local ray, so convert its local minimum
 * back to a ray parameter using the original world direction. */
ccl_device_inline float intersection_native_disc_tmin(KernelGlobals kg,
                                                     const ccl_private Ray *ray,
                                                     const uint visibility,
                                                     const int object,
                                                     const int prim,
                                                     const float tmin,
                                                     const float tmax,
                                                     ccl_private float3 *rim_hit)
{
  *rim_hit = make_float3(FLT_MAX, 0.0f, 0.0f);
  const int last = kernel_data.bvh.num_native_discs;
  const bool apply_secondary_minimum =
      ray->self.object != OBJECT_NONE &&
      !(visibility & (PATH_RAY_VISIBILITY_CAMERA |
                      SHADOW_CATCHER_VISIBILITY_SHIFT(PATH_RAY_VISIBILITY_CAMERA)));
  if (!last || (!apply_secondary_minimum &&
                (!kernel_data.bvh.have_native_disc_rims ||
                 !(kernel_data_fetch(object_flag, object) & SD_OBJECT_NATIVE_DISC_RIM))))
  {
    return tmin;
  }

  const int index = object_native_disc_index(kg, object);
  if (index < 0) {
    return tmin;
  }
  const ccl_global KernelNativeDisc &disc = kernel_data_fetch(native_discs, index);
  if (apply_secondary_minimum && ray->self.object == object) {
    return FLT_MAX;
  }

  if (!apply_secondary_minimum && disc.inner_radius_squared < 0.0f) {
    return tmin;
  }
  const float3 local = make_float3(dot(float3(disc.inverse_x), ray->D),
                                   dot(float3(disc.inverse_y), ray->D),
                                   dot(float3(disc.inverse_z), ray->D));
  float minimum = tmin;
  if (apply_secondary_minimum) {
    const float scale = reduce_max(fabs(local));
    if (scale <= 0.0f || !isfinite_safe(scale)) {
      return FLT_MAX;
    }
    const float min_local_different_object = 1.0e-6f;
    const float scaled_min = (disc.ray_min > min_local_different_object) ?
                                 max(min_local_different_object / scale,
                                     M_SQRT3_F * disc.ray_min) :
                                 min_local_different_object / scale;
    minimum = max(tmin, scaled_min / len(local / scale));
  }
  if (disc.inner_radius_squared >= 0.0f) {
    if (local.z == 0.0f || !isfinite_safe(local.z)) {
      return FLT_MAX;
    }
    const float3 origin = ray->P - float3(disc.center);
    const float plane_t = -dot(float3(disc.inverse_z), origin) / local.z;
    if (!(plane_t >= minimum && plane_t < tmax)) {
      return FLT_MAX;
    }
    const float3 hit = origin + plane_t * ray->D;
    const float x = dot(float3(disc.inverse_x), hit);
    const float y = dot(float3(disc.inverse_y), hit);
    const float radius_squared = x * x + y * y;
    if (!(radius_squared >= disc.inner_radius_squared && radius_squared <= 1.0f)) {
      return FLT_MAX;
    }
    float2 uv;
    if (!intersection_native_disc_proxy_uv(kg, disc, object, prim, make_float2(x, y), &uv)) {
      return FLT_MAX;
    }
    *rim_hit = make_float3(plane_t, uv.x, uv.y);
  }
  return minimum;
}

ccl_device_inline bool intersection_skip_self_local(const ccl_ray_data RaySelfPrimitives &self,
                                                    const int prim)
{
  return (self.prim == prim);
}

#ifdef __SHADOW_LINKING__
ccl_device_inline uint64_t
ray_get_shadow_set_membership(KernelGlobals kg, const int light_object)
{
  if (light_object != OBJECT_NONE) {
    return kernel_data_fetch(objects, light_object).shadow_set_membership;
  }

  return LIGHT_LINK_MASK_ALL;
}
#endif

ccl_device_inline bool intersection_skip_shadow_link_objects(KernelGlobals kg,
                                                             const int light_object,
                                                             const int isect_object)
{
#ifdef __SHADOW_LINKING__
  if (!(kernel_data.kernel_features & KERNEL_FEATURE_SHADOW_LINKING)) {
    return false;
  }

  const uint64_t set_membership = ray_get_shadow_set_membership(kg, light_object);
  if (set_membership == LIGHT_LINK_MASK_ALL) {
    return false;
  }

  const uint blocker_set = kernel_data_fetch(objects, isect_object).blocker_shadow_set;
  return ((uint64_t(1) << uint64_t(blocker_set)) & set_membership) == 0;
#else
  return false;
#endif
}

ccl_device_inline bool intersection_skip_shadow_link(KernelGlobals kg,
                                                     const ccl_ray_data RaySelfPrimitives &self,
                                                     const int isect_object)
{
  return intersection_skip_shadow_link_objects(kg, self.light_object, isect_object);
}

/* Check whether an intersection denoted by its object and primitive is to be skipped due to it
 * being already recoded.
 * The situation when primitive is already recoded happens when BVH spatial splits are used. */
ccl_device_forceinline bool intersection_skip_shadow_already_recoded(IntegratorShadowState state,
                                                                     const int object,
                                                                     const int prim,
                                                                     const uint num_hits)
{
  const uint num_recorded_hits = min(num_hits, INTEGRATOR_SHADOW_ISECT_SIZE);
  for (uint i = 0; i < num_recorded_hits; ++i) {
    const int isect_object = INTEGRATOR_STATE_ARRAY(state, shadow_isect, i, object);
    const int isect_prim = INTEGRATOR_STATE_ARRAY(state, shadow_isect, i, prim);
    if (object == isect_object && prim == isect_prim) {
      return true;
    }
  }
  return false;
}

CCL_NAMESPACE_END
