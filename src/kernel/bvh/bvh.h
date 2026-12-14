/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "kernel/bvh/intersect_filter.h"
#include "kernel/bvh/nodes.h"
#include "kernel/bvh/types.h"
#include "kernel/bvh/util.h"

#include "kernel/geom/curve_intersect.h"
#include "kernel/geom/gsplat_intersect.h"
#include "kernel/geom/motion_triangle_intersect.h"
#include "kernel/geom/object.h"
#include "kernel/geom/point_intersect.h"
#include "kernel/geom/triangle_intersect.h"

/* Device specific acceleration structures for ray tracing. */

#if defined(__EMBREE__)
#  include "kernel/device/cpu/bvh.h"
#  define __BVH2__
#elif defined(__KERNEL_METALRT__)
#  include "kernel/device/metal/bvh.h"
#elif defined(__KERNEL_OPTIX__)
#  include "kernel/device/optix/bvh.h"
#elif defined(__KERNEL_HIPRT__)
#  include "kernel/device/hiprt/bvh.h"
#else
#  define __BVH2__
#endif

#if defined(__KERNEL_ONEAPI__) && defined(WITH_EMBREE_GPU)
/* bool is apparently not tested for specialization constants:
 * https://github.com/intel/llvm/blob/39d1c65272a786b2b13a6f094facfddf9408406d/sycl/test/basic_tests/SYCL-2020-spec-constants.cpp#L25-L27
 * Instead of adding one more bool specialization constant, we reuse existing embree_features one
 * and use RTC_FEATURE_FLAG_NONE as value to test for avoiding to call Embree on GPU.
 */
/* We set it to RTC_FEATURE_FLAG_NONE by default so AoT binaries contain MNE and ray-trace kernels
 * pre-compiled without Embree.
 * Changing this default value would require updating the logic in oneapi_load_kernels(). */
static constexpr sycl::specialization_id<RTCFeatureFlags> oneapi_embree_features{
    RTC_FEATURE_FLAG_NONE};
#  define IF_USING_EMBREE \
    if (kernel_handler.get_specialization_constant<oneapi_embree_features>() != \
        RTC_FEATURE_FLAG_NONE)
#  define IF_NOT_USING_EMBREE \
    if (kernel_handler.get_specialization_constant<oneapi_embree_features>() == \
        RTC_FEATURE_FLAG_NONE)
#else
#  define IF_USING_EMBREE
#  define IF_NOT_USING_EMBREE
#endif

CCL_NAMESPACE_BEGIN

#if defined(__BVH2__) || defined(__KERNEL_METALRT__)
ccl_device_inline bool native_plane_intersect(KernelGlobals kg,
                                              const ccl_private Ray *ray,
                                              const uint visibility,
                                              const int prim,
                                              const float limit,
                                              ccl_private Intersection *isect)
{
  const KernelNativePlane plane = kernel_data_fetch(native_planes, prim);
  const uint object_visibility = kernel_data_fetch(objects, plane.object).visibility;
  if (!(object_visibility & visibility) ||
      PATH_RAY_VISIBILITY_HISTORY_EXCLUDES(visibility, object_visibility) ||
      (ray->self.object == plane.object && ray->self.prim == prim) ||
      (ray->self.light_object == plane.object && ray->self.light_prim == prim) ||
      intersection_skip_shadow_link_objects(kg, ray->self.light_object, plane.object) ||
      ray->D.y == 0.0f)
  {
    return false;
  }

  const float t = (plane.altitude - ray->P.y) / ray->D.y;
  if (!(t >= ray->tmin && t < limit && t < 1.0e8f)) {
    return false;
  }
  isect->t = t;
  isect->u = (ray->P.x + t * ray->D.x) * plane.u_scale;
  isect->v = -(ray->P.z + t * ray->D.z) * plane.v_scale;
  isect->prim = prim;
  isect->object = plane.object;
  isect->type = PRIMITIVE_NATIVE_PLANE;
  return true;
}

ccl_device_inline bool scene_intersect_native_planes(KernelGlobals kg,
                                                    const ccl_private Ray *ray,
                                                    const uint visibility,
                                                    const float limit,
                                                    ccl_private Intersection *isect)
{
  bool hit = false;
  float nearest = limit;
  for (int i = 0; i < kernel_data.bvh.num_native_planes; i++) {
    if (native_plane_intersect(kg, ray, visibility, i, nearest, isect)) {
      nearest = isect->t;
      hit = true;
    }
  }
  return hit;
}
#endif

/* --------------------------------------------------------------------
 * Transparent shadow BVH traversal, recording multiple intersections.
 */

#ifdef __TRANSPARENT_SHADOWS__

ccl_device_inline void scene_intersect_shadow_all_native_planes(
    KernelGlobals kg,
    const ccl_private Ray *ray,
    const uint visibility,
    ccl_private BVHShadowAllPayload &payload)
{
#  if defined(__BVH2__) || defined(__KERNEL_METALRT__)
  if (is_zero(payload.throughput)) {
    return;
  }
  for (int i = 0; i < kernel_data.bvh.num_native_planes; i++) {
    Intersection isect;
    if (!native_plane_intersect(kg, ray, visibility, i, ray->tmax, &isect)) {
      continue;
    }
    const int shader_flags = intersection_get_shader_flags(kg, isect.prim, isect.type);
    payload.num_transparent_hits += bvh_shadow_all_hit_cost(kg, shader_flags);
    if (!(shader_flags & SD_HAS_TRANSPARENT_SHADOW) ||
        payload.num_transparent_hits > payload.max_transparent_hits)
    {
      payload.throughput = zero_float3();
      return;
    }
    const BVHShadowHitRecord record = bvh_shadow_all_record_hit(
        payload.state,
        isect,
        {payload.num_recorded_hits, payload.record_isect_index, payload.max_record_isect_t});
    payload.num_recorded_hits = record.num_hits;
    payload.record_isect_index = record.next_index;
    payload.max_record_isect_t = record.max_t;
  }
#  endif
}

#  if defined(__BVH2__)
#    define BVH_FUNCTION_NAME bvh_intersect_shadow_all
#    define BVH_FUNCTION_FEATURES BVH_POINTCLOUD
#    include "kernel/bvh/shadow_all.h"

#    if defined(__HAIR__)
#      define BVH_FUNCTION_NAME bvh_intersect_shadow_all_hair
#      define BVH_FUNCTION_FEATURES BVH_HAIR | BVH_POINTCLOUD
#      include "kernel/bvh/shadow_all.h"
#    endif

#    if defined(__OBJECT_MOTION__)
#      define BVH_FUNCTION_NAME bvh_intersect_shadow_all_motion
#      define BVH_FUNCTION_FEATURES BVH_MOTION | BVH_POINTCLOUD
#      include "kernel/bvh/shadow_all.h"
#    endif

#    if defined(__HAIR__) && defined(__OBJECT_MOTION__)
#      define BVH_FUNCTION_NAME bvh_intersect_shadow_all_hair_motion
#      define BVH_FUNCTION_FEATURES BVH_HAIR | BVH_MOTION | BVH_POINTCLOUD
#      include "kernel/bvh/shadow_all.h"
#    endif

ccl_device_inline void scene_intersect_shadow_all_bvh2(
    KernelGlobals kg,
    const ccl_private Ray *ccl_restrict ray,
    ccl_private BVHShadowAllPayload &ccl_restrict payload)
{
#    ifdef __OBJECT_MOTION__
  if (kernel_data.bvh.have_motion) {
#      ifdef __HAIR__
    if (kernel_data.bvh.have_curves) {
      bvh_intersect_shadow_all_hair_motion(kg, ray, payload);
      return;
    }
#      endif /* __HAIR__ */
    bvh_intersect_shadow_all_motion(kg, ray, payload);
    return;
  }
#    endif /* __OBJECT_MOTION__ */

#    ifdef __HAIR__
  if (kernel_data.bvh.have_curves) {
    bvh_intersect_shadow_all_hair(kg, ray, payload);
    return;
  }
#    endif /* __HAIR__ */
  bvh_intersect_shadow_all(kg, ray, payload);
}
#  endif /* __BVH2__ */

ccl_device_intersect void scene_intersect_shadow_all(KernelGlobals kg,
                                                     IntegratorShadowState state,
                                                     const ccl_private Ray *ray,
                                                     const uint visibility,
                                                     const uint max_transparent_hits,
                                                     ccl_private uint *num_recorded_hits,
                                                     ccl_private float3 *throughput)
{
#  if !defined(__KERNEL_OPTIX__)
  /* OptiX does not perform well with conditional trace calls, so it handles the validity of the
   * ray in the scene_intersect_shadow_all_optix(). */
  if (!intersection_ray_valid(ray)) {
    *num_recorded_hits = 0;
    *throughput = one_float3();
    return;
  }
#  endif

  BVHShadowAllPayload payload;

  /* A bit of a tricky initialization:
   * - Some backends require extra ray information for custom motion blur intersection.
   * - Some backends utilize registers to pass commonly accessed data to the trace calls. */
#  if !defined(__KERNEL_OPTIX__)
  BVH_PAYLOAD_BASE(payload).ray_self = ray->self;
  BVH_PAYLOAD_BASE(payload).ray_visibility = visibility;
#    if defined(__KERNEL_HIPRT__)
  BVH_PAYLOAD_BASE(payload).ray_time = ray->time;
#    endif
#  endif

  payload.state = state;
  payload.max_transparent_hits = max_transparent_hits;
  payload.max_record_isect_t = ray->tmax;

#  ifdef __EMBREE__
  IF_USING_EMBREE
  {
    if (kernel_data.device_bvh) {
      kernel_embree_intersect_shadow_all(kg, ray, payload);
      scene_intersect_shadow_all_native_planes(kg, ray, visibility, payload);
      *num_recorded_hits = payload.num_recorded_hits;
      *throughput = payload.throughput;
      return;
    }
  }
#  endif

  IF_NOT_USING_EMBREE
  {
#  if defined(__BVH2__)
    scene_intersect_shadow_all_bvh2(kg, ray, payload);
#  elif defined(__KERNEL_HIPRT__)
    scene_intersect_shadow_all_hiprt(kg, ray, payload);
#  elif defined(__KERNEL_METALRT__)
    scene_intersect_shadow_all_metalrt(ray, payload);
#  elif defined(__KERNEL_OPTIX__)
    scene_intersect_shadow_all_optix(ray, visibility, payload);
#  endif

    scene_intersect_shadow_all_native_planes(kg, ray, visibility, payload);
    *num_recorded_hits = payload.num_recorded_hits;
    *throughput = payload.throughput;

    return;
  }

  kernel_assert(false);
}
#endif /* __TRANSPARENT_SHADOWS__ */

// ------------------------------------------------------------------------------------------------

#ifdef __BVH2__

/* BVH2
 *
 * Bounding volume hierarchy for ray tracing, when no native acceleration
 * structure is available for the device.
 *
 * We compile different variations of the same BVH traversal function for
 * faster rendering when some types of primitives are not needed, using #includes
 * to work around the lack of C++ templates in OpenCL.
 *
 * Originally based on "Understanding the Efficiency of Ray Traversal on GPUs",
 * the code has been extended and modified to support more primitives and work
 * with CPU and various GPU kernel languages. */

/* Regular BVH traversal */

#  define BVH_FUNCTION_NAME bvh_intersect
#  define BVH_FUNCTION_FEATURES BVH_POINTCLOUD
#  include "kernel/bvh/traversal.h"

#  if defined(__HAIR__)
#    define BVH_FUNCTION_NAME bvh_intersect_hair
#    define BVH_FUNCTION_FEATURES BVH_HAIR | BVH_POINTCLOUD
#    include "kernel/bvh/traversal.h"
#  endif

#  if defined(__OBJECT_MOTION__)
#    define BVH_FUNCTION_NAME bvh_intersect_motion
#    define BVH_FUNCTION_FEATURES BVH_MOTION | BVH_POINTCLOUD
#    include "kernel/bvh/traversal.h"
#  endif

#  if defined(__HAIR__) && defined(__OBJECT_MOTION__)
#    define BVH_FUNCTION_NAME bvh_intersect_hair_motion
#    define BVH_FUNCTION_FEATURES BVH_HAIR | BVH_MOTION | BVH_POINTCLOUD
#    include "kernel/bvh/traversal.h"
#  endif

/* Loss of an explicitly tied cap triggers a second primary BVH query.
 * Keep the regular traversal free of the extra exclusion test. */
#  if !defined(__KERNEL_GPU__) || defined(__NATIVE_METAL_ROBUST_BVH__)
#    define BVH_EXCLUDE_OBJECT
#    define BVH_FUNCTION_NAME bvh_intersect_native_cap_owner
#    if defined(__HAIR__)
#      define BVH_FUNCTION_FEATURES BVH_HAIR | BVH_POINTCLOUD
#    else
#      define BVH_FUNCTION_FEATURES BVH_POINTCLOUD
#    endif
#    include "kernel/bvh/traversal.h"
#    undef BVH_EXCLUDE_OBJECT
#  endif

ccl_device_intersect bool scene_intersect_finite(KernelGlobals kg,
                                                 const ccl_private Ray *ray,
                                                 const uint visibility,
                                                 ccl_private Intersection *isect,
                                                 const float2 cap_near = zero_float2())
{
  if (!intersection_ray_valid(ray)) {
    return false;
  }

#  ifdef __EMBREE__
  IF_USING_EMBREE
  {
    if (kernel_data.device_bvh) {
      return kernel_embree_intersect(kg, ray, visibility, isect);
    }
  }
#  endif

  IF_NOT_USING_EMBREE
  {
#  ifdef __OBJECT_MOTION__
    if (kernel_data.bvh.have_motion) {
#    ifdef __HAIR__
      if (kernel_data.bvh.have_curves) {
        return bvh_intersect_hair_motion(kg, ray, isect, visibility, cap_near);
      }
#    endif /* __HAIR__ */

      return bvh_intersect_motion(kg, ray, isect, visibility, cap_near);
    }
#  endif /* __OBJECT_MOTION__ */

#  ifdef __HAIR__
    if (kernel_data.bvh.have_curves) {
      return bvh_intersect_hair(kg, ray, isect, visibility, cap_near);
    }
#  endif /* __HAIR__ */

    return bvh_intersect(kg, ray, isect, visibility, cap_near);
  }

  kernel_assert(false);
  return false;
}

ccl_device_intersect bool scene_intersect_shadow_finite(KernelGlobals kg,
                                                        const ccl_private Ray *ray,
                                                        const uint visibility)
{
  Intersection isect;
  return scene_intersect_finite(kg, ray, visibility, &isect);
}

/* Single object BVH traversal, for SSS/AO/bevel. */

#  ifdef __BVH_LOCAL__

#    define BVH_FUNCTION_NAME bvh_intersect_local
#    define BVH_FUNCTION_FEATURES BVH_HAIR
#    include "kernel/bvh/local.h"

#    if defined(__OBJECT_MOTION__)
#      define BVH_FUNCTION_NAME bvh_intersect_local_motion
#      define BVH_FUNCTION_FEATURES BVH_MOTION | BVH_HAIR
#      include "kernel/bvh/local.h"
#    endif

template<bool single_hit = false>
ccl_device_intersect bool scene_intersect_local(KernelGlobals kg,
                                                const ccl_private Ray *ray,
                                                ccl_private LocalIntersection *local_isect,
                                                const int local_object,
                                                ccl_private uint *lcg_state,
                                                const int max_hits)
{
  if (!intersection_ray_valid(ray)) {
    if (local_isect) {
      local_isect->num_hits = 0;
    }
    return false;
  }

#    ifdef __EMBREE__
  IF_USING_EMBREE
  {
    if (kernel_data.device_bvh) {
      return kernel_embree_intersect_local(
          kg, ray, local_isect, local_object, lcg_state, max_hits);
    }
  }
#    endif

  IF_NOT_USING_EMBREE
  {
#    ifdef __OBJECT_MOTION__
    if (kernel_data.bvh.have_motion) {
      return bvh_intersect_local_motion(kg, ray, local_isect, local_object, lcg_state, max_hits);
    }
#    endif /* __OBJECT_MOTION__ */
    return bvh_intersect_local(kg, ray, local_isect, local_object, lcg_state, max_hits);
  }

  kernel_assert(false);
  return false;
}
#  endif

/* Volume BVH traversal, for initializing or updating the volume stack. */

#  if defined(__VOLUME__) && !defined(__VOLUME_RECORD_ALL__)

#    define BVH_FUNCTION_NAME bvh_intersect_volume
#    define BVH_FUNCTION_FEATURES BVH_HAIR
#    include "kernel/bvh/volume.h"

#    if defined(__OBJECT_MOTION__)
#      define BVH_FUNCTION_NAME bvh_intersect_volume_motion
#      define BVH_FUNCTION_FEATURES BVH_MOTION | BVH_HAIR
#      include "kernel/bvh/volume.h"
#    endif

ccl_device_intersect bool scene_intersect_volume(KernelGlobals kg,
                                                 const ccl_private Ray *ray,
                                                 ccl_private Intersection *isect,
                                                 const uint visibility)
{
  if (!intersection_ray_valid(ray)) {
    return false;
  }

#    ifdef __EMBREE__
  IF_USING_EMBREE
  {
    if (kernel_data.device_bvh) {
      return kernel_embree_intersect_volume(kg, ray, isect, visibility);
    }
  }
#    endif

  IF_NOT_USING_EMBREE
  {
#    ifdef __OBJECT_MOTION__
    if (kernel_data.bvh.have_motion) {
      return bvh_intersect_volume_motion(kg, ray, isect, visibility);
    }
#    endif /* __OBJECT_MOTION__ */

    return bvh_intersect_volume(kg, ray, isect, visibility);
  }

  kernel_assert(false);
  return false;
}
#  endif /* defined(__VOLUME__) && !defined(__VOLUME_RECORD_ALL__) */

/* Volume BVH traversal, for initializing or updating the volume stack.
 * Variation that records multiple intersections at once. */

#  if defined(__VOLUME__) && defined(__VOLUME_RECORD_ALL__)

#    define BVH_FUNCTION_NAME bvh_intersect_volume_all
#    define BVH_FUNCTION_FEATURES BVH_HAIR
#    include "kernel/bvh/volume_all.h"

#    if defined(__OBJECT_MOTION__)
#      define BVH_FUNCTION_NAME bvh_intersect_volume_all_motion
#      define BVH_FUNCTION_FEATURES BVH_MOTION | BVH_HAIR
#      include "kernel/bvh/volume_all.h"
#    endif

ccl_device_intersect uint scene_intersect_volume(KernelGlobals kg,
                                                 const ccl_private Ray *ray,
                                                 ccl_private Intersection *isect,
                                                 const uint max_hits,
                                                 const uint visibility)
{
  if (!intersection_ray_valid(ray)) {
    return false;
  }

#    ifdef __EMBREE__
  IF_USING_EMBREE
  {
    if (kernel_data.device_bvh) {
      return kernel_embree_intersect_volume(kg, ray, isect, max_hits, visibility);
    }
  }
#    endif

  IF_NOT_USING_EMBREE
  {
#    ifdef __OBJECT_MOTION__
    if (kernel_data.bvh.have_motion) {
      return bvh_intersect_volume_all_motion(kg, ray, isect, max_hits, visibility);
    }
#    endif /* __OBJECT_MOTION__ */

    return bvh_intersect_volume_all(kg, ray, isect, max_hits, visibility);
  }

  kernel_assert(false);
  return false;
}

#  endif /* defined(__VOLUME__) && defined(__VOLUME_RECORD_ALL__) */

#  undef BVH_FEATURE
#  undef BVH_NAME_JOIN
#  undef BVH_NAME_EVAL
#  undef BVH_FUNCTION_FULL_NAME

#endif /* __BVH2__ */

#if defined(__BVH2__) || defined(__KERNEL_METALRT__)
ccl_device_intersect bool scene_intersect(KernelGlobals kg,
                                          const ccl_private Ray *ray,
                                          const uint visibility,
                                          ccl_private Intersection *isect,
                                          const float2 cap_near = zero_float2())
{
#  ifdef __BVH2__
  const bool finite_hit = scene_intersect_finite(kg, ray, visibility, isect, cap_near);
#  else
  const bool finite_hit = scene_intersect_finite(kg, ray, visibility, isect);
#  endif
  if (kernel_data.bvh.num_native_planes && intersection_ray_valid(ray)) {
    const float limit = finite_hit ? isect->t : ray->tmax;
    return scene_intersect_native_planes(kg, ray, visibility, limit, isect) || finite_hit;
  }
  return finite_hit;
}

ccl_device_intersect bool scene_intersect_shadow(KernelGlobals kg,
                                                 const ccl_private Ray *ray,
                                                 const uint visibility)
{
  if (kernel_data.bvh.num_native_planes && intersection_ray_valid(ray)) {
    Intersection isect;
    if (scene_intersect_native_planes(kg, ray, visibility, ray->tmax, &isect)) {
      return true;
    }
  }
  return scene_intersect_shadow_finite(kg, ray, visibility);
}
#endif

ccl_device_forceinline bool scene_intersect_with_cap_minimum(
    KernelGlobals kg,
    const ccl_private Ray *ray,
    const uint visibility,
    ccl_private Intersection *isect,
    const float2 cap_near)
{
#ifdef __BVH2__
  return scene_intersect(kg, ray, visibility, isect, cap_near);
#else
  /* The standalone rejects native caps on other traversal backends. */
  return scene_intersect(kg, ray, visibility, isect);
#endif
}

ccl_device_inline void scene_resolve_native_primary_cap_owner(
    KernelGlobals kg,
    const ccl_private Ray *ray,
    const uint visibility,
    ccl_private Intersection *isect,
    const int owner_index)
{
#if defined(__BVH2__) && (!defined(__KERNEL_GPU__) || defined(__NATIVE_METAL_ROBUST_BVH__))
  const int4 owner = kernel_data_fetch(native_cap_owners, owner_index);
  float plane;
  if (isect->object != owner.z || !intersection_native_cap_plane(kg, isect, plane)) {
    return;
  }

  Intersection candidate;
  if (BVH_bvh_intersect_native_cap_owner(
          kg, ray, &candidate, visibility, zero_float2(), owner.z))
  {
    /* Complete nearest-hit traversal sees competing surfaces and the original
     * visibility and clip limits. Only replace a hit at the same depth plane. */
    float candidate_plane;
    if (candidate.object == owner.y &&
        intersection_native_cap_plane(kg, &candidate, candidate_plane) &&
        candidate_plane == plane &&
        (!kernel_data.bvh.num_native_planes ||
         !scene_intersect_native_planes(kg, ray, visibility, candidate.t, &candidate)))
    {
      *isect = candidate;
    }
  }
#endif
}

CCL_NAMESPACE_END
