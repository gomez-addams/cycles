/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "kernel/svm/node_types.h"
#include "kernel/svm/util.h"

CCL_NAMESPACE_BEGIN

/* Forward paths use an inherited glossy set or the last scattering object. */

ccl_device_inline float svm_light_path_receiver_set(KernelGlobals kg, ConstIntegratorState state)
{
#ifdef __LIGHT_LINKING__
  if (kernel_data.kernel_features & KERNEL_FEATURE_LIGHT_LINKING) {
    const int inherited_set = INTEGRATOR_STATE(state, path, glossy_path_light_set);
    if (inherited_set >= 0) {
      return float(inherited_set);
    }
    const int object = INTEGRATOR_STATE(state, path, mis_ray_object);
    if (object != OBJECT_NONE) {
      return float(kernel_data_fetch(objects, object).receiver_light_set);
    }
  }
#endif
  return 0.0f;
}

ccl_device_inline float svm_light_path_receiver_set(KernelGlobals /*kg*/,
                                                   ConstIntegratorShadowState /*state*/)
{
  return 0.0f;
}


ccl_device_inline float3 native_texture_cone_state(ConstIntegratorBakeState /*state*/)
{
  return make_float3(0.0f, -1.0f, 0.0f);
}

ccl_device_inline float3 native_texture_cone_state(ConstIntegratorState state)
{
  return INTEGRATOR_STATE(state, path, native_texture_cone);
}

ccl_device_inline float3 native_texture_cone_state(ConstIntegratorShadowState state)
{
  return INTEGRATOR_STATE(state, shadow_path, native_texture_cone);
}

ccl_device_inline float native_light_receiver_spot(KernelGlobals /*kg*/, ConstIntegratorState /*state*/)
{
  return -1.0f;
}

ccl_device_inline float native_light_receiver_spot(KernelGlobals /*kg*/, ConstIntegratorBakeState /*state*/)
{
  return -1.0f;
}

ccl_device_inline float native_light_receiver_spot(KernelGlobals kg, ConstIntegratorShadowState state)
{
  return (kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_LIGHT_RECEIVER) ?
             INTEGRATOR_STATE(state, shadow_path, native_light_receiver_world_spot) :
             -1.0f;
}

ccl_device_inline float3 native_light_receiver_vector(ConstIntegratorState /*state*/, const bool /*position*/)
{
  return zero_float3();
}

ccl_device_inline float3 native_light_receiver_vector(ConstIntegratorBakeState /*state*/, const bool /*position*/)
{
  return zero_float3();
}

ccl_device_inline float3 native_light_receiver_vector(ConstIntegratorShadowState state,
                                                     const bool position)
{
  return position ? float3(INTEGRATOR_STATE(state, shadow_path, native_light_receiver_position)) :
                    float3(INTEGRATOR_STATE(state, shadow_path, native_light_receiver_normal));
}

ccl_device_inline float native_medium_socket(KernelGlobals kg,
                                                    ConstIntegratorState state,
                                                    const NodeLightPath socket)
{
  const int depth = INTEGRATOR_STATE(state, path, native_medium_depth);
  if (socket == NODE_LP_native_medium_depth) {
    return float(depth);
  }
  const int entry = depth - (socket == NODE_LP_native_medium_previous ? 2 : 1);
  return entry < 0 ? 1.0f : INTEGRATOR_STATE_ARRAY(state, native_media, entry, ior) /
                               kernel_data.integrator.native_dielectric_ior.x;
}

ccl_device_inline float native_medium_socket(KernelGlobals kg,
                                                    ConstIntegratorShadowState state,
                                                    const NodeLightPath socket)
{
  if ((kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_FOG_SHADOW_BUFFER) &&
      INTEGRATOR_STATE(state, shadow_path, native_fog_sample_status) == NATIVE_FOG_SAMPLE_BUFFER_PROBE)
  {
    /* Buffer probes evaluate the material in vacuum, independent of the source ray. */
    return socket == NODE_LP_native_medium_depth ? 0.0f :
                                                     1.0f / kernel_data.integrator.native_dielectric_ior.x;
  }
  const float3 indices = INTEGRATOR_STATE(state, shadow_path, native_shadow_media);
  return socket == NODE_LP_native_medium_depth ? indices.z :
         socket == NODE_LP_native_medium_previous ? indices.y : indices.x;
}

ccl_device_inline float native_medium_socket(KernelGlobals /*kg*/,
                                                    ConstIntegratorBakeState /*state*/,
                                                    const NodeLightPath socket)
{
  return socket == NODE_LP_native_medium_depth ? 0.0f : 1.0f;
}

template<uint64_t node_feature_mask, typename ConstIntegratorGenericState>
ccl_device_noinline void svm_node_light_path(KernelGlobals kg,
                                             ConstIntegratorGenericState state,
                                             const ccl_private ShaderData *sd,
                                             ccl_private float *ccl_restrict stack,
                                             const ccl_global SVMNodeLightPath &ccl_restrict node,
                                             const PathRayVisibility path_visibility,
                                             const uint32_t path_flag)
{
  float info = 0.0f;

  switch (node.path_type) {
    case NODE_LP_camera:
      info = (path_visibility & PATH_RAY_VISIBILITY_CAMERA) ? 1.0f : 0.0f;
      break;
    case NODE_LP_shadow:
      info = (path_visibility & PATH_RAY_VISIBILITY_SHADOW) ? 1.0f : 0.0f;
      break;
    case NODE_LP_diffuse:
      info = (path_visibility & PATH_RAY_VISIBILITY_DIFFUSE) ? 1.0f : 0.0f;
      break;
    case NODE_LP_glossy:
      info = (path_visibility & PATH_RAY_VISIBILITY_GLOSSY) ? 1.0f : 0.0f;
      break;
    case NODE_LP_singular:
      info = (path_flag & PATH_RAY_SINGULAR) ? 1.0f : 0.0f;
      break;
    case NODE_LP_reflection:
      info = (path_flag & PATH_RAY_REFLECT) ? 1.0f : 0.0f;
      break;
    case NODE_LP_transmission:
      info = (path_visibility & PATH_RAY_VISIBILITY_TRANSMIT) ? 1.0f : 0.0f;
      break;
    case NODE_LP_volume_scatter:
      info = (path_visibility & PATH_RAY_VISIBILITY_VOLUME_SCATTER) ? 1.0f : 0.0f;
      break;
    case NODE_LP_backfacing:
      info = (sd->runtime_flag & SR_BACKFACING) ? 1.0f : 0.0f;
      break;
    case NODE_LP_native_medium_depth:
    case NODE_LP_native_medium_current:
    case NODE_LP_native_medium_previous:
      info = (kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_DYNAMIC_MEDIA) ?
                 native_medium_socket(kg, state, node.path_type) :
                 (node.path_type == NODE_LP_native_medium_depth ? 0.0f : 1.0f);
      break;
    case NODE_LP_ray_length:
      info = sd->ray_length;
      break;
    case NODE_LP_native_light_receiver_position:
    case NODE_LP_native_light_receiver_normal:
    case NODE_LP_native_light_receiver_world_spot: {
      const float spot = ((path_flag & PATH_RAY_EMISSION) && sd->type == PRIMITIVE_LAMP) ?
                             native_light_receiver_spot(kg, state) :
                             -1.0f;
      if (node.path_type == NODE_LP_native_light_receiver_world_spot) {
        info = spot;
        break;
      }
      const float3 vector = (spot >= 0.0f) ?
                                native_light_receiver_vector(
                                    state, node.path_type == NODE_LP_native_light_receiver_position) :
                                zero_float3();
      stack_store_float3(stack, node.out_offset, vector);
      return;
    }
    case NODE_LP_native_texture_footprint: {
      if (kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_TEXTURE_CONE) {
        const float3 cone = native_texture_cone_state(state);
        if (cone.y >= 0.0f) {
          /* Projected height uses the interpolated hit normal before perturbation. */
          const bool mesh_receiver =
              (sd->type & PRIMITIVE_TRIANGLE) &&
              ((kernel_data.kernel_features & (KERNEL_FEATURE_NATIVE_PROJECTED_MIRRORS |
                                               KERNEL_FEATURE_NATIVE_PROJECTED_DIELECTRICS |
                                               KERNEL_FEATURE_NATIVE_CAUSTICS_SHADOWS)) ||
               ((kernel_data.kernel_features & KERNEL_FEATURE_NATIVE_LIGHT_RECEIVER) &&
                kernel_data.integrator.native_receiver_diffuse_tangent >= 0.0f));
          const float incidence = saturatef(fabsf(dot(sd->wi, mesh_receiver ? sd->N : sd->Ng)));
          const float reduction = incidence * (2.0f - incidence);
          const float distance = max(0.0f, sd->ray_length - cone.z);
          if (sd->type == PRIMITIVE_NATIVE_PLANE) {
            const KernelNativePlane plane = kernel_data_fetch(native_planes, sd->prim);
            const float scale = min(1.0e6f, min(plane.u_scale, plane.v_scale));
            const float spot = scale * (cone.x + 2.0f * cone.y * distance) / reduction;
            /* The native plane also maps infinity and NaN to its maximum footprint. */
            info = (spot < 1.0e6f) ? spot : 1.0e6f;
          }
          else {
            info = (reduction <= 1.0e-10f) ? 1.0e6f : (cone.x + cone.y * distance) / reduction;
          }
        }
      }
      break;
    }
    case NODE_LP_ray_depth: {
      /* Read bounce from different locations depending on if this is a shadow
       * path. It's a bit dubious to have integrate state details leak into
       * this function but hard to avoid currently. */
      IF_KERNEL_NODES_FEATURE (LIGHT_PATH) {
        info = (float)integrator_state_bounce(state, path_flag);
      }

      /* For background, light emission and shadow evaluation from a
       * surface or volume we are effectively one bounce further. */
      if ((path_visibility & PATH_RAY_VISIBILITY_SHADOW) || (path_flag & PATH_RAY_EMISSION)) {
        info += 1.0f;
      }
      break;
    }
    case NODE_LP_ray_transparent: {
      IF_KERNEL_NODES_FEATURE (LIGHT_PATH) {
        info = (float)integrator_state_transparent_bounce(state, path_flag);
      }
      break;
    }
    case NODE_LP_ray_diffuse:
      IF_KERNEL_NODES_FEATURE (LIGHT_PATH) {
        info = (float)integrator_state_diffuse_bounce(state, path_flag);
      }
      break;
    case NODE_LP_ray_glossy:
      IF_KERNEL_NODES_FEATURE (LIGHT_PATH) {
        info = (float)integrator_state_glossy_bounce(state, path_flag);
      }
      break;
    case NODE_LP_ray_transmission:
      IF_KERNEL_NODES_FEATURE (LIGHT_PATH) {
        info = (float)integrator_state_transmission_bounce(state, path_flag);
      }
      break;
    case NODE_LP_receiver_light_set: {
      IF_KERNEL_NODES_FEATURE (LIGHT_PATH) {
        info = svm_light_path_receiver_set(kg, state);
      }
      break;
    }
    case NODE_LP_ray_portal:
      IF_KERNEL_NODES_FEATURE (LIGHT_PATH) {
        info = (float)integrator_state_portal_bounce(kg, state, path_flag);
      }
      break;
  }

  stack_store_float(stack, node.out_offset, info);
}

/* Light Falloff Node */

ccl_device_noinline void svm_node_light_falloff(ccl_private ShaderData *sd,
                                                ccl_private float *ccl_restrict stack,
                                                const ccl_global SVMNodeLightFalloff &ccl_restrict
                                                    node)
{
  float strength = stack_load(stack, node.strength);
  if (sd->ray_length == FLT_MAX) {
    /* Distant lights (which have a ray_length of FLT_MAX) overflow when using most outputs of
     * the light falloff node. So just ignore the node in that case. */
    stack_store_float(stack, node.out_offset, strength);
    return;
  }

  switch (node.falloff_type) {
    case NODE_LIGHT_FALLOFF_QUADRATIC:
      break;
    case NODE_LIGHT_FALLOFF_LINEAR:
      strength *= sd->ray_length;
      break;
    case NODE_LIGHT_FALLOFF_CONSTANT:
      strength *= sd->ray_length * sd->ray_length;
      break;
  }

  const float smooth = stack_load(stack, node.smooth);

  if (smooth > 0.0f) {
    const float squared = sd->ray_length * sd->ray_length;
    strength *= squared / (smooth + squared);
  }

  stack_store_float(stack, node.out_offset, strength);
}

CCL_NAMESPACE_END
