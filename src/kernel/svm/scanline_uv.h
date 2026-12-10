/* SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "kernel/svm/node_types.h"
#include "kernel/svm/util.h"

CCL_NAMESPACE_BEGIN

struct ScanlineUVCrossing {
  float3 value = make_float3(0.0f); /* X, U, V at the hit's Y. */
  float3 slope = make_float3(0.0f);
  bool found = false;
  bool valid_height = false;
};

ccl_device_inline void scanline_uv_record(const ScanlineUVCrossing crossing,
                                           const bool is_nearer,
                                           ccl_private ScanlineUVCrossing &nearest,
                                           ccl_private ScanlineUVCrossing &backup)
{
  if (!nearest.found || is_nearer) {
    backup = nearest;
    nearest = crossing;
  }
  else {
    backup = crossing;
  }
}

template<typename Float3Type>
ccl_device int svm_node_scanline_uv(KernelGlobals kg,
                                    ccl_private float *stack,
                                    const ccl_global SVMNodeScanlineUV &node,
                                    const int offset)
{
  const int end = offset + 4 * node.table_size;
  if (!stack_valid(node.out_offset)) {
    return end;
  }

  const Float3Type position = stack_load<Float3Type>(stack, node.position);
  float3 hit;
  if constexpr (is_dual_v<Float3Type>) {
    hit = position.val;
  }
  else {
    hit = position;
  }
  ScanlineUVCrossing left, right, backup_left, backup_right;
  if (node.table_size >= 3) {
    float4 current = svm_node_get_data_float4(kg, offset);
    for (int i = offset; i < end; i += 4) {
      const float4 next = svm_node_get_data_float4(kg, i + 4 == end ? offset : i + 4);
      const float4 low = current.y < next.y ? current : next;
      const float4 high = current.y < next.y ? next : current;
      current = next;
      if (!(low.y < hit.y && hit.y < high.y)) {
        continue;
      }
      const float height = high.y - low.y;
      const float3 delta = make_float3(high.x - low.x, high.z - low.z, high.w - low.w);
      const float3 start = make_float3(low.x, low.z, low.w);
      const float3 value = start + ((hit.y - low.y) / height) * delta;
      const bool valid_height = height > node.zero_tolerance;
      float3 slope = make_float3(0.0f);
      if constexpr (is_dual_v<Float3Type>) {
        if (valid_height) {
          slope = delta / height;
        }
      }
      const ScanlineUVCrossing crossing{value, slope, true, valid_height};
      if (value.x <= hit.x) {
        scanline_uv_record(crossing, value.x > left.value.x, left, backup_left);
      }
      if (value.x >= hit.x) {
        scanline_uv_record(crossing, value.x < right.value.x, right, backup_right);
      }
    }
  }

  if (!right.found) {
    right = left;
    left = backup_left;
  }
  else if (!left.found) {
    left = right;
    right = backup_right;
  }

  const float width = right.value.x - left.value.x;
  float3 uv = make_float3(node.fallback_u, node.fallback_v, 0.0f);
  float3 duvdx = make_float3(0.0f);
  float3 duvdy = make_float3(0.0f);
  if (left.valid_height && right.valid_height && fabsf(width) > node.zero_tolerance) {
    const float t = (hit.x - left.value.x) / width;
    const float3 value = left.value + t * (right.value - left.value);
    uv = make_float3(value.y, value.z, 0.0f);
    if constexpr (is_dual_v<Float3Type>) {
      const float3 difference = make_float3(right.value.y - left.value.y,
                                            right.value.z - left.value.z,
                                            0.0f);
      const float3 slope = left.slope + t * (right.slope - left.slope);
      duvdx = difference / width;
      duvdy = make_float3(slope.y, slope.z, 0.0f) - slope.x * duvdx;
    }
  }
  if constexpr (is_dual_v<Float3Type>) {
    stack_store(stack,
                node.out_offset,
                dual3(uv,
                      position.dx.x * duvdx + position.dx.y * duvdy,
                      position.dy.x * duvdx + position.dy.y * duvdy));
  }
  else {
    stack_store(stack, node.out_offset, uv);
  }
  return end;
}

CCL_NAMESPACE_END
