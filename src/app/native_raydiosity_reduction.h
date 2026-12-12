/* SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <cmath>

#include "util/math.h"

CCL_NAMESPACE_BEGIN

struct NativeRaydiosityReduction {
  int fired;
  float3 mean;
};

class NativeRaydiosityAccumulator {
 public:
  NativeRaydiosityAccumulator(const int budget, const float threshold, const float3 attenuation)
      : threshold_(threshold), upper_(max(0, budget))
  {
    /* SfRayTracer3.h and SfRayTracer3.cpp, ScAdaptiveSamplingControl. */
    constexpr int sample_floor = 8;
    if (!(threshold > 0.0f && budget > sample_floor)) {
      return;
    }

    minimum_ = max(sample_floor, min(budget / 4, 128));
    if (threshold >= 0.2f) {
      minimum_ = sample_floor;
    }
    else if (threshold > 0.04f) {
      minimum_ -= int(std::round(float(minimum_ - sample_floor) * (threshold - 0.04f) / 0.16f));
    }
    const float attenuation_sum = attenuation.x + attenuation.y + attenuation.z;
    const float attenuation_limit = 15.0f * threshold;
    diminish_ = attenuation_sum < attenuation_limit ?
                    2 :
                    int(attenuation_sum < attenuation_limit + attenuation_limit);
    variance_limit_ = threshold * make_float3(5.0f, 3.25f, 10.0f);
  }

  bool done() const
  {
    return fired_ >= upper_;
  }

  int remaining() const
  {
    return max(0, upper_ - fired_);
  }

  /* The first adaptive decision occurs after the minimum has been exceeded. */
  int guaranteed() const
  {
    return minimum_ == 0 ? remaining() : min(remaining(), max(1, minimum_ + 1 - fired_));
  }

  /* Append accepted rays in fired order, including black and geometry misses. */
  void append(const float3 rgb)
  {
    sum_ += rgb;
    ++fired_;
    if (minimum_ == 0) {
      return;
    }
    sum_squares_ += rgb * rgb;
    if (fired_ <= minimum_) {
      return;
    }

    const float normalize = 1.0f / float(fired_);
    const float3 mean = sum_ * normalize;
    const float3 variance = fabs(sum_squares_ * normalize - mean * mean);
    if (variance.x < variance_limit_.x && variance.y < variance_limit_.y &&
        variance.z < variance_limit_.z)
    {
      upper_ = fired_;
    }
    else {
      const float total = sum_.x + sum_.y + sum_.z;
      upper_ -= diminish_ + int(total < threshold_ * float(3LL * fired_));
    }
  }

  NativeRaydiosityReduction result() const
  {
    return {fired_, fired_ <= 1 ? sum_ : sum_ * (1.0f / float(fired_))};
  }

 private:
  float threshold_;
  int upper_;
  int minimum_ = 0;
  int diminish_ = 0;
  int fired_ = 0;
  float3 variance_limit_ = zero_float3();
  float3 sum_ = zero_float3();
  float3 sum_squares_ = zero_float3();
};

CCL_NAMESPACE_END
