/* SPDX-FileCopyrightText: 2021-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include <functional>
#include <optional>
#include <vector>

#include "app/native_raydiosity_reduction.h"
#include "session/output_driver.h"

#include "util/string.h"

CCL_NAMESPACE_BEGIN

class Scene;

inline constexpr const char *native_parent_pass_names[] = {
    "native_parent_position",
    "native_parent_normal",
    "native_parent_geometry",
    "native_parent_throughput",
};

class OIIOOutputDriver : public OutputDriver {
 public:
  using LogFunction = std::function<void(const string &)>;

  struct RenderLayerPass {
    string name;
    int channels = 0;
  };

  struct RaydiosityReduction {
    std::optional<NativeRaydiosityAccumulator> accumulator;
    int first = 0;
    int count = 0;
    bool batched = false;
  };

  OIIOOutputDriver(const string_view filepath,
                   const string_view pass,
                   const string_view depth_filepath,
                   const string_view field_input_filepath,
                   const string_view native_parent_filepath,
                   const Scene *native_parent_scene,
                   bool field_input_straight,
                   bool raw_camera_sample_field,
                   RaydiosityReduction raydiosity_reduction,
                   const string_view render_layers_filepath,
                   std::vector<RenderLayerPass> render_layers,
                   LogFunction log);
  ~OIIOOutputDriver() override;

  void write_render_tile(const Tile &tile) override;
  bool failed() const { return failed_; }

 protected:
  bool write_pass(const Tile &tile,
                  const string &filepath,
                  const string &pass,
                  bool depth,
                  float *pixels = nullptr);
  bool write_render_layers(const Tile &tile);
  string filepath_;
  string pass_;
  string depth_filepath_;
  string field_input_filepath_;
  string native_parent_filepath_;
  string render_layers_filepath_;
  std::vector<RenderLayerPass> render_layers_;
  const Scene *native_parent_scene_;
  bool field_input_straight_;
  bool raw_camera_sample_field_;
  RaydiosityReduction raydiosity_reduction_;
  bool write_field_input(const Tile &tile);
  bool write_native_parent_records(const Tile &tile, const string &path);
  LogFunction log_;
  bool failed_ = false;
};

CCL_NAMESPACE_END
