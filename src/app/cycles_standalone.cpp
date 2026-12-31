/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>

#include "device/device.h"
#include "scene/camera.h"
#include "scene/hair.h"
#include "scene/integrator.h"
#include "scene/mesh.h"
#include "scene/object.h"
#include "scene/scene.h"
#include "session/buffers.h"
#include "session/session.h"

#include "util/args.h"
#include "util/log.h"
#include "util/path.h"
#include "util/progress.h"
#include "util/string.h"
#include "util/system.h"
#ifdef WITH_CYCLES_STANDALONE_GUI
#  include "util/time.h"
#  include "util/transform.h"
#endif
#include "util/unique_ptr.h"
#include "util/version.h"

#ifdef WITH_USD
#  include "hydra/file_reader.h"
#endif

#include "app/cycles_xml.h"
#include "app/oiio_output_driver.h"

#ifdef WITH_CYCLES_STANDALONE_GUI
#  include "opengl/display_driver.h"
#  include "opengl/window.h"
#endif

CCL_NAMESPACE_BEGIN

struct Options {
  unique_ptr<Session> session;
  Scene *scene;
  string filepath;
  int width, height;
  SceneParams scene_params;
  SessionParams session_params;
  bool quiet;
  bool show_help, interactive, pause;
  string output_filepath;
  string depth_filepath;
  string field_input_filepath;
  string native_parent_filepath;
  string render_layers_spec;
  string render_layers_filepath;
  bool raw_camera_sample_field = false;
  string camera_mask_filepath;
  string camera_raster_offsets_filepath;
  string camera_native_fog_cones_filepath;
  string native_raydiosity_children_filepath;
  bool samples_specified = false;
  int native_raydiosity_probe_seed = 0;
  string native_raydiosity_reduction_filepath;
  OIIOOutputDriver::RaydiosityReduction native_raydiosity_reduction;
  OIIOOutputDriver *output_driver = nullptr;
  string output_pass;
} options;

static void session_print(const string &str)
{
  /* print with carriage return to overwrite previous */
  printf("\r%s", str.c_str());

  /* add spaces to overwrite longer previous print */
  static int maxlen = 0;
  const int len = str.size();
  maxlen = max(len, maxlen);

  for (int i = len; i < maxlen; i++) {
    printf(" ");
  }

  /* flush because we don't write an end of line */
  fflush(stdout);
}

static void session_print_status()
{
  string status;
  string substatus;

  /* get status */
  const double progress = options.session->progress.get_progress();
  options.session->progress.get_status(status, substatus);

  if (!substatus.empty()) {
    status += ": " + substatus;
  }

  /* print status */
  status = string_printf("Progress %05.2f   %s", progress * 100, status.c_str());
  session_print(status);
}

static BufferParams &session_buffer_params()
{
  static BufferParams buffer_params;
  buffer_params.width = options.width;
  buffer_params.height = options.height;
  buffer_params.full_width = options.width;
  buffer_params.full_height = options.height;

  return buffer_params;
}

static void load_camera_mask()
{
  const int width = options.width;
  const int height = options.height;
  if (width <= 0 || height <= 0 || width > std::numeric_limits<int>::max() / height) {
    throw std::invalid_argument("Invalid camera mask dimensions");
  }
  const int count = width * height;
  std::ifstream input(options.camera_mask_filepath, std::ios::binary | std::ios::ate);
  if (!input || input.tellg() != std::streamoff(count)) {
    throw std::invalid_argument("Camera mask must contain one byte per render pixel");
  }
  input.seekg(0);

  /* The file starts at the top, while kernel raster coordinates start at the bottom. */
  uint8_t *mask = options.scene->dscene.camera_pixel_mask.alloc(count);
  for (int y = height - 1; y >= 0; --y) {
    if (!input.read(reinterpret_cast<char *>(mask + y * width), width)) {
      throw std::invalid_argument("Could not read camera mask");
    }
  }
  if (std::any_of(mask, mask + count, [](const uint8_t value) { return value > 1; })) {
    throw std::invalid_argument("Camera mask values must be 0 or 1");
  }
}

static void load_camera_raster_pairs(const string &filepath,
                                    const char *label,
                                    const char *dimension_error,
                                    const bool nonnegative,
                                    device_vector<float2> &pairs)
{
  const int width = options.width;
  const int height = options.height;
  if (width <= 0 || height <= 0 || width > std::numeric_limits<int>::max() / height) {
    throw std::invalid_argument(dimension_error);
  }

  constexpr int bytes_per_pair = 8;
  const int count = width * height;
  std::ifstream input(filepath, std::ios::binary | std::ios::ate);
  if (!input || input.tellg() != std::streamoff(count) * bytes_per_pair) {
    throw std::invalid_argument(string(label) + " must contain two float32 values per render pixel");
  }
  input.seekg(0);

  const auto read_float = [](const uint8_t *bytes) {
    return __uint_as_float(uint32_t(bytes[0]) | (uint32_t(bytes[1]) << 8) |
                           (uint32_t(bytes[2]) << 16) | (uint32_t(bytes[3]) << 24));
  };
  vector<uint8_t> row(size_t(width) * bytes_per_pair);
  float2 *values = pairs.alloc(count);
  /* Reverse the file's top-down rows. */
  for (int y = height - 1; y >= 0; --y) {
    if (!input.read(reinterpret_cast<char *>(row.data()), row.size())) {
      throw std::invalid_argument(string("Could not read ") + string_to_lower(label));
    }
    for (int x = 0; x < width; ++x) {
      const uint8_t *bytes = row.data() + size_t(x) * bytes_per_pair;
      const float2 pair = make_float2(read_float(bytes), read_float(bytes + 4));
      if (!std::isfinite(pair.x) || !std::isfinite(pair.y) ||
          (nonnegative && (pair.x < 0.0f || pair.y < 0.0f)))
      {
        throw std::invalid_argument(
            string(label) + (nonnegative ? " must be finite and nonnegative" : " must be finite"));
      }
      values[y * width + x] = pair;
    }
  }
}

static bool has_sampled_native_fog(const Scene &scene)
{
  const bool sampled_local = std::any_of(
      scene.objects.begin(), scene.objects.end(), [](const Object *object) {
        return object->get_native_fog_density() >= 0.0f && object->get_native_fog_sampled();
      });
  const bool sampled_global = std::any_of(scene.native_global_volumes.begin(),
                                          scene.native_global_volumes.end(),
                                          [](const Scene::NativeGlobalVolume &volume) {
                                            return volume.volume.native_fog_flags & NATIVE_FOG_SAMPLED;
                                          });
  return sampled_local || sampled_global;
}

static void load_camera_native_fog_cones()
{
  if (!has_sampled_native_fog(*options.scene)) {
    throw std::invalid_argument("Camera native Fog cones require sampled native Fog");
  }
  load_camera_raster_pairs(options.camera_native_fog_cones_filepath,
                           "Camera native Fog cones",
                           "Invalid camera native Fog cone dimensions",
                           true,
                           options.scene->dscene.camera_native_fog_cones);
}

static void load_native_raydiosity_children(const bool field_input_straight)
{
  Scene &scene = *options.scene;
  if (!field_input_straight || !has_sampled_native_fog(scene)) {
    throw std::invalid_argument(
        "Native Raydiosity children require a straight field with sampled native Fog.");
  }
  if (scene.integrator->get_native_fog_disable_indirect()) {
    throw std::invalid_argument("Native Raydiosity children require native Fog indirect lighting.");
  }

  const int width = options.width;
  const int height = options.height;
  constexpr int vectors_per_child = 4;
  constexpr int bytes_per_child = 64;
  if (width <= 0 || height <= 0 ||
      width > (std::numeric_limits<int>::max() / vectors_per_child) / height)
  {
    throw std::invalid_argument("Invalid native Raydiosity child dimensions.");
  }
  const int count = width * height;
  std::ifstream input(options.native_raydiosity_children_filepath, std::ios::binary | std::ios::ate);
  if (!input || input.tellg() != std::streamoff(count) * bytes_per_child) {
    throw std::invalid_argument("Native Raydiosity child input must contain 64 bytes per render pixel.");
  }
  input.seekg(0);

  const auto read_word = [](const uint8_t *bytes) {
    return uint32_t(bytes[0]) | (uint32_t(bytes[1]) << 8) | (uint32_t(bytes[2]) << 16) |
           (uint32_t(bytes[3]) << 24);
  };
  const auto read_vector = [&](const uint8_t *bytes) {
    return make_float4(__uint_as_float(read_word(bytes)),
                       __uint_as_float(read_word(bytes + 4)),
                       __uint_as_float(read_word(bytes + 8)),
                       __uint_as_float(read_word(bytes + 12)));
  };
  const auto finite_vector = [](const float4 value) {
    return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z) &&
           std::isfinite(value.w);
  };
  const auto normalize_normal = [](float4 &value) {
    const float length_squared = value.x * value.x + value.y * value.y + value.z * value.z;
    if (!std::isfinite(length_squared) || length_squared < std::numeric_limits<float>::min()) {
      return false;
    }
    const float inverse_length = 1.0f / std::sqrt(length_squared);
    value.x *= inverse_length;
    value.y *= inverse_length;
    value.z *= inverse_length;
    return true;
  };

  vector<uint8_t> row(size_t(width) * bytes_per_child);
  float4 *children = scene.dscene.native_raydiosity_children.alloc(vectors_per_child * count);
  for (int y = height - 1; y >= 0; --y) {
    if (!input.read(reinterpret_cast<char *>(row.data()), row.size())) {
      throw std::invalid_argument("Could not read native Raydiosity child input.");
    }
    for (int x = 0; x < width; ++x) {
      const uint8_t *bytes = row.data() + size_t(x) * bytes_per_child;
      const float4 position = read_vector(bytes);
      float4 normal = read_vector(bytes + 16);
      float4 geometric = read_vector(bytes + 32);
      const float4 controls = read_vector(bytes + 48);
      if (!finite_vector(position) || position.w < 0.0f || position.w > 1.0f ||
          !finite_vector(normal) || !normalize_normal(normal) || normal.w < 0.0f ||
          !std::isfinite(position.x + normal.x * normal.w) ||
          !std::isfinite(position.y + normal.y * normal.w) ||
          !std::isfinite(position.z + normal.z * normal.w) ||
          !finite_vector(geometric) || !normalize_normal(geometric) ||
          !(geometric.w - normal.w > normal.w) ||
          !std::isfinite(controls.x) || controls.x < 0.0f || !std::isfinite(controls.y) ||
          controls.y < 0.0f || read_word(bytes + 56) > 0x3fffffffu)
      {
        throw std::invalid_argument("Invalid native Raydiosity child input record.");
      }
      float4 *child = children + vectors_per_child * (y * width + x);
      child[0] = position;
      child[1] = normal;
      child[2] = geometric;
      child[3] = controls;
    }
  }

  scene.integrator->set_use_adaptive_sampling(false);
  scene.integrator->set_use_denoise(false);
}

static void load_native_raydiosity_reduction()
{
  for (const string *source : {&options.native_raydiosity_reduction_filepath,
                               &options.camera_mask_filepath,
                               &options.camera_raster_offsets_filepath,
                               &options.camera_native_fog_cones_filepath,
                               &options.filepath})
  {
    if (source->empty()) {
      continue;
    }
    const auto input_path = std::filesystem::u8path(*source);
    for (const string *output :
         {&options.field_input_filepath, &options.output_filepath, &options.depth_filepath})
    {
      std::error_code error;
      if (!output->empty() &&
          std::filesystem::equivalent(input_path, std::filesystem::u8path(*output), error))
      {
        throw std::invalid_argument("Native Raydiosity inputs must be distinct from render outputs.");
      }
    }
  }
  std::ifstream input(options.native_raydiosity_reduction_filepath);
  auto &settings = options.native_raydiosity_reduction;
  int budget = 0;
  float threshold = 0.0f;
  float attenuation[3] = {};
  if (!(input >> budget >> threshold >> attenuation[0] >> attenuation[1] >> attenuation[2]) ||
      budget <= 0 || budget > options.width * options.height || !std::isfinite(threshold) ||
      std::any_of(std::begin(attenuation), std::end(attenuation), [](float value) {
        return !std::isfinite(value) || value < 0.0f;
      }))
  {
    throw std::invalid_argument(
        "Native Raydiosity reduction requires a positive raster budget, a finite threshold, "
        "and three finite nonnegative attenuation values.");
  }
  auto &accumulator = settings.accumulator.emplace(
      budget, threshold, make_float3(attenuation[0], attenuation[1], attenuation[2]));
  input >> std::ws;
  if (input.eof()) {
    if (!options.camera_mask_filepath.empty()) {
      throw std::invalid_argument("Native Raydiosity reduction requires an unmasked material-hit probe.");
    }
    settings.count = budget;
    return;
  }

  if (!(input >> settings.first >> settings.count) || settings.first < 0 ||
      settings.first >= budget || settings.count <= 0 ||
      settings.count > budget - settings.first || options.camera_mask_filepath.empty())
  {
    throw std::invalid_argument("Native Raydiosity batch requires a mask and a valid prefix and batch size.");
  }
  settings.batched = true;
  for (int i = 0; i < settings.first; ++i) {
    float3 rgb;
    if (!(input >> rgb.x >> rgb.y >> rgb.z) || !std::isfinite(rgb.x) || !std::isfinite(rgb.y) ||
        !std::isfinite(rgb.z))
    {
      throw std::invalid_argument("Native Raydiosity batch requires finite RGB for every prefix slot.");
    }
    if (accumulator.done()) {
      throw std::invalid_argument("Native Raydiosity prefix continues after its adaptive stop.");
    }
    accumulator.append(rgb);
  }
  if (settings.count > accumulator.remaining()) {
    throw std::invalid_argument("Native Raydiosity batch exceeds the remaining adaptive budget.");
  }
  string extra;
  if (input >> extra) {
    throw std::invalid_argument("Unexpected data after the native Raydiosity prefix.");
  }

  const uint8_t *mask = options.scene->dscene.camera_pixel_mask.data();
  const int width = options.width;
  const int height = options.height;
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const int ordinal = (height - 1 - y) * width + x;
      const bool expected = ordinal >= settings.first && ordinal < settings.first + settings.count;
      if (bool(mask[y * width + x]) != expected) {
        throw std::invalid_argument("Native Raydiosity mask must select exactly the next batch.");
      }
    }
  }
}

static bool scene_init()
{
  options.scene = options.session->scene.get();
  bool field_input_straight = false;

  /* Read XML or USD */
#ifdef WITH_USD
  if (!string_endswith(string_to_lower(options.filepath), ".xml")) {
    HD_CYCLES_NS::HdCyclesFileReader::read(options.session.get(), options.filepath.c_str());
  }
  else
#endif
  {
    field_input_straight = xml_read_file(
        options.scene, options.filepath.c_str(), !options.field_input_filepath.empty());
  }
  if (options.scene->integrator->get_use_native_mapped_mirror()) {
    const int period = options.scene->integrator->get_native_dielectric_transmission_limit() + 2;
    if (!options.samples_specified || options.session_params.samples <= 0 ||
        options.session_params.samples % period != 0)
    {
      throw std::invalid_argument("Native mapped mirror requires complete sample cycles.");
    }
  }
  bool has_native_discs = false;
  bool has_native_caps = false;
  bool has_native_planes = false;
  bool has_native_strands = false;
  for (const Object *object : options.scene->objects) {
    const Geometry *geometry = object->get_geometry();
    has_native_planes |= object->is_native_plane;
    has_native_caps |= bool(object->native_cap);
    has_native_strands |= geometry->is_hair() &&
                          static_cast<const Hair *>(geometry)->native_strand_bound_scale > 0.0f;
    if (object->native_disc) {
      if (!geometry->is_mesh() || object->is_native_plane ||
          static_cast<const Mesh *>(geometry)->num_triangles() == 0 ||
          object->get_native_fog_density() >= 0.0f)
      {
        throw std::invalid_argument("Native disc requires a nonempty surface mesh.");
      }
      if (object->native_disc->inner_radius_squared >= 0.0f &&
          (!object->get_motion().empty() || geometry->has_motion_blur()))
      {
        throw std::invalid_argument("Native disc rim requires a static surface mesh.");
      }
      has_native_discs = true;
    }
  }
  options.session_params.ordered_sample_updates = has_native_discs || has_native_planes ||
                                                  has_native_strands;
  if (has_native_discs || has_native_strands || has_native_caps) {
    const DeviceInfo &device = options.session_params.device;
    if (device.type == DEVICE_CPU) {
      options.scene->params.bvh_layout = BVH_LAYOUT_BVH2;
    }
    else if (device.type != DEVICE_METAL || !device.native_metal_robust_bvh) {
      if (has_native_caps) {
        throw std::invalid_argument(
            "Native cap ray minimum requires CPU or --native-metal-robust-bvh.");
      }
      throw std::invalid_argument(has_native_strands ?
                                      "Native strands require CPU or --native-metal-robust-bvh." :
                                      "Native disc ray minimum requires CPU or --native-metal-robust-bvh.");
    }
  }
  if (has_native_strands) {
    /* Spatial splitting estimates curve bounds from the center line. */
    options.scene->params.use_bvh_spatial_split = false;
  }
  if (options.scene->integrator->get_use_reflection_visibility_history() ||
      options.scene->integrator->get_use_transmission_visibility_history())
  {
    const DeviceType device_type = options.session_params.device.type;
    if (device_type == DEVICE_CPU) {
      options.scene->params.bvh_layout = BVH_LAYOUT_BVH2;
    }
    else if (device_type != DEVICE_METAL) {
      throw std::invalid_argument("Ray visibility history requires CPU or Metal rendering.");
    }
  }
  if (!options.native_parent_filepath.empty()) {
    if (options.scene->camera->get_aperturesize() != 0.0f ||
        options.scene->need_motion() != Scene::MOTION_NONE)
    {
      throw std::invalid_argument("Native Raydiosity parent records require a fixed camera.");
    }
    options.scene->integrator->set_use_adaptive_sampling(false);
    options.scene->integrator->set_use_denoise(false);
  }
  if (options.raw_camera_sample_field && !field_input_straight) {
    throw std::invalid_argument("--raw-camera-sample-field requires native Fog straight film.");
  }
  options.scene->dscene.data.use_raw_camera_sample_field = options.raw_camera_sample_field;

  /* Camera width/height override? */
  if (!(options.width == 0 || options.height == 0)) {
    options.scene->camera->set_full_width(options.width);
    options.scene->camera->set_full_height(options.height);
  }
  else {
    options.width = options.scene->camera->get_full_width();
    options.height = options.scene->camera->get_full_height();
  }

  if (!options.scene->native_cap_owners.empty()) {
    const float2 raster = options.scene->camera->get_native_pinhole_raster_size();
    if (!options.session_params.background || raster.x != float(options.width) ||
        raster.y != float(options.height) || !options.camera_raster_offsets_filepath.empty())
    {
      throw std::invalid_argument(
          "Native cap owners require unchanged raster dimensions in a background render.");
    }
  }

  if (!options.camera_mask_filepath.empty()) {
    load_camera_mask();
    options.scene->integrator->set_use_adaptive_sampling(false);
    options.scene->integrator->set_use_denoise(false);
  }
  if (!options.camera_raster_offsets_filepath.empty()) {
    load_camera_raster_pairs(options.camera_raster_offsets_filepath,
                             "Camera raster offsets",
                             "Invalid camera raster offset dimensions",
                             false,
                             options.scene->dscene.camera_raster_offsets);
  }
  if (!options.camera_native_fog_cones_filepath.empty()) {
    load_camera_native_fog_cones();
  }
  if (!options.native_raydiosity_children_filepath.empty()) {
    load_native_raydiosity_children(field_input_straight);
  }
  if (!options.native_raydiosity_reduction_filepath.empty()) {
    load_native_raydiosity_reduction();
  }
  if (options.native_raydiosity_probe_seed != 0) {
    if (options.scene->integrator->get_native_fog_disable_indirect()) {
      throw std::invalid_argument("Native Raydiosity probe requires native Fog indirect lighting.");
    }
    options.scene->integrator->set_use_adaptive_sampling(false);
    options.scene->integrator->set_use_denoise(false);
    options.scene->dscene.data.native_raydiosity_probe_seed = options.native_raydiosity_probe_seed;
  }

  /* Calculate Viewplane */
  options.scene->camera->compute_auto_viewplane();
  return field_input_straight;
}

static void session_init()
{
  options.output_pass = "combined";
  options.session = make_unique<Session>(options.session_params, options.scene_params);

#ifdef WITH_CYCLES_STANDALONE_GUI
  if (!options.session_params.background) {
    options.session->set_display_driver(make_unique<OpenGLDisplayDriver>(
        window_opengl_context_enable, window_opengl_context_disable));
  }
#endif

  if (options.session_params.background && !options.quiet) {
    options.session->progress.set_update_callback([] { session_print_status(); });
  }
#ifdef WITH_CYCLES_STANDALONE_GUI
  else {
    options.session->progress.set_update_callback([] { window_redraw(); });
  }
#endif

  /* load scene */
  const bool field_input_straight = scene_init();

  std::vector<OIIOOutputDriver::RenderLayerPass> parsed_render_layers;
  struct PendingPass {
    string name;
    PassType type;
    int channels;
    bool include_albedo;
  };
  std::vector<PendingPass> pending_render_passes;
  if (!options.render_layers_filepath.empty() || !options.render_layers_spec.empty()) {
    if (options.render_layers_filepath.empty() || options.render_layers_spec.empty()) {
      throw std::invalid_argument(
          "Both --render-layers and --render-layers-output must be specified together.");
    }
    std::stringstream ss(options.render_layers_spec);
    std::set<string> seen_render_layers;
    string token;
    auto validate_aov_name = [](const string &name) {
      if (name.empty()) {
        throw std::invalid_argument("Empty AOV pass name.");
      }
      if (std::any_of(name.begin(), name.end(), [](unsigned char c) {
            return c <= 0x20 || c == 0x7f;
          })) {
        throw std::invalid_argument("Invalid whitespace or control character in AOV pass name: " + name);
      }
    };
    auto check_unique = [&seen_render_layers](const string &name) {
      if (!seen_render_layers.insert(name).second) {
        throw std::invalid_argument("Duplicate --render-layers pass: " + name);
      }
    };
    while (std::getline(ss, token, ',')) {
      if (token.empty()) {
        continue;
      }
      if (token.rfind("aov_color:", 0) == 0) {
        const string name = token.substr(10);
        validate_aov_name(name);
        check_unique(name);
        pending_render_passes.push_back({name, PASS_AOV_COLOR, 4, false});
        parsed_render_layers.push_back({name, 4});
      }
      else if (token.rfind("aov_value:", 0) == 0) {
        const string name = token.substr(10);
        validate_aov_name(name);
        check_unique(name);
        pending_render_passes.push_back({name, PASS_AOV_VALUE, 1, false});
        parsed_render_layers.push_back({name, 1});
      }
      else if (token == "diffuse_direct") {
        check_unique(token);
        pending_render_passes.push_back({token, PASS_DIFFUSE_DIRECT, 3, true});
        parsed_render_layers.push_back({token, 3});
      }
      else if (token == "diffuse_indirect") {
        check_unique(token);
        pending_render_passes.push_back({token, PASS_DIFFUSE_INDIRECT, 3, true});
        parsed_render_layers.push_back({token, 3});
      }
      else if (token == "glossy_direct") {
        check_unique(token);
        pending_render_passes.push_back({token, PASS_GLOSSY_DIRECT, 3, true});
        parsed_render_layers.push_back({token, 3});
      }
      else if (token == "glossy_indirect") {
        check_unique(token);
        pending_render_passes.push_back({token, PASS_GLOSSY_INDIRECT, 3, true});
        parsed_render_layers.push_back({token, 3});
      }
      else if (token == "transmission_direct") {
        check_unique(token);
        pending_render_passes.push_back({token, PASS_TRANSMISSION_DIRECT, 3, true});
        parsed_render_layers.push_back({token, 3});
      }
      else if (token == "transmission_indirect") {
        check_unique(token);
        pending_render_passes.push_back({token, PASS_TRANSMISSION_INDIRECT, 3, true});
        parsed_render_layers.push_back({token, 3});
      }
      else if (token == "volume_direct") {
        check_unique(token);
        pending_render_passes.push_back({token, PASS_VOLUME_DIRECT, 3, false});
        parsed_render_layers.push_back({token, 3});
      }
      else if (token == "volume_indirect") {
        check_unique(token);
        pending_render_passes.push_back({token, PASS_VOLUME_INDIRECT, 3, false});
        parsed_render_layers.push_back({token, 3});
      }
      else if (token == "emission") {
        check_unique(token);
        pending_render_passes.push_back({token, PASS_EMISSION, 3, false});
        parsed_render_layers.push_back({token, 3});
      }
      else if (token == "background") {
        check_unique(token);
        pending_render_passes.push_back({token, PASS_BACKGROUND, 3, false});
        parsed_render_layers.push_back({token, 3});
      }
      else if (token == "object_id") {
        check_unique(token);
        pending_render_passes.push_back({token, PASS_OBJECT_ID, 1, false});
        parsed_render_layers.push_back({token, 1});
      }
      else if (token == "material_id") {
        check_unique(token);
        pending_render_passes.push_back({token, PASS_MATERIAL_ID, 1, false});
        parsed_render_layers.push_back({token, 1});
      }
      else if (token == "depth") {
        check_unique(token);
        pending_render_passes.push_back({token, PASS_DEPTH, 1, false});
        parsed_render_layers.push_back({token, 1});
      }
      else if (token == "primary_hit_depth") {
        check_unique(token);
        pending_render_passes.push_back({token, PASS_PRIMARY_HIT_DEPTH, 1, false});
        parsed_render_layers.push_back({token, 1});
      }
      else {
        throw std::invalid_argument("Unsupported --render-layers pass: " + token);
      }
    }
    if (parsed_render_layers.empty()) {
      throw std::invalid_argument("--render-layers must specify at least one pass.");
    }
  }

  if (!options.output_filepath.empty()) {
    auto output_driver = make_unique<OIIOOutputDriver>(options.output_filepath,
                                                      options.output_pass,
                                                      options.depth_filepath,
                                                      options.field_input_filepath,
                                                      options.native_parent_filepath,
                                                      options.scene,
                                                      field_input_straight,
                                                      options.raw_camera_sample_field,
                                                      options.native_raydiosity_reduction,
                                                      options.render_layers_filepath,
                                                      parsed_render_layers,
                                                      session_print);
    options.output_driver = output_driver.get();
    options.session->set_output_driver(std::move(output_driver));
  }

  /* add pass for output. */
  std::set<string> added_passes;
  Pass *pass = options.scene->create_node<Pass>();
  pass->set_name(ustring(options.output_pass.c_str()));
  pass->set_type(PASS_COMBINED);
  added_passes.insert(options.output_pass);
  if (!options.depth_filepath.empty()) {
    Pass *depth = options.scene->create_node<Pass>();
    depth->set_name(ustring("depth"));
    depth->set_type(PASS_DEPTH);
    added_passes.insert("depth");
  }
  if (!options.field_input_filepath.empty()) {
    Pass *field_depth = options.scene->create_node<Pass>();
    field_depth->set_name(ustring("primary_hit_depth"));
    field_depth->set_type(PASS_PRIMARY_HIT_DEPTH);
    added_passes.insert("primary_hit_depth");
  }
  for (const auto &pending : pending_render_passes) {
    if (added_passes.count(pending.name)) {
      continue;
    }
    Pass *layer_pass = options.scene->create_node<Pass>();
    layer_pass->set_name(ustring(pending.name.c_str()));
    layer_pass->set_type(pending.type);
    if (pending.include_albedo) {
      layer_pass->set_include_albedo(true);
    }
    added_passes.insert(pending.name);
  }
  if (!options.native_parent_filepath.empty()) {
    constexpr PassType types[] = {PASS_NATIVE_PARENT_POSITION,
                                  PASS_NATIVE_PARENT_NORMAL,
                                  PASS_NATIVE_PARENT_GEOMETRY,
                                  PASS_NATIVE_PARENT_THROUGHPUT};
    static_assert(std::size(types) == std::size(native_parent_pass_names));
    for (size_t index = 0; index < std::size(types); ++index) {
      Pass *record = options.scene->create_node<Pass>();
      record->set_name(ustring(native_parent_pass_names[index]));
      record->set_type(types[index]);
    }
  }

  options.session->reset(options.session_params, session_buffer_params());
  options.session->start();
}

static void session_exit()
{
  if (options.session) {
    options.session.reset();
  }

  if (options.session_params.background && !options.quiet) {
    session_print("Finished Rendering.");
    printf("\n");
  }
}

#ifdef WITH_CYCLES_STANDALONE_GUI
static void display_info(Progress &progress)
{
  static double latency = 0.0;
  static double last = 0;
  const double elapsed = time_dt();
  string str;
  string interactive;

  latency = (elapsed - last);
  last = elapsed;

  double total_time;
  double sample_time;
  string status;
  string substatus;

  progress.get_time(total_time, sample_time);
  progress.get_status(status, substatus);
  const double progress_val = progress.get_progress();

  if (!substatus.empty()) {
    status += ": " + substatus;
  }

  interactive = options.interactive ? "On" : "Off";

  str = string_printf(
      "%s"
      "        Time: %.2f"
      "        Latency: %.4f"
      "        Progress: %05.2f"
      "        Average: %.4f"
      "        Interactive: %s",
      status.c_str(),
      total_time,
      latency,
      progress_val * 100,
      sample_time,
      interactive.c_str());

  window_display_info(str.c_str());

  if (options.show_help) {
    window_display_help();
  }
}

static void display()
{
  options.session->draw();

  display_info(options.session->progress);
}

static void motion(const int x, const int y, int button)
{
  if (options.interactive) {
    Transform matrix = options.session->scene->camera->get_matrix();

    /* Translate */
    if (button == 0) {
      const float3 translate = make_float3(x * 0.01f, -(y * 0.01f), 0.0f);
      matrix = matrix * transform_translate(translate);
    }

    /* Rotate */
    else if (button == 2) {
      const float4 r1 = make_float4((float)x * 0.1f, 0.0f, 1.0f, 0.0f);
      matrix = matrix * transform_rotate(DEG2RADF(r1.x), make_float3(r1.y, r1.z, r1.w));

      const float4 r2 = make_float4(y * 0.1f, 1.0f, 0.0f, 0.0f);
      matrix = matrix * transform_rotate(DEG2RADF(r2.x), make_float3(r2.y, r2.z, r2.w));
    }

    /* Update and Reset */
    options.session->scene->camera->set_matrix(matrix);
    options.session->scene->camera->need_flags_update = true;
    options.session->scene->camera->need_device_update = true;

    options.session->reset(options.session_params, session_buffer_params());
  }
}

static void resize(const int width, const int height)
{
  options.width = width;
  options.height = height;

  if (options.session) {
    /* Update camera */
    options.session->scene->camera->set_full_width(options.width);
    options.session->scene->camera->set_full_height(options.height);
    options.session->scene->camera->compute_auto_viewplane();
    options.session->scene->camera->need_flags_update = true;
    options.session->scene->camera->need_device_update = true;

    options.session->reset(options.session_params, session_buffer_params());
  }
}

static void keyboard(unsigned char key)
{
  /* Toggle help */
  if (key == 'h') {
    options.show_help = !(options.show_help);

    /* Reset */
  }
  else if (key == 'r') {
    options.session->reset(options.session_params, session_buffer_params());

    /* Cancel */
  }
  else if (key == 27) {  // escape
    options.session->progress.set_cancel("Canceled");

    /* Pause */
  }
  else if (key == 'p') {
    options.pause = !options.pause;
    options.session->set_pause(options.pause);
  }

  /* Interactive Mode */
  else if (key == 'i') {
    options.interactive = !(options.interactive);

    /* Navigation */
  }
  else if (options.interactive && (key == 'w' || key == 'a' || key == 's' || key == 'd')) {
    Transform matrix = options.session->scene->camera->get_matrix();
    float3 translate;

    if (key == 'w') {
      translate = make_float3(0.0f, 0.0f, 0.1f);
    }
    else if (key == 's') {
      translate = make_float3(0.0f, 0.0f, -0.1f);
    }
    else if (key == 'a') {
      translate = make_float3(-0.1f, 0.0f, 0.0f);
    }
    else if (key == 'd') {
      translate = make_float3(0.1f, 0.0f, 0.0f);
    }

    matrix = matrix * transform_translate(translate);

    /* Update and Reset */
    options.session->scene->camera->set_matrix(matrix);
    options.session->scene->camera->need_flags_update = true;
    options.session->scene->camera->need_device_update = true;

    options.session->reset(options.session_params, session_buffer_params());
  }

  /* Set Max Bounces */
  else if (options.interactive && (key == '0' || key == '1' || key == '2' || key == '3')) {
    int bounce;
    switch (key) {
      case '0':
        bounce = 0;
        break;
      case '1':
        bounce = 1;
        break;
      case '2':
        bounce = 2;
        break;
      case '3':
        bounce = 3;
        break;
      default:
        bounce = 0;
        break;
    }

    options.session->scene->integrator->set_max_bounce(bounce);

    options.session->reset(options.session_params, session_buffer_params());
  }
}
#endif

static void parse_int(OIIO::cspan<const char *> argv, int *i)
{
  assert(argv.size() == 2);
  *i = atoi(argv[1]);
}

static void parse_string(OIIO::cspan<const char *> argv, std::string *s)
{
  assert(argv.size() == 2);
  *s = argv[1];
}

static void options_parse(const int argc, const char **argv)
{
  options.width = 1024;
  options.height = 512;
  options.filepath = "";
  options.session = nullptr;
  options.quiet = false;
  options.session_params.use_auto_tile = false;
  options.session_params.tile_size = 0;

  /* device names */
  string device_names;
  string devicename = "CPU";
  bool list = false;

  /* List devices for which support is compiled in. */
  const vector<DeviceType> types = Device::available_types();
  for (const DeviceType type : types) {
    if (!device_names.empty()) {
      device_names += ", ";
    }

    device_names += Device::string_from_type(type);
  }

  /* shading system */
  string ssname = "svm";

  /* parse options */
  ArgParse ap;
  bool help = false;
  bool profile = false;
  bool version = false;
  bool native_metal_robust_bvh = false;
  string log_level;

  ap.usage("cycles [options] file.xml");
  ap.arg("filename").hidden().action([&](auto argv) { options.filepath = argv[0]; });
  ap.arg("--device %s:DEVICE").help("Devices to use: " + device_names).action([&](auto argv) {
    parse_string(argv, &devicename);
  });
  ap.arg("--native-metal-robust-bvh", &native_metal_robust_bvh)
      .help("Use conservative software BVH bounds for native scene parity on Metal");
#ifdef WITH_OSL
  ap.arg("--shadingsys %s:SHADINGSYSTEM")
      .help("Shading system to use: svm, osl")
      .action([&](auto argv) { parse_string(argv, &ssname); });
#endif
  ap.arg("--background", &options.session_params.background)
      .help("Render in background, without user interface");
  ap.arg("--quiet", &options.quiet).help("In background mode, don't print progress messages");
  ap.arg("--samples %d:SAMPLES").help("Number of samples to render").action([&](auto argv) {
    parse_int(argv, &options.session_params.samples);
    options.samples_specified = true;
  });
  ap.arg("--output %s:OUTPUT").help("File path to write output image").action([&](auto argv) {
    parse_string(argv, &options.output_filepath);
  });
  ap.arg("--depth-output %s:EXR").help("Also write a floating-point Z pass to an EXR").action([&](auto argv) {
    parse_string(argv, &options.depth_filepath);
  });
  ap.arg("--render-layers %s:PASSES")
      .help("Comma-separated passes/AOVs to export (e.g. diffuse_direct,aov_color:native_ambient)")
      .action([&](auto argv) { parse_string(argv, &options.render_layers_spec); });
  ap.arg("--render-layers-output %s:FILE")
      .help("Write requested render layers as CYCLES_LAYERS_V1 top-down float32 planes")
      .action([&](auto argv) { parse_string(argv, &options.render_layers_filepath); });
  ap.arg("--field-input %s:FILE")
      .help("Also write linear RGBA and nearest camera-ray depth")
      .action([&](auto argv) { parse_string(argv, &options.field_input_filepath); });
  ap.arg("--native-raydiosity-parent-records %s:FILE")
      .help("Write unfiltered Raydiosity parent records from a fixed single-sample frame")
      .action([&](auto argv) { parse_string(argv, &options.native_parent_filepath); });
  ap.arg("--raw-camera-sample-field", &options.raw_camera_sample_field)
      .help("Write native Fog straight samples before the minimum-opacity floor");
  ap.arg("--camera-mask %s:FILE")
      .help("Trace selected pixels from a top-down mask with one 0 or 1 byte per pixel")
      .action([&](auto argv) { parse_string(argv, &options.camera_mask_filepath); });
  ap.arg("--camera-raster-offsets %s:FILE")
      .help("Override pixel jitter with top-down little-endian float32 X,Y raster offsets")
      .action([&](auto argv) { parse_string(argv, &options.camera_raster_offsets_filepath); });
  ap.arg("--camera-native-fog-cones %s:FILE")
      .help("Override sampled native Fog cones using top-down float32 tangent,base pairs (little-endian)")
      .action([&](auto argv) { parse_string(argv, &options.camera_native_fog_cones_filepath); });
  ap.arg("--native-raydiosity-probe-seed %s:SEED")
      .help("Trace one native Raydiosity probe ray per opaque camera hit")
      .action([&](auto argv) {
        const string seed_text = argv[1];
        const char *end = seed_text.data() + seed_text.size();
        int seed = 0;
        const auto result = std::from_chars(seed_text.data(), end, seed);
        if (result.ec != std::errc() || result.ptr != end || seed < 0 || seed > 0x3fffffff) {
          throw std::invalid_argument(
              "Native Raydiosity probe seed must be an integer from 0 to 1073741823.");
        }
        options.native_raydiosity_probe_seed = seed + 1;
      });
  ap.arg("--native-raydiosity-probe-reduction %s:FILE")
      .help("Reduce an accepted-ray probe prefix using a file with budget, threshold and RGB attenuation")
      .action([&](auto argv) { parse_string(argv, &options.native_raydiosity_reduction_filepath); });
  ap.arg("--native-raydiosity-child-input %s:FILE")
      .help("Trace detached Raydiosity child rays from top-down little-endian records")
      .action([&](auto argv) { parse_string(argv, &options.native_raydiosity_children_filepath); });
  ap.arg("--threads %d:THREADS").help("CPU Rendering Threads").action([&](auto argv) {
    parse_int(argv, &options.session_params.threads);
  });
  ap.arg("--width %d:WIDTH").help("Image width in pixelx").action([&](auto argv) {
    parse_int(argv, &options.width);
  });
  ap.arg("--height %d:HEIGHT").help("Image height in pixel").action([&](auto argv) {
    parse_int(argv, &options.height);
  });
  ap.arg("--tile-size %d:TILE_SIZE").help("Tile size in pixels").action([&](auto argv) {
    parse_int(argv, &options.session_params.tile_size);
  });
  ap.arg("--list-devices", &list).help("List information about all available devices");
  ap.arg("--profile", &profile).help("Enable profile logging");
  ap.arg("--log-level %s:LEVEL")
      .help("Log verbosity: fatal, error, warning, info, stats, debug")
      .action([&](auto argv) { parse_string(argv, &log_level); });
  ap.arg("--help", &help).help("Print help message");
  ap.arg("--version", &version).help("Print version number");

  if (ap.parse_args(argc, argv) < 0) {
    fprintf(stderr, "%s\n", ap.geterror().c_str());
    ap.print_help();
    exit(EXIT_FAILURE);
  }

  if (!log_level.empty()) {
    log_level_set(log_level);
  }

  if (list) {
    const vector<DeviceInfo> devices = Device::available_devices();
    printf("Devices:\n");

    for (const DeviceInfo &info : devices) {
      printf("    %-10s%s%s%s\n",
             Device::string_from_type(info.type).c_str(),
             info.description.c_str(),
             (info.display_device) ? " (display)" : "",
             (info.meets_driver_requirement) ? "" : " (driver outdated)");
    }

    exit(EXIT_SUCCESS);
  }
  else if (version) {
    printf("%s\n", CYCLES_VERSION_STRING);
    printf("Projection: fisheye_orthographic\n");
    printf("Projection: cubic_atlas\n");
    printf("Geometry: native_plane\n");
    printf("Geometry: native_disc_ray_min\n");
    printf("Object: native_disc_rim\n");
    printf("Object: native_cap_inverse\n");
    printf("Object: native_cap_plane\n");
    printf("Object: native_cap_owners\n");
    printf("Geometry: native_strands\n");
    printf("Geometry: sphere\n");
    printf("Shader node: native_plane_uv\n");
    printf("Projection: central_cylindrical_clip_v\n");
    printf("Projection: central_cylindrical_clip_v_alpha\n");
    printf("Shader: native_direct_specular\n");
    printf("Shader: native_mapped_direct_specular\n");
    printf("Shader: native_mapped_direct_specular_tint\n");
    printf("Shader: native_specular_anisotropy\n");
    printf("XML: reflection_visibility_history_v2\n");
    printf("XML: transmission_visibility_history\n");
    printf("Camera: native_pinhole_projection\n");
    printf("Camera: panorama_world_stereo\n");
    printf("Light: native_surface_lobe_gains\n");
    printf("Shader node: native_texture_footprint\n");
    printf("Shader node: native_plane_texture_footprint\n");
    printf("Shader node: native_light_receiver\n");
    printf("Shader node: native_disk_light_receiver\n");
    printf("Integrator: native_receiver_diffuse_tangent\n");
    printf("Shader node: native_indirect_color\n");
    printf("Integrator: native_receiver_reflection_cone\n");
    printf("Integrator: native_receiver_cone_diameter\n");
    printf("Integrator: native_mapped_mirror\n");
    printf("Integrator: native_opaque_mirror_caustics\n");
    printf("Integrator: native_projected_mirrors\n");
    printf("Integrator: native_projected_dielectrics\n");
    printf("Integrator: native_caustics_shadows\n");
    printf("Integrator: native_caustics_transmission_minimum\n");
    printf("Integrator: native_mapped_dielectric_lighting_threshold\n");
    printf("Integrator: native_mapped_dielectric_opacity_threshold\n");
    printf("XML: native_soft_sun_radius\n");
    printf("XML: native_soft_sun_samples\n");
    printf("Output: depth_exr\n");
    printf("Output: cycles_field_input_v2\n");
    printf("Input: camera_mask\n");
    printf("Input: camera_raster_offsets\n");
    if (std::find(types.begin(), types.end(), DEVICE_METAL) != types.end()) {
      printf("Device: native_metal_robust_bvh\n");
    }
    printf("XML: light_visibility\n");
    printf("XML: native_receive_shadows\n");
    printf("XML: native_bump_tangents\n");
    printf("XML: mesh_instancing\n");
    printf("XML: binary_mesh\n");
    printf("XML: render_layers\n");
#ifdef WITH_OPENIMAGEDENOISE
    printf("Denoiser: openimagedenoise\n");
#endif
    if (ssname == "svm") {
      printf("Shader node: scanline_uv\n");
      printf("Light Path: receiver_light_set\n");
      printf("XML: glossy_path_light_set\n");
      printf("XML: native_fog\n");
      printf("XML: native_fog_extended_density\n");
      printf("XML: native_fog_ambient\n");
      printf("XML: native_fog_direct\n");
      printf("XML: native_fog_positional\n");
      printf("XML: native_fog_sampled\n");
      printf("XML: native_fog_light_index\n");
      printf("XML: native_fog_depth_bounds\n");
      printf("XML: native_fog_directional_shadow\n");
      printf("XML: native_fog_directional_buffer\n");
      printf("Input: camera_native_fog_cones\n");
      printf("Input: native_raydiosity_probe_seed\n");
      printf("Input: native_raydiosity_probe_reduction\n");
      printf("Input: native_raydiosity_probe_batch\n");
      printf("Input: native_raydiosity_children\n");
      printf("Output: native_raydiosity_parent_records\n");
      printf("Shader: native_gather_selector\n");
      printf("XML: native_fog_shadow_buffer\n");
      printf("XML: native_fog_surface_stack\n");
      printf("XML: native_fog_transparent_film\n");
      printf("Output: raw_camera_sample_field\n");
      printf("XML: native_raydiosity_receiver\n");
      printf("XML: native_surface_transmission\n");
      printf("Integrator: native_surface_recursion_limit\n");
      printf("Integrator: native_dynamic_importance\n");
      printf("Integrator: native_dynamic_media\n");
      printf("Integrator: native_shadow_recursion_limit\n");
      printf("Integrator: native_fog_disable_indirect\n");
      printf("Integrator: native_balanced_suns\n");
      printf("Integrator: native_balanced_suns_arbitrary_count\n");
      printf("Integrator: native_balanced_spots\n");
      printf("XML: native_haze\n");
      printf("XML: native_global_volume\n");
      printf("XML: native_global_mist\n");
      printf("XML: native_global_mist_ambient\n");
      printf("XML: native_global_mist_direct\n");
      printf("XML: native_directional_shadow_through_threshold\n");
      printf("XML: native_shadow_miss_samples\n");
      printf("XML: native_global_shadow_sidedness\n");
      printf("XML: native_mixed_volumes\n");
    printf("XML: native_bounded_mist\n");
    printf("XML: native_bounded_clouds\n");
      printf("XML: native_multiple_bounded_volumes\n");
      printf("XML: native_bounded_mist_attached\n");
      printf("XML: native_bounded_mist_reflection\n");
      printf("XML: native_bounded_mist_sampled\n");
      printf("Output: cycles_field_input_v3_straight\n");
      printf("Refraction BSDF: allow_same_side_transmission\n");
      printf("Transparent BSDF: native_ray_importance\n");
      printf("Glossy BSDF: native_reflection_importance\n");
      printf("Glossy BSDF: native_reflection_cone\n");
      printf("Shader: native_specular_lobe_inputs\n");
      printf("Shader: native_specular_anisotropy_input\n");
      printf("Shader: native_reflection_cone_input\n");
    }
    exit(EXIT_SUCCESS);
  }
  else if (help || options.filepath.empty()) {
    ap.print_help();
    exit(EXIT_SUCCESS);
  }

  options.session_params.use_profiling = profile;
  if (!options.depth_filepath.empty() &&
      (options.output_filepath.empty() ||
       path_normalize(options.output_filepath) == path_normalize(options.depth_filepath) ||
       !string_endswith(string_to_lower(options.depth_filepath), ".exr")))
  {
    fprintf(stderr, "--depth-output requires an EXR path distinct from --output\n");
    exit(EXIT_FAILURE);
  }
  if (!options.field_input_filepath.empty() &&
      (options.output_filepath.empty() || options.output_filepath == options.field_input_filepath ||
       options.depth_filepath == options.field_input_filepath))
  {
    fprintf(stderr, "--field-input requires a path distinct from --output and --depth-output\n");
    exit(EXIT_FAILURE);
  }
  if (options.raw_camera_sample_field && options.field_input_filepath.empty()) {
    throw std::invalid_argument("--raw-camera-sample-field requires --field-input.");
  }

  if (ssname == "osl") {
    options.scene_params.shadingsystem = SHADINGSYSTEM_OSL;
  }
  else if (ssname == "svm") {
    options.scene_params.shadingsystem = SHADINGSYSTEM_SVM;
  }

#ifndef WITH_CYCLES_STANDALONE_GUI
  options.session_params.background = true;
#endif

  if (options.session_params.tile_size > 0) {
    options.session_params.use_auto_tile = true;
  }

  /* find matching device */
  const DeviceType device_type = Device::type_from_string(devicename.c_str());
  if (native_metal_robust_bvh && device_type != DEVICE_METAL) {
    fprintf(stderr, "--native-metal-robust-bvh requires --device METAL\n");
    exit(EXIT_FAILURE);
  }

  bool device_available = false;
  bool device_driver_outdated = false;
  for (const DeviceInfo &info : Device::available_devices(DEVICE_MASK(device_type))) {
    if (info.meets_driver_requirement) {
      options.session_params.device = info;
      options.session_params.device.native_metal_robust_bvh = native_metal_robust_bvh;
      device_available = true;
      break;
    }
    device_driver_outdated = true;
  }

  /* handle invalid configurations */
  if (options.session_params.device.type == DEVICE_NONE || !device_available) {
    if (device_driver_outdated) {
      fprintf(stderr, "Device driver outdated: %s\n", devicename.c_str());
    }
    else {
      fprintf(stderr, "Unknown device: %s\n", devicename.c_str());
    }
    exit(EXIT_FAILURE);
  }
#ifdef WITH_OSL
  else if (!(ssname == "osl" || ssname == "svm")) {
    fprintf(stderr, "Unknown shading system: %s\n", ssname.c_str());
    exit(EXIT_FAILURE);
  }
  else if (options.scene_params.shadingsystem == SHADINGSYSTEM_OSL &&
           options.session_params.device.type != DEVICE_CPU)
  {
    fprintf(stderr, "OSL shading system only works with CPU device\n");
    exit(EXIT_FAILURE);
  }
#endif
  else if (options.session_params.samples < 0) {
    fprintf(stderr, "Invalid number of samples: %d\n", options.session_params.samples);
    exit(EXIT_FAILURE);
  }
  else if (options.filepath.empty()) {
    fprintf(stderr, "No file path specified\n");
    exit(EXIT_FAILURE);
  }
  if (!options.camera_mask_filepath.empty()) {
    if (!options.session_params.background) {
      throw std::invalid_argument("Camera mask requires background rendering");
    }
    options.session_params.use_resolution_divider = false;
  }
  if (!options.camera_raster_offsets_filepath.empty()) {
    if (!options.session_params.background) {
      throw std::invalid_argument("Camera raster offsets require background rendering");
    }
    options.session_params.use_resolution_divider = false;
  }
  if (!options.camera_native_fog_cones_filepath.empty()) {
    if (!options.session_params.background || options.field_input_filepath.empty()) {
      throw std::invalid_argument(
          "Camera native Fog cones require background rendering with --field-input");
    }
    options.session_params.use_resolution_divider = false;
  }
  if (options.native_raydiosity_probe_seed != 0 &&
      (!options.samples_specified || options.session_params.samples != 1 ||
       !options.session_params.background || options.field_input_filepath.empty() ||
       options.camera_native_fog_cones_filepath.empty() ||
       options.scene_params.shadingsystem != SHADINGSYSTEM_SVM))
  {
    throw std::invalid_argument(
        "Native Raydiosity probe requires --samples 1, background rendering, --field-input, "
        "SVM and --camera-native-fog-cones.");
  }
  if (options.native_raydiosity_probe_seed != 0 && options.session_params.use_auto_tile) {
    throw std::invalid_argument("Native Raydiosity probe requires a full buffer without --tile-size.");
  }
  if (!options.native_raydiosity_reduction_filepath.empty() &&
      options.native_raydiosity_probe_seed == 0)
  {
    throw std::invalid_argument("Native Raydiosity reduction requires an unmasked material-hit probe.");
  }
  if (!options.native_parent_filepath.empty()) {
    if (!options.samples_specified || options.session_params.samples != 1 ||
        !options.session_params.background || options.field_input_filepath.empty() ||
        options.session_params.use_auto_tile || options.native_raydiosity_probe_seed != 0 ||
        options.scene_params.shadingsystem != SHADINGSYSTEM_SVM)
    {
      throw std::invalid_argument(
          "Native Raydiosity parent records require an SVM background field render with --samples 1, "
          "without tiling or a probe seed.");
    }
    options.session_params.use_resolution_divider = false;
    const auto parent_path = std::filesystem::u8path(options.native_parent_filepath);
    if (std::filesystem::is_directory(parent_path) ||
        (parent_path.has_parent_path() && !std::filesystem::is_directory(parent_path.parent_path())))
    {
      throw std::invalid_argument("Native Raydiosity parent records require a writable output directory.");
    }
    for (const string *other : {&options.filepath,
                                &options.camera_mask_filepath,
                                &options.camera_raster_offsets_filepath,
                                &options.camera_native_fog_cones_filepath,
                                &options.output_filepath,
                                &options.depth_filepath,
                                &options.field_input_filepath})
    {
      if (!other->empty()) {
        const auto path = std::filesystem::u8path(*other);
        std::error_code error;
        if (std::filesystem::weakly_canonical(parent_path) == std::filesystem::weakly_canonical(path) ||
            std::filesystem::equivalent(parent_path, path, error))
        {
          throw std::invalid_argument("Native Raydiosity parent records require a distinct output path.");
        }
      }
    }
  }
  if (!options.native_raydiosity_children_filepath.empty()) {
    if (!options.samples_specified || options.session_params.samples != 1 ||
        !options.session_params.background || options.field_input_filepath.empty() ||
        options.session_params.use_auto_tile ||
        options.scene_params.shadingsystem != SHADINGSYSTEM_SVM)
    {
      throw std::invalid_argument(
          "Native Raydiosity children require an SVM background field render with --samples 1 "
          "and without tiling.");
    }
    if (!options.camera_mask_filepath.empty() || !options.camera_raster_offsets_filepath.empty() ||
        !options.camera_native_fog_cones_filepath.empty() || !options.native_parent_filepath.empty() ||
        options.native_raydiosity_probe_seed != 0 ||
        !options.native_raydiosity_reduction_filepath.empty())
    {
      throw std::invalid_argument(
          "Native Raydiosity children cannot be combined with camera or other Raydiosity inputs.");
    }
    options.session_params.use_resolution_divider = false;
    for (const string *source : {&options.filepath, &options.native_raydiosity_children_filepath}) {
      const auto input_path = std::filesystem::u8path(*source);
      for (const string *output :
           {&options.field_input_filepath, &options.output_filepath, &options.depth_filepath})
      {
        std::error_code error;
        if (!output->empty() &&
            std::filesystem::equivalent(input_path, std::filesystem::u8path(*output), error))
        {
          throw std::invalid_argument("Native Raydiosity inputs must be distinct from render outputs.");
        }
      }
    }
  }
}

CCL_NAMESPACE_END

using namespace ccl;

int main(const int argc, const char **argv) try
{
  log_init(nullptr);
  path_init();
  system_max_open_files_ensure();
  options_parse(argc, argv);

#ifdef WITH_CYCLES_STANDALONE_GUI
  if (options.session_params.background) {
#endif
    session_init();
    options.session->wait();
    /* A device error can stop the session before the output driver is called. */
    if (options.session->progress.get_error()) {
      fprintf(stderr, "Cycles render failed: %s\n",
              options.session->progress.get_error_message().c_str());
      options.session.reset();
      return EXIT_FAILURE;
    }
    const bool output_failed = options.output_driver && options.output_driver->failed();
    session_exit();
    if (output_failed) {
      return EXIT_FAILURE;
    }
#ifdef WITH_CYCLES_STANDALONE_GUI
  }
  else {
    const string title = "Cycles: " + path_filename(options.filepath);

    /* init/exit are callback so they run while GL is initialized */
    window_main_loop(title.c_str(),
                     options.width,
                     options.height,
                     session_init,
                     session_exit,
                     resize,
                     display,
                     keyboard,
                     motion);
  }
#endif

  return 0;
}
catch (const std::invalid_argument &error) {
  LOG_ERROR << error.what();
  /* Tear down the session while its scheduler and logging are still alive. */
  options.session.reset();
  return EXIT_FAILURE;
}
