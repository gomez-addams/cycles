/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <tuple>

#include "device/device.h"
#include "graph/node_xml.h"

#include "scene/background.h"
#include "scene/camera.h"
#include "scene/film.h"
#include "scene/hair.h"
#include "scene/integrator.h"
#include "scene/light.h"
#include "scene/mesh.h"
#include "scene/object.h"
#include "scene/osl.h"
#include "scene/pointcloud.h"
#include "scene/scene.h"
#include "scene/shader.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"

#include "util/log.h"
#include "util/path.h"
#include "util/projection.h"
#include "util/string.h"
#include "util/transform.h"
#include "util/xml.h"

#include "app/cycles_xml.h"

CCL_NAMESPACE_BEGIN

/* XML reading state */

struct XMLMeshTemplate {
  vector<packed_float3> P;
  vector<int> triangles;
  vector<packed_normal> VN;
  vector<float2> UV;
  vector<packed_float3> T;
  vector<float> TS;
  vector<packed_float3> bump_tangents[2];
  bool has_bump_tangents = false;
};

struct XMLReadState : public XMLReader {
  Scene *scene = nullptr;   /* Scene pointer. */
  Transform tfm;            /* Current transform state. */
  bool smooth = false;      /* Smooth normal state. */
  Shader *shader = nullptr; /* Current shader. */
  string base;              /* Base path to current file. */
  float dicing_rate = 1.0f; /* Current dicing rate. */
  Object *object = nullptr; /* Current object. */
  int native_plane_visibility = -1;
  bool &native_fog_transparent_film;
  std::map<const Object *, int> &native_cap_planes;
  struct NativeCapOwner {
    const Object *winner;
    int x;
    int y;
    string loser;
  };
  vector<NativeCapOwner> &native_cap_owners;
  std::map<string, XMLMeshTemplate> &mesh_templates;
  std::map<std::tuple<string, Shader *, bool>, Mesh *> &instanced_meshes;
  std::set<Mesh *> &instanced_mesh_set;
  std::map<string, vector<uint8_t>> &binary_mesh_files;

  XMLReadState(bool &native_fog_transparent_film,
               std::map<const Object *, int> &native_cap_planes,
               vector<NativeCapOwner> &native_cap_owners,
               std::map<string, XMLMeshTemplate> &mesh_templates,
               std::map<std::tuple<string, Shader *, bool>, Mesh *> &instanced_meshes,
               std::set<Mesh *> &instanced_mesh_set,
               std::map<string, vector<uint8_t>> &binary_mesh_files)
      : native_fog_transparent_film(native_fog_transparent_film),
        native_cap_planes(native_cap_planes),
        native_cap_owners(native_cap_owners),
        mesh_templates(mesh_templates),
        instanced_meshes(instanced_meshes),
        instanced_mesh_set(instanced_mesh_set),
        binary_mesh_files(binary_mesh_files)
  {
    tfm = transform_identity();
  }
};

/* Attribute Reading */

static bool xml_read_int(int *value, const xml_node node, const char *name)
{
  const xml_attribute attr = node.attribute(name);

  if (attr) {
    *value = atoi(attr.value());
    return true;
  }

  return false;
}

static bool xml_read_int_array(vector<int> &value, const xml_node node, const char *name)
{
  const xml_attribute attr = node.attribute(name);

  if (attr) {
    vector<string> tokens;
    string_split(tokens, attr.value());

    for (const string &token : tokens) {
      value.push_back(atoi(token.c_str()));
    }

    return true;
  }

  return false;
}

static bool xml_read_float(float *value, const xml_node node, const char *name)
{
  const xml_attribute attr = node.attribute(name);

  if (attr) {
    *value = (float)atof(attr.value());
    return true;
  }

  return false;
}

static bool xml_read_float_array(vector<float> &value, const xml_node node, const char *name)
{
  const xml_attribute attr = node.attribute(name);

  if (attr) {
    vector<string> tokens;
    string_split(tokens, attr.value());

    for (const string &token : tokens) {
      value.push_back((float)atof(token.c_str()));
    }

    return true;
  }

  return false;
}

static bool xml_read_float3(float3 *value, const xml_node node, const char *name)
{
  vector<float> array;

  if (xml_read_float_array(array, node, name) && array.size() == 3) {
    *value = make_float3(array[0], array[1], array[2]);
    return true;
  }

  return false;
}

static bool xml_read_float3_array(vector<packed_float3> &value,
                                  const xml_node node,
                                  const char *name)
{
  vector<float> array;

  if (xml_read_float_array(array, node, name)) {
    for (size_t i = 0; i < array.size(); i += 3) {
      value.push_back(make_float3(array[i + 0], array[i + 1], array[i + 2]));
    }

    return true;
  }

  return false;
}

static bool xml_read_float4(float4 *value, const xml_node node, const char *name)
{
  vector<float> array;

  if (xml_read_float_array(array, node, name) && array.size() == 4) {
    *value = make_float4(array[0], array[1], array[2], array[3]);
    return true;
  }

  return false;
}

static bool xml_read_string(string *str, const xml_node node, const char *name)
{
  const xml_attribute attr = node.attribute(name);

  if (attr) {
    *str = attr.value();
    return true;
  }

  return false;
}

static bool xml_equal_string(const xml_node node, const char *name, const char *value)
{
  const xml_attribute attr = node.attribute(name);

  if (attr) {
    return string_iequals(attr.value(), value);
  }

  return false;
}

/* Camera */

static void xml_read_camera(XMLReadState &state, const xml_node node)
{
  Camera *cam = state.scene->camera;

  int width = -1;
  int height = -1;
  xml_read_int(&width, node, "width");
  xml_read_int(&height, node, "height");

  cam->set_full_width(width);
  cam->set_full_height(height);

  /* Centered pinhole metadata describes this camera element only. */
  cam->set_default_value(*cam->get_native_pinhole_center_socket());
  cam->set_default_value(*cam->get_native_pinhole_raster_size_socket());
  cam->set_default_value(*cam->get_native_pinhole_step_socket());
  cam->set_default_value(*cam->get_native_pinhole_forward_socket());
  cam->set_default_value(*cam->get_central_cylindrical_clip_v_min_socket());
  cam->set_default_value(*cam->get_central_cylindrical_clip_v_max_socket());
  cam->set_default_value(*cam->get_world_stereo_half_eye_distance_socket());
  xml_read_node(state, cam, node);

  cam->set_matrix(state.tfm);

  cam->need_flags_update = true;
  cam->update(state.scene);
}

/* Shader */

static float xml_native_dielectric_float(const char *start, const bool positive)
{
  char *end = nullptr;
  const float value = std::strtof(start, &end);
  if (end == start || *end != '\0' || !std::isfinite(value) || value < 0.0f ||
      (positive && value == 0.0f))
  {
    throw std::invalid_argument("Invalid native dielectric numeric parameter.");
  }
  return value;
}

static long xml_native_dielectric_int(const xml_attribute attr, const int minimum, const int maximum)
{
  const char *start = attr.value();
  char *end = nullptr;
  const long value = std::strtol(start, &end, 10);
  if (!attr || end == start || *end != '\0' || value < minimum || value > maximum) {
    throw std::invalid_argument("Invalid native dielectric integer parameter.");
  }
  return value;
}

static void xml_read_shader_graph(XMLReadState &state, Shader *shader, const xml_node graph_node)
{
  xml_read_node(state, shader, graph_node);
  if (const auto attribute = graph_node.attribute("native_specular_anisotropy")) {
    vector<string> parts;
    string_split(parts, attribute.value());
    if (parts.size() != 3) {
      throw std::invalid_argument("Native specular anisotropy requires a three-component axis.");
    }
    float length_squared = 0.0f;
    for (const auto &part : parts) {
      char *end = nullptr;
      const float component = std::strtof(part.c_str(), &end);
      if (end == part.c_str() || *end != '\0' || !std::isfinite(component)) {
        throw std::invalid_argument("Invalid native specular anisotropy component.");
      }
      length_squared += component * component;
    }
    if (!(length_squared > 0.0f && length_squared <= 1.000002f)) {
      throw std::invalid_argument("Native specular anisotropy requires amplitude in (0, 1].");
    }
  }

  unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();

  /* local state, shader nodes can't link to nodes outside the shader graph */
  XMLReader graph_reader;
  graph_reader.node_map[ustring("output")] = graph->output();

  for (xml_node node = graph_node.first_child(); node; node = node.next_sibling()) {
    ustring node_name(node.name());

    if (node_name == "connect") {
      /* connect nodes */
      vector<string> from_tokens;
      vector<string> to_tokens;

      string_split(from_tokens, node.attribute("from").value());
      string_split(to_tokens, node.attribute("to").value());

      if (from_tokens.size() == 2 && to_tokens.size() == 2) {
        const ustring from_node_name(from_tokens[0]);
        const ustring from_socket_name(from_tokens[1]);
        const ustring to_node_name(to_tokens[0]);
        const ustring to_socket_name(to_tokens[1]);

        /* find nodes and sockets */
        ShaderOutput *output = nullptr;
        ShaderInput *input = nullptr;

        if (graph_reader.node_map.contains(from_node_name)) {
          ShaderNode *fromnode = (ShaderNode *)graph_reader.node_map[from_node_name];

          for (ShaderOutput *out : fromnode->outputs) {
            if (string_iequals(out->socket_type.name.string(), from_socket_name.string())) {
              output = out;
            }
          }

          if (!output) {
            LOG_ERROR << "Unknown output socket name \"" << from_node_name << "\" on \""
                      << from_socket_name << "\".";
          }
        }
        else {
          LOG_ERROR << "Unknown shader node name \"" << from_node_name << "\"";
        }

        if (graph_reader.node_map.contains(to_node_name)) {
          ShaderNode *tonode = (ShaderNode *)graph_reader.node_map[to_node_name];

          for (ShaderInput *in : tonode->inputs) {
            if (string_iequals(in->socket_type.name.string(), to_socket_name.string())) {
              input = in;
            }
          }

          if (!input) {
            LOG_ERROR << "Unknown input socket name \"" << to_socket_name << "\" on \""
                      << to_node_name << "\"";
          }
        }
        else {
          LOG_ERROR << "Unknown shader node name \"" << to_node_name << "\"";
        }

        /* connect */
        if (output && input) {
          if (state.scene->params.shadingsystem != SHADINGSYSTEM_SVM &&
              (input == graph->output()->input("Native Specular Strength") ||
               input == graph->output()->input("Native Specular Normal") ||
               input == graph->output()->input("Native Specular Tint") ||
               input == graph->output()->input("Native Specular Smoothness") ||
               input == graph->output()->input("Native Specular Weights") ||
               input == graph->output()->input("Native Specular Anisotropy")))
          {
            throw std::invalid_argument("Mapped direct specular requires the SVM shading system.");
          }
          if (state.scene->params.shadingsystem != SHADINGSYSTEM_SVM &&
              input == graph->output()->input("Native Gather Selector"))
          {
            throw std::invalid_argument("Native gather selector requires the SVM shading system.");
          }
          graph->connect(output, input);
        }
      }
      else {
        LOG_ERROR << "Invalid from or to value for connect node.";
      }

      continue;
    }

    ShaderNode *snode = nullptr;

#ifdef WITH_OSL
    if (node_name == "osl_shader") {
      ShaderManager *manager = state.scene->shader_manager.get();

      if (manager->use_osl()) {
        std::string filepath;

        if (xml_read_string(&filepath, node, "src")) {
          if (path_is_relative(filepath)) {
            filepath = path_join(state.base, filepath);
          }

          snode = OSLShaderManager::osl_node(graph.get(), state.scene, filepath, "");

          if (!snode) {
            LOG_ERROR << "Failed to create OSL node from \"" << filepath << "\"";
            continue;
          }
        }
        else {
          LOG_ERROR << "OSL node missing \"src\" attribute.";
          continue;
        }
      }
      else {
        LOG_ERROR << "OSL node without using --shadingsys osl.";
        continue;
      }
    }
    else
#endif
    {
      /* exception for name collision */
      if (node_name == "background") {
        node_name = "background_shader";
      }

      const NodeType *node_type = NodeType::find(node_name);

      if (!node_type) {
        LOG_ERROR << "Unknown shader node \"" << node.name() << "\"";
        continue;
      }
      if (node_type->type != NodeType::SHADER) {
        LOG_ERROR << "Node type \"" << node_type->name << "\" is not a shader node";
        continue;
      }
      if (node_type->create == nullptr) {
        LOG_ERROR << "Can't create abstract node type \""
                  << "\"";
        continue;
      }

      snode = graph->create_node(node_type);
    }

    xml_read_node(graph_reader, snode, node);

    if (node_name == "aov_output") {
      if (const xml_attribute aov_attr = node.attribute("aov_name")) {
        static_cast<OutputAOVNode *>(snode)->set_name(ustring(aov_attr.value()));
      }
    }

    if (node_name == "refraction_bsdf" &&
        (node.attribute("native_dynamic_transparency") || node.attribute("native_dynamic_threshold")))
    {
      auto *refraction = static_cast<RefractionBsdfNode *>(snode);
      const float transparency = xml_native_dielectric_float(
          node.attribute("native_dynamic_transparency").value(), false);
      const float threshold = xml_native_dielectric_float(
          node.attribute("native_dynamic_threshold").value(), false);
      if (transparency > 1.0f || threshold > 1.0f || refraction->get_roughness() != 0.0f ||
          refraction->get_distribution() != CLOSURE_BSDF_MICROFACET_GGX_REFRACTION_ID ||
          state.scene->params.shadingsystem != SHADINGSYSTEM_SVM ||
          node.attribute("native_dielectric_medium") || node.attribute("native_dielectric_threshold") ||
          node.attribute("native_dielectric_transparency"))
      {
        throw std::invalid_argument("Invalid dynamic refraction importance.");
      }
      /* Fixed palettes use slots 1 through 3. The dynamic path reads the IOR from SVM. */
      refraction->set_native_dielectric_medium(4);
      refraction->set_native_dielectric_transparency(transparency);
      refraction->set_native_dielectric_threshold(threshold);
    }
    if (node_name == "refraction_bsdf" &&
        (node.attribute("native_dielectric_medium") ||
         node.attribute("native_dielectric_transparency") ||
         node.attribute("native_dielectric_threshold")))
    {
      const auto medium = xml_native_dielectric_int(node.attribute("native_dielectric_medium"), 1, 3);
      const float transparency = xml_native_dielectric_float(
          node.attribute("native_dielectric_transparency").value(), false);
      const float threshold = xml_native_dielectric_float(
          node.attribute("native_dielectric_threshold").value(), false);
      auto *refraction = static_cast<RefractionBsdfNode *>(snode);
      if (transparency > 1.0f || threshold > 1.0f || refraction->get_roughness() != 0.0f ||
          refraction->get_distribution() != CLOSURE_BSDF_MICROFACET_GGX_REFRACTION_ID ||
          state.scene->params.shadingsystem != SHADINGSYSTEM_SVM)
      {
        throw std::invalid_argument("Native dielectric requires a sharp SVM GGX refraction node.");
      }
      refraction->set_native_dielectric_medium(int(medium));
      refraction->set_native_dielectric_transparency(transparency);
      refraction->set_native_dielectric_threshold(threshold);
    }

    if (node_name == "image_texture") {
      ImageTextureNode *img = (ImageTextureNode *)snode;
      const ustring filename(path_join(state.base, img->get_filename().string()));
      img->set_filename(filename);
    }
    else if (node_name == "environment_texture") {
      EnvironmentTextureNode *env = (EnvironmentTextureNode *)snode;
      const ustring filename(path_join(state.base, env->get_filename().string()));
      env->set_filename(filename);
    }
  }

  shader->set_graph(std::move(graph));
  shader->tag_update(state.scene);
}

static void xml_read_shader(XMLReadState &state, const xml_node node)
{
  Shader *shader = state.scene->create_node<Shader>();
  xml_read_shader_graph(state, shader, node);
}

/* Background */

static void xml_read_background(XMLReadState &state, const xml_node node)
{
  if (const auto fog_film = node.attribute("native_fog_transparent_film")) {
    const string mode = fog_film.value();
    if (mode != "true" && mode != "false" && mode != "1" && mode != "0") {
      throw std::invalid_argument("Invalid native Fog transparent film setting.");
    }
    state.native_fog_transparent_film = mode == "true" || mode == "1";
  }

  /* Background Settings */
  xml_read_node(state, state.scene->background, node);

  /* Background Shader */
  Shader *shader = state.scene->default_background;
  xml_read_shader_graph(state, shader, node);
}

/* Mesh */

static Mesh *xml_add_mesh(Scene *scene, const Transform &tfm, Object *object)
{
  if (object && object->get_geometry()->is_mesh()) {
    /* Use existing object and mesh */
    object->set_tfm(tfm);
    Geometry *geometry = object->get_geometry();
    return static_cast<Mesh *>(geometry);
  }

  /* Create mesh */
  Mesh *mesh = scene->create_node<Mesh>();

  /* Create object. */
  object = scene->create_node<Object>();
  object->set_geometry(mesh);
  object->set_tfm(tfm);

  return mesh;
}

static Shader *xml_native_fog_boundary_shader(Scene *scene)
{
  /* A neutral, volume-only closure supplies boundaries for the native RGB integrator. */
  unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
  AbsorptionVolumeNode *absorption = graph->create_node<AbsorptionVolumeNode>();
  absorption->set_color(one_float3());
  absorption->set_density(1.0f);
  graph->connect(absorption->output("Volume"), graph->output()->input("Volume"));

  Shader *shader = scene->create_node<Shader>();
  shader->set_graph(std::move(graph));
  shader->tag_update(scene);
  return shader;
}

static void xml_validate_native_fog_mesh(const vector<packed_float3> &positions,
                                         const vector<int> &verts,
                                         const vector<int> &nverts)
{
  if (positions.empty()) {
    throw std::invalid_argument("Native Fog requires a closed boundary mesh.");
  }
  for (const packed_float3 &p : positions) {
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
      throw std::invalid_argument("Native Fog boundary positions must be finite.");
    }
  }
  for (const int index : verts) {
    if (index < 0 || size_t(index) >= positions.size()) {
      throw std::invalid_argument("Native Fog boundary has an invalid vertex index.");
    }
  }
  std::map<std::pair<int, int>, size_t> edges;
  vector<size_t> offsets;
  size_t offset = 0;
  for (const int count : nverts) {
    if (count < 3 || size_t(count) > verts.size() - offset) {
      throw std::invalid_argument("Native Fog boundary has an invalid face size.");
    }
    const size_t face = offsets.size();
    for (int i = 0; i < count; i++) {
      const int a = verts[offset + i];
      const int b = verts[offset + (i + 1) % count];
      if (a == b || !edges.emplace(std::pair{a, b}, face).second) {
        throw std::invalid_argument("Native Fog requires a closed boundary with consistent winding.");
      }
    }
    offsets.push_back(offset);
    offset += count;
  }
  if (offset != verts.size() || offsets.empty()) {
    throw std::invalid_argument("Native Fog requires a closed boundary mesh.");
  }

  /* Validate each shell in a local frame with double arithmetic. An inward shell must
   * not be hidden by a larger outward shell, and finite float positions may enclose
   * a volume greater than FLT_MAX. */
  vector<bool> visited(offsets.size(), false);
  vector<size_t> pending;
  for (size_t root = 0; root < offsets.size(); root++) {
    if (visited[root]) {
      continue;
    }
    const packed_float3 &origin = positions[verts[offsets[root]]];
    double six_volume = 0.0;
    pending.clear();
    pending.push_back(root);
    visited[root] = true;
    for (size_t i = 0; i < pending.size(); i++) {
      const size_t face = pending[i];
      const size_t first = offsets[face];
      const int count = nverts[face];
      for (int corner = 0; corner < count; corner++) {
        const int a = verts[first + corner];
        const int b = verts[first + (corner + 1) % count];
        const auto paired = edges.find({b, a});
        if (paired == edges.end()) {
          throw std::invalid_argument("Native Fog requires a closed boundary with consistent winding.");
        }
        if (!visited[paired->second]) {
          visited[paired->second] = true;
          pending.push_back(paired->second);
        }
      }
      const packed_float3 &a = positions[verts[first]];
      const double ax = double(a.x) - origin.x, ay = double(a.y) - origin.y,
                   az = double(a.z) - origin.z;
      for (int corner = 1; corner + 1 < count; corner++) {
        const packed_float3 &b = positions[verts[first + corner]];
        const packed_float3 &c = positions[verts[first + corner + 1]];
        const double bx = double(b.x) - origin.x, by = double(b.y) - origin.y,
                     bz = double(b.z) - origin.z;
        const double cx = double(c.x) - origin.x, cy = double(c.y) - origin.y,
                     cz = double(c.z) - origin.z;
        six_volume += ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) +
                      az * (bx * cy - by * cx);
      }
    }
    if (!std::isfinite(six_volume) || six_volume <= 0.0) {
      throw std::invalid_argument("Native Fog requires an outward-facing boundary with nonzero volume.");
    }
  }
}

static void xml_read_disc_proxy(const xml_node node,
                                vector<packed_float3> &positions,
                                vector<int> &indices,
                                vector<int> &sizes)
{
  std::istringstream points(node.attribute("P").value());
  for (int i = 0; i < 4; ++i) {
    float x, y, z;
    if (!(points >> x >> y >> z) || !std::isfinite(x) || !std::isfinite(y) ||
        !std::isfinite(z))
    {
      throw std::invalid_argument("Native disc rim proxy requires four finite vertices.");
    }
    positions.push_back(make_float3(x, y, z));
  }
  string extra;
  if (points >> extra) {
    throw std::invalid_argument("Native disc rim proxy requires four finite vertices.");
  }

  std::istringstream corners(node.attribute("verts").value());
  std::istringstream faces(node.attribute("nverts").value());
  for (const int expected : {0, 1, 2, 0, 2, 3}) {
    int index;
    if (!(corners >> index) || index != expected) {
      throw std::invalid_argument("Invalid native disc rim proxy triangles.");
    }
    indices.push_back(index);
  }
  int first, second;
  if ((corners >> extra) || !(faces >> first >> second) || first != 3 || second != 3 ||
      (faces >> extra))
  {
    throw std::invalid_argument("Invalid native disc rim proxy triangles.");
  }
  sizes = {first, second};
}

static void xml_parse_mesh_template_data(const xml_node node, XMLMeshTemplate &tmpl)
{
  if (node.attribute("subdivision")) {
    throw std::invalid_argument("Mesh templates cannot use subdivision.");
  }

  vector<int> verts;
  vector<int> nverts;
  xml_read_float3_array(tmpl.P, node, "P");
  xml_read_int_array(verts, node, "verts");
  xml_read_int_array(nverts, node, "nverts");

  if (tmpl.P.empty() || nverts.empty() || verts.empty()) {
    throw std::invalid_argument("Mesh template requires non-empty P, nverts, and verts.");
  }

  size_t corners = 0;
  size_t num_triangles = 0;
  for (const int face_corners : nverts) {
    if (face_corners < 3 || size_t(face_corners) > verts.size() - corners) {
      throw std::invalid_argument("Invalid face sizes in mesh template.");
    }
    corners += face_corners;
    num_triangles += size_t(face_corners - 2);
  }
  if (corners != verts.size()) {
    throw std::invalid_argument("Mesh template verts length does not match nverts.");
  }
  for (const int v : verts) {
    if (v < 0 || size_t(v) >= tmpl.P.size()) {
      throw std::invalid_argument("Mesh template vertex index out of range.");
    }
  }

  tmpl.triangles.resize(num_triangles * 3);
  size_t tri_index = 0;
  size_t index_offset = 0;
  for (size_t i = 0; i < nverts.size(); i++) {
    for (int j = 0; j < nverts[i] - 2; j++) {
      tmpl.triangles[tri_index * 3 + 0] = verts[index_offset];
      tmpl.triangles[tri_index * 3 + 1] = verts[index_offset + j + 1];
      tmpl.triangles[tri_index * 3 + 2] = verts[index_offset + j + 2];
      tri_index++;
    }
    index_offset += nverts[i];
  }

  vector<packed_float3> VN;
  if (xml_read_float3_array(VN, node, Attribute::standard_name(ATTR_STD_VERTEX_NORMAL))) {
    if (VN.size() != tmpl.P.size()) {
      throw std::invalid_argument("Mesh template vertex normal count must match vertex count.");
    }
    tmpl.VN.reserve(VN.size());
    for (const auto &n : VN) {
      tmpl.VN.push_back(packed_normal(n));
    }
  }

  vector<float> UV;
  if (xml_read_float_array(UV, node, "UV") ||
      xml_read_float_array(UV, node, Attribute::standard_name(ATTR_STD_UV)))
  {
    if (UV.size() != corners * 2) {
      throw std::invalid_argument("Mesh template UV count must match polygon corner count.");
    }
    tmpl.UV.reserve(num_triangles * 3);
    index_offset = 0;
    for (size_t i = 0; i < nverts.size(); i++) {
      for (int j = 0; j < nverts[i] - 2; j++) {
        const size_t v0 = index_offset;
        const size_t v1 = index_offset + j + 1;
        const size_t v2 = index_offset + j + 2;
        tmpl.UV.push_back(make_float2(UV[v0 * 2], UV[v0 * 2 + 1]));
        tmpl.UV.push_back(make_float2(UV[v1 * 2], UV[v1 * 2 + 1]));
        tmpl.UV.push_back(make_float2(UV[v2 * 2], UV[v2 * 2 + 1]));
      }
      index_offset += nverts[i];
    }
  }

  vector<float> T;
  if (xml_read_float_array(T, node, Attribute::standard_name(ATTR_STD_UV_TANGENT))) {
    if (T.size() != corners * 3) {
      throw std::invalid_argument("Mesh template tangent count must match polygon corner count.");
    }
    tmpl.T.reserve(num_triangles * 3);
    index_offset = 0;
    for (size_t i = 0; i < nverts.size(); i++) {
      for (int j = 0; j < nverts[i] - 2; j++) {
        const size_t v0 = index_offset;
        const size_t v1 = index_offset + j + 1;
        const size_t v2 = index_offset + j + 2;
        tmpl.T.push_back(make_float3(T[v0 * 3], T[v0 * 3 + 1], T[v0 * 3 + 2]));
        tmpl.T.push_back(make_float3(T[v1 * 3], T[v1 * 3 + 1], T[v1 * 3 + 2]));
        tmpl.T.push_back(make_float3(T[v2 * 3], T[v2 * 3 + 1], T[v2 * 3 + 2]));
      }
      index_offset += nverts[i];
    }
  }

  vector<float> TS;
  if (xml_read_float_array(TS, node, Attribute::standard_name(ATTR_STD_UV_TANGENT_SIGN))) {
    if (TS.size() != corners) {
      throw std::invalid_argument(
          "Mesh template tangent sign count must match polygon corner count.");
    }
    tmpl.TS.reserve(num_triangles * 3);
    index_offset = 0;
    for (size_t i = 0; i < nverts.size(); i++) {
      for (int j = 0; j < nverts[i] - 2; j++) {
        tmpl.TS.push_back(TS[index_offset]);
        tmpl.TS.push_back(TS[index_offset + j + 1]);
        tmpl.TS.push_back(TS[index_offset + j + 2]);
      }
      index_offset += nverts[i];
    }
  }

  constexpr const char *bump_tangent_names[] = {"native_bump_tangent_u", "native_bump_tangent_v"};
  const xml_attribute bump_tangent_attrs[] = {node.attribute(bump_tangent_names[0]),
                                              node.attribute(bump_tangent_names[1])};
  if (bump_tangent_attrs[0] || bump_tangent_attrs[1]) {
    if (!bump_tangent_attrs[0] || !bump_tangent_attrs[1]) {
      throw std::invalid_argument(
          "Native bump tangents require two float3 arrays on nonsubdivided polygon corners.");
    }
    vector<float> bump_tangents[2];
    for (int axis = 0; axis < 2; ++axis) {
      vector<string> tokens;
      string_split(tokens, bump_tangent_attrs[axis].value());
      if (tokens.size() % 3 != 0 || tokens.size() / 3 != corners) {
        throw std::invalid_argument(
            "Native bump tangents require one float3 entry per polygon corner.");
      }
      bump_tangents[axis].reserve(tokens.size());
      for (const string &token : tokens) {
        const char *start = token.c_str();
        char *end = nullptr;
        const float value = std::strtof(start, &end);
        if (end == start || *end != '\0' || !std::isfinite(value)) {
          throw std::invalid_argument("Invalid float in native bump tangents.");
        }
        bump_tangents[axis].push_back(value);
      }
    }
    for (int axis = 0; axis < 2; ++axis) {
      const vector<float> &src = bump_tangents[axis];
      tmpl.bump_tangents[axis].reserve(num_triangles * 3);
      size_t corner_offset = 0;
      for (const int face_corners : nverts) {
        for (int j = 1; j + 1 < face_corners; ++j) {
          for (const size_t corner : {corner_offset, corner_offset + j, corner_offset + j + 1}) {
            tmpl.bump_tangents[axis].push_back(
                make_float3(src[3 * corner], src[3 * corner + 1], src[3 * corner + 2]));
          }
        }
        corner_offset += face_corners;
      }
    }
    tmpl.has_bump_tangents = true;
  }
}

static void xml_populate_mesh_from_template(
    Scene *scene, Mesh *mesh, const XMLMeshTemplate &tmpl, const bool smooth, const int shader)
{
  mesh->resize_mesh(tmpl.P.size(), tmpl.triangles.size() / 3);
  std::copy_n(tmpl.P.data(), tmpl.P.size(), mesh->get_position_for_write());
  std::ranges::copy(tmpl.triangles, mesh->get_triangles().data());
  std::ranges::fill(mesh->get_smooth(), smooth);
  std::ranges::fill(mesh->get_shader(), shader);

  mesh->tag_triangles_modified();
  mesh->tag_shader_modified();
  mesh->tag_smooth_modified();

  if (!tmpl.VN.empty()) {
    Attribute *attr = mesh->attributes.add(ATTR_STD_VERTEX_NORMAL);
    std::ranges::copy(tmpl.VN, attr->data_for_write<packed_normal>());
  }
  if (!tmpl.UV.empty()) {
    Attribute *attr = mesh->attributes.add(ATTR_STD_UV);
    std::ranges::copy(tmpl.UV, attr->data_for_write<float2>());
  }
  if (!tmpl.T.empty()) {
    Attribute *attr = mesh->attributes.add(ATTR_STD_UV_TANGENT);
    std::ranges::copy(tmpl.T, attr->data_for_write<packed_float3>());
  }
  if (!tmpl.TS.empty()) {
    Attribute *attr = mesh->attributes.add(ATTR_STD_UV_TANGENT_SIGN);
    std::ranges::copy(tmpl.TS, attr->data_for_write<float>());
  }
  if (tmpl.has_bump_tangents) {
    constexpr const char *bump_tangent_names[] = {"native_bump_tangent_u",
                                                  "native_bump_tangent_v"};
    for (int axis = 0; axis < 2; ++axis) {
      Attribute *attr = mesh->attributes.add(
          ustring(bump_tangent_names[axis]), TypeVector, ATTR_ELEMENT_CORNER);
      std::ranges::copy(tmpl.bump_tangents[axis], attr->data_for_write<packed_float3>());
    }
  }
  if (mesh->need_attribute(scene, ATTR_STD_GENERATED)) {
    Attribute *attr = mesh->attributes.add(ATTR_STD_GENERATED);
    std::copy_n(mesh->get_position(), mesh->num_verts(), attr->data_for_write<packed_float3>());
  }
}

static constexpr uint32_t kBinaryMeshMagic = 0x314D4243u; /* 'CBM1' little-endian */
static constexpr uint32_t kBinaryMeshVersion = 1u;
static constexpr uint32_t kBinaryKindMesh = 1u;
static constexpr uint32_t kBinaryKindStrands = 2u;

static constexpr uint32_t kBinaryMeshFlagVN = 1u << 0;
static constexpr uint32_t kBinaryMeshFlagUV = 1u << 1;
static constexpr uint32_t kBinaryMeshFlagBumpTangents = 1u << 2;
static constexpr uint32_t kBinaryMeshFlagTangent = 1u << 3;

static constexpr uint32_t kBinaryStrandFlagUV = 1u << 0;
static constexpr uint32_t kBinaryStrandFlagUVRadius = 1u << 1;
static constexpr uint32_t kBinaryStrandFlagUVOrientation = 1u << 2;

static bool xml_has_binary_mesh_attrs(const xml_node node)
{
  return node.attribute("binary_file") || node.attribute("binary_offset");
}

static const vector<uint8_t> &xml_load_binary_mesh_file(const XMLReadState &state,
                                                        const xml_node node,
                                                        uint64_t &out_offset)
{
  const xml_attribute file_attr = node.attribute("binary_file");
  const xml_attribute offset_attr = node.attribute("binary_offset");
  if (!file_attr || !offset_attr) {
    throw std::invalid_argument("Binary mesh requires both binary_file and binary_offset.");
  }
  const string filename = file_attr.value();
  if (filename.empty()) {
    throw std::invalid_argument("Binary mesh binary_file must be non-empty.");
  }
  const char *offset_str = offset_attr.value();
  if (!offset_str || *offset_str == '\0' || !std::isdigit(static_cast<unsigned char>(*offset_str))) {
    throw std::invalid_argument("Invalid binary mesh offset.");
  }
  char *end = nullptr;
  errno = 0;
  const unsigned long long parsed_offset = std::strtoull(offset_str, &end, 10);
  if (errno != 0 || end == offset_str || *end != '\0' || parsed_offset < 8u ||
      (parsed_offset % 8u) != 0u)
  {
    throw std::invalid_argument("Binary mesh offset must be an 8-byte aligned integer >= 8.");
  }
  out_offset = static_cast<uint64_t>(parsed_offset);

  const string full_path = path_join(state.base, filename);
  auto it = state.binary_mesh_files.find(full_path);
  if (it != state.binary_mesh_files.end()) {
    return it->second;
  }
  std::ifstream stream(full_path, std::ios::binary | std::ios::ate);
  if (!stream) {
    throw std::invalid_argument("Could not open binary mesh file: " + filename);
  }
  const std::streampos file_size = stream.tellg();
  if (file_size < 8) {
    throw std::invalid_argument("Binary mesh file is truncated: " + filename);
  }
  vector<uint8_t> bytes(static_cast<size_t>(file_size));
  stream.seekg(0, std::ios::beg);
  if (!stream.read(reinterpret_cast<char *>(bytes.data()), file_size)) {
    throw std::invalid_argument("Could not read binary mesh file: " + filename);
  }
  uint32_t magic = 0;
  uint32_t version = 0;
  std::memcpy(&magic, bytes.data(), sizeof(magic));
  std::memcpy(&version, bytes.data() + 4, sizeof(version));
  if (magic != kBinaryMeshMagic || version != kBinaryMeshVersion) {
    throw std::invalid_argument("Invalid binary mesh file header: " + filename);
  }
  return state.binary_mesh_files.emplace(full_path, std::move(bytes)).first->second;
}

static const uint8_t *xml_binary_slice(const vector<uint8_t> &bytes,
                                       uint64_t &cursor,
                                       const uint64_t count,
                                       const uint64_t elem_size)
{
  if (elem_size != 0 && count > (std::numeric_limits<uint64_t>::max() / elem_size)) {
    throw std::invalid_argument("Binary mesh array size overflow.");
  }
  const uint64_t size = count * elem_size;
  if (cursor > bytes.size() || size > bytes.size() - cursor) {
    throw std::invalid_argument("Binary mesh record extends past end of file.");
  }
  const uint8_t *ptr = bytes.data() + cursor;
  cursor += size;
  return ptr;
}

static void xml_read_binary_mesh_template_data(const XMLReadState &state,
                                               const xml_node node,
                                               XMLMeshTemplate &tmpl)
{
  const char *inline_attrs[] = {"P",
                                "verts",
                                "nverts",
                                "N",
                                "UV",
                                "uv",
                                "T",
                                "TS",
                                Attribute::standard_name(ATTR_STD_UV_TANGENT),
                                Attribute::standard_name(ATTR_STD_UV_TANGENT_SIGN),
                                "subdivision",
                                "native_bump_tangent_u",
                                "native_bump_tangent_v"};
  for (const char *attr : inline_attrs) {
    if (node.attribute(attr)) {
      throw std::invalid_argument("Binary mesh cannot also specify inline geometry attributes.");
    }
  }
  uint64_t cursor = 0;
  const vector<uint8_t> &bytes = xml_load_binary_mesh_file(state, node, cursor);
  uint32_t header[5] = {};
  const uint8_t *hdr_ptr = xml_binary_slice(bytes, cursor, 5, sizeof(uint32_t));
  std::memcpy(header, hdr_ptr, sizeof(header));
  if (header[0] != kBinaryMeshMagic || header[1] != kBinaryKindMesh) {
    throw std::invalid_argument("Invalid binary mesh record header.");
  }
  const uint64_t num_verts = header[2];
  const uint64_t num_triangles = header[3];
  const uint32_t flags = header[4];
  const uint32_t known_flags = kBinaryMeshFlagVN | kBinaryMeshFlagUV |
                               kBinaryMeshFlagBumpTangents | kBinaryMeshFlagTangent;
  if ((flags & ~known_flags) != 0 || num_verts == 0 || num_triangles == 0 ||
      num_verts > static_cast<uint64_t>(std::numeric_limits<int>::max()) ||
      num_triangles > static_cast<uint64_t>(std::numeric_limits<int>::max() / 3))
  {
    throw std::invalid_argument("Invalid binary mesh dimensions or flags.");
  }

  const uint8_t *p_ptr = xml_binary_slice(bytes, cursor, num_verts * 3, sizeof(float));
  const uint8_t *t_ptr = xml_binary_slice(bytes, cursor, num_triangles * 3, sizeof(int32_t));
  tmpl.P.resize(num_verts);
  for (size_t i = 0; i < num_verts; ++i) {
    float xyz[3];
    std::memcpy(xyz, p_ptr + i * 3 * sizeof(float), sizeof(xyz));
    if (!std::isfinite(xyz[0]) || !std::isfinite(xyz[1]) || !std::isfinite(xyz[2])) {
      throw std::invalid_argument("Non-finite vertex position in binary mesh.");
    }
    tmpl.P[i] = make_float3(xyz[0], xyz[1], xyz[2]);
  }
  tmpl.triangles.resize(num_triangles * 3);
  std::memcpy(tmpl.triangles.data(), t_ptr, num_triangles * 3 * sizeof(int32_t));
  for (const int idx : tmpl.triangles) {
    if (idx < 0 || static_cast<uint64_t>(idx) >= num_verts) {
      throw std::invalid_argument("Out-of-range triangle index in binary mesh.");
    }
  }
  if (flags & kBinaryMeshFlagVN) {
    const uint8_t *vn_ptr = xml_binary_slice(bytes, cursor, num_verts * 3, sizeof(float));
    tmpl.VN.resize(num_verts);
    for (size_t i = 0; i < num_verts; ++i) {
      float n[3];
      std::memcpy(n, vn_ptr + i * 3 * sizeof(float), sizeof(n));
      if (!std::isfinite(n[0]) || !std::isfinite(n[1]) || !std::isfinite(n[2])) {
        throw std::invalid_argument("Non-finite vertex normal in binary mesh.");
      }
      tmpl.VN[i] = packed_normal(make_float3(n[0], n[1], n[2]));
    }
  }
  if (flags & kBinaryMeshFlagUV) {
    const uint8_t *uv_ptr = xml_binary_slice(bytes, cursor, num_triangles * 3 * 2, sizeof(float));
    tmpl.UV.resize(num_triangles * 3);
    for (size_t i = 0; i < num_triangles * 3; ++i) {
      float uv[2];
      std::memcpy(uv, uv_ptr + i * 2 * sizeof(float), sizeof(uv));
      if (!std::isfinite(uv[0]) || !std::isfinite(uv[1])) {
        throw std::invalid_argument("Non-finite UV coordinate in binary mesh.");
      }
      tmpl.UV[i] = make_float2(uv[0], uv[1]);
    }
  }
  if (flags & kBinaryMeshFlagBumpTangents) {
    for (int axis = 0; axis < 2; ++axis) {
      const uint8_t *bt_ptr = xml_binary_slice(bytes, cursor, num_triangles * 3 * 3, sizeof(float));
      tmpl.bump_tangents[axis].resize(num_triangles * 3);
      for (size_t i = 0; i < num_triangles * 3; ++i) {
        float tv[3];
        std::memcpy(tv, bt_ptr + i * 3 * sizeof(float), sizeof(tv));
        if (!std::isfinite(tv[0]) || !std::isfinite(tv[1]) || !std::isfinite(tv[2])) {
          throw std::invalid_argument("Non-finite bump tangent in binary mesh.");
        }
        tmpl.bump_tangents[axis][i] = make_float3(tv[0], tv[1], tv[2]);
      }
    }
    tmpl.has_bump_tangents = true;
  }
  if (flags & kBinaryMeshFlagTangent) {
    const uint8_t *tan_ptr = xml_binary_slice(bytes, cursor, num_triangles * 3 * 3, sizeof(float));
    const uint8_t *sign_ptr = xml_binary_slice(bytes, cursor, num_triangles * 3, sizeof(float));
    tmpl.T.resize(num_triangles * 3);
    tmpl.TS.resize(num_triangles * 3);
    for (size_t i = 0; i < num_triangles * 3; ++i) {
      float tv[3];
      std::memcpy(tv, tan_ptr + i * 3 * sizeof(float), sizeof(tv));
      if (!std::isfinite(tv[0]) || !std::isfinite(tv[1]) || !std::isfinite(tv[2])) {
        throw std::invalid_argument("Non-finite UV tangent in binary mesh.");
      }
      tmpl.T[i] = make_float3(tv[0], tv[1], tv[2]);
    }
    std::memcpy(tmpl.TS.data(), sign_ptr, num_triangles * 3 * sizeof(float));
    for (const float s : tmpl.TS) {
      if (!std::isfinite(s)) {
        throw std::invalid_argument("Non-finite UV tangent sign in binary mesh.");
      }
    }
  }
}

static void xml_read_mesh_template(const XMLReadState &state, const xml_node node)
{
  if (state.object) {
    throw std::invalid_argument("Mesh templates cannot be nested inside an object.");
  }
  if (node.first_child()) {
    throw std::invalid_argument("Mesh templates cannot have child nodes.");
  }
  string name;
  if (!xml_read_string(&name, node, "name") || name.empty()) {
    throw std::invalid_argument("Mesh template requires a non-empty name.");
  }
  if (state.mesh_templates.find(name) != state.mesh_templates.end()) {
    throw std::invalid_argument("Duplicate mesh template name.");
  }
  XMLMeshTemplate tmpl;
  if (xml_has_binary_mesh_attrs(node)) {
    xml_read_binary_mesh_template_data(state, node, tmpl);
  }
  else {
    xml_parse_mesh_template_data(node, tmpl);
  }
  state.mesh_templates.emplace(std::move(name), std::move(tmpl));
}

static void xml_read_mesh(const XMLReadState &state, const xml_node node)
{
  if (state.object && state.object->is_native_plane) {
    throw std::invalid_argument("An analytic plane object cannot also contain a mesh.");
  }
  if (state.object && state.object->get_geometry()->is_pointcloud()) {
    throw std::invalid_argument("A sphere object cannot also contain a mesh.");
  }
  if (state.object && state.object->get_geometry()->is_hair()) {
    throw std::invalid_argument("A strand object cannot also contain a mesh.");
  }
  if (const xml_attribute ref_attr = node.attribute("ref")) {
    if (node.first_child() || !state.shader) {
      throw std::invalid_argument("Instanced mesh requires a surface shader and no child nodes.");
    }
    const char *inline_attrs[] = {"P",
                                  "verts",
                                  "nverts",
                                  "N",
                                  "UV",
                                  "uv",
                                  "T",
                                  "TS",
                                  Attribute::standard_name(ATTR_STD_UV_TANGENT),
                                  Attribute::standard_name(ATTR_STD_UV_TANGENT_SIGN),
                                  "subdivision",
                                  "native_bump_tangent_u",
                                  "native_bump_tangent_v",
                                  "binary_file",
                                  "binary_offset"};
    for (const char *attr : inline_attrs) {
      if (node.attribute(attr)) {
        throw std::invalid_argument(
            "Instanced mesh reference cannot also specify inline geometry attributes.");
      }
    }
    if (state.object &&
        (state.object->get_native_fog_density() >= 0.0f || state.object->native_cap ||
         (state.object->native_disc && state.object->native_disc->inner_radius_squared >= 0.0f)))
    {
      throw std::invalid_argument(
          "Instanced mesh reference cannot be used for native fog, cap, or disc rim objects.");
    }
    const string ref_name = ref_attr.value();
    const auto tmpl_it = state.mesh_templates.find(ref_name);
    if (tmpl_it == state.mesh_templates.end()) {
      throw std::invalid_argument("Unknown mesh template reference.");
    }
    const auto key = std::make_tuple(ref_name, state.shader, state.smooth);
    Mesh *mesh = nullptr;
    const auto mesh_it = state.instanced_meshes.find(key);
    if (mesh_it != state.instanced_meshes.end()) {
      mesh = mesh_it->second;
    }
    else {
      mesh = state.scene->create_node<Mesh>();
      array<Node *> used_shaders;
      used_shaders.push_back_slow(state.shader);
      mesh->set_used_shaders(used_shaders);
      xml_populate_mesh_from_template(state.scene, mesh, tmpl_it->second, state.smooth, 0);
      state.instanced_meshes.emplace(key, mesh);
      state.instanced_mesh_set.insert(mesh);
    }
    if (state.object) {
      Geometry *placeholder = state.object->get_geometry();
      if (!placeholder || !placeholder->is_mesh() || !placeholder->get_used_shaders().empty()) {
        throw std::invalid_argument("Instanced mesh object placeholder must be an unused mesh.");
      }
      state.object->set_geometry(mesh);
      state.object->set_tfm(state.tfm);
      state.scene->delete_node(placeholder);
    }
    else {
      Object *object = state.scene->create_node<Object>();
      object->set_geometry(mesh);
      object->set_tfm(state.tfm);
    }
    return;
  }
  /* add mesh */
  if (state.object && state.object->get_geometry() && state.object->get_geometry()->is_mesh() &&
      state.instanced_mesh_set.count(static_cast<Mesh *>(state.object->get_geometry())))
  {
    throw std::invalid_argument(
        "Cannot mix inline mesh geometry with an instanced mesh object.");
  }
  Mesh *mesh = xml_add_mesh(state.scene, state.tfm, state.object);
  array<Node *> used_shaders = mesh->get_used_shaders();
  const bool disc_rim = state.object && state.object->native_disc &&
                        state.object->native_disc->inner_radius_squared >= 0.0f;
  if (disc_rim && (!(state.tfm == transform_identity()) || !used_shaders.empty())) {
    throw std::invalid_argument("Native disc rim requires one untransformed proxy mesh.");
  }
  const bool native_fog = state.object && state.object->get_native_fog_density() >= 0.0f;
  if (native_fog && (state.shader != state.scene->default_surface || !used_shaders.empty())) {
    throw std::invalid_argument("Native Fog takes one boundary mesh with no assigned shader.");
  }
  used_shaders.push_back_slow(native_fog ? xml_native_fog_boundary_shader(state.scene) :
                                         state.shader);
  mesh->set_used_shaders(used_shaders);

  /* read state */
  const int shader = 0;
  const bool smooth = state.smooth;

  if (xml_has_binary_mesh_attrs(node)) {
    XMLMeshTemplate tmpl;
    xml_read_binary_mesh_template_data(state, node, tmpl);
    if (disc_rim) {
      const vector<int> expected = {0, 1, 2, 0, 2, 3};
      if (tmpl.P.size() != 4 || tmpl.triangles != expected) {
        throw std::invalid_argument("Invalid native disc rim proxy triangles.");
      }
    }
    if (native_fog) {
      const float3 a = transform_get_column(&state.tfm, 0);
      const float3 b = transform_get_column(&state.tfm, 1);
      const float3 c = transform_get_column(&state.tfm, 2);
      const float determinant = dot(a, cross(b, c));
      if (!std::isfinite(determinant) || determinant <= 0.0f) {
        throw std::invalid_argument(
            "Native Fog requires a non-subdivided, non-mirrored boundary mesh.");
      }
      vector<int> nverts(tmpl.triangles.size() / 3, 3);
      xml_validate_native_fog_mesh(tmpl.P, tmpl.triangles, nverts);
    }
    xml_populate_mesh_from_template(state.scene, mesh, tmpl, smooth, shader);
    return;
  }

  /* read vertices and polygons */
  vector<packed_float3> P;
  vector<packed_float3> VN; /* Vertex normals */
  vector<float> UV;
  vector<float> T;  /* UV tangents */
  vector<float> TS; /* UV tangent signs */
  vector<int> verts;
  vector<int> nverts;

  if (disc_rim) {
    xml_read_disc_proxy(node, P, verts, nverts);
  }
  else {
    xml_read_float3_array(P, node, "P");
    xml_read_int_array(verts, node, "verts");
    xml_read_int_array(nverts, node, "nverts");
  }

  if (xml_equal_string(node, "subdivision", "catmull-clark")) {
    mesh->set_subdivision_type(Mesh::SUBDIVISION_CATMULL_CLARK);
  }
  else if (xml_equal_string(node, "subdivision", "linear")) {
    mesh->set_subdivision_type(Mesh::SUBDIVISION_LINEAR);
  }
  if (disc_rim && mesh->get_subdivision_type() != Mesh::SUBDIVISION_NONE) {
    throw std::invalid_argument("Native disc rim proxy cannot use subdivision.");
  }

  if (native_fog) {
    const float3 a = transform_get_column(&state.tfm, 0);
    const float3 b = transform_get_column(&state.tfm, 1);
    const float3 c = transform_get_column(&state.tfm, 2);
    const float determinant = dot(a, cross(b, c));
    if (mesh->get_subdivision_type() != Mesh::SUBDIVISION_NONE ||
        !std::isfinite(determinant) || determinant <= 0.0f)
    {
      throw std::invalid_argument("Native Fog requires a non-subdivided, non-mirrored boundary mesh.");
    }
    xml_validate_native_fog_mesh(P, verts, nverts);
  }

  constexpr const char *bump_tangent_names[] = {"native_bump_tangent_u", "native_bump_tangent_v"};
  const xml_attribute bump_tangent_attrs[] = {node.attribute(bump_tangent_names[0]),
                                             node.attribute(bump_tangent_names[1])};
  vector<float> bump_tangents[2];
  const bool has_bump_tangents = bump_tangent_attrs[0] || bump_tangent_attrs[1];
  if (has_bump_tangents) {
    size_t corners = 0;
    for (const int face_corners : nverts) {
      if (face_corners < 3 || size_t(face_corners) > verts.size() - corners) {
        throw std::invalid_argument("Invalid face sizes for native bump tangents.");
      }
      corners += face_corners;
    }
    if (!bump_tangent_attrs[0] || !bump_tangent_attrs[1] || corners == 0 ||
        corners != verts.size() || mesh->get_subdivision_type() != Mesh::SUBDIVISION_NONE)
    {
      throw std::invalid_argument(
          "Native bump tangents require two float3 arrays on nonsubdivided polygon corners.");
    }

    for (int axis = 0; axis < 2; ++axis) {
      vector<string> tokens;
      string_split(tokens, bump_tangent_attrs[axis].value());
      if (tokens.size() % 3 != 0 || tokens.size() / 3 != corners) {
        throw std::invalid_argument(
            "Native bump tangents require one float3 entry per polygon corner.");
      }
      bump_tangents[axis].reserve(tokens.size());
      for (const string &token : tokens) {
        const char *start = token.c_str();
        char *end = nullptr;
        const float value = std::strtof(start, &end);
        if (end == start || *end != '\0' || !std::isfinite(value)) {
          throw std::invalid_argument("Invalid float in native bump tangents.");
        }
        bump_tangents[axis].push_back(value);
      }
    }
  }

  if (mesh->get_subdivision_type() == Mesh::SUBDIVISION_NONE) {
    /* create vertices */

    size_t num_triangles = 0;
    for (size_t i = 0; i < nverts.size(); i++) {
      num_triangles += nverts[i] - 2;
    }
    mesh->resize_mesh(P.size(), num_triangles);
    std::copy_n(P.data(), P.size(), mesh->get_position_for_write());

    int *triangles = mesh->get_triangles().data();

    /* create triangles */
    int tri_index = 0;
    int index_offset = 0;

    for (size_t i = 0; i < nverts.size(); i++) {
      for (int j = 0; j < nverts[i] - 2; j++) {
        const int v0 = verts[index_offset];
        const int v1 = verts[index_offset + j + 1];
        const int v2 = verts[index_offset + j + 2];

        assert(v0 < (int)P.size());
        assert(v1 < (int)P.size());
        assert(v2 < (int)P.size());

        triangles[tri_index * 3 + 0] = v0;
        triangles[tri_index * 3 + 1] = v1;
        triangles[tri_index * 3 + 2] = v2;
        tri_index++;
      }

      index_offset += nverts[i];
    }
    std::ranges::fill(mesh->get_smooth(), smooth);
    std::ranges::fill(mesh->get_shader(), shader);

    mesh->tag_triangles_modified();
    mesh->tag_shader_modified();
    mesh->tag_smooth_modified();

    /* Vertex normals */
    if (xml_read_float3_array(VN, node, Attribute::standard_name(ATTR_STD_VERTEX_NORMAL))) {
      Attribute *attr = mesh->attributes.add(ATTR_STD_VERTEX_NORMAL);
      packed_normal *fdata = attr->data_for_write<packed_normal>();

      /* Loop over the normals */
      for (auto n : VN) {
        fdata[0] = packed_normal(n);
        fdata++;
      }
    }

    /* UV map */
    if (xml_read_float_array(UV, node, "UV") ||
        xml_read_float_array(UV, node, Attribute::standard_name(ATTR_STD_UV)))
    {
      Attribute *attr = mesh->attributes.add(ATTR_STD_UV);
      float2 *fdata = attr->data_for_write<float2>();

      /* Loop over the triangles */
      index_offset = 0;
      for (size_t i = 0; i < nverts.size(); i++) {
        for (int j = 0; j < nverts[i] - 2; j++) {
          const int v0 = index_offset;
          const int v1 = index_offset + j + 1;
          const int v2 = index_offset + j + 2;

          assert(v0 * 2 + 1 < (int)UV.size());
          assert(v1 * 2 + 1 < (int)UV.size());
          assert(v2 * 2 + 1 < (int)UV.size());

          fdata[0] = make_float2(UV[v0 * 2], UV[v0 * 2 + 1]);
          fdata[1] = make_float2(UV[v1 * 2], UV[v1 * 2 + 1]);
          fdata[2] = make_float2(UV[v2 * 2], UV[v2 * 2 + 1]);
          fdata += 3;
        }

        index_offset += nverts[i];
      }
    }

    /* Tangents */
    if (xml_read_float_array(T, node, Attribute::standard_name(ATTR_STD_UV_TANGENT))) {
      Attribute *attr = mesh->attributes.add(ATTR_STD_UV_TANGENT);
      packed_float3 *fdata = attr->data_for_write<packed_float3>();

      /* Loop over the triangles */
      index_offset = 0;
      for (size_t i = 0; i < nverts.size(); i++) {
        for (int j = 0; j < nverts[i] - 2; j++) {
          const int v0 = index_offset;
          const int v1 = index_offset + j + 1;
          const int v2 = index_offset + j + 2;

          assert(v0 * 3 + 2 < (int)T.size());
          assert(v1 * 3 + 2 < (int)T.size());
          assert(v2 * 3 + 2 < (int)T.size());

          fdata[0] = make_float3(T[v0 * 3], T[v0 * 3 + 1], T[v0 * 3 + 2]);
          fdata[1] = make_float3(T[v1 * 3], T[v1 * 3 + 1], T[v1 * 3 + 2]);
          fdata[2] = make_float3(T[v2 * 3], T[v2 * 3 + 1], T[v2 * 3 + 2]);
          fdata += 3;
        }
        index_offset += nverts[i];
      }
    }

    /* Tangent signs */
    if (xml_read_float_array(TS, node, Attribute::standard_name(ATTR_STD_UV_TANGENT_SIGN))) {
      Attribute *attr = mesh->attributes.add(ATTR_STD_UV_TANGENT_SIGN);
      float *fdata = attr->data_for_write<float>();

      /* Loop over the triangles */
      index_offset = 0;
      for (size_t i = 0; i < nverts.size(); i++) {
        for (int j = 0; j < nverts[i] - 2; j++) {
          const int v0 = index_offset;
          const int v1 = index_offset + j + 1;
          const int v2 = index_offset + j + 2;

          assert(v0 < (int)TS.size());
          assert(v1 < (int)TS.size());
          assert(v2 < (int)TS.size());

          fdata[0] = TS[v0];
          fdata[1] = TS[v1];
          fdata[2] = TS[v2];
          fdata += 3;
        }
        index_offset += nverts[i];
      }
    }

    if (has_bump_tangents) {
      for (int axis = 0; axis < 2; ++axis) {
        Attribute *attr = mesh->attributes.add(
            ustring(bump_tangent_names[axis]), TypeVector, ATTR_ELEMENT_CORNER);
        packed_float3 *dst = attr->data_for_write<packed_float3>();
        const vector<float> &src = bump_tangents[axis];
        size_t corner_offset = 0;
        for (const int face_corners : nverts) {
          for (int j = 1; j + 1 < face_corners; ++j) {
            for (const size_t corner : {corner_offset, corner_offset + j, corner_offset + j + 1}) {
              *dst++ = make_float3(src[3 * corner], src[3 * corner + 1], src[3 * corner + 2]);
            }
          }
          corner_offset += face_corners;
        }
      }
    }
  }
  else {
    /* create vertices */
    mesh->resize_mesh(P.size(), 0);

    size_t num_corners = 0;
    for (size_t i = 0; i < nverts.size(); i++) {
      num_corners += nverts[i];
    }
    mesh->resize_subd_faces(nverts.size(), num_corners);

    Attribute *subd_attr_P = mesh->subd_attributes.add(ATTR_STD_POSITION);
    subd_attr_P->resize(P.size());
    std::copy_n(P.data(), P.size(), subd_attr_P->data_for_write<packed_float3>());

    int *subd_start_corner = mesh->get_subd_start_corner().data();
    int *subd_num_corners = mesh->get_subd_num_corners().data();
    int *subd_ptex_offset = mesh->get_subd_ptex_offset().data();
    int *subd_face_corners = mesh->get_subd_face_corners().data();

    std::ranges::fill(mesh->get_subd_shader(), shader);
    std::ranges::fill(mesh->get_subd_smooth(), smooth);

    std::ranges::copy(verts, subd_face_corners);

    /* create subd_faces */
    int corner_index = 0;
    int ptex_offset = 0;

    for (size_t i = 0; i < nverts.size(); i++) {
      subd_start_corner[i] = corner_index;
      subd_num_corners[i] = nverts[i];
      corner_index += nverts[i];

      subd_ptex_offset[i] = ptex_offset;
      const int num_ptex = (nverts[i] == 4) ? 1 : nverts[i];
      ptex_offset += num_ptex;
    }

    mesh->tag_subd_face_corners_modified();
    mesh->tag_subd_start_corner_modified();
    mesh->tag_subd_num_corners_modified();
    mesh->tag_subd_shader_modified();
    mesh->tag_subd_smooth_modified();
    mesh->tag_subd_ptex_offset_modified();

    /* UV map */
    if (xml_read_float_array(UV, node, "UV") ||
        xml_read_float_array(UV, node, Attribute::standard_name(ATTR_STD_UV)))
    {
      Attribute *attr = mesh->subd_attributes.add(ATTR_STD_UV);
      packed_float3 *fdata = attr->data_for_write<packed_float3>();

      int index_offset = 0;
      for (size_t i = 0; i < nverts.size(); i++) {
        for (int j = 0; j < nverts[i]; j++) {
          *(fdata++) = make_float3(UV[index_offset++]);
        }
      }
    }

    /* setup subd params */
    float dicing_rate = state.dicing_rate;
    xml_read_float(&dicing_rate, node, "dicing_rate");
    dicing_rate = std::max(0.1f, dicing_rate);

    mesh->set_subd_dicing_rate(dicing_rate);
    mesh->set_subd_objecttoworld(state.tfm);
  }

  /* we don't yet support arbitrary attributes, for now add vertex
   * coordinates as generated coordinates if requested */
  if (mesh->need_attribute(state.scene, ATTR_STD_GENERATED)) {
    Attribute *attr = mesh->attributes.add(ATTR_STD_GENERATED);
    std::copy_n(mesh->get_position(), mesh->num_verts(), attr->data_for_write<packed_float3>());
  }
}

static void xml_read_sphere(const XMLReadState &state, const xml_node node)
{
  if (!(state.tfm == transform_identity())) {
    throw std::invalid_argument("Specify sphere position and radius in world space.");
  }
  if (!state.shader || state.shader->graph->output()->input("Volume")->link ||
      node.first_child())
  {
    throw std::invalid_argument("A sphere requires a surface shader and no child nodes.");
  }
  const auto finite = [](const string &text) {
    const char *start = text.c_str();
    char *end = nullptr;
    const float value = std::strtof(start, &end);
    if (end == start || *end != '\0' || !std::isfinite(value)) {
      throw std::invalid_argument("Sphere parameters must be finite numbers.");
    }
    return value;
  };
  vector<string> position;
  string_split(position, node.attribute("P").value());
  if (position.size() != 3) {
    throw std::invalid_argument("A sphere requires three position coordinates.");
  }
  const float3 center = make_float3(finite(position[0]), finite(position[1]), finite(position[2]));
  const float radius = finite(node.attribute("radius").value());
  if (radius < 0x1p-63f || radius > 0x1.fffffep63f) {
    throw std::invalid_argument("A sphere requires a positive radius with a representable square.");
  }

  Scene *scene = state.scene;
  Object *object = state.object;
  Geometry *placeholder = object ? object->get_geometry() : nullptr;
  if (object && (!placeholder || !placeholder->is_mesh() || object->is_native_plane ||
                 object->get_native_fog_density() >= 0.0f ||
                 !placeholder->get_used_shaders().empty()))
  {
    throw std::invalid_argument("A sphere requires its own surface object.");
  }

  PointCloud *points = scene->create_node<PointCloud>();
  points->resize(1);
  points->get_position_for_write()[0] = center;
  points->get_radius_for_write()[0] = radius;
  array<int> shader_indices;
  shader_indices.push_back_slow(0);
  points->set_shader(shader_indices);
  array<Node *> shaders;
  shaders.push_back_slow(state.shader);
  points->set_used_shaders(shaders);

  if (!object) {
    object = scene->create_node<Object>();
  }
  object->set_geometry(points);
  object->is_closed_sphere = true;
  object->set_tfm(state.tfm);
  if (placeholder) {
    scene->delete_node(placeholder);
  }
}

static void xml_read_native_strands(const XMLReadState &state, const xml_node node)
{
  if (!state.shader || node.first_child() || !(state.tfm == transform_identity())) {
    throw std::invalid_argument(
        "Native strands require a surface shader, world coordinates, and no child nodes.");
  }

  const auto read_floats = [&](const char *name) {
    vector<float> values;
    std::istringstream input(node.attribute(name).value());
    string token;
    while (input >> token) {
      const char *start = token.c_str();
      char *end = nullptr;
      const float value = std::strtof(start, &end);
      if (start == end || *end != '\0' || !std::isfinite(value)) {
        throw std::invalid_argument(string("Invalid native strand field ") + name + ".");
      }
      values.push_back(value);
    }
    return values;
  };

  vector<packed_float3> positions;
  vector<float> radii;
  array<int> first_keys;
  array<KernelNativeStrandUV> uv_data;
  int vertex_count = 0;

  if (xml_has_binary_mesh_attrs(node)) {
    const char *inline_attrs[] = {"P", "radius", "nverts", "uv", "uv_radius", "uv_orientation"};
    for (const char *attr : inline_attrs) {
      if (node.attribute(attr)) {
        throw std::invalid_argument("Binary native strands cannot also specify inline attributes.");
      }
    }
    uint64_t cursor = 0;
    const vector<uint8_t> &bytes = xml_load_binary_mesh_file(state, node, cursor);
    uint32_t header[5] = {};
    const uint8_t *hdr_ptr = xml_binary_slice(bytes, cursor, 5, sizeof(uint32_t));
    std::memcpy(header, hdr_ptr, sizeof(header));
    if (header[0] != kBinaryMeshMagic || header[1] != kBinaryKindStrands) {
      throw std::invalid_argument("Invalid binary native strands record header.");
    }
    const uint64_t num_keys = header[2];
    const uint64_t num_curves = header[3];
    const uint32_t flags = header[4];
    const uint32_t known_flags = kBinaryStrandFlagUV | kBinaryStrandFlagUVRadius |
                                 kBinaryStrandFlagUVOrientation;
    if ((flags & ~known_flags) != 0 || num_keys == 0 || num_curves == 0 ||
        num_keys > static_cast<uint64_t>(std::numeric_limits<int>::max()) ||
        num_curves > static_cast<uint64_t>(std::numeric_limits<int>::max()))
    {
      throw std::invalid_argument("Invalid binary native strands dimensions or flags.");
    }
    const bool has_uv = (flags & known_flags) != 0;
    if (has_uv && (flags & known_flags) != known_flags) {
      throw std::invalid_argument("Native strands require one complete UV placement per strand.");
    }
    vertex_count = int(num_keys);
    const uint8_t *p_ptr = xml_binary_slice(bytes, cursor, num_keys * 3, sizeof(float));
    const uint8_t *r_ptr = xml_binary_slice(bytes, cursor, num_keys, sizeof(float));
    const uint8_t *c_ptr = xml_binary_slice(bytes, cursor, num_curves, sizeof(int32_t));
    positions.reserve(vertex_count);
    radii.resize(vertex_count);
    std::memcpy(radii.data(), r_ptr, num_keys * sizeof(float));
    for (int i = 0; i < vertex_count; ++i) {
      float xyz[3];
      std::memcpy(xyz, p_ptr + size_t(i) * 3 * sizeof(float), sizeof(xyz));
      const float3 p = make_float3(xyz[0], xyz[1], xyz[2]);
      if (!std::isfinite(xyz[0]) || !std::isfinite(xyz[1]) || !std::isfinite(xyz[2]) ||
          !std::isfinite(radii[i]) || radii[i] < 0.0f || !isfinite_safe(len_squared(p)) ||
          !isfinite_safe(sqr(radii[i])))
      {
        throw std::invalid_argument("Unrepresentable native strand position or radius.");
      }
      positions.push_back(p);
    }
    vector<int32_t> counts(num_curves);
    std::memcpy(counts.data(), c_ptr, num_curves * sizeof(int32_t));
    int first = 0;
    for (const int32_t count : counts) {
      if (count < 2 || count > 2000 || count > vertex_count - first) {
        throw std::invalid_argument("Invalid native strand vertex count.");
      }
      first_keys.push_back_slow(first);
      first += int(count);
    }
    if (first != vertex_count) {
      throw std::invalid_argument("Native strand counts must cover every position.");
    }
    if (has_uv) {
      const uint8_t *uv_ptr = xml_binary_slice(bytes, cursor, num_curves * 2, sizeof(float));
      const uint8_t *fp_ptr = xml_binary_slice(bytes, cursor, num_curves * 2, sizeof(float));
      const uint8_t *or_ptr = xml_binary_slice(bytes, cursor, num_curves * 3, sizeof(float));
      uv_data.resize(num_curves);
      for (size_t i = 0; i < num_curves; ++i) {
        float uv[2], fp[2], orient_raw[3];
        std::memcpy(uv, uv_ptr + i * 2 * sizeof(float), sizeof(uv));
        std::memcpy(fp, fp_ptr + i * 2 * sizeof(float), sizeof(fp));
        std::memcpy(orient_raw, or_ptr + i * 3 * sizeof(float), sizeof(orient_raw));
        const float3 orient = make_float3(orient_raw[0], orient_raw[1], orient_raw[2]);
        if (!std::isfinite(uv[0]) || !std::isfinite(uv[1]) || !std::isfinite(fp[0]) ||
            !std::isfinite(fp[1]) || !std::isfinite(orient_raw[0]) ||
            !std::isfinite(orient_raw[1]) || !std::isfinite(orient_raw[2]) ||
            !isfinite_safe(len_squared(orient)) || len_squared(orient) == 0.0f ||
            fp[0] < 0.0f || fp[1] < 0.0f)
        {
          throw std::invalid_argument("Invalid native strand UV placement.");
        }
        uv_data[i] = {make_float4(uv[0], uv[1], fp[0], fp[1]), packed_float3(orient)};
      }
    }
  }
  else {
    const vector<float> xyz = read_floats("P");
    radii = read_floats("radius");
    if (radii.empty() || xyz.size() % 3 != 0 || xyz.size() / 3 != radii.size() ||
        radii.size() > std::numeric_limits<int>::max())
    {
      throw std::invalid_argument("Native strands require one radius per position.");
    }
    vertex_count = int(radii.size());
    positions.reserve(vertex_count);
    for (int i = 0; i < vertex_count; ++i) {
      const size_t j = 3 * size_t(i);
      const float3 p = make_float3(xyz[j], xyz[j + 1], xyz[j + 2]);
      if (radii[i] < 0.0f || !isfinite_safe(len_squared(p)) ||
          !isfinite_safe(sqr(radii[i])))
      {
        throw std::invalid_argument("Unrepresentable native strand position or radius.");
      }
      positions.push_back(p);
    }

    std::istringstream input(node.attribute("nverts").value());
    string token;
    int first = 0;
    while (input >> token) {
      const char *start = token.c_str();
      char *end = nullptr;
      const long count = std::strtol(start, &end, 10);
      if (start == end || *end != '\0' || count < 2 || count > 2000 ||
          count > vertex_count - first)
      {
        throw std::invalid_argument("Invalid native strand vertex count.");
      }
      first_keys.push_back_slow(first);
      first += int(count);
    }
    if (first != vertex_count) {
      throw std::invalid_argument("Native strand counts must cover every position.");
    }

    const bool has_uv = node.attribute("uv") || node.attribute("uv_radius") ||
                        node.attribute("uv_orientation");
    if (has_uv) {
      const vector<float> uv = read_floats("uv");
      const vector<float> footprint = read_floats("uv_radius");
      const vector<float> orientation = read_floats("uv_orientation");
      if (uv.size() != first_keys.size() * 2 || footprint.size() != uv.size() ||
          orientation.size() != first_keys.size() * 3)
      {
        throw std::invalid_argument("Native strands require one complete UV placement per strand.");
      }
      uv_data.resize(first_keys.size());
      for (size_t i = 0; i < first_keys.size(); ++i) {
        const float3 orient = make_float3(
            orientation[3 * i], orientation[3 * i + 1], orientation[3 * i + 2]);
        if (!isfinite_safe(len_squared(orient)) || len_squared(orient) == 0.0f ||
            footprint[2 * i] < 0.0f || footprint[2 * i + 1] < 0.0f)
        {
          throw std::invalid_argument("Invalid native strand UV placement.");
        }
        uv_data[i] = {make_float4(uv[2 * i], uv[2 * i + 1], footprint[2 * i],
                                  footprint[2 * i + 1]),
                      packed_float3(orient)};
      }
    }
  }

  /* The bisector can move the end of a tapered cone beyond its control point.
   * For each joint bound both axial and radial overhang using the taper and the
   * half angle. If this bound is singular the two faces cannot be split safely. */
  float bound_scale = 1.0f;
  for (size_t curve = 0; curve < first_keys.size(); ++curve) {
    const int start = first_keys[curve];
    const int end = curve + 1 == first_keys.size() ? vertex_count : first_keys[curve + 1];
    float3 previous = zero_float3();
    float previous_slope = 0.0f;
    for (int key = start; key + 1 < end; ++key) {
      const float3 edge = float3(positions[key + 1]) - float3(positions[key]);
      const float length = len(edge);
      if (!(length > 0.0f) || !isfinite_safe(length)) {
        throw std::invalid_argument("Native strands require nonzero finite segments.");
      }
      const float3 direction = edge / length;
      const float slope = fabsf(radii[key + 1] - radii[key]) / length;
      if (!isfinite_safe(slope) || !isfinite_safe(sqr(slope))) {
        throw std::invalid_argument("Unrepresentable native strand taper.");
      }
      if (key != start) {
        const float cosine = clamp(dot(previous, direction), -1.0f, 1.0f);
        const float tangent = len(cross(previous, direction)) / (1.0f + cosine);
        const float max_slope = max(previous_slope, slope);
        const float remaining = 1.0f - tangent * max_slope;
        if (!(remaining > 0.0f)) {
          throw std::invalid_argument("Native strand joint has unbounded taper.");
        }
        const float axial = (1.0f + tangent) / remaining;
        bound_scale = max(bound_scale, 1.0f + axial * (1.0f + max_slope));
      }
      previous = direction;
      previous_slope = slope;
    }
  }
  if (!isfinite_safe(bound_scale * *std::max_element(radii.begin(), radii.end()))) {
    throw std::invalid_argument("Unrepresentable native strand bounds.");
  }

  Scene *scene = state.scene;
  Object *object = state.object;
  Geometry *placeholder = object ? object->get_geometry() : nullptr;
  if (object && (!placeholder || !placeholder->is_mesh() || object->is_native_plane ||
                 object->native_disc || object->get_native_fog_density() >= 0.0f ||
                 !placeholder->get_used_shaders().empty()))
  {
    throw std::invalid_argument("Native strands require their own surface object.");
  }
  Hair *hair = scene->create_node<Hair>();
  hair->curve_shape = CURVE_THICK_LINEAR;
  hair->resize_curves(int(first_keys.size()), vertex_count);
  std::copy(positions.begin(), positions.end(), hair->get_position_for_write());
  std::copy(radii.begin(), radii.end(), hair->get_radius_for_write());
  array<int> shader_indices;
  shader_indices.resize(first_keys.size(), 0);
  hair->set_curve_shader(shader_indices);
  hair->set_curve_first_key(first_keys);
  hair->native_strand_bound_scale = bound_scale;
  hair->native_strand_uv = std::move(uv_data);
  array<Node *> shaders;
  shaders.push_back_slow(state.shader);
  hair->set_used_shaders(shaders);
  if (!object) {
    object = scene->create_node<Object>();
  }
  object->set_geometry(hair);
  object->set_tfm(state.tfm);
  if (placeholder) {
    scene->delete_node(placeholder);
  }
}

static void xml_read_native_plane(const XMLReadState &state, const xml_node node)
{
  if (state.scene->device->info.type != DEVICE_CPU && state.scene->device->info.type != DEVICE_METAL) {
    throw std::invalid_argument("Analytic planes require the CPU or Metal device.");
  }
  if (!(state.tfm == transform_identity()) || !state.shader) {
    throw std::invalid_argument("An analytic plane requires a world-space shader state.");
  }
  if (state.shader->graph->output()->input("Volume")->link) {
    throw std::invalid_argument("An analytic plane cannot be a volume boundary.");
  }
  const auto finite = [](const string &text) {
    const char *start = text.c_str();
    char *end = nullptr;
    const float value = std::strtof(start, &end);
    if (end == start || *end != '\0' || !std::isfinite(value)) {
      throw std::invalid_argument("Analytic plane parameters must be finite numbers.");
    }
    return value;
  };
  const float altitude = finite(node.attribute("altitude").value());
  vector<string> scale;
  string_split(scale, node.attribute("uv_scale").value());
  if (scale.size() != 2) {
    throw std::invalid_argument("An analytic plane requires two UV scales.");
  }
  const float2 uv_scale = make_float2(finite(scale[0]), finite(scale[1]));
  Object *object = state.object;
  if (object && (!object->get_geometry()->is_mesh() || object->is_native_plane ||
                 object->get_native_fog_density() >= 0.0f ||
                 !object->get_geometry()->get_used_shaders().empty()))
  {
    throw std::invalid_argument("An analytic plane requires its own surface object.");
  }
  int visibility = state.native_plane_visibility;
  if (visibility == -1) {
    visibility = object ? object->get_visibility() : PATH_RAY_VISIBILITY_OBJECT_ALL;
  }
  xml_read_int(&visibility, node, "visibility");
  if (visibility & ~(PATH_RAY_VISIBILITY_OBJECT_ALL | PATH_RAY_VISIBILITY_REFLECTION_DISABLED |
                     PATH_RAY_VISIBILITY_TRANSMISSION_DISABLED))
  {
    throw std::invalid_argument("Invalid analytic plane visibility.");
  }

  Mesh *mesh = xml_add_mesh(state.scene, state.tfm, object);
  if (!object) {
    object = state.scene->objects.back();
  }
  array<Node *> shaders;
  shaders.push_back_slow(state.shader);
  mesh->set_used_shaders(shaders);
  object->set_visibility(visibility);
  object->set_native_shadow_two_sided(1);
  object->is_native_plane = true;
  object->native_plane_altitude = altitude;
  object->native_plane_uv_scale = uv_scale;
}

/* Light */

static float3 xml_read_native_fog_vector(const xml_attribute attr,
                                        const bool signed_components,
                                        const char *error);

static void xml_read_light(XMLReadState &state, const xml_node node)
{
  Scene *scene = state.scene;

  /* Create light. */
  string light_type;
  if (!xml_read_string(&light_type, node, "light_type")) {
    return;
  }

  const auto shadow_origin = node.attribute("native_shadow_origin");
  const auto shadow_through_color = node.attribute("native_shadow_through_color");
  const auto shadow_through_threshold = node.attribute("native_shadow_through_threshold");
  const auto miss_samples = node.attribute("native_shadow_miss_samples");
  const auto radius = node.attribute("native_shadow_radius");
  const auto soft_sun_radius = node.attribute("native_soft_sun_radius");
  const auto soft_sun_samples = node.attribute("native_soft_sun_samples");
  int sample_count = 1;
  float shadow_radius = 0.0f;
  if (miss_samples || radius) {
    const char *value = radius.value();
    char *radius_end = nullptr;
    shadow_radius = std::strtof(value, &radius_end);
    if (!miss_samples || radius_end == value || *radius_end != '\0' ||
        !(shadow_radius > 0.0f && std::isfinite(shadow_radius)))
    {
      throw std::invalid_argument("Native shadow miss samples require a positive finite radius.");
    }
    const char *start = miss_samples.value();
    char *end = nullptr;
    const long count = std::strtol(start, &end, 10);
    if (!shadow_through_threshold || end == start || *end != '\0' || count < 2 || count > 32767) {
      throw std::invalid_argument("Native shadow miss samples require a cutoff and 2 to 32767 rays.");
    }
    sample_count = int(count);
  }
  if (soft_sun_radius || soft_sun_samples) {
    const char *start = soft_sun_radius.value();
    char *end = nullptr;
    shadow_radius = std::strtof(start, &end);
    if (light_type != "sun" || !shadow_origin || !shadow_through_color || !shadow_through_threshold ||
        !soft_sun_samples || miss_samples || radius || end == start || *end != '\0' ||
        !(shadow_radius > 0.0f && std::isfinite(shadow_radius)))
    {
      throw std::invalid_argument(
          "Native soft sun radius requires a positive finite radius and its own sun shadow cutoff.");
    }
    start = soft_sun_samples.value();
    const long count = std::strtol(start, &end, 10);
    if (end == start || *end != '\0' || count < 2 || count > 32767) {
      throw std::invalid_argument("Native soft sun samples require 2 to 32767 rays.");
    }
    /* Negative counts identify surface soft sun samples without using the Mist miss filter. */
    sample_count = -int(count);
  }
  float3 through_color = zero_float3();
  float through_threshold = -1.0f;
  if (shadow_through_color || shadow_through_threshold) {
    if (light_type != "sun" || !shadow_origin || !shadow_through_color || !shadow_through_threshold) {
      throw std::invalid_argument(
          "Native shadow-through cutoff requires a sun shadow origin, RGB and threshold.");
    }
    through_color = xml_read_native_fog_vector(
        shadow_through_color, true, "Native shadow-through cutoff requires finite RGB.");
    const char *start = shadow_through_threshold.value();
    char *end = nullptr;
    through_threshold = std::strtof(start, &end);
    if (end == start || *end != '\0' || !std::isfinite(through_threshold) || through_threshold < 0.0f) {
      throw std::invalid_argument("Native shadow-through cutoff requires a finite nonnegative threshold.");
    }
  }
  float3 world_shadow_origin = zero_float3();
  if (shadow_origin) {
    if (light_type != "sun") {
      throw std::invalid_argument("A native directional shadow origin requires a sun light.");
    }
    vector<string> coordinates;
    string_split(coordinates, shadow_origin.value());
    if (coordinates.size() != 3) {
      throw std::invalid_argument("A native directional shadow origin requires three finite coordinates.");
    }
    for (size_t axis = 0; axis < coordinates.size(); ++axis) {
      const char *start = coordinates[axis].c_str();
      char *end = nullptr;
      const float value = std::strtof(start, &end);
      if (end == start || *end != '\0' || !std::isfinite(value)) {
        throw std::invalid_argument("A native directional shadow origin requires three finite coordinates.");
      }
      world_shadow_origin[axis] = value;
    }
  }

  Light *light;
  if (light_type == "point") {
    light = scene->create_node<PointLight>();
  }
  else if (light_type == "sun") {
    light = scene->create_node<SunLight>();
  }
  else if (light_type == "background") {
    light = scene->create_node<BackgroundLight>();
  }
  else if (light_type == "area") {
    light = scene->create_node<AreaLight>();
  }
  else {
    assert(light_type == "spot");
    light = scene->create_node<SpotLight>();
  }

  array<Node *> used_shaders;
  used_shaders.push_back_slow(state.shader);
  light->set_used_shaders(used_shaders);

  /* Create object. */
  Object *object = scene->create_node<Object>();
  object->set_tfm(state.tfm);
  constexpr int default_visibility = PATH_RAY_VISIBILITY_ALL & ~PATH_RAY_VISIBILITY_CAMERA;
  int visibility = default_visibility;
  xml_read_int(&visibility, node, "visibility");
  object->set_visibility(visibility & default_visibility);
  if (const auto membership = node.attribute("light_set_membership")) {
    object->set_light_set_membership(membership.as_ullong());
  }
  object->set_geometry(light);

  xml_read_node(state, light, node);
  if (light_type == "sun") {
    auto *sun = static_cast<SunLight *>(light);
    /* The native origin is already in world space. Its presence implies validity. */
    sun->set_has_native_shadow_origin(bool(shadow_origin));
    sun->set_native_shadow_origin(world_shadow_origin);
    const bool soft_sun = sun->get_angle() > 0.0f && std::isfinite(sun->get_angle());
    if (miss_samples && !soft_sun) {
      throw std::invalid_argument("Native shadow miss samples require a soft directional light.");
    }
    if (soft_sun_radius && !soft_sun) {
      throw std::invalid_argument("Native soft sun radius requires a positive finite angle.");
    }
    sun->set_native_shadow_miss_samples(sample_count);
    sun->set_native_shadow_radius(shadow_radius);
    if (!miss_samples && !soft_sun_radius && shadow_through_threshold && sun->get_angle() != 0.0f) {
      throw std::invalid_argument("Native shadow-through cutoff requires a hard directional light.");
    }
    sun->set_native_shadow_through_color(through_color);
    sun->set_native_shadow_through_threshold(through_threshold);
  }
}

/* Transform */

static void xml_read_transform(const xml_node node, Transform &tfm)
{
  if (node.attribute("matrix")) {
    vector<float> matrix;
    if (xml_read_float_array(matrix, node, "matrix") && matrix.size() == 16) {
      const ProjectionTransform projection = *(ProjectionTransform *)matrix.data();
      tfm = tfm * projection_to_transform(projection_transpose(projection));
    }
  }

  if (node.attribute("translate")) {
    float3 translate = zero_float3();
    xml_read_float3(&translate, node, "translate");
    tfm = tfm * transform_translate(translate);
  }

  if (node.attribute("rotate")) {
    float4 rotate = zero_float4();
    xml_read_float4(&rotate, node, "rotate");
    tfm = tfm * transform_rotate(DEG2RADF(rotate.x), make_float3(rotate.y, rotate.z, rotate.w));
  }

  if (node.attribute("scale")) {
    float3 scale = zero_float3();
    xml_read_float3(&scale, node, "scale");
    tfm = tfm * transform_scale(scale);
  }
}

/* State */

static void xml_read_state(XMLReadState &state, const xml_node node)
{
  /* Read shader */
  string shadername;

  if (xml_read_string(&shadername, node, "shader")) {
    bool found = false;

    for (Shader *shader : state.scene->shaders) {
      if (shader->name == shadername) {
        state.shader = shader;
        found = true;
        break;
      }
    }

    if (!found) {
      LOG_ERROR << "Unknown shader \"" << shadername << "\"";
    }
  }

  /* Read object */
  string objectname;

  if (xml_read_string(&objectname, node, "object")) {
    bool found = false;

    for (Object *object : state.scene->objects) {
      if (object->name == objectname) {
        state.object = object;
        found = true;
        break;
      }
    }

    if (!found) {
      LOG_ERROR << "Unknown object \"" << objectname << "\"";
    }
  }

  xml_read_float(&state.dicing_rate, node, "dicing_rate");
  xml_read_int(&state.native_plane_visibility, node, "visibility");

  /* read smooth/flat */
  if (xml_equal_string(node, "interpolation", "smooth")) {
    state.smooth = true;
  }
  else if (xml_equal_string(node, "interpolation", "flat")) {
    state.smooth = false;
  }
}

/* Object */

static bool xml_is_hex_float_prefix(const char *start)
{
  const char *digits = (*start == '-') ? start + 1 : start;
  return digits[0] == '0' && (digits[1] == 'x' || digits[1] == 'X');
}

static int xml_read_strict_int(const xml_attribute attr, const char *error)
{
  const char *start = attr.value();
  if (!start || *start == '\0' || *start == '+' ||
      std::isspace(static_cast<unsigned char>(*start)))
  {
    throw std::invalid_argument(error);
  }
  errno = 0;
  char *end = nullptr;
  const long value = std::strtol(start, &end, 10);
  if (end == start || *end != '\0' || errno == ERANGE || value < INT_MIN || value > INT_MAX) {
    throw std::invalid_argument(error);
  }
  return static_cast<int>(value);
}

static float xml_read_strict_float(const xml_attribute attr, const char *error)
{
  const char *start = attr.value();
  if (!start || *start == '\0' || *start == '+' ||
      std::isspace(static_cast<unsigned char>(*start)) || xml_is_hex_float_prefix(start))
  {
    throw std::invalid_argument(error);
  }
  errno = 0;
  char *end = nullptr;
  const float value = std::strtof(start, &end);
  if (end == start || *end != '\0' || (errno == ERANGE && !std::isfinite(value)) ||
      !std::isfinite(value))
  {
    throw std::invalid_argument(error);
  }
  return value;
}

static float xml_native_fog_float(const string &token, const bool is_density)
{
  const char *start = token.c_str();
  if (!start || *start == '\0' || *start == '+' ||
      std::isspace(static_cast<unsigned char>(*start)) || xml_is_hex_float_prefix(start))
  {
    throw std::invalid_argument(is_density ? "Native Fog density must be finite and nonnegative." :
                                             "Native Fog color channels must be in [0, 1].");
  }
  errno = 0;
  char *end = nullptr;
  const float value = std::strtof(start, &end);
  if (end == start || *end != '\0' || (errno == ERANGE && !std::isfinite(value)) ||
      !std::isfinite(value) || value < 0.0f || (!is_density && value > 1.0f))
  {
    throw std::invalid_argument(is_density ? "Native Fog density must be finite and nonnegative." :
                                             "Native Fog color channels must be in [0, 1].");
  }
  return value;
}

static float3 xml_read_native_fog_vector(const xml_attribute attr,
                                        const bool signed_components,
                                        const char *error)
{
  vector<string> tokens;
  string_split(tokens, attr.value());
  if (tokens.size() != 3) {
    throw std::invalid_argument(error);
  }
  float channels[3];
  for (int i = 0; i < 3; ++i) {
    const char *start = tokens[i].c_str();
    char *end = nullptr;
    channels[i] = std::strtof(start, &end);
    if (end == start || *end != '\0' || !std::isfinite(channels[i]) ||
        (!signed_components && channels[i] < 0.0f))
    {
      throw std::invalid_argument(error);
    }
  }
  return make_float3(channels[0], channels[1], channels[2]);
}

static float3 xml_read_native_fog_reflection(const xml_attribute attr, const bool direct)
{
  if (!attr) {
    return zero_float3();
  }
  return xml_read_native_fog_vector(
      attr,
      direct,
      direct ? "Native Fog reflection requires three finite channels." :
               "Native Fog ambient requires three finite nonnegative channels.");
}

static float xml_read_native_fog_light_scalar(const xml_attribute attr, const bool signed_value)
{
  const char *start = attr.value();
  char *end = nullptr;
  const float value = std::strtof(start, &end);
  if (end == start || *end != '\0' || !std::isfinite(value) || (!signed_value && value < 0.0f)) {
    throw std::invalid_argument("Invalid native Fog light scalar.");
  }
  return value;
}

static bool xml_read_native_fog_bool(const xml_attribute attr)
{
  const string mode = attr.value();
  if (mode != "true" && mode != "false" && mode != "1" && mode != "0") {
    throw std::invalid_argument("Native Fog sampling mode must be a boolean.");
  }
  return mode == "true" || mode == "1";
}

static void xml_read_native_fog_sampling(XMLReadState &state, const xml_node node)
{
  Scene::NativeFogSampling &sampling = state.scene->native_fog_sampling;
  if (!string_iequals(node.parent().name(), "cycles") || node.first_child() || sampling.max_steps) {
    throw std::invalid_argument("Native Fog sampling requires a single top-level descriptor.");
  }
  sampling.step_multiplier = xml_read_native_fog_light_scalar(node.attribute("step_multiplier"),
                                                              false);
  sampling.max_steps = xml_read_native_fog_light_scalar(node.attribute("max_steps"), false);
  sampling.cone_tangent = xml_read_native_fog_light_scalar(node.attribute("cone_tangent"), false);
  sampling.cone_base = xml_read_native_fog_light_scalar(node.attribute("cone_base"), false);
  sampling.ray_min_distance = xml_read_native_fog_light_scalar(node.attribute("ray_min_distance"),
                                                               false);
  sampling.shadows = xml_read_native_fog_bool(node.attribute("shadows"));
  if (const auto softness = node.attribute("shadow_buffer_softness")) {
    sampling.shadow_buffer_softness = xml_read_native_fog_light_scalar(softness, false);
    if (sampling.shadow_buffer_softness <= 0.0f) {
      throw std::invalid_argument("Native Fog shadow buffer softness must be positive.");
    }
  }
  if (sampling.step_multiplier <= 0.0f || sampling.max_steps < 1.0f ||
      sampling.max_steps > 1000000.0f || floorf(sampling.max_steps) != sampling.max_steps)
  {
    throw std::invalid_argument("Invalid native Fog sampling step settings.");
  }
}

static void xml_read_native_fog_light(XMLReadState &state, const xml_node node)
{
  if (!string_iequals(node.parent().name(), "cycles") || node.first_child()) {
    throw std::invalid_argument("Native Fog lights require a top-level descriptor.");
  }
  Scene::NativeFogLight light = {};
  light.position = xml_read_native_fog_vector(
      node.attribute("position"), true, "Native Fog light position requires three finite components.");
  light.color = xml_read_native_fog_vector(
      node.attribute("color"), true, "Native Fog light color requires three finite channels.");
  light.intensity = xml_read_native_fog_light_scalar(node.attribute("intensity"), true);
  light.threshold = xml_read_native_fog_light_scalar(node.attribute("threshold"), false);
  light.free_distance = xml_read_native_fog_light_scalar(node.attribute("free_distance"), false);
  const auto attenuation = node.attribute("attenuation");
  light.attenuation = attenuation ? xml_read_native_fog_light_scalar(attenuation, false) : -1.0f;
  const string linear = node.attribute("linear").value();
  if (linear != "true" && linear != "false" && linear != "1" && linear != "0") {
    throw std::invalid_argument("Native Fog light linear attenuation mode must be a boolean.");
  }
  light.linear = linear == "true" || linear == "1";
  const auto cast_shadows = node.attribute("cast_shadows");
  light.casts_shadows = cast_shadows && xml_read_native_fog_bool(cast_shadows);
  const auto shadow_threshold = node.attribute("shadow_transmission_threshold");
  light.shadow_transmission_threshold = shadow_threshold ?
                                            xml_read_native_fog_light_scalar(shadow_threshold,
                                                                             false) :
                                            0.0f;

  const auto direction = node.attribute("direction");
  const auto inner = node.attribute("inner");
  const auto outer = node.attribute("outer");
  light.outer = -1.0f;
  const auto sun = node.attribute("direction_to_sun");
  if (sun) {
    light.direction = xml_read_native_fog_vector(
        sun, true, "Native Fog sun requires a direction.");
    if (direction || inner || outer || attenuation || light.linear || light.free_distance != 0.0f ||
        !light.casts_shadows ||
        fabsf(len_squared(light.direction) - 1.0f) > 1.0e-4f)
    {
      throw std::invalid_argument("Native Fog sun requires a unit shadow direction.");
    }
    light.outer = -2.0f; /* Distinct from point (-1) and spot (nonnegative). */
  }
  if (direction || inner || outer) {
    light.direction = xml_read_native_fog_vector(
        direction, true, "Native Fog spot direction requires three finite components.");
    light.inner = xml_read_native_fog_light_scalar(inner, false);
    light.outer = xml_read_native_fog_light_scalar(outer, false);
    if (fabsf(len_squared(light.direction) - 1.0f) > 1.0e-4f || light.inner > light.outer ||
        light.outer > M_PI_F)
    {
      throw std::invalid_argument("Native Fog spot requires a unit direction and ordered cone angles.");
    }
  }
  const auto inward = node.attribute("buffer_inward");
  const auto upward = node.attribute("buffer_upward");
  if (inward || upward) {
    light.buffer_inward = xml_read_native_fog_vector(
        inward, true, "Native Fog buffer inward axis requires three finite components.");
    light.buffer_upward = xml_read_native_fog_vector(
        upward, true, "Native Fog buffer upward axis requires three finite components.");
    if (!light.casts_shadows || fabsf(len_squared(light.buffer_inward) - 1.0f) > 1.0e-4f ||
        fabsf(len_squared(light.buffer_upward) - 1.0f) > 1.0e-4f ||
        len_squared(cross(light.buffer_inward, light.buffer_upward)) < 1.0e-8f)
    {
      throw std::invalid_argument("Native Fog buffer requires a casting light and a unit basis.");
    }
  }
  if (state.scene->native_fog_lights.size() >= (1u << 24)) {
    throw std::invalid_argument("Too many native Fog lights.");
  }
  state.scene->native_fog_lights.push_back(light);
}

static vector<float> xml_native_haze_values(const xml_attribute attribute)
{
  vector<string> tokens;
  string_split(tokens, attribute.value());
  vector<float> values;
  values.reserve(tokens.size());
  for (const string &token : tokens) {
    const char *start = token.c_str();
    char *end = nullptr;
    const float value = std::strtof(start, &end);
    if (end == start || *end != '\0' || !std::isfinite(value)) {
      throw std::invalid_argument("Native Haze values must be finite.");
    }
    values.push_back(value);
  }
  return values;
}

static array<float> xml_read_native_haze(const xml_node node)
{
  const vector<float> heights = xml_native_haze_values(node.attribute("native_haze_heights"));
  const vector<float> densities = xml_native_haze_values(node.attribute("native_haze_densities"));
  const vector<float> colors = xml_native_haze_values(node.attribute("native_haze_colors"));
  const vector<float> plane = xml_native_haze_values(node.attribute("native_haze_height_plane"));
  /* CompleteVolumeSpan permits up to 100000 segments in a single native span. */
  const size_t num_knots = heights.size();
  if (num_knots < 3 || num_knots > 100001 || densities.size() != num_knots ||
      colors.size() != num_knots * 3 || plane.size() != NATIVE_HAZE_PLANE_SIZE)
  {
    throw std::invalid_argument("Native Haze requires a height plane and matching layer knots.");
  }
  if (std::abs(std::hypot(plane[0], plane[1], plane[2]) - 1.0f) > 1.0e-5f) {
    throw std::invalid_argument("Native Haze requires a unit height axis.");
  }
  if (densities.front() != 0.0f || densities.back() != 0.0f) {
    throw std::invalid_argument("Native Haze outer densities must be zero.");
  }

  array<float> packed(NATIVE_HAZE_PLANE_SIZE + num_knots * NATIVE_HAZE_KNOT_SIZE);
  std::copy(plane.begin(), plane.end(), packed.begin());
  for (size_t i = 0; i < num_knots; ++i) {
    if ((i != 0 && (!(heights[i] > heights[i - 1]) ||
                    !std::isfinite(heights[i] - heights[i - 1]))) ||
        densities[i] < 0.0f || densities[i] > 0.5f)
    {
      throw std::invalid_argument("Native Haze requires increasing heights and densities in [0, .5].");
    }
    const size_t offset = NATIVE_HAZE_PLANE_SIZE + i * NATIVE_HAZE_KNOT_SIZE;
    packed[offset] = heights[i];
    packed[offset + 1] = densities[i];
    for (size_t channel = 0; channel < 3; ++channel) {
      const float value = colors[i * 3 + channel];
      if (value < 0.0f || value > 1.0f) {
        throw std::invalid_argument("Native Haze color channels must be in [0, 1].");
      }
      packed[offset + 2 + channel] = value;
    }
  }
  return packed;
}

static bool xml_has_native_haze(const xml_node node)
{
  return node.attribute("native_haze_heights") || node.attribute("native_haze_densities") ||
         node.attribute("native_haze_colors") || node.attribute("native_haze_height_plane");
}

static float xml_native_global_depth(const xml_attribute attr, const float fallback)
{
  if (!attr) {
    return fallback;
  }
  const char *start = attr.value();
  char *end = nullptr;
  const float value = std::strtof(start, &end);
  if (end == start || *end != '\0' || !std::isfinite(value) || value < 0.0f) {
    throw std::invalid_argument("Native global Fog depths must be finite and nonnegative.");
  }
  return value;
}

static void xml_read_native_global_volume(XMLReadState &state, const xml_node node)
{
  if (!string_iequals(node.parent().name(), "cycles") || node.first_child() ||
      node.attribute("native_fog_surface_stack") || node.attribute("native_haze"))
  {
    throw std::invalid_argument("Native global volumes require a top-level descriptor without a boundary.");
  }
  const auto density = node.attribute("native_fog_density");
  const auto ambient = node.attribute("native_fog_ambient");
  const auto direct = node.attribute("native_fog_direct");
  const auto positional = node.attribute("native_fog_positional_tint");
  const auto sampled = node.attribute("native_fog_sampled");
  const auto cast_shadows = node.attribute("native_fog_cast_shadows");
  const string mode = node.attribute("native_fog_logarithmic").value();
  const string shadows = cast_shadows.value();
  vector<string> channels;
  string_split(channels, node.attribute("native_fog_color").value());
  if (!density || channels.size() != 3 ||
      (mode != "true" && mode != "false" && mode != "1" && mode != "0"))
  {
    throw std::invalid_argument("Native global Fog requires density, RGB color, and logarithmic mode.");
  }
  if (cast_shadows && shadows != "true" && shadows != "false" && shadows != "1" && shadows != "0") {
    throw std::invalid_argument("Native global volume cast-shadows mode must be a boolean.");
  }

  Scene::NativeGlobalVolume entry = {};
  KernelNativeGlobalVolume &volume = entry.volume;
  volume.min_depth = xml_native_global_depth(node.attribute("native_fog_min_depth"), 0.0f);
  volume.max_depth = xml_native_global_depth(node.attribute("native_fog_max_depth"), FLT_MAX);
  if (volume.max_depth < volume.min_depth) {
    throw std::invalid_argument("Native global Fog maximum depth must be at least the minimum depth.");
  }
  volume.native_fog_flags = (mode == "true" || mode == "1" ? NATIVE_FOG_LOGARITHMIC : 0) |
                            (!cast_shadows || shadows == "true" || shadows == "1" ?
                                 NATIVE_VOLUME_CAST_SHADOWS : 0);
  if (sampled && xml_read_native_fog_bool(sampled)) {
    volume.native_fog_flags |= NATIVE_FOG_SAMPLED;
  }
  const float amount = xml_native_fog_float(density.value(), true);
  const float3 rgb = make_float3(xml_native_fog_float(channels[0], false),
                                 xml_native_fog_float(channels[1], false),
                                 xml_native_fog_float(channels[2], false));
  if (xml_has_native_haze(node)) {
    if (ambient) {
      throw std::invalid_argument("Native Fog ambient is unavailable on Haze.");
    }
    if (direct || positional || sampled) {
      throw std::invalid_argument("Native Fog direct reflection is unavailable on Haze.");
    }
    if (amount != 0.0f || rgb.x != 1.0f || rgb.y != 1.0f || rgb.z != 1.0f) {
      throw std::invalid_argument("Native global Haze requires neutral Fog parameters.");
    }
    volume.native_fog_flags |= NATIVE_VOLUME_HAZE;
    entry.haze = xml_read_native_haze(node);
  }
  else {
    volume.native_fog.density = amount;
    volume.native_fog.color = rgb;
    entry.fog_ambient = xml_read_native_fog_reflection(ambient, false);
    entry.fog_direct = xml_read_native_fog_reflection(direct, true);
    entry.fog_positional_tint = xml_read_native_fog_reflection(positional, true);
  }
  state.scene->native_global_volumes.push_back(std::move(entry));
}

static float xml_native_mist_float(const xml_attribute attr)
{
  const char *start = attr.value();
  char *end = nullptr;
  const float value = std::strtof(start, &end);
  if (end == start || *end != '\0' || !std::isfinite(value)) {
    throw std::invalid_argument("Native global Mist requires finite numeric attributes.");
  }
  return value;
}

static uint xml_native_mist_hex_digit(const char digit)
{
  if (digit >= '0' && digit <= '9') {
    return uint(digit - '0');
  }
  if (digit >= 'a' && digit <= 'f') {
    return uint(digit - 'a' + 10);
  }
  throw std::invalid_argument("Native global Mist tables require lowercase hexadecimal bytes.");
}

static Scene::NativeGlobalVolume xml_parse_native_mist(const xml_node node, const bool clouds = false)
{
  if (node.first_child()) {
    throw std::invalid_argument("Native Mist descriptor cannot contain child nodes.");
  }
  const bool bounded_mist = !clouds && string_iequals(node.name(), "native_bounded_mist");
  for (const xml_attribute attr : node.attributes()) {
    const string name = attr.name();
    const bool matrix_attr = name.size() == 3 && name[0] == 'm' && name[1] >= '0' &&
                             name[1] <= '2' && name[2] >= '0' && name[2] <= '2';
    if (name != "density" && name != "color" && name != "size" && name != "detail" &&
        name != "speed" && name != "seed" && name != "evolving" && name != "time" &&
        name != "min_depth" && name != "max_depth" && name != "cast_shadows" && name != "tables" &&
        !((name == "ambient" || name == "direct" || name == "positional_tint") &&
          (string_iequals(node.name(), "native_global_mist") || bounded_mist || clouds)) &&
        !((bounded_mist || clouds) && (name == "origin" || matrix_attr)) &&
        !(bounded_mist && name == "sampled") &&
        !(clouds && (name == "intensity" || name == "coverage" || name == "hard_edge" ||
                     name == "transmission" || name == "resolution" || name == "center" ||
                     name == "radii" || name == "distance" || name == "min_density" ||
                     name == "max_density" || name == "high_color" || name == "low_color")))
    {
      throw std::invalid_argument("Unsupported native global Mist attribute: " + name);
    }
  }

  const float density = xml_native_mist_float(node.attribute("density"));
  const float size = xml_native_mist_float(node.attribute("size"));
  const float detail = xml_native_mist_float(node.attribute("detail"));
  const float speed = xml_native_mist_float(node.attribute("speed"));
  const float time = xml_native_mist_float(node.attribute("time"));
  const float3 color = xml_read_native_fog_vector(
      node.attribute("color"), false, "Native global Mist requires finite nonnegative RGB.");
  const bool evolving = xml_read_native_fog_bool(node.attribute("evolving"));
  const auto shadows = node.attribute("cast_shadows");
  const bool cast_shadows = !shadows || xml_read_native_fog_bool(shadows);
  const char *seed_text = node.attribute("seed").value();
  char *seed_end = nullptr;
  const long long seed = std::strtoll(seed_text, &seed_end, 10);
  if (density < 0.0f || size <= 0.0f || detail < 0.0f || detail > 1.0f || speed <= 0.0f ||
      time < 0.0f || max(color.x, max(color.y, color.z)) > 1.0f ||
      seed_end == seed_text || *seed_end != '\0' || seed < -2147483648LL || seed > 2147483647LL)
  {
    throw std::invalid_argument("Invalid native global Mist field or transmission parameters.");
  }
  const string tables = node.attribute("tables").value();
  if (tables.size() != 2 * NATIVE_MIST_TABLE_SIZE) {
    throw std::invalid_argument("Native global Mist requires six tables of 256 bytes.");
  }

  Scene::NativeGlobalVolume entry = {};
  KernelNativeGlobalVolume &volume = entry.volume;
  volume.min_depth = xml_native_global_depth(node.attribute("min_depth"), 0.0f);
  volume.max_depth = xml_native_global_depth(node.attribute("max_depth"), FLT_MAX);
  if (volume.min_depth > volume.max_depth) {
    throw std::invalid_argument("Native global Mist maximum depth must be at least the minimum depth.");
  }
  volume.native_fog_flags = NATIVE_VOLUME_MIST | (evolving ? NATIVE_MIST_EVOLVING : 0) |
                            (cast_shadows ? NATIVE_VOLUME_CAST_SHADOWS : 0);
  volume.native_mist.seed = uint(seed);
  volume.native_mist.time = clouds ? (evolving ? time * (speed / 10.0f) : 0.0f) : time;
  if (clouds) {
    volume.native_fog_flags |= NATIVE_VOLUME_CLOUDS | NATIVE_MIST_EVOLVING;
  }
  volume.native_mist.density = float(double(density) * double(density) * 0.01);
  if (!std::isfinite(volume.native_mist.density)) {
    throw std::invalid_argument("Native global Mist density is out of range.");
  }

  entry.mist.resize(NATIVE_MIST_DATA_SIZE + (clouds ? 32 : 0));
  entry.mist[0] = color.x;
  entry.mist[1] = color.y;
  entry.mist[2] = color.z;
  /* Retain the authored field's float scale and normalized octave weights. */
  const float inverse_size = 1.0f / size;
  const float inverse_time = clouds ? 1.0f / float(1.0 / speed) :
      (evolving ? 1.0f / float(10.0 / speed) : 0.0f);
  const float roughness = 1.0f - (1.0f - detail);
  float scale = 1.0f;
  float weight = 0.5f;
  double total = 0.0;
  for (uint octave = 0; octave < NATIVE_MIST_OCTAVE_COUNT; octave++) {
    const uint offset = 3 + octave * NATIVE_MIST_OCTAVE_SIZE;
    const float spatial_scale = inverse_size * float(1.0 / scale);
    const float time_scale = inverse_time * (spatial_scale * size);
    if (!std::isfinite(spatial_scale) || !std::isfinite(time_scale) ||
        !std::isfinite(volume.native_mist.time * time_scale)) {
      throw std::invalid_argument("Native global Mist octave coordinates are out of range.");
    }
    entry.mist[offset] = spatial_scale;
    entry.mist[offset + 1] = time_scale;
    entry.mist[offset + 2] = weight;
    total += weight;
    scale /= 1.97f;
    weight *= roughness;
  }
  for (uint octave = 0; octave < NATIVE_MIST_OCTAVE_COUNT; octave++) {
    entry.mist[5 + octave * NATIVE_MIST_OCTAVE_SIZE] /= total;
  }
  for (uint i = 0; i < NATIVE_MIST_TABLE_SIZE; i++) {
    entry.mist[NATIVE_MIST_TABLE_OFFSET + i] = float(
        (xml_native_mist_hex_digit(tables[2 * i]) << 4u) | xml_native_mist_hex_digit(tables[2 * i + 1]));
  }
  if (clouds) {
    if (size != 100.0f || density != 0.0f || color.x != 1.0f || color.y != 1.0f ||
        color.z != 1.0f || volume.min_depth != 0.0f || volume.max_depth != FLT_MAX) {
      throw std::invalid_argument("Native bounded Clouds requires fixed field scale and unrestricted depth.");
    }
    const float3 center = xml_read_native_fog_vector(node.attribute("center"), true,
                                                       "Invalid native Clouds center.");
    const float3 radii = xml_read_native_fog_vector(node.attribute("radii"), false,
                                                      "Invalid native Clouds radii.");
    const float3 origin = xml_read_native_fog_vector(node.attribute("origin"), true,
                                                       "Invalid native Clouds origin.");
    const float distance = xml_native_mist_float(node.attribute("distance"));
    const float intensity = xml_native_mist_float(node.attribute("intensity"));
    const float coverage = xml_native_mist_float(node.attribute("coverage"));
    const float hard_edge = xml_native_mist_float(node.attribute("hard_edge"));
    const float transmission = xml_native_mist_float(node.attribute("transmission"));
    const float resolution = xml_native_mist_float(node.attribute("resolution"));
    if (radii.x <= 0.0f || radii.y <= 0.0f || radii.z <= 0.0f || distance <= 0.0f ||
        intensity < 0.0f || coverage < 0.0f || hard_edge < 0.0f || hard_edge > 1.0f ||
        transmission < 0.0f || transmission > 1.0f) {
      throw std::invalid_argument("Invalid native bounded Clouds parameters.");
    }
    const float shape[] = {center.x, center.y, center.z, radii.x, radii.y, radii.z,
                           distance, intensity, coverage, hard_edge, transmission, resolution,
                           origin.x, origin.y, origin.z};
    std::copy(std::begin(shape), std::end(shape), entry.mist.data() + NATIVE_MIST_DATA_SIZE);
    for (int row = 0; row < 3; row++) {
      for (int column = 0; column < 3; column++) {
        const string name = string_printf("m%d%d", row, column);
        entry.mist[NATIVE_MIST_DATA_SIZE + 15 + row * 3 + column] =
            xml_native_mist_float(node.attribute(name.c_str()));
      }
    }
    const auto min_density_attr = node.attribute("min_density");
    const auto max_density_attr = node.attribute("max_density");
    const auto high_color_attr = node.attribute("high_color");
    const auto low_color_attr = node.attribute("low_color");
    const float min_density = min_density_attr ? xml_native_mist_float(min_density_attr) : 0.0f;
    const float max_density = max_density_attr ? xml_native_mist_float(max_density_attr) : 1.0f;
    const float3 high_color = high_color_attr ?
                                  xml_read_native_fog_vector(
                                      high_color_attr, false, "Invalid native Clouds reflected color.") :
                                  zero_float3();
    const float3 low_color = low_color_attr ?
                                 xml_read_native_fog_vector(
                                     low_color_attr, false, "Invalid native Clouds reflected color.") :
                                 zero_float3();
    entry.mist[NATIVE_MIST_DATA_SIZE + 24] = min_density;
    entry.mist[NATIVE_MIST_DATA_SIZE + 25] = max_density;
    entry.mist[NATIVE_MIST_DATA_SIZE + 26] = high_color.x;
    entry.mist[NATIVE_MIST_DATA_SIZE + 27] = high_color.y;
    entry.mist[NATIVE_MIST_DATA_SIZE + 28] = high_color.z;
    entry.mist[NATIVE_MIST_DATA_SIZE + 29] = low_color.x;
    entry.mist[NATIVE_MIST_DATA_SIZE + 30] = low_color.y;
    entry.mist[NATIVE_MIST_DATA_SIZE + 31] = low_color.z;
  }
  else if (bounded_mist) {
    bool any_attach = bool(node.attribute("origin"));
    bool all_attach = any_attach;
    for (int row = 0; row < 3; row++) {
      for (int column = 0; column < 3; column++) {
        const bool present = bool(node.attribute(string_printf("m%d%d", row, column).c_str()));
        any_attach = any_attach || present;
        all_attach = all_attach && present;
      }
    }
    if (any_attach) {
      if (!all_attach) {
        throw std::invalid_argument("Attached native bounded Mist requires origin and m00..m22.");
      }
      const float3 origin = xml_read_native_fog_vector(
          node.attribute("origin"), true, "Invalid native Mist origin.");
      volume.native_fog_flags |= NATIVE_MIST_ATTACHED;
      entry.mist.resize(NATIVE_MIST_DATA_SIZE + 12);
      entry.mist[NATIVE_MIST_DATA_SIZE] = origin.x;
      entry.mist[NATIVE_MIST_DATA_SIZE + 1] = origin.y;
      entry.mist[NATIVE_MIST_DATA_SIZE + 2] = origin.z;
      for (int row = 0; row < 3; row++) {
        for (int column = 0; column < 3; column++) {
          const string name = string_printf("m%d%d", row, column);
          entry.mist[NATIVE_MIST_DATA_SIZE + 3 + row * 3 + column] =
              xml_native_mist_float(node.attribute(name.c_str()));
        }
      }
    }
  }
  return entry;
}

static void xml_read_native_global_mist(XMLReadState &state, const xml_node node)
{
  if (!string_iequals(node.parent().name(), "cycles")) {
    throw std::invalid_argument("Native global Mist requires a top-level descriptor.");
  }
  auto entry = xml_parse_native_mist(node);
  entry.fog_ambient = xml_read_native_fog_reflection(node.attribute("ambient"), false);
  entry.fog_direct = xml_read_native_fog_reflection(node.attribute("direct"), true);
  entry.fog_positional_tint = xml_read_native_fog_reflection(node.attribute("positional_tint"), true);
  state.scene->native_global_volumes.push_back(std::move(entry));
}

static unique_ptr<KernelNativeDisc> xml_read_native_disc(const xml_node node)
{
  const auto distance = node.attribute("native_disc_ray_min");
  const auto inverse = node.attribute("native_disc_inverse");
  const auto center = node.attribute("native_disc_center");
  const auto inner_radius = node.attribute("native_disc_inner_radius");
  if (!distance && !inverse && !center && !inner_radius) {
    return nullptr;
  }
  if (bool(center) != bool(inner_radius)) {
    throw std::invalid_argument("Native disc rim requires both a center and an inner radius.");
  }

  const char *start = distance.value();
  char *end = nullptr;
  const float ray_min = std::strtof(start, &end);
  std::istringstream input(inverse.value());
  float m[9];
  if (end == start || *end != '\0' || !std::isfinite(ray_min) || ray_min <= 0.0f || !inverse) {
    throw std::invalid_argument("Native disc requires a positive ray minimum and inverse matrix.");
  }
  for (float &value : m) {
    if (!(input >> value) || !std::isfinite(value)) {
      throw std::invalid_argument("Native disc requires nine finite inverse matrix entries.");
    }
  }
  string extra;
  const double determinant = double(m[0]) * (double(m[4]) * m[8] - double(m[5]) * m[7]) -
                             double(m[1]) * (double(m[3]) * m[8] - double(m[5]) * m[6]) +
                             double(m[2]) * (double(m[3]) * m[7] - double(m[4]) * m[6]);
  if (input >> extra || determinant == 0.0) {
    throw std::invalid_argument("Native disc requires an invertible 3 by 3 inverse matrix.");
  }

  auto disc = make_unique<KernelNativeDisc>();
  disc->inverse_x = make_float3(m[0], m[1], m[2]);
  disc->inverse_y = make_float3(m[3], m[4], m[5]);
  disc->inverse_z = make_float3(m[6], m[7], m[8]);
  disc->ray_min = ray_min;
  disc->inner_radius_squared = -1.0f;
  disc->center = zero_float3();
  if (center) {
    disc->center = xml_read_native_fog_vector(
        center, true, "Native disc center requires three finite coordinates.");
    const char *radius_start = inner_radius.value();
    const float radius = std::strtof(radius_start, &end);
    if (end == radius_start || *end != '\0' || !std::isfinite(radius) || radius < 0.0f ||
        radius >= 1.0f)
    {
      throw std::invalid_argument("Native disc inner radius must be finite and in [0, 1).");
    }
    disc->inner_radius_squared = radius * radius;
  }
  return disc;
}

static unique_ptr<KernelNativeCap> xml_read_native_cap(const xml_node node)
{
  const auto inverse = node.attribute("native_cap_inverse");
  if (!inverse) {
    return nullptr;
  }
  std::istringstream input(inverse.value());
  float m[9];
  for (float &value : m) {
    if (!(input >> value) || !std::isfinite(value)) {
      throw std::invalid_argument("Native cap requires nine finite inverse matrix entries.");
    }
  }
  string extra;
  const double determinant = double(m[0]) * (double(m[4]) * m[8] - double(m[5]) * m[7]) -
                             double(m[1]) * (double(m[3]) * m[8] - double(m[5]) * m[6]) +
                             double(m[2]) * (double(m[3]) * m[7] - double(m[4]) * m[6]);
  if (input >> extra || determinant == 0.0) {
    throw std::invalid_argument("Native cap requires an invertible 3 by 3 inverse matrix.");
  }
  auto cap = make_unique<KernelNativeCap>();
  cap->inverse_x = make_float3(m[0], m[1], m[2]);
  cap->inverse_y = make_float3(m[3], m[4], m[5]);
  cap->inverse_z = make_float3(m[6], m[7], m[8]);
  return cap;
}

static int xml_native_cap_owner_coordinate(const string &token)
{
  const char *start = token.c_str();
  char *end = nullptr;
  const long value = std::strtol(start, &end, 10);
  if (end == start || *end != '\0' || value < 0 || value >= std::numeric_limits<int>::max()) {
    throw std::invalid_argument("Native cap owner coordinates must be nonnegative integers.");
  }
  return int(value);
}

static void xml_read_native_cap_owners(XMLReadState &state,
                                       const xml_attribute attr,
                                       const Object *winner)
{
  if (!winner->native_cap || state.native_cap_planes.contains(winner)) {
    throw std::invalid_argument("Native cap owners require both native cap planes.");
  }
  std::istringstream input(attr.value());
  string x, y, loser;
  bool any = false;
  while (input >> x) {
    if (!(input >> y >> loser)) {
      throw std::invalid_argument("Native cap owners require pixel x, pixel y and a loser name.");
    }
    if (state.native_cap_owners.size() >= 262144) {
      throw std::invalid_argument("Too many native cap owners.");
    }
    state.native_cap_owners.push_back(
        {winner, xml_native_cap_owner_coordinate(x), xml_native_cap_owner_coordinate(y), loser});
    any = true;
  }
  if (!any) {
    throw std::invalid_argument("Native cap owners require at least one pixel.");
  }
}

static void xml_read_object(XMLReadState &state, const xml_node node)
{
  Scene *scene = state.scene;

  /* create mesh */
  Mesh *mesh = scene->create_node<Mesh>();

  /* create object */
  Object *object = scene->create_node<Object>();
  object->set_geometry(mesh);
  object->set_tfm(state.tfm);
  object->native_disc = xml_read_native_disc(node);
  object->native_cap = xml_read_native_cap(node);
  if (const auto attr = node.attribute("native_cap_plane")) {
    if (!object->native_cap) {
      throw std::invalid_argument("Native cap plane requires native_cap_inverse.");
    }
    std::istringstream input(attr.value());
    int plane;
    string extra;
    if (!(input >> plane) || (plane != -1 && plane != 1) || input >> extra) {
      throw std::invalid_argument("Native cap plane must be -1 (low) or 1 (high).");
    }
    state.native_cap_planes.emplace(object, plane);
  }
  if (const auto attr = node.attribute("native_cap_owners")) {
    for (xml_attribute next = attr.next_attribute(); next; next = next.next_attribute()) {
      if (std::strcmp(next.name(), attr.name()) == 0) {
        throw std::invalid_argument("Native cap owners require one descriptor per object.");
      }
    }
    xml_read_native_cap_owners(state, attr, object);
  }
  if (object->native_disc && object->native_disc->inner_radius_squared >= 0.0f &&
      !(state.tfm == transform_identity()))
  {
    throw std::invalid_argument("Native disc rim requires an untransformed object.");
  }

  xml_node mist;
  for (const xml_node child : node.children()) {
    if (string_iequals(child.name(), "native_bounded_mist") ||
        string_iequals(child.name(), "native_bounded_clouds")) {
      if (mist) {
        throw std::invalid_argument("Native bounded Mist requires one descriptor per object.");
      }
      mist = child;
    }
  }
  if (mist) {
    if (node.attribute("native_fog_density") || xml_has_native_haze(node)) {
      throw std::invalid_argument("Native bounded Mist requires its own volume boundary.");
    }
    const bool clouds = string_iequals(mist.name(), "native_bounded_clouds");
    const auto stack = node.attribute("native_bounded_mist_surface_stack");
    const bool surface_stack = stack && xml_read_native_fog_bool(stack);
    if (clouds && !surface_stack) {
      throw std::invalid_argument("Native bounded Clouds requires a volume-only boundary.");
    }
    auto entry = xml_parse_native_mist(mist, clouds);
    if (entry.volume.min_depth != 0.0f || entry.volume.max_depth != FLT_MAX) {
      throw std::invalid_argument("Native bounded Mist currently requires unrestricted depth.");
    }
    entry.fog_ambient = xml_read_native_fog_reflection(mist.attribute("ambient"), false);
    entry.fog_direct = xml_read_native_fog_reflection(mist.attribute("direct"), true);
    entry.fog_positional_tint = xml_read_native_fog_reflection(mist.attribute("positional_tint"), true);
    const auto sampled_attr = mist.attribute("sampled");
    if (sampled_attr && xml_read_native_fog_bool(sampled_attr)) {
      if (!surface_stack || entry.volume.native_mist.density <= 0.0f ||
          (is_zero(entry.fog_direct) && is_zero(entry.fog_positional_tint)))
      {
        throw std::invalid_argument(
            "Sampled native bounded Mist requires a volume-only boundary, density and direct light.");
      }
      entry.volume.native_fog_flags |= NATIVE_FOG_SAMPLED;
      object->set_native_fog_sampled(true);
    }
    object->native_bounded_mist = make_unique<Scene::NativeGlobalVolume>(std::move(entry));
    object->set_native_fog_density(0.0f);
    object->set_native_fog_surface_stack(surface_stack);
    if (const auto light_index_attr = node.attribute("native_fog_light_index")) {
      const int fog_light_index = xml_read_strict_int(
          light_index_attr, "Native Fog light index must be an integer >= -1.");
      if (fog_light_index < -1) {
        throw std::invalid_argument("Native Fog light index must be >= -1.");
      }
      object->set_native_fog_light_index(fog_light_index);
    }
    if (node.attribute("native_fog_min_depth") || node.attribute("native_fog_max_depth")) {
      throw std::invalid_argument("Native Fog depth bounds are unavailable on bounded Mist.");
    }
  }

  if (const auto two_sided = node.attribute("native_shadow_two_sided")) {
    const string value = two_sided.value();
    if (value != "true" && value != "false") {
      throw std::invalid_argument("Native shadow sidedness must be true or false.");
    }
    object->set_native_shadow_two_sided(value == "true" ? 1 : 0);
  }
  if (const auto receive_shadows = node.attribute("native_receive_shadows")) {
    const string value = receive_shadows.value();
    if (value != "true" && value != "false") {
      throw std::invalid_argument("Native receive shadows must be true or false.");
    }
    object->set_native_receive_shadows(value == "true");
  }
  if (const auto boundary = node.attribute("native_medium_boundary")) {
    object->set_native_medium_boundary(xml_read_native_fog_bool(boundary));
  }
  if (const auto transmission = node.attribute("native_surface_transmission")) {
    const char *start = transmission.value();
    char *end = nullptr;
    const float value = std::strtof(start, &end);
    if (end == start || *end != '\0' || !std::isfinite(value) || value < 0.0f || value > 1.0f) {
      throw std::invalid_argument("Native surface transmission must be in [0, 1].");
    }
    object->set_native_surface_transmission(value);
  }

  const auto density = node.attribute("native_fog_density");
  const auto color = node.attribute("native_fog_color");
  const auto ambient = node.attribute("native_fog_ambient");
  const auto direct = node.attribute("native_fog_direct");
  const auto positional = node.attribute("native_fog_positional_tint");
  const auto sampled = node.attribute("native_fog_sampled");
  const auto logarithmic = node.attribute("native_fog_logarithmic");
  const auto surface_stack = node.attribute("native_fog_surface_stack");
  const bool haze = xml_has_native_haze(node);
  if (node.attribute("native_haze")) {
    throw std::invalid_argument("Native Haze requires validated XML layer attributes.");
  }
  if (density || color || ambient || direct || positional || sampled || logarithmic ||
      surface_stack || haze)
  {
    vector<string> channels;
    string_split(channels, color.value());
    const string mode = logarithmic.value();
    if (!density || channels.size() != 3 ||
        (mode != "true" && mode != "false" && mode != "1" && mode != "0"))
    {
      throw std::invalid_argument("Native Fog requires density, RGB color, and logarithmic mode.");
    }
    const string stack_mode = surface_stack.value();
    if (surface_stack && stack_mode != "true" && stack_mode != "false" && stack_mode != "1" &&
        stack_mode != "0")
    {
      throw std::invalid_argument("Native Fog surface-stack mode must be a boolean.");
    }
    const float amount = xml_native_fog_float(density.value(), true);
    const float3 rgb = make_float3(xml_native_fog_float(channels[0], false),
                                   xml_native_fog_float(channels[1], false),
                                   xml_native_fog_float(channels[2], false));
    xml_read_node(state, object, node);
    object->set_native_fog_density(amount);
    object->set_native_fog_color(rgb);
    object->set_native_fog_sampled(sampled && xml_read_native_fog_bool(sampled));
    object->set_native_fog_logarithmic(mode == "true" || mode == "1");
    object->set_native_fog_surface_stack(!surface_stack || stack_mode == "true" ||
                                        stack_mode == "1");
    if (haze) {
      if (ambient) {
        throw std::invalid_argument("Native Fog ambient is unavailable on Haze.");
      }
      if (direct || positional || sampled) {
        throw std::invalid_argument("Native Fog direct reflection is unavailable on Haze.");
      }
      if (amount != 0.0f || rgb.x != 1.0f || rgb.y != 1.0f || rgb.z != 1.0f) {
        throw std::invalid_argument("Native Haze requires a neutral native volume boundary.");
      }
      array<float> packed = xml_read_native_haze(node);
      object->set_native_haze(packed);
    }
    else {
      object->set_native_fog_ambient(xml_read_native_fog_reflection(ambient, false));
      object->set_native_fog_direct(xml_read_native_fog_reflection(direct, true));
      object->set_native_fog_positional_tint(xml_read_native_fog_reflection(positional, true));
    }
    if (const auto light_index_attr = node.attribute("native_fog_light_index")) {
      const int fog_light_index = xml_read_strict_int(
          light_index_attr, "Native Fog light index must be an integer >= -1.");
      if (fog_light_index < -1) {
        throw std::invalid_argument("Native Fog light index must be >= -1.");
      }
      object->set_native_fog_light_index(fog_light_index);
    }
    float min_depth = 0.0f;
    if (const auto min_depth_attr = node.attribute("native_fog_min_depth")) {
      min_depth = xml_read_strict_float(min_depth_attr,
                                        "Native Fog min depth must be finite and >= 0.");
      if (min_depth < 0.0f) {
        throw std::invalid_argument("Native Fog min depth must be finite and >= 0.");
      }
      if (haze) {
        throw std::invalid_argument("Native Fog depth bounds are unavailable on Haze.");
      }
      object->set_native_fog_min_depth(min_depth);
    }
    if (const auto max_depth_attr = node.attribute("native_fog_max_depth")) {
      const float max_depth = xml_read_strict_float(
          max_depth_attr, "Native Fog max depth must be finite and >= min depth.");
      if (max_depth < min_depth) {
        throw std::invalid_argument("Native Fog max depth must be finite and >= min depth.");
      }
      if (haze) {
        throw std::invalid_argument("Native Fog depth bounds are unavailable on Haze.");
      }
      object->set_native_fog_max_depth(max_depth);
    }
    return;
  }
  xml_read_node(state, object, node);
}

/* Scene */

static void xml_read_include(XMLReadState &state, const string &src);

static void xml_read_scene(XMLReadState &state, const xml_node scene_node)
{
  for (xml_node node = scene_node.first_child(); node; node = node.next_sibling()) {
    if (string_iequals(node.name(), "film")) {
      xml_read_node(state, state.scene->film, node);
    }
    else if (string_iequals(node.name(), "integrator")) {
      xml_read_node(state, state.scene->integrator, node);
      const bool texture_cone = node.attribute("native_texture_cone_base") ||
                                node.attribute("native_texture_cone_tangent") ||
                                node.attribute("native_texture_cone_min_distance");
      if (texture_cone) {
        for (const char *name : {"native_texture_cone_base", "native_texture_cone_tangent",
                                 "native_texture_cone_min_distance"}) {
          const xml_attribute attr = node.attribute(name);
          const char *start = attr.value();
          char *end = nullptr;
          const float value = std::strtof(start, &end);
          if (!attr || end == start || *end != '\0' || !std::isfinite(value) || value < 0.0f) {
            throw std::invalid_argument("Native texture cone requires three finite nonnegative values.");
          }
        }
      }
      if (const auto tangent = node.attribute("native_receiver_diffuse_tangent")) {
        const char *start = tangent.value();
        char *end = nullptr;
        const float value = std::strtof(start, &end);
        if (!texture_cone || !state.scene->integrator->get_use_native_light_receiver() ||
            end == start || *end != '\0' || !std::isfinite(value) || value < 0.0f || value > 1.01f)
        {
          throw std::invalid_argument("Secondary light receivers require a texture cone and "
                                      "a diffuse tangent in [0, 1.01].");
        }
      }
      if (state.scene->integrator->get_use_native_projected_mirrors() && !texture_cone) {
        throw std::invalid_argument("Native projected mirrors require a texture cone.");
      }
      const bool paired = state.scene->integrator->get_use_native_mapped_mirror();
      const auto mapped_threshold = node.attribute("native_mapped_dielectric_opacity_threshold");
      if (const auto lighting = node.attribute("native_mapped_dielectric_lighting_threshold")) {
        if (!mapped_threshold) {
          throw std::invalid_argument("Native lighting threshold requires a mapped receiver.");
        }
        state.scene->integrator->set_native_mapped_dielectric_lighting_threshold(
            xml_native_dielectric_float(lighting.value(), false));
      }
      if (mapped_threshold) {
        const float value = xml_native_dielectric_float(mapped_threshold.value(), false);
        if (!state.scene->integrator->get_use_native_projected_dielectrics() ||
            state.scene->integrator->get_use_native_projected_mirrors() != paired || value > 1.0f)
        {
          throw std::invalid_argument("Invalid native mapped dielectric receiver settings.");
        }
        state.scene->integrator->set_native_mapped_dielectric_opacity_threshold(value);
      }
      if (state.scene->integrator->get_use_native_caustics_shadows()) {
        const auto *integrator = state.scene->integrator;
        if (!texture_cone || integrator->get_max_diffuse_bounce() != 0 ||
            (integrator->get_use_native_projected_mirrors() && !paired &&
             (integrator->get_use_native_projected_dielectrics() ||
              integrator->get_max_transmission_bounce() != 0 ||
              integrator->get_max_glossy_bounce() != 1 || integrator->get_min_bounce() != 1)) ||
            (integrator->get_use_native_projected_dielectrics() && !mapped_threshold) ||
            state.scene->params.shadingsystem != SHADINGSYSTEM_SVM)
        {
          throw std::invalid_argument("Native caustics shadows require a texture cone, direct SVM lighting "
                                      "and compatible sharp surface transport.");
        }
      }
      if (state.scene->integrator->get_use_native_projected_dielectrics()) {
        auto *integrator = state.scene->integrator;
        if (!texture_cone || integrator->get_max_diffuse_bounce() != 0 ||
            state.scene->params.shadingsystem != SHADINGSYSTEM_SVM)
        {
          throw std::invalid_argument("Native projected dielectrics require a texture cone, "
                                      "SVM and disabled indirect diffuse.");
        }
        const auto read_rgb = [&](const xml_attribute attr, const bool positive) {
          vector<string> parts;
          string_split(parts, attr.value());
          if (parts.size() != 3) {
            throw std::invalid_argument("Native dielectric requires exactly three palette entries.");
          }
          return make_float3(xml_native_dielectric_float(parts[0].c_str(), positive),
                             xml_native_dielectric_float(parts[1].c_str(), positive),
                             xml_native_dielectric_float(parts[2].c_str(), positive));
        };
        integrator->set_native_dielectric_ior(read_rgb(node.attribute("native_dielectric_ior"), true));
        if (const auto world = node.attribute("native_dielectric_world_ior")) {
          integrator->set_native_dielectric_world_ior(xml_native_dielectric_float(world.value(), true));
        }
        if (const auto cutoff = node.attribute("native_dielectric_rgb_cutoff")) {
          integrator->set_native_dielectric_rgb_cutoff(read_rgb(cutoff, false));
        }
        integrator->set_native_dielectric_transmission_limit(int(xml_native_dielectric_int(
            node.attribute("native_dielectric_transmission_limit"), 0, 16)));
        integrator->set_native_dielectric_reflection_limit(int(xml_native_dielectric_int(
            node.attribute("native_dielectric_reflection_limit"), 0, 16)));
      }
      if (const auto world = node.attribute("native_medium_world_ior")) {
        auto *integrator = state.scene->integrator;
        if (integrator->get_use_native_projected_dielectrics() ||
            state.scene->params.shadingsystem != SHADINGSYSTEM_SVM)
        {
          throw std::invalid_argument("Dynamic native media require SVM without a fixed medium palette.");
        }
        const float ior = xml_native_dielectric_float(world.value(), true);
        if (ior < 1.0e-5f || ior > 1.0e5f) {
          throw std::invalid_argument("Invalid world index for dynamic native media.");
        }
        integrator->set_native_dielectric_world_ior(ior);
        integrator->set_use_native_dynamic_media(true);
      }
      if (const auto limit = node.attribute("native_surface_recursion_limit")) {
        const char *start = limit.value();
        char *end = nullptr;
        const long value = std::strtol(start, &end, 10);
        if (end == start || *end != '\0' || value < 0 || value > 255) {
          throw std::invalid_argument("Native surface recursion limit must be an integer in [0, 255].");
        }
        state.scene->integrator->set_native_surface_recursion_limit(static_cast<int>(value));
      }
    }
    else if (string_iequals(node.name(), "camera")) {
      xml_read_camera(state, node);
    }
    else if (string_iequals(node.name(), "shader")) {
      xml_read_shader(state, node);
    }
    else if (string_iequals(node.name(), "background")) {
      xml_read_background(state, node);
    }
    else if (string_iequals(node.name(), "native_global_volume")) {
      xml_read_native_global_volume(state, node);
    }
    else if (string_iequals(node.name(), "native_global_mist")) {
      xml_read_native_global_mist(state, node);
    }
    else if (string_iequals(node.name(), "native_bounded_mist") ||
             string_iequals(node.name(), "native_bounded_clouds")) {
      if (!string_iequals(node.parent().name(), "object")) {
        throw std::invalid_argument("Native bounded Mist requires an object descriptor.");
      }
      /* Already parsed while constructing the parent object. */
    }
    else if (string_iequals(node.name(), "native_fog_sampling")) {
      xml_read_native_fog_sampling(state, node);
    }
    else if (string_iequals(node.name(), "native_fog_light")) {
      xml_read_native_fog_light(state, node);
    }
    else if (string_iequals(node.name(), "mesh_template")) {
      xml_read_mesh_template(state, node);
    }
    else if (string_iequals(node.name(), "mesh")) {
      xml_read_mesh(state, node);
    }
    else if (string_iequals(node.name(), "sphere")) {
      xml_read_sphere(state, node);
    }
    else if (string_iequals(node.name(), "native_strands")) {
      xml_read_native_strands(state, node);
    }
    else if (string_iequals(node.name(), "native_plane")) {
      xml_read_native_plane(state, node);
    }
    else if (string_iequals(node.name(), "light")) {
      xml_read_light(state, node);
    }
    else if (string_iequals(node.name(), "transform")) {
      XMLReadState substate = state;

      xml_read_transform(node, substate.tfm);
      xml_read_scene(substate, node);
    }
    else if (string_iequals(node.name(), "state")) {
      XMLReadState substate = state;

      xml_read_state(substate, node);
      xml_read_scene(substate, node);
    }
    else if (string_iequals(node.name(), "include")) {
      string src;

      if (xml_read_string(&src, node, "src")) {
        xml_read_include(state, src);
      }
    }
    else if (string_iequals(node.name(), "object")) {
      XMLReadState substate = state;

      xml_read_object(substate, node);
      xml_read_scene(substate, node);
    }
    else {
      LOG_ERROR << "Unknown node \"" << node.name() << "\"";
    }
  }
}

/* Include */

static void xml_read_include(XMLReadState &state, const string &src)
{
  /* open XML document */
  xml_document doc;
  xml_parse_result parse_result;

  const string path = path_join(state.base, src);
  parse_result = doc.load_file(path.c_str());

  if (parse_result) {
    XMLReadState substate = state;
    substate.base = path_dirname(path);

    const xml_node cycles = doc.child("cycles");
    xml_read_scene(substate, cycles);
  }
  else {
    LOG_ERROR << "\"" << src << "\" read error: " << parse_result.description();
    exit(EXIT_FAILURE);
  }
}

/* File */

static bool xml_native_fog_surface_supported(const Shader *shader,
                                             const bool allow_straight_transmission,
                                             const bool native_fog_transparent_film)
{
  const ShaderInput *surface_input = shader->graph->output()->input("Surface");
  ShaderOutput *surface = surface_input->link;
  if (surface == nullptr) {
    return true;
  }

  ShaderNodeSet visited;
  ShaderOutput *transparent = nullptr;
  vector<ShaderNode *> pending{surface->parent};
  while (!pending.empty()) {
    ShaderNode *node = pending.back();
    pending.pop_back();
    if (!visited.insert(node).second) {
      continue;
    }
    if ((node->has_surface_transparent() &&
         !(allow_straight_transmission && node->type == TransparentBsdfNode::get_node_type())) ||
        node->type == GlassBsdfNode::get_node_type() ||
        node->type == RefractionBsdfNode::get_node_type() ||
        node->type == HoldoutNode::get_node_type())
    {
      return false;
    }
    if (native_fog_transparent_film && node->type == TransparentBsdfNode::get_node_type()) {
      const auto *bsdf = static_cast<const TransparentBsdfNode *>(node);
      if (transparent || node->input("Color")->link || node->input("SurfaceMixWeight")->link ||
          bsdf->get_surface_mix_weight() != 0.0f)
      {
        return false;
      }
      const float3 color = bsdf->get_color();
      if (!std::isfinite(color.x) || !std::isfinite(color.y) || !std::isfinite(color.z) ||
          color.x < 0.0f || color.y < 0.0f || color.z < 0.0f)
      {
        return false;
      }
      /* The reference renderer may lower the 0.03 surface threshold according to scene lighting.
       * Only black or a tint above the maximum gives an unambiguous camera decision. */
      const float threshold = 0.03f;
      if ((color.x != 0.0f || color.y != 0.0f || color.z != 0.0f) &&
          !(color.x > threshold * 0.50f || color.y > threshold * 0.325f || color.z > threshold))
      {
        return false;
      }
      transparent = node->output("BSDF");
    }
    if (node->type == PrincipledBsdfNode::get_node_type()) {
      const auto *principled = static_cast<const PrincipledBsdfNode *>(node);
      if (node->input("Transmission Weight")->link != nullptr ||
          principled->get_transmission_weight() != 0.0f)
      {
        return false;
      }
    }
    for (const ShaderInput *input : node->inputs) {
      if (input->type() == SocketType::CLOSURE && input->link != nullptr) {
        pending.push_back(input->link->parent);
      }
    }
  }
  /* The scalar describes one unweighted transparent contribution. Allow opaque closures in
   * parallel through Add Closure, but disallow mixing or adding a shared branch twice. */
  while (transparent && transparent != surface) {
    const ShaderInput *consumer = nullptr;
    for (const ShaderInput *link : transparent->links) {
      if (link == surface_input || visited.contains(link->parent)) {
        if (consumer) {
          return false;
        }
        consumer = link;
      }
    }
    if (!consumer || consumer->parent->type != AddClosureNode::get_node_type()) {
      return false;
    }
    transparent = consumer->parent->output("Closure");
  }
  return true;
}

static void xml_validate_native_fog_scene(const Scene *scene,
                                          const bool native_fog_transparent_film,
                                          const bool has_field_input)
{
  const bool global = !scene->native_global_volumes.empty();
  vector<const Object *> fog_objects;
  for (const Object *object : scene->objects) {
    if (object->get_native_fog_density() >= 0.0f) {
      fog_objects.push_back(object);
    }
  }
  const bool bounded_sampled = std::any_of(
      fog_objects.begin(), fog_objects.end(), [](const Object *ob) {
        return ob->get_native_fog_sampled();
      });
  const auto sampled_mist_count = std::count_if(
      fog_objects.begin(), fog_objects.end(), [](const Object *fog) {
        return fog->native_bounded_mist &&
               (fog->native_bounded_mist->volume.native_fog_flags & NATIVE_FOG_SAMPLED);
      });
  const bool sampled_mist = sampled_mist_count == 1;
  if (sampled_mist) {
    if (global ||
        std::any_of(fog_objects.begin(), fog_objects.end(), [](const Object *fog) {
          return !fog->native_bounded_mist ||
                 !(fog->native_bounded_mist->volume.native_fog_flags &
                   (NATIVE_FOG_SAMPLED | NATIVE_VOLUME_CLOUDS));
        }))
    {
      throw std::invalid_argument(
          "Sampled native bounded Mist supports only additional bounded Clouds.");
    }
  }
  else if (bounded_sampled && fog_objects.size() > 1 &&
           (global ||
            std::any_of(fog_objects.begin(), fog_objects.end(), [](const Object *fog) {
              return fog->native_bounded_mist != nullptr || !fog->get_native_haze().empty() ||
                     fog->get_native_fog_light_index() < 0;
            })))
  {
    throw std::invalid_argument("Sampled native Fog currently supports one bounded Fog object per scene.");
  }
  for (const Object *fog : fog_objects) {
    const int light_index = fog->get_native_fog_light_index();
    if (light_index >= 0) {
      if (!fog->get_native_fog_sampled() || light_index >= int(scene->native_fog_lights.size()) ||
          scene->native_fog_lights[light_index].outer == -2.0f)
      {
        throw std::invalid_argument("Native Fog light index requires a sampled volume and positional light.");
      }
    }
  }
  const bool sampled = bounded_sampled ||
                       std::any_of(scene->native_global_volumes.begin(),
                                   scene->native_global_volumes.end(),
                                   [](const Scene::NativeGlobalVolume &volume) {
                                     return volume.volume.native_fog_flags & NATIVE_FOG_SAMPLED;
                                   });
  for (const Object *fog : fog_objects) {
    if (fog->native_bounded_mist) {
      if (fog->get_native_shadow_two_sided() == 1) {
        throw std::invalid_argument("Native bounded Mist requires a one-sided boundary.");
      }
      if (sampled && !sampled_mist) {
        throw std::invalid_argument("Native bounded Mist cannot be combined with sampled Fog.");
      }
      const bool casts = (fog->native_bounded_mist->volume.native_fog_flags &
                          NATIVE_VOLUME_CAST_SHADOWS) != 0;
      if (casts != ((fog->get_visibility() & PATH_RAY_VISIBILITY_SHADOW) != 0)) {
        throw std::invalid_argument("Native bounded Mist shadow visibility must match its boundary.");
      }
    }
  }
  if (sampled && scene->native_fog_sampling.max_steps == 0.0f) {
    throw std::invalid_argument("Sampled native Fog requires sampling settings.");
  }
  for (const Scene::NativeFogLight &light : scene->native_fog_lights) {
    if (light.outer == -2.0f) {
      const bool buffered = scene->native_fog_sampling.shadow_buffer_softness > 0.0f;
      if (!sampled || !scene->native_fog_sampling.shadows ||
          buffered != !is_zero(light.buffer_inward) ||
          (buffered && (len_squared(light.buffer_inward - light.direction) > 1.0e-10f ||
                        fabsf(dot(light.buffer_inward, light.buffer_upward)) > 1.0e-5f)))
      {
        throw std::invalid_argument("Native Fog suns require sampled shadows and a matching buffer basis.");
      }
    }
  }
  for (const Object *fog : fog_objects) {
    if (global && fog->get_native_fog_surface_stack()) {
      throw std::invalid_argument("Native mixed volumes require the refraction-off boundary mode.");
    }
  }
  if (fog_objects.empty() && !global) {
    if (native_fog_transparent_film) {
      throw std::invalid_argument("Native Fog transparent film requires a native Fog object.");
    }
    return;
  }

  if (scene->params.shadingsystem != SHADINGSYSTEM_SVM) {
    throw std::invalid_argument("Native Fog requires the SVM shading system.");
  }
  if (scene->background->get_transparent_glass()) {
    throw std::invalid_argument("Native Fog does not support transparent glass film.");
  }
  if (scene->background->get_transparent() != native_fog_transparent_film) {
    throw std::invalid_argument(
        "Native Fog transparent film requires both transparent and native_fog_transparent_film.");
  }
  if (native_fog_transparent_film && !has_field_input) {
    throw std::invalid_argument("Native Fog transparent film requires --field-input.");
  }
  if (native_fog_transparent_film &&
      (!scene->integrator->get_use_pixel_jitter() ||
       !scene->integrator->get_use_custom_pixel_jitter_sample() ||
       scene->integrator->get_custom_pixel_jitter_sample().size() != 2))
  {
    throw std::invalid_argument("Native Fog transparent film requires a fixed raster sample.");
  }
  if (scene->camera->get_aperturesize() > 0.0f) {
    throw std::invalid_argument("Native Fog does not support depth of field.");
  }
  for (const Object *fog : fog_objects) {
    const uint visibility = fog->get_visibility() & PATH_RAY_VISIBILITY_ALL;
    if (visibility != PATH_RAY_VISIBILITY_ALL &&
        visibility != (PATH_RAY_VISIBILITY_ALL & ~PATH_RAY_VISIBILITY_SHADOW))
    {
      throw std::invalid_argument("Native Fog requires full forward visibility and paired shadow visibility.");
    }
    const Geometry *boundary = fog->get_geometry();
    if (boundary == nullptr || !boundary->is_mesh() || boundary->get_used_shaders().size() != 1 ||
        !fog->get_motion().empty())
    {
      throw std::invalid_argument("Native Fog requires one stationary closed boundary mesh.");
    }
  }
  const bool global_shadows = std::any_of(
      scene->native_global_volumes.begin(),
      scene->native_global_volumes.end(),
      [](const Scene::NativeGlobalVolume &volume) {
        return volume.volume.native_fog_flags & NATIVE_VOLUME_CAST_SHADOWS;
      });

  if (scene->default_background->has_volume_connected) {
    throw std::invalid_argument("Native Fog cannot be mixed with a world volume.");
  }
  for (const Object *object : scene->objects) {
    if (object->get_use_holdout() || object->get_is_shadow_catcher()) {
      throw std::invalid_argument("Native Fog cannot be mixed with holdouts or shadow catchers.");
    }
    if (object->get_native_fog_density() >= 0.0f) {
      continue;
    }
    const Geometry *geometry = object->get_geometry();
    if (geometry->is_light()) {
      const Light *light = static_cast<const Light *>(geometry);
      if (global_shadows && light->get_is_enabled() && light->get_cast_shadow() &&
          light->get_light_type() == LIGHT_SUN &&
          !static_cast<const SunLight *>(light)->get_has_native_shadow_origin())
      {
        throw std::invalid_argument("Shadow-casting suns in native global volumes require a native shadow origin.");
      }
      if (light->get_is_enabled() &&
          ((light->get_use_mis() && light->is_traceable()) || light->is_portal_light() ||
           light->get_use_caustics()))
      {
        throw std::invalid_argument(
            "Native Fog does not support forward-visible finite lights, portals, or caustic lights.");
      }
    }
    for (const Node *node : geometry->get_used_shaders()) {
      const Shader *shader = static_cast<const Shader *>(node);
      if (shader->has_volume_connected) {
        throw std::invalid_argument("Native Fog cannot be mixed with other volume shaders.");
      }
      const bool allow_straight_transmission = object->get_native_shadow_two_sided() >= 0 &&
                                               (native_fog_transparent_film ?
                                                    object->get_native_surface_transmission() >= 0.0f :
                                                    global);
      if ((native_fog_transparent_film || global) && !geometry->is_light() &&
          !xml_native_fog_surface_supported(
              shader, allow_straight_transmission, native_fog_transparent_film))
      {
        throw std::invalid_argument(
            global && !native_fog_transparent_film ?
                "Native global volume rendering requires opaque or sided straight-transmission shaders." :
                "Native Fog transparent film requires opaque or sided constant straight-transmission shaders with an explicit scalar.");
      }
    }
  }
}

static void xml_validate_native_disc_rim(Object &object)
{
  Geometry *geometry = object.get_geometry();
  if (!geometry || !geometry->is_mesh() || object.is_native_plane ||
      !(object.get_tfm() == transform_identity()) || !object.get_motion().empty() ||
      geometry->has_motion_blur())
  {
    throw std::invalid_argument("Native disc rim requires one static untransformed proxy mesh.");
  }
  auto &mesh = static_cast<Mesh &>(*geometry);
  if (mesh.num_verts() != 4 || mesh.num_triangles() != 2) {
    throw std::invalid_argument("Native disc rim requires one mesh with two proxy triangles.");
  }

  const auto &disc = *object.native_disc;
  const auto magnitude = [](const packed_float3 v) {
    return std::hypot(double(v.x), double(v.y), double(v.z));
  };
  const auto maximum_component = [](const packed_float3 v) {
    return std::max({std::abs(double(v.x)), std::abs(double(v.y)), std::abs(double(v.z))});
  };
  const double tolerance = 0.002;
  const double plane_tolerance = tolerance /
                                 std::max(magnitude(disc.inverse_x), magnitude(disc.inverse_y));
  const double normal_scale = magnitude(disc.inverse_z);
  const double center_scale = maximum_component(disc.center);
  unsigned signs[4];
  unsigned visited = 0;
  for (int i = 0; i < 4; ++i) {
    const packed_float3 point = mesh.get_position()[i];
    const double dx = double(point.x) - disc.center.x;
    const double dy = double(point.y) - disc.center.y;
    const double dz = double(point.z) - disc.center.z;
    const auto project = [&](const packed_float3 row) {
      return row.x * dx + row.y * dy + row.z * dz;
    };
    const double x = project(disc.inverse_x);
    const double y = project(disc.inverse_y);
    const double z = project(disc.inverse_z) / normal_scale;
    const double rounding_tolerance = 8.0 * std::numeric_limits<float>::epsilon() *
                                      std::max(center_scale, maximum_component(point));
    if (!(std::abs(std::abs(x) - 1.01) <= tolerance &&
          std::abs(std::abs(y) - 1.01) <= tolerance &&
          std::abs(z) <= std::min(plane_tolerance, rounding_tolerance)))
    {
      throw std::invalid_argument("Native disc rim proxy must enclose the rim in its plane.");
    }
    signs[i] = unsigned(x > 0.0) | (unsigned(y > 0.0) << 1);
    visited |= 1u << signs[i];
  }
  for (int i = 0; i < 4; ++i) {
    const unsigned changed_axis = signs[i] ^ signs[(i + 1) % 4];
    if (visited != 0b1111 || (changed_axis != 1 && changed_axis != 2)) {
      throw std::invalid_argument("Invalid native disc rim proxy perimeter.");
    }
  }

  /* Invert the world-to-disc basis for the two directions in the disc plane.
   * The axis extent of a transformed unit circle is the length of the two
   * corresponding components. It can extend outside the float proxy plane. */
  const auto cross_rows = [](const packed_float3 a, const packed_float3 b) {
    return std::array<double, 3>{double(a.y) * b.z - double(a.z) * b.y,
                                 double(a.z) * b.x - double(a.x) * b.z,
                                 double(a.x) * b.y - double(a.y) * b.x};
  };
  const auto axis_u = cross_rows(disc.inverse_y, disc.inverse_z);
  const auto axis_v = cross_rows(disc.inverse_z, disc.inverse_x);
  const double determinant = disc.inverse_x.x * axis_u[0] + disc.inverse_x.y * axis_u[1] +
                             disc.inverse_x.z * axis_u[2];
  const double limit = std::numeric_limits<float>::max();
  const auto outward_float = [limit](const double x, const double direction) {
    return std::nextafter(float(std::clamp(x, -limit, limit)), float(direction));
  };
  const double center[3] = {disc.center.x, disc.center.y, disc.center.z};
  for (int axis = 0; axis < 3; ++axis) {
    const double radius = std::hypot(axis_u[axis], axis_v[axis]) / std::abs(determinant);
    const double extent = radius + 8.0 * std::numeric_limits<float>::epsilon() *
                                       (std::abs(center[axis]) + radius);
    mesh.native_disc_rim_bounds.min[axis] = outward_float(center[axis] - extent, -limit);
    mesh.native_disc_rim_bounds.max[axis] = outward_float(center[axis] + extent, limit);
  }
}

static void xml_validate_native_cap(const Scene &scene, Object &object, const int plane)
{
  const Geometry *geometry = object.get_geometry();
  const auto *integrator = scene.integrator;
  if (!geometry || !geometry->is_mesh() || object.is_native_plane || object.native_disc ||
      object.is_closed_sphere || object.get_native_fog_density() >= 0.0f ||
      object.native_bounded_mist || !(object.get_tfm() == transform_identity()) ||
      !object.get_motion().empty() || geometry->has_motion_blur() ||
      !integrator->get_use_native_projected_dielectrics() ||
      !(integrator->get_native_texture_cone_base() >= 0.0f) ||
      !std::isfinite(integrator->get_native_texture_cone_min_distance()) ||
      !(integrator->get_native_texture_cone_min_distance() > 0.0f))
  {
    throw std::invalid_argument(
        "Native cap requires a static world-space mesh and a projected dielectric ray minimum.");
  }
  const auto &mesh = static_cast<const Mesh &>(*geometry);
  if (mesh.get_subdivision_type() != Mesh::SUBDIVISION_NONE) {
    throw std::invalid_argument("Native cap requires a triangle mesh without subdivision.");
  }
  for (const Node *node : mesh.get_used_shaders()) {
    const auto *shader = static_cast<const Shader *>(node);
    if (shader->graph && shader->get_displacement_method() != DISPLACE_BUMP &&
        shader->graph->output()->input("Displacement")->link)
    {
      throw std::invalid_argument("Native cap requires a mesh without true displacement.");
    }
  }
  const packed_float3 *positions = mesh.get_position();
  const size_t vertices = mesh.num_verts();
  float low = std::numeric_limits<float>::infinity();
  float high = -low;
  for (size_t i = 0; i < vertices; ++i) {
    const packed_float3 point = positions[i];
    if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z)) {
      throw std::invalid_argument("Native cap requires finite vertex coordinates.");
    }
    low = std::min(low, point.z);
    high = std::max(high, point.z);
  }
  bool has_low_cap = false;
  bool has_high_cap = false;
  if (low < high) {
    for (size_t i = 0; i < mesh.num_triangles(); ++i) {
      const auto triangle = mesh.get_triangle(i);
      for (const int vertex : triangle.v) {
        if (vertex < 0 || size_t(vertex) >= vertices) {
          throw std::invalid_argument("Native cap requires valid triangle indices.");
        }
      }
      const auto a = positions[triangle.v[0]];
      const auto b = positions[triangle.v[1]];
      const auto c = positions[triangle.v[2]];
      if (a.z == b.z && a.z == c.z &&
          (double(b.x) - a.x) * (double(c.y) - a.y) !=
              (double(b.y) - a.y) * (double(c.x) - a.x))
      {
        has_low_cap |= a.z == low;
        has_high_cap |= a.z == high;
      }
    }
  }
  if (!has_low_cap || !has_high_cap) {
    throw std::invalid_argument("Native cap requires nonempty triangular caps at both Z bounds.");
  }
  /* The kernel accepts either depth. Repeat the selected depth for a one-cap object. */
  object.native_cap->low_z = plane == 1 ? high : low;
  object.native_cap->high_z = plane == -1 ? low : high;
}

static void xml_validate_native_cap_owners(Scene &scene,
                                           const vector<XMLReadState::NativeCapOwner> &owners)
{
  if (owners.empty()) {
    return;
  }
  const Camera &camera = *scene.camera;
  const int width = camera.get_full_width();
  const int height = camera.get_full_height();
  const float2 raster = camera.get_native_pinhole_raster_size();
  const float2 center = camera.get_native_pinhole_center();
  const float3 forward = camera.get_native_pinhole_forward();
  const Integrator &integrator = *scene.integrator;
  const array<float> &offset = integrator.get_custom_pixel_jitter_sample();
  if (width <= 0 || height <= 0 || width > std::numeric_limits<int>::max() / height ||
      raster.x != float(width) || raster.y != float(height) ||
      !(camera.get_native_pinhole_step() > 0.0f) ||
      !std::isfinite(camera.get_native_pinhole_step()) ||
      fabsf(center.x) >= FLT_MAX || fabsf(center.y) >= FLT_MAX || !std::isfinite(center.x) ||
      !std::isfinite(center.y) || !isfinite_safe(forward) || is_zero(forward) ||
      camera.get_camera_type() != CAMERA_PERSPECTIVE || camera.get_aperturesize() != 0.0f ||
      camera.get_stereo_eye() != Camera::STEREO_NONE || camera.get_use_spherical_stereo() ||
      camera.get_use_perspective_motion() || !camera.get_motion().empty() ||
      !(camera.border == BoundBox2D::full) || !(camera.viewport_camera_border == BoundBox2D::full) ||
      scene.need_motion() != Scene::MOTION_NONE || !scene.procedurals.empty() ||
      !integrator.get_use_pixel_jitter() || !integrator.get_use_custom_pixel_jitter_sample() ||
      offset.size() != 2 || offset[0] != 0.0f || offset[1] != -1.0f)
  {
    throw std::invalid_argument("Native cap owners require a fixed native raster-corner camera.");
  }
  std::map<string, const Object *> objects;
  for (const Object *object : scene.objects) {
    const string name = object->name.string();
    if (!objects.emplace(name, object).second) {
      objects[name] = nullptr;
    }
  }
  for (const auto &owner : owners) {
    const Object *winner = owner.winner;
    const auto loser_entry = objects.find(owner.loser);
    const Object *loser = loser_entry != objects.end() ? loser_entry->second : nullptr;
    const string winner_name = winner->name.string();
    if (winner_name.empty() || objects.at(winner_name) != winner || !loser || winner == loser ||
        !loser->native_cap || winner->native_cap->low_z >= winner->native_cap->high_z ||
        loser->native_cap->low_z != winner->native_cap->low_z ||
        loser->native_cap->high_z != winner->native_cap->high_z)
    {
      throw std::invalid_argument("Native cap owners require unique named objects with matching caps.");
    }
    if (owner.x >= width || owner.y >= height) {
      throw std::invalid_argument("Native cap owner pixel is outside the native raster.");
    }
    const int pixel = owner.x + (height - 1 - owner.y) * width;
    scene.native_cap_owners.push_back({pixel, winner, loser});
  }
  auto &resolved = scene.native_cap_owners;
  std::sort(resolved.begin(), resolved.end(), [](const auto &a, const auto &b) {
    return a.pixel < b.pixel;
  });
  if (std::adjacent_find(resolved.begin(), resolved.end(), [](const auto &a, const auto &b) {
        return a.pixel == b.pixel;
      }) != resolved.end())
  {
    throw std::invalid_argument("Native cap owner pixels must be unique.");
  }
}

bool xml_read_file(Scene *scene, const char *filepath, const bool has_field_input)
{
  bool native_fog_transparent_film = false;
  std::map<const Object *, int> native_cap_planes;
  vector<XMLReadState::NativeCapOwner> native_cap_owners;
  std::map<string, XMLMeshTemplate> mesh_templates;
  std::map<std::tuple<string, Shader *, bool>, Mesh *> instanced_meshes;
  std::set<Mesh *> instanced_mesh_set;
  std::map<string, vector<uint8_t>> binary_mesh_files;
  XMLReadState state(native_fog_transparent_film,
                     native_cap_planes,
                     native_cap_owners,
                     mesh_templates,
                     instanced_meshes,
                     instanced_mesh_set,
                     binary_mesh_files);

  state.scene = scene;
  state.tfm = transform_identity();
  state.shader = scene->default_surface;
  state.smooth = false;
  state.dicing_rate = 1.0f;
  state.base = path_dirname(filepath);

  xml_read_include(state, path_filename(filepath));
  for (Object *object : scene->objects) {
    if (object->native_disc && object->native_disc->inner_radius_squared >= 0.0f) {
      xml_validate_native_disc_rim(*object);
    }
    if (object->native_cap) {
      const auto plane = native_cap_planes.find(object);
      xml_validate_native_cap(*scene, *object, plane == native_cap_planes.end() ? 0 : plane->second);
    }
  }
  xml_validate_native_cap_owners(*scene, native_cap_owners);
  if (scene->integrator->get_native_surface_recursion_limit() >= 0 &&
      scene->params.shadingsystem != SHADINGSYSTEM_SVM)
  {
    throw std::invalid_argument("Native surface recursion limits require the SVM shading system.");
  }
  const auto *integrator = scene->integrator;
  const bool opaque_mirror = integrator->get_use_native_caustics_shadows() &&
                             integrator->get_use_native_projected_mirrors() &&
                             !integrator->get_use_native_mapped_mirror();
  int opaque_lobes = 0;
  for (Shader *shader : scene->shaders) {
    if (!shader->graph) {
      continue;
    }
    int mirrors = 0;
    int transmissions = 0;
    for (ShaderNode *node : shader->graph->nodes) {
      if (opaque_mirror && node->type == RefractionBsdfNode::get_node_type()) {
        throw std::invalid_argument("Native opaque mirror caustics do not support refraction.");
      }
      if (opaque_mirror && node->type == GlossyBsdfNode::get_node_type()) {
        const auto *glossy = static_cast<GlossyBsdfNode *>(node);
        const float threshold = glossy->get_native_importance_threshold();
        const float strength = glossy->get_native_reflectivity();
        if (++opaque_lobes > 1 || glossy->get_native_reflection_limit() != 1 ||
            glossy->get_distribution() != CLOSURE_BSDF_MICROFACET_GGX_ID ||
            glossy->get_native_reflection_cone() != 0.0f ||
            glossy->get_native_reflection_cone_input() >= 0.0f ||
            node->input("Native Reflection Cone Input")->link ||
            !std::isfinite(threshold) || threshold < 0.0f ||
            node->input("Native Importance Threshold")->link ||
            (!node->input("Native Reflectivity")->link &&
             (!std::isfinite(strength) || strength < 0.0f)) ||
            glossy->get_roughness() != 0.0f || node->input("Roughness")->link)
        {
          throw std::invalid_argument("Native opaque mirror caustics require one sharp reflection.");
        }
      }
      /* Each deterministic slot can select at most one closure of each kind. */
      if (scene->integrator->get_use_native_mapped_mirror() &&
          ((node->type == GlossyBsdfNode::get_node_type() && ++mirrors > 1) ||
           (node->type == RefractionBsdfNode::get_node_type() && ++transmissions > 1)))
      {
        throw std::invalid_argument("Native mapped mirror requires unique optical lobes.");
      }
      if (node->type == RefractionBsdfNode::get_node_type() &&
          node->input("Native Dielectric Transparency")->link &&
          (scene->integrator->get_native_mapped_dielectric_opacity_threshold() < 0.0f ||
           static_cast<RefractionBsdfNode *>(node)->get_native_dielectric_medium() == 0))
      {
        throw std::invalid_argument("Linked native dielectric transparency requires a mapped medium.");
      }
    }
  }
  if (opaque_mirror && !opaque_lobes) {
    throw std::invalid_argument("Native opaque mirror caustics require a mirror.");
  }
  if (integrator->get_use_native_mapped_mirror()) {
    const auto &jitter = integrator->get_custom_pixel_jitter_sample();
    const int t = integrator->get_native_dielectric_transmission_limit();
    const int r = integrator->get_native_dielectric_reflection_limit();
    if (!integrator->get_use_native_projected_mirrors() ||
        !integrator->get_use_native_projected_dielectrics() ||
        integrator->get_native_mapped_dielectric_opacity_threshold() < 0.0f || r > 1 ||
        integrator->get_max_glossy_bounce() != r || integrator->get_max_transmission_bounce() != t ||
        integrator->get_min_bounce() != t + r || integrator->get_max_bounce() != t + r ||
        integrator->get_use_adaptive_sampling() || integrator->get_sample_clamp_indirect() != 0.0f ||
        integrator->get_sample_clamp_direct() != 0.0f || integrator->get_light_sampling_threshold() != 0.0f ||
        !integrator->get_use_pixel_jitter() || !integrator->get_use_custom_pixel_jitter_sample() ||
        jitter.size() != 2 || !std::isfinite(jitter[0]) || !std::isfinite(jitter[1]) ||
        jitter[0] == FLT_MAX ||
        scene->camera->get_aperturesize() != 0.0f || scene->camera->get_camera_type() != CAMERA_PERSPECTIVE)
    {
      throw std::invalid_argument("Native mapped mirror requires a fixed deterministic dielectric path.");
    }
    int suns = 0;
    for (const Object *object : scene->objects) {
      const auto *geometry = object->get_geometry();
      if (geometry->is_light()) {
        const auto *light = static_cast<const Light *>(geometry);
        if (light->get_is_enabled() &&
            (light->get_light_type() != LIGHT_SUN ||
             static_cast<const SunLight *>(light)->get_angle() != 0.0f || ++suns > 1))
        {
          throw std::invalid_argument("Native mapped mirror supports at most one hard sun.");
        }
      }
    }
  }
  xml_validate_native_fog_scene(scene, native_fog_transparent_film, has_field_input);

  scene->params.bvh_type = BVH_TYPE_STATIC;
  return native_fog_transparent_film;
}

CCL_NAMESPACE_END
