/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <stdexcept>

#include "device/device.h"
#include "graph/node_xml.h"

#include "scene/background.h"
#include "scene/camera.h"
#include "scene/film.h"
#include "scene/integrator.h"
#include "scene/light.h"
#include "scene/mesh.h"
#include "scene/object.h"
#include "scene/osl.h"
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

  explicit XMLReadState(bool &native_fog_transparent_film)
      : native_fog_transparent_film(native_fog_transparent_film)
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

static void xml_read_shader_graph(XMLReadState &state, Shader *shader, const xml_node graph_node)
{
  xml_read_node(state, shader, graph_node);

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
               input == graph->output()->input("Native Specular Normal")))
          {
            throw std::invalid_argument("Mapped direct specular requires the SVM shading system.");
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

static void xml_read_mesh(const XMLReadState &state, const xml_node node)
{
  if (state.object && state.object->is_native_plane) {
    throw std::invalid_argument("An analytic plane object cannot also contain a mesh.");
  }
  /* add mesh */
  Mesh *mesh = xml_add_mesh(state.scene, state.tfm, state.object);
  array<Node *> used_shaders = mesh->get_used_shaders();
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

  /* read vertices and polygons */
  vector<packed_float3> P;
  vector<packed_float3> VN; /* Vertex normals */
  vector<float> UV;
  vector<float> T;  /* UV tangents */
  vector<float> TS; /* UV tangent signs */
  vector<int> verts;
  vector<int> nverts;

  xml_read_float3_array(P, node, "P");
  xml_read_int_array(verts, node, "verts");
  xml_read_int_array(nverts, node, "nverts");

  if (xml_equal_string(node, "subdivision", "catmull-clark")) {
    mesh->set_subdivision_type(Mesh::SUBDIVISION_CATMULL_CLARK);
  }
  else if (xml_equal_string(node, "subdivision", "linear")) {
    mesh->set_subdivision_type(Mesh::SUBDIVISION_LINEAR);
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
    if (shadow_through_threshold && sun->get_angle() != 0.0f) {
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

static float xml_native_fog_float(const string &token, const bool is_density)
{
  const char *start = token.c_str();
  char *end = nullptr;
  const float value = std::strtof(start, &end);
  if (end == start || *end != '\0' || !std::isfinite(value) || value < 0.0f ||
      (!is_density && value > 1.0f))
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
  for (const xml_attribute attr : node.attributes()) {
    const string name = attr.name();
    if (name != "density" && name != "color" && name != "size" && name != "detail" &&
        name != "speed" && name != "seed" && name != "evolving" && name != "time" &&
        name != "min_depth" && name != "max_depth" && name != "cast_shadows" && name != "tables" &&
        !(clouds && (name == "intensity" || name == "coverage" || name == "hard_edge" ||
                     name == "transmission" || name == "resolution" || name == "center" ||
                     name == "radii" || name == "distance" || name == "origin" ||
                     (name.size() == 3 && name[0] == 'm' && name[1] >= '0' && name[1] <= '2' &&
                      name[2] >= '0' && name[2] <= '2'))))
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

  entry.mist.resize(NATIVE_MIST_DATA_SIZE + (clouds ? 24 : 0));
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
  }
  return entry;
}

static void xml_read_native_global_mist(XMLReadState &state, const xml_node node)
{
  if (!string_iequals(node.parent().name(), "cycles")) {
    throw std::invalid_argument("Native global Mist requires a top-level descriptor.");
  }
  state.scene->native_global_volumes.push_back(xml_parse_native_mist(node));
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
    object->native_bounded_mist = make_unique<Scene::NativeGlobalVolume>(std::move(entry));
    object->set_native_fog_density(0.0f);
    object->set_native_fog_surface_stack(surface_stack);
  }

  if (const auto two_sided = node.attribute("native_shadow_two_sided")) {
    const string value = two_sided.value();
    if (value != "true" && value != "false") {
      throw std::invalid_argument("Native shadow sidedness must be true or false.");
    }
    object->set_native_shadow_two_sided(value == "true" ? 1 : 0);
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
    else if (string_iequals(node.name(), "mesh")) {
      xml_read_mesh(state, node);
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
  const Object *fog = nullptr;
  for (const Object *object : scene->objects) {
    if (object->get_native_fog_density() >= 0.0f) {
      if (fog != nullptr) {
        throw std::invalid_argument("Native Fog currently supports one bounded Fog object per scene.");
      }
      fog = object;
    }
  }
  const bool sampled = (fog && fog->get_native_fog_sampled()) ||
                       std::any_of(scene->native_global_volumes.begin(),
                                   scene->native_global_volumes.end(),
                                   [](const Scene::NativeGlobalVolume &volume) {
                                     return volume.volume.native_fog_flags & NATIVE_FOG_SAMPLED;
                                   });
  if (fog && fog->native_bounded_mist) {
    if (fog->get_native_shadow_two_sided() == 1) {
      throw std::invalid_argument("Native bounded Mist requires a one-sided boundary.");
    }
    if (sampled) {
      throw std::invalid_argument("Native bounded Mist cannot be combined with sampled Fog.");
    }
    const bool casts = (fog->native_bounded_mist->volume.native_fog_flags &
                        NATIVE_VOLUME_CAST_SHADOWS) != 0;
    if (casts != ((fog->get_visibility() & PATH_RAY_VISIBILITY_SHADOW) != 0)) {
      throw std::invalid_argument("Native bounded Mist shadow visibility must match its boundary.");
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
  if (fog && global && fog->get_native_fog_surface_stack()) {
    throw std::invalid_argument("Native mixed volumes require the refraction-off boundary mode.");
  }
  if (!fog && !global) {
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
  const Geometry *boundary = nullptr;
  if (fog) {
    const uint visibility = fog->get_visibility() & PATH_RAY_VISIBILITY_ALL;
    if (visibility != PATH_RAY_VISIBILITY_ALL &&
        visibility != (PATH_RAY_VISIBILITY_ALL & ~PATH_RAY_VISIBILITY_SHADOW))
    {
      throw std::invalid_argument("Native Fog requires full forward visibility and paired shadow visibility.");
    }
    boundary = fog->get_geometry();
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
    const Geometry *geometry = object->get_geometry();
    if (geometry == boundary) {
      continue;
    }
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

bool xml_read_file(Scene *scene, const char *filepath, const bool has_field_input)
{
  bool native_fog_transparent_film = false;
  XMLReadState state(native_fog_transparent_film);

  state.scene = scene;
  state.tfm = transform_identity();
  state.shader = scene->default_surface;
  state.smooth = false;
  state.dicing_rate = 1.0f;
  state.base = path_dirname(filepath);

  xml_read_include(state, path_filename(filepath));
  if (scene->integrator->get_native_surface_recursion_limit() >= 0 &&
      scene->params.shadingsystem != SHADINGSYSTEM_SVM)
  {
    throw std::invalid_argument("Native surface recursion limits require the SVM shading system.");
  }
  xml_validate_native_fog_scene(scene, native_fog_transparent_film, has_field_input);

  scene->params.bvh_type = BVH_TYPE_STATIC;
  return native_fog_transparent_film;
}

CCL_NAMESPACE_END
