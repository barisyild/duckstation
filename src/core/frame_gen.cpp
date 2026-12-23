// SPDX-License-Identifier: (GPL-3.0 OR CC-BY-NC-ND-4.0)

#include "frame_gen.h"

#include "common/assert.h"
#include "common/bitutils.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <tuple>
#include <utility>

void FrameGen::Primitive::SetTexture(u32 command_, u32 texpage, u64 coordinates)
{
  command = static_cast<u8>(command_);

  const u64 hash = HashCombine(HashCombine(command_, texpage), 1);
  material = static_cast<u32>(hash);
  texture_signature = HashCombine(hash, coordinates) | 1u;
}

FrameGen::Vertex FrameGen::Primitive::GetVertex(u32 index, float t) const
{
  const Vertex& b = v[index];
  if (!has_motion)
    return b;

  const Vertex& a = from[index];
  const float s = 1.0f - t;
  if (!valid_w)
    return Vertex{a.x * s + b.x * t, a.y * s + b.y * t, 1.0f};

  // Interpolate the point in camera space and project it again. The projection centre cancels out.
  float a_weight = s, b_weight = t, middle_weight = 0.0f;
  if (has_middle)
  {
    a_weight = s * (1.0f - 2.0f * t);
    b_weight = t * (2.0f * t - 1.0f);
    middle_weight = 4.0f * s * t;
  }
  const Vertex& m = middle[index];
  const float w = a.w * a_weight + b.w * b_weight + m.w * middle_weight;
  return Vertex{(a.x * a.w * a_weight + b.x * b.w * b_weight + m.x * m.w * middle_weight) / w,
                (a.y * a.w * a_weight + b.y * b.w * b_weight + m.y * m.w * middle_weight) / w, w};
}

u32 FrameGen::Primitive::GetColor(u32 index, float t) const
{
  const u32 a = from_color[index];
  const u32 b = color[index];
  if (!has_motion || a == b)
    return b;

  u32 ret = 0;
  for (u32 shift = 0; shift < 24; shift += 8)
  {
    const float ca = static_cast<float>((a >> shift) & 0xFFu);
    const float cb = static_cast<float>((b >> shift) & 0xFFu);
    ret |= static_cast<u32>(ca + (cb - ca) * t + 0.5f) << shift;
  }
  return ret;
}

/// Returns twice the area of a triangle. The sign tells in which direction it is facing.
ALWAYS_INLINE static float GetArea(const FrameGen::Vertex* v)
{
  return (v[1].x - v[0].x) * (v[2].y - v[0].y) - (v[2].x - v[0].x) * (v[1].y - v[0].y);
}

u8 FrameGen::Primitive::GetCulled(float t) const
{
  static constexpr float MIN_DEPTH = 1.0f / 2048.0f;

  // The game has decided about this if it was there in both frames.
  if (matched || !has_motion || num_vertices < 3)
    return culled;

  std::array<Vertex, MAX_VERTICES> p;
  for (u32 i = 0; i < num_vertices; i++)
    p[i] = GetVertex(i, t);

  // It might have been behind the camera, or facing in the other direction.
  const std::array<Vertex, MAX_VERTICES>& visible = is_leaving ? from : v;
  u8 ret = culled;
  for (u32 i = 0; i + 3 <= num_vertices && valid_w; i++)
  {
    const bool is_behind = !(std::min({p[i].w, p[i + 1].w, p[i + 2].w}) > MIN_DEPTH);
    ret |= BoolToUInt8(is_behind || GetArea(&p[i]) * GetArea(&visible[i]) < 0.0f) << i;
  }
  return ret;
}

std::array<std::array<float, 3>, 3> FrameGen::Transform::GetRotation() const
{
  std::array<std::array<float, 3>, 3> ret;
  for (u32 row = 0; row < 3; row++)
  {
    for (u32 col = 0; col < 3; col++)
      ret[row][col] = static_cast<float>(rotation[row][col]) * (1.0f / 4096.0f);
  }
  return ret;
}

FrameGen::Vertex FrameGen::Transform::Project(const std::array<s16, 3>& model) const
{
  std::array<float, 3> p;
  for (u32 i = 0; i < 3; i++)
  {
    p[i] = static_cast<float>(translation[i]) +
           (static_cast<float>(rotation[i][0]) * model[0] + static_cast<float>(rotation[i][1]) * model[1] +
            static_cast<float>(rotation[i][2]) * model[2]) *
             (1.0f / 4096.0f);
  }
  const float z = std::max(p[2], projection.scale_y * 0.5f);
  return Vertex{std::clamp(p[0] * projection.scale_x / z + projection.offset_x, -1024.0f, 1023.0f),
                std::clamp(p[1] * projection.scale_y / z + projection.offset_y, -1024.0f, 1023.0f), z / 32768.0f};
}

float FrameGen::Transform::GetScale() const
{
  const std::array<s16, 3>& row = rotation[2];
  return std::sqrt(static_cast<float>(row[0]) * row[0] + static_cast<float>(row[1]) * row[1] +
                   static_cast<float>(row[2]) * row[2]) *
         (1.0f / 4096.0f);
}

FrameGen::Primitive& FrameGen::List::AddPrimitive(u32 address, u32 num_vertices)
{
  Primitive& prim = m_primitives.emplace_back();
  prim = {};
  prim.address = address;
  prim.num_vertices = static_cast<u8>(num_vertices);
  prim.point.fill(Point::NONE);
  return prim;
}

u16 FrameGen::List::AddEnvironment(const Environment& environment)
{
  if ((m_environments.empty() || m_environments.back() != environment) && m_environments.size() < 0x10000u)
    m_environments.push_back(environment);
  return static_cast<u16>(m_environments.size() - 1);
}

FrameGen::Origins FrameGen::List::AddOrigins(std::span<const u32> values)
{
  const Origins ret = {static_cast<u32>(m_origins.size()), static_cast<u32>(values.size())};
  m_origins.insert(m_origins.end(), values.begin(), values.end());
  return ret;
}

u32 FrameGen::List::AddPart(const Part& part)
{
  // Games can switch between two objects as often as they want.
  const std::span<const u32> origins = GetOrigins(part.translation_origins);
  u64 key = 1;
  for (const s32 i : part.transform.translation)
    key = HashCombine(key, static_cast<u32>(i));
  for (const std::array<s16, 3>& row : part.transform.rotation)
    key = HashCombine(key, ZeroExtend64(static_cast<u16>(row[0])) | (ZeroExtend64(static_cast<u16>(row[1])) << 16) |
                             (ZeroExtend64(static_cast<u16>(row[2])) << 32));
  for (const u32 i : origins)
    key = HashCombine(key, i);

  const auto [it, inserted] = m_part_indices.emplace(key, static_cast<u32>(m_parts.size()));
  m_current_part = it->second;
  if (inserted)
    m_parts.push_back(part);
  return m_current_part;
}

FrameGen::Point& FrameGen::List::AddPoint(bool is_projected)
{
  m_parts[m_current_part].is_projected |= is_projected;
  Point& point = m_points.emplace_back();
  point.part = m_current_part;
  m_points_serial = 0;
  return point;
}

void FrameGen::List::CopyPoints(const List& other)
{
  m_parts = other.m_parts;
  m_part_indices = other.m_part_indices;
  m_current_part = other.m_current_part;
  m_points = other.m_points;
  m_origins = other.m_origins;
  m_points_serial = other.m_points_serial;
}

void FrameGen::List::FinishPoints()
{
  static u32 s_last_serial = 0;
  s_last_serial += (s_last_serial == 0xFFFFFFFFu) ? 2 : 1;
  m_points_serial = s_last_serial;
}

void FrameGen::List::Clear()
{
  m_words.clear();
  m_primitives.clear();
  m_environments.clear();
  m_parts.clear();
  m_part_indices.clear();
  m_points.clear();
  m_points_serial = 0;
  m_origins.clear();
  m_additions.clear();
  m_num_executed_words = 0;
  m_valid = true;
}

void FrameGen::List::Finish(u32 num_pending_words)
{
  static u32 s_last_serial = 0;
  m_serial = ++s_last_serial;
  m_num_executed_words = m_words.size() - std::min<size_t>(m_words.size(), num_pending_words);
}

void FrameGen::List::GoBackTo(const Position& pos)
{
  DebugAssert(pos.num_words <= m_words.size() && pos.num_primitives <= m_primitives.size() &&
              pos.num_environments <= m_environments.size());
  m_words.resize(pos.num_words);
  m_primitives.resize(pos.num_primitives);
  m_environments.resize(pos.num_environments);
  m_parts.clear();
  m_part_indices.clear();
  m_points.clear();
  m_points_serial = 0;
  m_origins.clear();
  m_additions.clear();
  m_num_executed_words = 0;
  m_valid = pos.valid;
}

//////////////////////////////////////////////////////////////////////////

void FrameGen::Matcher::Index::Reset(size_t num_entries)
{
  const size_t size = std::bit_ceil(std::max<size_t>(num_entries * 2, 64));
  if (m_buckets.size() < size)
  {
    m_buckets.assign(size, {});
    m_generation = 0;
  }
  if (++m_generation == 0)
  {
    std::fill(m_buckets.begin(), m_buckets.end(), Bucket{});
    m_generation = 1;
  }
  if (m_next.size() < num_entries)
    m_next.resize(num_entries);
}

/// Entries with the same key stay in the order in which they were added.
void FrameGen::Matcher::Index::Insert(u64 key, u32 entry)
{
  const size_t mask = m_buckets.size() - 1;
  size_t i = static_cast<size_t>(key ^ (key >> 29)) & mask;
  while (m_buckets[i].generation == m_generation && m_buckets[i].key != key)
    i = (i + 1) & mask;

  Bucket& bucket = m_buckets[i];
  if (bucket.generation != m_generation)
    bucket = Bucket{key, entry, entry, m_generation};
  else
    m_next[std::exchange(bucket.last, entry)] = entry;
  m_next[entry] = NONE;
}

u32 FrameGen::Matcher::Index::Find(u64 key) const
{
  const size_t mask = m_buckets.size() - 1;
  size_t i = static_cast<size_t>(key ^ (key >> 29)) & mask;
  while (m_buckets[i].generation == m_generation && m_buckets[i].key != key)
    i = (i + 1) & mask;
  return (m_buckets[i].generation == m_generation) ? m_buckets[i].first : NONE;
}

/// Where a point of a model is in front of the camera.
static std::array<float, 3> TransformPoint(const FrameGen::Transform& t, const std::array<float, 3>& p)
{
  std::array<float, 3> ret;
  for (u32 i = 0; i < 3; i++)
  {
    ret[i] = static_cast<float>(t.translation[i]) +
             (static_cast<float>(t.rotation[i][0]) * p[0] + static_cast<float>(t.rotation[i][1]) * p[1] +
              static_cast<float>(t.rotation[i][2]) * p[2]) *
               (1.0f / 4096.0f);
    if (!t.has_fraction)
      ret[i] = std::floor(ret[i]);
  }
  return ret;
}

/// Where a point in front of the camera is on the screen. The depth is negative if it's behind the camera.
static FrameGen::Vertex ProjectPoint(const FrameGen::Projection& projection, const std::array<float, 3>& p)
{
  const float z = (std::abs(p[2]) < 1.0f) ? 1.0f : p[2];
  return FrameGen::Vertex{p[0] * projection.scale_x / z + projection.offset_x,
                          p[1] * projection.scale_y / z + projection.offset_y, z * (1.0f / 32768.0f)};
}

/// The console can only draw what is within these limits. Everything else ends up at the wrong place.
static bool IsWithinLimits(const FrameGen::Vertex& v, const FrameGen::Projection& projection)
{
  return (std::abs(v.x) < 1023.0f && std::abs(v.y) < 1023.0f && v.w * 32768.0f > projection.scale_y * 0.5f);
}

static std::array<float, 3> GetModelPosition(const FrameGen::Point& point)
{
  return {static_cast<float>(point.model[0]), static_cast<float>(point.model[1]), static_cast<float>(point.model[2])};
}

static std::array<float, 3> Add(const std::array<float, 3>& a, const std::array<float, 3>& b, float scale = 1.0f)
{
  return {a[0] + b[0] * scale, a[1] + b[1] * scale, a[2] + b[2] * scale};
}

static std::array<float, 3> Scale(const std::array<float, 3>& v, float scale)
{
  return {v[0] * scale, v[1] * scale, v[2] * scale};
}

static float GetLength(const std::array<float, 3>& v)
{
  return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
}

static u64 GetModelKey(u32 part, const std::array<float, 3>& p)
{
  u64 key = part;
  for (const float i : p)
    key = (key << 16) | static_cast<u16>(static_cast<s32>(std::floor(i + 0.5f)));
  return key * UINT64_C(0x9E3779B97F4A7C15);
}

static u32 GetPart(u64 token)
{
  return static_cast<u32>(token) & 0x7FFFFFFFu;
}

template<typename T>
static T GetMedian(std::vector<T>& values)
{
  const auto middle = values.begin() + values.size() / 2;
  std::nth_element(values.begin(), middle, values.end());
  return *middle;
}

void FrameGen::Matcher::Reset()
{
  m_matched_points = {};
  m_camera.valid = false;
  m_camera_speed = UNKNOWN_SPEED;
  m_last_serial = 0;
}

void FrameGen::Matcher::PreparePoints(const List& list, ListState* state, Index* positions)
{
  const std::vector<Point>& points = list.GetPoints();

  state->parts.assign(list.GetParts().size(), PartState{.counterpart = NONE});
  state->points.assign(points.size(), PointState{.counterpart = NONE, .representative = NONE, .unit = 1.0f});
  state->positions.resize(points.size());
  positions->Reset(points.size());
  for (u32 i = 0; i < static_cast<u32>(points.size()); i++)
  {
    state->parts[points[i].part].num_points++;
    state->positions[i] = TransformPoint(list.GetParts()[points[i].part].transform, GetModelPosition(points[i]));

    // Points which are used more than once are often transformed again every time.
    const u64 key = GetModelKey(points[i].part, GetModelPosition(points[i]));
    const u32 first = positions->Find(key);
    if (first == NONE)
      positions->Insert(key, i);
    state->points[i].representative = (first == NONE) ? i : first;
  }
  FindSources(list, state);

  u32 first_point = 0;
  for (PartState& part : state->parts)
  {
    part.first_point = first_point;
    first_point += std::exchange(part.num_points, 0);
  }
  state->sorted_points.resize(points.size());
  for (u32 i = 0; i < static_cast<u32>(points.size()); i++)
  {
    PartState& part = state->parts[points[i].part];
    state->sorted_points[part.first_point + part.num_points++] = i;
  }
}

void FrameGen::Matcher::PreparePrimitives(const List& list, ListState* state)
{
  // Memory for primitives is allocated in the order in which the game walks through its objects. That's more stable
  // than the order in which they are drawn.
  const std::vector<Primitive>& prims = list.GetPrimitives();
  const std::vector<Point>& points = list.GetPoints();
  std::vector<u64> order(prims.size());
  for (u32 i = 0; i < static_cast<u32>(prims.size()); i++)
  {
    order[i] = (ZeroExtend64(prims[i].address) << 32) | i;
    for (u32 j = 0; j < prims[i].num_vertices; j++)
    {
      if (prims[i].point[j] != Point::NONE)
        state->parts[points[prims[i].point[j]].part].num_primitives++;
    }
  }
  std::sort(order.begin(), order.end());
  state->prim_order.resize(prims.size());
  for (size_t i = 0; i < prims.size(); i++)
    state->prim_order[i] = static_cast<u32>(order[i]);
  state->prim_counterparts.assign(prims.size(), NONE);
}

std::span<const u32> FrameGen::Matcher::GetPoints(const ListState& state, u32 part)
{
  return std::span<const u32>(state.sorted_points).subspan(state.parts[part].first_point, state.parts[part].num_points);
}

//////////////////////////////////////////////////////////////////////////

/// Lists what the parts were made from. The upper half is the same for things which come from the same place.
void FrameGen::Matcher::AddTokens(const List& list, const ListState& state, u32 list_bit)
{
  static constexpr u32 NUM_MODEL_TOKENS = 16;

  const auto add = [this, list_bit](TokenType type, u32 address, u32 part) {
    m_tokens.push_back((ZeroExtend64((static_cast<u32>(type) << 29) | address) << 32) | (list_bit << 31) | part);
  };

  std::array<std::pair<u32, u32>, NUM_MODEL_TOKENS> smallest;
  for (u32 i = 0; i < static_cast<u32>(list.GetParts().size()); i++)
  {
    const Part& part = list.GetParts()[i];
    for (const u32 origin : list.GetOrigins(part.translation_origins))
    {
      if ((origin & List::POINT_ORIGIN) == 0)
        add(TokenType::Translation, origin, i);
    }
    for (const u32 origin : list.GetOrigins(part.rotation_origins))
    {
      if ((origin & List::POINT_ORIGIN) == 0)
        add(TokenType::Rotation, origin, i);
    }

    // There are far too many points for looking at all of them. This always takes the same ones, as long as they exist.
    u32 count = 0;
    for (const u32 index : GetPoints(state, i))
    {
      for (const u32 origin : list.GetOrigins(list.GetPoints()[index].origins))
      {
        if ((origin & List::POINT_ORIGIN) != 0)
          continue;

        const std::pair<u32, u32> value = {origin * 0x9E3779B1u, origin};
        if (count == NUM_MODEL_TOKENS && value.first > smallest.back().first)
          continue;

        const auto end = smallest.begin() + count;
        const auto it = std::lower_bound(smallest.begin(), end, value);
        if (it == smallest.end() || (it != end && *it == value))
          continue;
        count = std::min(count + 1, NUM_MODEL_TOKENS);
        std::move_backward(it, smallest.begin() + count - 1, smallest.begin() + count);
        *it = value;
      }
    }
    for (u32 j = 0; j < count; j++)
      add(TokenType::Model, smallest[j].second, i);
  }
}

void FrameGen::Matcher::AcceptParts(u32 prev_part, u32 cur_part)
{
  m_prev_state.parts[prev_part].counterpart = cur_part;
  m_cur_state.parts[cur_part].counterpart = prev_part;
}

/// Returns the average position of the points in front of the camera.
FrameGen::Matcher::Vector FrameGen::Matcher::GetCenter(const ListState& state, std::span<const u32> points)
{
  static constexpr size_t MAX_SAMPLES = 32;

  Vector center = {};
  const size_t count = std::min(points.size(), MAX_SAMPLES);
  for (size_t i = 0; i < count; i++)
    center = Add(center, state.positions[points[i * points.size() / count]], 1.0f / static_cast<float>(count));
  return center;
}

/// How far a part has moved on the screen, in pixels. This is just an estimate.
float FrameGen::Matcher::GetDistance(u32 prev_part, u32 cur_part) const
{
  static constexpr u32 NUM_SAMPLES = 8;
  const std::span<const u32> prev = GetPoints(m_prev_state, prev_part), cur = GetPoints(m_cur_state, cur_part);
  const auto get_center = [](const List& list, std::span<const u32> points) {
    Vertex center = {};
    const u32 count = std::min(static_cast<u32>(points.size()), NUM_SAMPLES);
    for (u32 i = 0; i < count; i++)
    {
      const Vertex& v = list.GetPoints()[points[i * points.size() / count]].v;
      center = Vertex{center.x + v.x / static_cast<float>(count), center.y + v.y / static_cast<float>(count),
                      center.w + v.w / static_cast<float>(count)};
    }
    return center;
  };
  if (prev.empty() || cur.empty())
    return std::numeric_limits<float>::max();

  const Vertex a = get_center(*m_prev, prev), b = get_center(*m_cur, cur);
  const float depth = std::abs(std::log(std::max(a.w, 1e-5f) / std::max(b.w, 1e-5f)));
  return std::abs(a.x - b.x) + std::abs(a.y - b.y) + depth * 100.0f;
}

void FrameGen::Matcher::MatchParts()
{
  /// How much an address tells, depending on what it was used for.
  static constexpr std::array<float, static_cast<size_t>(TokenType::Count)> TYPE_WEIGHTS = {{1.0f, 0.3f, 0.3f}};

  /// Dozens of objects are normal, but some games use a new transform for every single particle.
  static constexpr u32 MAX_PARTS = 1024;

  /// Without knowing that it's the same object, it has to be the same model at nearly the same place.
  static constexpr float MAX_DISTANCE = 32.0f;
  static constexpr float MIN_SCORE = 0.3f;
  static constexpr float MIN_COMMON = 0.6f;
  static constexpr u32 MIN_LARGE_MODEL = 128;

  const u32 num_prev = std::min(static_cast<u32>(m_prev_state.parts.size()), MAX_PARTS);
  const u32 num_cur = std::min(static_cast<u32>(m_cur_state.parts.size()), MAX_PARTS);
  if (num_prev == 0 || num_cur == 0)
    return;

  m_tokens.clear();
  AddTokens(*m_prev, m_prev_state, 0);
  AddTokens(*m_cur, m_cur_state, 1);
  std::sort(m_tokens.begin(), m_tokens.end());

  // Something that everything else was made from as well doesn't tell anything. If it only exists in one of the frames,
  // then it isn't known what it has been in the other one: when an angle changes, the sine comes from a different
  // place.
  struct Weights
  {
    float all;
    float translation;
    float unique_translation; ///< Not used for any other part.
    float unique_model;
  };
  std::vector<Weights> prev_weights(num_prev, Weights{}), cur_weights(num_cur, Weights{});
  std::vector<Weights> pair_weights(static_cast<size_t>(num_prev) * num_cur, Weights{});
  std::vector<u8> prev_has_position(num_prev, 0), cur_has_position(num_cur, 0);
  const float num_parts = static_cast<float>(std::max(num_prev, num_cur));
  for (size_t i = 0; i < m_tokens.size();)
  {
    const u32 key = static_cast<u32>(m_tokens[i] >> 32);
    size_t first_cur = i;
    while (first_cur < m_tokens.size() && static_cast<u32>(m_tokens[first_cur] >> 32) == key &&
           (m_tokens[first_cur] & 0x80000000u) == 0)
    {
      first_cur++;
    }
    size_t end = first_cur;
    while (end < m_tokens.size() && static_cast<u32>(m_tokens[end] >> 32) == key)
      end++;

    const std::span<const u64> prev = std::span<const u64>(m_tokens).subspan(i, first_cur - i);
    const std::span<const u64> cur = std::span<const u64>(m_tokens).subspan(first_cur, end - first_cur);
    i = end;

    const TokenType type = static_cast<TokenType>(key >> 29);
    const float count = static_cast<float>(std::max(prev.size(), cur.size()));
    if (count * 2.0f > num_parts && num_parts > 4.0f)
      continue;

    if (type == TokenType::Translation)
    {
      for (const u64 token : prev)
      {
        if (GetPart(token) < num_prev)
          prev_has_position[GetPart(token)] = 1;
      }
      for (const u64 token : cur)
      {
        if (GetPart(token) < num_cur)
          cur_has_position[GetPart(token)] = 1;
      }
    }
    if (prev.empty() || cur.empty())
      continue;

    const float weight = std::log((num_parts + 1.0f) / count) * TYPE_WEIGHTS[static_cast<size_t>(type)];
    const Weights weights = {weight, (type == TokenType::Translation) ? weight : 0.0f,
                             (type == TokenType::Translation && count == 1.0f) ? weight : 0.0f,
                             (type == TokenType::Model && count == 1.0f) ? weight : 0.0f};
    const auto add = [&weights](Weights& dst) {
      dst.all += weights.all;
      dst.translation += weights.translation;
      dst.unique_translation += weights.unique_translation;
      dst.unique_model += weights.unique_model;
    };
    for (const u64 token : prev)
    {
      if (GetPart(token) < num_prev)
        add(prev_weights[GetPart(token)]);
    }
    for (const u64 token : cur)
    {
      if (GetPart(token) >= num_cur)
        continue;
      add(cur_weights[GetPart(token)]);
      for (const u64 other : prev)
      {
        if (GetPart(other) < num_prev)
          add(pair_weights[static_cast<size_t>(GetPart(token)) * num_prev + GetPart(other)]);
      }
    }
  }

  m_pairs.clear();
  for (u32 cur = 0; cur < num_cur; cur++)
  {
    for (u32 prev = 0; prev < num_prev; prev++)
    {
      const Weights& common = pair_weights[static_cast<size_t>(cur) * num_prev + prev];
      if (common.all <= 0.0f || m_prev->GetParts()[prev].is_projected != m_cur->GetParts()[cur].is_projected)
        continue;

      // Objects of the same kind have some addresses in common, but not those of the position.
      const Weights &a = prev_weights[prev], &b = cur_weights[cur];
      const bool is_same_position =
        (common.translation > 0.0f && common.translation >= std::max(a.translation, b.translation) * MIN_COMMON);

      // The way in which the position is calculated can change, for example when the camera does something else. But
      // there is only one level.
      const bool is_same_model =
        (common.unique_model > 0.0f && common.unique_model * 2.0f > std::max(a.unique_model, b.unique_model) &&
         std::min(m_prev_state.parts[prev].num_points, m_cur_state.parts[cur].num_points) >= MIN_LARGE_MODEL);

      const float score = common.all / (a.all + b.all - common.all);
      const float distance = GetDistance(prev, cur);
      const bool has_position = (prev_has_position[prev] && cur_has_position[cur]);
      if (score < MIN_SCORE || (has_position && !is_same_position && !is_same_model && distance > MAX_DISTANCE))
        continue;

      // Animals which walk in the same way use the same model as well, so take those with the right position first.
      // Several parts of an object can have everything in common, then it has to be the closest one.
      m_pairs.push_back(PartPair{score + (is_same_position ? 1.0f : 0.0f) + 0.05f / (1.0f + distance * 0.05f), prev,
                                 cur, common.unique_translation > 0.0f,
                                 is_same_model && common.unique_translation <= 0.0f});
    }
  }
  std::sort(m_pairs.begin(), m_pairs.end(), [](const PartPair& l, const PartPair& r) {
    return std::tie(r.score, l.cur, l.prev) < std::tie(l.score, r.cur, r.prev);
  });
  for (const PartPair& pair : m_pairs)
  {
    if (m_prev_state.parts[pair.prev].counterpart == NONE && m_cur_state.parts[pair.cur].counterpart == NONE)
    {
      AcceptParts(pair.prev, pair.cur);
      m_cur_state.parts[pair.cur].is_unique = pair.is_unique;
      m_cur_state.parts[pair.cur].is_level = pair.is_level;
    }
  }

  // The rest does not have anything that belongs to it alone, like the world. But it's still in the same place in the
  // program.
  const auto get_code = [](const List& list, const ListState& state, u32 part) {
    const std::span<const u32> points = GetPoints(state, part);
    return points.empty() ? 0u : list.GetPoints()[points[0]].code;
  };
  u32 next_prev = 0;
  for (u32 cur = 0; cur < static_cast<u32>(m_cur_state.parts.size()); cur++)
  {
    if (const u32 counterpart = m_cur_state.parts[cur].counterpart; counterpart != NONE)
    {
      next_prev = counterpart + 1;
      continue;
    }

    const u32 code = get_code(*m_cur, m_cur_state, cur);
    for (u32 prev = next_prev; prev < static_cast<u32>(m_prev_state.parts.size()); prev++)
    {
      if (m_prev_state.parts[prev].counterpart != NONE)
        break;
      if (get_code(*m_prev, m_prev_state, prev) != code ||
          m_prev->GetParts()[prev].is_projected != m_cur->GetParts()[cur].is_projected ||
          (prev < num_prev && cur < num_cur && (prev_has_position[prev] || cur_has_position[cur])))
      {
        continue;
      }

      AcceptParts(prev, cur);
      next_prev = prev + 1;
      break;
    }
  }
}

//////////////////////////////////////////////////////////////////////////

void FrameGen::Matcher::MatchPoints(u32 prev_part, u32 cur_part)
{
  const std::span<const u32> prev = GetPoints(m_prev_state, prev_part), cur = GetPoints(m_cur_state, cur_part);
  const std::vector<Point>&prev_points = m_prev->GetPoints(), &cur_points = m_cur->GetPoints();
  const auto accept = [this, prev, cur](size_t prev_index, size_t cur_index) {
    m_cur_state.points[cur[cur_index]].counterpart = prev[prev_index];
    if (u32& counterpart = m_prev_state.points[prev[prev_index]].counterpart; counterpart == NONE)
      counterpart = cur[cur_index];
  };
  const auto accept_all = [this, &accept, cur]() {
    for (size_t i = 0; i < cur.size(); i++)
    {
      if (!m_cur_state.points[cur[i]].is_in_swarm)
        accept(i, i);
    }
  };

  // Most things don't change at all.
  bool is_same_code = (prev.size() == cur.size()), is_same_model = is_same_code;
  for (size_t i = 0; i < cur.size() && is_same_code; i++)
  {
    const Point &a = prev_points[prev[i]], &b = cur_points[cur[i]];
    is_same_code &= (a.code == b.code);
    is_same_model &= (a.model == b.model);
  }
  if (is_same_code && is_same_model)
  {
    accept_all();
    return;
  }

  // An address belongs to a point if the others don't use it, and it isn't new.
  size_t num_origins = 0;
  for (const u32 i : prev)
    num_origins += prev_points[i].origins.count + prev_points[i].more_origins.count;
  for (const u32 i : cur)
    num_origins += cur_points[i].origins.count + cur_points[i].more_origins.count;
  m_index.Reset(num_origins);
  m_address_counts.clear();
  for (const u32 i : prev)
  {
    for (const Origins& origins : {prev_points[i].origins, prev_points[i].more_origins})
    {
      for (const u32 origin : m_prev->GetOrigins(origins))
      {
        if (const u32 entry = m_index.Find(origin); entry != NONE)
        {
          m_address_counts[entry][0]++;
          continue;
        }
        m_index.Insert(origin, static_cast<u32>(m_address_counts.size()));
        m_address_counts.push_back({1u, 0u});
      }
    }
  }
  for (const u32 i : cur)
  {
    for (const Origins& origins : {cur_points[i].origins, cur_points[i].more_origins})
    {
      for (const u32 origin : m_cur->GetOrigins(origins))
      {
        if (const u32 entry = m_index.Find(origin); entry != NONE)
        {
          m_address_counts[entry][1]++;
          continue;
        }
        m_index.Insert(origin, static_cast<u32>(m_address_counts.size()));
        m_address_counts.push_back({0u, 1u});
      }
    }
  }

  // It's a different model if nearly everything comes from somewhere else, and there is also more or less of it.
  // Then those few addresses which are the same don't say anything about the points.
  if (prev.size() != cur.size())
  {
    static constexpr size_t MIN_COMMON_FRACTION = 8;
    size_t num_prev = 0, num_cur = 0, num_common = 0;
    for (const std::array<u32, 2>& counts : m_address_counts)
    {
      num_prev += BoolToUInt32(counts[0] != 0);
      num_cur += BoolToUInt32(counts[1] != 0);
      num_common += BoolToUInt32(counts[0] != 0 && counts[1] != 0);
    }
    if (num_common * MIN_COMMON_FRACTION < std::min(num_prev, num_cur))
      return;
  }

  const auto get_key = [this, &prev, &cur](const List& list, const Origins& origins) {
    u64 key = 0;
    for (const u32 origin : list.GetOrigins(origins))
    {
      if ((origin & List::POINT_ORIGIN) != 0)
      {
        // Other points have been transformed before, so their counterparts are known already.
        const u32 source = origin & ~List::POINT_ORIGIN;
        const ListState& state = (&list == m_prev) ? m_prev_state : m_cur_state;
        const u32 counterpart = state.points[source].counterpart;
        if (counterpart != NONE)
        {
          key = HashCombine(key,
                            List::POINT_ORIGIN | ((&list == m_prev) ? state.points[source].representative :
                                                                      m_prev_state.points[counterpart].representative));
        }
        continue;
      }

      const u32 entry = m_index.Find(origin);
      if (m_address_counts[entry][0] == 0 || m_address_counts[entry][1] == 0)
        continue;
      if (cur.size() > 1 &&
          (m_address_counts[entry][0] * 2 > prev.size() || m_address_counts[entry][1] * 2 > cur.size()))
        continue;
      key = HashCombine(key, origin + 1);
    }
    return key;
  };
  const auto get_keys = [&get_key](const List& list, const Point& point) {
    const u64 key = get_key(list, point.origins);
    const u64 more = (point.more_origins.count > 0) ? get_key(list, point.more_origins) : 0;
    const u64 structure = (key != 0) ? HashCombine(key, point.structure) : 0;
    return PointKeys{key, ((key | more) != 0) ? HashCombine(HashCombine(key, point.structure), more) : 0, structure};
  };
  std::vector<PointKeys>&prev_keys = m_prev_keys, &cur_keys = m_cur_keys;
  prev_keys.resize(prev.size());
  for (size_t i = 0; i < prev.size(); i++)
    prev_keys[i] = get_keys(*m_prev, prev_points[prev[i]]);
  cur_keys.resize(cur.size());
  for (size_t i = 0; i < cur.size(); i++)
    cur_keys[i] = get_keys(*m_cur, cur_points[cur[i]]);

  // If a polygon is cut, then the new points were made from the same addresses as the others, but in a different way.
  const auto add_keys = [this, &prev_keys](u64 PointKeys::*key) {
    m_index.Reset(prev_keys.size());
    for (u32 i = 0; i < static_cast<u32>(prev_keys.size()); i++)
    {
      if (prev_keys[i].*key != 0)
        m_index.Insert(prev_keys[i].*key, i);
    }
  };
  add_keys(&PointKeys::precise);
  MatchSwarms(prev_part, cur_part);

  // If the game has done exactly the same again, then it was with the same points, unless the addresses disagree.
  // Animated models usually have a different place in memory for every step of the animation.
  if (is_same_code)
  {
    size_t num_same = 0, num_different = 0;
    for (size_t i = 0; i < cur.size(); i++)
    {
      const bool is_same = (cur_keys[i].precise == prev_keys[i].precise);
      if (cur_keys[i].precise == 0 || m_cur_state.points[cur[i]].is_in_swarm)
        continue;
      num_same += BoolToUInt32(is_same);
      num_different += BoolToUInt32(!is_same && m_index.Find(cur_keys[i].precise) != NONE);
    }
    if (num_same >= num_different)
    {
      accept_all();
      return;
    }
  }

  // Take the one which comes next if there are several.
  const size_t num_steps = cur.size();
  m_steps.assign(num_steps, NONE);
  u32 next = 0;
  for (size_t i = 0; i < cur.size(); i++, next++)
  {
    if (cur_keys[i].precise == 0 || m_cur_state.points[cur[i]].is_in_swarm)
      continue;

    u32 best = NONE, best_distance = NONE;
    for (u32 j = m_index.Find(cur_keys[i].precise); j != NONE; j = m_index.Next(j))
    {
      const u32 distance = (j >= next) ? (j - next) : (next - j);
      if (distance < best_distance)
      {
        best_distance = distance;
        best = j;
      }
    }
    if (best == NONE)
      continue;
    m_steps[i] = best;
    next = best;
  }

  // The others could have been calculated in a different way. But that's only possible if there is no doubt about it:
  // new points between two others were made from the same addresses as these.
  for (u64 PointKeys::*const key : {&PointKeys::structure, &PointKeys::key})
  {
    // Copies at the same position are the same point.
    static constexpr u32 SEVERAL = NONE - 1;
    const auto find_unique = [this](const std::vector<PointKeys>& keys, const ListState& state,
                                    std::span<const u32> points, u64 value) {
      u32 result = NONE;
      for (u32 i = m_index.Find(value); i != NONE; i = m_index.Next(i))
      {
        const u32 representative = state.points[points[i]].representative;
        if (result != NONE && result != representative)
          return SEVERAL;
        result = representative;
      }
      return result;
    };

    m_is_used.assign(prev_points.size(), 0);
    m_unmatched.clear();
    for (u32 i = 0; i < static_cast<u32>(cur.size()); i++)
    {
      if (m_steps[i] != NONE)
        m_is_used[m_prev_state.points[prev[m_steps[i]]].representative] = 1;
      else if (cur_keys[i].*key != 0 && !m_cur_state.points[cur[i]].is_in_swarm)
        m_unmatched.push_back(i);
    }
    if (m_unmatched.empty())
      break;

    m_index.Reset(cur.size());
    for (u32 i = 0; i < static_cast<u32>(cur.size()); i++)
    {
      if (cur_keys[i].*key != 0)
        m_index.Insert(cur_keys[i].*key, i);
    }
    std::erase_if(m_unmatched,
                  [&](u32 i) { return (find_unique(cur_keys, m_cur_state, cur, cur_keys[i].*key) == SEVERAL); });

    add_keys(key);
    for (const u32 i : m_unmatched)
    {
      const u32 unique = find_unique(prev_keys, m_prev_state, prev, cur_keys[i].*key);
      if (unique < SEVERAL && !m_is_used[unique])
        m_steps[i] = m_index.Find(cur_keys[i].*key);
    }
  }

  // Waves for example are read from a table, and that's at a different position in every frame. So if the addresses
  // disagree with the order, then the one which needs less motion is right.
  if (is_same_code)
  {
    const auto get_change = [this, prev, cur](bool in_order) {
      std::array<std::vector<float>, 3> offsets;
      for (size_t i = 0; i < cur.size(); i++)
      {
        const u32 step = in_order ? static_cast<u32>(i) : m_steps[i];
        if (step == NONE)
          continue;
        const Vector offset = Add(m_prev_state.positions[prev[step]], m_cur_state.positions[cur[i]], -1.0f);
        for (u32 j = 0; j < 3; j++)
          offsets[j].push_back(offset[j]);
      }
      float change = 0.0f;
      for (std::vector<float>& values : offsets)
      {
        if (values.empty())
          return std::numeric_limits<float>::max();
        const float median = GetMedian(values);
        for (float& value : values)
          value = std::abs(value - median);
        change += GetMedian(values);
      }
      return change;
    };
    if (get_change(true) <= get_change(false))
    {
      accept_all();
      return;
    }
  }
  // The game can also use the same transform for several things which have nothing to do with each other. If there is
  // only one point which was made in this way, then it doesn't matter what the others do.
  add_keys(&PointKeys::precise);
  for (size_t i = 0; i < num_steps; i++)
  {
    if (m_steps[i] == NONE)
      continue;
    accept(m_steps[i], i);

    const u32 first = m_prev_state.points[prev[m_steps[i]]].representative;
    bool is_unique = (cur_keys[i].precise != 0 && cur_keys[i].precise == prev_keys[m_steps[i]].precise);
    for (u32 j = is_unique ? m_index.Find(cur_keys[i].precise) : NONE; j != NONE && is_unique; j = m_index.Next(j))
      is_unique = (m_prev_state.points[prev[j]].representative == first);
    m_cur_state.points[cur[i]].is_unique = is_unique;
  }
  m_index.Reset(cur.size());
  for (u32 i = 0; i < static_cast<u32>(cur.size()); i++)
  {
    PointState& point = m_cur_state.points[cur[i]];
    if (cur_keys[i].precise == 0)
      continue;
    if (const u32 other = m_index.Find(cur_keys[i].precise); other == NONE)
      m_index.Insert(cur_keys[i].precise, i);
    else if (m_cur_state.points[cur[other]].representative != point.representative)
      m_cur_state.points[cur[other]].is_unique = point.is_unique = false;
  }

  // What is between two of them belongs together as well, if it's the same number on both sides and nothing is known
  // about them.
  for (size_t i = 0; i < cur.size(); i++)
  {
    if (m_steps[i] != NONE)
      continue;

    size_t end = i;
    while (end < cur.size() && m_steps[end] == NONE)
      end++;
    const size_t first_prev = (i > 0) ? (m_steps[i - 1] + 1) : 0;
    const size_t end_prev = (end < cur.size()) ? m_steps[end] : prev.size();
    if (end_prev == first_prev + (end - i))
    {
      for (size_t j = i; j < end; j++)
      {
        const size_t k = first_prev + j - i;
        if (prev_keys[k].precise == 0 && cur_keys[j].precise == 0 &&
            prev_points[prev[k]].code == cur_points[cur[j]].code)
          accept(k, j);
      }
    }
    i = end;
  }
}

/// Rain, snow and stars are lots of points which were all made in the same way from the same addresses. Some of them
/// are missing in every frame, so the order doesn't tell which one it is. But they all move together, and that does.
void FrameGen::Matcher::MatchSwarms(u32 prev_part, u32 cur_part)
{
  static constexpr u32 MIN_POINTS = 8;
  static constexpr u32 MAX_SAMPLES = 8;
  static constexpr u32 MAX_SHIFT = 4;
  static constexpr u32 MAX_CANDIDATES = 4;
  static constexpr u32 MAX_TESTED = 64;

  const std::span<const u32> prev = GetPoints(m_prev_state, prev_part), cur = GetPoints(m_cur_state, cur_part);
  const std::vector<Point>&prev_points = m_prev->GetPoints(), &cur_points = m_cur->GetPoints();
  if (prev.size() < MIN_POINTS || cur.size() < MIN_POINTS)
    return;

  // Those with the same key are in the same list of the index.
  std::vector<std::pair<u32, u32>> members;
  members.reserve(cur.size());
  for (u32 i = 0; i < static_cast<u32>(cur.size()); i++)
  {
    const u32 first = (m_cur_keys[i].precise != 0) ? m_index.Find(m_cur_keys[i].precise) : NONE;
    if (first != NONE && m_index.Next(first) != NONE)
      members.emplace_back(first, i);
  }
  std::sort(members.begin(), members.end());

  using Offset = std::array<s32, 3>;
  std::vector<u32> group;
  std::vector<Offset> offsets;
  std::vector<std::pair<u32, Offset>> candidates;
  for (size_t begin = 0, end; begin < members.size(); begin = end)
  {
    for (end = begin + 1; end < members.size() && members[end].first == members[begin].first;)
      end++;
    group.clear();
    for (u32 i = members[begin].first; i != NONE; i = m_index.Next(i))
      group.push_back(i);
    const u32 num_prev = static_cast<u32>(group.size()), num_cur = static_cast<u32>(end - begin);
    if (num_prev < MIN_POINTS || num_cur < MIN_POINTS)
      continue;

    // Only a few are missing at the beginning and at the end.
    offsets.clear();
    offsets.push_back({});
    const auto add_offset = [&](u32 prev_index, u32 cur_index) {
      if (prev_index >= num_prev)
        return;
      const std::array<s16, 3>&from = prev_points[prev[group[prev_index]]].model,
                            &to = cur_points[cur[members[begin + cur_index].second]].model;
      offsets.push_back({from[0] - to[0], from[1] - to[1], from[2] - to[2]});
    };
    for (u32 i = 0; i < std::min(num_cur, MAX_SAMPLES); i++)
    {
      for (u32 shift = 0; shift <= MAX_SHIFT * 2; shift++)
      {
        add_offset(i + shift - MAX_SHIFT, i);
        add_offset(num_prev - 1 - i + shift - MAX_SHIFT, num_cur - 1 - i);
      }
    }
    std::sort(offsets.begin(), offsets.end());
    candidates.clear();
    for (size_t i = 0, next; i < offsets.size(); i = next)
    {
      for (next = i + 1; next < offsets.size() && offsets[next] == offsets[i];)
        next++;
      candidates.emplace_back(static_cast<u32>(next - i), offsets[i]);
    }
    std::sort(candidates.begin(), candidates.end(), std::greater<>());
    if (candidates.size() > MAX_CANDIDATES)
      candidates.resize(MAX_CANDIDATES);

    const auto find = [&](u32 index, const Offset& offset) {
      const Point& point = cur_points[cur[index]];
      const u32 other = m_prev_positions.Find(GetModelKey(
        prev_part, Add(GetModelPosition(point), Vector{static_cast<float>(offset[0]), static_cast<float>(offset[1]),
                                                       static_cast<float>(offset[2])})));
      return (other != NONE && prev_points[other].code == point.code) ? other : NONE;
    };
    const u32 num_tested = std::min(num_cur, MAX_TESTED);
    u32 best_count = 0;
    Offset best = {};
    for (const auto& [votes, offset] : candidates)
    {
      u32 count = 0;
      for (u32 i = 0; i < num_tested; i++)
        count += BoolToUInt32(find(members[begin + i * num_cur / num_tested].second, offset) != NONE);
      if (count > best_count)
      {
        best_count = count;
        best = offset;
      }
    }
    if (best_count * 2 < num_tested)
      continue;

    // The others have been somewhere else, or they weren't there at all. But they would have moved in the same way.
    for (size_t i = begin; i < end; i++)
    {
      PointState& point = m_cur_state.points[cur[members[i].second]];
      point.is_in_swarm = true;
      point.counterpart = find(members[i].second, best);
      point.origin = {static_cast<float>(best[0]), static_cast<float>(best[1]), static_cast<float>(best[2])};
      if (point.counterpart != NONE && m_prev_state.points[point.counterpart].counterpart == NONE)
        m_prev_state.points[point.counterpart].counterpart = cur[members[i].second];
    }
  }
}

/// Some games change the transform for moving something, others move the points before that.
void FrameGen::Matcher::FindOffset(u32 prev_part, u32 cur_part)
{
  static constexpr u32 MAX_SAMPLES = 256;
  static constexpr float TOLERANCE = 2.5f;
  static constexpr float MAX_ERROR = 0.03f; // compared to the depth

  PartState& part = m_cur_state.parts[cur_part];
  const std::span<const u32> points = GetPoints(m_cur_state, cur_part);
  part.num_matched = static_cast<u32>(
    std::count_if(points.begin(), points.end(), [this](u32 i) { return (m_cur_state.points[i].counterpart != NONE); }));

  std::vector<Vector> offsets;
  const size_t step = points.size() / MAX_SAMPLES + 1;
  for (size_t i = 0; i < points.size(); i += step)
  {
    if (const u32 counterpart = m_cur_state.points[points[i]].counterpart; counterpart != NONE)
    {
      offsets.push_back(Add(GetModelPosition(m_prev->GetPoints()[counterpart]),
                            GetModelPosition(m_cur->GetPoints()[points[i]]), -1.0f));
    }
  }

  part.offset = {};
  part.is_rigid = true;
  if (offsets.empty())
    return;

  for (u32 i = 0; i < 3; i++)
  {
    m_values.clear();
    for (const Vector& offset : offsets)
      m_values.push_back(offset[i]);
    part.offset[i] = GetMedian(m_values);
  }
  const auto num_close = std::count_if(offsets.begin(), offsets.end(), [&part](const Vector& offset) {
    return (std::abs(offset[0] - part.offset[0]) + std::abs(offset[1] - part.offset[1]) +
              std::abs(offset[2] - part.offset[2]) <
            TOLERANCE);
  });
  part.is_rigid = (static_cast<size_t>(num_close) * 4 >= offsets.size() * 3);
  if (!part.is_rigid)
    return;

  // If nearly everything does the same, the others have to be close to that as well. Otherwise it's something
  // different.
  for (const u32 i : points)
  {
    PointState& point = m_cur_state.points[i];
    if (point.counterpart == NONE)
      continue;

    const Vector position = Add(GetModelPosition(m_cur->GetPoints()[i]), part.offset);
    const Vector error = Add(GetModelPosition(m_prev->GetPoints()[point.counterpart]), position, -1.0f);
    if (GetLength(error) < TOLERANCE || point.is_unique)
      continue;

    const u32 other = m_prev_positions.Find(GetModelKey(prev_part, position));
    if (other == NONE &&
        GetLength(error) * m_cur->GetParts()[cur_part].transform.GetScale() < m_cur_state.positions[i][2] * MAX_ERROR)
    {
      continue;
    }
    if (m_prev_state.points[point.counterpart].counterpart == i)
      m_prev_state.points[point.counterpart].counterpart = NONE;
    point.counterpart = other;
  }
}

/// Lightning for example is made from random numbers, so it has a new shape in every frame. There is nothing in between
/// that would make sense.
bool FrameGen::Matcher::HasRandomShape(u32 cur_part)
{
  static constexpr float MAX_CHANGE = 0.7f;
  static constexpr float MIN_LENGTH = 4.0f;

  const std::span<const u32> points = GetPoints(m_cur_state, cur_part);
  m_values.clear();
  for (size_t i = 1; i < points.size(); i++)
  {
    const u32 a = m_cur_state.points[points[i - 1]].counterpart, b = m_cur_state.points[points[i]].counterpart;
    if (a == NONE || b == NONE)
      continue;

    const Vector from = Add(m_prev_state.positions[b], m_prev_state.positions[a], -1.0f);
    const Vector to = Add(m_cur_state.positions[points[i]], m_cur_state.positions[points[i - 1]], -1.0f);
    const float length = std::max(GetLength(from), GetLength(to));
    if (length >= MIN_LENGTH)
      m_values.push_back(GetLength(Add(to, from, -1.0f)) / length);
  }
  return (m_values.size() >= 4 && GetMedian(m_values) > MAX_CHANGE);
}

//////////////////////////////////////////////////////////////////////////

/// Fails if everything ends up in a plane, or close to it.
static bool Invert(const std::array<std::array<float, 3>, 3>& m, std::array<std::array<float, 3>, 3>* inverse,
                   float min_volume = 0.02f)
{
  float volume = 1.0f;
  for (const std::array<float, 3>& row : m)
    volume *= std::sqrt(row[0] * row[0] + row[1] * row[1] + row[2] * row[2]);

  const auto cofactor = [&m](u32 row, u32 col) {
    const u32 r1 = (row + 1) % 3, r2 = (row + 2) % 3, c1 = (col + 1) % 3, c2 = (col + 2) % 3;
    return m[r1][c1] * m[r2][c2] - m[r1][c2] * m[r2][c1];
  };
  const float determinant = m[0][0] * cofactor(0, 0) + m[0][1] * cofactor(0, 1) + m[0][2] * cofactor(0, 2);
  if (!(std::abs(determinant) > volume * min_volume))
    return false;

  for (u32 row = 0; row < 3; row++)
  {
    for (u32 col = 0; col < 3; col++)
      (*inverse)[col][row] = cofactor(row, col) / determinant;
  }
  return true;
}

const FrameGen::Matcher::Motion FrameGen::Matcher::NO_MOTION = {
  .rotation = {{{1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}}}, .translation = {}, .valid = true};

/// Finds out how everything has moved that belongs to a part.
void FrameGen::Matcher::FindMotions()
{
  static constexpr u32 MIN_MATCHED_FRACTION = 16;
  static constexpr float MAX_ROTATION = 0.3f;

  const auto apply = [](const Matrix& m, const Vector& v) {
    return Vector{m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2], m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
                  m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2]};
  };

  for (u32 i = 0; i < static_cast<u32>(m_cur_state.parts.size()); i++)
  {
    PartState& part = m_cur_state.parts[i];
    part.motion.valid = false;
    part.is_different = false;
    if (part.counterpart == NONE)
      continue;

    const Transform& from = m_prev->GetParts()[part.counterpart].transform;
    const Transform& to = m_cur->GetParts()[i].transform;

    // The object can have a different model now, or one that is made from random numbers.
    part.is_different = (part.num_matched * MIN_MATCHED_FRACTION <
                           std::min(part.num_points, m_prev_state.parts[part.counterpart].num_points) ||
                         (!part.is_rigid && HasRandomShape(i)));
    if (part.is_different)
    {
      // A different model does not need to have the same size, and it can also face in a different direction. Then all
      // that's left is the position.
      part.is_rigid = false;
      part.motion = NO_MOTION;
      for (u32 j = 0; j < 3; j++)
        part.motion.translation[j] = static_cast<float>(from.translation[j] - to.translation[j]);
      if (Matrix inverse; Invert(to.GetRotation(), &inverse))
      {
        const Matrix from_rotation = from.GetRotation();
        Matrix rotation;
        float difference = 0.0f;
        for (u32 row = 0; row < 3; row++)
        {
          for (u32 col = 0; col < 3; col++)
          {
            rotation[row][col] = from_rotation[row][0] * inverse[0][col] + from_rotation[row][1] * inverse[1][col] +
                                 from_rotation[row][2] * inverse[2][col];
            difference = std::max(difference, std::abs(rotation[row][col] - NO_MOTION.rotation[row][col]));
          }
        }
        if (difference < MAX_ROTATION)
        {
          const Vector to_translation = {static_cast<float>(to.translation[0]), static_cast<float>(to.translation[1]),
                                         static_cast<float>(to.translation[2])};
          for (u32 j = 0; j < 3; j++)
            part.motion.translation[j] = static_cast<float>(from.translation[j]);
          part.motion.translation = Add(part.motion.translation, apply(rotation, to_translation), -1.0f);
          part.motion.rotation = rotation;
        }
      }
      continue;
    }

    const Matrix from_rotation = from.GetRotation();
    Matrix inverse;
    if (!part.is_rigid || !Invert(to.GetRotation(), &inverse))
    {
      FitMotion(i);
      continue;
    }

    for (u32 row = 0; row < 3; row++)
    {
      for (u32 col = 0; col < 3; col++)
      {
        part.motion.rotation[row][col] = from_rotation[row][0] * inverse[0][col] +
                                         from_rotation[row][1] * inverse[1][col] +
                                         from_rotation[row][2] * inverse[2][col];
      }
    }
    const Vector to_translation = {static_cast<float>(to.translation[0]), static_cast<float>(to.translation[1]),
                                   static_cast<float>(to.translation[2])};
    const Vector from_translation = {static_cast<float>(from.translation[0]), static_cast<float>(from.translation[1]),
                                     static_cast<float>(from.translation[2])};
    part.motion.translation =
      Add(Add(from_translation, apply(from_rotation, part.offset)), apply(part.motion.rotation, to_translation), -1.0f);
    part.motion.valid = true;
  }
}

/// Finds the motion which fits best to all points, for something that changes its shape while it is moving.
void FrameGen::Matcher::FitMotion(u32 cur_part)
{
  static constexpr u32 MAX_SAMPLES = 128;
  static constexpr u32 NUM_PASSES = 3;
  static constexpr float STIFFNESS = 0.002f;

  struct Sample
  {
    const Vector* from;
    const Vector* to;
    float weight;
  };
  std::vector<Sample> samples;
  PartState& part = m_cur_state.parts[cur_part];
  const std::span<const u32> points = GetPoints(m_cur_state, cur_part);
  const size_t step = points.size() / MAX_SAMPLES + 1;
  for (size_t i = 0; i < points.size(); i += step)
  {
    if (const u32 counterpart = m_cur_state.points[points[i]].counterpart; counterpart != NONE)
      samples.push_back(Sample{&m_prev_state.positions[counterpart], &m_cur_state.positions[points[i]], 1.0f});
  }
  if (samples.empty())
    return;

  for (u32 pass = 0; pass < NUM_PASSES; pass++)
  {
    Vector from_center = {}, to_center = {};
    float total = 0.0f;
    for (const Sample& sample : samples)
    {
      from_center = Add(from_center, *sample.from, sample.weight);
      to_center = Add(to_center, *sample.to, sample.weight);
      total += sample.weight;
    }
    for (u32 i = 0; i < 3; i++)
    {
      from_center[i] /= total;
      to_center[i] /= total;
    }

    // It's not known what happens in a direction in which there aren't any points, so it has to resist a bit.
    Matrix a = {}, b = {}, inverse;
    for (const Sample& sample : samples)
    {
      const Vector from = Add(*sample.from, from_center, -1.0f), to = Add(*sample.to, to_center, -1.0f);
      for (u32 row = 0; row < 3; row++)
      {
        for (u32 col = 0; col < 3; col++)
        {
          a[row][col] += to[row] * to[col] * sample.weight;
          b[row][col] += from[row] * to[col] * sample.weight;
        }
      }
    }
    const float resistance = (a[0][0] + a[1][1] + a[2][2]) * STIFFNESS + total;
    for (u32 i = 0; i < 3; i++)
    {
      a[i][i] += resistance;
      b[i][i] += resistance;
    }
    if (!Invert(a, &inverse, 0.0f))
      return;

    Motion& motion = part.motion;
    motion.translation = from_center;
    for (u32 row = 0; row < 3; row++)
    {
      for (u32 col = 0; col < 3; col++)
      {
        motion.rotation[row][col] =
          b[row][0] * inverse[0][col] + b[row][1] * inverse[1][col] + b[row][2] * inverse[2][col];
      }
      motion.translation[row] -= motion.rotation[row][0] * to_center[0] + motion.rotation[row][1] * to_center[1] +
                                 motion.rotation[row][2] * to_center[2];
    }
    motion.valid = true;

    // Those which do something different don't count as much.
    m_values.clear();
    for (const Sample& sample : samples)
      m_values.push_back(GetLength(Add(motion.Apply(*sample.to), *sample.from, -1.0f)));
    std::vector<float> errors = m_values;
    const float typical_error = GetMedian(errors) + 0.5f;
    for (size_t i = 0; i < samples.size(); i++)
      samples[i].weight = 1.0f / (1.0f + (m_values[i] * m_values[i]) / (typical_error * typical_error));
  }
}

/// Something that turns quickly must not become smaller in the middle, so find out where it is after half of the way.
void FrameGen::Matcher::FindMiddle(u32 cur_part)
{
  static constexpr float MAX_ERROR = 0.05f;
  static constexpr float MIN_ANGLE = 0.1f;
  static constexpr float MAX_ANGLE = 3.0f;

  PartState& part = m_cur_state.parts[cur_part];
  part.has_middle = false;
  if (part.counterpart == NONE || !part.is_rigid || part.is_in_place || part.num_matched == 0)
    return;

  const Transform& from = m_prev->GetParts()[part.counterpart].transform;
  const Transform& to = m_cur->GetParts()[cur_part].transform;
  if (from.rotation == to.rotation)
    return;

  // How the model has been rotated before it was scaled and moved in front of the camera.
  const Matrix a = from.GetRotation(), b = to.GetRotation();
  Matrix inverse, rotation = {};
  if (!Invert(b, &inverse))
    return;
  for (u32 row = 0; row < 3; row++)
  {
    for (u32 col = 0; col < 3; col++)
      rotation[row][col] = inverse[row][0] * a[0][col] + inverse[row][1] * a[1][col] + inverse[row][2] * a[2][col];
  }
  float scale_sq = 0.0f;
  for (const Vector& row : rotation)
    scale_sq += (row[0] * row[0] + row[1] * row[1] + row[2] * row[2]) * (1.0f / 3.0f);
  const float scale = std::sqrt(scale_sq);
  for (u32 i = 0; i < 3; i++)
  {
    for (u32 j = i; j < 3; j++)
    {
      const float product =
        rotation[i][0] * rotation[j][0] + rotation[i][1] * rotation[j][1] + rotation[i][2] * rotation[j][2];
      if (std::abs(product / scale_sq - ((i == j) ? 1.0f : 0.0f)) > MAX_ERROR)
        return;
    }
  }

  const float cos_angle = ((rotation[0][0] + rotation[1][1] + rotation[2][2]) / scale - 1.0f) * 0.5f;
  const float angle = std::acos(std::clamp(cos_angle, -1.0f, 1.0f));
  if (angle < MIN_ANGLE || angle > MAX_ANGLE)
    return;

  const float axis_scale = 0.5f / (std::sin(angle) * scale);
  const Vector axis = {(rotation[2][1] - rotation[1][2]) * axis_scale, (rotation[0][2] - rotation[2][0]) * axis_scale,
                       (rotation[1][0] - rotation[0][1]) * axis_scale};
  const float s = std::sin(angle * 0.5f), c = std::cos(angle * 0.5f), half_scale = std::sqrt(scale);
  Matrix half;
  for (u32 row = 0; row < 3; row++)
  {
    for (u32 col = 0; col < 3; col++)
    {
      const float cross =
        (row == col) ? 0.0f : (((col + 3 - row) % 3 == 1) ? -axis[3 - row - col] : axis[3 - row - col]);
      half[row][col] = (((row == col) ? c : 0.0f) + cross * s + axis[row] * axis[col] * (1.0f - c)) * half_scale;
    }
  }
  for (u32 row = 0; row < 3; row++)
  {
    for (u32 col = 0; col < 3; col++)
      part.middle.rotation[row][col] = b[row][0] * half[0][col] + b[row][1] * half[1][col] + b[row][2] * half[2][col];
    part.middle.translation[row] = static_cast<float>(from.translation[row] + to.translation[row]) * 0.5f;
  }
  part.has_middle = true;
}

FrameGen::Matcher::Vector FrameGen::Matcher::Motion::Apply(const Vector& p) const
{
  return {translation[0] + rotation[0][0] * p[0] + rotation[0][1] * p[1] + rotation[0][2] * p[2],
          translation[1] + rotation[1][0] * p[0] + rotation[1][1] * p[1] + rotation[1][2] * p[2],
          translation[2] + rotation[2][0] * p[0] + rotation[2][1] * p[1] + rotation[2][2] * p[2]};
}

bool FrameGen::Matcher::Motion::GetInverse(Motion* inverse) const
{
  if (!valid || !Invert(rotation, &inverse->rotation))
    return false;
  for (u32 i = 0; i < 3; i++)
  {
    inverse->translation[i] = -(inverse->rotation[i][0] * translation[0] + inverse->rotation[i][1] * translation[1] +
                                inverse->rotation[i][2] * translation[2]);
  }
  inverse->valid = true;
  return true;
}

/// The camera is what most of the picture has in common.
void FrameGen::Matcher::FindCamera()
{
  static constexpr float MAX_ACCELERATION = 2.5f;
  static constexpr float MAX_CHANGE = 0.1f; // compared to the size of the screen
  static constexpr float MIN_TRANSLATION = 1.0f;
  static constexpr float MAX_DIFFERENCE = 0.01f;
  static constexpr float SKY_WEIGHT = 0.2f;
  static constexpr u32 MAX_CANDIDATES = 32;
  static constexpr u32 NUM_SAMPLES = 6;
  static constexpr float TOLERANCE = 1.5f;

  struct Sample
  {
    const Vector* to;
    const Vertex* from;
    const Projection* projection;
    float weight;
  };
  std::vector<Sample> samples;
  std::vector<u32> candidates;
  float total = 0.0f;
  for (u32 i = 0; i < static_cast<u32>(m_cur_state.parts.size()); i++)
  {
    const PartState& part = m_cur_state.parts[i];
    if (part.counterpart == NONE || part.num_primitives == 0)
      continue;
    if (part.motion.valid && part.is_rigid)
      candidates.push_back(i);

    const std::span<const u32> points = GetPoints(m_cur_state, i);
    const u32 num_samples = std::min(static_cast<u32>(points.size()), NUM_SAMPLES);
    const Projection& from_projection = m_prev->GetParts()[part.counterpart].transform.projection;
    const Projection& to_projection = m_cur->GetParts()[i].transform.projection;
    for (u32 j = 0; j < num_samples; j++)
    {
      const u32 index = points[j * points.size() / num_samples];
      const u32 counterpart = m_cur_state.points[index].counterpart;
      if (counterpart == NONE)
        continue;

      const Vertex &from = m_prev->GetPoints()[counterpart].v, &to = m_cur->GetPoints()[index].v;
      if (!IsWithinLimits(from, from_projection) || !IsWithinLimits(to, to_projection))
        continue;

      const float weight = static_cast<float>(part.num_primitives) / static_cast<float>(num_samples);
      samples.push_back(Sample{&m_cur_state.positions[index], &from, &from_projection, weight});
      total += weight;
    }
  }
  if (candidates.size() > MAX_CANDIDATES)
  {
    std::partial_sort(candidates.begin(), candidates.begin() + MAX_CANDIDATES, candidates.end(), [this](u32 l, u32 r) {
      return m_cur_state.parts[l].num_primitives > m_cur_state.parts[r].num_primitives;
    });
    candidates.resize(MAX_CANDIDATES);
  }

  m_camera.valid = false;
  float distance = 0.0f;
  float best_weight = total * 0.1f;
  const auto is_just_rotation = [](const Motion& motion) { return (GetLength(motion.translation) < MIN_TRANSLATION); };
  for (const u32 i : candidates)
  {
    const Motion& motion = m_cur_state.parts[i].motion;
    float weight = 0.0f;
    for (const Sample& sample : samples)
    {
      const Vertex v = ProjectPoint(*sample.projection, motion.Apply(*sample.to));
      if (std::abs(v.x - sample.from->x) + std::abs(v.y - sample.from->y) < TOLERANCE &&
          std::abs(v.w - sample.from->w) < sample.from->w * 0.02f)
      {
        weight += sample.weight;
      }
    }

    // Things which are infinitely far away know in which direction the camera is looking, but not where it is.
    bool has_same_rotation = m_camera.valid;
    for (u32 j = 0; j < 9 && has_same_rotation; j++)
      has_same_rotation = (std::abs(m_camera.rotation[j / 3][j % 3] - motion.rotation[j / 3][j % 3]) < MAX_DIFFERENCE);
    if (has_same_rotation && is_just_rotation(motion) != is_just_rotation(m_camera))
      weight *= is_just_rotation(motion) ? SKY_WEIGHT : (1.0f / SKY_WEIGHT);
    if (weight > best_weight)
    {
      best_weight = weight;
      m_camera = motion;
    }
  }

  // It's somewhere else if everything has moved by a lot, although it was slow before.
  for (const Sample& sample : samples)
  {
    const Vertex v = ProjectPoint(*sample.projection, *sample.to);
    distance += (std::abs(v.x - sample.from->x) + std::abs(v.y - sample.from->y)) * sample.weight;
  }
  const float speed = (total > 0.0f) ? (distance / total) : 0.0f;
  const float last_speed = std::exchange(m_camera_speed, speed);
  const float screen_size =
    samples.empty() ? 0.0f : (std::max(samples[0].projection->offset_x, samples[0].projection->offset_y) * 2.0f);
  m_has_jumped = (last_speed != UNKNOWN_SPEED && speed > last_speed * MAX_ACCELERATION + screen_size * MAX_CHANGE);
}

/// The points of these parts have nothing to do with each other.
void FrameGen::Matcher::ForgetPoints(u32 cur_part)
{
  for (const u32 i : GetPoints(m_prev_state, m_cur_state.parts[cur_part].counterpart))
    m_prev_state.points[i].counterpart = NONE;
  for (const u32 i : GetPoints(m_cur_state, cur_part))
  {
    m_cur_state.points[i].counterpart = NONE;
    m_cur_state.points[i].is_in_swarm = false;
  }
}

/// Memory is used again for something else as soon as it isn't needed anymore. A cloud of smoke can disappear at one
/// place, and the next one appears at a different place with the same address. But things don't jump: if it hasn't been
/// moving like that before, it's not the same one. If that's wrong, it's just not as smooth as it could be for one
/// frame.
void FrameGen::Matcher::RejectJumps()
{
  static constexpr u32 MAX_POINTS = 1024;
  static constexpr float MAX_ACCELERATION = 0.5f; // compared to the speed
  static constexpr float MAX_CHANGE = 0.08f;      // compared to the size of the screen

  const bool has_history = (m_last_serial == m_prev->GetSerial() && m_last_speeds.size() == m_prev_state.parts.size());
  for (u32 i = 0; i < static_cast<u32>(m_cur_state.parts.size()); i++)
  {
    PartState& part = m_cur_state.parts[i];
    part.speed = {};
    if (part.counterpart == NONE)
      continue;

    const std::span<const u32> prev = GetPoints(m_prev_state, part.counterpart), cur = GetPoints(m_cur_state, i);
    const Projection& from_projection = m_prev->GetParts()[part.counterpart].transform.projection;
    const Projection& to_projection = m_cur->GetParts()[i].transform.projection;
    const Vector from_center = GetCenter(m_prev_state, prev), to_center = GetCenter(m_cur_state, cur);
    const Vertex from = ProjectPoint(from_projection, from_center), to = ProjectPoint(to_projection, to_center);
    if (!IsWithinLimits(from, from_projection) || !IsWithinLimits(to, to_projection))
      continue;

    // It can move together with the camera, or with the world.
    const Vertex in_world = m_camera.valid ? ProjectPoint(from_projection, m_camera.Apply(to_center)) : to;
    part.speed = {{{to.x - from.x, to.y - from.y}, {in_world.x - from.x, in_world.y - from.y}}};
    const float screen_size = std::max(from_projection.offset_x, from_projection.offset_y) * 2.0f;
    bool is_possible = (part.is_level || cur.size() > MAX_POINTS);
    for (u32 j = 0; j < 2 && !is_possible; j++)
    {
      const std::array<float, 2> last =
        (has_history && part.is_unique) ? m_last_speeds[part.counterpart][j] : std::array<float, 2>{};
      const float change = std::abs(part.speed[j][0] - last[0]) + std::abs(part.speed[j][1] - last[1]);
      is_possible = (change <= (std::abs(last[0]) + std::abs(last[1])) * MAX_ACCELERATION + screen_size * MAX_CHANGE);
    }
    if (is_possible)
      continue;

    ForgetPoints(i);
    m_prev_state.parts[part.counterpart].counterpart = NONE;
    part.counterpart = NONE;
    part.motion.valid = false;
  }

  m_last_serial = m_cur->GetSerial();
  m_last_speeds.resize(m_cur_state.parts.size());
  for (size_t i = 0; i < m_last_speeds.size(); i++)
    m_last_speeds[i] = m_cur_state.parts[i].speed;
}

/// Some games build things in a different way every time, for example starting with the corner that's closest to the
/// camera. Then a point is not where it was before, but the object still is. So if something looks as if it hasn't
/// moved, it hasn't.
void FrameGen::Matcher::KeepInPlace(u32 cur_part)
{
  static constexpr u32 MAX_SAMPLES = 16;
  static constexpr u32 MIN_MOVED = 4;
  static constexpr float MIN_DISTANCE = 0.01f; // compared to the depth
  static constexpr float MAX_RELATIVE_DISTANCE = 0.25f;
  static constexpr float MIN_FOUND = 0.6f;

  PartState& part = m_cur_state.parts[cur_part];
  const std::span<const u32> prev = GetPoints(m_prev_state, part.counterpart), cur = GetPoints(m_cur_state, cur_part);
  const auto find_nearest = [this, prev](const Vector& position, float max_distance) {
    // There must not be anything else that is almost as close.
    u32 best = NONE;
    float best_sq = std::numeric_limits<float>::max(), second_sq = best_sq;
    for (const u32 i : prev)
    {
      const Vector offset = Add(m_prev_state.positions[i], position, -1.0f);
      const float distance_sq = offset[0] * offset[0] + offset[1] * offset[1] + offset[2] * offset[2];
      if (distance_sq < best_sq)
      {
        if (best == NONE || GetLength(Add(m_prev_state.positions[i], m_prev_state.positions[best], -1.0f)) >= 1.0f)
          second_sq = best_sq;
        best_sq = distance_sq;
        best = i;
      }
      else if (distance_sq < second_sq &&
               GetLength(Add(m_prev_state.positions[i], m_prev_state.positions[best], -1.0f)) >= 1.0f)
      {
        second_sq = distance_sq;
      }
    }
    const bool is_close =
      (best_sq < max_distance * max_distance && best_sq < second_sq * (MAX_RELATIVE_DISTANCE * MAX_RELATIVE_DISTANCE));
    return is_close ? best : NONE;
  };

  std::vector<std::pair<u32, float>> moved;
  for (const Motion* const motion : {static_cast<const Motion*>(&m_camera), &NO_MOTION})
  {
    if (!motion->valid)
      continue;

    moved.clear();
    for (const u32 i : cur)
    {
      const u32 counterpart = m_cur_state.points[i].counterpart;
      const Vector position = motion->Apply(m_cur_state.positions[i]);
      const float distance =
        (counterpart != NONE) ? GetLength(Add(m_prev_state.positions[counterpart], position, -1.0f)) : 0.0f;
      if (counterpart != NONE && distance > std::abs(position[2]) * MIN_DISTANCE)
        moved.emplace_back(i, distance);
    }
    if (moved.size() < MIN_MOVED)
      return;

    const u32 num_samples = std::min(static_cast<u32>(moved.size()), MAX_SAMPLES);
    u32 num_found = 0;
    for (u32 i = 0; i < num_samples; i++)
    {
      const auto& [point, distance] = moved[i * moved.size() / num_samples];
      num_found += BoolToUInt32(find_nearest(motion->Apply(m_cur_state.positions[point]), distance * 0.5f) != NONE);
    }
    if (static_cast<float>(num_found) < static_cast<float>(num_samples) * MIN_FOUND)
      continue;

    for (const u32 i : prev)
      m_prev_state.points[i].counterpart = NONE;
    for (const auto& [point, distance] : moved)
    {
      m_cur_state.points[point].counterpart =
        find_nearest(motion->Apply(m_cur_state.positions[point]), distance * 0.5f);
    }
    for (const u32 i : cur)
    {
      if (const u32 counterpart = m_cur_state.points[i].counterpart; counterpart != NONE)
        m_prev_state.points[counterpart].counterpart = i;
    }
    part.motion = *motion;
    part.is_in_place = true;
    return;
  }
}

/// It must not be possible to see through the edge between two polygons. So points at the same place have to stay
/// together, no matter how they got there.
void FrameGen::Matcher::ShareCounterparts()
{
  // If they disagree, then take what is closest to the motion of the whole part.
  const auto share = [](const List& list, ListState& state, const ListState& other_state) {
    const auto get_error = [&](u32 point, u32 counterpart) {
      const PartState& part = state.parts[list.GetPoints()[point].part];
      const Vector position = part.motion.valid ? part.motion.Apply(state.positions[point]) : state.positions[point];
      return GetLength(Add(other_state.positions[counterpart], position, -1.0f));
    };
    for (u32 i = 0; i < static_cast<u32>(state.points.size()); i++)
    {
      const PointState& point = state.points[i];
      u32& counterpart = state.points[point.representative].counterpart;
      if (point.counterpart == NONE || point.counterpart == counterpart)
        continue;
      if (counterpart == NONE || get_error(i, point.counterpart) < get_error(i, counterpart))
        counterpart = point.counterpart;
    }
    for (PointState& point : state.points)
      point.counterpart = state.points[point.representative].counterpart;
  };
  for (u32 i = 0; i < static_cast<u32>(m_cur_state.parts.size()); i++)
  {
    if (const u32 counterpart = m_cur_state.parts[i].counterpart; counterpart != NONE)
    {
      const PartState& part = m_cur_state.parts[i];
      PartState& other = m_prev_state.parts[counterpart];
      part.motion.GetInverse(&other.motion);
      other.offset = Scale(part.offset, -1.0f);
      other.is_rigid = part.is_rigid;
      other.is_in_place = part.is_in_place;
    }
  }
  share(*m_cur, m_cur_state, m_prev_state);
  share(*m_prev, m_prev_state, m_cur_state);
}

/// Games divide or cut polygons which are too close to the camera. That creates new points between those which have
/// been transformed already. This finds out where they are, compared to the others.
void FrameGen::Matcher::FindSources(const List& list, ListState* state)
{
  static constexpr u32 MAX_SOURCES = 8;
  static constexpr float TOLERANCE = 3.0f;
  static constexpr float MAX_ROUNDING_ERROR = 0.9f;
  static constexpr float MAX_ERROR = 1.5f;
  static constexpr float MAX_RELATIVE_DISTANCE = 0.2f;

  // The size doesn't matter for where something is on the screen, so some games multiply it for getting more precise
  // results.
  static constexpr std::array<float, 5> UNITS = {{1.0f, 2.0f, 4.0f, 0.5f, 0.25f}};

  for (u32 index = 0; index < static_cast<u32>(state->points.size()); index++)
  {
    const Point& point = list.GetPoints()[index];
    const std::span<const u32> origins = list.GetOrigins(point.origins);
    if (origins.empty() || (origins.back() & List::POINT_ORIGIN) == 0)
      continue;

    std::array<std::pair<Vector, u32>, MAX_SOURCES> sources;
    u32 num_sources = 0;
    bool is_same_part = true;
    Vector min = {}, max = {};
    for (const u32 origin : origins)
    {
      const u32 source = origin & ~List::POINT_ORIGIN;
      if ((origin & List::POINT_ORIGIN) == 0 || source >= index || num_sources == MAX_SOURCES)
        continue;

      const Vector p = Scale(state->positions[source], 1.0f / state->points[source].unit);
      for (u32 i = 0; i < 3; i++)
      {
        min[i] = (num_sources == 0) ? p[i] : std::min(min[i], p[i]);
        max[i] = (num_sources == 0) ? p[i] : std::max(max[i], p[i]);
      }
      sources[num_sources++] = {p, source};
      is_same_part &= (list.GetPoints()[source].part == list.GetPoints()[sources[0].second].part);
    }
    if (num_sources == 0)
      continue;

    // Usually it's one of them, or on the line between two. That's more precise than its own position, which has been
    // rounded.
    PointState& result = state->points[index];
    const Vector position = GetModelPosition(point);
    float best_error = std::numeric_limits<float>::max();
    for (const float unit : UNITS)
    {
      const Vector source_position = Scale(position, 1.0f / unit);
      for (u32 i = 0; i < num_sources; i++)
      {
        const float error = GetLength(Add(source_position, sources[i].first, -1.0f)) * std::min(unit, 1.0f);
        if (error < best_error)
        {
          best_error = error;
          result.unit = unit;
          result.sources = {sources[i].second, sources[i].second};
          result.source_weight = 0.0f;
        }
      }
    }
    for (u32 pass = 0; pass < static_cast<u32>(UNITS.size()) && best_error >= MAX_ROUNDING_ERROR; pass++)
    {
      const float unit = UNITS[pass];
      const Vector source_position = Scale(position, 1.0f / unit);
      for (u32 i = 1; i < num_sources; i++)
      {
        for (u32 j = 0; j < i; j++)
        {
          const Vector direction = Add(sources[j].first, sources[i].first, -1.0f);
          const Vector offset = Add(source_position, sources[i].first, -1.0f);
          const float length_sq =
            direction[0] * direction[0] + direction[1] * direction[1] + direction[2] * direction[2];
          if (!(length_sq > 0.0f))
            continue;

          const float t = (offset[0] * direction[0] + offset[1] * direction[1] + offset[2] * direction[2]) / length_sq;
          const float error = GetLength(Add(offset, direction, -t)) * std::min(unit, 1.0f);
          if (t > 0.0f && t < 1.0f && error < best_error)
          {
            best_error = error;
            result.unit = unit;
            result.sources = {sources[i].second, sources[j].second};
            result.source_weight = t;
          }
        }
      }
    }
    if (best_error < MAX_ERROR)
    {
      result.source_type = SourceType::Line;
      continue;
    }

    // It can also be somewhere inside of a polygon.
    result.unit = 1.0f;
    for (const float unit : UNITS)
    {
      bool is_between = (num_sources >= 3 && is_same_part);
      for (u32 i = 0; i < 3 && is_between; i++)
      {
        const float tolerance = TOLERANCE + (max[i] - min[i]) * 0.5f;
        is_between = (position[i] >= (min[i] - tolerance) * unit && position[i] <= (max[i] + tolerance) * unit);
      }
      if (is_between)
      {
        result.unit = unit;
        result.source_type = SourceType::Polygon;
        break;
      }
    }
    if (result.source_type != SourceType::None)
      continue;

    // Otherwise it belongs to the one which is next to it, like the wheels to a car. If there is none, then it could
    // have been made from their positions on the screen.
    float best_distance = std::numeric_limits<float>::max(), second_distance = best_distance;
    for (u32 i = 0; i < num_sources; i++)
    {
      const float distance = GetLength(Add(position, sources[i].first, -1.0f));
      if (distance < best_distance)
      {
        second_distance = std::exchange(best_distance, distance);
        result.sources[0] = sources[i].second;
      }
      else
      {
        second_distance = std::min(second_distance, distance);
      }
    }
    if (best_distance <= GetLength(position) * MAX_RELATIVE_DISTANCE && best_distance * 4.0f <= second_distance)
      result.source_type = SourceType::Object;
  }
}

/// Points which were made from others can't do anything else than moving together with them. Returns false if it's not
/// known what these do.
bool FrameGen::Matcher::FollowSources(const ListState& state, u32 index, bool only_rigid, Vector* origin) const
{
  const PointState& point = state.points[index];
  if (point.source_type == SourceType::None || (only_rigid && point.source_type == SourceType::Object))
    return false;

  const List& list = (&state == &m_cur_state) ? *m_cur : *m_prev;
  const auto is_rigid = [&list, &state](u32 source) {
    const PartState& part = state.parts[list.GetPoints()[source].part];
    return ((part.is_rigid || part.is_in_place) && part.motion.valid && part.counterpart != NONE);
  };
  const auto get_origin = [&](u32 source, Vector* from) {
    const PointState& source_state = state.points[source];
    if (is_rigid(source))
    {
      const Point& source_point = list.GetPoints()[source];
      const PartState& part = state.parts[source_point.part];
      *from = part.is_in_place ?
                part.motion.Apply(state.positions[source]) :
                TransformPoint(GetOtherTransform(state, source), Add(GetModelPosition(source_point), part.offset));
    }
    else if (!only_rigid && source_state.is_known)
    {
      *from = source_state.origin;
    }
    else
    {
      return false;
    }
    *from = Scale(*from, 1.0f / source_state.unit);
    return true;
  };

  const Vector position = GetModelPosition(list.GetPoints()[index]);
  Vector from, other;
  switch (point.source_type)
  {
    case SourceType::Line:
      if (!get_origin(point.sources[0], &from) || !get_origin(point.sources[1], &other))
        return false;
      from = Add(from, Add(other, from, -1.0f), point.source_weight);
      break;

    case SourceType::Polygon:
    {
      const PartState& part = state.parts[list.GetPoints()[point.sources[0]].part];
      if (only_rigid ? !is_rigid(point.sources[0]) : (part.counterpart == NONE || !part.motion.valid))
        return false;
      from = part.motion.Apply(Scale(position, 1.0f / point.unit));
      break;
    }

    default:
      if (!get_origin(point.sources[0], &from))
        return false;
      from =
        Add(position,
            Add(from, Scale(state.positions[point.sources[0]], 1.0f / state.points[point.sources[0]].unit), -1.0f));
      break;
  }
  *origin = TransformPoint(GetOtherTransform(state, index), Scale(from, point.unit));
  return true;
}

/// Returns the transform which was used for the same part in the other frame.
const FrameGen::Transform& FrameGen::Matcher::GetOtherTransform(const ListState& state, u32 point) const
{
  const List &list = (&state == &m_cur_state) ? *m_cur : *m_prev, &other = (&state == &m_cur_state) ? *m_prev : *m_cur;
  const u32 part = list.GetPoints()[point].part;
  const u32 counterpart = state.parts[part].counterpart;
  return (counterpart != NONE) ? other.GetParts()[counterpart].transform : list.GetParts()[part].transform;
}

/// Finds out which points move together with others. There can be lots of them which were made from the same ones, so
/// the addresses are not enough for telling them apart, but the position is.
void FrameGen::Matcher::FollowSources()
{
  static constexpr float TOLERANCE = 2.0f;
  static constexpr float RELATIVE_TOLERANCE = 0.01f; // compared to the depth
  static constexpr u32 MAX_POINTS = 1024;

  for (u32 i = 0; i < static_cast<u32>(m_cur_state.points.size()); i++)
  {
    PointState& point = m_cur_state.points[i];
    if (point.is_in_swarm)
    {
      point.is_following = true;
      point.origin =
        TransformPoint(GetOtherTransform(m_cur_state, i), Add(GetModelPosition(m_cur->GetPoints()[i]), point.origin));
      continue;
    }
    point.is_following = FollowSources(m_cur_state, i, true, &point.origin);
    if (!point.is_following)
      continue;

    const float max_distance = TOLERANCE + std::abs(point.origin[2]) * RELATIVE_TOLERANCE;
    const auto get_distance = [this, &point](u32 prev_point) {
      return GetLength(Add(m_prev_state.positions[prev_point], point.origin, -1.0f));
    };
    if (point.counterpart != NONE && get_distance(point.counterpart) < max_distance)
      continue;

    if (point.counterpart != NONE && m_prev_state.points[point.counterpart].counterpart == i)
      m_prev_state.points[point.counterpart].counterpart = NONE;
    point.counterpart = NONE;

    const u32 prev_part = m_cur_state.parts[m_cur->GetPoints()[i].part].counterpart;
    if (prev_part == NONE || m_prev_state.parts[prev_part].num_points > MAX_POINTS)
      continue;
    float best_distance = max_distance;
    for (const u32 other : GetPoints(m_prev_state, prev_part))
    {
      if (const float distance = get_distance(other); distance < best_distance)
      {
        best_distance = distance;
        point.counterpart = other;
      }
    }
    if (point.counterpart != NONE)
      m_prev_state.points[point.counterpart].counterpart = i;
  }
}

/// Points which can't be found are moved together with those which they are connected to.
void FrameGen::Matcher::EstimatePoints()
{
  static constexpr u32 NUM_PASSES = 4;

  const std::vector<Point>& points = m_cur->GetPoints();
  for (u32 pass = 0; pass < NUM_PASSES; pass++)
  {
    bool found_any = false;
    m_shifts.assign(points.size(), {});
    for (const Primitive& prim : m_cur->GetPrimitives())
    {
      Vector shift = {};
      float num_known = 0.0f;
      bool has_unknown = false;
      for (u32 i = 0; i < prim.num_vertices; i++)
      {
        if (prim.point[i] == Point::NONE)
          continue;
        const u32 point = m_cur_state.points[prim.point[i]].representative;
        if (m_cur_state.points[point].is_known)
        {
          shift = Add(shift, Add(m_cur_state.points[point].origin, m_cur_state.positions[point], -1.0f),
                      1.0f / m_cur_state.points[point].unit);
          num_known += 1.0f;
        }
        else
        {
          has_unknown = true;
        }
      }
      if (!has_unknown || num_known == 0.0f)
        continue;

      for (u32 i = 0; i < prim.num_vertices; i++)
      {
        const u32 point = (prim.point[i] != Point::NONE) ? m_cur_state.points[prim.point[i]].representative : NONE;
        if (point != NONE && !m_cur_state.points[point].is_known)
        {
          m_shifts[point].first = Add(m_shifts[point].first, shift, 1.0f / num_known);
          m_shifts[point].second += 1.0f;
          found_any = true;
        }
      }
    }
    if (!found_any)
      break;

    for (size_t i = 0; i < points.size(); i++)
    {
      if (const auto& [shift, count] = m_shifts[i]; count > 0.0f)
      {
        m_cur_state.points[i].origin = Add(m_cur_state.positions[i], shift, m_cur_state.points[i].unit / count);
        m_cur_state.points[i].is_known = true;
      }
    }
  }
}

/// Finds out where the points were in the other frame.
void FrameGen::Matcher::LocatePoints()
{
  const std::vector<Point>&prev_points = m_prev->GetPoints(), &cur_points = m_cur->GetPoints();
  const std::vector<Part>&prev_parts = m_prev->GetParts(), &cur_parts = m_cur->GetParts();

  // Something new can still belong to an object that is not.
  const auto find_motion = [](const List& list, const std::vector<u8>& is_known, const std::vector<Motion>& motions,
                              u32 part, const Motion& other) -> Motion {
    const std::span<const u32> origins = list.GetOrigins(list.GetParts()[part].translation_origins);
    for (u32 i = 0; i < static_cast<u32>(is_known.size()) && !origins.empty(); i++)
    {
      const std::span<const u32> i_origins = list.GetOrigins(list.GetParts()[i].translation_origins);
      if (is_known[i] && list.GetParts()[i].transform.translation == list.GetParts()[part].transform.translation &&
          std::equal(origins.begin(), origins.end(), i_origins.begin(), i_origins.end()))
      {
        return motions[i];
      }
    }
    return other;
  };

  std::vector<u8> is_known(cur_parts.size());
  std::vector<Motion> motions(cur_parts.size());
  for (u32 i = 0; i < static_cast<u32>(cur_parts.size()); i++)
  {
    motions[i] = m_cur_state.parts[i].motion;
    is_known[i] = motions[i].valid;
  }
  for (u32 i = 0; i < static_cast<u32>(cur_parts.size()); i++)
  {
    PartState& part = m_cur_state.parts[i];
    if (part.counterpart == NONE)
      part.motion = find_motion(*m_cur, is_known, motions, i, m_camera);

    const bool can_estimate = (part.motion.valid && (part.counterpart == NONE || part.is_rigid || part.is_different));
    for (const u32 index : GetPoints(m_cur_state, i))
    {
      PointState& point = m_cur_state.points[index];
      point.is_known = (point.counterpart != NONE || point.is_following || can_estimate);
      if (point.is_following)
        continue;
      if (point.counterpart != NONE)
        point.origin = m_prev_state.positions[point.counterpart];
      else if (can_estimate)
        point.origin = part.motion.Apply(m_cur_state.positions[index]);
    }
  }
  for (u32 i = 0; i < static_cast<u32>(cur_points.size()); i++)
  {
    PointState& point = m_cur_state.points[i];
    if (point.counterpart == NONE && !point.is_following)
      point.is_known |= FollowSources(m_cur_state, i, false, &point.origin);
  }
  EstimatePoints();
  for (u32 i = 0; i < static_cast<u32>(cur_points.size()); i++)
  {
    PointState& point = m_cur_state.points[i];
    const PartState& part = m_cur_state.parts[cur_points[i].part];
    const PointState& representative = m_cur_state.points[point.representative];
    if (!point.is_known && representative.is_known)
    {
      point.origin = representative.origin;
      point.is_known = true;
    }
    else if (!point.is_known && part.motion.valid)
    {
      point.origin = part.motion.Apply(m_cur_state.positions[i]);
      point.is_known = true;
    }
    if (point.counterpart != NONE)
    {
      point.other = prev_points[point.counterpart].v;
      point.other.w *= point.unit / m_prev_state.points[point.counterpart].unit;
    }
    else if (point.is_known)
    {
      const u32 other_part = (part.counterpart != NONE) ? part.counterpart : NONE;
      point.other = ProjectPoint(
        ((other_part != NONE) ? prev_parts[other_part] : cur_parts[cur_points[i].part]).transform.projection,
        point.origin);
    }
  }

  // The same in the opposite direction.
  Motion inverse_camera = {};
  m_camera.GetInverse(&inverse_camera);
  motions.resize(prev_parts.size());
  is_known.resize(prev_parts.size());
  for (u32 i = 0; i < static_cast<u32>(prev_parts.size()); i++)
  {
    motions[i] = m_prev_state.parts[i].motion;
    is_known[i] = motions[i].valid;
  }
  for (u32 i = 0; i < static_cast<u32>(prev_parts.size()); i++)
  {
    PartState& part = m_prev_state.parts[i];
    if (part.counterpart == NONE)
      part.motion = find_motion(*m_prev, is_known, motions, i, inverse_camera);

    for (const u32 index : GetPoints(m_prev_state, i))
    {
      PointState& point = m_prev_state.points[index];
      point.is_known = (point.counterpart != NONE || part.motion.valid);
      if (point.counterpart != NONE)
        point.origin = m_cur_state.positions[point.counterpart];
      else if (part.motion.valid)
        point.origin = part.motion.Apply(m_prev_state.positions[index]);
    }
  }
  for (u32 i = 0; i < static_cast<u32>(prev_points.size()); i++)
  {
    PointState& point = m_prev_state.points[i];
    if (point.counterpart != NONE)
    {
      point.other = cur_points[point.counterpart].v;
      point.other.w *= point.unit / m_cur_state.points[point.counterpart].unit;
      continue;
    }
    point.is_known |= FollowSources(m_prev_state, i, false, &point.origin);
    point.other = ProjectPoint(GetOtherTransform(m_prev_state, i).projection, point.origin);
  }
}

/// Finds the point of the previous frame that is the same as this one, even if it hasn't been transformed again.
u32 FrameGen::Matcher::GetPreviousPoint(u32 cur_point) const
{
  const PointState& state = m_cur_state.points[m_cur_state.points[cur_point].representative];
  if (state.counterpart != NONE)
    return m_prev_state.points[state.counterpart].representative;

  const Point& point = m_cur->GetPoints()[cur_point];
  const PartState& part = m_cur_state.parts[point.part];
  return (part.counterpart != NONE && part.is_rigid) ?
           m_prev_positions.Find(GetModelKey(part.counterpart, Add(GetModelPosition(point), part.offset))) :
           NONE;
}

//////////////////////////////////////////////////////////////////////////

/// Identifies what a vertex was made from. Returns zero if that can't be the same thing in both frames.
u64 FrameGen::Matcher::GetVertexKey(const List& list, const Primitive& prim, u32 vertex) const
{
  enum : u64
  {
    KEY_POINT = 1,
    KEY_CONSTANT = 2,
    KEY_CALCULATED = 3,
  };

  const auto get_previous_point = [this, &list](u32 point) {
    return (&list == m_prev) ? m_prev_state.points[point].representative : GetPreviousPoint(point);
  };
  if (prim.point[vertex] != Point::NONE)
  {
    const u32 point = get_previous_point(prim.point[vertex]);
    return (point != NONE) ? HashCombine(KEY_POINT, point) : 0;
  }

  const std::span<const u32> origins = list.GetOrigins(prim.origins[vertex]);
  if (origins.empty())
    return HashCombine(KEY_CONSTANT, prim.position[vertex]);

  // The numbers of the points are not in the same order in both frames.
  u64 key = 0;
  for (const u32 origin : origins)
  {
    if ((origin & List::POINT_ORIGIN) != 0)
    {
      const u32 point = get_previous_point(origin & ~List::POINT_ORIGIN);
      if (point == NONE)
        return 0;
      key += HashCombine(KEY_POINT, point);
    }
    else if (std::binary_search(m_addresses.begin(), m_addresses.end(), origin))
    {
      key += HashCombine(KEY_CALCULATED, origin);
    }
  }
  return HashCombine(KEY_CALCULATED, key);
}

void FrameGen::Matcher::MatchPrimitives()
{
  // Addresses which are only used in one of the frames don't help.
  std::vector<u32> other;
  const auto find_addresses = [](const List& list, std::vector<u32>& addresses) {
    addresses.clear();
    for (const Primitive& prim : list.GetPrimitives())
    {
      for (u32 i = 0; i < prim.num_vertices; i++)
      {
        for (const u32 origin : list.GetOrigins(prim.origins[i]))
        {
          if ((origin & List::POINT_ORIGIN) == 0)
            addresses.push_back(origin);
        }
      }
    }
    std::sort(addresses.begin(), addresses.end());
    addresses.erase(std::unique(addresses.begin(), addresses.end()), addresses.end());
  };
  find_addresses(*m_prev, m_addresses);
  find_addresses(*m_cur, other);
  std::erase_if(m_addresses, [&other](u32 i) { return !std::binary_search(other.begin(), other.end(), i); });

  const auto find_keys = [this](const List& list, ListState& state) {
    state.prim_keys.resize(list.GetPrimitives().size());
    for (size_t i = 0; i < state.prim_keys.size(); i++)
    {
      const Primitive& prim = list.GetPrimitives()[i];
      u64 key = prim.num_vertices;
      for (u32 j = 0; j < prim.num_vertices && key != 0; j++)
      {
        const u64 vertex = GetVertexKey(list, prim, j);
        key = (vertex != 0) ? HashCombine(key, vertex) : 0;
      }
      state.prim_keys[i] = key;
    }
  };
  find_keys(*m_prev, m_prev_state);
  find_keys(*m_cur, m_cur_state);

  MatchSprites();
  MatchPrimitives(true, true);
  MatchPrimitives(false, true);
  MatchPrimitives(false, false);
}

static bool IsSprite(const FrameGen::Primitive& prim)
{
  return std::all_of(prim.point.begin(), prim.point.begin() + prim.num_vertices,
                     [](u32 point) { return (point == FrameGen::Point::NONE); });
}

void FrameGen::Matcher::MatchPrimitives(bool with_texture, bool with_command)
{
  const auto get_key = [with_texture, with_command](const Primitive& prim, u64 key) {
    return HashCombine(key, with_texture ? prim.texture_signature : (with_command ? prim.command : 0u));
  };

  const std::vector<Primitive>&prev = m_prev->GetPrimitives(), &cur = m_cur->GetPrimitives();
  m_index.Reset(prev.size());
  for (const u32 i : m_prev_state.prim_order)
  {
    if (m_prev_state.prim_counterparts[i] == NONE && m_prev_state.prim_keys[i] != 0)
      m_index.Insert(get_key(prev[i], m_prev_state.prim_keys[i]), i);
  }
  for (const u32 i : m_cur_state.prim_order)
  {
    // If the others of a group stay where they are, then a digit that has changed is not the same one at a different
    // place.
    if (m_cur_state.prim_counterparts[i] != NONE || m_cur_state.prim_keys[i] == 0 || m_sprite_offsets[i].w != 0.0f)
      continue;

    u32 j = m_index.Find(get_key(cur[i], m_cur_state.prim_keys[i]));
    while (j != NONE && m_prev_state.prim_counterparts[j] != NONE)
      j = m_index.Next(j);
    if (j != NONE)
    {
      m_prev_state.prim_counterparts[j] = i;
      m_cur_state.prim_counterparts[i] = j;
    }
  }
}

/// Tiles of a background and the sprites of a character are all positioned with the same numbers. So they move
/// together, and the textures tell how far.
void FrameGen::Matcher::MatchSprites()
{
  static constexpr u32 MAX_SAMPLES = 8;
  static constexpr u32 MAX_CANDIDATES = 64;
  static constexpr float MAX_DISTANCE = 128.0f;

  const std::vector<Primitive>&prev = m_prev->GetPrimitives(), &cur = m_cur->GetPrimitives();
  // The other corners also depend on the size, and that's different for every letter of a text.
  const auto find_groups = [this](const List& list, const ListState& state, std::vector<std::pair<u64, u32>>& groups) {
    groups.clear();
    for (u32 i = 0; i < static_cast<u32>(state.prim_order.size()); i++)
    {
      const Primitive& prim = list.GetPrimitives()[state.prim_order[i]];
      if (!IsSprite(prim) || list.GetOrigins(prim.origins[0]).empty())
        continue;
      if (const u64 key = GetVertexKey(list, prim, 0); key != 0)
        groups.emplace_back(HashCombine(key, prim.command & 0xFCu), i);
    }
    std::sort(groups.begin(), groups.end());
  };
  std::vector<std::pair<u64, u32>> prev_groups, cur_groups;
  find_groups(*m_prev, m_prev_state, prev_groups);
  find_groups(*m_cur, m_cur_state, cur_groups);

  const auto accept = [this](u32 prev_index, u32 cur_index) {
    m_prev_state.prim_counterparts[prev_index] = cur_index;
    m_cur_state.prim_counterparts[cur_index] = prev_index;
  };
  const auto get_position_key = [](const Primitive& prim, float dx, float dy) {
    const u32 x = static_cast<u32>(static_cast<s32>(std::floor(prim.v[0].x - dx + 0.5f)));
    const u32 y = static_cast<u32>(static_cast<s32>(std::floor(prim.v[0].y - dy + 0.5f)));
    return HashCombine(prim.texture_signature, (ZeroExtend64(x) << 32) | y);
  };

  m_sprite_offsets.assign(cur.size(), Vertex{0.0f, 0.0f, 0.0f});
  size_t prev_pos = 0;
  for (size_t cur_pos = 0; cur_pos < cur_groups.size();)
  {
    const u64 key = cur_groups[cur_pos].first;
    size_t cur_end = cur_pos;
    while (cur_end < cur_groups.size() && cur_groups[cur_end].first == key)
      cur_end++;
    while (prev_pos < prev_groups.size() && prev_groups[prev_pos].first < key)
      prev_pos++;
    size_t prev_end = prev_pos;
    while (prev_end < prev_groups.size() && prev_groups[prev_end].first == key)
      prev_end++;
    const size_t num_prev = prev_end - prev_pos, num_cur = cur_end - cur_pos;
    const auto get_prev = [&](size_t i) { return m_prev_state.prim_order[prev_groups[prev_pos + i].second]; };
    const auto get_cur = [&](size_t i) { return m_cur_state.prim_order[cur_groups[cur_pos + i].second]; };
    if (num_prev == 1 && num_cur == 1)
    {
      accept(get_prev(0), get_cur(0));
    }
    else if (num_prev > 0)
    {
      m_index.Reset(num_prev);
      for (u32 i = 0; i < static_cast<u32>(num_prev); i++)
        m_index.Insert(get_position_key(prev[get_prev(i)], 0.0f, 0.0f), i);

      std::vector<std::pair<float, float>> candidates = {{0.0f, 0.0f}};
      for (size_t i = 0; i < std::min<size_t>(num_cur, MAX_SAMPLES); i++)
      {
        const Primitive& a = cur[get_cur(i * num_cur / std::min<size_t>(num_cur, MAX_SAMPLES))];
        for (size_t j = 0; j < num_prev && candidates.size() < MAX_CANDIDATES; j++)
        {
          const Primitive& b = prev[get_prev(j)];
          const std::pair<float, float> offset = {a.v[0].x - b.v[0].x, a.v[0].y - b.v[0].y};
          if (a.texture_signature == b.texture_signature && std::abs(offset.first) <= MAX_DISTANCE &&
              std::abs(offset.second) <= MAX_DISTANCE &&
              std::find(candidates.begin(), candidates.end(), offset) == candidates.end())
          {
            candidates.push_back(offset);
          }
        }
      }

      std::pair<float, float> best = {};
      float best_score = -1.0f;
      size_t best_count = 0;
      for (const std::pair<float, float>& offset : candidates)
      {
        size_t count = 0;
        for (size_t i = 0; i < num_cur; i++)
          count += BoolToUInt32(m_index.Find(get_position_key(cur[get_cur(i)], offset.first, offset.second)) != NONE);
        const float score = static_cast<float>(count) *
                            (1.0f - (std::abs(offset.first) + std::abs(offset.second)) * (0.2f / MAX_DISTANCE));
        if (score > best_score)
        {
          best_score = score;
          best_count = count;
          best = offset;
        }
      }

      // Two of them can also have nothing to do with each other, unless one of them has stayed where it was.
      const bool is_in_place = (best.first == 0.0f && best.second == 0.0f);
      if ((num_cur > 2 || is_in_place) && (best_count * 2 >= num_cur || (num_prev != num_cur && best_count > 1)))
      {
        for (size_t i = 0; i < num_cur; i++)
        {
          const u32 index = get_cur(i);
          u32 j = m_index.Find(get_position_key(cur[index], best.first, best.second));
          while (j != NONE && m_prev_state.prim_counterparts[get_prev(j)] != NONE)
            j = m_index.Next(j);
          if (j != NONE)
            accept(get_prev(j), index);
          m_sprite_offsets[index] = Vertex{best.first, best.second, 1.0f};
        }
      }
      else if (num_prev == num_cur)
      {
        for (size_t i = 0; i < num_cur; i++)
          accept(get_prev(i), get_cur(i));
      }
    }
    cur_pos = cur_end;
    prev_pos = prev_end;
  }
}

/// Finds out where a vertex was that has been calculated from the positions of points on the screen.
bool FrameGen::Matcher::GetCalculatedPosition(const Primitive& prim, u32 vertex, Vertex* position) const
{
  static constexpr u32 MAX_SOURCES = 8;
  static constexpr float MAX_WEIGHT = 2.0f;
  static constexpr float RESISTANCE = 0.01f;

  struct Source
  {
    Vertex to;
    float shift_x, shift_y, depth_ratio;
    float weight;
  };
  std::array<Source, MAX_SOURCES> sources;
  u32 count = 0;
  float center_x = 0.0f, center_y = 0.0f;
  for (const u32 origin : m_cur->GetOrigins(prim.origins[vertex]))
  {
    const u32 index = origin & ~List::POINT_ORIGIN;
    if ((origin & List::POINT_ORIGIN) == 0 || !m_cur_state.points[index].is_known || count == MAX_SOURCES)
      continue;

    const Point& point = m_cur->GetPoints()[index];
    const Vertex &to = point.v, &from = m_cur_state.points[index].other;
    const Projection& projection = m_cur->GetParts()[point.part].transform.projection;
    if (!IsWithinLimits(to, projection) || !IsWithinLimits(from, projection))
      continue;
    sources[count++] = Source{to, from.x - to.x, from.y - to.y, from.w / to.w, 0.0f};
    center_x += to.x;
    center_y += to.y;
  }
  if (count == 0)
    return false;

  // Games divide polygons by taking the average of the corners. There's only one mixture of all of them that ends up at
  // this position and doesn't depend on some more than necessary. That gives the right result for the same mixture at a
  // different time.
  const Vertex& v = prim.v[vertex];
  center_x /= static_cast<float>(count);
  center_y /= static_cast<float>(count);
  float xx = RESISTANCE, xy = 0.0f, yy = RESISTANCE;
  for (u32 i = 0; i < count; i++)
  {
    const float x = sources[i].to.x - center_x, y = sources[i].to.y - center_y;
    xx += x * x;
    xy += x * y;
    yy += y * y;
  }
  const float rcp_determinant = 1.0f / (xx * yy - xy * xy);
  const float dx = v.x - center_x, dy = v.y - center_y;
  const float a = (yy * dx - xy * dy) * rcp_determinant, b = (xx * dy - xy * dx) * rcp_determinant;
  bool is_between = true;
  u32 nearest = 0;
  float nearest_distance = std::numeric_limits<float>::max();
  for (u32 i = 0; i < count; i++)
  {
    Source& source = sources[i];
    source.weight = 1.0f / static_cast<float>(count) + (source.to.x - center_x) * a + (source.to.y - center_y) * b;
    is_between &= (std::abs(source.weight) < MAX_WEIGHT);
    if (const float distance = std::abs(source.to.x - v.x) + std::abs(source.to.y - v.y); distance < nearest_distance)
    {
      nearest_distance = distance;
      nearest = i;
    }
  }

  Vertex shift = {};
  for (u32 i = 0; i < count; i++)
  {
    const Source& source = sources[i];
    const float weight = is_between ? source.weight : ((i == nearest) ? 1.0f : 0.0f);
    shift.x += source.shift_x * weight;
    shift.y += source.shift_y * weight;
    shift.w += source.depth_ratio * weight;
  }
  *position = Vertex{v.x + shift.x, v.y + shift.y, v.w * std::max(shift.w, 0.01f)};
  return true;
}

/// Sets the previous position of everything that is drawn.
void FrameGen::Matcher::SetMotion(MatchStats* stats)
{
  m_is_used.assign(m_prev->GetPoints().size(), 0);
  for (size_t i = 0; i < m_prev->GetPrimitives().size(); i++)
  {
    const Primitive& prim = m_prev->GetPrimitives()[i];
    for (u32 j = 0; j < prim.num_vertices && m_prev_state.prim_counterparts[i] != NONE; j++)
    {
      if (prim.point[j] != Point::NONE)
        m_is_used[m_prev_state.points[prim.point[j]].representative] = 1;
    }
  }

  std::vector<Primitive>& prims = m_result->GetPrimitives();
  for (size_t i = 0; i < prims.size(); i++)
  {
    Primitive& prim = prims[i];
    const Primitive* const prev =
      (m_cur_state.prim_counterparts[i] != NONE) ? &m_prev->GetPrimitives()[m_cur_state.prim_counterparts[i]] : nullptr;
    prim.matched = (prev != nullptr);
    prim.from = prim.v;
    prim.from_color = prev ? prev->color : prim.color;
    prim.unit.fill(1.0f);

    std::array<bool, Primitive::MAX_VERTICES> is_known = {};
    Vertex shift = {};
    float num_known = 0.0f;
    const auto add_shift = [&shift, &num_known](const Vertex& from, const Vertex& to) {
      shift.x += from.x - to.x;
      shift.y += from.y - to.y;
      shift.w += (to.w > 0.0f && from.w > 0.0f) ? (from.w / to.w) : 1.0f;
      num_known += 1.0f;
    };
    bool has_depth = true;
    for (u32 j = 0; j < prim.num_vertices; j++)
    {
      const u32 point = prim.point[j];
      has_depth &= (point != Point::NONE);
      if (point != Point::NONE && m_cur_state.points[point].is_known)
      {
        const PointState& state = m_cur_state.points[point];
        prim.from[j] = state.other;
        prim.unit[j] = state.unit;

        // If it wasn't drawn, then maybe because it was too close. It doesn't matter where the console would have put
        // it. But there must not be a gap between this and something else that is still there.
        if (const Point* const other = (state.counterpart != NONE) ? &m_prev->GetPoints()[state.counterpart] : nullptr;
            !prev && other && m_is_used[m_prev_state.points[state.counterpart].representative] == 0)
        {
          const Transform& transform = m_prev->GetParts()[other->part].transform;
          if (!IsWithinLimits(state.other, transform.projection))
          {
            prim.from[j] = ProjectPoint(transform.projection, TransformPoint(transform, GetModelPosition(*other)));
            prim.from[j].w *= state.unit / m_prev_state.points[state.counterpart].unit;
          }
        }
        is_known[j] = true;
      }
      else if (prev)
      {
        prim.from[j] = prev->v[j];
        is_known[j] = true;
      }
      else if (point == Point::NONE)
      {
        is_known[j] = GetCalculatedPosition(prim, j, &prim.from[j]);
      }
      if (is_known[j])
        add_shift(prim.from[j], prim.v[j]);
    }

    const bool has_all = std::all_of(is_known.begin(), is_known.begin() + prim.num_vertices, [](bool i) { return i; });
    if (!has_all && num_known > 0.0f)
    {
      for (u32 j = 0; j < prim.num_vertices; j++)
      {
        if (!is_known[j])
        {
          prim.from[j] = Vertex{prim.v[j].x + shift.x / num_known, prim.v[j].y + shift.y / num_known,
                                prim.v[j].w * shift.w / num_known};
        }
      }
    }
    else if (!has_all && m_sprite_offsets[i].w != 0.0f)
    {
      for (u32 j = 0; j < prim.num_vertices; j++)
      {
        prim.from[j].x -= m_sprite_offsets[i].x;
        prim.from[j].y -= m_sprite_offsets[i].y;
      }
      num_known = 1.0f;
    }
    prim.has_motion = (has_all || num_known > 0.0f);
    prim.has_middle =
      prim.valid_w && has_all && std::any_of(prim.point.begin(), prim.point.begin() + prim.num_vertices, [this](u32 i) {
        return (i != Point::NONE && m_cur_state.parts[m_cur->GetPoints()[i].part].has_middle);
      });
    for (u32 j = 0; j < prim.num_vertices && prim.has_middle; j++)
    {
      const Point* const point = (prim.point[j] != Point::NONE) ? &m_cur->GetPoints()[prim.point[j]] : nullptr;
      const PartState* const part = point ? &m_cur_state.parts[point->part] : nullptr;
      if (part && part->has_middle)
      {
        prim.middle[j] = ProjectPoint(m_cur->GetParts()[point->part].transform.projection,
                                      part->middle.Apply(Add(GetModelPosition(*point), part->offset, 0.5f)));
        continue;
      }

      const Vertex &a = prim.from[j], &b = prim.v[j];
      const float w = (a.w + b.w) * 0.5f;
      prim.middle[j] = Vertex{(a.x * a.w + b.x * b.w) * 0.5f / w, (a.y * a.w + b.y * b.w) * 0.5f / w, w};
    }

    // Without the depth it's just moved on the screen.
    if (prim.valid_w && !has_depth && !(prev && prev->valid_w))
    {
      for (u32 j = 0; j < prim.num_vertices; j++)
        prim.from[j].w = is_known[j] ? prim.from[j].w : prim.v[j].w;
    }

    if (prim.matched)
      stats->matched++;
    else if (prim.has_motion)
      stats->estimated++;
    else
      stats->unknown++;
  }
}

//////////////////////////////////////////////////////////////////////////

/// A line on the screen. The distance to it is a * x + b * y + c, and positive on the left side of the way from one
/// point to the other one.
struct FrameGen::Line
{
  float a, b, c;

  Line(const FrameGen::Vertex& from, const FrameGen::Vertex& to, float orientation)
  {
    const float dx = to.x - from.x, dy = to.y - from.y;
    const float scale = orientation / std::max(std::sqrt(dx * dx + dy * dy), 1e-6f);
    a = -dy * scale;
    b = dx * scale;
    c = -(a * from.x + b * from.y);
  }
};

/// Cuts off everything that's on the negative side of a line, and returns that.
FrameGen::Matcher::Piece FrameGen::Matcher::Piece::Cut(const Line& line, float offset)
{
  static constexpr float TOLERANCE = 0.01f;

  Piece inside = {}, outside = {};
  for (u32 i = 0; i < num_corners; i++)
  {
    const Corner& a = corners[i];
    const Corner& b = corners[(i + 1) % num_corners];
    const float a_distance = line.a * a.v.x + line.b * a.v.y + line.c - offset;
    const float b_distance = line.a * b.v.x + line.b * b.v.y + line.c - offset;
    if (a_distance >= -TOLERANCE)
      inside.corners[inside.num_corners++] = a;
    if (a_distance <= TOLERANCE)
      outside.corners[outside.num_corners++] = a;
    if (std::min(a_distance, b_distance) < -TOLERANCE && std::max(a_distance, b_distance) > TOLERANCE)
    {
      // It's not the same part of the way on the screen and in the world.
      const float t = a_distance / (a_distance - b_distance);
      const float a_weight = (1.0f - t) / a.v.w, b_weight = t / b.v.w;
      const float w = 1.0f / (a_weight + b_weight);
      Corner c;
      c.v = Vertex{a.v.x + (b.v.x - a.v.x) * t, a.v.y + (b.v.y - a.v.y) * t, w};
      for (u32 j = 0; j < Primitive::MAX_VERTICES; j++)
        c.weights[j] = (a.weights[j] * a_weight + b.weights[j] * b_weight) * w;
      inside.corners[inside.num_corners++] = c;
      outside.corners[outside.num_corners++] = c;
    }
  }
  *this = inside;
  return outside;
}

bool FrameGen::Matcher::Piece::CutDepth(float min_depth)
{
  Piece rest = {};
  for (u32 i = 0; i < num_corners; i++)
  {
    const Corner& a = corners[i];
    const Corner& b = corners[(i + 1) % num_corners];
    if (a.v.w >= min_depth)
      rest.corners[rest.num_corners++] = a;
    if ((a.v.w >= min_depth) != (b.v.w >= min_depth))
    {
      // The positions on the screen are upside down if it's behind the camera, but this is still right.
      const float t = (a.v.w - min_depth) / (a.v.w - b.v.w);
      const float a_weight = 1.0f - t, b_weight = t;
      Corner& c = rest.corners[rest.num_corners++];
      c.v = Vertex{(a.v.x * a.v.w * a_weight + b.v.x * b.v.w * b_weight) / min_depth,
                   (a.v.y * a.v.w * a_weight + b.v.y * b.v.w * b_weight) / min_depth, min_depth};
      for (u32 j = 0; j < Primitive::MAX_VERTICES; j++)
        c.weights[j] = a.weights[j] * a_weight + b.weights[j] * b_weight;
    }
  }
  const bool has_changed = std::any_of(corners.begin(), corners.begin() + num_corners,
                                       [min_depth](const Corner& corner) { return !(corner.v.w >= min_depth); });
  *this = rest;
  return has_changed;
}

float FrameGen::Matcher::Piece::GetSize() const
{
  float size = 0.0f;
  for (u32 i = 2; i < num_corners; i++)
    size += GetArea(std::array<Vertex, 3>{corners[0].v, corners[i - 1].v, corners[i].v}.data());
  return std::abs(size) * 0.5f;
}

/// Removes everything that is already shown by something new. Floors for example are often divided into more and more
/// polygons the closer they get. Returns false if there is nothing.
bool FrameGen::Matcher::RemoveReplaced(const Primitive& leaving, std::vector<Piece>* pieces) const
{
  static constexpr float MIN_SIZE = 0.5f;

  // Opaque ones may overlap a bit, that's better than a gap. With the others it's obvious if something is drawn twice,
  // and the depth is not always right if it's close to the camera.
  const bool is_transparent = leaving.IsTransparent();
  const float offset = is_transparent ? 0.0f : 0.5f;
  const float max_depth_ratio = is_transparent ? 2.5f : 1.15f;

  float min_x = std::numeric_limits<float>::infinity(), max_x = -min_x, min_y = min_x, max_y = -min_x;
  for (const Piece& piece : *pieces)
  {
    for (u32 i = 0; i < piece.num_corners; i++)
    {
      min_x = std::min(min_x, piece.corners[i].v.x);
      max_x = std::max(max_x, piece.corners[i].v.x);
      min_y = std::min(min_y, piece.corners[i].v.y);
      max_y = std::max(max_y, piece.corners[i].v.y);
    }
  }

  bool found_any = false;
  std::vector<Piece> old_pieces;
  std::array<Piece, 3> parts;
  for (const NewTriangle& triangle : m_new_triangles)
  {
    // It doesn't have to look the same. Water often has several textures which are shown one after the other.
    if (((triangle.command ^ leaving.command) & 0x02u) != 0 || triangle.max_x < min_x || triangle.min_x > max_x ||
        triangle.max_y < min_y || triangle.min_y > max_y)
    {
      continue;
    }

    old_pieces.swap(*pieces);
    pieces->clear();
    for (const Piece& piece : old_pieces)
    {
      Piece rest = piece;
      u32 num_parts = 0;
      for (u32 i = 0; i < 3 && rest.num_corners >= 3 && rest.num_corners < Piece::MAX_CORNERS; i++)
      {
        const Line line(triangle.v[i], triangle.v[(i + 1) % 3], triangle.orientation);
        parts[num_parts++] = rest.Cut(line, offset);
      }

      // What is left is covered by the triangle, unless that's something else in front of it or behind it.
      bool is_covered =
        (num_parts == 3 && rest.num_corners >= 3 && rest.num_corners < Piece::MAX_CORNERS && rest.GetSize() > MIN_SIZE);
      if (is_covered)
      {
        Vertex center = {};
        for (u32 i = 0; i < rest.num_corners; i++)
        {
          center.x += rest.corners[i].v.x / static_cast<float>(rest.num_corners);
          center.y += rest.corners[i].v.y / static_cast<float>(rest.num_corners);
          center.w += 1.0f / (rest.corners[i].v.w * static_cast<float>(rest.num_corners));
        }
        const std::array<Vertex, 3>& v = triangle.v;
        const float rcp_area = 1.0f / GetArea(v.data());
        const float rcp_w = GetArea(std::array<Vertex, 3>{center, v[1], v[2]}.data()) * rcp_area / v[0].w +
                            GetArea(std::array<Vertex, 3>{v[0], center, v[2]}.data()) * rcp_area / v[1].w +
                            GetArea(std::array<Vertex, 3>{v[0], v[1], center}.data()) * rcp_area / v[2].w;
        is_covered = (rcp_w < center.w * max_depth_ratio && center.w < rcp_w * max_depth_ratio);
      }
      if (!is_covered)
      {
        pieces->push_back(piece);
        continue;
      }

      found_any = true;
      for (const Piece& part : parts)
      {
        if (part.num_corners >= 3 && part.GetSize() > MIN_SIZE)
          pieces->push_back(part);
      }
    }
  }
  return found_any;
}

/// Returns where a vertex is in the middle between the two frames, with the same unit for all of them.
FrameGen::Vertex FrameGen::Matcher::GetMiddle(const Primitive& prim, u32 vertex)
{
  Vertex v = prim.GetVertex(vertex, 0.5f);
  v.w /= prim.unit[vertex];
  return v;
}

/// Collects everything that has not been there before, and how it looks in the middle between the two frames.
void FrameGen::Matcher::AddTriangles(const Primitive& prim, std::vector<NewTriangle>* triangles)
{
  for (u32 i = 0; i + 3 <= prim.num_vertices; i++)
  {
    NewTriangle triangle;
    for (u32 j = 0; j < 3; j++)
      triangle.v[j] = GetMiddle(prim, i + j);
    const float area = GetArea(triangle.v.data());
    triangle.orientation = (area < 0.0f) ? -1.0f : 1.0f;
    triangle.material = prim.material;
    triangle.command = prim.command;
    std::tie(triangle.min_x, triangle.max_x) = std::minmax({triangle.v[0].x, triangle.v[1].x, triangle.v[2].x});
    std::tie(triangle.min_y, triangle.max_y) = std::minmax({triangle.v[0].y, triangle.v[1].y, triangle.v[2].y});
    if (std::abs(area) > 0.1f && std::min({triangle.v[0].w, triangle.v[1].w, triangle.v[2].w}) > 0.0f)
      triangles->push_back(triangle);
  }
}

void FrameGen::Matcher::FindNewTriangles()
{
  m_new_triangles.clear();
  m_transparent_triangles.clear();
  for (const Primitive& prim : m_cur->GetPrimitives())
  {
    if (prim.num_vertices < 3 || !prim.valid_w || !prim.has_motion)
      continue;

    if (!prim.matched)
      AddTriangles(prim, &m_new_triangles);
    else if (prim.IsTransparent())
      AddTriangles(prim, &m_transparent_triangles);
  }
}

bool FrameGen::Matcher::IsStillThere(const Primitive& leaving, const Environment& environment) const
{
  static constexpr u32 NUM_STEPS = 6;
  static constexpr float MAX_DEPTH_RATIO = 2.5f;

  const auto get_depth = [](const NewTriangle& triangle, float x, float y) {
    const std::array<Vertex, 3>& v = triangle.v;
    const Vertex p = {x, y, 1.0f};
    const float rcp_area = 1.0f / GetArea(v.data());
    const std::array<float, 3> weights = {GetArea(std::array<Vertex, 3>{p, v[1], v[2]}.data()) * rcp_area,
                                          GetArea(std::array<Vertex, 3>{v[0], p, v[2]}.data()) * rcp_area,
                                          GetArea(std::array<Vertex, 3>{v[0], v[1], p}.data()) * rcp_area};
    if (std::min({weights[0], weights[1], weights[2]}) < 0.0f)
      return 0.0f;
    return 1.0f / (weights[0] / v[0].w + weights[1] / v[1].w + weights[2] / v[2].w);
  };

  // It has been replaced if most of what can be seen of it belongs to another one of the same kind.
  std::vector<NewTriangle> triangles;
  AddTriangles(leaving, &triangles);
  u32 num_points = 0, num_covered = 0;
  for (const NewTriangle& triangle : triangles)
  {
    const float min_x = std::max(triangle.min_x, static_cast<float>(environment.left));
    const float max_x = std::min(triangle.max_x, static_cast<float>(environment.right));
    const float min_y = std::max(triangle.min_y, static_cast<float>(environment.top));
    const float max_y = std::min(triangle.max_y, static_cast<float>(environment.bottom));
    for (u32 i = 0; i < NUM_STEPS * NUM_STEPS && min_x < max_x && min_y < max_y; i++)
    {
      const float x = min_x + (max_x - min_x) * (static_cast<float>(i % NUM_STEPS) + 0.5f) * (1.0f / NUM_STEPS);
      const float y = min_y + (max_y - min_y) * (static_cast<float>(i / NUM_STEPS) + 0.5f) * (1.0f / NUM_STEPS);
      const float depth = get_depth(triangle, x, y);
      if (depth <= 0.0f)
        continue;

      num_points++;
      for (const NewTriangle& other : m_transparent_triangles)
      {
        if (other.material != leaving.material || other.min_x > x || other.max_x < x || other.min_y > y ||
            other.max_y < y)
        {
          continue;
        }

        const float other_depth = get_depth(other, x, y);
        if (other_depth * MAX_DEPTH_RATIO > depth && other_depth < depth * MAX_DEPTH_RATIO && other_depth > 0.0f)
        {
          num_covered++;
          break;
        }
      }
    }
  }
  return (num_covered * 2 > num_points);
}

/// Adds a part of a polygon that has not been drawn anymore.
void FrameGen::Matcher::AddPiece(const Primitive& leaving, const Piece& piece, const Addition& original)
{
  const bool textured = leaving.IsTextured();
  const bool shaded = ((leaving.command & 0x10u) != 0);
  for (u32 i = 2; i < piece.num_corners; i++)
  {
    const std::array<const Corner*, 3> corners = {&piece.corners[0], &piece.corners[i - 1], &piece.corners[i]};

    Addition addition = original;
    Primitive& prim = addition.prim;
    prim.command &= ~0x08u;
    prim.num_vertices = 3;
    prim.culled = 0;
    addition.num_words = 0;
    for (u32 j = 0; j < 3; j++)
    {
      Vector from = {}, to = {};
      std::array<float, 3> color = {};
      std::array<float, 2> texcoord = {};
      for (u32 k = 0; k < leaving.num_vertices; k++)
      {
        const float weight = corners[j]->weights[k];
        const Vertex &a = leaving.from[k], &b = leaving.v[k];
        from = Add(from, Vector{a.x, a.y, 1.0f}, weight * a.w / leaving.unit[k]);
        to = Add(to, Vector{b.x, b.y, 1.0f}, weight * b.w / leaving.unit[k]);
        for (u32 l = 0; l < 3; l++)
          color[l] += static_cast<float>((leaving.color[k] >> (l * 8)) & 0xFFu) * weight;
        if (textured)
        {
          const u32 value = static_cast<u32>(original.words[shaded ? (k * 3 + 2) : (k * 2 + 2)]);
          texcoord[0] += static_cast<float>(value & 0xFFu) * weight;
          texcoord[1] += static_cast<float>((value >> 8) & 0xFFu) * weight;
        }
      }
      const float to_z = (std::abs(to[2]) < 1.0f / 32768.0f) ? (1.0f / 32768.0f) : to[2];
      prim.from[j] = Vertex{from[0] / from[2], from[1] / from[2], from[2]};
      prim.v[j] = Vertex{to[0] / to_z, to[1] / to_z, to_z};
      prim.unit[j] = 1.0f;

      const auto to_byte = [](float value) { return static_cast<u32>(std::clamp(value + 0.5f, 0.0f, 255.0f)); };
      prim.color[j] = prim.from_color[j] = to_byte(color[0]) | (to_byte(color[1]) << 8) | (to_byte(color[2]) << 16);

      const Vertex& v = corners[j]->v;
      if (j == 0)
        addition.words[addition.num_words++] = prim.color[j] | (static_cast<u32>(prim.command) << 24);
      else if (shaded)
        addition.words[addition.num_words++] = prim.color[j];
      addition.words[addition.num_words++] =
        (static_cast<u32>(static_cast<s32>(std::clamp(v.x, -1024.0f, 1023.0f))) & 0xFFFFu) |
        (static_cast<u32>(static_cast<s32>(std::clamp(v.y, -1024.0f, 1023.0f))) << 16);
      if (textured)
      {
        // The palette is in the first one, and the texture page in the second one.
        const u32 attribute =
          (j < 2) ? (static_cast<u32>(original.words[shaded ? (j * 3 + 2) : (j * 2 + 2)]) & 0xFFFF0000u) : 0u;
        addition.words[addition.num_words++] = to_byte(texcoord[0]) | (to_byte(texcoord[1]) << 8) | attribute;
      }
    }
    m_result->GetAdditions().push_back(addition);
  }
}

/// Finds out where a primitive of the previous frame has been, and where it would be now.
bool FrameGen::Matcher::GetLeavingPosition(const Primitive& prim, std::array<Vertex, Primitive::MAX_VERTICES>* from,
                                           std::array<Vertex, Primitive::MAX_VERTICES>* to) const
{
  *from = prim.v;
  for (u32 i = 0; i < prim.num_vertices; i++)
  {
    if (prim.point[i] == Point::NONE)
      return false;

    const Point& point = m_prev->GetPoints()[prim.point[i]];
    const PointState& state = m_prev_state.points[prim.point[i]];
    if (!state.is_known)
      return false;

    (*to)[i] = state.other;
    if (state.counterpart != NONE)
    {
      const Point& other = m_cur->GetPoints()[state.counterpart];
      const Transform& transform = m_cur->GetParts()[other.part].transform;
      if (!IsWithinLimits(state.other, transform.projection))
      {
        (*to)[i] = ProjectPoint(transform.projection, TransformPoint(transform, GetModelPosition(other)));
        (*to)[i].w *= state.unit / m_cur_state.points[state.counterpart].unit;
      }
    }
    if (const Projection& projection = m_prev->GetParts()[point.part].transform.projection;
        !IsWithinLimits(point.v, projection))
    {
      // It can be too far away from the screen, but not too close to the camera.
      (*from)[i] = ProjectPoint(projection, m_prev_state.positions[prim.point[i]]);
      if ((*from)[i].w * 32768.0f <= projection.scale_y * 0.5f)
        return false;
    }
  }
  return true;
}

/// Games stop drawing something as soon as it's not visible anymore, but a part of the way it still is.
void FrameGen::Matcher::AddLeaving()
{
  static constexpr float MAX_WIDTH = 1023.0f;
  static constexpr float MAX_HEIGHT = 511.0f;
  static constexpr float MIN_SIZE = 1.0f;
  static constexpr float NEAR_TOLERANCE = 0.98f;

  std::vector<Addition>& additions = m_result->GetAdditions();
  additions.clear();

  const auto get_unit = [this](const List* list, const Primitive& prim, u32 vertex) {
    const u32 point = prim.point[vertex];
    return (point != Point::NONE) ? ((list == m_prev) ? m_prev_state : m_cur_state).points[point].unit : 1.0f;
  };

  // Everything that's closer to the camera than this has been cut off by the game.
  float min_depth = std::numeric_limits<float>::infinity();
  for (const List* const list : {m_prev, m_cur})
  {
    for (const Primitive& prim : list->GetPrimitives())
    {
      for (u32 i = 0; i < prim.num_vertices && prim.num_vertices >= 3 && prim.valid_w; i++)
        min_depth = std::min(min_depth, prim.v[i].w / get_unit(list, prim, i));
    }
  }
  min_depth *= 1.02f;

  FindNewTriangles();

  // It has to be drawn after the same things as before.
  const auto get_num_words = [](const Primitive& prim) {
    // Command, and then colour, position and texture coordinates of every vertex. The first colour is in the command.
    const bool shaded = ((prim.command & 0x10u) != 0);
    return prim.num_vertices * (1u + BoolToUInt32(prim.IsTextured()) + BoolToUInt32(shaded)) + BoolToUInt32(!shaded);
  };
  const std::vector<Primitive>& prims = m_prev->GetPrimitives();
  const Primitive* last = nullptr;
  std::vector<Piece> pieces;
  for (size_t i = 0; i < prims.size(); i++)
  {
    const Primitive& prim = prims[i];
    if (last && prims[i].environment != prims[i - 1].environment)
      last = nullptr;
    if (const u32 counterpart = m_prev_state.prim_counterparts[i]; counterpart != NONE)
    {
      last = &m_cur->GetPrimitives()[counterpart];
      continue;
    }

    std::array<Vertex, Primitive::MAX_VERTICES> from, to;
    if (!last || last->end_word == 0 || prim.num_vertices < 3 || !prim.valid_w || (prim.culled & 1u) != 0 ||
        prim.end_word < get_num_words(prim) || !GetLeavingPosition(prim, &from, &to))
    {
      continue;
    }

    std::array<float, Primitive::MAX_VERTICES> units = {};
    for (u32 j = 0; j < prim.num_vertices; j++)
      units[j] = get_unit(m_prev, prim, j);
    const auto is_in_front = [&to, &units, min_depth](u32 vertex) {
      return (to[vertex].w > min_depth * units[vertex]);
    };
    const Environment& environment = m_prev->GetEnvironments()[prim.environment];
    const auto is_on_screen = [&environment](float min_x, float max_x, float min_y, float max_y) {
      return (max_x > static_cast<float>(environment.left) && min_x < static_cast<float>(environment.right) &&
              max_y > static_cast<float>(environment.top) && min_y < static_cast<float>(environment.bottom));
    };

    // Nothing has left if all of it would still be there, even if the game has replaced it.
    const float orientation = GetArea(to.data()) * GetArea(from.data());
    bool is_inside = (orientation > 0.0f);
    for (u32 j = 0; j < prim.num_vertices; j++)
      is_inside &= (is_in_front(j) && is_on_screen(to[j].x, to[j].x, to[j].y, to[j].y));
    if (is_inside)
      continue;

    bool is_visible = true;
    float min_x = to[0].x, max_x = to[0].x, min_y = to[0].y, max_y = to[0].y;
    for (u32 j = 0; j < prim.num_vertices; j++)
    {
      is_visible &= is_in_front(j);
      min_x = std::min(min_x, to[j].x);
      max_x = std::max(max_x, to[j].x);
      min_y = std::min(min_y, to[j].y);
      max_y = std::max(max_y, to[j].y);
    }
    is_visible &= (is_on_screen(min_x, max_x, min_y, max_y) && (max_x - min_x) <= MAX_WIDTH &&
                   (max_y - min_y) <= MAX_HEIGHT && orientation > 0.0f);

    Addition addition;
    addition.position = last->end_word;
    addition.num_words = get_num_words(prim);
    std::copy_n(m_prev->GetWords().begin() + (prim.end_word - addition.num_words), addition.num_words,
                addition.words.begin());
    addition.prim = prim;
    addition.prim.from = from;
    addition.prim.from_color = prim.color;
    addition.prim.v = to;
    addition.prim.matched = false;
    addition.prim.has_motion = true;
    addition.prim.snap = false;
    addition.prim.is_leaving = true;
    addition.prim.unit = units;

    // It's obvious if something transparent is drawn twice.
    if (prim.IsTransparent() && IsStillThere(addition.prim, environment))
      continue;

    // Only the part which can be seen matters. The game would have cut off everything that's too close.
    pieces.clear();
    bool is_cut = false;
    for (u32 j = 0; j + 3 <= prim.num_vertices; j++)
    {
      Piece piece = {};
      for (u32 k = 0; k < 3; k++)
      {
        Corner& corner = piece.corners[piece.num_corners++];
        corner.v = GetMiddle(addition.prim, j + k);
        corner.weights = {};
        corner.weights[j + k] = 1.0f;
      }
      is_cut |= piece.CutDepth(min_depth * NEAR_TOLERANCE);
      if (piece.GetSize() > MIN_SIZE)
        pieces.push_back(piece);
    }
    if (!RemoveReplaced(addition.prim, &pieces))
    {
      // It's gone for a different reason if it would still be visible.
      if (is_visible)
        continue;

      if (!is_cut)
        additions.push_back(addition);
      for (size_t j = 0; j < pieces.size() && is_cut; j++)
        AddPiece(addition.prim, pieces[j], addition);
      continue;
    }

    // Everything that can still be seen now has been replaced.
    for (const Piece& piece : pieces)
    {
      Vector center = {};
      for (u32 j = 0; j < piece.num_corners; j++)
      {
        for (u32 k = 0; k < prim.num_vertices; k++)
        {
          const float weight = piece.corners[j].weights[k] * to[k].w / units[k];
          center = Add(center, Vector{to[k].x, to[k].y, 1.0f}, weight);
        }
      }
      const float x = center[0] / center[2], y = center[1] / center[2];
      if (center[2] <= min_depth * static_cast<float>(piece.num_corners) || !is_on_screen(x, x, y, y))
        AddPiece(addition.prim, piece, addition);
    }
  }

  std::stable_sort(additions.begin(), additions.end(),
                   [](const Addition& l, const Addition& r) { return (l.position < r.position); });
}

/// Returns true for sprites and tiles, which are drawn without being scaled or rotated.
static bool IsPixelAligned(const std::array<FrameGen::Vertex, FrameGen::Primitive::MAX_VERTICES>& v)
{
  const bool aligned = (v[0].y == v[1].y && v[2].y == v[3].y && v[0].x == v[2].x && v[1].x == v[3].x) ||
                       (v[0].x == v[1].x && v[2].x == v[3].x && v[0].y == v[2].y && v[1].y == v[3].y);
  return (aligned && std::all_of(v.begin(), v.end(), [](const FrameGen::Vertex& i) {
            return (i.x == std::floor(i.x) && i.y == std::floor(i.y));
          }));
}

void FrameGen::Matcher::MatchPoints(const List& prev, const List& cur)
{
  m_prev = &prev;
  m_cur = &cur;
  PreparePoints(prev, &m_prev_state, &m_prev_positions);
  PreparePoints(cur, &m_cur_state, &m_cur_positions);

  MatchParts();
  for (u32 i = 0; i < static_cast<u32>(m_cur_state.parts.size()); i++)
  {
    if (const u32 counterpart = m_cur_state.parts[i].counterpart; counterpart != NONE)
    {
      MatchPoints(counterpart, i);
      FindOffset(counterpart, i);
    }
  }
  FindMotions();
  m_matched_points = {prev.GetPointsSerial(), cur.GetPointsSerial()};
}

FrameGen::MatchStats FrameGen::Matcher::Match(const List& prev, List& cur)
{
  // The first image after loading a state was transformed before that, so nothing is known about where its vertices
  // came from. There's no harm in waiting for the next one.
  static constexpr u32 MIN_POINTS = 32;
  if (cur.GetPoints().size() >= MIN_POINTS && prev.GetPoints().size() * 4 < cur.GetPoints().size())
  {
    Reset();
    return {};
  }

  // This has usually been done while waiting for the display.
  if (m_matched_points != std::make_pair(prev.GetPointsSerial(), cur.GetPointsSerial()) ||
      prev.GetPointsSerial() == 0 || cur.GetPointsSerial() == 0)
  {
    MatchPoints(prev, cur);
  }
  m_matched_points = {};
  m_prev = &prev;
  m_cur = &cur;
  m_result = &cur;
  PreparePrimitives(prev, &m_prev_state);
  PreparePrimitives(cur, &m_cur_state);

  FindCamera();
  RejectJumps();
  for (u32 i = 0; i < static_cast<u32>(m_cur_state.parts.size()); i++)
  {
    const PartState& part = m_cur_state.parts[i];
    if (part.counterpart != NONE)
    {
      KeepInPlace(i);
      if (part.is_different && !part.is_in_place)
        ForgetPoints(i);
    }
    FindMiddle(i);
  }
  FollowSources();
  ShareCounterparts();
  LocatePoints();
  MatchPrimitives();

  MatchStats stats = {.total = static_cast<u32>(cur.GetPrimitives().size()), .has_camera = m_camera.valid};
  SetMotion(&stats);
  AddLeaving();

  // Sprites and tiles must not end up between two pixels, their texels would not line up anymore.
  u32 num_far = 0;
  for (Primitive& prim : cur.GetPrimitives())
  {
    prim.snap = (prim.num_vertices == 4 && !prim.valid_w && IsPixelAligned(prim.v) && IsPixelAligned(prim.from));
    num_far += BoolToUInt32(prim.matched &&
                            std::abs(prim.v[0].x - prim.from[0].x) + std::abs(prim.v[0].y - prim.from[0].y) > 120.0f);
  }

  // Don't try to make sense of it if the camera is somewhere else.
  static constexpr float COS_MAX_ROTATION = 0.82f; // 35 degrees
  const float cos_rotation =
    m_camera.valid ? ((m_camera.rotation[0][0] + m_camera.rotation[1][1] + m_camera.rotation[2][2] - 1.0f) * 0.5f) :
                     1.0f;
  stats.same_scene = (stats.total > 0 && !m_has_jumped && cos_rotation > COS_MAX_ROTATION &&
                      num_far * 2 <= stats.matched && stats.matched * 2 >= stats.total);
  return stats;
}
