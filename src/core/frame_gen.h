// SPDX-License-Identifier: (GPL-3.0 OR CC-BY-NC-ND-4.0)

#pragma once

#include "types.h"

#include <array>
#include <bit>
#include <span>
#include <unordered_map>
#include <vector>

/// Frame generation draws images between two game frames. It does not look at pixels: the commands which the game sends
/// to the GPU are recorded, together with everything that is known about their geometry. When it's clear where all of
/// that has been in the previous game frame, the commands are executed again with positions between the two.
///
/// This part of it does not know anything about the emulated machine or the GPU, it only deals with lists of commands
/// and the geometry in them. The GPU records and replays the lists, CPU::DataFlow finds out where the geometry came
/// from, and System decides when to do that. To know where everything is going to be, it needs the next game frame
/// before it is due, see System::FrameDone().
namespace FrameGen {

/// Maximum number of vblanks which are emulated before they are due.
static constexpr u32 MAX_LOOKAHEAD = 4;

/// There's not much to interpolate if there are less primitives than this, most likely it's a video or an empty screen.
static constexpr u32 MIN_PRIMITIVES = 8;

struct Vertex
{
  float x, y;
  float w; ///< Proportional to the depth, 1 if that is not known.
};

struct Line;

/// How the console projects vertices to the screen.
struct Projection
{
  float offset_x, offset_y;
  float scale_x, scale_y;

  ALWAYS_INLINE bool operator==(const Projection& rhs) const = default;
};

/// How the console moved vertices to where they are in front of the camera.
struct Transform
{
  std::array<std::array<s16, 3>, 3> rotation; ///< 4096 is one.
  std::array<s32, 3> translation;
  Projection projection;
  bool has_fraction; ///< Positions in front of the camera have not been rounded.

  std::array<std::array<float, 3>, 3> GetRotation() const;

  /// Where a vertex ends up on the screen, with the same limits as on the console.
  Vertex Project(const std::array<s16, 3>& model) const;

  /// How much larger things are along the way that the camera is looking.
  float GetScale() const;

  ALWAYS_INLINE bool operator==(const Transform& rhs) const = default;
};

/// The places in memory that something was calculated from, see List::GetOrigins().
struct Origins
{
  u32 first;
  u32 count;
};

/// Points which were transformed in the same way. That can be a character, a part of it, or the whole world.
struct Part
{
  Transform transform;
  Origins translation_origins;
  Origins rotation_origins;
  bool is_projected; ///< At least one of its points. Otherwise it's not known what happens to them afterwards.
};

/// A vertex which was transformed by the console. Games decide after that if something can be seen, so there are also
/// points which do not belong to any primitive.
struct Point
{
  static constexpr u32 NONE = 0xFFFFFFFFu;

  Vertex v;
  std::array<s16, 3> model; ///< Position before it was transformed.
  u32 part;
  u32 code;             ///< Address of the instruction which has transformed it.
  u32 structure;        ///< Depends on how the position in the model was calculated.
  Origins origins;      ///< Where that came from.
  Origins more_origins; ///< Makes the difference if there are others which came from the same places.
};

/// One polygon, rectangle or line segment, in the order in which the GPU executed it. Positions are relative to the
/// drawing offset, otherwise switching between two buffers would look like motion.
struct Primitive
{
  static constexpr u32 MAX_VERTICES = 4;

  u64 texture_signature; ///< Command, texture page, palette and texture coordinates.
  u32 material;          ///< Command, texture page and palette.
  u32 address;           ///< RAM address of the packet, or 0 if the CPU wrote it to the GPU directly.
  u8 command;            ///< Upper byte of the GPU command.
  u8 num_vertices;
  u8 culled;    ///< Triangles (bit 0 and 1) which are not drawn because they are too large.
  bool valid_w; ///< Depth of all vertices is known (PGXP).

  // Everything that is needed for drawing it again on its own.
  u16 environment; ///< Index in List::GetEnvironments().
  u16 draw_mode;   ///< Including the texture page.
  u32 texture_window;
  u32 end_word; ///< Number of words of the list which had been executed after this was drawn.

  // Everything below is set by the matcher.
  bool matched;    ///< Exists in the previous frame, from[] is where it was.
  bool has_motion; ///< from[] was found in some way.
  bool has_middle; ///< The way is not a straight line, middle[] is where it is after half of the time.
  bool snap;       ///< Two-dimensional, has to stay on the pixel grid.
  bool is_leaving; ///< Exists only in the previous frame, v[] is where it would be now.

  std::array<u32, MAX_VERTICES> color;
  std::array<Vertex, MAX_VERTICES> v;

  std::array<u32, MAX_VERTICES> position; ///< As it was written by the game.
  std::array<u32, MAX_VERTICES> origin;   ///< For CPU::DataFlow, only valid while the list is recorded.
  std::array<u32, MAX_VERTICES> point;    ///< Index in List::GetPoints(), or Point::NONE if it was changed after that.
  std::array<Origins, MAX_VERTICES> origins; ///< Where the position came from in that case.

  std::array<u32, MAX_VERTICES> from_color;
  std::array<Vertex, MAX_VERTICES> from;
  std::array<Vertex, MAX_VERTICES> middle;
  std::array<float, MAX_VERTICES> unit; ///< The depth is this many times larger than it should be.

  /// Sets everything that identifies the surface. Texture page and palette are zero if it is not textured.
  void SetTexture(u32 command, u32 texpage, u64 coordinates);

  ALWAYS_INLINE bool IsTextured() const { return ((command & 0x04u) != 0); }
  ALWAYS_INLINE bool IsTransparent() const { return ((command & 0x02u) != 0); }

  /// Position and colour at the time t, 0 is the previous frame and 1 is this one.
  Vertex GetVertex(u32 index, float t) const;
  u32 GetColor(u32 index, float t) const;

  /// Triangles which must not be drawn at the time t.
  u8 GetCulled(float t) const;
};

/// Where things are drawn, relative to the drawing offset. Right and bottom are not a part of it anymore.
struct Environment
{
  s32 left, top, right, bottom;

  ALWAYS_INLINE bool operator==(const Environment& rhs) const = default;
};

/// A polygon that is not in the list, but has to be drawn anyway when it is replayed.
struct Addition
{
  static constexpr u32 MAX_WORDS = 12;

  Primitive prim;
  u32 position; ///< Number of words which have to be executed before this is drawn.
  u32 num_words;
  std::array<u64, MAX_WORDS> words;
};

/// Everything that was drawn during one game frame.
class List
{
public:
  /// Origins with this bit are points, the others are addresses.
  static constexpr u32 POINT_ORIGIN = 0x80000000u;

  /// Point in the list, for going back to it.
  struct Position
  {
    size_t num_words;
    size_t num_primitives;
    size_t num_environments;
    bool valid;
  };

  ALWAYS_INLINE const std::vector<u64>& GetWords() const { return m_words; }
  ALWAYS_INLINE const std::vector<Primitive>& GetPrimitives() const { return m_primitives; }
  ALWAYS_INLINE std::vector<Primitive>& GetPrimitives() { return m_primitives; }
  ALWAYS_INLINE const std::vector<Environment>& GetEnvironments() const { return m_environments; }

  /// These are only available when the list is finished.
  ALWAYS_INLINE const std::vector<Part>& GetParts() const { return m_parts; }
  ALWAYS_INLINE const std::vector<Point>& GetPoints() const { return m_points; }
  ALWAYS_INLINE std::vector<Point>& GetPoints() { return m_points; }
  ALWAYS_INLINE std::span<const u32> GetOrigins(const Origins& origins) const
  {
    return std::span<const u32>(m_origins).subspan(origins.first, origins.count);
  }

  /// Sorted by position.
  ALWAYS_INLINE const std::vector<Addition>& GetAdditions() const { return m_additions; }
  ALWAYS_INLINE std::vector<Addition>& GetAdditions() { return m_additions; }

  /// False if something happened which can't be replayed.
  ALWAYS_INLINE bool IsValid() const { return m_valid; }
  ALWAYS_INLINE void Invalidate() { m_valid = false; }

  /// Different for every list that has been finished.
  ALWAYS_INLINE u32 GetSerial() const { return m_serial; }

  /// Number of words which belong to this frame, some of them might not have been executed when it ended.
  ALWAYS_INLINE size_t GetNumExecutedWords() const { return m_num_executed_words; }

  /// Adds a word which was written to GP0. The upper half is the address that it came from.
  ALWAYS_INLINE void AddWord(u64 maddr_and_value)
  {
    if (m_words.size() < MAX_WORDS) [[likely]]
      m_words.push_back(maddr_and_value);
    else
      m_valid = false;
  }

  Primitive& AddPrimitive(u32 address, u32 num_vertices);

  /// Returns the index of the current environment. It's always a new one after a change, even if it was used before.
  u16 AddEnvironment(const Environment& environment);

  /// The values have to be sorted.
  Origins AddOrigins(std::span<const u32> values);

  /// Points belong to the part that was added last. There is only one if several of them are the same.
  u32 AddPart(const Part& part);
  void SetCurrentPart(u32 part) { m_current_part = part; }
  Point& AddPoint(bool is_projected);

  /// Replaces all points and parts with those of another list.
  void CopyPoints(const List& other);

  /// Has to be called after adding points which are going to be used for more than one list.
  void FinishPoints();

  /// Lists with the same number have the same points. Zero if there is no other list with these.
  ALWAYS_INLINE u32 GetPointsSerial() const { return m_points_serial; }

  void Clear();
  void Finish(u32 num_pending_words);

  Position GetPosition() const { return Position{m_words.size(), m_primitives.size(), m_environments.size(), m_valid}; }
  void GoBackTo(const Position& pos);

private:
  /// Several megabytes of commands and textures in one frame is not a game frame, it's a loading screen.
  static constexpr size_t MAX_WORDS = 1024 * 1024;

  std::vector<u64> m_words;
  std::vector<Primitive> m_primitives;
  std::vector<Environment> m_environments;
  std::vector<Part> m_parts;
  std::unordered_map<u64, u32> m_part_indices; ///< By everything that identifies them.
  u32 m_current_part = 0;
  std::vector<Point> m_points;
  std::vector<u32> m_origins;
  std::vector<Addition> m_additions;
  size_t m_num_executed_words = 0;
  u32 m_serial = 0;
  u32 m_points_serial = 0;
  bool m_valid = false;
};

struct MatchStats
{
  u32 total;       ///< Number of primitives in the frame.
  u32 matched;     ///< Found in the previous frame.
  u32 estimated;   ///< Not found, but it's clear how it has to move.
  u32 unknown;     ///< No idea where it came from, shown in its final position.
  bool has_camera; ///< The motion of the camera is known.
  bool same_scene; ///< The frames have enough in common to put an image between them.
};

/// Finds out how everything has moved between two frames.
///
/// It does not matter how things look: something is the same if it came from the same places in memory. Most of these
/// are used for lots of things, like the position of the camera. But there are always some which belong to just one,
/// and that identifies it. First, this finds out which parts belong together, then the points in these, and finally the
/// primitives which were made from them.
///
/// If it isn't known where something was, it moves with the object that it belongs to, or with the camera, or not at
/// all. But always as a whole, that way nothing is ever torn apart.
class Matcher
{
public:
  /// Forgets what has been learned so far.
  void Reset();

  /// Does everything that is possible without knowing the primitives of the current frame. The list with its points
  /// does not have to be the same one that is passed to Match() afterwards. This is optional.
  void MatchPoints(const List& prev, const List& cur);

  /// Sets the origin of every primitive in cur.
  MatchStats Match(const List& prev, List& cur);

private:
  static constexpr u32 NONE = 0xFFFFFFFFu;
  static constexpr float UNKNOWN_SPEED = -1.0f;

  using Vector = std::array<float, 3>;
  using Matrix = std::array<Vector, 3>;

  /// Maps keys to lists of entries.
  class Index
  {
  public:
    void Reset(size_t num_entries);
    void Insert(u64 key, u32 entry);
    u32 Find(u64 key) const;
    ALWAYS_INLINE u32 Next(u32 entry) const { return m_next[entry]; }

  private:
    struct Bucket
    {
      u64 key;
      u32 first;
      u32 last;
      u32 generation;
    };

    std::vector<Bucket> m_buckets;
    std::vector<u32> m_next;
    u32 m_generation = 0;
  };

  /// Where something in front of the camera was in the previous frame, depending on where it is now.
  struct Motion
  {
    Matrix rotation; ///< Games can also use this for making pixels square, so it's not always just a rotation.
    Vector translation;
    bool valid;

    Vector Apply(const Vector& p) const;
    bool GetInverse(Motion* inverse) const;
  };

  static const Motion NO_MOTION;

  /// What is known about a part.
  struct PartState
  {
    u32 counterpart; ///< Part of the other frame.
    u32 first_point; ///< In the list of points which is sorted by parts.
    u32 num_points;
    u32 num_primitives; ///< Number of vertices of primitives which use its points.
    u32 num_matched;    ///< Number of points which exist in both frames.
    Vector offset;      ///< Has to be added to the positions of points of the current frame to get the previous ones.
    bool is_unique;     ///< Its position comes from a place that isn't used for anything else.
    bool is_level;      ///< There is only one of it.
    bool is_rigid;      ///< This is true for all of its points.
    bool is_different;  ///< It has a different model now, or a random one.
    bool is_in_place;   ///< It has been built in a different way, but looks the same.
    bool has_middle;
    std::array<std::array<float, 2>, 2> speed; ///< In pixels, compared to the screen and to the world.
    Motion motion;
    Motion middle; ///< Where the points of the model are after half of the time.
  };

  /// How a point was made from others which have been transformed before.
  enum class SourceType : u8
  {
    None,
    Line,    ///< It's between two of them.
    Polygon, ///< Somewhere between more than two, which all belong to the same part.
    Object,  ///< Next to one of them.
  };

  /// What is known about a point.
  struct PointState
  {
    u32 counterpart;    ///< Point of the other frame.
    u32 representative; ///< The first one that is at the same place in the same part.
    Vector origin;      ///< Where it was in front of the camera in the previous frame.
    Vertex other;       ///< Position in the other frame. It's behind the camera if the depth is negative.
    bool is_known;      ///< The other position is known.
    bool is_unique;     ///< There is no other point in this part which was made from the same addresses.
    bool is_following;  ///< Has been made from other points, and moves together with them.
    bool is_in_swarm;   ///< It moves together with lots of others which can't be told apart.
    SourceType source_type;
    std::array<u32, 2> sources;
    float source_weight; ///< Zero if it's at the first one.
    float unit;          ///< The game has multiplied the position in front of the camera with this.
  };

  struct ListState
  {
    std::vector<PartState> parts;
    std::vector<PointState> points;
    std::vector<Vector> positions; ///< Of the points, in front of the camera.
    std::vector<u32> sorted_points;
    std::vector<u32> prim_counterparts;
    std::vector<u32> prim_order; ///< In the order in which they are in memory.
    std::vector<u64> prim_keys;  ///< Identifies what the vertices were made from.
  };

  /// Identifies what a point was made from.
  struct PointKeys
  {
    u64 key;       ///< The addresses which are different for most of the points.
    u64 precise;   ///< Including those which are only needed for a few of them, and how it was calculated.
    u64 structure; ///< Without those, but still calculated in the same way.
  };

  /// What an address was used for.
  enum class TokenType : u8
  {
    Translation,
    Rotation,
    Model,
    Count,
  };

  struct PartPair
  {
    float score;
    u32 prev, cur;
    bool is_unique;
    bool is_level;
  };

  /// Convex part of a polygon, in the middle between the two frames.
  struct Corner
  {
    Vertex v;
    std::array<float, Primitive::MAX_VERTICES> weights; ///< Position in the world, relative to that of the vertices.
  };
  struct Piece
  {
    static constexpr u32 MAX_CORNERS = 12;

    std::array<Corner, MAX_CORNERS> corners;
    u32 num_corners;

    Piece Cut(const Line& line, float offset);

    /// Removes everything that's closer than this. Returns false if there wasn't anything.
    bool CutDepth(float min_depth);
    float GetSize() const;
  };

  /// A triangle that has not been there before, in the middle between the two frames.
  struct NewTriangle
  {
    std::array<Vertex, 3> v;
    float min_x, max_x, min_y, max_y;
    float orientation; ///< 1 or -1, depending on the direction in which it is facing.
    u32 material;
    u8 command;
  };

  static void PreparePoints(const List& list, ListState* state, Index* positions);
  static void PreparePrimitives(const List& list, ListState* state);
  static std::span<const u32> GetPoints(const ListState& state, u32 part);

  void MatchParts();
  void AddTokens(const List& list, const ListState& state, u32 list_bit);
  void AcceptParts(u32 prev_part, u32 cur_part);
  float GetDistance(u32 prev_part, u32 cur_part) const;
  static Vector GetCenter(const ListState& state, std::span<const u32> points);

  void MatchPoints(u32 prev_part, u32 cur_part);
  void MatchSwarms(u32 prev_part, u32 cur_part);
  void FindOffset(u32 prev_part, u32 cur_part);
  bool HasRandomShape(u32 cur_part);

  void FindMotions();
  void FitMotion(u32 cur_part);
  void FindCamera();
  void ForgetPoints(u32 cur_part);
  void RejectJumps();
  void KeepInPlace(u32 cur_part);
  void FindMiddle(u32 cur_part);
  void ShareCounterparts();
  void FollowSources();
  static void FindSources(const List& list, ListState* state);
  bool FollowSources(const ListState& state, u32 index, bool only_rigid, Vector* origin) const;
  const Transform& GetOtherTransform(const ListState& state, u32 point) const;
  void EstimatePoints();
  void LocatePoints();
  u32 GetPreviousPoint(u32 cur_point) const;

  void MatchPrimitives();
  void MatchPrimitives(bool with_texture, bool with_command);
  void MatchSprites();
  u64 GetVertexKey(const List& list, const Primitive& prim, u32 vertex) const;
  bool GetCalculatedPosition(const Primitive& prim, u32 vertex, Vertex* position) const;
  void SetMotion(MatchStats* stats);

  void AddLeaving();
  bool GetLeavingPosition(const Primitive& prim, std::array<Vertex, Primitive::MAX_VERTICES>* from,
                          std::array<Vertex, Primitive::MAX_VERTICES>* to) const;
  void FindNewTriangles();
  static void AddTriangles(const Primitive& prim, std::vector<NewTriangle>* triangles);
  static Vertex GetMiddle(const Primitive& prim, u32 vertex);
  bool IsStillThere(const Primitive& leaving, const Environment& environment) const;
  bool RemoveReplaced(const Primitive& leaving, std::vector<Piece>* pieces) const;
  void AddPiece(const Primitive& leaving, const Piece& piece, const Addition& original);

  const List* m_prev = nullptr;
  const List* m_cur = nullptr;
  List* m_result = nullptr;                  ///< This is the current one as well, but only in Match().
  std::pair<u32, u32> m_matched_points = {}; ///< Of the lists for which MatchPoints() has been called.
  ListState m_prev_state;
  ListState m_cur_state;
  Motion m_camera = {};
  float m_camera_speed = UNKNOWN_SPEED;
  bool m_has_jumped = false; ///< The camera is at a completely different place now.
  std::vector<std::array<std::array<float, 2>, 2>> m_last_speeds; ///< Of the parts of the list with this number.
  u32 m_last_serial = 0;

  std::vector<u64> m_tokens; ///< Address and type, frame, part.
  std::vector<PartPair> m_pairs;
  Index m_prev_positions; ///< Points by part and position in the model.
  Index m_cur_positions;
  Index m_index;
  std::vector<std::array<u32, 2>> m_address_counts; ///< How many points of the two parts were made from it.
  std::vector<PointKeys> m_prev_keys;               ///< Of the points of the current pair of parts.
  std::vector<PointKeys> m_cur_keys;
  std::vector<u32> m_steps;
  std::vector<u32> m_unmatched;
  std::vector<u8> m_is_used;
  std::vector<std::pair<Vector, float>> m_shifts;
  std::vector<float> m_values;
  std::vector<u32> m_addresses;         ///< Those which are used in both frames, sorted.
  std::vector<Vertex> m_sprite_offsets; ///< How far something two-dimensional has moved, the depth is zero if unknown.
  std::vector<NewTriangle> m_new_triangles;
  std::vector<NewTriangle> m_transparent_triangles; ///< Those which were there before.
};

/// There are no collisions between pairs of 32-bit values, most of the keys are made from those.
ALWAYS_INLINE u64 HashCombine(u64 hash, u64 value)
{
  hash = (std::rotl(hash, 32) ^ value) * UINT64_C(0x9E3779B97F4A7C15);
  return hash ^ (hash >> 32);
}

} // namespace FrameGen
