// SPDX-License-Identifier: (GPL-3.0 OR CC-BY-NC-ND-4.0)

#include "cpu_data_flow.h"
#include "bus.h"
#include "cpu_core.h"
#include "frame_gen.h"
#include "gte.h"
#include "settings.h"

#include "common/assert.h"
#include "common/intrin.h"
#include "common/threading.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <bitset>
#include <cstring>
#include <memory>
#include <thread>
#include <unordered_map>
#include <vector>

namespace CPU::DataFlow {

/// The upper bits tell what an origin is.
enum : u32
{
  COMBINATION = (1u << 31), ///< Index in s_combinations.
  VERTEX = (1u << 30),      ///< Index in s_vertices.
  ADDRESS = (1u << 29),     ///< Physical address.
  CONSTANT = 1u,            ///< Only in memory, where zero means that nothing has been written yet.
};

enum : u32
{
  REG_ZERO = 0,
  REG_RA = 31,
  REG_HI = 32,
  REG_LO = 33,
  REG_NONE = 34, ///< Nobody reads this.
  REG_GTE = 64,
  REG_GTE_IR0 = REG_GTE + 8,
  REG_GTE_IR1 = REG_GTE + 9,
  REG_GTE_SXY0 = REG_GTE + 12,
  REG_GTE_SXY2 = REG_GTE + 14,
  REG_GTE_SZ0 = REG_GTE + 16,
  REG_GTE_RGB0 = REG_GTE + 20,
  REG_GTE_MAC0 = REG_GTE + 24,
  REG_GTE_MAC1 = REG_GTE + 25,
  REG_GTE_LZCS = REG_GTE + 30,
  REG_GTE_RT = REG_GTE + 32,
  REG_GTE_TR = REG_GTE + 37,
  REG_GTE_FC = REG_GTE + 53,
};

enum class OperationType : u8
{
  Clear,
  Move,
  Combine,
  Load8Or16,
  Load32,
  LoadSecondHalf, ///< The other part of an unaligned load.
  Store8,
  Store16,
  Store32,
  PushSXY,
  TransformVertices,
  MultiplyMatrix,
  OuterProduct,
  Square,
  Scale,
  ScaleAndAdd,
  Interpolate,
  CalculateColor,
};

/// What an instruction does with the registers.
struct Operation
{
  OperationType type;
  u8 dst;
  u8 src1;
  u8 src2;
};

struct Program
{
  u32 pc;
  u32 first_operation;
  u32 end_operation;
  u32 num_addresses;
  bool is_repeatable; ///< Doing the same thing twice does not change anything.
};

/// Enough for the addresses of three coordinates and the angles that they depend on.
static constexpr u32 MAX_SOURCES = 8;

/// Polygons are divided between their corners.
static constexpr u32 MAX_VERTEX_SOURCES = 4;

struct Combination
{
  Origin a, b;
};

/// What a value was made from, the most recent ones come first.
struct Sources
{
  struct Item
  {
    Origin origin;
    u32 time; ///< When it was added.
  };

  std::array<Item, MAX_SOURCES> addresses;
  std::array<Item, MAX_VERTEX_SOURCES> vertices;
  u32 num_addresses;
  u32 num_vertices;
  u32 structure; ///< Depends on how they have been combined.
  Origin origin; ///< The value that this belongs to.

  void Prepend(const Item& item);
  static void Merge(const Sources& a, const Sources& b, Sources* result);
};

/// The same for things which have more in common with others, but only the addresses.
struct AddressList
{
  static constexpr u32 MAX_ADDRESSES = 64;

  std::array<Sources::Item, MAX_ADDRESSES> items; ///< The most recent ones come first.
  u32 count;
  Origin origin;
};

struct TransformedVertex
{
  FrameGen::Vertex v;
  std::array<s16, 3> model;
  bool is_projected;
  u32 sxy;
  u32 frame;     ///< Zero if it never happened.
  u32 registers; ///< Index in s_transform_registers.
  u32 transform; ///< Index in s_transforms.
  u32 code;
  Origin origin_xy, origin_z;
};

struct Transform
{
  u32 registers;
  std::array<Origin, 3> translation;
  Origin rotation;
};

/// Enough for a few frames of a game which does a lot of work.
static constexpr u32 NUM_COMBINATIONS = 1u << 21;
static constexpr u32 NUM_VERTICES = 1u << 17;
static constexpr u32 NUM_TRANSFORMS = 1u << 14;

static constexpr u32 COMBINATION_MASK = COMBINATION - 1;
static constexpr u32 VERTEX_MASK = VERTEX - 1;
static constexpr u32 ADDRESS_MASK = ADDRESS - 1;

/// Primitives can be older than the frame in which they are drawn.
static constexpr u32 NUM_MEMORY_FRAMES = 4;
static constexpr u32 NUM_FRAMES = 16;

static constexpr u32 PAGE_SHIFT = 12;
static constexpr u32 PAGE_SIZE = (1u << PAGE_SHIFT);

/// A block can't be longer than a page of code.
static constexpr u32 MAX_ADDRESSES = 1024;

/// What has been executed of a block. This is followed by the addresses of its loads and stores.
struct LogEntry
{
  /// Continues where the last entry has stopped.
  static constexpr u32 CONTINUE = 0xFFFFFFFFu;

  u32 program;
  u32 next_operation;
  u16 next_address;
  u16 num_addresses;
  u32 next_vertex;
  u32 end_vertex;
};
static constexpr u32 LOG_ENTRY_SIZE = sizeof(LogEntry) / sizeof(u32);
static constexpr u32 MAX_LOG_ENTRY_SIZE = LOG_ENTRY_SIZE + MAX_ADDRESSES;

/// All sizes are numbers of 32-bit values. A game frame needs up to half of this, but it's processed all the time.
static constexpr u32 LOG_SIZE = 1u << 20;
static constexpr u32 LOG_BATCH_SIZE = 4096;
static constexpr u32 LOG_SKIP = 0xFFFFFFFFu; ///< Instead of a program: continue at the beginning of the buffer.
static constexpr u32 LOG_REQUEST =
  0xFFFFFFFEu; ///< Find out where a value came from, followed by its address and number.
static constexpr u32 LOG_REQUEST_SIZE = 3;

/// Enough for a few thousand polygons in several frames.
static constexpr u32 NUM_REQUESTS = 1u << 18;

/// Processes the log while the game is running.
struct Worker
{
  Threading::Thread thread;
  Threading::KernelSemaphore semaphore;
  std::atomic_bool is_sleeping{false};
  std::atomic_bool should_stop{false};
};

/// Where everything in the memory came from that was written during one frame, for every half of a word.
struct MemoryFrame
{
  std::unique_ptr<Origin[]> origins;
  std::vector<u8> used_pages;
};

/// Counts how often addresses are used.
class AddressCounter
{
public:
  /// The number of addresses must not be larger than this.
  void Reset(size_t num_addresses)
  {
    m_mask = std::bit_ceil(num_addresses * 2 + 1) - 1;
    m_entries.assign(m_mask + 1, {});
  }
  ALWAYS_INLINE void Add(u32 address) { Find(address).count++; }
  ALWAYS_INLINE u32 Get(u32 address) { return Find(address).count; }

private:
  struct Entry
  {
    u32 address;
    u32 count;
  };

  ALWAYS_INLINE Entry& Find(u32 address)
  {
    size_t pos = (address * 0x9E3779B1u >> 7) & m_mask;
    while (m_entries[pos].count != 0 && m_entries[pos].address != address)
      pos = (pos + 1) & m_mask;
    m_entries[pos].address = address;
    return m_entries[pos];
  }

  std::vector<Entry> m_entries;
  size_t m_mask = 0;
};

static Origin Combine(Origin a, Origin b);
static Origin GetAddressOrigin(u32 address);
static Origin* GetMemory(u32 address);
static Origin Load8Or16(u32 address);
static Origin Load32(u32 address);
static void Store(u32 address, Origin origin, u32 count);

static u32 Decode(Instruction inst, Instruction previous, u32 index, Operation* out);
static bool HasAddress(OperationType type);
static void RemoveUnused(size_t first_operation);
static bool Execute(const Operation& op, u32 pc, const u32*& address);
static void ExecuteTransform(u32 code, u32 count);
static void ExecuteMultiplyMatrix(u32 bits, u32 code);
static Origin AddVertexOrigins(u32 index, u32 matrix, u32 translation, u32 code);
static TransformedVertex& AddVertex(const GTE::TransformRegs& regs, const s16* model, bool is_projected);
static Origin GetOrigin(u32 address);
static void ExecuteEntry(LogEntry* entry, const u32* addresses);
static void ProcessLog(u32 end, bool can_stop);
static void PublishLog();
static void AddToLog(u32 size);
static void FinishBlock();
static void ForgetBlock();
static void Lock();
static void Unlock();
static void Synchronize();
static void RunWorker(Worker* worker);

static const Sources& GetSources(u32 combination);
/// A transform which is different from the others.
struct UniqueTransform
{
  u32 transform;
  u32 part;
  std::vector<u32> translation; ///< Addresses.
};

/// Everything that was transformed during one frame. This is all that a list needs, except for the primitives.
struct PreparedPoints
{
  FrameGen::List list;
  std::vector<u32> vertices; ///< The one which belongs to a point.
  std::vector<u32> indices;  ///< The point which belongs to a vertex.
  std::vector<UniqueTransform> transforms;
  std::unordered_map<u64, u32> transform_indices;
  AddressCounter num_uses; ///< By how many transforms.
  u32 max_uses;
  u32 first_vertex;
  u32 frame; ///< Zero if there is nothing.

  u32 GetPoint(Origin origin) const;
  u32 GetTransform(u32 transform);
  void AddPoint(FrameGen::List* dst, u32 vertex, u32 transform_index);
};

static size_t SortAndRemoveDuplicates(u32* values, size_t count);
static u32 GetStructure(Origin origin);
static const AddressList& GetAddresses(Origin value);
static void GetAddresses(std::span<const Origin> values, std::vector<u32>* addresses);
static void AddMissingOrigins(FrameGen::List* list, std::span<const u32> vertices);
static void ResetSources(u32 oldest_frame);
static const TransformedVertex* GetVertex(Origin origin);
template<typename T>
static FrameGen::Origins AddOrigins(FrameGen::List* list, std::span<const Origin> values, const T& get_point);
static void PreparePoints(PreparedPoints* points, u32 frame_number);

bool g_enabled = false;

static std::vector<Combination> s_combinations;
static std::vector<Sources> s_sources;
static std::vector<u32> s_source_indices; ///< For every combination. Can be outdated, so compare the origin.
static std::vector<AddressList> s_address_lists;
static std::vector<u32> s_address_list_indices;
static std::vector<TransformedVertex> s_vertices;
static std::vector<GTE::TransformRegs> s_transform_registers;
static std::vector<Transform> s_transforms;
static u32 s_num_combinations = 0;
static u32 s_num_vertices = 0;
static u32 s_num_transform_registers = 0;
static u32 s_num_transforms = 0;
static u32 s_next_vertex = 0;        ///< The first one for which the origin is not known yet.
static u32 s_end_vertex = 0;         ///< Those after this one have not been transformed yet.
static u32 s_num_known_vertices = 0; ///< Number of vertices when the threads have been synchronized the last time.
static u32 s_first_combination = 0;  ///< Everything that was calculated before this one doesn't matter anymore.

static std::array<Origin, NUM_REGISTERS> s_registers;
static std::array<Origin, 8> s_transform_origins; ///< Rotation and translation of the last transform.

static std::array<MemoryFrame, NUM_MEMORY_FRAMES> s_memory;
static Origin* s_current_memory = nullptr;
static u8* s_current_used_pages = nullptr;
static u32 s_ram_size = 0;
static u32 s_frame = 1;
static std::array<u32, NUM_FRAMES> s_first_vertices; ///< Where the vertices of a frame start.
static std::array<u32, NUM_FRAMES> s_first_combinations;

static std::vector<Program> s_programs;
static std::vector<Operation> s_operations;
static Instruction s_previous_instruction = {};
static std::vector<Origin> s_requested_origins;
static u32 s_last_operation = 0; ///< Where the last entry has stopped.

// The log is written by the thread which executes the game, and usually read by a different one. Everything above
// belongs to whoever has the lock, except for the vertices and programs which are added by the first one.
static std::vector<u32> s_log;
static LogEntry s_block = {};   ///< The one which is being executed.
static u32 s_end_operation = 0; ///< The last one of that block.
static u32* s_block_addresses = nullptr;
static u32 s_log_position = 0; ///< Where the current block is going to be added.
static u32 s_log_published = 0;
static u32 s_num_requests = 0;
static bool s_has_lock = false;
static std::unique_ptr<Worker> s_worker;
alignas(64) static std::atomic<u32> s_log_end{0};       ///< Up to here it can be read by the other thread.
alignas(64) static std::atomic<u32> s_log_processed{0}; ///< Written by whoever has the lock.
alignas(64) static std::atomic_bool s_is_locked{false};
static std::atomic_bool s_is_lock_requested{false};

static std::vector<Origin> s_queue;

static std::array<PreparedPoints, 2> s_prepared_points; ///< Of the last two frames, because the game can go back.
static u32 s_frame_to_prepare = 0;
static std::atomic_bool s_has_frame_to_prepare{false};

enum class MatcherState : u8
{
  Idle,
  Waiting, ///< The other thread has not started yet.
  Running,
};
static FrameGen::Matcher* s_matcher = nullptr;
static const FrameGen::List* s_matcher_list = nullptr;
static std::atomic<MatcherState> s_matcher_state{MatcherState::Idle};

} // namespace CPU::DataFlow

void CPU::DataFlow::UpdateEnabled()
{
  if (!g_settings.IsFrameGenerationEnabled())
  {
    Shutdown();
    return;
  }

  if (s_combinations.empty())
  {
    s_combinations.resize(NUM_COMBINATIONS);
    s_source_indices.resize(NUM_COMBINATIONS);
    s_address_list_indices.resize(NUM_COMBINATIONS);
    s_vertices.resize(NUM_VERTICES);
    s_transform_registers.resize(NUM_TRANSFORMS);
    s_transforms.resize(NUM_TRANSFORMS);
    s_log.resize(LOG_SIZE);
    s_requested_origins.resize(NUM_REQUESTS);
  }
  if (s_programs.empty())
    s_programs.push_back({});

  // It takes longer without this, but nothing else changes.
  static constexpr u32 MIN_PROCESSORS = 4;
  if (!s_worker && std::thread::hardware_concurrency() >= MIN_PROCESSORS)
  {
    s_worker = std::make_unique<Worker>();
    if (!s_worker->thread.Start([worker = s_worker.get()]() { RunWorker(worker); }))
      s_worker.reset();
  }

  g_enabled = true;
  Reset();
}

void CPU::DataFlow::Shutdown()
{
  g_enabled = false;
  FinishMatching();
  if (s_worker)
  {
    s_worker->should_stop.store(true);
    s_worker->semaphore.Post();
    Unlock();
    s_worker->thread.Join();
    s_worker.reset();
  }
  s_log = {};
  s_requested_origins = {};
  s_log_position = 0;
  s_log_published = 0;
  s_log_end.store(0);
  s_log_processed.store(0);
  s_block = {};
  s_end_operation = 0;
  s_block_addresses = nullptr;
  s_combinations = {};
  s_source_indices = {};
  s_address_list_indices = {};
  s_address_lists = {};
  s_sources = {};
  s_prepared_points = {};
  s_frame_to_prepare = 0;
  s_has_frame_to_prepare.store(false);
  s_vertices = {};
  s_transform_registers = {};
  s_transforms = {};
  s_memory = {};
  s_current_memory = nullptr;
  s_current_used_pages = nullptr;
  s_ram_size = 0;
}

void CPU::DataFlow::Reset()
{
  if (!g_enabled)
    return;

  // Everything that has been drawn before belongs to a different time.
  Lock();
  s_log_processed.store(s_log_position, std::memory_order_release);
  ForgetBlock();
  s_registers = {};
  s_transform_origins = {};

  const u32 num_pages = (Bus::g_ram_size + PAGE_SIZE) / PAGE_SIZE;
  if (s_ram_size != Bus::g_ram_size)
  {
    s_ram_size = Bus::g_ram_size;
    for (MemoryFrame& frame : s_memory)
    {
      frame.origins = std::make_unique<Origin[]>((s_ram_size + PAGE_SIZE) / 2);
      frame.used_pages.assign(num_pages, 0);
    }
  }

  for (u32 i = 0; i < NUM_MEMORY_FRAMES; i++)
    NextFrame(false);
  for (PreparedPoints& points : s_prepared_points)
    points.frame = 0;
}

ALWAYS_INLINE_RELEASE CPU::DataFlow::Origin CPU::DataFlow::Combine(Origin a, Origin b)
{
  if (a == 0 || a == b)
    return b;
  if (b == 0)
    return a;

  s_combinations[s_num_combinations % NUM_COMBINATIONS] = Combination{a, b};
  return (s_num_combinations++ & COMBINATION_MASK) | COMBINATION;
}

ALWAYS_INLINE CPU::DataFlow::Origin CPU::DataFlow::GetAddressOrigin(u32 address)
{
  address &= PHYSICAL_MEMORY_ADDRESS_MASK;
  if (address < Bus::RAM_MIRROR_END)
    return (address & Bus::g_ram_mask) | ADDRESS;

  // Hardware registers don't have anything to do with the game's objects.
  const bool is_memory = ((address & SCRATCHPAD_ADDR_MASK) == SCRATCHPAD_ADDR || address >= Bus::BIOS_BASE);
  return is_memory ? ((address & ADDRESS_MASK) | ADDRESS) : 0;
}

ALWAYS_INLINE CPU::DataFlow::Origin* CPU::DataFlow::GetMemory(u32 address)
{
  address &= PHYSICAL_MEMORY_ADDRESS_MASK;
  if (address < Bus::RAM_MIRROR_END)
    return &s_current_memory[(address & Bus::g_ram_mask) / 2];
  else if ((address & SCRATCHPAD_ADDR_MASK) == SCRATCHPAD_ADDR)
    return &s_current_memory[(Bus::g_ram_size + (address & SCRATCHPAD_OFFSET_MASK)) / 2];
  else
    return nullptr;
}

ALWAYS_INLINE CPU::DataFlow::Origin CPU::DataFlow::Load8Or16(u32 address)
{
  const Origin* const memory = GetMemory(address);
  const Origin origin = memory ? *memory : 0;
  return (origin == 0) ? GetAddressOrigin(address) : ((origin == CONSTANT) ? 0 : origin);
}

ALWAYS_INLINE CPU::DataFlow::Origin CPU::DataFlow::Load32(u32 address)
{
  address &= ~3u;
  const Origin* const memory = GetMemory(address);
  if (!memory || (memory[0] | memory[1]) == 0)
    return GetAddressOrigin(address);
  else if (memory[0] == memory[1])
    return (memory[0] == CONSTANT) ? 0 : memory[0];
  else
    return Combine(Load8Or16(address), Load8Or16(address + 2));
}

ALWAYS_INLINE void CPU::DataFlow::Store(u32 address, Origin origin, u32 count)
{
  Origin* const memory = GetMemory(address);
  if (!memory)
    return;

  s_current_used_pages[static_cast<size_t>(memory - s_current_memory) / (PAGE_SIZE / 2)] = 1;
  for (u32 i = 0; i < count; i++)
    memory[i] = (origin == 0) ? static_cast<Origin>(CONSTANT) : origin;
}

u32 CPU::DataFlow::Decode(Instruction inst, Instruction previous, u32 index, Operation* out)
{
  u32 count = 0;
  const auto add = [out, &count](OperationType type, u32 dst, u32 src1 = 0, u32 src2 = 0) {
    out[count++] = Operation{type, static_cast<u8>(dst), static_cast<u8>(src1), static_cast<u8>(src2)};
  };
  const auto set = [&add](u32 dst, u32 src1, u32 src2 = REG_ZERO) {
    if (dst == REG_ZERO)
      return;
    if (src1 != REG_ZERO && src2 != REG_ZERO && src1 != src2)
      add(OperationType::Combine, dst, src1, src2);
    else if ((src1 | src2) == REG_ZERO)
      add(OperationType::Clear, dst);
    else if (dst != (src1 | src2))
      add(OperationType::Move, dst, src1 | src2);
  };

  const u32 rs = static_cast<u32>(inst.r.rs.GetValue());
  const u32 rt = static_cast<u32>(inst.r.rt.GetValue());
  const u32 rd = static_cast<u32>(inst.r.rd.GetValue());
  switch (inst.op)
  {
    case InstructionOp::funct:
    {
      switch (inst.r.funct)
      {
        case InstructionFunct::sll:
        case InstructionFunct::srl:
        case InstructionFunct::sra:
        case InstructionFunct::sllv:
        case InstructionFunct::srlv:
        case InstructionFunct::srav:
          set(rd, rt);
          break;

        case InstructionFunct::mfhi:
          set(rd, REG_HI);
          break;
        case InstructionFunct::mthi:
          set(REG_HI, rs);
          break;
        case InstructionFunct::mflo:
          set(rd, REG_LO);
          break;
        case InstructionFunct::mtlo:
          set(REG_LO, rs);
          break;

        case InstructionFunct::mult:
        case InstructionFunct::multu:
        case InstructionFunct::div:
        case InstructionFunct::divu:
          set(REG_HI, rs, rt);
          set(REG_LO, REG_HI);
          break;

        case InstructionFunct::add:
        case InstructionFunct::addu:
        case InstructionFunct::sub:
        case InstructionFunct::subu:
        case InstructionFunct::and_:
        case InstructionFunct::or_:
        case InstructionFunct::xor_:
        case InstructionFunct::nor:
          set(rd, rs, rt);
          break;

        case InstructionFunct::slt:
        case InstructionFunct::sltu:
        case InstructionFunct::jalr:
          set(rd, REG_ZERO);
          break;

        default:
          break;
      }
    }
    break;

    case InstructionOp::b:
    {
      if ((rt & 0x1Eu) == 0x10u)
        set(REG_RA, REG_ZERO);
    }
    break;

    case InstructionOp::jal:
      set(REG_RA, REG_ZERO);
      break;

    case InstructionOp::addi:
    case InstructionOp::addiu:
    case InstructionOp::andi:
    case InstructionOp::ori:
    case InstructionOp::xori:
      set(rt, rs);
      break;

    case InstructionOp::slti:
    case InstructionOp::sltiu:
    case InstructionOp::lui:
      set(rt, REG_ZERO);
      break;

    case InstructionOp::lb:
    case InstructionOp::lbu:
    case InstructionOp::lh:
    case InstructionOp::lhu:
      add(OperationType::Load8Or16, (rt == REG_ZERO) ? REG_NONE : rt);
      break;

    case InstructionOp::lw:
      add(OperationType::Load32, (rt == REG_ZERO) ? REG_NONE : rt);
      break;

    case InstructionOp::lwl:
    case InstructionOp::lwr:
    {
      const InstructionOp other = (inst.op == InstructionOp::lwl) ? InstructionOp::lwr : InstructionOp::lwl;
      const bool is_second = (previous.op == other && previous.i.rt == inst.i.rt);
      add(is_second ? OperationType::LoadSecondHalf : OperationType::Load32, (rt == REG_ZERO) ? REG_NONE : rt);
    }
    break;

    case InstructionOp::sb:
      add(OperationType::Store8, 0, rt);
      break;

    case InstructionOp::sh:
      add(OperationType::Store16, 0, rt);
      break;

    case InstructionOp::sw:
    case InstructionOp::swl:
    case InstructionOp::swr:
      add(OperationType::Store32, 0, rt);
      break;

    case InstructionOp::cop0:
    {
      if (inst.cop.IsCommonInstruction() && inst.cop.CommonOp() == CopCommonInstruction::mfcn)
        set(rt, REG_ZERO);
    }
    break;

    case InstructionOp::lwc2:
    case InstructionOp::swc2:
    case InstructionOp::cop2:
    {
      // Some registers can't be read or written like the others.
      const auto get_source = [](u32 reg) -> u32 {
        switch (reg)
        {
          case 15: // SXYP
            return REG_GTE_SXY2;
          case 28: // IRGB
          case 29: // ORGB
          case 31: // LZCR
          case 63: // FLAG
            return REG_ZERO;
          default:
            return REG_GTE + reg;
        }
      };
      const auto write = [&set, &add](u32 reg, u32 src) {
        switch (reg)
        {
          case 15: // SXYP
            add(OperationType::PushSXY, 0, src);
            break;
          case 28: // IRGB
          {
            for (u32 i = 0; i < 3; i++)
              set(REG_GTE_IR1 + i, REG_ZERO);
          }
          break;
          case 29: // ORGB
          case 31: // LZCR
          case 63: // FLAG
            break;
          default:
            set(REG_GTE + reg, src);
            break;
        }
      };

      if (inst.op == InstructionOp::lwc2)
      {
        if (rt != 15 && rt < 28)
        {
          add(OperationType::Load32, REG_GTE + rt);
          break;
        }
        add(OperationType::Load32, REG_NONE);
        write(rt, REG_NONE);
        break;
      }
      else if (inst.op == InstructionOp::swc2)
      {
        add(OperationType::Store32, 0, get_source(rt));
        break;
      }
      else if (inst.cop.IsCommonInstruction())
      {
        switch (inst.cop.CommonOp())
        {
          case CopCommonInstruction::mfcn:
            set(rt, get_source(rd));
            break;
          case CopCommonInstruction::cfcn:
            set(rt, get_source(rd + 32));
            break;
          case CopCommonInstruction::mtcn:
            write(rd, rt);
            break;
          case CopCommonInstruction::ctcn:
            write(rd + 32, rt);
            break;
          default:
            break;
        }
        break;
      }

      switch (inst.bits & 0x3Fu)
      {
        case 0x01: // RTPS
          add(OperationType::TransformVertices, 1, index & 0xFFu, index >> 8);
          break;
        case 0x30: // RTPT
          add(OperationType::TransformVertices, 3, index & 0xFFu, index >> 8);
          break;
        case 0x0C: // OP
          add(OperationType::OuterProduct, 0);
          break;
        case 0x12: // MVMVA
          add(OperationType::MultiplyMatrix, (inst.bits >> 13) & 0x3Fu, index & 0xFFu, index >> 8);
          break;
        case 0x28: // SQR
          add(OperationType::Square, 0);
          break;
        case 0x3D: // GPF
          add(OperationType::Scale, 0);
          break;
        case 0x3E: // GPL
          add(OperationType::ScaleAndAdd, 0);
          break;
        case 0x11: // INTPL
          add(OperationType::Interpolate, 0);
          break;
        case 0x06: // NCLIP
        case 0x2D: // AVSZ3
        case 0x2E: // AVSZ4
          // These are used for deciding if and in which order things are drawn, but not where.
          set(REG_GTE_MAC0, REG_ZERO);
          break;
        default:
          add(OperationType::CalculateColor, 0);
          break;
      }
    }
    break;

    default:
      break;
  }

  return count;
}

ALWAYS_INLINE bool CPU::DataFlow::HasAddress(OperationType type)
{
  return (type >= OperationType::Load8Or16 && type <= OperationType::Store32);
}

/// Returns false if the vertices have not been transformed yet.
ALWAYS_INLINE_RELEASE bool CPU::DataFlow::Execute(const Operation& op, u32 pc, const u32*& address)
{
  std::array<Origin, NUM_REGISTERS>& regs = s_registers;
  switch (op.type)
  {
    case OperationType::Clear:
      regs[op.dst] = 0;
      break;

    case OperationType::Move:
      regs[op.dst] = regs[op.src1];
      break;

    case OperationType::Combine:
      regs[op.dst] = Combine(regs[op.src1], regs[op.src2]);
      break;

    case OperationType::Load8Or16:
      regs[op.dst] = Load8Or16(*(address++));
      break;

    case OperationType::Load32:
      regs[op.dst] = Load32(*(address++));
      break;

    case OperationType::LoadSecondHalf:
      regs[op.dst] = Combine(regs[op.dst], Load32(*(address++)));
      break;

    case OperationType::Store8:
    {
      const Origin* const memory = GetMemory(*address);
      const Origin other_half = (memory && *memory != CONSTANT) ? *memory : 0;
      Store(*(address++), Combine(other_half, regs[op.src1]), 1);
    }
    break;

    case OperationType::Store16:
      Store(*(address++), regs[op.src1], 1);
      break;

    case OperationType::Store32:
      Store(*(address++) & ~3u, regs[op.src1], 2);
      break;

    case OperationType::PushSXY:
    {
      regs[REG_GTE_SXY0] = regs[REG_GTE_SXY0 + 1];
      regs[REG_GTE_SXY0 + 1] = regs[REG_GTE_SXY2];
      regs[REG_GTE_SXY2] = regs[op.src1];
    }
    break;

    case OperationType::TransformVertices:
      if (s_next_vertex == s_end_vertex)
        return false;
      ExecuteTransform(pc + (op.src1 | (ZeroExtend32(op.src2) << 8)) * sizeof(Instruction), op.dst);
      break;

    case OperationType::MultiplyMatrix:
      if (IsVertexTransform(ZeroExtend32(op.dst) << 13) && s_next_vertex == s_end_vertex)
        return false;
      ExecuteMultiplyMatrix(op.dst, pc + (op.src1 | (ZeroExtend32(op.src2) << 8)) * sizeof(Instruction));
      break;

    case OperationType::OuterProduct:
    {
      const Origin ir = Combine(Combine(regs[REG_GTE_IR1], regs[REG_GTE_IR1 + 1]), regs[REG_GTE_IR1 + 2]);
      const Origin rt = Combine(Combine(regs[REG_GTE_RT], regs[REG_GTE_RT + 2]), regs[REG_GTE_RT + 4]);
      const Origin result = Combine(ir, rt);
      for (u32 i = 0; i < 3; i++)
        regs[REG_GTE_IR1 + i] = regs[REG_GTE_MAC1 + i] = result;
    }
    break;

    case OperationType::Square:
    {
      for (u32 i = 0; i < 3; i++)
        regs[REG_GTE_MAC1 + i] = regs[REG_GTE_IR1 + i];
    }
    break;

    case OperationType::Scale:
    {
      for (u32 i = 0; i < 3; i++)
        regs[REG_GTE_IR1 + i] = regs[REG_GTE_MAC1 + i] = Combine(regs[REG_GTE_IR1 + i], regs[REG_GTE_IR0]);
    }
    break;

    case OperationType::ScaleAndAdd:
    case OperationType::Interpolate:
    {
      const u32 base = (op.type == OperationType::ScaleAndAdd) ? REG_GTE_MAC1 : REG_GTE_FC;
      for (u32 i = 0; i < 3; i++)
      {
        regs[REG_GTE_IR1 + i] = regs[REG_GTE_MAC1 + i] =
          Combine(Combine(regs[base + i], regs[REG_GTE_IR1 + i]), regs[REG_GTE_IR0]);
      }
    }
    break;

    case OperationType::CalculateColor:
    {
      for (u32 i = 0; i < 3; i++)
        regs[REG_GTE_IR1 + i] = regs[REG_GTE_MAC1 + i] = regs[REG_GTE_RGB0 + i] = 0;
      regs[REG_GTE_MAC0] = 0;
    }
    break;
  }

  return true;
}

/// Remembers what the next vertex was made from, and returns its own origin.
CPU::DataFlow::Origin CPU::DataFlow::AddVertexOrigins(u32 index, u32 matrix, u32 translation, u32 code)
{
  std::array<Origin, NUM_REGISTERS>& regs = s_registers;
  TransformedVertex& v = s_vertices[s_next_vertex % NUM_VERTICES];
  std::array<Origin, 8> origins;
  std::copy_n(&regs[matrix], 5, origins.begin());
  std::copy_n(&regs[translation], 3, origins.begin() + 5);
  if (s_num_transforms == 0 || s_transforms[(s_num_transforms - 1) % NUM_TRANSFORMS].registers != v.registers ||
      s_transform_origins != origins)
  {
    s_transform_origins = origins;
    Origin rotation = 0;
    for (u32 i = 0; i < 5; i++)
      rotation = Combine(rotation, origins[i]);
    s_transforms[s_num_transforms++ % NUM_TRANSFORMS] =
      Transform{v.registers, {origins[5], origins[6], origins[7]}, rotation};
  }
  v.transform = s_num_transforms - 1;
  v.code = code;
  v.origin_xy = regs[REG_GTE + index * 2];
  v.origin_z = regs[REG_GTE + index * 2 + 1];
  return (s_next_vertex++ & VERTEX_MASK) | VERTEX;
}

void CPU::DataFlow::ExecuteTransform(u32 code, u32 count)
{
  std::array<Origin, NUM_REGISTERS>& regs = s_registers;
  for (u32 i = 0; i < count && s_next_vertex != s_end_vertex; i++)
  {
    const Origin result = AddVertexOrigins(i, REG_GTE_RT, REG_GTE_TR, code);
    regs[REG_GTE_SXY0] = regs[REG_GTE_SXY0 + 1];
    regs[REG_GTE_SXY0 + 1] = regs[REG_GTE_SXY2];
    regs[REG_GTE_SXY2] = result;
    for (u32 j = 0; j < 3; j++)
      regs[REG_GTE_SZ0 + j] = regs[REG_GTE_SZ0 + j + 1];
    regs[REG_GTE_SZ0 + 3] = result;
    regs[REG_GTE_IR0] = regs[REG_GTE_MAC0] = result;
    for (u32 j = 0; j < 3; j++)
      regs[REG_GTE_IR1 + j] = regs[REG_GTE_MAC1 + j] = result;
  }
}

void CPU::DataFlow::ExecuteMultiplyMatrix(u32 bits, u32 code)
{
  static constexpr std::array<u32, 3> MATRICES = {{REG_GTE_RT, REG_GTE + 40, REG_GTE + 48}};
  static constexpr std::array<u32, 3> VECTORS = {{REG_GTE_TR, REG_GTE + 45, REG_GTE_FC}};
  static constexpr std::array<std::array<u32, 2>, 3> ROWS = {{{0, 1}, {1, 2}, {3, 4}}};

  std::array<Origin, NUM_REGISTERS>& regs = s_registers;
  const u32 translation = bits & 3, vector = (bits >> 2) & 3, matrix = (bits >> 4) & 3;
  const Origin vertex =
    IsVertexTransform(bits << 13) ? AddVertexOrigins(vector, MATRICES[matrix], VECTORS[translation], code) : 0;
  const Origin v = (vector == 3) ? Combine(Combine(regs[REG_GTE_IR1], regs[REG_GTE_IR1 + 1]), regs[REG_GTE_IR1 + 2]) :
                                   Combine(regs[REG_GTE + vector * 2], regs[REG_GTE + vector * 2 + 1]);
  for (u32 i = 0; i < 3; i++)
  {
    const Origin t = (translation == 3) ? 0 : regs[VECTORS[translation] + i];
    const Origin m =
      (matrix == 3) ? 0 : Combine(regs[MATRICES[matrix] + ROWS[i][0]], regs[MATRICES[matrix] + ROWS[i][1]]);
    regs[REG_GTE_MAC1 + i] = Combine(vertex, Combine(v, Combine(t, m)));
  }
  for (u32 i = 0; i < 3; i++)
    regs[REG_GTE_IR1 + i] = regs[REG_GTE_MAC1 + i];
}

/// Most of what a game calculates are addresses. Those are known already, so nothing has to be done for registers which
/// are overwritten before anything else reads them.
void CPU::DataFlow::RemoveUnused(size_t first_operation)
{
  std::bitset<NUM_REGISTERS> is_used;
  is_used.set();

  size_t out = s_operations.size();
  for (size_t i = s_operations.size(); i-- > first_operation;)
  {
    const Operation op = s_operations[i];
    switch (op.type)
    {
      case OperationType::Clear:
      case OperationType::Move:
      case OperationType::Combine:
      {
        if (!is_used[op.dst])
          continue;
        is_used.reset(op.dst);
        if (op.type != OperationType::Clear)
          is_used.set(op.src1);
        if (op.type == OperationType::Combine)
          is_used.set(op.src2);
      }
      break;

      case OperationType::Load8Or16:
      case OperationType::Load32:
        is_used.reset(op.dst);
        break;

      case OperationType::LoadSecondHalf:
        is_used.set(op.dst);
        break;

      case OperationType::Store8:
      case OperationType::Store16:
      case OperationType::Store32:
        is_used.set(op.src1);
        break;

      default:
      {
        // All of the others work with the registers of the GTE.
        if (op.type == OperationType::PushSXY)
          is_used.set(op.src1);
        for (u32 j = REG_GTE; j < NUM_REGISTERS; j++)
          is_used.set(j);
      }
      break;
    }
    s_operations[--out] = op;
  }
  s_operations.erase(s_operations.begin() + first_operation, s_operations.begin() + out);
}

u32 CPU::DataFlow::AddProgram(std::span<const Instruction> instructions, u32 pc)
{
  // The other thread must not use the lists while they are changing.
  Lock();

  Program program = {pc, static_cast<u32>(s_operations.size()), 0, 0, true};
  std::array<Operation, 4> operations;
  for (u32 i = 0; i < static_cast<u32>(instructions.size()); i++)
  {
    const u32 count = Decode(instructions[i], (i > 0) ? instructions[i - 1] : Instruction{}, i, operations.data());
    s_operations.insert(s_operations.end(), operations.begin(), operations.begin() + count);
  }
  RemoveUnused(program.first_operation);
  program.end_operation = static_cast<u32>(s_operations.size());
  for (u32 i = program.first_operation; i < program.end_operation; i++)
  {
    const OperationType type = s_operations[i].type;
    program.num_addresses += BoolToUInt32(HasAddress(type));
    program.is_repeatable &=
      (type == OperationType::Clear || type == OperationType::Load8Or16 || type == OperationType::Load32);
  }
  s_programs.push_back(program);
  return static_cast<u32>(s_programs.size() - 1);
}

void CPU::DataFlow::ClearPrograms()
{
  Synchronize();
  ForgetBlock();
  s_operations.clear();
  s_programs.clear();
  s_programs.push_back({});
}

/// Follows everything that has been executed of a block, and updates the entry.
ALWAYS_INLINE_RELEASE void CPU::DataFlow::ExecuteEntry(LogEntry* entry, const u32* addresses)
{
  if (entry->next_operation == LogEntry::CONTINUE)
  {
    entry->next_operation = s_last_operation;
    entry->next_vertex = s_next_vertex;
  }

  const Program& program = s_programs[entry->program];
  const Operation* op = s_operations.data() + entry->next_operation;
  const Operation* const end = s_operations.data() + program.end_operation;
  const u32* address = addresses + entry->next_address;
  s_next_vertex = entry->next_vertex;
  s_end_vertex = entry->end_vertex;
  if (entry->next_operation == program.first_operation && entry->num_addresses == program.num_addresses) [[likely]]
  {
    while (op != end && Execute(*op, program.pc, address))
      op++;
  }
  else
  {
    // The GPU can ask for something while the block is still being executed. So this stops at the first load or store
    // for which the address isn't known, and at vertices which have not been transformed yet.
    const u32* const end_address = addresses + entry->num_addresses;
    while (op != end && (!HasAddress(op->type) || address != end_address) && Execute(*op, program.pc, address))
      op++;
  }
  s_last_operation = entry->next_operation = static_cast<u32>(op - s_operations.data());
  entry->next_address = static_cast<u16>(address - addresses);
  entry->next_vertex = s_next_vertex;
}

/// Needs the lock. The other thread stops early if somebody is waiting for that.
void CPU::DataFlow::ProcessLog(u32 end, bool can_stop)
{
  u32 pos = s_log_processed.load(std::memory_order_relaxed);
  while (pos != end)
  {
    const u32* const data = &s_log[pos % LOG_SIZE];
    if (*data == LOG_SKIP)
    {
      pos += LOG_SIZE - (pos % LOG_SIZE);
      continue;
    }
    else if (*data == LOG_REQUEST)
    {
      s_requested_origins[data[2] % NUM_REQUESTS] = GetOrigin(data[1]);
      pos += LOG_REQUEST_SIZE;
      continue;
    }

    LogEntry entry;
    std::memcpy(&entry, data, sizeof(entry));
    pos += LOG_ENTRY_SIZE + entry.num_addresses;
    ExecuteEntry(&entry, data + LOG_ENTRY_SIZE);
    if (can_stop && s_is_lock_requested.load(std::memory_order_relaxed))
      break;
  }
  s_log_processed.store(pos, std::memory_order_release);
}

/// Everything that has been added to the log can be processed now.
void CPU::DataFlow::PublishLog()
{
  const u32 num_pending = s_log_position - s_log_processed.load(std::memory_order_acquire);
  s_log_published = s_log_position;
  if (!s_worker || num_pending > LOG_SIZE / 2) [[unlikely]]
  {
    Lock();
    ProcessLog(s_log_position, false);
    if (!s_worker)
      return;
  }

  Unlock();
  s_log_end.store(s_log_position, std::memory_order_seq_cst);
  if (s_worker->is_sleeping.load(std::memory_order_seq_cst))
    s_worker->semaphore.Post();
}

ALWAYS_INLINE static void WaitForOtherThread()
{
#if defined(CPU_ARCH_SSE)
  _mm_pause();
#elif defined(CPU_ARCH_ARM64) && defined(_MSC_VER) && !defined(__clang__)
  __isb(_ARM64_BARRIER_SY);
#elif defined(CPU_ARCH_ARM64) || defined(CPU_ARCH_ARM32)
  __asm__ __volatile__("isb");
#endif
}

ALWAYS_INLINE void CPU::DataFlow::Lock()
{
  if (s_has_lock)
    return;

  s_is_lock_requested.store(true, std::memory_order_relaxed);
  while (s_is_locked.exchange(true, std::memory_order_acquire))
    WaitForOtherThread();
  s_is_lock_requested.store(false, std::memory_order_relaxed);
  s_has_lock = true;
}

ALWAYS_INLINE void CPU::DataFlow::Unlock()
{
  if (std::exchange(s_has_lock, false))
    s_is_locked.store(false, std::memory_order_release);
}

/// Has to be called before using anything that depends on what has been executed. The lock is kept until there is
/// enough to do for the other thread again.
void CPU::DataFlow::Synchronize()
{
  Lock();
  s_num_known_vertices = s_num_vertices;
  ProcessLog(s_log_position, false);
  if (s_block.next_operation != s_end_operation)
  {
    s_block.end_vertex = s_num_vertices;
    ExecuteEntry(&s_block, s_block_addresses);
  }
}

void CPU::DataFlow::RunWorker(Worker* worker)
{
  // The next blocks are only a few microseconds away while the game is running. After that, there's nothing to do until
  // the next frame.
  static constexpr u32 MAX_IDLE_LOOPS = 4096;

  Threading::SetNameOfCurrentThread("Data Flow");

  u32 num_idle_loops = 0;
  while (!worker->should_stop.load(std::memory_order_relaxed))
  {
    const auto has_work = [](std::memory_order order) {
      return (static_cast<s32>(s_log_end.load(order) - s_log_processed.load(std::memory_order_relaxed)) > 0);
    };
    if (s_has_frame_to_prepare.load(std::memory_order_relaxed) &&
        !s_is_locked.exchange(true, std::memory_order_acquire))
    {
      s_has_frame_to_prepare.store(false, std::memory_order_relaxed);
      if (const u32 frame_number = std::exchange(s_frame_to_prepare, 0); frame_number != 0)
        PreparePoints(&s_prepared_points[frame_number % s_prepared_points.size()], frame_number);
      s_is_locked.store(false, std::memory_order_release);
      num_idle_loops = 0;
      continue;
    }
    if (s_matcher_state.load(std::memory_order_relaxed) == MatcherState::Waiting &&
        !s_is_locked.exchange(true, std::memory_order_acquire))
    {
      if (MatcherState expected = MatcherState::Waiting;
          s_matcher_state.compare_exchange_strong(expected, MatcherState::Running, std::memory_order_acquire))
      {
        const u32 frame_number = s_frame - 1;
        const PreparedPoints& points = s_prepared_points[frame_number % s_prepared_points.size()];
        if (points.frame == frame_number)
          s_matcher->MatchPoints(*s_matcher_list, points.list);
        s_matcher_state.store(MatcherState::Idle, std::memory_order_release);
      }
      s_is_locked.store(false, std::memory_order_release);
      num_idle_loops = 0;
      continue;
    }
    if (has_work(std::memory_order_relaxed) && !s_is_lock_requested.load(std::memory_order_relaxed) &&
        !s_is_locked.exchange(true, std::memory_order_acquire))
    {
      if (const u32 end = s_log_end.load(std::memory_order_acquire);
          static_cast<s32>(end - s_log_processed.load(std::memory_order_relaxed)) > 0)
      {
        ProcessLog(end, true);
      }
      s_is_locked.store(false, std::memory_order_release);
      num_idle_loops = 0;
      continue;
    }

    WaitForOtherThread();
    if (++num_idle_loops < MAX_IDLE_LOOPS)
      continue;

    num_idle_loops = 0;
    worker->is_sleeping.store(true, std::memory_order_seq_cst);
    if (!has_work(std::memory_order_seq_cst) && !s_has_frame_to_prepare.load(std::memory_order_seq_cst) &&
        s_matcher_state.load(std::memory_order_seq_cst) != MatcherState::Waiting &&
        !worker->should_stop.load(std::memory_order_seq_cst))
    {
      worker->semaphore.Wait();
    }
    worker->is_sleeping.store(false, std::memory_order_seq_cst);
  }
}

/// Continues after an entry of this size.
ALWAYS_INLINE_RELEASE void CPU::DataFlow::AddToLog(u32 size)
{
  // There has to be enough space for the next one.
  s_log_position += size;
  if (const u32 offset = s_log_position % LOG_SIZE; offset + MAX_LOG_ENTRY_SIZE > LOG_SIZE)
  {
    s_log[offset] = LOG_SKIP;
    s_log_position += LOG_SIZE - offset;
  }
  s_block_addresses = &s_log[s_log_position % LOG_SIZE] + LOG_ENTRY_SIZE;
  if (s_log_position - s_log_published >= LOG_BATCH_SIZE)
    PublishLog();
}

/// Adds the current block to the log.
ALWAYS_INLINE_RELEASE void CPU::DataFlow::FinishBlock()
{
  if (s_block.next_operation == s_end_operation)
    return;

  s_block.end_vertex = s_num_vertices;
  std::memcpy(&s_log[s_log_position % LOG_SIZE], &s_block, sizeof(s_block));
  AddToLog(LOG_ENTRY_SIZE + s_block.num_addresses);
}

/// Continues without a block.
void CPU::DataFlow::ForgetBlock()
{
  s_block = {};
  s_block.next_vertex = s_num_vertices;
  s_end_operation = 0;
  s_block_addresses = &s_log[s_log_position % LOG_SIZE] + LOG_ENTRY_SIZE;
}

void CPU::DataFlow::BeginBlock(u32 program)
{
  // Games spend a lot of time on waiting for something to happen.
  const Program& p = s_programs[program];
  if (program != s_block.program || !p.is_repeatable)
    FinishBlock();

  // The instructions are processed when the block is finished. That's not visible from here, but it is when the next
  // one starts.
  s_block.program = program;
  s_block.next_operation = p.first_operation;
  s_block.next_address = 0;
  s_block.num_addresses = 0;
  s_block.next_vertex = s_num_vertices;
  s_end_operation = p.end_operation;
}

void CPU::DataFlow::ExecuteInstruction(Instruction instruction, u32 pc)
{
  // There could be a compiled block before this. Whatever it has not used belongs to this instruction.
  Synchronize();
  s_next_vertex = s_block.next_vertex;
  s_end_vertex = s_num_vertices;

  std::array<Operation, 4> operations;
  const u32 count = Decode(instruction, s_previous_instruction, 0, operations.data());
  const u32* address = s_block_addresses + s_block.next_address;
  const u32* const end_address = s_block_addresses + s_block.num_addresses;
  for (u32 i = 0;
       i < count && (!HasAddress(operations[i].type) || address != end_address) && Execute(operations[i], pc, address);
       i++)
    ;

  s_previous_instruction.bits = instruction.bits;
  ForgetBlock();
}

void CPU::DataFlow::AddAddress(u32 address)
{
  if (s_block.num_addresses < MAX_ADDRESSES) [[likely]]
    s_block_addresses[s_block.num_addresses++] = address;
}

CPU::DataFlow::TransformedVertex& CPU::DataFlow::AddVertex(const GTE::TransformRegs& regs, const s16* model,
                                                           bool is_projected)
{
  if (s_num_transform_registers == 0 ||
      std::memcmp(&s_transform_registers[(s_num_transform_registers - 1) % NUM_TRANSFORMS], &regs, sizeof(regs)) != 0)
  {
    s_transform_registers[s_num_transform_registers++ % NUM_TRANSFORMS] = regs;
  }

  TransformedVertex& v = s_vertices[s_num_vertices++ % NUM_VERTICES];
  v.v = {};
  v.model = {model[0], model[1], model[2]};
  v.is_projected = is_projected;
  v.sxy = 0;
  v.frame = s_frame;
  v.registers = s_num_transform_registers - 1;
  v.transform = 0;
  v.code = 0;
  v.origin_xy = 0;
  v.origin_z = 0;
  return v;
}

void CPU::DataFlow::AddVertex(const s16* model, float x, float y, float z)
{
  TransformedVertex& v = AddVertex(GTE::GetTransformRegs(), model, true);
  v.v = FrameGen::Vertex{x, y, z / 32768.0f};
  v.sxy = g_state.gte_regs.dr32[14];
}

void CPU::DataFlow::AddVertex(const GTE::TransformRegs& regs, const s16* model)
{
  AddVertex(regs, model, false);
}

u32 CPU::DataFlow::RequestOrigin(u32 address)
{
  // What has been executed of the current block comes first.
  if (s_block.next_operation != s_end_operation &&
      (s_block.next_operation != LogEntry::CONTINUE || s_block.num_addresses != 0 ||
       s_block.next_vertex != s_num_vertices))
  {
    FinishBlock();
    s_block.next_operation = LogEntry::CONTINUE;
    s_block.next_address = 0;
    s_block.num_addresses = 0;
    s_block.next_vertex = s_num_vertices;
  }

  // Zero means that there's nothing.
  s_num_requests += (s_num_requests == 0xFFFFFFFFu) ? 2 : 1;
  const std::array<u32, LOG_REQUEST_SIZE> request = {LOG_REQUEST, address, s_num_requests};
  const u32* const old_addresses = s_block_addresses;
  std::memcpy(&s_log[s_log_position % LOG_SIZE], request.data(), sizeof(request));
  AddToLog(LOG_REQUEST_SIZE);

  // These belong to an instruction which isn't part of a block.
  if (s_block.num_addresses != 0) [[unlikely]]
    std::memmove(s_block_addresses, old_addresses, s_block.num_addresses * sizeof(u32));
  return s_num_requests;
}

CPU::DataFlow::Origin CPU::DataFlow::GetOrigin(u32 address)
{
  address &= PHYSICAL_MEMORY_ADDRESS_MASK;
  if (address >= Bus::RAM_MIRROR_END)
    return 0;

  const size_t index = (address & Bus::g_ram_mask & ~3u) / 2;
  for (u32 i = 0; i < NUM_MEMORY_FRAMES; i++)
  {
    const Origin* const memory = &s_memory[(s_frame - i) % NUM_MEMORY_FRAMES].origins[index];
    if ((memory[0] | memory[1]) != 0)
      return Combine((memory[0] == CONSTANT) ? 0 : memory[0], (memory[1] == CONSTANT) ? 0 : memory[1]);
  }

  // It has been there for a long time.
  return GetAddressOrigin(address);
}

void CPU::DataFlow::NextFrame(bool is_recording)
{
  Synchronize();

  s_frame++;
  s_first_vertices[s_frame % NUM_FRAMES] = s_num_vertices;
  s_first_combinations[s_frame % NUM_FRAMES] = s_num_combinations;

  MemoryFrame& memory = s_memory[s_frame % NUM_MEMORY_FRAMES];
  s_current_memory = memory.origins.get();
  s_current_used_pages = memory.used_pages.data();
  for (size_t i = 0; i < memory.used_pages.size(); i++)
  {
    if (std::exchange(memory.used_pages[i], static_cast<u8>(0)) != 0)
      std::fill_n(&s_current_memory[i * (PAGE_SIZE / 2)], PAGE_SIZE / 2, 0u);
  }

  // Everything that was transformed until now is usually drawn during the next frame. There's a lot of time until then.
  s_frame_to_prepare = is_recording ? (s_frame - 1) : 0;
  if (is_recording && s_worker)
  {
    Unlock();
    s_has_frame_to_prepare.store(true, std::memory_order_seq_cst);
    if (s_worker->is_sleeping.load(std::memory_order_seq_cst))
      s_worker->semaphore.Post();
  }
}

CPU::DataFlow::Position CPU::DataFlow::GetPosition()
{
  Synchronize();
  return Position{s_frame, s_num_vertices, s_registers};
}

void CPU::DataFlow::GoBackTo(const Position& position)
{
  // Most of what has been written since then is going to be written again, and it's from the same places. But these
  // vertices would be there twice.
  Synchronize();
  ForgetBlock();
  for (u32 i = position.num_vertices; i != s_num_vertices; i++)
    s_vertices[i % NUM_VERTICES].frame = 0;

  // These are going to be transformed again.
  for (PreparedPoints& points : s_prepared_points)
  {
    if (points.frame >= position.frame)
      points.frame = 0;
  }
  if (s_frame_to_prepare >= position.frame)
    s_frame_to_prepare = 0;

  s_frame = position.frame;
  s_current_memory = s_memory[s_frame % NUM_MEMORY_FRAMES].origins.get();
  s_current_used_pages = s_memory[s_frame % NUM_MEMORY_FRAMES].used_pages.data();
  s_registers = position.registers;
}

/// Adds something that's more recent than everything else.
ALWAYS_INLINE void CPU::DataFlow::Sources::Prepend(const Item& item)
{
  const bool is_vertex = ((item.origin & VERTEX) != 0);
  Item* const items = is_vertex ? vertices.data() : addresses.data();
  u32& count = is_vertex ? num_vertices : num_addresses;
  u32 pos = 0;
  while (pos < count && items[pos].origin != item.origin)
    pos++;
  if (pos == count && count < (is_vertex ? MAX_VERTEX_SOURCES : MAX_SOURCES))
    count++;
  else if (pos == count)
    pos--;
  for (; pos > 0; pos--)
    items[pos] = items[pos - 1];
  items[0] = item;
}

ALWAYS_INLINE void CPU::DataFlow::Sources::Merge(const Sources& a, const Sources& b, Sources* result)
{
  const auto merge = [](const Item* a_items, u32 num_a, const Item* b_items, u32 num_b, Item* items, u32 max_items) {
    u32 count = 0;
    for (u32 i = 0, j = 0; (i < num_a || j < num_b) && count < max_items;)
    {
      const bool use_a =
        (j == num_b || (i < num_a && ((a_items[i].time - b_items[j].time) & COMBINATION_MASK) <= COMBINATION_MASK / 2));
      const Item& item = use_a ? a_items[i++] : b_items[j++];
      u32 k = 0;
      while (k < count && items[k].origin != item.origin)
        k++;
      if (k == count)
        items[count++] = item;
    }
    return count;
  };
  result->num_addresses = merge(a.addresses.data(), a.num_addresses, b.addresses.data(), b.num_addresses,
                                result->addresses.data(), MAX_SOURCES);
  result->num_vertices = merge(a.vertices.data(), a.num_vertices, b.vertices.data(), b.num_vertices,
                               result->vertices.data(), MAX_VERTEX_SOURCES);
}

/// Finds out which addresses and vertices have been added last on the way to a value. Everything that belongs to one
/// thing alone is usually among these: a position in a model is read right before it's used, but the camera is the same
/// for all of them.
const CPU::DataFlow::Sources& CPU::DataFlow::GetSources(u32 combination)
{
  static const Sources EMPTY = {};

  const auto find = [](Origin origin) -> const Sources* {
    // There's no point in following something that goes on forever.
    if (((origin - s_first_combination) & COMBINATION_MASK) >= NUM_COMBINATIONS)
      return &EMPTY;
    const u32 index = s_source_indices[(origin & COMBINATION_MASK) % NUM_COMBINATIONS];
    return (index < s_sources.size() && s_sources[index].origin == origin) ? &s_sources[index] : nullptr;
  };

  s_queue.assign(1, combination);
  while (!s_queue.empty())
  {
    const Origin origin = s_queue.back();
    if (find(origin))
    {
      s_queue.pop_back();
      continue;
    }

    const u32 index = (origin & COMBINATION_MASK) % NUM_COMBINATIONS;
    const Combination& c = s_combinations[index];
    const Sources* const a = ((c.a & COMBINATION) != 0) ? find(c.a) : &EMPTY;
    const Sources* const b = ((c.b & COMBINATION) != 0) ? find(c.b) : &EMPTY;
    if (!a || !b)
    {
      if (!a)
        s_queue.push_back(c.a);
      if (!b)
        s_queue.push_back(c.b);
      continue;
    }
    s_queue.pop_back();

    Sources result;
    if (a == &EMPTY)
      result = *b;
    else if (b == &EMPTY)
      result = *a;
    else
      Sources::Merge(*a, *b, &result);
    result.structure = (((c.a & COMBINATION) != 0) ? a->structure : 1u) * 3u +
                       (((c.b & COMBINATION) != 0) ? b->structure : 1u) * 5u + 1u;
    const u32 time = origin & COMBINATION_MASK;
    if ((c.b & COMBINATION) == 0)
      result.Prepend(Sources::Item{c.b, time});
    if ((c.a & COMBINATION) == 0)
      result.Prepend(Sources::Item{c.a, time});
    result.origin = origin;
    s_source_indices[index] = static_cast<u32>(s_sources.size());
    s_sources.push_back(result);
  }
  return *find(combination);
}

/// Finds out which addresses a value was made from. That's slower, but includes those which are further away.
const CPU::DataFlow::AddressList& CPU::DataFlow::GetAddresses(Origin value)
{
  // Everything that was made from something is newer than that, so this usually ends after a few thousand values.
  static constexpr size_t MAX_LISTS = 1u << 15;
  static const AddressList EMPTY = {};

  const auto find = [](Origin origin) -> const AddressList* {
    if ((origin & COMBINATION) == 0 || ((origin - s_first_combination) & COMBINATION_MASK) >= NUM_COMBINATIONS)
      return &EMPTY;
    const u32 index = s_address_list_indices[(origin & COMBINATION_MASK) % NUM_COMBINATIONS];
    return (index < s_address_lists.size() && s_address_lists[index].origin == origin) ? &s_address_lists[index] :
                                                                                         nullptr;
  };
  const auto is_address = [](Origin origin) { return ((origin & (COMBINATION | VERTEX | ADDRESS)) == ADDRESS); };

  s_queue.assign(1, value);
  while (!s_queue.empty())
  {
    const Origin origin = s_queue.back();
    if (find(origin))
    {
      s_queue.pop_back();
      continue;
    }

    const u32 index = (origin & COMBINATION_MASK) % NUM_COMBINATIONS;
    const Combination& c = s_combinations[index];
    const AddressList* const a = find(c.a);
    const AddressList* const b = find(c.b);
    if (!a || !b)
    {
      if (!a)
        s_queue.push_back(c.a);
      if (!b)
        s_queue.push_back(c.b);
      continue;
    }
    s_queue.pop_back();
    if (s_address_lists.size() == MAX_LISTS)
      return EMPTY;

    AddressList result;
    result.count = 0;
    const u32 time = origin & COMBINATION_MASK;
    if (is_address(c.a) && (!is_address(c.b) || c.a < c.b))
      result.items[result.count++] = Sources::Item{c.a, time};
    if (is_address(c.b))
      result.items[result.count++] = Sources::Item{c.b, time};
    if (is_address(c.a) && is_address(c.b) && c.a > c.b)
      result.items[result.count++] = Sources::Item{c.a, time};

    // What both of them were made from is at the same position in both lists.
    u32 i = 0, j = 0;
    while (i < a->count && j < b->count && result.count < AddressList::MAX_ADDRESSES)
    {
      const Sources::Item &l = a->items[i], &r = b->items[j];
      const u32 age = (l.time - r.time) & COMBINATION_MASK;
      const bool is_same = (age == 0 && l.origin == r.origin);
      const bool use_l = (age == 0) ? (l.origin <= r.origin) : (age <= COMBINATION_MASK / 2);
      result.items[result.count++] = use_l ? l : r;
      i += BoolToUInt32(use_l);
      j += BoolToUInt32(!use_l || is_same);
    }
    const AddressList& rest = (i < a->count) ? *a : *b;
    const u32 first = (i < a->count) ? i : j;
    const u32 num_rest = std::min(rest.count - first, AddressList::MAX_ADDRESSES - result.count);
    std::memcpy(&result.items[result.count], &rest.items[first], num_rest * sizeof(Sources::Item));
    result.count += num_rest;
    s_address_list_indices[index] = static_cast<u32>(s_address_lists.size());
    AddressList& list = s_address_lists.emplace_back();
    list.origin = origin;
    list.count = result.count;
    std::memcpy(list.items.data(), result.items.data(), result.count * sizeof(Sources::Item));
  }
  return *find(value);
}

void CPU::DataFlow::GetAddresses(std::span<const Origin> values, std::vector<u32>* addresses)
{
  addresses->clear();
  for (const Origin value : values)
  {
    if ((value & (COMBINATION | VERTEX | ADDRESS)) == ADDRESS)
      addresses->push_back(value & ADDRESS_MASK);
    const AddressList& list = GetAddresses(value);
    for (u32 i = 0; i < list.count; i++)
      addresses->push_back(list.items[i].origin & ADDRESS_MASK);
  }
  std::sort(addresses->begin(), addresses->end());
  addresses->erase(std::unique(addresses->begin(), addresses->end()), addresses->end());
}

/// There are only a few of them.
size_t CPU::DataFlow::SortAndRemoveDuplicates(u32* values, size_t count)
{
  size_t num_values = 0;
  for (size_t i = 0; i < count; i++)
  {
    const u32 value = values[i];
    size_t pos = num_values;
    while (pos > 0 && values[pos - 1] > value)
      pos--;
    if (pos > 0 && values[pos - 1] == value)
      continue;
    for (size_t j = num_values++; j > pos; j--)
      values[j] = values[j - 1];
    values[pos] = value;
  }
  return num_values;
}

/// The same calculation always has the same structure, no matter which addresses it was made with.
u32 CPU::DataFlow::GetStructure(Origin origin)
{
  return ((origin & COMBINATION) != 0) ? GetSources(origin).structure : BoolToUInt32(origin != 0);
}

/// From now on, only follow values back to the beginning of this frame.
void CPU::DataFlow::ResetSources(u32 oldest_frame)
{
  s_first_combination = s_first_combinations[oldest_frame % NUM_FRAMES];
  if (s_num_combinations - s_first_combination > NUM_COMBINATIONS)
    s_first_combination = s_num_combinations - NUM_COMBINATIONS;
  s_sources.clear();
  s_address_lists.clear();
}

ALWAYS_INLINE const CPU::DataFlow::TransformedVertex* CPU::DataFlow::GetVertex(Origin origin)
{
  if ((origin & (COMBINATION | VERTEX)) != VERTEX ||
      ((s_num_known_vertices - 1 - origin) & VERTEX_MASK) >= NUM_VERTICES)
    return nullptr;
  const TransformedVertex& v = s_vertices[(origin & VERTEX_MASK) % NUM_VERTICES];
  return (v.frame != 0) ? &v : nullptr;
}

/// Adds the sources of some values. The function returns the number of the point for a vertex.
template<typename T>
FrameGen::Origins CPU::DataFlow::AddOrigins(FrameGen::List* list, std::span<const Origin> values, const T& get_point)
{
  std::array<u32, (MAX_SOURCES + MAX_VERTEX_SOURCES) * 3> sources;
  size_t count = 0;
  const auto add = [&sources, &count, &get_point](Origin origin) {
    if ((origin & VERTEX) == 0)
      sources[count++] = origin & ADDRESS_MASK;
    else if (const u32 point = GetVertex(origin) ? get_point(origin) : FrameGen::Point::NONE;
             point != FrameGen::Point::NONE)
      sources[count++] = point | FrameGen::List::POINT_ORIGIN;
  };
  for (const Origin value : values)
  {
    if ((value & COMBINATION) == 0)
    {
      if (value != 0)
        add(value);
      continue;
    }
    const Sources& s = GetSources(value);
    for (u32 i = 0; i < s.num_addresses; i++)
      add(s.addresses[i].origin);
    for (u32 i = 0; i < s.num_vertices; i++)
      add(s.vertices[i].origin);
  }
  return list->AddOrigins(std::span<const u32>(sources.data(), SortAndRemoveDuplicates(sources.data(), count)));
}

u32 CPU::DataFlow::PreparedPoints::GetPoint(Origin origin) const
{
  const u32 offset = (origin - first_vertex) & VERTEX_MASK;
  return (offset < indices.size()) ? indices[offset] : FrameGen::Point::NONE;
}

/// Games load the same matrix again and again, so this only returns a new one if anything is different.
u32 CPU::DataFlow::PreparedPoints::GetTransform(u32 transform)
{
  const Transform& t = s_transforms[transform % NUM_TRANSFORMS];
  u64 key = 0;
  for (const Origin origin : t.translation)
    key = FrameGen::HashCombine(key, origin);
  const GTE::TransformRegs& regs = s_transform_registers[t.registers % NUM_TRANSFORMS];
  for (size_t i = 0; i < sizeof(regs); i += sizeof(u32))
  {
    u32 value;
    std::memcpy(&value, reinterpret_cast<const u8*>(&regs) + i, sizeof(value));
    key = FrameGen::HashCombine(key, value);
  }
  const auto [it, is_new] = transform_indices.emplace(key, static_cast<u32>(transforms.size()));
  if (is_new)
  {
    transforms.push_back(UniqueTransform{transform, FrameGen::Point::NONE, {}});
    GetAddresses(t.translation, &transforms.back().translation);
  }
  return it->second;
}

void CPU::DataFlow::PreparedPoints::AddPoint(FrameGen::List* dst, u32 vertex, u32 transform_index)
{
  // It's not possible to add more while the points are created.
  const auto get_point = [this](Origin origin) { return GetPoint(origin); };

  const TransformedVertex& v = s_vertices[vertex % NUM_VERTICES];
  if (UniqueTransform& unique = transforms[transform_index]; unique.part != FrameGen::Point::NONE)
  {
    dst->SetCurrentPart(unique.part);
  }
  else
  {
    const Transform& transform = s_transforms[unique.transform % NUM_TRANSFORMS];
    const GTE::TransformRegs& regs = s_transform_registers[transform.registers % NUM_TRANSFORMS];
    FrameGen::Part part;
    for (u32 row = 0; row < 3; row++)
    {
      for (u32 col = 0; col < 3; col++)
        part.transform.rotation[row][col] = regs.RT[row][col];
      part.transform.translation[row] = regs.TR[row];
    }
    GTE::GetProjection(regs, &part.transform.projection.offset_x, &part.transform.projection.offset_y,
                       &part.transform.projection.scale_x, &part.transform.projection.scale_y);
    part.transform.has_fraction = g_settings.gpu_pgxp_preserve_proj_fp;
    part.is_projected = false;

    // An address only tells something about an object if it isn't used for most of the others as well.
    std::erase_if(unique.translation, [this](u32 address) { return (num_uses.Get(address) > max_uses); });
    part.translation_origins = dst->AddOrigins(unique.translation);
    part.rotation_origins = AddOrigins(dst, std::span<const Origin>(&transform.rotation, 1), get_point);
    unique.part = dst->AddPart(part);
  }

  FrameGen::Point& point = dst->AddPoint(v.is_projected);
  point.v = v.is_projected ? v.v : dst->GetParts()[point.part].transform.Project(v.model);
  point.model = v.model;
  point.code = v.code;
  point.structure = GetStructure(v.origin_xy) * 7u + GetStructure(v.origin_z);
  point.origins = AddOrigins(dst, std::array<Origin, 2>{v.origin_xy, v.origin_z}, get_point);
}

/// Creates the points for everything that was transformed during a frame, including what can't be seen. That way it's
/// clear what has happened to the others.
void CPU::DataFlow::PreparePoints(PreparedPoints* points, u32 frame_number)
{
  // Things can also be calculated during the frame before the one in which they are used.
  ResetSources(frame_number - 1);

  points->frame = frame_number;
  points->list.Clear();
  points->vertices.clear();
  points->transforms.clear();
  points->transform_indices.clear();

  u32 end = (frame_number == s_frame) ? s_num_known_vertices : s_first_vertices[(frame_number + 1) % NUM_FRAMES];
  points->first_vertex = s_first_vertices[frame_number % NUM_FRAMES];
  if (s_num_known_vertices - points->first_vertex > NUM_VERTICES)
    points->first_vertex = s_num_known_vertices - NUM_VERTICES;
  points->indices.assign(end - points->first_vertex, FrameGen::Point::NONE);
  for (u32 i = points->first_vertex; i != end; i++)
  {
    if (s_vertices[i % NUM_VERTICES].frame != 0)
    {
      points->indices[i - points->first_vertex] = static_cast<u32>(points->vertices.size());
      points->vertices.push_back(i);
    }
  }

  std::vector<u32> vertex_transforms(points->vertices.size());
  for (size_t i = 0; i < points->vertices.size(); i++)
  {
    const u32 transform = s_vertices[points->vertices[i] % NUM_VERTICES].transform;
    const bool is_same = (i != 0 && transform == s_vertices[points->vertices[i - 1] % NUM_VERTICES].transform);
    vertex_transforms[i] = is_same ? vertex_transforms[i - 1] : points->GetTransform(transform);
  }

  size_t num_addresses = 0;
  for (const UniqueTransform& transform : points->transforms)
    num_addresses += transform.translation.size();
  points->max_uses = std::max(static_cast<u32>(points->transforms.size()) / 2, 2u);
  points->num_uses.Reset(num_addresses);
  for (const UniqueTransform& transform : points->transforms)
  {
    for (const u32 address : transform.translation)
      points->num_uses.Add(address);
  }

  for (size_t i = 0; i < points->vertices.size(); i++)
    points->AddPoint(&points->list, points->vertices[i], vertex_transforms[i]);
  AddMissingOrigins(&points->list, points->vertices);
  points->list.FinishPoints();
}

void CPU::DataFlow::StartMatching(FrameGen::Matcher* matcher, const FrameGen::List* list)
{
  if (!s_worker)
    return;

  FinishMatching();
  s_matcher = matcher;
  s_matcher_list = list;
  s_matcher_state.store(MatcherState::Waiting, std::memory_order_seq_cst);
  if (s_worker->is_sleeping.load(std::memory_order_seq_cst))
    s_worker->semaphore.Post();
}

void CPU::DataFlow::FinishMatching()
{
  // It's not worth waiting for if it has not been started yet.
  if (MatcherState expected = MatcherState::Waiting;
      s_matcher_state.compare_exchange_strong(expected, MatcherState::Idle, std::memory_order_acquire))
  {
    return;
  }
  while (s_matcher_state.load(std::memory_order_acquire) == MatcherState::Running)
    WaitForOtherThread();
}

void CPU::DataFlow::AddToList(FrameGen::List* list)
{
  Synchronize();

  // The requests have to stay the same, because the game could go back and draw the rest of the list again.
  std::vector<FrameGen::Primitive>& prims = list->GetPrimitives();
  std::vector<std::array<Origin, FrameGen::Primitive::MAX_VERTICES>> origins(prims.size());
  std::array<u32, NUM_FRAMES> num_used = {};
  for (size_t i = 0; i < prims.size(); i++)
  {
    for (u32 j = 0; j < prims[i].num_vertices; j++)
    {
      const u32 request = prims[i].origin[j];
      origins[i][j] =
        (request != 0 && (s_num_requests - request) < NUM_REQUESTS) ? s_requested_origins[request % NUM_REQUESTS] : 0;
      if (const TransformedVertex* v = GetVertex(origins[i][j]); v && (s_frame - v->frame) < NUM_FRAMES)
        num_used[s_frame - v->frame]++;
    }
  }

  // Usually this has been transformed during the frame before the one in which it's drawn. Then the other thread has
  // done most of the work already.
  static PreparedPoints s_no_points = {};
  const u32 age = static_cast<u32>(std::max_element(num_used.begin(), num_used.end() - 1) - num_used.begin());
  const u32 frame_number = s_frame - age;
  const bool has_points = (num_used[age] > 0);
  PreparedPoints& points = has_points ? s_prepared_points[frame_number % s_prepared_points.size()] : s_no_points;
  if (has_points && (points.frame != frame_number || age == 0))
    PreparePoints(&points, frame_number);
  if (s_frame_to_prepare == frame_number)
    s_frame_to_prepare = 0;
  list->CopyPoints(points.list);
  ResetSources(frame_number - 1);

  // Primitives can also use others which are from a different time.
  const u32 num_points = static_cast<u32>(points.vertices.size());
  std::vector<Origin> others;
  const auto get_point = [&points, &others, num_points](Origin origin) -> u32 {
    if (const u32 point = points.GetPoint(origin); point != FrameGen::Point::NONE)
      return point;
    const auto it = std::find(others.begin(), others.end(), origin);
    const u32 index = num_points + static_cast<u32>(it - others.begin());
    if (it == others.end())
      others.push_back(origin);
    return index;
  };
  for (size_t i = 0; i < prims.size(); i++)
  {
    FrameGen::Primitive& prim = prims[i];
    for (u32 j = 0; j < prim.num_vertices; j++)
    {
      const Origin& origin = origins[i][j];
      const TransformedVertex* const v = GetVertex(origin);
      const bool is_vertex = (v && v->is_projected && v->sxy == prim.position[j]);
      prim.point[j] = is_vertex ? get_point(origin) : FrameGen::Point::NONE;
      prim.origins[j] =
        is_vertex ? FrameGen::Origins{} : AddOrigins(list, std::span<const Origin>(&origin, 1), get_point);
    }
  }

  // These don't belong to the prepared ones.
  const size_t num_transforms = points.transforms.size();
  for (const Origin origin : others)
  {
    const u32 vertex = s_num_known_vertices - 1 - ((s_num_known_vertices - 1 - origin) & VERTEX_MASK);
    points.AddPoint(list, vertex, points.GetTransform(s_vertices[vertex % NUM_VERTICES].transform));
  }
  if (points.transforms.size() != num_transforms)
  {
    points.transforms.resize(num_transforms);
    std::erase_if(points.transform_indices, [num_transforms](const auto& i) { return (i.second >= num_transforms); });
  }
}

/// Different points should not have the same origins. If they do, then what makes the difference is further away.
void CPU::DataFlow::AddMissingOrigins(FrameGen::List* list, std::span<const u32> vertices)
{
  static constexpr u32 MAX_GROUP_SIZE = 256;

  // Lists of points with the same origins.
  static constexpr u32 NONE = FrameGen::Point::NONE;
  struct Group
  {
    u64 key;
    u32 first, last, count;
    bool is_same; ///< All of them are at the same position.
  };
  std::vector<FrameGen::Point>& points = list->GetPoints();
  const size_t mask = std::bit_ceil(points.size() * 2 + 1) - 1;
  std::vector<u32> table(mask + 1, NONE), next(points.size(), NONE);
  std::vector<Group> groups;
  for (u32 i = 0; i < static_cast<u32>(points.size()); i++)
  {
    u64 key = points[i].part;
    for (const u32 origin : list->GetOrigins(points[i].origins))
      key = FrameGen::HashCombine(key, origin);
    size_t pos = static_cast<size_t>(key) & mask;
    while (table[pos] != NONE && groups[table[pos]].key != key)
      pos = (pos + 1) & mask;
    if (table[pos] == NONE)
    {
      table[pos] = static_cast<u32>(groups.size());
      groups.push_back(Group{key, i, i, 1, true});
      continue;
    }

    Group& group = groups[table[pos]];
    group.is_same &= (points[i].model == points[group.first].model);
    group.count++;
    next[std::exchange(group.last, i)] = i;
  }

  std::vector<std::vector<u32>> addresses;
  AddressCounter num_uses;
  for (const Group& group : groups)
  {
    // There's not much hope if hundreds of them are the same.
    if (group.is_same || group.count > MAX_GROUP_SIZE)
      continue;

    addresses.resize(std::max<size_t>(addresses.size(), group.count));
    size_t num_addresses = 0;
    for (u32 i = 0, point = group.first; i < group.count; i++, point = next[point])
    {
      const TransformedVertex& v = s_vertices[vertices[point] % NUM_VERTICES];
      GetAddresses(std::array<Origin, 2>{v.origin_xy, v.origin_z}, &addresses[i]);
      num_addresses += addresses[i].size();
    }
    num_uses.Reset(num_addresses);
    for (u32 i = 0; i < group.count; i++)
    {
      for (const u32 address : addresses[i])
        num_uses.Add(address);
    }
    for (u32 i = 0, point = group.first; i < group.count; i++, point = next[point])
    {
      std::erase_if(addresses[i], [&num_uses, &group](u32 address) { return (num_uses.Get(address) == group.count); });
      points[point].more_origins = list->AddOrigins(addresses[i]);
    }
  }
}
