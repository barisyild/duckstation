// SPDX-License-Identifier: (GPL-3.0 OR CC-BY-NC-ND-4.0)

#pragma once

#include "cpu_types.h"
#include "gte_types.h"
#include "types.h"

#include <array>
#include <span>

namespace FrameGen {
class List;
class Matcher;
} // namespace FrameGen

/// Finds out what every number in the machine was calculated from.
///
/// Frame generation has to know what is the same thing in two successive frames. That can't be seen: two crates look
/// exactly the same, and an animated character looks different every time. But no matter how often a game copies and
/// transforms a position, in the end it has read it from somewhere, and that's a different address for every object.
/// So this follows all values on their way through the registers, the memory and the GTE.
///
/// It only watches, and does not have any influence on the emulated machine. The addresses of loads and stores come
/// from the hooks for PGXP, so that has to be enabled.
namespace CPU::DataFlow {

/// What a value was made from: a place in memory, a vertex which has been transformed, or a combination of those. Zero
/// if it's a constant.
using Origin = u32;

/// Number of registers which are tracked, including those of the GTE.
static constexpr u32 NUM_REGISTERS = 128;

/// A point in time which can be returned to.
struct Position
{
  u32 frame;
  u32 num_vertices;
  std::array<Origin, NUM_REGISTERS> registers;
};

extern bool g_enabled;
ALWAYS_INLINE bool IsEnabled()
{
  return g_enabled;
}

/// Starts or stops tracking, depending on the settings. Code which was compiled before that can't be used anymore.
void UpdateEnabled();

/// Forgets everything, the contents of the memory have nothing to do with what happened before.
void Reset();

void Shutdown();

/// Prepares a block of instructions, for calling BeginBlock() every time before it is executed.
u32 AddProgram(std::span<const Instruction> instructions, u32 pc);
void ClearPrograms();
void BeginBlock(u32 program);

/// Has to be called by interpreters after every instruction.
void ExecuteInstruction(Instruction instruction, u32 pc);

/// Called for every load and store, in the order in which they are executed.
void AddAddress(u32 address);

/// Returns true if this MVMVA instruction does something similar to the first half of RTPS. There are three matrices
/// and two vectors which can be used for that.
ALWAYS_INLINE bool IsVertexTransform(u32 instruction)
{
  const u32 matrix = (instruction >> 17) & 3, vertex = (instruction >> 15) & 3, translation = (instruction >> 13) & 3;
  return (matrix != 3 && vertex != 3 && translation < 2);
}

/// Called when the GTE has transformed and projected a vertex.
void AddVertex(const s16* model, float x, float y, float z);

/// Called when the GTE has only transformed a vertex.
void AddVertex(const GTE::TransformRegs& regs, const s16* model);

/// Asks for where the value at an address came from. It could have been written several frames ago. The answer is known
/// when AddToList() is called, until then this returns a number for it.
u32 RequestOrigin(u32 address);

/// The game starts to work on the next frame. If lists are recorded, this also starts to prepare what was transformed
/// during the last one, so that AddToList() doesn't take long.
void NextFrame(bool is_recording);

/// Adds everything that was transformed for the primitives of a list, and where that came from. This has to be done
/// before too much time has passed, there is not enough space to remember it forever.
void AddToList(FrameGen::List* list);

/// Matches the points of a list with those which have been transformed during the last frame, because the next list is
/// usually made from these. Nobody else may use the matcher or change the list until FinishMatching() has been called.
void StartMatching(FrameGen::Matcher* matcher, const FrameGen::List* list);
void FinishMatching();

Position GetPosition();
void GoBackTo(const Position& position);

} // namespace CPU::DataFlow
