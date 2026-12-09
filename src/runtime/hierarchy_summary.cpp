// ABOUTME: Implements local and MPI-collective valid-cell fingerprinting.
// ABOUTME: Produces order-independent 128-bit state digests across ranks.
#include "hierarchy_summary.hpp"

#include <AMReX_BoxIterator.H>
#include <AMReX_Gpu.H>
#include <AMReX_ParallelDescriptor.H>

#include <cstring>
#include <iomanip>
#include <mpi.h>
#include <sstream>

namespace pyquokka::runtime {
namespace {

std::uint64_t mix64(std::uint64_t value) noexcept {
  value += 0x9e3779b97f4a7c15ULL;
  value = (value ^ (value >> 30U)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27U)) * 0x94d049bb133111ebULL;
  return value ^ (value >> 31U);
}

std::string format_fingerprint(std::uint64_t sum, std::uint64_t xor_value) {
  std::ostringstream stream;
  stream << std::hex << std::setfill('0') << std::setw(16) << sum
         << std::setw(16) << xor_value;
  return stream.str();
}

LevelStateSummary global_summary(SynchronizedHierarchyView const &view,
                                 int level) {
  auto const local = local_summary(view.state(level), level);
  std::uint64_t sum = local.checksum_sum;
  std::uint64_t xor_value = local.checksum_xor;
  std::uint64_t cells = local.cells;
  if (amrex::ParallelDescriptor::NProcs() > 1) {
    MPI_Comm const communicator = amrex::ParallelDescriptor::Communicator();
    std::uint64_t reduced_sum = 0;
    std::uint64_t reduced_xor = 0;
    std::uint64_t reduced_cells = 0;
    MPI_Allreduce(&sum, &reduced_sum, 1, MPI_UINT64_T, MPI_SUM, communicator);
    MPI_Allreduce(&xor_value, &reduced_xor, 1, MPI_UINT64_T, MPI_BXOR,
                  communicator);
    MPI_Allreduce(&cells, &reduced_cells, 1, MPI_UINT64_T, MPI_SUM,
                  communicator);
    sum = reduced_sum;
    xor_value = reduced_xor;
    cells = reduced_cells;
  }
  return {cells, local.cells, format_fingerprint(sum, xor_value)};
}

} // namespace

LocalLevelSummary local_summary(amrex::MultiFab const &state, int level) {
  LocalLevelSummary result;
  amrex::Gpu::streamSynchronize();
  for (amrex::MFIter iterator(state); iterator.isValid(); ++iterator) {
    auto const valid_box = iterator.validbox();
    auto const values = state.const_array(iterator);
    for (amrex::BoxIterator cell(valid_box); cell.ok(); ++cell) {
      auto const &index = cell();
      for (int component = 0; component < state.nComp(); ++component) {
        std::uint64_t bits = 0;
        amrex::Real const value = values(index, component);
        static_assert(sizeof(bits) == sizeof(value));
        std::memcpy(&bits, &value, sizeof(bits));
        std::uint64_t location = 0;
        for (int axis = 0; axis < AMREX_SPACEDIM; ++axis) {
          location ^= mix64(static_cast<std::uint64_t>(index[axis]) +
                            static_cast<std::uint64_t>(axis));
        }
        auto const key = mix64(
            bits ^ location ^ mix64(static_cast<std::uint64_t>(component)) ^
            mix64(static_cast<std::uint64_t>(level)));
        result.checksum_sum += key;
        result.checksum_xor ^= mix64(key + 0x517cc1b727220a95ULL);
      }
      ++result.cells;
    }
  }
  return result;
}

HierarchyStateSummary
summarize_hierarchy(SynchronizedHierarchyView const &view) {
  HierarchyStateSummary result;
  result.levels.reserve(static_cast<std::size_t>(view.level_count()));
  for (int level = 0; level < view.level_count(); ++level) {
    result.levels.push_back(global_summary(view, level));
  }
  result.fine_coarse_bounds = view.fine_coarse_bounds();
  return result;
}

} // namespace pyquokka::runtime
