// ABOUTME: Declares source-plugin v1 operator and diagnostic invocation views.
// ABOUTME: Passes AMReX resolved views and std::span buffers directly in C++.
#pragma once

#include <AMReX_Geometry.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParReduce.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_iMultiFab.H>

#include <pyquokka/resolved_view.hpp>
#include <pyquokka/source/v1/contracts.hpp>
#include <pyquokka/source/v1/geometry.hpp>

#include <cstddef>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace pyquokka::plugin {

struct TaskContext {
  std::string_view task_id;
  int level = 0;
  amrex::Real time = 0.0;
  amrex::Real dt = 0.0;
  pyquokka::PerAxis<amrex::Real> dx{};
  pyquokka::PerAxis<amrex::Real> lower_bound{};
  pyquokka::PerAxis<amrex::Real> upper_bound{};
  pyquokka::PerAxis<int> periodic{};
  HierarchyEpoch hierarchy_epoch{};
  StageTimeId stage_time{};
};

struct NamedCellReadView {
  std::string_view semantic_type_id;
  pyquokka::RealCellReadView view;
};

struct NamedFaceFluxView {
  std::string_view semantic_type_id;
  pyquokka::RealFaceFluxView view;
};

struct NamedCellSourceView {
  std::string_view semantic_type_id;
  pyquokka::RealCellWriteView view;
};

namespace detail {
struct InvocationAccess;
} // namespace detail

class OperatorInvocation {
public:
  OperatorInvocation(std::span<NamedCellReadView const> reads,
                     std::span<NamedFaceFluxView const> fluxes,
                     std::span<NamedCellSourceView const> sources,
                     TaskContext context, RuntimeParameterSpan parameters)
      : reads_(reads), fluxes_(fluxes), sources_(sources), context_(context),
        parameters_(parameters) {}

  [[nodiscard]] TaskContext const &context() const noexcept { return context_; }
  [[nodiscard]] ParameterLookup const &parameters() const noexcept {
    return parameters_;
  }

  template <class Handle> [[nodiscard]] auto get(Handle const &handle) const {
    return parameters_.get(handle);
  }

private:
  friend struct detail::InvocationAccess;

  [[nodiscard]] pyquokka::RealCellReadView const &
  read(SemanticType const &v) const {
    return read(v.resource());
  }
  [[nodiscard]] pyquokka::RealCellReadView const &read(Field const &v) const {
    return read(v.resource());
  }
  [[nodiscard]] pyquokka::RealCellReadView const &
  read(Resource const &v) const {
    auto const &named = unique(reads_, v.semantic_type_id());
    if (!named.view.ok()) {
      amrex::Abort("invalid read");
    }
    return named.view;
  }

  [[nodiscard]] pyquokka::RealFaceFluxView const &flux(SemanticType const &v,
                                                       int d) const {
    return flux(v.flux(), d);
  }
  [[nodiscard]] pyquokka::RealFaceFluxView const &flux(Field const &v,
                                                       int d) const {
    return flux(v.flux(), d);
  }
  [[nodiscard]] pyquokka::RealFaceFluxView const &flux(Resource const &v,
                                                       int d) const {
    if (d < 0 || d >= AMREX_SPACEDIM) {
      amrex::Abort("invalid direction");
    }
    NamedFaceFluxView const *found = nullptr;
    auto const id = v.semantic_type_id();
    for (auto const &entry : fluxes_) {
      if (entry.semantic_type_id == id && entry.view.direction() == d) {
        if (found != nullptr) {
          amrex::Abort("duplicate flux");
        }
        found = &entry;
      }
    }
    if (found == nullptr || !found->view.ok()) {
      amrex::Abort("missing flux");
    }
    return found->view;
  }

  [[nodiscard]] pyquokka::RealCellWriteView const &
  source(SemanticType const &v) const {
    return source(v.local_source());
  }
  [[nodiscard]] pyquokka::RealCellWriteView const &
  source(Field const &v) const {
    return source(v.local_source());
  }
  [[nodiscard]] pyquokka::RealCellWriteView const &
  source(Resource const &v) const {
    auto const &named = unique(sources_, v.semantic_type_id());
    if (!named.view.ok()) {
      amrex::Abort("invalid local source");
    }
    return named.view;
  }

  template <class Entry>
  static Entry const &unique(std::span<Entry const> entries,
                             std::string_view id) {
    Entry const *found = nullptr;
    for (auto const &entry : entries) {
      if (entry.semantic_type_id == id) {
        if (found != nullptr) {
          amrex::Abort("duplicate view");
        }
        found = &entry;
      }
    }
    if (found == nullptr) {
      amrex::Abort("missing view");
    }
    return *found;
  }

  std::span<NamedCellReadView const> reads_;
  std::span<NamedFaceFluxView const> fluxes_;
  std::span<NamedCellSourceView const> sources_;
  TaskContext context_;
  ParameterLookup parameters_;
};

namespace detail {

// Internal binding bridge used only by TypedTaskBuilder and low-level runtime
// audit tests. Source-plugin callbacks cannot perform untyped view lookups.
struct InvocationAccess {
  template <typename QuantityT, pyquokka::Stencil S = pyquokka::Stencil{}>
  [[nodiscard]] static pyquokka::CellReadView<QuantityT, S>
  read_as(OperatorInvocation const &invocation, Field const &field) {
    return pyquokka::detail::ViewAccess::cell_read<QuantityT, S>(
        invocation.read(field));
  }

  template <typename QuantityT, pyquokka::Axis A>
  [[nodiscard]] static pyquokka::FaceFluxView<pyquokka::FluxOf<QuantityT>, A>
  flux_as(OperatorInvocation const &invocation, Field const &field) {
    return pyquokka::detail::ViewAccess::face_flux<
        pyquokka::FluxOf<QuantityT>, A>(
        invocation.flux(field, static_cast<int>(A)));
  }

  template <typename QuantityT>
  [[nodiscard]] static pyquokka::DirectionalFluxView<QuantityT>
  directional_flux_as(OperatorInvocation const &invocation,
                      Field const &field) {
#if AMREX_SPACEDIM == 1
    return pyquokka::detail::ViewAccess::directional_flux<QuantityT>(
        flux_as<QuantityT, pyquokka::Axis::x>(invocation, field));
#elif AMREX_SPACEDIM == 2
    return pyquokka::detail::ViewAccess::directional_flux<QuantityT>(
        flux_as<QuantityT, pyquokka::Axis::x>(invocation, field),
        flux_as<QuantityT, pyquokka::Axis::y>(invocation, field));
#elif AMREX_SPACEDIM == 3
    return pyquokka::detail::ViewAccess::directional_flux<QuantityT>(
        flux_as<QuantityT, pyquokka::Axis::x>(invocation, field),
        flux_as<QuantityT, pyquokka::Axis::y>(invocation, field),
        flux_as<QuantityT, pyquokka::Axis::z>(invocation, field));
#endif
  }

  template <typename QuantityT, typename Tag, pyquokka::Stencil S>
  [[nodiscard]] static pyquokka::FamilyReadView<QuantityT, Tag, S>
  read_family_as(OperatorInvocation const &invocation, Field const &field) {
    return pyquokka::detail::FamilyAccess::make<
        pyquokka::FamilyReadView<QuantityT, Tag, S>>(invocation.read(field));
  }

  template <typename QuantityT, typename Tag>
  [[nodiscard]] static pyquokka::FamilyDirectionalFluxView<QuantityT, Tag>
  directional_flux_family_as(OperatorInvocation const &invocation,
                             Field const &field) {
    amrex::Array<pyquokka::RealFaceFluxView, AMREX_SPACEDIM> const views{
        AMREX_D_DECL(invocation.flux(field, 0), invocation.flux(field, 1),
                     invocation.flux(field, 2))};
    return pyquokka::detail::FamilyAccess::make<
        pyquokka::FamilyDirectionalFluxView<QuantityT, Tag>>(views);
  }

  template <typename QuantityT>
  [[nodiscard]] static pyquokka::CellRateView<pyquokka::RateOf<QuantityT>>
  source_as(OperatorInvocation const &invocation, Field const &field) {
    return pyquokka::detail::ViewAccess::cell_rate<pyquokka::RateOf<QuantityT>>(
        invocation.source(field));
  }

  [[nodiscard]] static std::span<NamedCellReadView const>
  raw_reads(OperatorInvocation const &invocation) noexcept {
    return invocation.reads_;
  }
  [[nodiscard]] static std::span<NamedFaceFluxView const>
  raw_fluxes(OperatorInvocation const &invocation) noexcept {
    return invocation.fluxes_;
  }
  [[nodiscard]] static std::span<NamedCellSourceView const>
  raw_sources(OperatorInvocation const &invocation) noexcept {
    return invocation.sources_;
  }
};

} // namespace detail

struct NamedMultiFabRead {
  std::string_view semantic_type_id;
  amrex::MultiFab const *values = nullptr;
  int component_offset = 0;
  int components = 0;
};

struct DiagnosticLevelData {
  int level = 0;
  std::span<NamedMultiFabRead const> reads{};
  amrex::iMultiFab const *included = nullptr;
  amrex::Geometry const *geometry = nullptr;
  amrex::Real cell_volume = 0.0;
};

// Amount of each component of a read Field that has left through each side of
// the domain since the start of the run, already summed over ranks.
struct NamedBoundaryOutflow {
  std::string_view semantic_type_id;
  // Side (lower, upper) varies fastest, then axis, then component.
  std::span<amrex::Real const> values{};
};

struct DiagnosticHierarchy {
  std::span<DiagnosticLevelData const> levels{};
  int refinement_ratio = 1;
  std::span<NamedBoundaryOutflow const> outflow{};
};

class DiagnosticInvocation;
class DiagnosticLevel;
class DiagnosticScalarView;

namespace detail {
struct DiagnosticAccess;

// Reduction identities matching AMReX's ReduceOpSum / ReduceOpMin /
// ReduceOpMax accumulator initialization. For floating-point T, max() and
// lowest() match AMReX's ParReduce initialization (so covered cells mask +/-inf
// the same way AMReX's ReduceOpMin / ReduceOpMax do).
template <typename ReduceOp, typename T>
[[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE constexpr T
reduce_identity() noexcept {
  if constexpr (std::is_same_v<ReduceOp, amrex::ReduceOpSum>) {
    return T{0};
  } else if constexpr (std::is_same_v<ReduceOp, amrex::ReduceOpMin>) {
    return std::numeric_limits<T>::max();
  } else if constexpr (std::is_same_v<ReduceOp, amrex::ReduceOpMax>) {
    return std::numeric_limits<T>::lowest();
  } else {
    static_assert(std::is_same_v<ReduceOp, amrex::ReduceOpSum>,
                  "reduce_uncovered supports amrex::ReduceOpSum, "
                  "amrex::ReduceOpMin, and amrex::ReduceOpMax");
    return T{};
  }
}
} // namespace detail

// An uncovered valid cell visited by `DiagnosticLevel::reduce_uncovered`.
// Carries no public constructor, no arithmetic, and no raw coordinate getters.
class DiagnosticCell {
private:
  friend class DiagnosticScalarView;
  friend struct detail::DiagnosticAccess;

  AMREX_GPU_HOST_DEVICE constexpr DiagnosticCell(int box, int i, int j,
                                                 int k) noexcept
      : box_(box), i_(i), j_(j), k_(k) {}

  int box_;
  int i_;
  int j_;
  int k_;
};

// Read-only view over a single-component field on one AMR level, indexed only
// by a DiagnosticCell produced by `DiagnosticLevel::reduce_uncovered`.
//
// Limitations: a DiagnosticScalarView borrows the MultiFab of the
// DiagnosticLevel it came from and must only be indexed by a DiagnosticCell
// produced by that same level's `reduce_uncovered` (not by a cell token from a
// different AMR level).
class DiagnosticScalarView {
public:
  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
  at(DiagnosticCell cell) const noexcept {
    return arrays_[cell.box_](cell.i_, cell.j_, cell.k_, component_offset_);
  }

private:
  friend struct detail::DiagnosticAccess;

  DiagnosticScalarView(amrex::MultiArray4<amrex::Real const> arrays,
                       int component_offset) noexcept
      : arrays_(arrays), component_offset_(component_offset) {}

  amrex::MultiArray4<amrex::Real const> arrays_;
  int component_offset_ = 0;
};

namespace detail {
struct DiagnosticAccess {
  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static constexpr
      DiagnosticCell
      cell(int box, int i, int j, int k) noexcept {
    return DiagnosticCell(box, i, j, k);
  }

  [[nodiscard]] static DiagnosticScalarView
  scalar_view(amrex::MultiArray4<amrex::Real const> arrays,
              int component_offset) noexcept {
    return DiagnosticScalarView(arrays, component_offset);
  }

  [[nodiscard]] static amrex::iMultiFab const &
  included(DiagnosticLevel const &level);

  [[nodiscard]] static DiagnosticScalarView
  scalar_read(DiagnosticLevel const &level, std::string_view semantic_type_id);
};
} // namespace detail

class DiagnosticLevel {
public:
  [[nodiscard]] int level() const noexcept { return level_->level; }

  [[nodiscard]] DiagnosticScalarView
  read_scalar(SemanticTypeParameter const &p) const {
    return read_scalar_by_id(parameters_.get(p));
  }

  [[nodiscard]] DiagnosticScalarView read_scalar(Field const &field) const {
    return read_scalar_by_id(field.id());
  }

  // Reduces `fn(DiagnosticCell)` over every uncovered valid cell on this level.
  // Covered coarse cells contribute the reduction identity and are skipped.
  template <typename ReduceOp, typename Fn>
  [[nodiscard]] auto reduce_uncovered(Fn fn) const {
    using ResultT = std::invoke_result_t<Fn, DiagnosticCell>;
    auto const included = level_->included->const_arrays();
    return amrex::ParReduce(
        amrex::TypeList<ReduceOp>{}, amrex::TypeList<ResultT>{},
        *level_->included, amrex::IntVect(0),
        [=] AMREX_GPU_DEVICE(int box, int i, int j,
                             int k) noexcept -> amrex::GpuTuple<ResultT> {
          if (included[box](i, j, k) == 0) {
            return {detail::reduce_identity<ReduceOp, ResultT>()};
          }
          return {fn(detail::DiagnosticAccess::cell(box, i, j, k))};
        });
  }

  [[nodiscard]] pyquokka::LevelGeometry level_geometry() const noexcept {
    return pyquokka::LevelGeometry(*level_->geometry);
  }
  [[nodiscard]] amrex::Real cell_volume() const noexcept {
    return level_->cell_volume;
  }

private:
  friend class DiagnosticInvocation;
  friend struct detail::DiagnosticAccess;

  DiagnosticLevel(DiagnosticLevelData const &level,
                  RuntimeParameterSpan parameters)
      : level_(&level), parameters_(parameters) {
    if (level.included == nullptr || level.geometry == nullptr ||
        level.cell_volume <= 0.0) {
      amrex::Abort("invalid diagnostic level");
    }
  }

  [[nodiscard]] DiagnosticScalarView
  read_scalar_by_id(std::string_view id) const {
    NamedMultiFabRead const *found = nullptr;
    for (auto const &entry : level_->reads) {
      if (entry.semantic_type_id == id) {
        if (found != nullptr) {
          amrex::Abort("duplicate diagnostic read");
        }
        found = &entry;
      }
    }
    if (found == nullptr) {
      amrex::Abort("missing diagnostic read");
    }
    if (found->values == nullptr || found->component_offset < 0 ||
        found->components != 1 ||
        found->component_offset + found->components > found->values->nComp() ||
        found->values->boxArray() != level_->included->boxArray() ||
        found->values->DistributionMap() !=
            level_->included->DistributionMap()) {
      amrex::Abort("invalid diagnostic scalar read");
    }
    return detail::DiagnosticAccess::scalar_view(found->values->const_arrays(),
                                                 found->component_offset);
  }

  DiagnosticLevelData const *level_;
  ParameterLookup parameters_;
};

namespace detail {
inline amrex::iMultiFab const &
DiagnosticAccess::included(DiagnosticLevel const &level) {
  return *level.level_->included;
}

inline DiagnosticScalarView
DiagnosticAccess::scalar_read(DiagnosticLevel const &level,
                              std::string_view semantic_type_id) {
  return level.read_scalar_by_id(semantic_type_id);
}
} // namespace detail

// Typed hierarchy-global diagnostic values. Diagnostics cannot return raw
// rank-local scalars; values must originate from a runtime-owned MPI reduction
// or IO-processor consensus broadcast.
struct Sum {};
struct Min {};
struct Max {};

class GlobalDiagnosticValue;

template <typename T, typename Op> class HierarchyReduction {
public:
  using value_type = T;
  using reduction_op = Op;

  HierarchyReduction() = delete;

  [[nodiscard]] constexpr T value() const noexcept { return value_; }

private:
  friend class DiagnosticInvocation;
  friend class GlobalDiagnosticValue;

  constexpr explicit HierarchyReduction(T value) noexcept : value_(value) {}

  T value_;
};

template <typename T> class IoProcessorResult {
public:
  using value_type = T;

  IoProcessorResult() = delete;

  [[nodiscard]] constexpr T value() const noexcept { return value_; }

private:
  friend class DiagnosticInvocation;
  friend class GlobalDiagnosticValue;

  constexpr explicit IoProcessorResult(T value) noexcept : value_(value) {}

  T value_;
};

class GlobalDiagnosticValue {
public:
  GlobalDiagnosticValue() = delete;

  template <typename Op>
  constexpr GlobalDiagnosticValue(
      HierarchyReduction<amrex::Real, Op> reduced) noexcept
      : value_(reduced.value()) {}

  constexpr GlobalDiagnosticValue(
      IoProcessorResult<amrex::Real> result) noexcept
      : value_(result.value()) {}

  [[nodiscard]] constexpr amrex::Real value() const noexcept { return value_; }

private:
  friend class DiagnosticInvocation;

  constexpr explicit GlobalDiagnosticValue(amrex::Real value) noexcept
      : value_(value) {}

  amrex::Real value_;
};

class DiagnosticResults {
public:
  using Entry = std::pair<std::string, GlobalDiagnosticValue>;
  DiagnosticResults(std::initializer_list<Entry> entries) : entries_(entries) {}
  explicit DiagnosticResults(std::vector<Entry> entries)
      : entries_(std::move(entries)) {}
  [[nodiscard]] std::vector<Entry> const &entries() const noexcept {
    return entries_;
  }

private:
  std::vector<Entry> entries_;
};

class DiagnosticInvocation {
public:
  DiagnosticInvocation(DiagnosticHierarchy const &hierarchy,
                       RuntimeParameterSpan parameters,
                       std::span<std::byte> state)
      : hierarchy_(&hierarchy), parameters_(parameters), state_(state) {
    if (hierarchy.levels.empty() || hierarchy.refinement_ratio <= 0) {
      amrex::Abort("invalid diagnostic hierarchy");
    }
  }
  template <typename Fn> void for_each_level(Fn &&fn) const {
    for (auto const &level_data : hierarchy_->levels) {
      fn(DiagnosticLevel(level_data, parameters_.view()));
    }
  }
  [[nodiscard]] int refinement_ratio() const noexcept {
    return hierarchy_->refinement_ratio;
  }
  [[nodiscard]] HierarchyReduction<amrex::Real, Sum>
  reduce_sum(amrex::Real local_value) const {
    amrex::ParallelDescriptor::ReduceRealSum(local_value);
    return HierarchyReduction<amrex::Real, Sum>(local_value);
  }
  [[nodiscard]] HierarchyReduction<amrex::Real, Min>
  reduce_min(amrex::Real local_value) const {
    amrex::ParallelDescriptor::ReduceRealMin(local_value);
    return HierarchyReduction<amrex::Real, Min>(local_value);
  }
  [[nodiscard]] HierarchyReduction<amrex::Real, Max>
  reduce_max(amrex::Real local_value) const {
    amrex::ParallelDescriptor::ReduceRealMax(local_value);
    return HierarchyReduction<amrex::Real, Max>(local_value);
  }
  // Net amount of one scalar Field that has left the domain since the start of
  // the run, over all sides. Its volume integral plus this is constant unless a
  // Local Source changes it. Zero on a periodic domain.
  [[nodiscard]] HierarchyReduction<amrex::Real, Sum>
  boundary_outflow(SemanticTypeParameter const &field) const {
    return boundary_outflow_by_id(parameters_.get(field));
  }
  [[nodiscard]] HierarchyReduction<amrex::Real, Sum>
  boundary_outflow(Field const &field) const {
    return boundary_outflow_by_id(field.id());
  }

private:
  [[nodiscard]] HierarchyReduction<amrex::Real, Sum>
  boundary_outflow_by_id(std::string_view id) const {
    constexpr std::size_t sides = 2 * AMREX_SPACEDIM;
    NamedBoundaryOutflow const *found = nullptr;
    for (auto const &entry : hierarchy_->outflow) {
      if (entry.semantic_type_id == id) {
        if (found != nullptr) {
          amrex::Abort("duplicate diagnostic outflow");
        }
        found = &entry;
      }
    }
    if (found == nullptr) {
      amrex::Abort("missing diagnostic outflow");
    }
    if (found->values.size() != sides) {
      amrex::Abort("diagnostic boundary_outflow requires a scalar field");
    }
    amrex::Real total = 0.0;
    for (amrex::Real const value : found->values) {
      total += value;
    }
    return HierarchyReduction<amrex::Real, Sum>(total);
  }

public:
  [[nodiscard]] IoProcessorResult<amrex::Real>
  broadcast_from_io(amrex::Real value) const {
    amrex::ParallelDescriptor::Bcast(
        &value, 1, amrex::ParallelDescriptor::IOProcessorNumber());
    return IoProcessorResult<amrex::Real>(value);
  }
  template <typename Op>
  [[nodiscard]] GlobalDiagnosticValue
  derived_from(HierarchyReduction<amrex::Real, Op> const &,
               amrex::Real derived_value) const noexcept {
    return GlobalDiagnosticValue(derived_value);
  }
  template <class State> [[nodiscard]] State load_state() const {
    static_assert(std::is_trivially_copyable_v<State>);
    if (state_.size() != sizeof(State)) {
      amrex::Abort("diagnostic state type mismatch");
    }
    State value;
    std::memcpy(&value, state_.data(), sizeof(State));
    return value;
  }
  template <class State> void store_state(State const &value) const {
    static_assert(std::is_trivially_copyable_v<State>);
    if (state_.size() != sizeof(State)) {
      amrex::Abort("diagnostic state type mismatch");
    }
    std::memcpy(state_.data(), &value, sizeof(State));
  }
  template <class Handle> [[nodiscard]] auto get(Handle const &handle) const {
    return parameters_.get(handle);
  }

private:
  DiagnosticHierarchy const *hierarchy_;
  ParameterLookup parameters_;
  std::span<std::byte> state_;
};

class DiagnosticDefinition {
public:
  explicit DiagnosticDefinition(std::initializer_list<std::string> names)
      : result_names_(names) {}
  explicit DiagnosticDefinition(std::vector<std::string> names)
      : result_names_(std::move(names)) {}

  template <class State> DiagnosticDefinition &state(State initial = {}) {
    static_assert(std::is_trivially_copyable_v<State>);
    state_size_ = sizeof(State);
    initialize_state_ = [initial](RuntimeParameterSpan,
                                  std::span<std::byte> bytes) {
      if (bytes.size() != sizeof(State)) {
        amrex::Abort("diagnostic state size mismatch");
      }
      std::memcpy(bytes.data(), &initial, sizeof(State));
    };
    return *this;
  }

private:
  friend class Component;
  std::vector<std::string> result_names_;
  std::size_t state_size_ = 0;
  std::function<void(RuntimeParameterSpan, std::span<std::byte>)>
      initialize_state_;
};

} // namespace pyquokka::plugin
