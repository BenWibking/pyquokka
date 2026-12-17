// ABOUTME: Declares source-plugin v1 operator and diagnostic invocation views.
// ABOUTME: Passes AMReX resolved views and std::span buffers directly in C++.
#pragma once

#include <AMReX_Geometry.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_MultiFab.H>
#include <AMReX_iMultiFab.H>

#include <pyquokka/resolved_view.hpp>
#include <pyquokka/source/v1/contracts.hpp>

#include <cstddef>
#include <cstring>
#include <functional>
#include <initializer_list>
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
  amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> dx{};
  amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> lower_bound{};
  amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> upper_bound{};
  amrex::GpuArray<int, AMREX_SPACEDIM> periodic{};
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

class OperatorInvocation {
public:
  OperatorInvocation(std::span<NamedCellReadView const> reads,
                     std::span<NamedFaceFluxView const> fluxes,
                     std::span<NamedCellSourceView const> sources,
                     TaskContext context, RuntimeParameterSpan parameters)
      : reads_(reads), fluxes_(fluxes), sources_(sources), context_(context),
        parameters_(parameters) {}

  [[nodiscard]] TaskContext const &context() const noexcept { return context_; }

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

  template <typename QuantityT>
  [[nodiscard]] pyquokka::CellReadView<QuantityT>
  read_as(Field const &v) const {
    return pyquokka::CellReadView<QuantityT>(read(v));
  }

  template <typename QuantityT, pyquokka::Axis A>
  [[nodiscard]] pyquokka::FaceFluxView<pyquokka::FluxOf<QuantityT>, A>
  flux_as(Field const &v) const {
    return pyquokka::FaceFluxView<pyquokka::FluxOf<QuantityT>, A>(
        flux(v, static_cast<int>(A)));
  }

  template <typename QuantityT>
  [[nodiscard]] pyquokka::CellRateView<pyquokka::RateOf<QuantityT>>
  source_as(Field const &v) const {
    return pyquokka::CellRateView<pyquokka::RateOf<QuantityT>>(source(v));
  }

  template <class Handle> [[nodiscard]] auto get(Handle const &handle) const {
    return parameters_.get(handle);
  }

  [[nodiscard]] std::span<NamedCellReadView const> reads() const noexcept {
    return reads_;
  }
  [[nodiscard]] std::span<NamedFaceFluxView const> fluxes() const noexcept {
    return fluxes_;
  }
  [[nodiscard]] std::span<NamedCellSourceView const> sources() const noexcept {
    return sources_;
  }

private:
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

struct DiagnosticHierarchy {
  std::span<DiagnosticLevelData const> levels{};
  int refinement_ratio = 1;
};

class MultiFabRead {
public:
  explicit MultiFabRead(NamedMultiFabRead const &read) : read_(&read) {
    if (read.values == nullptr || read.component_offset < 0 ||
        read.components <= 0 ||
        read.component_offset + read.components > read.values->nComp()) {
      amrex::Abort("invalid diagnostic MultiFab read");
    }
  }
  [[nodiscard]] amrex::MultiFab const &multifab() const {
    return *read_->values;
  }
  [[nodiscard]] int component_offset() const noexcept {
    return read_->component_offset;
  }
  [[nodiscard]] int components() const noexcept { return read_->components; }

private:
  NamedMultiFabRead const *read_;
};

class DiagnosticLevel {
public:
  DiagnosticLevel(DiagnosticLevelData const &level,
                  RuntimeParameterSpan parameters)
      : level_(&level), parameters_(parameters) {
    if (level.included == nullptr || level.geometry == nullptr ||
        level.cell_volume <= 0.0) {
      amrex::Abort("invalid diagnostic level");
    }
  }
  [[nodiscard]] int level() const noexcept { return level_->level; }
  [[nodiscard]] MultiFabRead read(SemanticTypeParameter const &p) const {
    auto const id = parameters_.get(p);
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
    return MultiFabRead(*found);
  }
  [[nodiscard]] std::span<NamedMultiFabRead const> reads() const noexcept {
    return level_->reads;
  }
  [[nodiscard]] amrex::iMultiFab const &included() const {
    return *level_->included;
  }
  [[nodiscard]] amrex::Geometry const &geometry() const {
    return *level_->geometry;
  }
  [[nodiscard]] amrex::Real cell_volume() const noexcept {
    return level_->cell_volume;
  }

private:
  DiagnosticLevelData const *level_;
  ParameterLookup parameters_;
};

class DiagnosticResults {
public:
  using Entry = std::pair<std::string, amrex::Real>;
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
  [[nodiscard]] std::size_t level_count() const noexcept {
    return hierarchy_->levels.size();
  }
  [[nodiscard]] DiagnosticLevel level(std::size_t index) const {
    if (index >= level_count()) {
      amrex::Abort("diagnostic level index");
    }
    return DiagnosticLevel(hierarchy_->levels[index], parameters_.view());
  }
  [[nodiscard]] int refinement_ratio() const noexcept {
    return hierarchy_->refinement_ratio;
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
