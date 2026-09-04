#pragma once

#include <pyquokka/generated/build_identity.hpp>
#include <pyquokka/source/v1/types.hpp>

static_assert(PYQUOKKA_SOURCE_INTERFACE_VERSION == 1,
              "this plugin source requires PyQuokka source interface v1");

#include <AMReX.H>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace pyquokka::plugin {
class Plugin;
class Field;
} // namespace pyquokka::plugin

namespace pyquokka::runtime {
void register_compiled_plugin(plugin::Plugin const &plugin) noexcept;
}

namespace pyquokka::plugin {

using CellReads = pyquokka_cell_read_span_v1;
using FaceFluxes = pyquokka_face_flux_span_v1;
using CellSources = pyquokka_cell_source_span_v1;
using TaskContext = pyquokka_task_context_v1;
using Parameters = pyquokka_runtime_parameters_v1;
using ParameterValue = pyquokka_runtime_parameter_value_v1;
using GraphBuilder = pyquokka_graph_builder_v1;
using GraphNode = pyquokka_graph_node_v1;

enum class Centering { cell, face };
enum class Persistence { checkpointed, transient };
enum class Scope { level, hierarchy };

class Resource {
public:
  explicit Resource(std::string wire_name) : wire_name_(std::move(wire_name)) {}
  [[nodiscard]] std::string const &wire_name() const { return wire_name_; }
  [[nodiscard]] std::string semantic_type_id() const {
    for (auto prefix : {std::string_view("next:"), std::string_view("flux:"),
                        std::string_view("source:")})
      if (wire_name_.starts_with(prefix))
        return wire_name_.substr(prefix.size());
    return wire_name_;
  }

private:
  std::string wire_name_;
};

class SemanticType {
public:
  explicit SemanticType(std::string id) : id_(std::move(id)) {}
  [[nodiscard]] std::string const &id() const { return id_; }
  [[nodiscard]] Resource resource() const { return Resource(id_); }
  [[nodiscard]] Resource next() const { return Resource("next:" + id_); }
  [[nodiscard]] Resource flux() const { return Resource("flux:" + id_); }
  [[nodiscard]] Resource local_source() const {
    return Resource("source:" + id_);
  }
  operator Resource() const { return resource(); }
  SemanticType &scalar_type(std::string value) {
    scalar_type_ = std::move(value);
    return *this;
  }
  SemanticType &shape(std::initializer_list<int> value) {
    shape_ = value;
    return *this;
  }
  SemanticType &dimensions(std::string value) {
    dimensions_ = std::move(value);
    return *this;
  }
  SemanticType &centering(Centering value, std::string sampling) {
    centering_ = value;
    sampling_ = std::move(sampling);
    return *this;
  }
  SemanticType &persistence(Persistence value) {
    persistence_ = value;
    return *this;
  }
  SemanticType &conservation_role(std::string value) {
    conservation_role_ = std::move(value);
    return *this;
  }

private:
  friend class Component;
  std::string id_, scalar_type_ = "float64", dimensions_, sampling_,
                   conservation_role_ = "none";
  std::vector<int> shape_;
  Centering centering_ = Centering::cell;
  Persistence persistence_ = Persistence::transient;
};

class Capability {
public:
  static Capability field(Resource const &v) {
    return Capability("field:" + v.wire_name());
  }
  static Capability field(Field const &v);
  static Capability service(SemanticType const &v) {
    return Capability("service:" + v.id());
  }
  static Capability service(std::string v) {
    return Capability("service:" + std::move(v));
  }
  static Capability dt_constraint(Field const &v);
  static Capability flux(Resource const &v) {
    return Capability("flux:" + v.semantic_type_id());
  }
  static Capability flux(Field const &v);
  static Capability physical_source(Resource const &v) {
    return Capability("effect:physical_source:" + v.semantic_type_id());
  }
  static Capability physical_source(Field const &v);
  static Capability diagnostic(SemanticType const &v) {
    return Capability("diagnostic:" + v.id());
  }
  [[nodiscard]] std::string const &wire_name() const { return wire_name_; }

private:
  explicit Capability(std::string v) : wire_name_(std::move(v)) {}
  std::string wire_name_;
};

class Field {
public:
  explicit Field(std::string id) : semantic_type_(std::move(id)) {
    semantic_type_.persistence(Persistence::checkpointed);
  }
  [[nodiscard]] std::string const &id() const { return semantic_type_.id(); }
  [[nodiscard]] Resource resource() const { return semantic_type_.resource(); }
  [[nodiscard]] Resource next() const { return semantic_type_.next(); }
  [[nodiscard]] Resource flux() const { return semantic_type_.flux(); }
  [[nodiscard]] Resource local_source() const {
    return semantic_type_.local_source();
  }
  operator Resource() const { return resource(); }
  Field &scalar_type(std::string value) {
    semantic_type_.scalar_type(std::move(value));
    return *this;
  }
  Field &shape(std::initializer_list<int> value) {
    int components = 1;
    for (int extent : value) {
      if (extent <= 0 ||
          components > std::numeric_limits<int>::max() / extent) {
        throw std::invalid_argument("invalid field shape");
      }
      components *= extent;
    }
    semantic_type_.shape(value);
    components_ = components;
    return *this;
  }
  Field &dimensions(std::string value) {
    semantic_type_.dimensions(std::move(value));
    return *this;
  }
  Field &centering(Centering value, std::string sampling) {
    semantic_type_.centering(value, std::move(sampling));
    return *this;
  }
  Field &persistence(Persistence value) {
    semantic_type_.persistence(value);
    return *this;
  }
  Field &conservation_role(std::string value) {
    semantic_type_.conservation_role(std::move(value));
    return *this;
  }
  Field &checkpoint_policy(std::string v) {
    checkpoint_policy_ = std::move(v);
    return *this;
  }
  Field &transfer_policy(std::string v) {
    transfer_policy_ = std::move(v);
    return *this;
  }

private:
  friend class Component;
  SemanticType semantic_type_;
  std::string checkpoint_policy_ = "always",
              transfer_policy_ = "conservative_cell_average";
  int components_ = 1;
};

inline Capability Capability::field(Field const &v) {
  return field(v.resource());
}
inline Capability Capability::dt_constraint(Field const &v) {
  return Capability("dt_constraint:" + v.id());
}
inline Capability Capability::flux(Field const &v) {
  return flux(v.resource());
}
inline Capability Capability::physical_source(Field const &v) {
  return physical_source(v.resource());
}

class Parameter {
public:
  static Parameter integer(std::string n, std::int64_t v) {
    return Parameter(std::move(n), PYQUOKKA_PARAMETER_INT_V1, v, 0);
  }
  static Parameter real(std::string n, amrex::Real v) {
    return Parameter(std::move(n), PYQUOKKA_PARAMETER_REAL_V1, 0, v);
  }
  static Parameter real_vector(std::string n,
                               std::initializer_list<amrex::Real> v) {
    Parameter p(std::move(n), PYQUOKKA_PARAMETER_REAL_VECTOR_V1, 0, 0);
    p.default_real_vector_ = v;
    return p;
  }
  static Parameter semantic_type(std::string n, std::string v = {}) {
    Parameter p(std::move(n), PYQUOKKA_PARAMETER_SEMANTIC_TYPE_V1, 0, 0);
    p.default_semantic_type_ = std::move(v);
    return p;
  }
  Parameter &mutable_at(std::string v) {
    mutable_at_ = std::move(v);
    return *this;
  }
  [[nodiscard]] std::string const &name() const { return name_; }

protected:
  Parameter(std::string n, pyquokka_parameter_kind_v1 k, std::int64_t i,
            amrex::Real r)
      : name_(std::move(n)), kind_(k), default_int_(i), default_real_(r) {}
  std::vector<amrex::Real> &default_vector() { return default_real_vector_; }
  std::string &semantic_type_default() { return default_semantic_type_; }

private:
  friend class Component;
  std::string name_;
  pyquokka_parameter_kind_v1 kind_;
  std::int64_t default_int_;
  amrex::Real default_real_;
  std::vector<amrex::Real> default_real_vector_;
  std::string default_semantic_type_, mutable_at_;
};

class IntegerParameter : public Parameter {
public:
  IntegerParameter(std::string n, std::int64_t v)
      : Parameter(std::move(n), PYQUOKKA_PARAMETER_INT_V1, v, 0) {}
  IntegerParameter &mutable_at(std::string v) {
    Parameter::mutable_at(std::move(v));
    return *this;
  }
};
class RealParameter : public Parameter {
public:
  RealParameter(std::string n, amrex::Real v)
      : Parameter(std::move(n), PYQUOKKA_PARAMETER_REAL_V1, 0, v) {}
  RealParameter &mutable_at(std::string v) {
    Parameter::mutable_at(std::move(v));
    return *this;
  }
};
template <std::size_t N> class RealVectorParameter : public Parameter {
public:
  RealVectorParameter(std::string n, std::array<amrex::Real, N> v)
      : Parameter(std::move(n), PYQUOKKA_PARAMETER_REAL_VECTOR_V1, 0, 0) {
    default_vector().assign(v.begin(), v.end());
  }
  RealVectorParameter &mutable_at(std::string v) {
    Parameter::mutable_at(std::move(v));
    return *this;
  }
};
class SemanticTypeParameter : public Parameter {
public:
  explicit SemanticTypeParameter(std::string n, std::string v = {})
      : Parameter(std::move(n), PYQUOKKA_PARAMETER_SEMANTIC_TYPE_V1, 0, 0),
        default_(std::move(v)) {
    semantic_type_default() = default_;
  }
  [[nodiscard]] Resource resource() const { return Resource("$" + name()); }
  [[nodiscard]] Resource flux() const { return Resource("flux:$" + name()); }
  [[nodiscard]] Resource local_source() const {
    return Resource("source:$" + name());
  }
  [[nodiscard]] std::string const &default_value() const { return default_; }

private:
  std::string default_;
};

class ParameterLookup {
public:
  explicit ParameterLookup(Parameters v) : values_(v) {
    if (v.size && !v.data)
      amrex::Abort("null parameter span");
  }
  [[nodiscard]] std::int64_t get(IntegerParameter const &p) const {
    auto const &v = find(p.name());
    if (v.kind != PYQUOKKA_PARAMETER_INT_V1)
      amrex::Abort("parameter kind mismatch");
    return v.integer;
  }
  [[nodiscard]] amrex::Real get(RealParameter const &p) const {
    auto const &v = find(p.name());
    if (v.kind == PYQUOKKA_PARAMETER_REAL_V1)
      return v.real;
    if (v.kind == PYQUOKKA_PARAMETER_INT_V1)
      return static_cast<amrex::Real>(v.integer);
    amrex::Abort("parameter kind mismatch");
    return 0.0;
  }
  template <std::size_t N>
  [[nodiscard]] std::array<amrex::Real, N>
  get(RealVectorParameter<N> const &p) const {
    auto const &v = find(p.name());
    if (v.kind != PYQUOKKA_PARAMETER_REAL_VECTOR_V1 ||
        v.real_vector.size != N || !v.real_vector.data)
      amrex::Abort("parameter vector mismatch");
    std::array<amrex::Real, N> r{};
    std::copy_n(v.real_vector.data, N, r.data());
    return r;
  }
  [[nodiscard]] std::string_view get(SemanticTypeParameter const &p) const {
    auto const &v = find(p.name());
    if (v.kind != PYQUOKKA_PARAMETER_SEMANTIC_TYPE_V1 || !v.semantic_type)
      amrex::Abort("semantic type parameter mismatch");
    return v.semantic_type;
  }
  [[nodiscard]] Parameters view() const { return values_; }

private:
  ParameterValue const &find(std::string const &n) const {
    ParameterValue const *r = nullptr;
    for (std::size_t i = 0; i < values_.size; ++i) {
      auto const &v = values_.data[i];
      if (v.name && n == v.name) {
        if (r)
          amrex::Abort("duplicate parameter");
        r = &v;
      }
    }
    if (!r)
      amrex::Abort("missing parameter");
    return *r;
  }
  Parameters values_;
};

class OperatorInvocation {
public:
  OperatorInvocation(CellReads r, FaceFluxes f, CellSources s, TaskContext x,
                     Parameters p)
      : reads_(r), fluxes_(f), sources_(s), context_(x), parameters_(p) {
    if ((r.size && !r.data) || (f.size && !f.data) || (s.size && !s.data))
      amrex::Abort("null resource span");
  }
  [[nodiscard]] TaskContext const &context() const { return context_; }
  [[nodiscard]] pyquokka::RealCellReadView const &
  read(SemanticType const &v) const {
    return read(v.resource());
  }
  [[nodiscard]] pyquokka::RealCellReadView const &read(Field const &v) const {
    return read(v.resource());
  }
  [[nodiscard]] pyquokka::RealCellReadView const &
  read(Resource const &v) const {
    auto const &n = unique(reads_, v.semantic_type_id());
    if (!n.view.ok())
      amrex::Abort("invalid read");
    return n.view;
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
    if (d < 0 || d >= AMREX_SPACEDIM)
      amrex::Abort("invalid direction");
    pyquokka_named_face_flux_view_v1 const *r = nullptr;
    auto id = v.semantic_type_id();
    for (std::size_t i = 0; i < fluxes_.size; ++i) {
      auto const &n = fluxes_.data[i];
      if (n.semantic_type_id && id == n.semantic_type_id &&
          n.view.direction() == d) {
        if (r)
          amrex::Abort("duplicate flux");
        r = &n;
      }
    }
    if (!r || !r->view.ok())
      amrex::Abort("missing flux");
    return r->view;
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
    auto const &n = unique(sources_, v.semantic_type_id());
    if (!n.view.ok())
      amrex::Abort("invalid local source");
    return n.view;
  }
  template <class H> [[nodiscard]] auto get(H const &h) const {
    return parameters_.get(h);
  }

private:
  template <class S>
  static auto unique(S s, std::string const &id)
      -> std::remove_reference_t<decltype(s.data[0])> const & {
    using N = std::remove_reference_t<decltype(s.data[0])>;
    N const *r = nullptr;
    for (std::size_t i = 0; i < s.size; ++i) {
      auto const &n = s.data[i];
      if (n.semantic_type_id && id == n.semantic_type_id) {
        if (r)
          amrex::Abort("duplicate view");
        r = &n;
      }
    }
    if (!r)
      amrex::Abort("missing view");
    return *r;
  }
  CellReads reads_;
  FaceFluxes fluxes_;
  CellSources sources_;
  TaskContext context_;
  ParameterLookup parameters_;
};

class MultiFabRead {
public:
  explicit MultiFabRead(pyquokka_named_multifab_read_v1 const &read)
      : read_(&read) {
    if (read.values == nullptr || read.component_offset < 0 ||
        read.components <= 0 ||
        read.component_offset + read.components > read.values->nComp()) {
      amrex::Abort("invalid diagnostic MultiFab read");
    }
  }
  [[nodiscard]] amrex::MultiFab const &multifab() const {
    return *read_->values;
  }
  [[nodiscard]] int component_offset() const { return read_->component_offset; }
  [[nodiscard]] int components() const { return read_->components; }

private:
  pyquokka_named_multifab_read_v1 const *read_;
};

class DiagnosticLevel {
public:
  DiagnosticLevel(pyquokka_diagnostic_level_v1 const &level, Parameters p)
      : level_(&level), parameters_(p) {
    if ((level.reads.size != 0 && level.reads.data == nullptr) ||
        level.included == nullptr || level.geometry == nullptr ||
        level.cell_volume <= 0) {
      amrex::Abort("invalid diagnostic level");
    }
  }
  [[nodiscard]] int level() const { return level_->level; }
  [[nodiscard]] MultiFabRead read(SemanticTypeParameter const &p) const {
    auto const id = parameters_.get(p);
    pyquokka_named_multifab_read_v1 const *found = nullptr;
    for (std::size_t index = 0; index < level_->reads.size; ++index) {
      auto const &read = level_->reads.data[index];
      if (read.semantic_type_id != nullptr && id == read.semantic_type_id) {
        if (found != nullptr)
          amrex::Abort("duplicate diagnostic read");
        found = &read;
      }
    }
    if (found == nullptr)
      amrex::Abort("missing diagnostic read");
    return MultiFabRead(*found);
  }
  [[nodiscard]] amrex::iMultiFab const &included() const {
    return *level_->included;
  }
  [[nodiscard]] amrex::Geometry const &geometry() const {
    return *level_->geometry;
  }
  [[nodiscard]] amrex::Real cell_volume() const { return level_->cell_volume; }

private:
  pyquokka_diagnostic_level_v1 const *level_;
  ParameterLookup parameters_;
};

class DiagnosticResults {
public:
  using Entry = std::pair<std::string, amrex::Real>;
  DiagnosticResults(std::initializer_list<Entry> entries) : entries_(entries) {}
  explicit DiagnosticResults(std::vector<Entry> entries)
      : entries_(std::move(entries)) {}
  [[nodiscard]] std::vector<Entry> const &entries() const { return entries_; }

private:
  std::vector<Entry> entries_;
};

class DiagnosticInvocation {
public:
  DiagnosticInvocation(pyquokka_diagnostic_hierarchy_v1 const &hierarchy,
                       Parameters parameters, void *state,
                       std::size_t state_size)
      : hierarchy_(&hierarchy), parameters_(parameters), state_(state),
        state_size_(state_size) {
    if (hierarchy.levels.size == 0 || hierarchy.levels.data == nullptr ||
        hierarchy.refinement_ratio <= 0 ||
        (state_size != 0 && state == nullptr)) {
      amrex::Abort("invalid diagnostic hierarchy");
    }
  }
  [[nodiscard]] std::size_t level_count() const {
    return hierarchy_->levels.size;
  }
  [[nodiscard]] DiagnosticLevel level(std::size_t index) const {
    if (index >= level_count())
      amrex::Abort("diagnostic level index");
    return DiagnosticLevel(hierarchy_->levels.data[index], parameters_.view());
  }
  [[nodiscard]] int refinement_ratio() const {
    return hierarchy_->refinement_ratio;
  }
  template <class State> [[nodiscard]] State load_state() const {
    static_assert(std::is_trivially_copyable_v<State>);
    if (state_ == nullptr || state_size_ != sizeof(State))
      amrex::Abort("diagnostic state type mismatch");
    State value;
    std::memcpy(&value, state_, sizeof(State));
    return value;
  }
  template <class State> void store_state(State const &value) const {
    static_assert(std::is_trivially_copyable_v<State>);
    if (state_ == nullptr || state_size_ != sizeof(State))
      amrex::Abort("diagnostic state type mismatch");
    std::memcpy(state_, &value, sizeof(State));
  }
  template <class H> [[nodiscard]] auto get(H const &handle) const {
    return parameters_.get(handle);
  }

private:
  pyquokka_diagnostic_hierarchy_v1 const *hierarchy_;
  ParameterLookup parameters_;
  void *state_;
  std::size_t state_size_;
};

enum class TimePoint { none, start, midpoint, end };

class Timestep {
public:
  [[nodiscard]] static Timestep coarse() { return Timestep(1); }
  [[nodiscard]] Timestep refined_by(int refinement_ratio) const {
    if (refinement_ratio <= 0 ||
        divisor_ > std::numeric_limits<int>::max() / refinement_ratio) {
      throw std::invalid_argument("invalid timestep refinement ratio");
    }
    return Timestep(divisor_ * refinement_ratio);
  }

private:
  friend class ScheduleBuilder;
  explicit Timestep(int divisor) : divisor_(divisor) {}
  int divisor_;
};

class IntegratorContext {
public:
  IntegratorContext(int max_level, int refinement_ratio, bool subcycling)
      : max_level_(max_level), refinement_ratio_(refinement_ratio),
        subcycling_(subcycling) {}

  [[nodiscard]] int max_level() const { return max_level_; }
  [[nodiscard]] int refinement_ratio() const { return refinement_ratio_; }
  [[nodiscard]] bool subcycling() const { return subcycling_; }

private:
  int max_level_;
  int refinement_ratio_;
  bool subcycling_;
};

struct ExplicitStage {
  amrex::Real evaluation_time = 0.0;
  amrex::Real start_weight = 0.0;
  amrex::Real input_weight = 1.0;
  amrex::Real rhs_weight = 1.0;
};

class ExplicitMethod {
public:
  ExplicitMethod &stage(ExplicitStage value) {
    stages_.push_back(value);
    return *this;
  }

  [[nodiscard]] static ExplicitMethod forward_euler() {
    return ExplicitMethod{}.stage({0.0, 0.0, 1.0, 1.0});
  }

  [[nodiscard]] static ExplicitMethod ssprk2() {
    return ExplicitMethod{}
        .stage({0.0, 0.0, 1.0, 1.0})
        .stage({1.0, 0.5, 0.5, 0.5});
  }

private:
  friend class ScheduleBuilder;
  std::vector<ExplicitStage> stages_;
};

class ScheduleBuilder {
public:
  ScheduleBuilder(ScheduleBuilder const &) = delete;
  ScheduleBuilder &operator=(ScheduleBuilder const &) = delete;

  // Expand one synchronized, ratio-two AMR coarse step. The method supplies
  // only level-local stage algebra; this builder owns the AMR lifecycle.
  ScheduleBuilder &subcycled_amr(ExplicitMethod const &method) {
    if (context_.max_level() < 0 || context_.max_level() > 2 ||
        context_.refinement_ratio() != 2 || !context_.subcycling()) {
      throw std::invalid_argument("unsupported AMR hierarchy");
    }
    begin_coarse_step();
    auto append_level = [&](auto const &self, int level,
                            Timestep timestep) -> void {
      if (level < context_.max_level()) {
        maybe_regrid(level).zero_flux_register(level);
      }
      if (level == 0) {
        fill_ghosts(level);
      } else {
        fill_patch(level);
      }
      integrate(level, timestep, method);
      if (level < context_.max_level()) {
        for (int substep = 0; substep < context_.refinement_ratio(); ++substep) {
          self(self, level + 1,
               timestep.refined_by(context_.refinement_ratio()));
        }
        reflux(level).average_down(level);
      }
      if (level > 0) {
        commit_fine_substep(level);
      }
    };
    append_level(append_level, 0, Timestep::coarse());
    return diagnostics()
        .steering_safe_point()
        .optional_checkpoint()
        .commit_coarse_step();
  }

  ScheduleBuilder &begin_coarse_step() {
    return append(PYQUOKKA_NODE_BEGIN_COARSE_STEP_V1);
  }
  ScheduleBuilder &maybe_regrid(int level) {
    return append_interface(PYQUOKKA_NODE_MAYBE_REGRID_V1, level);
  }
  ScheduleBuilder &zero_flux_register(int level) {
    return append_interface(PYQUOKKA_NODE_ZERO_FLUX_REGISTER_V1, level);
  }
  ScheduleBuilder &fill_ghosts(int level, TimePoint time = TimePoint::none) {
    return append_level(PYQUOKKA_NODE_FILL_GHOSTS_V1, level, time);
  }
  ScheduleBuilder &fill_patch(int level, TimePoint time = TimePoint::none,
                              bool coarse_temporal_interpolation = false) {
    require_fine_level(level);
    return append(PYQUOKKA_NODE_FILL_PATCH_V1, level, time, 0,
                  coarse_temporal_interpolation);
  }
  ScheduleBuilder &integrate(int level, Timestep timestep,
                             ExplicitMethod const &method) {
    require_level(level);
    if (method.stages_.empty())
      throw std::invalid_argument("explicit method has no stages");
    std::vector<amrex::Real> flux_weights;
    flux_weights.reserve(method.stages_.size());
    for (auto const &stage : method.stages_) {
      if (!std::isfinite(stage.evaluation_time) ||
          !std::isfinite(stage.start_weight) ||
          !std::isfinite(stage.input_weight) ||
          !std::isfinite(stage.rhs_weight) || stage.evaluation_time < 0.0 ||
          stage.evaluation_time > 1.0 || stage.start_weight < 0.0 ||
          stage.input_weight < 0.0 || stage.rhs_weight < 0.0 ||
          std::abs(stage.start_weight + stage.input_weight - 1.0) > 1.0e-12) {
        throw std::invalid_argument("invalid explicit method stage");
      }
      for (auto &weight : flux_weights)
        weight *= stage.input_weight;
      flux_weights.push_back(stage.rhs_weight);
    }
    amrex::Real weight_sum = 0.0;
    amrex::Real time_moment = 0.0;
    for (std::size_t index = 0; index < flux_weights.size(); ++index) {
      weight_sum += flux_weights[index];
      time_moment +=
          flux_weights[index] * method.stages_[index].evaluation_time;
    }
    if (std::abs(weight_sum - 1.0) > 1.0e-12 ||
        (method.stages_.size() > 1 && std::abs(time_moment - 0.5) > 1.0e-12)) {
      throw std::invalid_argument("explicit method has inconsistent weights");
    }
    for (std::size_t index = 0; index < method.stages_.size(); ++index) {
      append_stage(level, timestep.divisor_, static_cast<int>(index),
                   static_cast<int>(method.stages_.size()),
                   method.stages_[index], flux_weights[index]);
    }
    return *this;
  }
  ScheduleBuilder &commit_fine_substep(int level) {
    require_fine_level(level);
    return append(PYQUOKKA_NODE_COMMIT_FINE_SUBSTEP_V1, level);
  }
  ScheduleBuilder &reflux(int level) {
    return append_interface(PYQUOKKA_NODE_REFLUX_V1, level);
  }
  ScheduleBuilder &average_down(int level) {
    return append_interface(PYQUOKKA_NODE_AVERAGE_DOWN_V1, level);
  }
  ScheduleBuilder &diagnostics() {
    return append(PYQUOKKA_NODE_DIAGNOSTICS_V1);
  }
  ScheduleBuilder &steering_safe_point() {
    return append(PYQUOKKA_NODE_STEERING_SAFE_POINT_V1);
  }
  ScheduleBuilder &optional_checkpoint() {
    return append(PYQUOKKA_NODE_OPTIONAL_CHECKPOINT_V1);
  }
  ScheduleBuilder &commit_coarse_step() {
    return append_level(PYQUOKKA_NODE_COMMIT_COARSE_STEP_V1, 0);
  }

private:
  friend class Component;
  ScheduleBuilder(GraphBuilder *builder, IntegratorContext const &context)
      : builder_(builder), context_(context) {
    if (builder_ == nullptr || builder_->append == nullptr) {
      throw std::invalid_argument("invalid graph builder");
    }
  }
  static pyquokka_time_point_v1 lower(TimePoint value) {
    switch (value) {
    case TimePoint::none:
      return PYQUOKKA_TIME_NONE_V1;
    case TimePoint::start:
      return PYQUOKKA_TIME_T_V1;
    case TimePoint::midpoint:
      return PYQUOKKA_TIME_HALF_V1;
    case TimePoint::end:
      return PYQUOKKA_TIME_FULL_V1;
    }
    throw std::invalid_argument("invalid time point");
  }
  ScheduleBuilder &append_level(pyquokka_graph_node_kind_v1 kind, int level,
                                TimePoint time = TimePoint::none,
                                int dt_divisor = 0,
                                bool coarse_interpolation = false) {
    require_level(level);
    return append(kind, level, time, dt_divisor, coarse_interpolation);
  }
  ScheduleBuilder &append_interface(pyquokka_graph_node_kind_v1 kind,
                                    int level) {
    require_level(level);
    if (level >= context_.max_level())
      throw std::invalid_argument("schedule interface has no finer level");
    return append(kind, level);
  }
  void require_level(int level) const {
    if (level < 0 || level > context_.max_level())
      throw std::invalid_argument("schedule level is outside the hierarchy");
  }
  void require_fine_level(int level) const {
    require_level(level);
    if (level == 0)
      throw std::invalid_argument("schedule operation requires a fine level");
  }
  ScheduleBuilder &append(pyquokka_graph_node_kind_v1 kind, int level = -1,
                          TimePoint time = TimePoint::none, int dt_divisor = 0,
                          bool coarse_interpolation = false) {
    GraphNode const node{
        kind, level, lower(time), dt_divisor, coarse_interpolation ? 1 : 0,
        -1,   0,     0.0,         0.0,        1.0,
        1.0,  1.0};
    if (builder_->append(builder_->context, &node) != 0)
      throw std::runtime_error("graph builder rejected schedule node");
    return *this;
  }
  void append_stage(int level, int dt_divisor, int stage_index, int stage_count,
                    ExplicitStage const &stage, amrex::Real flux_weight) {
    GraphNode const node{PYQUOKKA_NODE_ADVANCE_V1,
                         level,
                         PYQUOKKA_TIME_NONE_V1,
                         dt_divisor,
                         0,
                         stage_index,
                         stage_count,
                         stage.evaluation_time,
                         stage.start_weight,
                         stage.input_weight,
                         stage.rhs_weight,
                         flux_weight};
    if (builder_->append(builder_->context, &node) != 0)
      throw std::runtime_error("graph builder rejected integration stage");
  }
  GraphBuilder *builder_;
  IntegratorContext context_;
};

class Task {
public:
  explicit Task(std::string id) : id_(std::move(id)) {}
  Task &reads(std::initializer_list<Resource> v) {
    append(reads_, v);
    return *this;
  }
  Task &reads(std::initializer_list<std::string_view> v) {
    append(reads_, v);
    return *this;
  }
  Task &creates(std::initializer_list<Resource> v) {
    append(creates_, v);
    return *this;
  }
  Task &creates(std::initializer_list<std::string_view> v) {
    append(creates_, v);
    return *this;
  }
  Task &contributes_flux(std::initializer_list<Resource> v) {
    append(flux_contributions_, v);
    return *this;
  }
  Task &contributes_flux(std::initializer_list<std::string_view> v) {
    append(flux_contributions_, v);
    return *this;
  }
  Task &contributes_source(std::initializer_list<Resource> v) {
    append(source_contributions_, v);
    return *this;
  }
  Task &contributes_source(std::initializer_list<std::string_view> v) {
    append(source_contributions_, v);
    return *this;
  }
  Task &footprint(int l, int u) {
    footprint_lower_ = l;
    footprint_upper_ = u;
    return *this;
  }
  Task &scope(Scope v) {
    scope_ = v;
    return *this;
  }
  Task &method_of_lines() {
    integration_form_ = "method_of_lines";
    return *this;
  }
  Task &requires_synchronized_hierarchy(bool v = true) {
    requires_synchronized_hierarchy_ = v;
    return *this;
  }
  Task &timestep(std::function<amrex::Real(OperatorInvocation const &)> v) {
    timestep_ = std::move(v);
    return *this;
  }
  Task &evaluate_rhs(std::function<int(OperatorInvocation const &)> v) {
    evaluate_rhs_ = std::move(v);
    return *this;
  }
  Task &
  evaluate(std::function<DiagnosticResults(DiagnosticInvocation const &)> v) {
    diagnostic_ = std::move(v);
    return *this;
  }

private:
  friend class Component;
  static void append(std::vector<std::string> &to,
                     std::initializer_list<Resource> v) {
    for (auto const &x : v)
      to.push_back(x.wire_name());
  }
  static void append(std::vector<std::string> &to,
                     std::initializer_list<std::string_view> v) {
    for (auto x : v)
      to.emplace_back(x);
  }
  std::string id_;
  std::string integration_form_;
  std::vector<std::string> reads_, creates_, flux_contributions_,
      source_contributions_;
  int footprint_lower_ = 0, footprint_upper_ = 0;
  Scope scope_ = Scope::level;
  bool requires_synchronized_hierarchy_ = false;
  std::function<amrex::Real(OperatorInvocation const &)> timestep_;
  std::function<int(OperatorInvocation const &)> evaluate_rhs_;
  std::function<DiagnosticResults(DiagnosticInvocation const &)> diagnostic_;
};

struct OperatorCallbacks {
  pyquokka_dt_constraint_fn_v1 timestep;
  pyquokka_evaluate_rhs_fn_v1 evaluate_rhs;
};
struct IntegratorCallbacks {
  pyquokka_expand_integrator_fn_v1 expand;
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
    initialize_state_ = [initial](Parameters, std::span<std::byte> bytes) {
      if (bytes.size() != sizeof(State))
        amrex::Abort("diagnostic state size mismatch");
      std::memcpy(bytes.data(), &initial, sizeof(State));
    };
    return *this;
  }

private:
  friend class Component;
  std::vector<std::string> result_names_;
  std::size_t state_size_ = 0;
  std::function<void(Parameters, std::span<std::byte>)> initialize_state_;
};

class Component;
template <class Tag> struct TypedAdapter;

class Component {
public:
  static Component operator_component(std::string id, OperatorCallbacks c) {
    Component r(PYQUOKKA_COMPONENT_OPERATOR_V1, std::move(id));
    r.operator_callbacks_ = c;
    return r;
  }
  template <class Tag> static Component operator_component(std::string id) {
    Component r(PYQUOKKA_COMPONENT_OPERATOR_V1, std::move(id));
    r.operator_callbacks_ = {TypedAdapter<Tag>::timestep,
                             TypedAdapter<Tag>::evaluate_rhs};
    r.bind_ = TypedAdapter<Tag>::bind;
    return r;
  }
  static Component integrator_component(std::string id, IntegratorCallbacks c) {
    Component r(PYQUOKKA_COMPONENT_INTEGRATOR_V1, std::move(id));
    r.integrator_callbacks_ = c;
    return r;
  }
  template <class Tag>
  static Component integrator_component(
      std::string id,
      std::function<void(IntegratorContext const &, ScheduleBuilder &)>
          expand) {
    Component result(PYQUOKKA_COMPONENT_INTEGRATOR_V1, std::move(id));
    result.integrator_callbacks_ = {TypedAdapter<Tag>::expand};
    result.integrator_expansion_ = std::move(expand);
    result.bind_ = TypedAdapter<Tag>::bind;
    return result;
  }
  template <class Tag>
  static Component diagnostic_component(std::string id,
                                        DiagnosticDefinition definition) {
    Component r(PYQUOKKA_COMPONENT_DIAGNOSTIC_V1, std::move(id));
    r.diagnostic_result_names_ = std::move(definition.result_names_);
    r.diagnostic_state_size_ = definition.state_size_;
    r.diagnostic_initialize_state_ = std::move(definition.initialize_state_);
    r.diagnostic_initialize_state_v1_ =
        TypedAdapter<Tag>::initialize_diagnostic_state;
    r.diagnostic_evaluate_v1_ = TypedAdapter<Tag>::evaluate_diagnostic;
    r.bind_ = TypedAdapter<Tag>::bind;
    return r;
  }
  Component &semantic_type(SemanticType v) {
    semantic_types_.push_back(std::move(v));
    return *this;
  }
  Component &field(Field v) {
    owns_.push_back(v.id());
    provides_.push_back(Capability::field(v).wire_name());
    fields_.push_back(std::move(v));
    return *this;
  }
  Component &provides(std::initializer_list<Capability> v) {
    for (auto const &x : v)
      provides_.push_back(x.wire_name());
    return *this;
  }
  Component &provides(std::initializer_list<std::string_view> v) {
    append(provides_, v);
    return *this;
  }
  Component &requirements(std::initializer_list<Capability> v) {
    for (auto const &x : v)
      requirements_.push_back(x.wire_name());
    return *this;
  }
  Component &requirements(std::initializer_list<std::string_view> v) {
    append(requirements_, v);
    return *this;
  }
  Component &task(Task v) {
    tasks_.push_back(std::move(v));
    return *this;
  }
  Component &parameter(Parameter v) {
    parameters_.push_back(std::move(v));
    return *this;
  }
  Component &expose_field(std::string name, Field const &field) {
    exposed_fields_.push_back({std::move(name), field.id()});
    return *this;
  }

private:
  friend class Plugin;
  template <class Tag> friend struct TypedAdapter;
  struct ExposedField {
    std::string name, semantic_type_id;
  };
  struct LoweredTaskStrings {
    std::vector<const char *> reads, creates, flux_contributions,
        source_contributions;
  };
  Component(pyquokka_component_kind_v1 k, std::string id)
      : kind_(k), id_(std::move(id)) {}
  static void append(std::vector<std::string> &to,
                     std::initializer_list<std::string_view> v) {
    for (auto x : v)
      to.emplace_back(x);
  }
  static pyquokka_centering_v1 lower(Centering v) {
    return v == Centering::cell ? PYQUOKKA_CENTERING_CELL_V1
                                : PYQUOKKA_CENTERING_FACE_V1;
  }
  static pyquokka_persistence_v1 lower(Persistence v) {
    return v == Persistence::checkpointed ? PYQUOKKA_PERSISTENCE_CHECKPOINTED_V1
                                          : PYQUOKKA_PERSISTENCE_TRANSIENT_V1;
  }
  static void lower_strings(std::vector<std::string> const &from,
                            std::vector<const char *> &to) {
    to.clear();
    for (auto const &v : from)
      to.push_back(v.c_str());
  }
  static void append_unique_strings(std::vector<std::string> const &from,
                                    std::vector<const char *> &to) {
    for (auto const &v : from)
      if (std::none_of(to.begin(), to.end(), [&](auto p) { return v == p; }))
        to.push_back(v.c_str());
  }
  static pyquokka_string_span_v1 span(std::vector<const char *> const &v) {
    return {v.size(), v.empty() ? nullptr : v.data()};
  }
  Task const &operator_task(TaskContext const &x) const {
    if (!x.task_id)
      amrex::Abort("missing task id");
    Task const *r = nullptr;
    for (auto const &t : tasks_)
      if (t.id_ == x.task_id) {
        if (r)
          amrex::Abort("duplicate task id");
        r = &t;
      }
    if (!r)
      amrex::Abort("unknown task id");
    return *r;
  }
  amrex::Real invoke_timestep(CellReads r, TaskContext x, Parameters p) const {
    auto const &t = operator_task(x);
    if (!t.timestep_)
      amrex::Abort("missing timestep callback");
    return t.timestep_(OperatorInvocation(r, {}, {}, x, p));
  }
  int invoke_rhs(CellReads r, FaceFluxes f, CellSources s, TaskContext x,
                 Parameters p) const {
    auto const &t = operator_task(x);
    if (!t.evaluate_rhs_)
      amrex::Abort("missing right-hand-side callback");
    return t.evaluate_rhs_(OperatorInvocation(r, f, s, x, p));
  }
  int invoke_initialize_diagnostic_state(Parameters parameters, void *state,
                                         std::size_t state_size) const {
    if (state_size != diagnostic_state_size_ ||
        (state_size != 0 && state == nullptr))
      amrex::Abort("diagnostic state size mismatch");
    if (diagnostic_initialize_state_) {
      diagnostic_initialize_state_(parameters,
                                   {static_cast<std::byte *>(state),
                                    static_cast<std::size_t>(state_size)});
    }
    return 0;
  }
  int invoke_diagnostic(pyquokka_diagnostic_hierarchy_v1 const &hierarchy,
                        Parameters parameters, void *state,
                        std::size_t state_size, amrex::Real *results,
                        std::size_t result_count) const {
    Task const *t = nullptr;
    for (auto const &x : tasks_)
      if (x.diagnostic_) {
        if (t)
          amrex::Abort("multiple diagnostic callbacks");
        t = &x;
      }
    if (!t)
      amrex::Abort("missing diagnostic callback");
    if (state_size != diagnostic_state_size_ ||
        result_count != diagnostic_result_names_.size() ||
        (result_count != 0 && results == nullptr))
      amrex::Abort("diagnostic output size mismatch");
    std::vector<std::byte> next_state(state_size);
    if (state_size != 0) {
      if (state == nullptr)
        amrex::Abort("null diagnostic state");
      std::memcpy(next_state.data(), state, state_size);
    }
    auto const values = t->diagnostic_(DiagnosticInvocation(
        hierarchy, parameters, next_state.empty() ? nullptr : next_state.data(),
        next_state.size()));
    if (values.entries().size() != result_count)
      amrex::Abort("diagnostic returned the wrong result count");
    std::vector<bool> assigned(result_count, false);
    std::vector<amrex::Real> lowered(result_count);
    for (auto const &[name, value] : values.entries()) {
      auto const found = std::find(diagnostic_result_names_.begin(),
                                   diagnostic_result_names_.end(), name);
      if (found == diagnostic_result_names_.end())
        amrex::Abort("diagnostic returned an unknown result");
      auto const index = static_cast<std::size_t>(
          std::distance(diagnostic_result_names_.begin(), found));
      if (assigned[index])
        amrex::Abort("diagnostic returned a duplicate result");
      assigned[index] = true;
      lowered[index] = value;
    }
    if (std::find(assigned.begin(), assigned.end(), false) != assigned.end())
      amrex::Abort("diagnostic omitted a result");
    if (state_size != 0)
      std::memcpy(state, next_state.data(), state_size);
    std::copy(lowered.begin(), lowered.end(), results);
    return 0;
  }
  int invoke_integrator(int max_level, int refinement_ratio, bool subcycling,
                        GraphBuilder *builder) const {
    if (!integrator_expansion_)
      throw std::invalid_argument("missing integrator expansion");
    IntegratorContext const context(max_level, refinement_ratio, subcycling);
    ScheduleBuilder schedule(builder, context);
    integrator_expansion_(context, schedule);
    return 0;
  }
  void prepare() const;
  pyquokka_component_kind_v1 kind_;
  std::string id_;
  OperatorCallbacks operator_callbacks_{};
  IntegratorCallbacks integrator_callbacks_{};
  std::function<void(IntegratorContext const &, ScheduleBuilder &)>
      integrator_expansion_;
  std::vector<std::string> diagnostic_result_names_;
  std::size_t diagnostic_state_size_ = 0;
  std::function<void(Parameters, std::span<std::byte>)>
      diagnostic_initialize_state_;
  pyquokka_diagnostic_initialize_state_fn_v1 diagnostic_initialize_state_v1_ =
      nullptr;
  pyquokka_diagnostic_evaluate_fn_v1 diagnostic_evaluate_v1_ = nullptr;
  void (*bind_)(Component const *) = nullptr;
  std::vector<SemanticType> semantic_types_;
  std::vector<Field> fields_;
  std::vector<std::string> owns_, provides_, requirements_;
  std::vector<Task> tasks_;
  std::vector<Parameter> parameters_;
  std::vector<ExposedField> exposed_fields_;
  mutable std::vector<pyquokka_semantic_type_v1> lowered_semantic_types_;
  mutable std::vector<pyquokka_field_schema_v1> lowered_fields_;
  mutable std::vector<const char *> lowered_owns_, lowered_provides_,
      lowered_requirements_, lowered_create_authority_,
      lowered_flux_contribute_authority_, lowered_source_contribute_authority_;
  mutable std::vector<LoweredTaskStrings> lowered_task_strings_;
  mutable std::vector<pyquokka_task_contract_v1> lowered_tasks_;
  mutable std::vector<pyquokka_parameter_v1> lowered_parameters_;
  mutable std::vector<pyquokka_exposed_field_v1> lowered_exposed_fields_;
  mutable std::vector<const char *> lowered_result_names_;
  mutable pyquokka_component_contract_v1 lowered_contract_{};
  mutable pyquokka_operator_api_v1 lowered_operator_api_{};
  mutable pyquokka_integrator_api_v1 lowered_integrator_api_{};
  mutable pyquokka_diagnostic_api_v1 lowered_diagnostic_api_v1_{};
  mutable void const *lowered_api_ = nullptr;
};

template <class Tag> struct TypedAdapter {
  static inline Component const *component = nullptr;
  static void bind(Component const *v) { component = v; }
  static amrex::Real timestep(CellReads r, TaskContext x,
                              Parameters p) noexcept {
    try {
      if (!component)
        amrex::Abort("unbound plugin timestep callback");
      return component->invoke_timestep(r, x, p);
    } catch (std::exception const &error) {
      amrex::Abort(std::string("plugin timestep callback failed: ") +
                   error.what());
    } catch (...) {
      amrex::Abort("plugin timestep callback failed with an unknown exception");
    }
    return -1;
  }
  static int evaluate_rhs(CellReads r, FaceFluxes f, CellSources s,
                          TaskContext x, Parameters p) noexcept {
    try {
      if (!component)
        amrex::Abort("unbound plugin right-hand-side callback");
      return component->invoke_rhs(r, f, s, x, p);
    } catch (std::exception const &error) {
      amrex::Abort(std::string("plugin right-hand-side callback failed: ") +
                   error.what());
    } catch (...) {
      amrex::Abort(
          "plugin right-hand-side callback failed with an unknown exception");
    }
    return 1;
  }
  static int initialize_diagnostic_state(Parameters parameters, void *state,
                                         std::size_t state_size) noexcept {
    try {
      if (!component)
        amrex::Abort("unbound diagnostic initialization callback");
      return component->invoke_initialize_diagnostic_state(parameters, state,
                                                           state_size);
    } catch (std::exception const &error) {
      amrex::Abort(
          std::string("plugin diagnostic initialization callback failed: ") +
          error.what());
    } catch (...) {
      amrex::Abort("plugin diagnostic initialization callback failed with an "
                   "unknown exception");
    }
    return 1;
  }
  static int
  evaluate_diagnostic(pyquokka_diagnostic_hierarchy_v1 const *hierarchy,
                      Parameters parameters, void *state,
                      std::size_t state_size, amrex::Real *results,
                      std::size_t result_count) noexcept {
    try {
      if (!component || !hierarchy)
        amrex::Abort("invalid diagnostic callback binding");
      return component->invoke_diagnostic(*hierarchy, parameters, state,
                                          state_size, results, result_count);
    } catch (std::exception const &error) {
      amrex::Abort(
          std::string("plugin diagnostic evaluation callback failed: ") +
          error.what());
    } catch (...) {
      amrex::Abort("plugin diagnostic evaluation callback failed with an "
                   "unknown exception");
    }
    return 1;
  }
  static int expand(int max_level, int refinement_ratio, int subcycling,
                    GraphBuilder *builder) noexcept {
    try {
      if (subcycling != 0 && subcycling != 1)
        return 1;
      return component
                 ? component->invoke_integrator(max_level, refinement_ratio,
                                                subcycling != 0, builder)
                 : 1;
    } catch (...) {
      return 1;
    }
  }
};

inline void Component::prepare() const {
  if (bind_)
    bind_(this);
  lowered_semantic_types_.clear();
  auto lower_semantic_type = [&](SemanticType const &v) {
    lowered_semantic_types_.push_back(
        {v.id_.c_str(),
         v.scalar_type_.c_str(),
         {v.shape_.size(), v.shape_.empty() ? nullptr : v.shape_.data()},
         v.dimensions_.c_str(),
         lower(v.centering_),
         v.sampling_.c_str(),
         lower(v.persistence_),
         v.conservation_role_.c_str()});
  };
  for (auto const &v : semantic_types_)
    lower_semantic_type(v);
  lowered_fields_.clear();
  for (auto const &v : fields_) {
    lower_semantic_type(v.semantic_type_);
    lowered_fields_.push_back(
        {v.semantic_type_.id_.c_str(), lower(v.semantic_type_.centering_),
         v.components_, v.semantic_type_.scalar_type_.c_str(),
         lower(v.semantic_type_.persistence_), v.checkpoint_policy_.c_str(),
         v.transfer_policy_.c_str()});
  }
  lower_strings(owns_, lowered_owns_);
  lower_strings(provides_, lowered_provides_);
  lower_strings(requirements_, lowered_requirements_);
  lowered_create_authority_.clear();
  lowered_flux_contribute_authority_.clear();
  lowered_source_contribute_authority_.clear();
  for (auto const &t : tasks_) {
    append_unique_strings(t.creates_, lowered_create_authority_);
    append_unique_strings(t.flux_contributions_,
                          lowered_flux_contribute_authority_);
    append_unique_strings(t.source_contributions_,
                          lowered_source_contribute_authority_);
  }
  lowered_task_strings_.clear();
  lowered_task_strings_.resize(tasks_.size());
  lowered_tasks_.clear();
  for (std::size_t i = 0; i < tasks_.size(); ++i) {
    auto const &v = tasks_[i];
    auto &s = lowered_task_strings_[i];
    lower_strings(v.reads_, s.reads);
    lower_strings(v.creates_, s.creates);
    lower_strings(v.flux_contributions_, s.flux_contributions);
    lower_strings(v.source_contributions_, s.source_contributions);
    lowered_tasks_.push_back(
        {v.id_.c_str(), span(s.reads), span(s.creates),
         span(s.flux_contributions), span(s.source_contributions),
         v.footprint_lower_, v.footprint_upper_,
         v.scope_ == Scope::level ? "level" : "hierarchy",
         v.integration_form_.empty() ? nullptr : v.integration_form_.c_str(),
         v.requires_synchronized_hierarchy_ ? 1 : 0});
  }
  lowered_parameters_.clear();
  for (auto const &v : parameters_)
    lowered_parameters_.push_back(
        {v.name_.c_str(),
         v.kind_,
         v.default_int_,
         v.default_real_,
         {v.default_real_vector_.size(), v.default_real_vector_.empty()
                                             ? nullptr
                                             : v.default_real_vector_.data()},
         v.default_semantic_type_.empty() ? nullptr
                                          : v.default_semantic_type_.c_str(),
         v.mutable_at_.empty() ? nullptr : v.mutable_at_.c_str()});
  lowered_exposed_fields_.clear();
  for (auto const &v : exposed_fields_)
    lowered_exposed_fields_.push_back(
        {v.name.c_str(), v.semantic_type_id.c_str()});
  lowered_contract_ = {
      lowered_semantic_types_.empty() ? nullptr
                                      : lowered_semantic_types_.data(),
      lowered_semantic_types_.size(),
      lowered_fields_.empty() ? nullptr : lowered_fields_.data(),
      lowered_fields_.size(),
      span(lowered_owns_),
      span(lowered_provides_),
      span(lowered_requirements_),
      span(lowered_create_authority_),
      span(lowered_flux_contribute_authority_),
      span(lowered_source_contribute_authority_),
      lowered_tasks_.empty() ? nullptr : lowered_tasks_.data(),
      lowered_tasks_.size(),
      lowered_parameters_.empty() ? nullptr : lowered_parameters_.data(),
      lowered_parameters_.size(),
      lowered_exposed_fields_.empty() ? nullptr
                                      : lowered_exposed_fields_.data(),
      lowered_exposed_fields_.size()};
  switch (kind_) {
  case PYQUOKKA_COMPONENT_OPERATOR_V1:
    lowered_operator_api_ = {operator_callbacks_.timestep,
                             operator_callbacks_.evaluate_rhs};
    lowered_api_ = &lowered_operator_api_;
    break;
  case PYQUOKKA_COMPONENT_INTEGRATOR_V1:
    lowered_integrator_api_ = {integrator_callbacks_.expand};
    lowered_api_ = &lowered_integrator_api_;
    break;
  case PYQUOKKA_COMPONENT_DIAGNOSTIC_V1:
    lowered_result_names_.clear();
    for (auto const &v : diagnostic_result_names_)
      lowered_result_names_.push_back(v.c_str());
    lowered_diagnostic_api_v1_ = {
        span(lowered_result_names_), diagnostic_state_size_,
        diagnostic_initialize_state_v1_, diagnostic_evaluate_v1_};
    lowered_api_ = &lowered_diagnostic_api_v1_;
    break;
  }
}

class Plugin {
public:
  Plugin(std::string id, std::string version)
      : id_(std::move(id)), version_(std::move(version)) {
    if (id_.empty() || version_.empty())
      throw std::invalid_argument("source plugin identity must not be empty");
  }
  [[nodiscard]] std::string const &id() const noexcept { return id_; }
  [[nodiscard]] std::string const &version() const noexcept { return version_; }
  Component &add(Component c) {
    components_.push_back(std::move(c));
    return components_.back();
  }
  void visit_components(
      std::function<void(pyquokka_component_v1 const &)> const &visitor) const {
    for (auto const &c : components_) {
      c.prepare();
      pyquokka_component_v1 const value = {
          c.kind_, c.id_.c_str(), &c.lowered_contract_, c.lowered_api_};
      visitor(value);
    }
  }

private:
  std::string id_;
  std::string version_;
  std::vector<Component> components_;
};

} // namespace pyquokka::plugin

#define PYQUOKKA_DETAIL_JOIN_IMPL(LEFT, RIGHT) LEFT##RIGHT
#define PYQUOKKA_DETAIL_JOIN(LEFT, RIGHT) PYQUOKKA_DETAIL_JOIN_IMPL(LEFT, RIGHT)
#define PYQUOKKA_COMPILED_PLUGIN(FACTORY)                                      \
  namespace {                                                                  \
  [[maybe_unused]] const bool                                                  \
      PYQUOKKA_DETAIL_JOIN(pyquokka_compiled_plugin_registered_,               \
                           __COUNTER__) = [] {                                 \
        static const ::pyquokka::plugin::Plugin definition = FACTORY();        \
        ::pyquokka::runtime::register_compiled_plugin(definition);             \
        return true;                                                           \
      }();                                                                     \
  }
