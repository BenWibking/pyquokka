// ABOUTME: Declares source-plugin v1 contract builders and typed parameters.
// ABOUTME: Reuses pyquokka::Centering and pyquokka::Persistence with no MultiFab deps.
#pragma once

#include <AMReX.H>
#include <AMReX_REAL.H>

#include <pyquokka/family.hpp>
#include <pyquokka/contracts.hpp>
#include <pyquokka/source/v1/quantity.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace pyquokka::plugin {

using pyquokka::AmrPolicy;
using pyquokka::AxisRange;
using pyquokka::Centering;
using pyquokka::CheckpointPolicy;
using pyquokka::DimensionSpec;
using pyquokka::Evolution;
using pyquokka::Frame;
using pyquokka::HierarchyEpoch;
using pyquokka::Layout;
using pyquokka::Measure;
using pyquokka::Persistence;
using pyquokka::Sampling;
using pyquokka::StageTimeId;
using pyquokka::Stencil;
using pyquokka::ValueType;

[[nodiscard]] constexpr Stencil isotropic_stencil(int radius) noexcept {
  return Stencil::isotropic(radius, AMREX_SPACEDIM);
}

[[nodiscard]] constexpr Stencil isotropic_stencil(int lower,
                                                  int upper) noexcept {
  return Stencil::isotropic_range(lower, upper, AMREX_SPACEDIM);
}

// Reach along one axis only, for one pass of a dimension-by-dimension kernel.
[[nodiscard]] constexpr Stencil axis_stencil(pyquokka::Axis axis,
                                             int radius) noexcept {
  return Stencil::along(static_cast<int>(axis), radius);
}

enum class ComponentKind : std::uint8_t {
  operator_component,
  integrator,
  diagnostic,
};

enum class Scope : std::uint8_t { level, hierarchy };

enum class ParameterKind : std::uint8_t {
  integer,
  real,
  real_vector,
  family_real,
  semantic_type,
};

class Field;

class Resource {
public:
  explicit Resource(std::string wire_name) : wire_name_(std::move(wire_name)) {}
  [[nodiscard]] std::string const &wire_name() const noexcept {
    return wire_name_;
  }
  [[nodiscard]] std::string semantic_type_id() const {
    for (auto prefix : {std::string_view("next:"), std::string_view("flux:"),
                        std::string_view("source:")}) {
      if (wire_name_.starts_with(prefix)) {
        return wire_name_.substr(prefix.size());
      }
    }
    return wire_name_;
  }

private:
  std::string wire_name_;
};

class SemanticType {
public:
  explicit SemanticType(std::string id) : id_(std::move(id)) {}
  [[nodiscard]] std::string const &id() const noexcept { return id_; }
  [[nodiscard]] ValueType value_type_value() const noexcept {
    return value_type_;
  }
  [[nodiscard]] std::vector<int> const &shape_value() const noexcept {
    return shape_;
  }
  [[nodiscard]] DimensionSpec dimensions_value() const noexcept {
    return dimensions_;
  }
  [[nodiscard]] Layout layout_value() const noexcept { return layout_; }
  [[nodiscard]] Centering centering_value() const noexcept {
    return layout_ == Layout::cell ? Centering::cell : Centering::face;
  }
  [[nodiscard]] Sampling sampling_value() const noexcept { return sampling_; }
  [[nodiscard]] Persistence persistence_value() const noexcept {
    return persistence_;
  }
  [[nodiscard]] Evolution evolution_value() const noexcept {
    return evolution_;
  }
  [[nodiscard]] Measure measure_value() const noexcept { return measure_; }
  [[nodiscard]] Frame frame_value() const noexcept { return frame_; }
  [[nodiscard]] Resource resource() const { return Resource(id_); }
  [[nodiscard]] Resource next() const { return Resource("next:" + id_); }
  [[nodiscard]] Resource flux() const { return Resource("flux:" + id_); }
  [[nodiscard]] Resource local_source() const {
    return Resource("source:" + id_);
  }
  operator Resource() const { return resource(); }

  SemanticType &value_type(ValueType value) noexcept {
    value_type_ = value;
    return *this;
  }
  SemanticType &shape(std::initializer_list<int> value) {
    shape_ = value;
    return *this;
  }
  SemanticType &dimensions(DimensionSpec value) noexcept {
    dimensions_ = value;
    return *this;
  }
  SemanticType &layout(Layout value, Sampling sampling) noexcept {
    layout_ = value;
    sampling_ = sampling;
    return *this;
  }
  SemanticType &centering(Centering value, Sampling sampling) noexcept {
    layout_ = value == Centering::cell ? Layout::cell : Layout::face_vector;
    sampling_ = sampling;
    return *this;
  }
  SemanticType &persistence(Persistence value) noexcept {
    persistence_ = value;
    return *this;
  }
  SemanticType &evolution(Evolution value) noexcept {
    evolution_ = value;
    return *this;
  }
  SemanticType &measure(Measure value) noexcept {
    measure_ = value;
    return *this;
  }
  SemanticType &frame(Frame value) noexcept {
    frame_ = value;
    return *this;
  }

private:
  std::string id_;
  ValueType value_type_ = ValueType::real64;
  DimensionSpec dimensions_{};
  std::vector<int> shape_;
  Layout layout_ = Layout::cell;
  Sampling sampling_ = Sampling::cell_average;
  Persistence persistence_ = Persistence::transient;
  Evolution evolution_ = Evolution::none;
  Measure measure_ = Measure::proper;
  Frame frame_ = Frame::none;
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
  [[nodiscard]] std::string const &wire_name() const noexcept {
    return wire_name_;
  }

private:
  explicit Capability(std::string v) : wire_name_(std::move(v)) {}
  std::string wire_name_;
};

class Parameter;

class Field {
public:
  explicit Field(std::string id) : semantic_type_(std::move(id)) {
    semantic_type_.persistence(Persistence::checkpointed)
        .evolution(Evolution::conserved);
  }
  [[nodiscard]] std::string const &id() const noexcept {
    return semantic_type_.id();
  }
  [[nodiscard]] SemanticType const &semantic_type() const noexcept {
    return semantic_type_;
  }
  // For a family Field this is the per-member component count; the case file
  // sets the member count N and total stored components are N * components().
  [[nodiscard]] int components() const noexcept { return components_; }
  [[nodiscard]] std::string const &family() const noexcept { return family_; }
  [[nodiscard]] CheckpointPolicy checkpoint_policy_value() const noexcept {
    return checkpoint_policy_;
  }
  [[nodiscard]] AmrPolicy amr_policy_value() const noexcept {
    return amr_policy_;
  }
  [[nodiscard]] std::string const &interpolation_carrier() const noexcept {
    return interpolation_carrier_;
  }
  [[nodiscard]] std::string const &interpolation_coefficient() const noexcept {
    return interpolation_coefficient_;
  }
  [[nodiscard]] bool is_spatial_vector() const noexcept {
    return spatial_vector_;
  }
  [[nodiscard]] Resource resource() const { return semantic_type_.resource(); }
  [[nodiscard]] Resource next() const { return semantic_type_.next(); }
  [[nodiscard]] Resource flux() const { return semantic_type_.flux(); }
  [[nodiscard]] Resource local_source() const {
    return semantic_type_.local_source();
  }
  operator Resource() const { return resource(); }

  Field &value_type(ValueType value) noexcept {
    semantic_type_.value_type(value);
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
    spatial_vector_ = false;
    return *this;
  }
  // Three components: the x, y and z parts of a vector, in every dimension. A
  // physical boundary can flip the part normal to it. Fields with several
  // components that are neither this nor a family need periodic domains.
  // Outflow sides read the one vector with dimensions of momentum density.
  Field &spatial_vector() {
    shape({3});
    spatial_vector_ = true;
    return *this;
  }
  // Marks this Field as a runtime-sized family named by Tag (ADR 0009).
  // Preserves any declared per-member shape (defaulting to scalar, 1).
  template <typename Tag> Field &members() {
    static_assert(pyquokka::detail::valid_family_tag<Tag>(),
                  "Family tag must define a non-null, non-empty static "
                  "constexpr char const* name");
    family_ = Tag::name;
    return *this;
  }
  Field &dimensions(DimensionSpec value) noexcept {
    semantic_type_.dimensions(value);
    return *this;
  }
  Field &layout(Layout value, Sampling sampling) noexcept {
    semantic_type_.layout(value, sampling);
    return *this;
  }
  Field &centering(Centering value, Sampling sampling) noexcept {
    semantic_type_.centering(value, sampling);
    return *this;
  }
  Field &persistence(Persistence value) noexcept {
    semantic_type_.persistence(value);
    return *this;
  }
  Field &evolution(Evolution value) noexcept {
    semantic_type_.evolution(value);
    return *this;
  }
  Field &measure(Measure value) noexcept {
    semantic_type_.measure(value);
    return *this;
  }
  Field &frame(Frame value) noexcept {
    semantic_type_.frame(value);
    return *this;
  }
  Field &checkpoint_policy(CheckpointPolicy v) noexcept {
    checkpoint_policy_ = v;
    return *this;
  }
  Field &amr_policy(AmrPolicy v) noexcept {
    amr_policy_ = v;
    return *this;
  }
  // AMR interpolation limits this scalar Field minus coefficient * carrier, and
  // adds the carried part back with the interpolated carrier (ADR 0010). Use it
  // when part of a Field is carried by another in proportion to a constant, such
  // as the energy offset per unit mass in a total energy; the interpolated state
  // then does not depend on that constant. The coefficient is a RealParameter,
  // or a FamilyRealParameter of the carrier's family. It must not be steerable.
  Field &interpolate_relative_to(Field const &carrier,
                                 Parameter const &coefficient);

private:
  SemanticType semantic_type_;
  CheckpointPolicy checkpoint_policy_ = CheckpointPolicy::always;
  AmrPolicy amr_policy_ = AmrPolicy::conservative_cell_average;
  int components_ = 1;
  std::string family_;
  std::string interpolation_carrier_;
  std::string interpolation_coefficient_;
  bool spatial_vector_ = false;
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
  Parameter &mutable_at(std::string v) {
    mutable_at_ = std::move(v);
    return *this;
  }
  [[nodiscard]] std::string const &name() const noexcept { return name_; }
  [[nodiscard]] ParameterKind kind() const noexcept { return kind_; }
  [[nodiscard]] std::int64_t default_int() const noexcept {
    return default_int_;
  }
  [[nodiscard]] amrex::Real default_real() const noexcept {
    return default_real_;
  }
  [[nodiscard]] std::vector<amrex::Real> const &
  default_real_vector() const noexcept {
    return default_real_vector_;
  }
  [[nodiscard]] std::string const &default_semantic_type() const noexcept {
    return default_semantic_type_;
  }
  [[nodiscard]] std::string const &mutable_at_value() const noexcept {
    return mutable_at_;
  }
  [[nodiscard]] std::string const &family() const noexcept { return family_; }

protected:
  Parameter(std::string n, ParameterKind k, std::int64_t i, amrex::Real r)
      : name_(std::move(n)), kind_(k), default_int_(i), default_real_(r) {}
  std::vector<amrex::Real> &default_vector() { return default_real_vector_; }
  std::string &semantic_type_default() { return default_semantic_type_; }
  std::string &family_name() { return family_; }

private:
  std::string name_;
  ParameterKind kind_;
  std::int64_t default_int_;
  amrex::Real default_real_;
  std::vector<amrex::Real> default_real_vector_;
  std::string default_semantic_type_;
  std::string mutable_at_;
  std::string family_;
};

class IntegerParameter : public Parameter {
public:
  IntegerParameter(std::string n, std::int64_t v)
      : Parameter(std::move(n), ParameterKind::integer, v, 0.0) {}
  IntegerParameter &mutable_at(std::string v) {
    Parameter::mutable_at(std::move(v));
    return *this;
  }
};

class RealParameter : public Parameter {
public:
  RealParameter(std::string n, amrex::Real v)
      : Parameter(std::move(n), ParameterKind::real, 0, v) {}
  RealParameter &mutable_at(std::string v) {
    Parameter::mutable_at(std::move(v));
    return *this;
  }
};

template <std::size_t N> class RealVectorParameter : public Parameter {
public:
  RealVectorParameter(std::string n, std::array<amrex::Real, N> v)
      : Parameter(std::move(n), ParameterKind::real_vector, 0, 0.0) {
    default_vector().assign(v.begin(), v.end());
  }
  RealVectorParameter &mutable_at(std::string v) {
    Parameter::mutable_at(std::move(v));
    return *this;
  }
};

// Per-axis real parameter (one value per simulated coordinate axis), serialized
// as a real_vector of length AMREX_SPACEDIM and looked up as PerAxis<Real>.
class PerAxisRealParameter : public Parameter {
public:
  PerAxisRealParameter(std::string n,
                       std::array<amrex::Real, AMREX_SPACEDIM> v)
      : Parameter(std::move(n), ParameterKind::real_vector, 0, 0.0) {
    default_vector().assign(v.begin(), v.end());
  }
  PerAxisRealParameter &mutable_at(std::string v) {
    Parameter::mutable_at(std::move(v));
    return *this;
  }
};

inline Field &Field::interpolate_relative_to(Field const &carrier,
                                             Parameter const &coefficient) {
  interpolation_carrier_ = carrier.id();
  interpolation_coefficient_ = coefficient.name();
  return *this;
}

// One real value per member of the family named by Tag (ADR 0009). The case
// file supplies a non-empty ordered mapping from member name to value; every
// mapping of one family must have the same ordered keys. Omitted sibling
// parameters broadcast their scalar default across those keys. It cannot be
// steered, because that could change the member set or count.
template <typename Tag> class FamilyRealParameter : public Parameter {
public:
  static_assert(pyquokka::detail::valid_family_tag<Tag>(),
                "Family tag must define a non-null, non-empty static "
                "constexpr char const* name");
  FamilyRealParameter(std::string n, amrex::Real v)
      : Parameter(std::move(n), ParameterKind::family_real, 0, v) {
    family_name() = Tag::name;
  }
  FamilyRealParameter &mutable_at(std::string) = delete;
};

class SemanticTypeParameter : public Parameter {
public:
  explicit SemanticTypeParameter(std::string n, std::string v = {})
      : Parameter(std::move(n), ParameterKind::semantic_type, 0, 0.0) {
    semantic_type_default() = std::move(v);
  }
  [[nodiscard]] Resource resource() const { return Resource("$" + name()); }
  [[nodiscard]] Resource flux() const { return Resource("flux:$" + name()); }
  [[nodiscard]] Resource local_source() const {
    return Resource("source:$" + name());
  }
  [[nodiscard]] std::string const &default_value() const noexcept {
    return default_semantic_type();
  }
};

struct RuntimeParameterValue {
  std::string_view name;
  ParameterKind kind = ParameterKind::integer;
  std::int64_t integer = 0;
  amrex::Real real = 0.0;
  std::span<amrex::Real const> real_vector{};
  std::string_view semantic_type;
  std::string_view family;
};

using RuntimeParameterSpan = std::span<RuntimeParameterValue const>;

class ParameterLookup {
public:
  explicit ParameterLookup(RuntimeParameterSpan values) : values_(values) {}

  [[nodiscard]] std::int64_t get(IntegerParameter const &p) const {
    auto const &v = find(p.name());
    if (v.kind != ParameterKind::integer) {
      amrex::Abort("parameter kind mismatch");
    }
    return v.integer;
  }
  [[nodiscard]] amrex::Real get(RealParameter const &p) const {
    auto const &v = find(p.name());
    if (v.kind == ParameterKind::real) {
      return v.real;
    }
    if (v.kind == ParameterKind::integer) {
      return static_cast<amrex::Real>(v.integer);
    }
    amrex::Abort("parameter kind mismatch");
    return 0.0;
  }
  template <std::size_t N>
  [[nodiscard]] std::array<amrex::Real, N>
  get(RealVectorParameter<N> const &p) const {
    auto const &v = find(p.name());
    if (v.kind != ParameterKind::real_vector || v.real_vector.size() != N) {
      amrex::Abort("parameter vector mismatch");
    }
    std::array<amrex::Real, N> result{};
    std::copy_n(v.real_vector.data(), N, result.data());
    return result;
  }
  [[nodiscard]] pyquokka::PerAxis<amrex::Real>
  get(PerAxisRealParameter const &p) const {
    auto const &v = find(p.name());
    if (v.kind != ParameterKind::real_vector ||
        v.real_vector.size() != AMREX_SPACEDIM) {
      amrex::Abort("parameter vector mismatch");
    }
    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> result{};
    std::copy_n(v.real_vector.data(), AMREX_SPACEDIM, result.data());
    return pyquokka::PerAxis<amrex::Real>{result};
  }
  template <typename Tag>
  [[nodiscard]] pyquokka::FamilyValues<Tag>
  get(FamilyRealParameter<Tag> const &p) const {
    static_assert(pyquokka::detail::valid_family_tag<Tag>(),
                  "Family tag must define a non-null, non-empty static "
                  "constexpr char const* name");
    auto const &v = find(p.name());
    if (v.kind != ParameterKind::family_real || v.family != Tag::name) {
      amrex::Abort("family parameter tag or kind mismatch");
    }
    return pyquokka::detail::FamilyAccess::make<pyquokka::FamilyValues<Tag>>(
        v.real_vector);
  }
  [[nodiscard]] std::string_view get(SemanticTypeParameter const &p) const {
    auto const &v = find(p.name());
    if (v.kind != ParameterKind::semantic_type || v.semantic_type.empty()) {
      amrex::Abort("semantic type parameter mismatch");
    }
    return v.semantic_type;
  }
  [[nodiscard]] RuntimeParameterSpan view() const noexcept { return values_; }

private:
  RuntimeParameterValue const &find(std::string_view name) const {
    RuntimeParameterValue const *found = nullptr;
    for (auto const &value : values_) {
      if (value.name == name) {
        if (found != nullptr) {
          amrex::Abort("duplicate parameter");
        }
        found = &value;
      }
    }
    if (found == nullptr) {
      amrex::Abort("missing parameter");
    }
    return *found;
  }

  RuntimeParameterSpan values_;
};

} // namespace pyquokka::plugin
