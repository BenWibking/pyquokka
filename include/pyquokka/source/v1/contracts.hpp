// ABOUTME: Declares source-plugin v1 contract builders and typed parameters.
// ABOUTME: Reuses pyquokka::Centering and pyquokka::Persistence with no MultiFab deps.
#pragma once

#include <AMReX.H>
#include <AMReX_REAL.H>

#include <pyquokka/contracts.hpp>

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

using pyquokka::Centering;
using pyquokka::Persistence;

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
  [[nodiscard]] std::string const &scalar_type_value() const noexcept {
    return scalar_type_;
  }
  [[nodiscard]] std::vector<int> const &shape_value() const noexcept {
    return shape_;
  }
  [[nodiscard]] std::string const &dimensions_value() const noexcept {
    return dimensions_;
  }
  [[nodiscard]] Centering centering_value() const noexcept {
    return centering_;
  }
  [[nodiscard]] std::string const &sampling_value() const noexcept {
    return sampling_;
  }
  [[nodiscard]] Persistence persistence_value() const noexcept {
    return persistence_;
  }
  [[nodiscard]] std::string const &conservation_role_value() const noexcept {
    return conservation_role_;
  }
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
  std::string id_;
  std::string scalar_type_ = "float64";
  std::string dimensions_;
  std::string sampling_;
  std::string conservation_role_ = "none";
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
  [[nodiscard]] std::string const &wire_name() const noexcept {
    return wire_name_;
  }

private:
  explicit Capability(std::string v) : wire_name_(std::move(v)) {}
  std::string wire_name_;
};

class Field {
public:
  explicit Field(std::string id) : semantic_type_(std::move(id)) {
    semantic_type_.persistence(Persistence::checkpointed);
  }
  [[nodiscard]] std::string const &id() const noexcept {
    return semantic_type_.id();
  }
  [[nodiscard]] SemanticType const &semantic_type() const noexcept {
    return semantic_type_;
  }
  [[nodiscard]] int components() const noexcept { return components_; }
  [[nodiscard]] std::string const &checkpoint_policy_value() const noexcept {
    return checkpoint_policy_;
  }
  [[nodiscard]] std::string const &transfer_policy_value() const noexcept {
    return transfer_policy_;
  }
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
  SemanticType semantic_type_;
  std::string checkpoint_policy_ = "always";
  std::string transfer_policy_ = "conservative_cell_average";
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

protected:
  Parameter(std::string n, ParameterKind k, std::int64_t i, amrex::Real r)
      : name_(std::move(n)), kind_(k), default_int_(i), default_real_(r) {}
  std::vector<amrex::Real> &default_vector() { return default_real_vector_; }
  std::string &semantic_type_default() { return default_semantic_type_; }

private:
  std::string name_;
  ParameterKind kind_;
  std::int64_t default_int_;
  amrex::Real default_real_;
  std::vector<amrex::Real> default_real_vector_;
  std::string default_semantic_type_;
  std::string mutable_at_;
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
