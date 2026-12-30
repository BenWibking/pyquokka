// ABOUTME: Umbrella header for PyQuokka source interface v1 plugins.
// ABOUTME: Declares Task, Component, Plugin, and direct C++ catalog registration.
#pragma once

#include <pyquokka/generated/build_identity.hpp>
#include <pyquokka/source/v1/contracts.hpp>
#include <pyquokka/source/v1/invocations.hpp>
#include <pyquokka/source/v1/schedule.hpp>

static_assert(PYQUOKKA_SOURCE_INTERFACE_VERSION == 1,
              "this plugin source requires PyQuokka source interface v1");

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace pyquokka::plugin {
class Plugin;
} // namespace pyquokka::plugin

namespace pyquokka::runtime {
void register_compiled_plugin(plugin::Plugin (*factory)()) noexcept;
} // namespace pyquokka::runtime

namespace pyquokka::plugin {

struct ReadStencil {
  std::string resource;
  Stencil stencil;

  bool operator==(ReadStencil const &) const = default;
};

// A Field that a typed Task binds as a family, its family tag name, and the
// expected per-member component count (Q::components).
struct FamilyUse {
  std::string field;
  std::string family;
  int member_components = 1;
  std::string resource;

  bool operator==(FamilyUse const &) const = default;
};

class Task {
public:
  explicit Task(std::string id) : id_(std::move(id)) {}

  Task &reads(std::initializer_list<Resource> v) {
    for (auto const &x : v) {
      reads_.push_back(x.wire_name());
      read_stencils_.push_back(
          {x.wire_name(),
           isotropic_stencil(footprint_lower_, footprint_upper_)});
      explicit_stencil_.push_back(false);
    }
    return *this;
  }
  Task &reads(std::initializer_list<std::string_view> v) {
    for (auto x : v) {
      std::string name(x);
      reads_.push_back(name);
      read_stencils_.push_back(
          {std::move(name),
           isotropic_stencil(footprint_lower_, footprint_upper_)});
      explicit_stencil_.push_back(false);
    }
    return *this;
  }
  Task &reads(Resource const &resource, Stencil stencil) {
    reads_.push_back(resource.wire_name());
    read_stencils_.push_back({resource.wire_name(), stencil});
    explicit_stencil_.push_back(true);
    footprint_lower_ =
        std::min(footprint_lower_, stencil.min_lower(AMREX_SPACEDIM));
    footprint_upper_ =
        std::max(footprint_upper_, stencil.max_upper(AMREX_SPACEDIM));
    return *this;
  }
  // Recorded by TypedTaskBuilder, so that plan compilation can check that every
  // family Field and per-member mapping the Task uses has the same member set
  // and per-member component count (ADR 0009).
  Task &uses_family(Field const &field, int member_components,
                    std::string resource) {
    if (!field.family().empty()) {
      family_uses_.push_back(
          {field.id(), field.family(), member_components, std::move(resource)});
    }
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
  Task &footprint(int lower, int upper) {
    footprint_lower_ = lower;
    footprint_upper_ = upper;
    auto const iso = isotropic_stencil(lower, upper);
    for (std::size_t index = 0; index < read_stencils_.size(); ++index) {
      if (!explicit_stencil_[index]) {
        read_stencils_[index].stencil = iso;
      }
    }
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
  // Applied outside the stages: for half a step before them and half after.
  // Contributes Local Sources only. Split sources are autonomous (independent
  // of context.time, which is the level time at Start and end-of-step time at
  // End). The callback returns a rate, and context.dt is how long that rate
  // acts; it is negative when the runtime undoes part of a step to match ghost
  // cells to the cells beside them.
  Task &split_source() {
    integration_form_ = "split_source";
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

  [[nodiscard]] std::string const &id() const noexcept { return id_; }
  [[nodiscard]] std::string const &integration_form() const noexcept {
    return integration_form_;
  }
  [[nodiscard]] std::vector<std::string> const &reads_list() const noexcept {
    return reads_;
  }
  [[nodiscard]] std::vector<ReadStencil> const &
  read_stencils() const noexcept {
    return read_stencils_;
  }
  [[nodiscard]] std::vector<FamilyUse> const &family_uses() const noexcept {
    return family_uses_;
  }
  [[nodiscard]] std::vector<std::string> const &creates_list() const noexcept {
    return creates_;
  }
  [[nodiscard]] std::vector<std::string> const &
  flux_contributions_list() const noexcept {
    return flux_contributions_;
  }
  [[nodiscard]] std::vector<std::string> const &
  source_contributions_list() const noexcept {
    return source_contributions_;
  }
  [[nodiscard]] int footprint_lower() const noexcept {
    return footprint_lower_;
  }
  [[nodiscard]] int footprint_upper() const noexcept {
    return footprint_upper_;
  }
  [[nodiscard]] Scope scope_value() const noexcept { return scope_; }
  [[nodiscard]] bool requires_synchronized_hierarchy_value() const noexcept {
    return requires_synchronized_hierarchy_;
  }
  [[nodiscard]] bool has_timestep() const noexcept {
    return static_cast<bool>(timestep_);
  }
  [[nodiscard]] bool has_evaluate_rhs() const noexcept {
    return static_cast<bool>(evaluate_rhs_);
  }
  [[nodiscard]] bool has_diagnostic() const noexcept {
    return static_cast<bool>(diagnostic_);
  }

private:
  friend class Component;
  static void append(std::vector<std::string> &to,
                     std::initializer_list<Resource> v) {
    for (auto const &x : v) {
      to.push_back(x.wire_name());
    }
  }
  static void append(std::vector<std::string> &to,
                     std::initializer_list<std::string_view> v) {
    for (auto x : v) {
      to.emplace_back(x);
    }
  }

  std::string id_;
  std::string integration_form_;
  std::vector<std::string> reads_;
  std::vector<ReadStencil> read_stencils_;
  std::vector<bool> explicit_stencil_;
  std::vector<FamilyUse> family_uses_;
  std::vector<std::string> creates_;
  std::vector<std::string> flux_contributions_;
  std::vector<std::string> source_contributions_;
  int footprint_lower_ = 0;
  int footprint_upper_ = 0;
  Scope scope_ = Scope::level;
  bool requires_synchronized_hierarchy_ = false;
  std::function<amrex::Real(OperatorInvocation const &)> timestep_;
  std::function<int(OperatorInvocation const &)> evaluate_rhs_;
  std::function<DiagnosticResults(DiagnosticInvocation const &)> diagnostic_;
};

// Single typed registration builder: declares serialized Task reads/stencils/
// effects and binds hand-authored typed view structs in lockstep so callback
// signatures and serialized Task contracts cannot drift.
//
// A read's Stencil is a template argument. `read_field<Q, S>` records S in the
// Task contract and binds a `CellReadView<Q, S>`, so the stencil the compiler
// allocates ghosts for and the stencil the kernel's reads are checked against
// are one declaration.
template <typename QuantityT, Stencil S = Stencil{}> struct ReadBinding {
  using quantity_type = QuantityT;
  static constexpr Stencil stencil = S;
  Field field;

  [[nodiscard]] static auto bind(OperatorInvocation const &invocation,
                                 Field const &bound) {
    return detail::InvocationAccess::read_as<QuantityT, S>(invocation, bound);
  }

  explicit ReadBinding(Field f) : field(std::move(f)) {
    if (!field.family().empty() ||
        field.components() != QuantityT::components) {
      throw std::invalid_argument("typed read field component count mismatch: " +
                                  field.id());
    }
  }
};

// Binds a family Field; see `read_family` and `flux_family`.
inline void require_family(Field const &field, std::string_view name) {
  if (field.family() != name) {
    throw std::invalid_argument("field " + field.id() +
                                " is not declared with members of family " +
                                std::string(name));
  }
}

template <typename QuantityT, typename Tag, Stencil S = Stencil{}>
struct FamilyReadBinding {
  static_assert(pyquokka::detail::valid_family_tag<Tag>(),
                "Family tag must define a non-null, non-empty static "
                "constexpr char const* name");
  using quantity_type = QuantityT;
  static constexpr Stencil stencil = S;
  Field field;

  [[nodiscard]] static auto bind(OperatorInvocation const &invocation,
                                 Field const &bound) {
    return detail::InvocationAccess::read_family_as<QuantityT, Tag, S>(
        invocation, bound);
  }

  explicit FamilyReadBinding(Field f) : field(std::move(f)) {
    require_family(field, Tag::name);
    if (field.components() != QuantityT::components) {
      throw std::invalid_argument(
          "typed family read field component count mismatch: " + field.id());
    }
  }
};

namespace detail {
template <typename T> struct is_read_binding : std::false_type {};
template <typename Q, Stencil S>
struct is_read_binding<ReadBinding<Q, S>> : std::true_type {};
template <typename Q, typename Tag, Stencil S>
struct is_read_binding<FamilyReadBinding<Q, Tag, S>> : std::true_type {};
} // namespace detail

template <typename QuantityT> struct FluxBinding {
  using quantity_type = QuantityT;
  Field field;

  [[nodiscard]] static auto bind(OperatorInvocation const &invocation,
                                 Field const &bound) {
    return detail::InvocationAccess::directional_flux_as<QuantityT>(invocation,
                                                                    bound);
  }

  explicit FluxBinding(Field f) : field(std::move(f)) {
    if (!field.family().empty() ||
        field.components() != QuantityT::components) {
      throw std::invalid_argument("typed flux field component count mismatch: " +
                                  field.id());
    }
  }
};

template <typename QuantityT, typename Tag> struct FamilyFluxBinding {
  static_assert(pyquokka::detail::valid_family_tag<Tag>(),
                "Family tag must define a non-null, non-empty static "
                "constexpr char const* name");
  using quantity_type = QuantityT;
  Field field;

  [[nodiscard]] static auto bind(OperatorInvocation const &invocation,
                                 Field const &bound) {
    return detail::InvocationAccess::directional_flux_family_as<QuantityT, Tag>(
        invocation, bound);
  }

  explicit FamilyFluxBinding(Field f) : field(std::move(f)) {
    require_family(field, Tag::name);
    if (field.components() != QuantityT::components) {
      throw std::invalid_argument(
          "typed family flux field component count mismatch: " + field.id());
    }
  }
};

namespace detail {
template <typename T> struct is_flux_binding : std::false_type {};
template <typename Q> struct is_flux_binding<FluxBinding<Q>> : std::true_type {};
template <typename Q, typename Tag>
struct is_flux_binding<FamilyFluxBinding<Q, Tag>> : std::true_type {};
} // namespace detail

template <typename QuantityT> struct SourceBinding {
  using quantity_type = QuantityT;
  Field field;

  explicit SourceBinding(Field f) : field(std::move(f)) {
    if (!field.family().empty() ||
        field.components() != QuantityT::components) {
      throw std::invalid_argument(
          "typed source field component count mismatch: " + field.id());
    }
  }
};

template <typename QuantityT, Stencil S = Stencil{}>
[[nodiscard]] ReadBinding<QuantityT, S> read_field(Field field) {
  return ReadBinding<QuantityT, S>(std::move(field));
}

// `read_field` and `flux_field` for a Field declared with `members<Tag>()`.
template <typename QuantityT, typename Tag, Stencil S = Stencil{}>
[[nodiscard]] FamilyReadBinding<QuantityT, Tag, S> read_family(Field field) {
  return FamilyReadBinding<QuantityT, Tag, S>(std::move(field));
}

template <typename QuantityT, typename Tag>
[[nodiscard]] FamilyFluxBinding<QuantityT, Tag> flux_family(Field field) {
  return FamilyFluxBinding<QuantityT, Tag>(std::move(field));
}

template <typename QuantityT>
[[nodiscard]] FluxBinding<QuantityT> flux_field(Field field) {
  return FluxBinding<QuantityT>(std::move(field));
}

template <typename QuantityT>
[[nodiscard]] SourceBinding<QuantityT> source_field(Field field) {
  return SourceBinding<QuantityT>(std::move(field));
}

struct NoViews {};

namespace detail {
inline void require_matching_valid_box(std::optional<amrex::Box> &expected,
                                       amrex::Box const &actual,
                                       char const *message) {
  if (!actual.ok() || !actual.cellCentered()) {
    amrex::Abort(message);
  }
  if (!expected) {
    expected = actual;
  } else if (*expected != actual) {
    amrex::Abort(message);
  }
}

template <typename View>
[[nodiscard]] View
bind_checked_read_view(View view, std::optional<amrex::Box> &expected) {
  require_matching_valid_box(expected, view.valid_box(),
                             "typed read views must share one valid box");
  return view;
}

template <typename View>
[[nodiscard]] View
bind_checked_flux_view(View view, std::optional<amrex::Box> &expected) {
  pyquokka::for_each_axis([&](auto axis_tag) {
    constexpr pyquokka::Axis A = axis_tag.value;
    constexpr int dir = static_cast<int>(A);
    amrex::Box const region = view.template axis<A>().region();
    amrex::Box const cells = amrex::enclosedCells(region, dir);
    require_matching_valid_box(
        expected, cells, "typed flux views must match the valid box faces");
    if (region != amrex::surroundingNodes(*expected, dir)) {
      amrex::Abort("typed flux views must match the valid box faces");
    }
  });
  return view;
}

template <typename QuantityT, pyquokka::Stencil S>
[[nodiscard]] pyquokka::CellReadView<QuantityT, S>
bind_checked_read(OperatorInvocation const &invocation, Field const &field,
                  std::optional<amrex::Box> &expected) {
  return bind_checked_read_view(
      InvocationAccess::read_as<QuantityT, S>(invocation, field), expected);
}

template <typename QuantityT>
[[nodiscard]] pyquokka::DirectionalFluxView<QuantityT>
bind_checked_flux(OperatorInvocation const &invocation, Field const &field,
                  std::optional<amrex::Box> &expected) {
  return bind_checked_flux_view(
      InvocationAccess::directional_flux_as<QuantityT>(invocation, field),
      expected);
}

template <typename QuantityT>
[[nodiscard]] pyquokka::CellRateView<pyquokka::RateOf<QuantityT>>
bind_checked_source(OperatorInvocation const &invocation, Field const &field,
                    std::optional<amrex::Box> &expected) {
  auto view = InvocationAccess::source_as<QuantityT>(invocation, field);
  require_matching_valid_box(expected, view.region(),
                             "typed source views must match the valid box");
  return view;
}
} // namespace detail

template <typename ReadViews = NoViews, typename FluxViews = NoViews,
          typename SourceViews = NoViews>
class TypedTaskBuilder {
public:
  template <typename Views>
  using ViewBinder =
      std::function<Views(OperatorInvocation const &,
                          std::optional<amrex::Box> &)>;

  explicit TypedTaskBuilder(Task task, ViewBinder<ReadViews> bind_reads = {},
                            ViewBinder<FluxViews> bind_fluxes = {},
                            ViewBinder<SourceViews> bind_sources = {})
      : task_(std::move(task)), bind_reads_(std::move(bind_reads)),
        bind_fluxes_(std::move(bind_fluxes)),
        bind_sources_(std::move(bind_sources)) {}

  TypedTaskBuilder &&method_of_lines() && {
    task_.method_of_lines();
    return std::move(*this);
  }

  TypedTaskBuilder &&split_source() && {
    task_.split_source();
    return std::move(*this);
  }

  TypedTaskBuilder &&scope(Scope value) && {
    task_.scope(value);
    return std::move(*this);
  }

  template <typename NewReadViews, typename... Bindings>
  [[nodiscard]] TypedTaskBuilder<NewReadViews, FluxViews, SourceViews>
  reads(Bindings... bindings) && {
    static_assert(std::is_same_v<ReadViews, NoViews>,
                  "reads<Views>(...) may only be declared once per task");
    static_assert((detail::is_read_binding<Bindings>::value && ...),
                  "reads<Views>(...) takes read_field<Q, S>(field) or "
                  "read_family<Q, Tag, S>(field) bindings");
    Task updated = std::move(task_);
    (updated.reads(bindings.field.resource(), Bindings::stencil), ...);
    (updated.uses_family(bindings.field, Bindings::quantity_type::components,
                         bindings.field.resource().wire_name()),
     ...);
    auto field_tuple = std::make_tuple(std::move(bindings.field)...);
    ViewBinder<NewReadViews> binder =
        [fields = std::move(field_tuple)](
            OperatorInvocation const &invocation,
            std::optional<amrex::Box> &expected_valid_box) -> NewReadViews {
      return std::apply(
          [&](auto const &...bound_fields) -> NewReadViews {
            return NewReadViews{detail::bind_checked_read_view(
                Bindings::bind(invocation, bound_fields),
                expected_valid_box)...};
          },
          fields);
    };
    return TypedTaskBuilder<NewReadViews, FluxViews, SourceViews>(
        std::move(updated), std::move(binder), std::move(bind_fluxes_),
        std::move(bind_sources_));
  }

  template <typename NewFluxViews, typename... Bindings>
  [[nodiscard]] TypedTaskBuilder<ReadViews, NewFluxViews, SourceViews>
  contributes_flux(Bindings... bindings) && {
    static_assert((detail::is_flux_binding<Bindings>::value && ...),
                  "contributes_flux<Views>(...) takes flux_field<Q>(field) or "
                  "flux_family<Q, Tag>(field) bindings");
    static_assert(
        std::is_same_v<FluxViews, NoViews>,
        "contributes_flux<Views>(...) may only be declared once per task");
    Task updated = std::move(task_);
    (updated.contributes_flux({bindings.field.flux()}), ...);
    (updated.uses_family(bindings.field, Bindings::quantity_type::components,
                         bindings.field.flux().wire_name()),
     ...);
    auto field_tuple = std::make_tuple(std::move(bindings.field)...);
    ViewBinder<NewFluxViews> binder =
        [fields = std::move(field_tuple)](
            OperatorInvocation const &invocation,
            std::optional<amrex::Box> &expected_valid_box) -> NewFluxViews {
      return std::apply(
          [&](auto const &...bound_fields) -> NewFluxViews {
            return NewFluxViews{detail::bind_checked_flux_view(
                Bindings::bind(invocation, bound_fields),
                expected_valid_box)...};
          },
          fields);
    };
    return TypedTaskBuilder<ReadViews, NewFluxViews, SourceViews>(
        std::move(updated), std::move(bind_reads_), std::move(binder),
        std::move(bind_sources_));
  }

  template <typename NewSourceViews, typename... Qs>
  [[nodiscard]] TypedTaskBuilder<ReadViews, FluxViews, NewSourceViews>
  contributes_source(SourceBinding<Qs>... bindings) && {
    static_assert(
        std::is_same_v<SourceViews, NoViews>,
        "contributes_source<Views>(...) may only be declared once per task");
    Task updated = std::move(task_);
    (updated.contributes_source({bindings.field.local_source()}), ...);
    auto field_tuple = std::make_tuple(std::move(bindings.field)...);
    ViewBinder<NewSourceViews> binder =
        [fields = std::move(field_tuple)](
            OperatorInvocation const &invocation,
            std::optional<amrex::Box> &expected_valid_box) -> NewSourceViews {
      return std::apply(
          [&](auto const &...bound_fields) -> NewSourceViews {
            return NewSourceViews{detail::bind_checked_source<Qs>(
                invocation, bound_fields, expected_valid_box)...};
          },
          fields);
    };
    return TypedTaskBuilder<ReadViews, FluxViews, NewSourceViews>(
        std::move(updated), std::move(bind_reads_), std::move(bind_fluxes_),
        std::move(binder));
  }

  template <typename Fn> TypedTaskBuilder &&timestep(Fn &&fn) && {
    if constexpr (std::is_same_v<ReadViews, NoViews>) {
      task_.timestep([callback = std::forward<Fn>(fn)](
                         OperatorInvocation const &invocation) -> amrex::Real {
        return callback(invocation.context(), invocation.parameters());
      });
    } else {
      auto binder = bind_reads_;
      task_.timestep([callback = std::forward<Fn>(fn),
                      binder = std::move(binder)](
                         OperatorInvocation const &invocation) -> amrex::Real {
        std::optional<amrex::Box> expected_valid_box;
        ReadViews const views = binder(invocation, expected_valid_box);
        return callback(invocation.context(), invocation.parameters(), views);
      });
    }
    return std::move(*this);
  }

  template <typename Fn> TypedTaskBuilder &&evaluate_rhs(Fn &&fn) && {
    auto r_binder = bind_reads_;
    auto f_binder = bind_fluxes_;
    auto s_binder = bind_sources_;
    task_.evaluate_rhs([callback = std::forward<Fn>(fn),
                        r_binder = std::move(r_binder),
                        f_binder = std::move(f_binder),
                        s_binder = std::move(s_binder)](
                           OperatorInvocation const &invocation) -> int {
      constexpr bool has_reads = !std::is_same_v<ReadViews, NoViews>;
      constexpr bool has_fluxes = !std::is_same_v<FluxViews, NoViews>;
      constexpr bool has_sources = !std::is_same_v<SourceViews, NoViews>;
      std::optional<amrex::Box> expected_valid_box;
      if constexpr (has_reads && has_fluxes && has_sources) {
        auto const reads = r_binder(invocation, expected_valid_box);
        auto const fluxes = f_binder(invocation, expected_valid_box);
        auto const sources = s_binder(invocation, expected_valid_box);
        return callback(invocation.context(), invocation.parameters(), reads,
                        fluxes, sources);
      } else if constexpr (has_reads && has_fluxes) {
        auto const reads = r_binder(invocation, expected_valid_box);
        auto const fluxes = f_binder(invocation, expected_valid_box);
        return callback(invocation.context(), invocation.parameters(), reads,
                        fluxes);
      } else if constexpr (has_reads && has_sources) {
        auto const reads = r_binder(invocation, expected_valid_box);
        auto const sources = s_binder(invocation, expected_valid_box);
        return callback(invocation.context(), invocation.parameters(), reads,
                        sources);
      } else if constexpr (has_fluxes && has_sources) {
        auto const fluxes = f_binder(invocation, expected_valid_box);
        auto const sources = s_binder(invocation, expected_valid_box);
        return callback(invocation.context(), invocation.parameters(), fluxes,
                        sources);
      } else if constexpr (has_reads) {
        auto const reads = r_binder(invocation, expected_valid_box);
        return callback(invocation.context(), invocation.parameters(), reads);
      } else if constexpr (has_fluxes) {
        auto const fluxes = f_binder(invocation, expected_valid_box);
        return callback(invocation.context(), invocation.parameters(), fluxes);
      } else if constexpr (has_sources) {
        auto const sources = s_binder(invocation, expected_valid_box);
        return callback(invocation.context(), invocation.parameters(), sources);
      } else {
        return callback(invocation.context(), invocation.parameters());
      }
    });
    return std::move(*this);
  }

  [[nodiscard]] Task build() && { return std::move(task_); }
  operator Task() && { return std::move(task_); }

private:
  Task task_;
  ViewBinder<ReadViews> bind_reads_;
  ViewBinder<FluxViews> bind_fluxes_;
  ViewBinder<SourceViews> bind_sources_;
};

[[nodiscard]] inline TypedTaskBuilder<> typed_task(std::string id) {
  return TypedTaskBuilder<>(Task(std::move(id)));
}

class Component {
public:
  struct ExposedField {
    std::string name;
    std::string semantic_type_id;
  };

  static Component operator_component(std::string id) {
    return Component(ComponentKind::operator_component, std::move(id));
  }
  static Component integrator_component(
      std::string id,
      std::function<void(IntegratorContext const &, ScheduleBuilder &)>
          expand) {
    Component result(ComponentKind::integrator, std::move(id));
    result.integrator_expansion_ = std::move(expand);
    return result;
  }
  static Component diagnostic_component(std::string id,
                                        DiagnosticDefinition definition) {
    Component result(ComponentKind::diagnostic, std::move(id));
    result.diagnostic_result_names_ = std::move(definition.result_names_);
    result.diagnostic_state_size_ = definition.state_size_;
    result.diagnostic_initialize_state_ =
        std::move(definition.initialize_state_);
    return result;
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
    for (auto const &x : v) {
      provides_.push_back(x.wire_name());
    }
    return *this;
  }
  Component &provides(std::initializer_list<std::string_view> v) {
    append(provides_, v);
    return *this;
  }
  Component &requirements(std::initializer_list<Capability> v) {
    for (auto const &x : v) {
      requirements_.push_back(x.wire_name());
    }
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

  [[nodiscard]] ComponentKind kind() const noexcept { return kind_; }
  [[nodiscard]] std::string const &id() const noexcept { return id_; }
  [[nodiscard]] std::vector<SemanticType> const &
  semantic_types() const noexcept {
    return semantic_types_;
  }
  [[nodiscard]] std::vector<Field> const &fields() const noexcept {
    return fields_;
  }
  [[nodiscard]] std::vector<std::string> const &owns() const noexcept {
    return owns_;
  }
  [[nodiscard]] std::vector<std::string> const &provides_list() const noexcept {
    return provides_;
  }
  [[nodiscard]] std::vector<std::string> const &
  requirements_list() const noexcept {
    return requirements_;
  }
  [[nodiscard]] std::vector<Task> const &tasks() const noexcept {
    return tasks_;
  }
  [[nodiscard]] std::vector<Parameter> const &parameters() const noexcept {
    return parameters_;
  }
  [[nodiscard]] std::vector<ExposedField> const &
  exposed_fields() const noexcept {
    return exposed_fields_;
  }
  [[nodiscard]] std::vector<std::string> const &
  diagnostic_result_names() const noexcept {
    return diagnostic_result_names_;
  }
  [[nodiscard]] std::size_t diagnostic_state_size() const noexcept {
    return diagnostic_state_size_;
  }
  [[nodiscard]] bool has_diagnostic_initializer() const noexcept {
    return static_cast<bool>(diagnostic_initialize_state_);
  }
  [[nodiscard]] bool has_integrator_expansion() const noexcept {
    return static_cast<bool>(integrator_expansion_);
  }

  [[nodiscard]] Task const *find_task(std::string_view task_id) const noexcept {
    Task const *found = nullptr;
    for (auto const &task : tasks_) {
      if (task.id_ == task_id) {
        if (found != nullptr) {
          return nullptr;
        }
        found = &task;
      }
    }
    return found;
  }

  [[nodiscard]] bool has_diagnostic_callback() const noexcept {
    std::size_t count = 0;
    for (auto const &task : tasks_) {
      if (task.diagnostic_) {
        ++count;
      }
    }
    return count == 1;
  }

  [[nodiscard]] amrex::Real
  invoke_timestep(std::span<NamedCellReadView const> reads, TaskContext context,
                  RuntimeParameterSpan parameters) const {
    try {
      auto const &task = operator_task(context);
      if (!task.timestep_) {
        amrex::Abort("missing timestep callback");
      }
      return task.timestep_(
          OperatorInvocation(reads, {}, {}, context, parameters));
    } catch (std::exception const &error) {
      amrex::Abort(std::string("plugin timestep callback failed: ") +
                   error.what());
    } catch (...) {
      amrex::Abort("plugin timestep callback failed with an unknown exception");
    }
    return -1.0;
  }

  [[nodiscard]] int invoke_rhs(std::span<NamedCellReadView const> reads,
                               std::span<NamedFaceFluxView const> fluxes,
                               std::span<NamedCellSourceView const> sources,
                               TaskContext context,
                               RuntimeParameterSpan parameters) const {
    try {
      auto const &task = operator_task(context);
      if (!task.evaluate_rhs_) {
        amrex::Abort("missing right-hand-side callback");
      }
      return task.evaluate_rhs_(
          OperatorInvocation(reads, fluxes, sources, context, parameters));
    } catch (std::exception const &error) {
      amrex::Abort(std::string("plugin right-hand-side callback failed: ") +
                   error.what());
    } catch (...) {
      amrex::Abort(
          "plugin right-hand-side callback failed with an unknown exception");
    }
    return 1;
  }

  void initialize_diagnostic_state(RuntimeParameterSpan parameters,
                                   std::span<std::byte> state) const {
    try {
      if (state.size() != diagnostic_state_size_) {
        amrex::Abort("diagnostic state size mismatch");
      }
      if (diagnostic_initialize_state_) {
        diagnostic_initialize_state_(parameters, state);
      }
    } catch (std::exception const &error) {
      amrex::Abort(
          std::string("plugin diagnostic initialization callback failed: ") +
          error.what());
    } catch (...) {
      amrex::Abort("plugin diagnostic initialization callback failed with an "
                   "unknown exception");
    }
  }

  [[nodiscard]] std::map<std::string, amrex::Real>
  invoke_diagnostic(DiagnosticHierarchy const &hierarchy,
                    RuntimeParameterSpan parameters,
                    std::span<std::byte> state) const {
    try {
      Task const *selected = nullptr;
      for (auto const &task : tasks_) {
        if (task.diagnostic_) {
          if (selected != nullptr) {
            amrex::Abort("multiple diagnostic callbacks");
          }
          selected = &task;
        }
      }
      if (selected == nullptr) {
        amrex::Abort("missing diagnostic callback");
      }
      if (state.size() != diagnostic_state_size_) {
        amrex::Abort("diagnostic state size mismatch");
      }
      std::vector<std::byte> next_state(state.begin(), state.end());
      auto const values = selected->diagnostic_(
          DiagnosticInvocation(hierarchy, parameters, next_state));
      if (values.entries().size() != diagnostic_result_names_.size()) {
        amrex::Abort("diagnostic returned the wrong result count");
      }
      std::map<std::string, amrex::Real> named;
      for (auto const &[name, value] : values.entries()) {
        if (std::find(diagnostic_result_names_.begin(),
                      diagnostic_result_names_.end(),
                      name) == diagnostic_result_names_.end()) {
          amrex::Abort("diagnostic returned an unknown result");
        }
        if (!named.emplace(name, value.value()).second) {
          amrex::Abort("diagnostic returned a duplicate result");
        }
      }
      if (named.size() != diagnostic_result_names_.size()) {
        amrex::Abort("diagnostic omitted a result");
      }
      std::copy(next_state.begin(), next_state.end(), state.begin());
      return named;
    } catch (std::exception const &error) {
      amrex::Abort(
          std::string("plugin diagnostic evaluation callback failed: ") +
          error.what());
    } catch (...) {
      amrex::Abort("plugin diagnostic evaluation callback failed with an "
                   "unknown exception");
    }
    return {};
  }

  [[nodiscard]] std::vector<ScheduleNode>
  expand_integrator(int max_level, int refinement_ratio,
                    bool subcycling,
                    bool split_sources = false) const {
    if (!integrator_expansion_) {
      throw std::invalid_argument("missing integrator expansion");
    }
    std::vector<ScheduleNode> nodes;
    IntegratorContext const context(max_level, refinement_ratio, subcycling,
                                    split_sources);
    ScheduleBuilder schedule(nodes, context);
    integrator_expansion_(context, schedule);
    return nodes;
  }

private:
  Component(ComponentKind kind, std::string id)
      : kind_(kind), id_(std::move(id)) {}

  static void append(std::vector<std::string> &to,
                     std::initializer_list<std::string_view> v) {
    for (auto x : v) {
      to.emplace_back(x);
    }
  }

  Task const &operator_task(TaskContext const &context) const {
    if (context.task_id.empty()) {
      amrex::Abort("missing task id");
    }
    Task const *found = nullptr;
    for (auto const &task : tasks_) {
      if (task.id_ == context.task_id) {
        if (found != nullptr) {
          amrex::Abort("duplicate task id");
        }
        found = &task;
      }
    }
    if (found == nullptr) {
      amrex::Abort("unknown task id");
    }
    return *found;
  }

  ComponentKind kind_;
  std::string id_;
  std::function<void(IntegratorContext const &, ScheduleBuilder &)>
      integrator_expansion_;
  std::vector<std::string> diagnostic_result_names_;
  std::size_t diagnostic_state_size_ = 0;
  std::function<void(RuntimeParameterSpan, std::span<std::byte>)>
      diagnostic_initialize_state_;
  std::vector<SemanticType> semantic_types_;
  std::vector<Field> fields_;
  std::vector<std::string> owns_;
  std::vector<std::string> provides_;
  std::vector<std::string> requirements_;
  std::vector<Task> tasks_;
  std::vector<Parameter> parameters_;
  std::vector<ExposedField> exposed_fields_;
};

class Plugin {
public:
  Plugin(std::string id, std::string version)
      : id_(std::move(id)), version_(std::move(version)) {}

  Component &add(Component component) {
    components_.push_back(std::move(component));
    return components_.back();
  }
  [[nodiscard]] std::string const &id() const noexcept { return id_; }
  [[nodiscard]] std::string const &version() const noexcept { return version_; }
  [[nodiscard]] std::vector<Component> const &components() const noexcept {
    return components_;
  }

private:
  std::string id_;
  std::string version_;
  std::vector<Component> components_;
};

} // namespace pyquokka::plugin

#define PYQUOKKA_COMPILED_PLUGIN(FACTORY)                                      \
  namespace {                                                                  \
  struct PyQuokkaCompiledPluginRegistrar {                                     \
    PyQuokkaCompiledPluginRegistrar() {                                        \
      ::pyquokka::runtime::register_compiled_plugin(&(FACTORY));               \
    }                                                                          \
  };                                                                           \
  PyQuokkaCompiledPluginRegistrar const pyquokka_compiled_plugin_registrar{};  \
  }
