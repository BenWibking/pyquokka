// ABOUTME: Views, tokens and combinators for Field families sized by the case file.
// ABOUTME: Kernels visit every member of a family; they cannot index one by integer.
#pragma once

// A family is a set of like members, such as materials, whose count is chosen
// in the case file (ADR 0008). It is named by a tag type:
//
//   struct Materials { static constexpr char const *name = "materials"; };
//
// Guarantees: `fold_family` and `fill_family_flux` visit each member exactly
// once, in ascending order. A FamilyIndex cannot be constructed, incremented
// or converted from an integer by a kernel, and it indexes only views and
// parameters with its own tag. Reads obey the declared Stencil exactly as
// CellReadView reads do (ADR 0005).
//
// Limitations: scalar member quantities only. A kernel that never calls
// `fill_family_flux` still compiles and leaves zero flux; contract auditing
// catches that. Member counts are unknown to the compiler, so member loops may
// vectorize less well than fixed-arity code. Parameter values are host memory.

#include <pyquokka/resolved_view.hpp>
#include <pyquokka/source/v1/quantity.hpp>

#include <AMReX_Array.H>
#include <AMReX_Box.H>
#include <AMReX_Extension.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

#include <span>
#include <type_traits>

namespace pyquokka {

namespace detail {
struct FamilyAccess;
} // namespace detail

// Names one member. Only the combinators below create one.
template <typename Tag> class FamilyIndex {
private:
  friend struct detail::FamilyAccess;
  AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE constexpr explicit FamilyIndex(
      int value) noexcept
      : value_(value) {}
  int value_;
};

// The member set of a family, obtained from a family view or parameter.
template <typename Tag> class Family {
private:
  friend struct detail::FamilyAccess;
  AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE constexpr explicit Family(
      int count) noexcept
      : count_(count) {}
  int count_;
};

namespace detail {
// Used by the combinators, the typed-task binder and kernel test bindings.
struct FamilyAccess {
  template <typename Tag>
  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static constexpr
      FamilyIndex<Tag>
      index(int value) noexcept {
    return FamilyIndex<Tag>(value);
  }
  template <typename Tag>
  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static constexpr int
  value(FamilyIndex<Tag> member) noexcept {
    return member.value_;
  }
  template <typename Tag>
  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static constexpr
      Family<Tag>
      family(int count) noexcept {
    return Family<Tag>(count);
  }
  template <typename Tag>
  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static constexpr int
  count(Family<Tag> family) noexcept {
    return family.count_;
  }
  template <typename View, typename... Args>
  [[nodiscard]] static View make(Args const &...args) {
    return View(args...);
  }
  template <typename View>
  AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static void
  store(View const &view, int i, int j, int k, int member,
        amrex::Real value) noexcept {
    view.array_(i, j, k, member) = value;
  }
};
} // namespace detail

// Combines one value per member: starts from T{} and adds fn(member) with +=
// for every member in ascending order. T may be a struct, so one pass can
// gather several sums; its += need not be addition (it may take a minimum).
template <typename T, typename Tag, typename Fn>
[[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE T
fold_family(Family<Tag> family, Fn const &fn) noexcept {
  static_assert(std::is_same_v<std::invoke_result_t<Fn, FamilyIndex<Tag>>, T>,
                "fold_family kernel must return the accumulated type T");
  T result{};
  int const count = detail::FamilyAccess::count(family);
  for (int member = 0; member < count; ++member) {
    result += fn(detail::FamilyAccess::index<Tag>(member));
  }
  return result;
}

// One real parameter value per member. Borrowed for one callback invocation.
template <typename Tag> class FamilyValues {
public:
  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Family<Tag>
  members() const noexcept {
    return detail::FamilyAccess::family<Tag>(count_);
  }
  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
  operator[](FamilyIndex<Tag> member) const noexcept {
    return data_[detail::FamilyAccess::value(member)];
  }

private:
  friend struct detail::FamilyAccess;
  explicit FamilyValues(std::span<amrex::Real const> values)
      : data_(values.data()), count_(static_cast<int>(values.size())) {
    if (values.empty()) {
      amrex::Abort("invalid family parameter binding");
    }
  }
  amrex::Real const *data_;
  int count_;
};

// Read view of a family Field: CellReadView with a member argument.
template <typename QuantityT, typename Tag, Stencil S = Stencil{}>
class FamilyReadView {
public:
  static_assert(QuantityT::components == 1,
                "family members must be scalar quantities");
  static_assert(S.valid_for_dimension(AMREX_SPACEDIM),
                "FamilyReadView Stencil must contain 0 on every active axis "
                "and be zero on inactive axes");

  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Family<Tag>
  members() const noexcept {
    return detail::FamilyAccess::family<Tag>(count_);
  }

  template <int di = 0, int dj = 0, int dk = 0>
  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE QuantityT
  at(LoopCell cell, FamilyIndex<Tag> member) const noexcept {
    static_assert(S.contains_cell_offset(di, dj, dk),
                  "read offset is outside the Stencil declared for this "
                  "FamilyReadView");
    return load(cell.i() + di, cell.j() + dj, cell.k() + dk, member);
  }

  template <int di = 0, int dj = 0, int dk = 0, Stencil G = Stencil{}>
  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE QuantityT
  at(GrownCell<G> cell, FamilyIndex<Tag> member) const noexcept {
    static_assert(S.contains_grown_cell_offset(G, di, dj, dk),
                  "read offset plus the GrownCell extent is outside the "
                  "Stencil declared for this FamilyReadView");
    return load(cell.i() + di, cell.j() + dj, cell.k() + dk, member);
  }

  template <int normal, Axis A>
  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE QuantityT
  neighbor(LoopFace<A> face, FamilyIndex<Tag> member) const noexcept {
    static_assert(S.contains_face_offset(static_cast<int>(A), normal),
                  "face-relative read offset is outside the Stencil declared "
                  "for this FamilyReadView");
    return load(face.i() + (A == Axis::x ? normal : 0),
                face.j() + (A == Axis::y ? normal : 0),
                face.k() + (A == Axis::z ? normal : 0), member);
  }

private:
  friend struct detail::FamilyAccess;
  explicit FamilyReadView(RealCellReadView const &view)
      : array_(view.array()), count_(view.components()) {
    if (!view.ok()) {
      amrex::Abort("invalid FamilyReadView binding");
    }
  }

  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE QuantityT
  load(int i, int j, int k, FamilyIndex<Tag> member) const noexcept {
    return QuantityAccess::make<QuantityT>(
        array_(i, j, k, detail::FamilyAccess::value(member)));
  }

  amrex::Array4<amrex::Real const> array_;
  int count_;
};

// Flux output of a family Field on faces normal to A. Written only by
// `fill_family_flux`.
template <typename QuantityT, typename Tag, Axis A> class FamilyFaceFluxView {
public:
  static_assert(QuantityT::components == 1,
                "family members must be scalar quantities");

  [[nodiscard]] amrex::Box const &region() const noexcept { return region_; }

  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Family<Tag>
  members() const noexcept {
    return detail::FamilyAccess::family<Tag>(count_);
  }

private:
  friend struct detail::FamilyAccess;
  explicit FamilyFaceFluxView(RealFaceFluxView const &view)
      : region_(view.region()), array_(view.array()),
        count_(view.components()) {
    if (!view.ok() || view.direction() != static_cast<int>(A)) {
      amrex::Abort("invalid FamilyFaceFluxView binding");
    }
  }
  amrex::Box region_;
  amrex::Array4<amrex::Real> array_;
  int count_;
};

template <typename QuantityT, typename Tag> class FamilyDirectionalFluxView {
public:
  template <Axis A>
  [[nodiscard]] FamilyFaceFluxView<QuantityT, Tag, A> axis() const {
    static_assert(static_cast<int>(A) < AMREX_SPACEDIM);
    return detail::FamilyAccess::make<FamilyFaceFluxView<QuantityT, Tag, A>>(
        views_[static_cast<int>(A)]);
  }

private:
  friend struct detail::FamilyAccess;
  explicit FamilyDirectionalFluxView(
      amrex::Array<RealFaceFluxView, AMREX_SPACEDIM> const &views)
      : views_(views) {}
  amrex::Array<RealFaceFluxView, AMREX_SPACEDIM> views_;
};

template <typename QuantityT, typename Tag, Axis A, typename Fn>
void for_each_face(FamilyFaceFluxView<QuantityT, Tag, A> const &view, Fn fn) {
  amrex::ParallelFor(view.region(),
                     [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                       fn(detail::LoopIndexAccess::face<A>(i, j, k));
                     });
}

// Stores fn(member) as the flux of every member at one face. fn must return
// FluxOf<QuantityT>, which has no default value.
template <typename QuantityT, typename Tag, Axis A, typename Fn>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
fill_family_flux(FamilyFaceFluxView<QuantityT, Tag, A> const &view,
                 LoopFace<A> face, Fn const &fn) noexcept {
  static_assert(std::is_same_v<std::invoke_result_t<Fn, FamilyIndex<Tag>>,
                               FluxOf<QuantityT>>,
                "fill_family_flux kernel must return FluxOf the member "
                "quantity");
  int const count = detail::FamilyAccess::count(view.members());
  for (int member = 0; member < count; ++member) {
    detail::FamilyAccess::store(
        view, face.i(), face.j(), face.k(), member,
        fn(detail::FamilyAccess::index<Tag>(member)).raw());
  }
}

} // namespace pyquokka
