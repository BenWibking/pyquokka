// ABOUTME: Views, tokens and combinators for Field families sized by the case file.
// ABOUTME: Kernels visit every member of a family; they cannot index one by integer.
#pragma once

// A family is a set of like members, such as materials, whose count and names
// are chosen in the case file (ADR 0009). It is named by a tag type:
//
//   struct Materials { static constexpr char const *name = "materials"; };
//
// Guarantees: `fold_family`, `fill_family_flux`, and `derive_family_cells`
// visit each member exactly once, in ascending order. A FamilyIndex or Family
// cannot be constructed, incremented or converted from an integer by a kernel,
// and it indexes only views and parameters with its own tag. Family views,
// FamilyValues, and FamilyCellScratch have private constructors accessible
// only through detail::FamilyAccess. Reads obey the declared Stencil exactly
// as CellReadView reads do (ADR 0005, ADR 0007).
//
// Limitations: v1 C++ family views and FamilyCellScratch support scalar member
// quantities only (Q::components == 1). A kernel that never calls
// `fill_family_flux` still compiles and leaves zero flux; contract auditing
// catches that. Member counts are unknown to the compiler, so member loops may
// vectorize less well than fixed-arity code. Parameter values are host memory.

#include <pyquokka/resolved_view.hpp>
#include <pyquokka/source/v1/quantity.hpp>

#include <AMReX_Array.H>
#include <AMReX_Box.H>
#include <AMReX_Extension.H>
#include <AMReX_FArrayBox.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>
#include <AMReX_Reduce.H>
#include <AMReX_Tuple.H>

#include <cstddef>
#include <span>
#include <type_traits>
#include <utility>

namespace pyquokka {

namespace detail {
struct FamilyAccess;

template <typename Tag, typename = void>
struct has_family_tag_name : std::false_type {};

template <typename Tag>
struct has_family_tag_name<
    Tag, std::enable_if_t<std::is_convertible_v<decltype(Tag::name),
                                                char const *>>>
    : std::true_type {};

template <typename Tag> [[nodiscard]] constexpr bool valid_family_tag() {
  if constexpr (!has_family_tag_name<Tag>::value) {
    return false;
  } else {
    constexpr char const *name = Tag::name;
    return name != nullptr && name[0] != '\0';
  }
}
} // namespace detail

// Names one member. Only the combinators below create one.
template <typename Tag> class FamilyIndex {
  static_assert(detail::valid_family_tag<Tag>(),
                "Family tag must define a non-null, non-empty static "
                "constexpr char const* name");

private:
  friend struct detail::FamilyAccess;
  AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE constexpr explicit FamilyIndex(
      int value) noexcept
      : value_(value) {}
  int value_;
};

// The member set of a family, obtained from a family view or parameter.
template <typename Tag> class Family {
  static_assert(detail::valid_family_tag<Tag>(),
                "Family tag must define a non-null, non-empty static "
                "constexpr char const* name");

private:
  friend struct detail::FamilyAccess;
  AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE constexpr explicit Family(
      int count) noexcept
      : count_(count) {}
  int count_;
};

template <Stencil G, typename Tag, typename... QuantityTs>
class FamilyCellScratch;

namespace detail {
// Used by the combinators, the typed-task binder, ParameterLookup,
// FamilyCellScratch, and kernel test bindings.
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
  template <Stencil G, typename Tag, typename... QuantityTs>
  [[nodiscard]] static FamilyCellScratch<G, Tag, QuantityTs...>
  make_scratch(amrex::Box const &box, int member_count) {
    return FamilyCellScratch<G, Tag, QuantityTs...>(box, member_count);
  }
  template <Stencil G, typename Tag, typename... QuantityTs>
  [[nodiscard]] static amrex::Array4<amrex::Real>
  scratch_array(FamilyCellScratch<G, Tag, QuantityTs...> &scratch) noexcept {
    return scratch.data_.array();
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
  static_assert(detail::valid_family_tag<Tag>(),
                "Family tag must define a non-null, non-empty static "
                "constexpr char const* name");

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
  static_assert(detail::valid_family_tag<Tag>(),
                "Family tag must define a non-null, non-empty static "
                "constexpr char const* name");
  static_assert(QuantityT::components == 1,
                "family members must be scalar quantities");
  static_assert(S.valid_for_dimension(AMREX_SPACEDIM),
                "FamilyReadView Stencil must contain 0 on every active axis "
                "and be zero on inactive axes");

  using quantity_type = QuantityT;
  using tag_type = Tag;
  static constexpr Stencil stencil = S;

  [[nodiscard]] amrex::Box const &region() const noexcept { return region_; }

  [[nodiscard]] amrex::Box valid_box() const noexcept { return valid_box(S); }

  [[nodiscard]] amrex::Box valid_box(Stencil const &s) const noexcept {
    auto const widths = s.ghost_axes(AMREX_SPACEDIM);
    return amrex::grow(
        region_,
        -amrex::IntVect(AMREX_D_DECL(widths[0], widths[1], widths[2])));
  }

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

  template <Axis A, int offset>
  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE QuantityT
  along(LoopCell cell, FamilyIndex<Tag> member) const noexcept {
    static_assert(static_cast<std::size_t>(A) < AMREX_SPACEDIM,
                  "FamilyReadView::along<A, offset> needs a simulated axis");
    return at<(A == Axis::x ? offset : 0), (A == Axis::y ? offset : 0),
              (A == Axis::z ? offset : 0)>(cell, member);
  }

  template <Axis A, int offset, Stencil G>
  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE QuantityT
  along(GrownCell<G> cell, FamilyIndex<Tag> member) const noexcept {
    static_assert(static_cast<std::size_t>(A) < AMREX_SPACEDIM,
                  "FamilyReadView::along<A, offset> needs a simulated axis");
    return at<(A == Axis::x ? offset : 0), (A == Axis::y ? offset : 0),
              (A == Axis::z ? offset : 0)>(cell, member);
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
      : region_(view.region()), array_(view.array()),
        count_(view.components()) {
    if (!view.ok()) {
      amrex::Abort("invalid FamilyReadView binding");
    }
  }

  // For FamilyCellScratch whose box and member count are valid by construction.
  FamilyReadView(amrex::Box const &region,
                 amrex::Array4<amrex::Real const> const &array,
                 int count) noexcept
      : region_(region), array_(array), count_(count) {}

  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE QuantityT
  load(int i, int j, int k, FamilyIndex<Tag> member) const noexcept {
    return QuantityAccess::make<QuantityT>(
        array_(i, j, k, detail::FamilyAccess::value(member)));
  }

  amrex::Box region_;
  amrex::Array4<amrex::Real const> array_;
  int count_;
};

// Flux output of a family Field on faces normal to A. Written only by
// `fill_family_flux`.
template <typename QuantityT, typename Tag, Axis A> class FamilyFaceFluxView {
public:
  static_assert(detail::valid_family_tag<Tag>(),
                "Family tag must define a non-null, non-empty static "
                "constexpr char const* name");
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
  static_assert(detail::valid_family_tag<Tag>(),
                "Family tag must define a non-null, non-empty static "
                "constexpr char const* name");
  static_assert(QuantityT::components == 1,
                "family members must be scalar quantities");

  using quantity_type = QuantityT;
  using tag_type = Tag;
  using flux_type = FluxOf<QuantityT>;

  template <Axis A>
  [[nodiscard]] FamilyFaceFluxView<QuantityT, Tag, A> const &
  axis() const noexcept {
    static_assert(static_cast<std::size_t>(A) < AMREX_SPACEDIM);
    if constexpr (A == Axis::x) {
      return x_;
    }
#if AMREX_SPACEDIM >= 2
    else if constexpr (A == Axis::y) {
      return y_;
    }
#endif
#if AMREX_SPACEDIM >= 3
    else if constexpr (A == Axis::z) {
      return z_;
    }
#endif
  }

private:
  friend struct detail::FamilyAccess;
  explicit FamilyDirectionalFluxView(
      amrex::Array<RealFaceFluxView, AMREX_SPACEDIM> const &views)
      : x_(detail::FamilyAccess::make<FamilyFaceFluxView<QuantityT, Tag, Axis::x>>(
            views[0]))
#if AMREX_SPACEDIM >= 2
        ,
        y_(detail::FamilyAccess::make<FamilyFaceFluxView<QuantityT, Tag, Axis::y>>(
            views[1]))
#endif
#if AMREX_SPACEDIM >= 3
        ,
        z_(detail::FamilyAccess::make<FamilyFaceFluxView<QuantityT, Tag, Axis::z>>(
            views[2]))
#endif
  {
  }

  FamilyFaceFluxView<QuantityT, Tag, Axis::x> x_;
#if AMREX_SPACEDIM >= 2
  FamilyFaceFluxView<QuantityT, Tag, Axis::y> y_;
#endif
#if AMREX_SPACEDIM >= 3
  FamilyFaceFluxView<QuantityT, Tag, Axis::z> z_;
#endif
};

// Bounded loop combinators anchored by family views (ADR 0009 decision 2).
template <typename QuantityT, typename Tag, Stencil S, typename Fn>
void for_each_cell(FamilyReadView<QuantityT, Tag, S> const &view, Fn fn) {
  auto const valid = view.valid_box();
  if (!valid.ok()) {
    amrex::Abort("invalid cell-loop valid box");
  }
  amrex::ParallelFor(valid,
                     [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                       fn(detail::LoopIndexAccess::cell(i, j, k));
                     });
}

template <typename QuantityT, typename Tag, Axis A, typename Fn>
void for_each_face(FamilyFaceFluxView<QuantityT, Tag, A> const &view, Fn fn) {
  amrex::ParallelFor(view.region(),
                     [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                       fn(detail::LoopIndexAccess::face<A>(i, j, k));
                     });
}

template <typename ReduceOp, typename QuantityT, typename Tag, Stencil S,
          typename Fn>
[[nodiscard]] auto reduce_cells(FamilyReadView<QuantityT, Tag, S> const &view,
                                Fn fn) {
  using ResultT = std::invoke_result_t<Fn, LoopCell>;
  auto const valid = view.valid_box();
  if (!valid.ok()) {
    amrex::Abort("invalid cell-reduction valid box");
  }
  amrex::ReduceOps<ReduceOp> reduce_ops;
  amrex::ReduceData<ResultT> reduce_data(reduce_ops);
  reduce_ops.eval(valid, reduce_data,
                  [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                      -> amrex::GpuTuple<ResultT> {
                    return {fn(detail::LoopIndexAccess::cell(i, j, k))};
                  });
  return amrex::get<0>(reduce_data.value());
}

// Fixed-arity CellScratch anchored by a FamilyReadView (ADR 0009 decision 2).
template <Stencil G, typename... QuantityTs, typename AnchorT, typename Tag,
          Stencil S, typename Fn>
[[nodiscard]] CellScratch<G, QuantityTs...>
derive_cells(FamilyReadView<AnchorT, Tag, S> const &view, Fn fn) {
  using ResultT = std::invoke_result_t<Fn, GrownCell<G>>;
  constexpr bool bare_result =
      sizeof...(QuantityTs) == 1 &&
      (std::is_same_v<ResultT, QuantityTs> && ...);
  static_assert(
      bare_result || std::is_same_v<ResultT, amrex::GpuTuple<QuantityTs...>>,
      "derive_cells kernel must return amrex::GpuTuple of the scratch "
      "quantities, in order");

  auto const update = view.valid_box();
  if (!update.ok()) {
    amrex::Abort("invalid scratch update box");
  }
  constexpr auto scratch_widths = G.ghost_axes(AMREX_SPACEDIM);
  constexpr auto view_widths = S.ghost_axes(AMREX_SPACEDIM);
  auto const grown = amrex::grow(
      view.region(),
      amrex::IntVect(AMREX_D_DECL(scratch_widths[0] - view_widths[0],
                                  scratch_widths[1] - view_widths[1],
                                  scratch_widths[2] - view_widths[2])));
  auto scratch = detail::ScratchAccess::make<G, QuantityTs...>(grown);
  auto const array = detail::ScratchAccess::array(scratch);
  amrex::ParallelFor(
      grown, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        auto const values = fn(detail::LoopIndexAccess::grown<G>(i, j, k));
        if constexpr (bare_result) {
          detail::store_scratch(array, i, j, k, 0, values);
        } else {
          detail::store_scratch_tuple(
              array, i, j, k, values,
              std::index_sequence_for<QuantityTs...>{});
        }
      });
  return scratch;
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

namespace detail {
template <typename... QuantityTs, std::size_t... Index>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
store_family_scratch_tuple(amrex::Array4<amrex::Real> const &array, int i,
                           int j, int k, int member, int member_count,
                           amrex::GpuTuple<QuantityTs...> const &values,
                           std::index_sequence<Index...>) noexcept {
  ((array(i, j, k, static_cast<int>(Index) * member_count + member) =
        amrex::get<Index>(values).raw()),
   ...);
}
} // namespace detail

// Plugin-private per-member scratch filled by `derive_family_cells<G, Q...>`:
// one scalar value of each quantity Q for every cell of the update box grown
// by Stencil G and every member of family Tag (ADR 0009 decision 5).
//
// Layout: quantity-major, member-major within each quantity (component
// q_index * member_count + member), so `view<Q>()` hands out a contiguous
// FamilyReadView<Q, Tag, G> with no copy.
template <Stencil G, typename Tag, typename... QuantityTs>
class FamilyCellScratch {
public:
  static_assert(detail::valid_family_tag<Tag>(),
                "Family tag must define a non-null, non-empty static "
                "constexpr char const* name");
  static_assert(
      G.valid_for_dimension(AMREX_SPACEDIM),
      "FamilyCellScratch Stencil must contain 0 on every active axis and be "
      "zero on inactive axes");
  static_assert(sizeof...(QuantityTs) >= 1,
                "FamilyCellScratch needs at least one quantity");
  static_assert(((QuantityTs::components == 1) && ...),
                "FamilyCellScratch members must be scalar quantities");

private:
  template <typename Q>
  static constexpr int count =
      (static_cast<int>(std::is_same_v<Q, QuantityTs>) + ...);

public:
  static_assert(((count<QuantityTs> == 1) && ...),
                "FamilyCellScratch quantities must have distinct types");

  static constexpr Stencil extent = G;
  using tag_type = Tag;

  FamilyCellScratch(FamilyCellScratch &&) noexcept = default;
  FamilyCellScratch &operator=(FamilyCellScratch &&) noexcept = default;
  FamilyCellScratch(FamilyCellScratch const &) = delete;
  FamilyCellScratch &operator=(FamilyCellScratch const &) = delete;

  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Family<Tag>
  members() const noexcept {
    return detail::FamilyAccess::family<Tag>(member_count_);
  }

  template <typename Q>
  [[nodiscard]] FamilyReadView<Q, Tag, G> view() const & {
    static_assert(
        count<Q> == 1,
        "FamilyCellScratch::view<Q> needs a quantity stored in this scratch");
    int const offset = static_cast<int>(index_of<Q>()) * member_count_;
    return detail::FamilyAccess::make<FamilyReadView<Q, Tag, G>>(
        data_.box(), data_.const_array(offset), member_count_);
  }

  template <typename Q> void view() const && = delete;

private:
  friend struct detail::FamilyAccess;

  template <typename Q>
  [[nodiscard]] static constexpr std::size_t index_of() noexcept {
    constexpr bool matches[] = {std::is_same_v<Q, QuantityTs>...};
    std::size_t index = 0;
    while (index + 1 < sizeof...(QuantityTs) && !matches[index]) {
      ++index;
    }
    return index;
  }

  FamilyCellScratch(amrex::Box const &box, int member_count)
      : data_(box, static_cast<int>(sizeof...(QuantityTs)) * member_count,
              amrex::The_Async_Arena()),
        member_count_(member_count) {}

  amrex::FArrayBox data_;
  int member_count_ = 0;
};

// Fills dynamic per-member scratch: evaluates `fn(GrownCell<G>,
// FamilyIndex<Tag>)` once for every cell of the update box grown by Stencil G
// and every member of `anchor`'s family, storing the returned GpuTuple<Q...>
// (or bare Q for one quantity) into a FamilyCellScratch (ADR 0009 decision 5).
template <Stencil G, typename... QuantityTs, typename AnchorT, typename Tag,
          Stencil S, typename Fn>
[[nodiscard]] FamilyCellScratch<G, Tag, QuantityTs...>
derive_family_cells(FamilyReadView<AnchorT, Tag, S> const &anchor, Fn fn) {
  using ResultT = std::invoke_result_t<Fn, GrownCell<G>, FamilyIndex<Tag>>;
  constexpr bool bare_result =
      sizeof...(QuantityTs) == 1 &&
      (std::is_same_v<ResultT, QuantityTs> && ...);
  static_assert(
      bare_result || std::is_same_v<ResultT, amrex::GpuTuple<QuantityTs...>>,
      "derive_family_cells kernel must return amrex::GpuTuple of the scratch "
      "quantities, in order");

  auto const update = anchor.valid_box();
  if (!update.ok()) {
    amrex::Abort("invalid family scratch update box");
  }
  int const member_count = detail::FamilyAccess::count(anchor.members());
  if (member_count <= 0) {
    amrex::Abort("invalid family scratch member count");
  }
  constexpr auto scratch_widths = G.ghost_axes(AMREX_SPACEDIM);
  constexpr auto view_widths = S.ghost_axes(AMREX_SPACEDIM);
  auto const grown = amrex::grow(
      anchor.region(),
      amrex::IntVect(AMREX_D_DECL(scratch_widths[0] - view_widths[0],
                                  scratch_widths[1] - view_widths[1],
                                  scratch_widths[2] - view_widths[2])));
  auto scratch =
      detail::FamilyAccess::make_scratch<G, Tag, QuantityTs...>(grown,
                                                                member_count);
  auto const array = detail::FamilyAccess::scratch_array(scratch);
  amrex::ParallelFor(
      grown, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        auto const cell = detail::LoopIndexAccess::grown<G>(i, j, k);
        for (int member = 0; member < member_count; ++member) {
          auto const values =
              fn(cell, detail::FamilyAccess::index<Tag>(member));
          if constexpr (bare_result) {
            array(i, j, k, member) = values.raw();
          } else {
            detail::store_family_scratch_tuple(
                array, i, j, k, member, member_count, values,
                std::index_sequence_for<QuantityTs...>{});
          }
        }
      });
  return scratch;
}

} // namespace pyquokka
