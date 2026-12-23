// ABOUTME: Minimal nominal Quantity<Meaning, Measure> wrappers and typed flux/rate values.
// ABOUTME: Standard-layout, trivially copyable, AMREX_GPU_HOST_DEVICE zero-overhead tags.
#pragma once

#include <AMReX.H>
#include <AMReX_Array.H>
#include <AMReX_Extension.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace pyquokka {

enum class Axis : int { x = 0, y = 1, z = 2 };

template <typename Fn> void for_each_axis(Fn &&fn) {
  fn(std::integral_constant<Axis, Axis::x>{});
#if AMREX_SPACEDIM >= 2
  fn(std::integral_constant<Axis, Axis::y>{});
#endif
#if AMREX_SPACEDIM >= 3
  fn(std::integral_constant<Axis, Axis::z>{});
#endif
}

// One value per coordinate axis, such as the cell spacing.
//
// Guarantee: values are read by axis, never by position, and reading an axis
// beyond the first N fails to compile.
template <typename T, std::size_t N = AMREX_SPACEDIM> class PerAxis {
public:
  static_assert(N <= 3,
                "PerAxis holds at most one value per coordinate axis (x, y, z)");

  constexpr PerAxis() noexcept = default;

  // Values in the order x, y, z.
  AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE constexpr PerAxis(
      amrex::GpuArray<T, N> const &values) noexcept
      : values_(values) {}

  template <Axis A>
  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE constexpr T
  along() const noexcept {
    static_assert(static_cast<std::size_t>(A) < N,
                  "PerAxis::along<A> needs an axis that has a value");
    return values_[static_cast<int>(A)];
  }

private:
  amrex::GpuArray<T, N> values_{};
};

// Component of a 3-vector along axis A.
template <Axis A>
[[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE constexpr amrex::Real
component_along(amrex::GpuArray<amrex::Real, 3> const &vector) noexcept {
  static_assert(static_cast<std::size_t>(A) < 3,
                "component_along<A> needs an axis in {x, y, z}");
  return vector[static_cast<int>(A)];
}

// Orthogonal Measure / Frame phantom tags. Ordinary non-cosmological code uses
// the default Proper tag without naming it.
struct Proper {};
struct GridFrame {};
struct ParticleFrame {};
template <typename Formulation> struct Comoving {};

// Friend-only construction bridge: only typed view adapters and authoritative
// constitutive conversions may wrap raw scalars into a nominal Quantity.
struct QuantityAccess {
  template <typename QuantityT>
  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static constexpr
      QuantityT
      make(typename QuantityT::raw_type value) noexcept {
    return QuantityT(value);
  }
};

template <typename Meaning, typename Measure = Proper> class Quantity {
public:
  using meaning_type = Meaning;
  using measure_type = Measure;
  using raw_type = amrex::Real;
  static constexpr int components = 1;

  constexpr Quantity() noexcept = default;

  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE constexpr amrex::Real
  raw() const noexcept {
    return value_;
  }

  constexpr bool operator==(Quantity const &) const noexcept = default;

private:
  friend struct QuantityAccess;

  AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE constexpr explicit Quantity(
      amrex::Real value) noexcept
      : value_(value) {}

  amrex::Real value_ = 0.0;
};

template <typename Meaning, typename Measure = Proper> class Vec3Quantity {
public:
  using meaning_type = Meaning;
  using measure_type = Measure;
  using raw_type = amrex::GpuArray<amrex::Real, 3>;
  static constexpr int components = 3;

  constexpr Vec3Quantity() noexcept = default;

  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE constexpr amrex::
      GpuArray<amrex::Real, 3> const &
      raw() const noexcept {
    return values_;
  }

  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE constexpr amrex::Real
  operator[](int index) const noexcept {
    return values_[index];
  }

private:
  friend struct QuantityAccess;

  AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE constexpr explicit Vec3Quantity(
      amrex::GpuArray<amrex::Real, 3> values) noexcept
      : values_(values) {}

  amrex::GpuArray<amrex::Real, 3> values_{};
};

// Explicit effect value wrappers: FluxOf<T> and RateOf<T> are non-default-
// constructible so fixed-arity return structs cannot silently omit an effect.
template <typename QuantityT> class FluxOf {
public:
  using quantity_type = QuantityT;
  using raw_type = typename QuantityT::raw_type;
  static constexpr int components = QuantityT::components;

  FluxOf() = delete;

  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static constexpr FluxOf
  from_raw(raw_type value) noexcept {
    return FluxOf(value);
  }

  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE constexpr raw_type const &
  raw() const noexcept {
    return value_;
  }

private:
  AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE constexpr explicit FluxOf(
      raw_type value) noexcept
      : value_(value) {}

  raw_type value_;
};

template <typename QuantityT> class RateOf {
public:
  using quantity_type = QuantityT;
  using raw_type = typename QuantityT::raw_type;
  static constexpr int components = QuantityT::components;

  RateOf() = delete;

  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static constexpr RateOf
  from_raw(raw_type value) noexcept {
    return RateOf(value);
  }

  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE constexpr raw_type const &
  raw() const noexcept {
    return value_;
  }

private:
  AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE constexpr explicit RateOf(
      raw_type value) noexcept
      : value_(value) {}

  raw_type value_;
};

// Lightweight GPU-callable checked result for fallible constitutive
// conversions (e.g., recovering positive internal energy from conserved state).
template <typename QuantityT> class Checked {
public:
  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static constexpr
      Checked
      ok_value(QuantityT value) noexcept {
    return Checked(value, true);
  }

  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static constexpr
      Checked
      invalid() noexcept {
    return Checked(QuantityT{}, false);
  }

  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE constexpr bool
  ok() const noexcept {
    return ok_;
  }

  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE constexpr QuantityT
  value_unchecked() const noexcept {
    return value_;
  }

  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE QuantityT
  value() const noexcept {
    if (!ok_) {
      amrex::Abort("Checked<Quantity> accessed in invalid state");
    }
    return value_;
  }

private:
  AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE constexpr Checked(QuantityT value,
                                                             bool ok) noexcept
      : value_(value), ok_(ok) {}

  QuantityT value_{};
  bool ok_ = false;
};

// Guarded time and velocity-frame distinctions (Quokka #1629, #1635).
struct TimePointTag {};
struct TimeIntervalTag {};
struct VelocityTag {};

using AbsoluteTime = Quantity<TimePointTag>;
using Duration = Quantity<TimeIntervalTag>;
using GridVelocity = Vec3Quantity<VelocityTag, GridFrame>;
using ParticleVelocity = Vec3Quantity<VelocityTag, ParticleFrame>;

[[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE constexpr AbsoluteTime
operator+(AbsoluteTime point, Duration interval) noexcept {
  return QuantityAccess::make<AbsoluteTime>(point.raw() + interval.raw());
}

[[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE constexpr Duration
operator-(AbsoluteTime later, AbsoluteTime earlier) noexcept {
  return QuantityAccess::make<Duration>(later.raw() - earlier.raw());
}

[[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE constexpr Duration
operator+(Duration lhs, Duration rhs) noexcept {
  return QuantityAccess::make<Duration>(lhs.raw() + rhs.raw());
}

static_assert(std::is_trivially_copyable_v<AbsoluteTime>);
static_assert(std::is_standard_layout_v<AbsoluteTime>);
static_assert(sizeof(AbsoluteTime) == sizeof(amrex::Real));

} // namespace pyquokka
