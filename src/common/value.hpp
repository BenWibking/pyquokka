// ABOUTME: Declares the shared JSON-compatible Value type, codec, and typed accessors.
// ABOUTME: Shared by the compiler, checkpoint manager, runtime, and Python bindings.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace pyquokka::common {

struct Value {
  using Array = std::vector<Value>;
  using Object = std::map<std::string, Value>;
  using Storage = std::variant<std::nullptr_t, bool, std::int64_t, double,
                               std::string, Array, Object>;

  Storage storage = nullptr;

  Value() = default;
  Value(std::nullptr_t) : storage(nullptr) {}
  Value(bool value) : storage(value) {}
  Value(std::int64_t value) : storage(value) {}
  Value(int value) : storage(static_cast<std::int64_t>(value)) {}
  Value(double value) : storage(value) {}
  Value(std::string value) : storage(std::move(value)) {}
  Value(char const *value) : storage(std::string(value)) {}
  Value(Array value) : storage(std::move(value)) {}
  Value(Object value) : storage(std::move(value)) {}

  bool operator==(Value const &) const = default;
};

#if defined(_WIN32)
#define PYQUOKKA_COMMON_EXPORT __declspec(dllexport)
#else
#define PYQUOKKA_COMMON_EXPORT __attribute__((visibility("default")))
#endif

struct PYQUOKKA_COMMON_EXPORT ValueError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

[[nodiscard]] std::string canonical_json(Value const &value);
[[nodiscard]] Value parse_json(std::string_view json);
[[nodiscard]] bool value_matches_kind(Value const &value,
                                      std::string_view kind);

template <typename Fail>
Value::Object const &require_object(Value const &value,
                                    std::string_view description, Fail &&fail) {
  auto const *result = std::get_if<Value::Object>(&value.storage);
  if (result == nullptr) {
    fail(std::string(description) + " must be an object");
  }
  return *result;
}

template <typename Fail>
Value::Array const &require_array(Value const &value,
                                  std::string_view description, Fail &&fail) {
  auto const *result = std::get_if<Value::Array>(&value.storage);
  if (result == nullptr) {
    fail(std::string(description) + " must be an array");
  }
  return *result;
}

template <typename Fail>
Value const &require_member(Value::Object const &object,
                            std::string const &name,
                            std::string_view description, Fail &&fail) {
  auto const found = object.find(name);
  if (found == object.end()) {
    fail(std::string(description) + " has no " + name);
  }
  return found->second;
}

template <typename Fail>
int require_int(Value const &value, std::string_view description, Fail &&fail) {
  auto const *item = std::get_if<std::int64_t>(&value.storage);
  if (item == nullptr || *item < std::numeric_limits<int>::min() ||
      *item > std::numeric_limits<int>::max()) {
    fail(std::string(description) + " must be an integer");
  }
  return static_cast<int>(*item);
}

template <typename Fail>
double require_real(Value const &value, std::string_view description,
                    Fail &&fail) {
  double result = 0.0;
  if (auto const *item = std::get_if<double>(&value.storage)) {
    result = *item;
  } else if (auto const *item = std::get_if<std::int64_t>(&value.storage)) {
    result = static_cast<double>(*item);
  } else {
    fail(std::string(description) + " must be numeric");
  }
  if (!std::isfinite(result)) {
    fail(std::string(description) + " must be finite");
  }
  return result;
}

template <typename Fail>
bool require_bool(Value const &value, std::string_view description,
                  Fail &&fail) {
  auto const *item = std::get_if<bool>(&value.storage);
  if (item == nullptr) {
    fail(std::string(description) + " must be a boolean");
  }
  return *item;
}

template <typename Fail>
std::string require_string(Value const &value, std::string_view description,
                           Fail &&fail) {
  auto const *item = std::get_if<std::string>(&value.storage);
  if (item == nullptr) {
    fail(std::string(description) + " must be a string");
  }
  return *item;
}

} // namespace pyquokka::common
