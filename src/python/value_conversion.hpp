// ABOUTME: Converts between Python objects and pyquokka::common::Value.
// ABOUTME: Shared across compiler, checkpoint, and execution nanobind bindings.
#pragma once

#include "value.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include <cstdint>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

namespace pyquokka::native {

namespace nb = nanobind;

inline common::Value value_from_python(nb::handle value,
                                       std::string_view context = "native") {
  if (value.is_none()) {
    return nullptr;
  }
  if (nb::isinstance<nb::bool_>(value)) {
    return nb::cast<bool>(value);
  }
  if (nb::isinstance<nb::int_>(value)) {
    return nb::cast<std::int64_t>(value);
  }
  if (nb::isinstance<nb::float_>(value)) {
    return nb::cast<double>(value);
  }
  if (nb::isinstance<nb::str>(value)) {
    return nb::cast<std::string>(value);
  }
  if (nb::isinstance<nb::dict>(value)) {
    common::Value::Object result;
    for (auto [key, child] : nb::borrow<nb::dict>(value)) {
      result.emplace(nb::cast<std::string>(key),
                     value_from_python(child, context));
    }
    return result;
  }
  if (nb::isinstance<nb::sequence>(value)) {
    common::Value::Array result;
    for (auto child : nb::borrow<nb::sequence>(value)) {
      result.push_back(value_from_python(child, context));
    }
    return result;
  }
  throw nb::type_error(
      (std::string(context) + " values must be JSON-compatible").c_str());
}

inline common::Value::Object
object_from_python(nb::handle value, std::string_view name,
                   std::string_view context = "native") {
  auto converted = value_from_python(value, context);
  auto *object = std::get_if<common::Value::Object>(&converted.storage);
  if (object == nullptr) {
    throw nb::type_error((std::string(name) + " must be a mapping").c_str());
  }
  return std::move(*object);
}

inline common::Value::Array
array_from_python(nb::handle value, std::string_view name,
                  std::string_view context = "native") {
  auto converted = value_from_python(value, context);
  auto *array = std::get_if<common::Value::Array>(&converted.storage);
  if (array == nullptr) {
    throw nb::type_error((std::string(name) + " must be a sequence").c_str());
  }
  return std::move(*array);
}

inline nb::object value_to_python(common::Value const &value) {
  return std::visit(
      [](auto const &item) -> nb::object {
        using T = std::decay_t<decltype(item)>;
        if constexpr (std::is_same_v<T, std::nullptr_t>) {
          return nb::none();
        } else if constexpr (std::is_same_v<T, common::Value::Array>) {
          nb::list result;
          for (auto const &child : item) {
            result.append(value_to_python(child));
          }
          return result;
        } else if constexpr (std::is_same_v<T, common::Value::Object>) {
          nb::dict result;
          for (auto const &[key, child] : item) {
            result[nb::str(key.data(), key.size())] = value_to_python(child);
          }
          return result;
        } else {
          return nb::cast(item);
        }
      },
      value.storage);
}

} // namespace pyquokka::native
