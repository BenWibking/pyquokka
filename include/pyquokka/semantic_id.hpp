#pragma once

#include <compare>
#include <stdexcept>
#include <string>

namespace pyquokka {

class SemanticId {
public:
  explicit SemanticId(std::string value) : value_(std::move(value)) {
    if (value_.empty() || value_.find('@') == std::string::npos) {
      throw std::invalid_argument("semantic IDs must be non-empty and versioned");
    }
  }

  [[nodiscard]] const std::string& str() const noexcept { return value_; }
  auto operator<=>(const SemanticId&) const = default;

private:
  std::string value_;
};

} // namespace pyquokka

