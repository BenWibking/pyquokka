// ABOUTME: Implements canonical JSON serialization, strict parsing, and kind checks.
// ABOUTME: Enforces finite numbers, duplicate-key rejection, and bounded nesting depth.
#include "value.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <sstream>

namespace pyquokka::common {
namespace {

constexpr std::size_t max_json_depth = 128;

std::string escape_json(std::string const &value) {
  std::ostringstream stream;
  stream << '"';
  for (unsigned char character : value) {
    switch (character) {
    case '"':
      stream << "\\\"";
      break;
    case '\\':
      stream << "\\\\";
      break;
    case '\b':
      stream << "\\b";
      break;
    case '\f':
      stream << "\\f";
      break;
    case '\n':
      stream << "\\n";
      break;
    case '\r':
      stream << "\\r";
      break;
    case '\t':
      stream << "\\t";
      break;
    default:
      if (character < 0x20U) {
        stream << "\\u" << std::hex << std::setw(4) << std::setfill('0')
               << static_cast<int>(character) << std::dec;
      } else {
        stream << static_cast<char>(character);
      }
    }
  }
  stream << '"';
  return stream.str();
}

std::string canonical_double(double value) {
  if (!std::isfinite(value)) {
    throw ValueError("canonical plans cannot contain non-finite numbers");
  }
  char buffer[64];
  auto const [end, error] = std::to_chars(std::begin(buffer), std::end(buffer),
                                          value, std::chars_format::general);
  if (error != std::errc{}) {
    throw ValueError("failed to serialize a plan number");
  }
  std::string result(buffer, end);
  // Python's JSON encoder preserves a decimal point for integral floats.
  if (result.find_first_of(".eE") == std::string::npos) {
    result += ".0";
  }
  return result;
}

bool is_finite_numeric(Value const &value) {
  if (auto const *real = std::get_if<double>(&value.storage)) {
    return std::isfinite(*real);
  }
  return std::holds_alternative<std::int64_t>(value.storage);
}

class JsonParser {
public:
  explicit JsonParser(std::string_view input) : input_(input) {}

  Value parse() {
    Value result = value();
    whitespace();
    if (position_ != input_.size()) {
      fail("trailing content");
    }
    return result;
  }

private:
  struct DepthGuard {
    std::size_t &depth;
    JsonParser const &parser;
    DepthGuard(std::size_t &d, JsonParser const &p) : depth(d), parser(p) {
      if (++depth > max_json_depth) {
        parser.fail("maximum nesting depth exceeded");
      }
    }
    ~DepthGuard() { --depth; }
  };

  [[noreturn]] void fail(std::string_view message) const {
    throw ValueError("invalid JSON at byte " + std::to_string(position_) +
                     ": " + std::string(message));
  }

  void whitespace() {
    while (position_ < input_.size() &&
           (input_[position_] == ' ' || input_[position_] == '\n' ||
            input_[position_] == '\r' || input_[position_] == '\t')) {
      ++position_;
    }
  }

  bool take(char character) {
    whitespace();
    if (position_ < input_.size() && input_[position_] == character) {
      ++position_;
      return true;
    }
    return false;
  }

  Value value() {
    whitespace();
    if (position_ >= input_.size()) {
      fail("expected value");
    }
    switch (input_[position_]) {
    case 'n':
      literal("null");
      return nullptr;
    case 't':
      literal("true");
      return true;
    case 'f':
      literal("false");
      return false;
    case '"':
      return string();
    case '[':
      return array();
    case '{':
      return object();
    default:
      return number();
    }
  }

  void literal(std::string_view expected) {
    if (input_.substr(position_, expected.size()) != expected) {
      fail("invalid literal");
    }
    position_ += expected.size();
  }

  unsigned int unicode_code_unit() {
    if (position_ + 4 > input_.size()) {
      fail("truncated unicode escape");
    }
    unsigned int code = 0;
    for (int digit = 0; digit < 4; ++digit) {
      char const hex = input_[position_++];
      code <<= 4U;
      if (hex >= '0' && hex <= '9')
        code += static_cast<unsigned int>(hex - '0');
      else if (hex >= 'a' && hex <= 'f')
        code += static_cast<unsigned int>(hex - 'a' + 10);
      else if (hex >= 'A' && hex <= 'F')
        code += static_cast<unsigned int>(hex - 'A' + 10);
      else
        fail("invalid unicode escape");
    }
    return code;
  }

  void append_utf8(std::string &result, unsigned int code) {
    if (code <= 0x7fU) {
      result += static_cast<char>(code);
    } else if (code <= 0x7ffU) {
      result += static_cast<char>(0xc0U | (code >> 6U));
      result += static_cast<char>(0x80U | (code & 0x3fU));
    } else if (code <= 0xffffU) {
      result += static_cast<char>(0xe0U | (code >> 12U));
      result += static_cast<char>(0x80U | ((code >> 6U) & 0x3fU));
      result += static_cast<char>(0x80U | (code & 0x3fU));
    } else {
      result += static_cast<char>(0xf0U | (code >> 18U));
      result += static_cast<char>(0x80U | ((code >> 12U) & 0x3fU));
      result += static_cast<char>(0x80U | ((code >> 6U) & 0x3fU));
      result += static_cast<char>(0x80U | (code & 0x3fU));
    }
  }

  std::string string() {
    if (!take('"')) {
      fail("expected string");
    }
    std::string result;
    while (position_ < input_.size()) {
      char character = input_[position_++];
      if (character == '"') {
        return result;
      }
      if (static_cast<unsigned char>(character) < 0x20U) {
        fail("unescaped control character");
      }
      if (character != '\\') {
        result += character;
        continue;
      }
      if (position_ >= input_.size()) {
        fail("truncated escape");
      }
      char const escaped = input_[position_++];
      switch (escaped) {
      case '"':
      case '\\':
      case '/':
        result += escaped;
        break;
      case 'b':
        result += '\b';
        break;
      case 'f':
        result += '\f';
        break;
      case 'n':
        result += '\n';
        break;
      case 'r':
        result += '\r';
        break;
      case 't':
        result += '\t';
        break;
      case 'u': {
        unsigned int code = unicode_code_unit();
        if (code >= 0xd800U && code <= 0xdbffU) {
          if (position_ + 2 > input_.size() || input_[position_] != '\\' ||
              input_[position_ + 1] != 'u') {
            fail("high surrogate has no low surrogate");
          }
          position_ += 2;
          unsigned int const low = unicode_code_unit();
          if (low < 0xdc00U || low > 0xdfffU) {
            fail("invalid low surrogate");
          }
          code = 0x10000U + ((code - 0xd800U) << 10U) + (low - 0xdc00U);
        } else if (code >= 0xdc00U && code <= 0xdfffU) {
          fail("unexpected low surrogate");
        }
        append_utf8(result, code);
        break;
      }
      default:
        fail("invalid escape");
      }
    }
    fail("unterminated string");
  }

  Value array() {
    DepthGuard guard(depth_, *this);
    take('[');
    Value::Array result;
    if (take(']'))
      return result;
    do {
      result.push_back(value());
    } while (take(','));
    if (!take(']'))
      fail("expected array terminator");
    return result;
  }

  Value object() {
    DepthGuard guard(depth_, *this);
    take('{');
    Value::Object result;
    if (take('}'))
      return result;
    do {
      whitespace();
      if (position_ >= input_.size() || input_[position_] != '"')
        fail("expected object key");
      auto key = string();
      if (!take(':'))
        fail("expected key separator");
      if (!result.emplace(std::move(key), value()).second)
        fail("duplicate object key");
    } while (take(','));
    if (!take('}'))
      fail("expected object terminator");
    return result;
  }

  Value number() {
    whitespace();
    std::size_t const begin = position_;
    if (position_ < input_.size() && input_[position_] == '-') {
      ++position_;
    }
    if (position_ >= input_.size())
      fail("expected number");
    if (input_[position_] == '0') {
      ++position_;
      if (position_ < input_.size() && input_[position_] >= '0' &&
          input_[position_] <= '9') {
        fail("leading zero in number");
      }
    } else if (input_[position_] >= '1' && input_[position_] <= '9') {
      while (position_ < input_.size() && input_[position_] >= '0' &&
             input_[position_] <= '9') {
        ++position_;
      }
    } else {
      fail("expected number");
    }
    if (position_ < input_.size() && input_[position_] == '.') {
      ++position_;
      std::size_t const digits = position_;
      while (position_ < input_.size() && input_[position_] >= '0' &&
             input_[position_] <= '9') {
        ++position_;
      }
      if (position_ == digits)
        fail("fraction has no digits");
    }
    if (position_ < input_.size() &&
        (input_[position_] == 'e' || input_[position_] == 'E')) {
      ++position_;
      if (position_ < input_.size() &&
          (input_[position_] == '+' || input_[position_] == '-')) {
        ++position_;
      }
      std::size_t const digits = position_;
      while (position_ < input_.size() && input_[position_] >= '0' &&
             input_[position_] <= '9') {
        ++position_;
      }
      if (position_ == digits)
        fail("exponent has no digits");
    }
    auto const token = input_.substr(begin, position_ - begin);
    if (token.find_first_of(".eE") == std::string_view::npos) {
      std::int64_t integer = 0;
      auto const [end, error] =
          std::from_chars(token.data(), token.data() + token.size(), integer);
      if (error == std::errc{} && end == token.data() + token.size())
        return integer;
    }
    std::string const owned(token);
    char *end = nullptr;
    double const real = std::strtod(owned.c_str(), &end);
    if (end != owned.c_str() + owned.size() || !std::isfinite(real))
      fail("invalid number");
    return real;
  }

  std::string_view input_;
  std::size_t position_ = 0;
  std::size_t depth_ = 0;
};

} // namespace

std::string canonical_json(Value const &value) {
  return std::visit(
      [](auto const &item) -> std::string {
        using T = std::decay_t<decltype(item)>;
        if constexpr (std::is_same_v<T, std::nullptr_t>) {
          return "null";
        } else if constexpr (std::is_same_v<T, bool>) {
          return item ? "true" : "false";
        } else if constexpr (std::is_same_v<T, std::int64_t>) {
          return std::to_string(item);
        } else if constexpr (std::is_same_v<T, double>) {
          return canonical_double(item);
        } else if constexpr (std::is_same_v<T, std::string>) {
          return escape_json(item);
        } else if constexpr (std::is_same_v<T, Value::Array>) {
          std::string result = "[";
          for (std::size_t index = 0; index < item.size(); ++index) {
            if (index != 0)
              result += ',';
            result += canonical_json(item[index]);
          }
          return result + ']';
        } else {
          std::string result = "{";
          std::size_t index = 0;
          for (auto const &[key, child] : item) {
            if (index++ != 0)
              result += ',';
            result += escape_json(key) + ':' + canonical_json(child);
          }
          return result + '}';
        }
      },
      value.storage);
}

Value parse_json(std::string_view json) { return JsonParser(json).parse(); }

bool value_matches_kind(Value const &value, std::string_view kind) {
  if (kind == "null") {
    return std::holds_alternative<std::nullptr_t>(value.storage);
  }
  if (kind == "int") {
    return std::holds_alternative<std::int64_t>(value.storage);
  }
  if (kind == "real") {
    return is_finite_numeric(value);
  }
  if (kind == "real_vector") {
    auto const *items = std::get_if<Value::Array>(&value.storage);
    return items != nullptr &&
           std::all_of(items->begin(), items->end(), is_finite_numeric);
  }
  if (kind == "family_real") {
    auto const *entries = std::get_if<Value::Array>(&value.storage);
    if (entries == nullptr || entries->empty()) {
      return false;
    }
    std::vector<std::string_view> seen;
    seen.reserve(entries->size());
    for (auto const &entry : *entries) {
      auto const *pair = std::get_if<Value::Array>(&entry.storage);
      if (pair == nullptr || pair->size() != 2) {
        return false;
      }
      auto const *key = std::get_if<std::string>(&(*pair)[0].storage);
      if (key == nullptr || key->empty() || !is_finite_numeric((*pair)[1])) {
        return false;
      }
      if (std::find(seen.begin(), seen.end(), std::string_view(*key)) !=
          seen.end()) {
        return false;
      }
      seen.push_back(*key);
    }
    return true;
  }
  if (kind == "semantic_type") {
    return std::holds_alternative<std::string>(value.storage);
  }
  return false;
}

} // namespace pyquokka::common
