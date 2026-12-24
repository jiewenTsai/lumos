// Declarations that stand in for <nlohmann/json.hpp> of JSON for Modern C++. This is not that library.
//
// libtorch 2.8 has ATen/functorch/Interpreter.h include <nlohmann/json.hpp>, and R torch does not ship that file.
// The header needs it for two inline functions only, Interpreter::serialize() and Interpreter::deserialize(), which
// lumos does not call. The compiler has to parse them, so the names they use are declared here and nothing is
// defined. Code that did use one of them would leave an undefined symbol, and the engine would then not load
// (R/zzz.R reports it); it could not run with a wrong answer.
//
// ./configure adds this directory to the include path only when the libtorch headers want the file and do not have it.
#ifndef LUMOS_COMPAT_NLOHMANN_JSON_HPP_
#define LUMOS_COMPAT_NLOHMANN_JSON_HPP_

#include <string>

namespace nlohmann {

class json {
 public:
  json();
  template <class T>
  explicit json(const T& value);
  std::string dump() const;
  static json parse(const std::string& text);
  template <class T>
  T get() const;
};

}  // namespace nlohmann

#endif
