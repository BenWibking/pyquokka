#include <pyquokka/runtime_abi.hpp>

extern "C" const char* pyquokka_runtime_sdk_build_id_v1() {
  return PYQUOKKA_SDK_BUILD_ID;
}

extern "C" const char* pyquokka_runtime_identity_json_v1() {
  return PYQUOKKA_SDK_IDENTITY_JSON;
}

