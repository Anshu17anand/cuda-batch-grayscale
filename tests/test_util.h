// Minimal test helpers (no external test framework required).

#ifndef TESTS_TEST_UTIL_H_
#define TESTS_TEST_UTIL_H_

#include <cinttypes>
#include <cstdint>
#include <cstdio>

namespace grayscale_test {

inline int& FailureCount() {
  static int failures = 0;
  return failures;
}

inline int& CheckCount() {
  static int checks = 0;
  return checks;
}

}  // namespace grayscale_test

#define TEST_CHECK(condition)                                        \
  do {                                                               \
    ++grayscale_test::CheckCount();                                  \
    if (!(condition)) {                                              \
      ++grayscale_test::FailureCount();                              \
      std::printf("  CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__,  \
                  #condition);                                       \
    }                                                                \
  } while (0)

#define TEST_CHECK_EQ(expected, actual)                              \
  do {                                                               \
    ++grayscale_test::CheckCount();                                  \
    const int64_t expected_value = static_cast<int64_t>(expected);   \
    const int64_t actual_value = static_cast<int64_t>(actual);       \
    if (expected_value != actual_value) {                            \
      ++grayscale_test::FailureCount();                              \
      std::printf("  CHECK FAILED %s:%d: %s == %s (expected %"       \
                  PRId64 ", got %" PRId64 ")\n",                     \
                  __FILE__, __LINE__, #expected, #actual,            \
                  expected_value, actual_value);                     \
    }                                                                \
  } while (0)

// Prints the result and returns a process exit status.
#define TEST_REPORT_AND_RETURN()                                     \
  do {                                                               \
    std::printf("%d check(s), %d failure(s)\n",                      \
                grayscale_test::CheckCount(),                        \
                grayscale_test::FailureCount());                     \
    return grayscale_test::FailureCount() == 0 ? 0 : 1;              \
  } while (0)

#endif  // TESTS_TEST_UTIL_H_
