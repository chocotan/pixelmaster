#include "../generator/graph/face_highlight_radius.h"

#include <array>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>

#if !defined(__x86_64__) || (!defined(__GNUC__) && !defined(__clang__))
#error "The source-instruction radius oracle requires GNU-style x86-64 inline assembly"
#endif

namespace {
using pixelmaster::graph::face_highlight_radius::effective_radius;
constexpr int32_t maximum = std::numeric_limits<int32_t>::max();
constexpr int32_t minimum = std::numeric_limits<int32_t>::min();

void require(bool condition, const char *message) {
  if (!condition) throw std::runtime_error(message);
}

uint64_t instruction_oracle(int32_t width, int32_t height, int32_t requested) {
  uint32_t smaller = static_cast<uint32_t>(width);
  uint64_t result;
  // Same register widths, signed extension and unsigned conditions as e2cc..e2e2.
  asm volatile("cmpl %k[smaller], %[height]\n\t"
               "cmovbl %[height], %k[smaller]\n\t"
               "shrl $1, %k[smaller]\n\t"
               "subl $1, %k[smaller]\n\t"
               "movslq %k[smaller], %[result]\n\t"
               "shrq $1, %[result]\n\t"
               "cmpq %[requested], %[result]\n\t"
               "cmovaeq %[requested], %[result]"
               : [smaller] "+&r"(smaller), [result] "=&r"(result)
               : [height] "r"(static_cast<uint32_t>(height)),
                 [requested] "r"(static_cast<uint64_t>(requested))
               : "cc");
  return result;
}

// Algebraic unsigned oracle, intentionally independent of sign extension and shifts.
uint64_t unsigned_oracle(int32_t width, int32_t height, int32_t requested) {
  const uint64_t shorter = width < height ? static_cast<uint64_t>(width)
                                         : static_cast<uint64_t>(height);
  if (shorter == 1) return static_cast<uint64_t>(requested);
  const uint64_t cap = (shorter / 2 - 1) / 2;
  return cap < static_cast<uint64_t>(requested) ? cap : static_cast<uint64_t>(requested);
}

uint64_t comparisons = 0;
void check(int32_t width, int32_t height, int32_t requested) {
  const int32_t actual = effective_radius(width, height, requested);
  require(actual >= 0 && actual <= requested, "result outside representable min domain");
  require(static_cast<uint64_t>(actual) == instruction_oracle(width, height, requested),
          "native instruction radius mismatch");
  require(static_cast<uint64_t>(actual) == unsigned_oracle(width, height, requested),
          "independent unsigned radius mismatch");
  require(actual == effective_radius(height, width, requested), "dimension symmetry mismatch");
  ++comparisons;
}

uint32_t random_state = 0x80686970u;
uint32_t random_word() {
  random_state ^= random_state << 13;
  random_state ^= random_state >> 17;
  random_state ^= random_state << 5;
  return random_state;
}
int32_t positive_random() {
  return static_cast<int32_t>(random_word() % static_cast<uint32_t>(maximum)) + 1;
}
} // namespace

int main() {
  try {
    const std::array<std::array<int32_t, 4>, 14> exact{{
        {1, 1, 68, 68}, {1, maximum, maximum, maximum}, {maximum, 1, 32, 32},
        {2, maximum, maximum, 0}, {3, 3, 31, 0}, {4, 4, 68, 0}, {5, 5, 32, 0},
        {6, 6, 68, 1}, {7, 7, 31, 1}, {9, 9, 68, 1}, {10, 10, 68, 2},
        {1000, 1000, 68, 68}, {1000, 1000, maximum, 249},
        {maximum, maximum, maximum, 536870911}}};
    for (const auto &row : exact) {
      require(effective_radius(row[0], row[1], row[2]) == row[3], "fixed edge mismatch");
      check(row[0], row[1], row[2]);
    }
    const std::array<int32_t, 8> requests{1, 2, 3, 31, 32, 68, maximum - 1, maximum};
    for (int32_t width = 1; width <= 129; ++width)
      for (int32_t height = 1; height <= 129; ++height)
        for (int32_t requested : requests) check(width, height, requested);

    // Cap transition dimensions cover every remainder modulo four and both dimension orders.
    for (int32_t value : {1, 2, 3, 7, 31, 32, 67, 68, 249, 250, 32767, 536870910}) {
      for (int32_t delta = 0; delta < 4; ++delta) {
        const int32_t dimension = 4 * value + 2 + delta;
        for (int32_t requested : {value, value + 1, maximum}) {
          check(dimension, maximum, requested);
          check(maximum, dimension, requested);
        }
      }
    }
    for (int n = 0; n < 100000; ++n) {
      const int32_t width = positive_random();
      const int32_t height = positive_random();
      check(width, height, positive_random());
      const int32_t capped = effective_radius(width, height, maximum);
      if (capped > 0) check(width, height, capped);
      if (capped > 1) check(width, height, capped - 1);
      if (capped < maximum) check(width, height, capped + 1);
    }
    uint64_t rejected = 0;
    const std::array<int32_t, 4> unsupported{0, -1, -68, minimum};
    for (int32_t value : unsupported) {
      for (int slot = 0; slot < 3; ++slot) {
        std::array<int32_t, 3> args{1000, 1000, 68};
        args[slot] = value;
        bool invalid = false;
        try { (void)effective_radius(args[0], args[1], args[2]); }
        catch (const std::invalid_argument &) { invalid = true; }
        require(invalid, "unsupported positive-call-path input was accepted");
        ++rejected;
      }
    }
    std::cout << "PASS supplied-positive-I32 radius: " << comparisons
              << " exact cases, two independent oracles, " << exact.size()
              << " fixed edges, " << rejected << " invalid preconditions rejected\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "FAIL FaceHighlight radius: " << error.what() << '\n';
    return 1;
  }
}
