#ifndef SDK_MATH_FUNCTION_H
#define SDK_MATH_FUNCTION_H

#include <cmath>
#include <vector>


namespace sdk::math
{


inline double sigmoid(double x) { 
  if (x < 0) return std::exp(x) / (1.0 + std::exp(x));
  return 1.0 / (1.0 + std::exp(-x)); 
}

/// f'(x) = f(x) * (1 - f(x)), f : sigmoid
inline double d_sigmoid(double x) { return sigmoid(x) * (1.0 - sigmoid(x)); }


/// tanh(x) = 2f(2x) - 1, f : sigmoid
inline double tanh(double x) { return std::tanh(x); }

/// tanh'(x) = 1 - tanh(x)^2
inline double d_tanh(double x) { return 1.0 - tanh(x) * tanh(x); }


inline double relu(double x) { return x > 0.0 ? x : 0.0; }

inline double d_relu(double x) { return x > 0.0 ? 1.0 : 0.0; }


std::vector<double> softmax(const std::vector<double>& xs) {
  std::vector<double> out(xs.size());

  double max_val = *std::max_element(xs.begin(), xs.end());
  double sum = 0.0;
  for (size_t i = 0; i < xs.size(); ++i) {
    out[i] = std::exp(xs[i] - max_val);
    sum += out[i];
  }
  for (size_t i = 0; i < out.size(); ++i) { out[i] /= sum; }
  return out;
}


} // namespace sdk::math


#endif // #ifndef SDK_MATH_FUNCTION_H