
#include "tensor.h"


namespace sdk::ai
{
  

template<typename T>
class Linear {
private:
  tensor<T> weight_;
  tensor<T> bias_;

public:
  tensor<T> forward(const tensor<T> &x) const {
    return matmul(x, weight_.transpose(0, 1)) + bias_; 
  }
};


} // namespace sdk::ai