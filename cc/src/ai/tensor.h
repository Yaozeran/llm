#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>


namespace sdk::ai
{
  

template<typename T>
struct tensor_data
{
  static_assert(std::is_arithmetic_v<T>);

  T *data_;
  size_t numel_;
  std::atomic<size_t> ref_count_{1};

  tensor_data(size_t numel) : numel_(numel) {
    /// Todo: check s overflow
    const size_t s = numel_ * sizeof(T);
    data_ = static_cast<T *>(::malloc(s));
    if (data_) { ::memset(data_, 0, s); }
  } 

  ~tensor_data() { ::free(data_); }

  tensor_data(const tensor_data &td) = delete;
  
  tensor_data &operator=(const tensor_data &td) = delete;

  void retain() { ref_count_.fetch_add(1, std::memory_order_relaxed); }

  void release() { if (ref_count_.fetch_sub(1, std::memory_order_acq_rel) == 1) delete this; }
};


template<typename T>
class tensor
{
private:

  tensor_data<T> *p_;

  std::vector<size_t> shape_;
  std::vector<size_t> strides_;

  size_t offset_;

public:

  /// @brief undefined tensor not allowed
  tensor() = delete;
  explicit tensor(std::vector<size_t> shape)
      : p_(nullptr),
        shape_(std::move(shape)), strides_(contiguous_strides(shape_)), offset_(0) {
    p_ = new tensor_data<T>(numel());
  }
  tensor(const tensor &other)
      : p_(other.p_), 
        shape_(other.shape_), strides_(other.strides_), offset_(other.offset_) {
    if (!p_) throw std::logic_error("copying moved-from tensor");
    p_->retain();
  }
  tensor(tensor &&other) noexcept
      : p_(std::exchange(other.p_, nullptr)), 
        shape_(std::move(other.shape_)), strides_(std::move(other.strides_)), offset_(std::exchange(other.offset_, 0)) {
  }

  ~tensor() { if (p_) p_->release(); }

  tensor &operator=(const tensor &other) {
    if (this != &other) {
      tensor tmp(other);
      std::swap(p_, tmp.p_);
      shape_.swap(tmp.shape_);
      strides_.swap(tmp.strides_);
      std::swap(offset_, tmp.offset_);
    }
    return *this;
  }  

  tensor& operator=(tensor &&other) noexcept {
    if (this != &other) {
      if (p_) p_->release();
      p_ = std::exchange(other.p_, nullptr);
      shape_ = std::move(other.shape_);
      strides_ = std::move(other.strides_);
      offset_ = std::exchange(other.offset_, 0);
    }

    return *this;
  }

  size_t ndim() const { return shape_.size(); }
  
  size_t numel() const {
    size_t n = 1;
    for (size_t i = 0; i < shape_.size(); ++i) n *= shape_[i];
    return n;
  }

  bool is_contiguous() const { return strides_ == contiguous_strides(shape_); }

  size_t idx(std::initializer_list<size_t> indices) const {
    size_t res = offset_;
    for (size_t i = 0; i < indices.size(); ++i) {
      res += indices[i] * strides_[i];
    }
    return res;
  }

  T &at(std::initializer_list<size_t> idx) {
    return p_->data_[idx(indices)];
  }

  tensor reshape(const vector<size_t> &shape) {
    tensor res = *this;
    res.shape_ = shape;
    res.strides_ = contiguous_strides(shape);
    return res;
  }

  tensor transpose(size_t dim1, size_t dim2) {
    tensor res = *this;
    std::swap(res.shape_[dim1], res.shape_[dim2]);
    std::swap(res.strides_[dim1], res.strides_[dim2]);
    return res;
  }

  tensor slice(size_t dim, size_t start, size_t end) {
    tensor res = *this;
    res.offset_ += start * strides_[dim];
    res.shape_[dim] = end - start;
    return res;
  }

private: 

  tensor(tensor_data<T> *p, std::vector<size_t> shape, std::vector<size_t> strides, size_t offset = 0)
      : p_(p), 
        shape_(std::move(shape)), strides_(std::move(strides)), offset_(offset) {
    if (p_) p_->retain();
  }

  static std::vector<size_t> contiguous_strides(const std::vector<size_t> &shape) {
    std::vector<size_t> res(shape.size(), 1);
    size_t acc = 1;
    for (int i = shape.size() - 1; i >= 0; --i) {
      res[i] = acc;
      acc *= shape[i];
    }
    return res;
  }
};


} // namespace sdk::ai