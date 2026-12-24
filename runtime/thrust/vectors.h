#pragma once
// Thrust's vectors, and its pointers to GPU memory. The CPU can use single elements, each of which is copied.
#include <algorithm>
#include <cstring>
#include <iterator>
#include <memory>
#include <new>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>
#include "../cuda_runtime.h"

namespace thrust {
using std::advance;
using std::distance;
using std::make_pair;
using std::pair;

namespace detail {
template <typename T, typename U>
void transfer(T* to, const U* from, size_t count, cudaMemcpyKind kind) {
    static_assert(std::is_same_v<T, U> && std::is_trivially_copyable_v<T>, "GPU memory holds plain values");
    if (count && cudaMemcpy(to, from, count * sizeof(T), kind) != cudaSuccess)
        throw std::runtime_error("thrust: cannot copy to or from the GPU");
}
}  // namespace detail

template <typename T> class device_reference;

template <typename T>
class device_ptr {
public:
    typedef std::remove_cv_t<T> value_type;
    typedef ptrdiff_t difference_type;
    typedef device_reference<T> reference;
    typedef device_ptr pointer;
    typedef std::random_access_iterator_tag iterator_category;

    device_ptr() = default;
    explicit device_ptr(T* raw) : raw_(raw) {}
    template <typename U, typename = std::enable_if_t<std::is_convertible_v<U*, T*>>>
    device_ptr(const device_ptr<U>& other) : raw_(other.get()) {}
    T* get() const { return raw_; }
    reference operator*() const { return reference(raw_); }
    reference operator[](ptrdiff_t i) const { return reference(raw_ + i); }

    device_ptr& operator+=(ptrdiff_t by) { raw_ += by; return *this; }
    device_ptr& operator-=(ptrdiff_t by) { raw_ -= by; return *this; }
    device_ptr& operator++() { return *this += 1; }
    device_ptr& operator--() { return *this -= 1; }
    device_ptr operator++(int) { device_ptr old = *this; ++*this; return old; }
    device_ptr operator--(int) { device_ptr old = *this; --*this; return old; }
    friend device_ptr operator+(device_ptr a, ptrdiff_t by) { return a += by; }
    friend device_ptr operator+(ptrdiff_t by, device_ptr a) { return a += by; }
    friend device_ptr operator-(device_ptr a, ptrdiff_t by) { return a -= by; }
    friend ptrdiff_t operator-(device_ptr a, device_ptr b) { return a.raw_ - b.raw_; }
    friend bool operator==(device_ptr a, device_ptr b) { return a.raw_ == b.raw_; }
    friend bool operator!=(device_ptr a, device_ptr b) { return a.raw_ != b.raw_; }
    friend bool operator<(device_ptr a, device_ptr b) { return a.raw_ < b.raw_; }

private:
    T* raw_ = nullptr;
};

template <typename T>
class device_reference {
public:
    typedef std::remove_cv_t<T> value_type;
    explicit device_reference(T* raw) : raw_(raw) {}
    device_reference(const device_reference&) = default;
    operator value_type() const {
        value_type value;
        detail::transfer(&value, raw_, 1, cudaMemcpyDeviceToHost);
        return value;
    }
    device_reference& operator=(const value_type& value) {
        detail::transfer(raw_, &value, 1, cudaMemcpyHostToDevice);
        return *this;
    }
    device_reference& operator=(const device_reference& other) { return *this = value_type(other); }
    device_reference& operator+=(const value_type& by) { return *this = value_type(*this) + by; }
    device_reference& operator-=(const value_type& by) { return *this = value_type(*this) - by; }
    device_ptr<T> operator&() const { return device_ptr<T>(raw_); }

private:
    T* raw_;
};

template <typename T> T* raw_pointer_cast(device_ptr<T> pointer) { return pointer.get(); }
template <typename T> T* raw_pointer_cast(T* pointer) { return pointer; }
template <typename T> device_ptr<T> device_pointer_cast(T* pointer) { return device_ptr<T>(pointer); }

template <typename T>
class device_vector {
public:
    typedef T value_type;
    typedef size_t size_type;
    typedef ptrdiff_t difference_type;
    typedef device_ptr<T> pointer, iterator;
    typedef device_ptr<const T> const_pointer, const_iterator;
    typedef device_reference<T> reference;
    typedef device_reference<const T> const_reference;

    device_vector() = default;
    explicit device_vector(size_t count, const T& value = T()) { resize(count, value); }
    device_vector(const device_vector& other) { assign(other.begin(), other.end()); }
    device_vector(device_vector&& other) noexcept { swap(other); }
    template <typename A> device_vector(const std::vector<T, A>& other) { assign(other.begin(), other.end()); }
    template <typename It, typename = typename std::iterator_traits<It>::iterator_category>
    device_vector(It first, It last) { assign(first, last); }
    ~device_vector() { cudaFree(raw_); }

    // These keep the memory if it is large enough, so that pointers to it stay valid.
    device_vector& operator=(const device_vector& other) {
        if (this != &other) assign(other.begin(), other.end());
        return *this;
    }
    device_vector& operator=(device_vector&& other) noexcept { swap(other); return *this; }
    template <typename A> device_vector& operator=(const std::vector<T, A>& other) {
        assign(other.begin(), other.end());
        return *this;
    }
    template <typename U> void assign(device_ptr<U> first, device_ptr<U> last) {
        make_room(last - first, 0);
        detail::transfer(raw_, first.get(), size_ = last - first, cudaMemcpyDeviceToDevice);
    }
    template <typename It, typename = typename std::iterator_traits<It>::iterator_category>
    void assign(It first, It last) {
        const size_t count = std::distance(first, last);
        make_room(count, 0);
        const std::unique_ptr<T[]> values(new T[count]);
        std::copy(first, last, values.get());
        detail::transfer(raw_, values.get(), size_ = count, cudaMemcpyHostToDevice);
    }
    void assign(size_t count, const T& value) { clear(); resize(count, value); }

    void resize(size_t count, const T& value = T()) {
        make_room(count, std::min(size_, count));
        if (count > size_) {
            const std::unique_ptr<T[]> values(new T[count - size_]);
            std::fill_n(values.get(), count - size_, value);
            detail::transfer(raw_ + size_, values.get(), count - size_, cudaMemcpyHostToDevice);
        }
        size_ = count;
    }
    void reserve(size_t count) { make_room(count, size_); }
    void shrink_to_fit() {}
    void clear() { size_ = 0; }
    void push_back(const T& value) {
        if (size_ == capacity_) reserve(std::max<size_t>(16, 2 * size_));
        detail::transfer(raw_ + size_++, &value, 1, cudaMemcpyHostToDevice);
    }
    void pop_back() { --size_; }
    void erase(iterator first, iterator last) {
        const device_vector rest(last, end());
        detail::transfer(first.get(), rest.raw_, rest.size_, cudaMemcpyDeviceToDevice);
        size_ -= last - first;
    }
    void swap(device_vector& other) noexcept {
        std::swap(raw_, other.raw_);
        std::swap(size_, other.size_);
        std::swap(capacity_, other.capacity_);
    }

    size_t size() const { return size_; }
    size_t capacity() const { return capacity_; }
    bool empty() const { return size_ == 0; }
    iterator begin() { return iterator(raw_); }
    iterator end() { return iterator(raw_ + size_); }
    const_iterator begin() const { return const_iterator(raw_); }
    const_iterator end() const { return const_iterator(raw_ + size_); }
    const_iterator cbegin() const { return begin(); }
    const_iterator cend() const { return end(); }
    pointer data() { return begin(); }
    const_pointer data() const { return begin(); }
    reference operator[](size_t i) { return reference(raw_ + i); }
    const_reference operator[](size_t i) const { return const_reference(raw_ + i); }
    reference front() { return (*this)[0]; }
    reference back() { return (*this)[size_ - 1]; }
    const_reference front() const { return (*this)[0]; }
    const_reference back() const { return (*this)[size_ - 1]; }

private:
    void make_room(size_t count, size_t keep) {
        if (count <= capacity_) return;
        T* larger = nullptr;
        if (cudaMalloc(&larger, count * sizeof(T)) != cudaSuccess) throw std::bad_alloc();
        detail::transfer(larger, raw_, keep, cudaMemcpyDeviceToDevice);
        cudaFree(raw_);
        raw_ = larger;
        capacity_ = count;
    }
    T* raw_ = nullptr;
    size_t size_ = 0, capacity_ = 0;
};

template <typename T>
class host_vector : public std::vector<T> {
public:
    using std::vector<T>::vector;
    host_vector() = default;
    host_vector(const std::vector<T>& other) : std::vector<T>(other) {}
    host_vector(const device_vector<T>& other) { *this = other; }
    template <typename U> host_vector(device_ptr<U> first, device_ptr<U> last) : std::vector<T>(last - first) {
        detail::transfer(this->data(), first.get(), this->size(), cudaMemcpyDeviceToHost);
    }
    host_vector& operator=(const device_vector<T>& other) {
        this->resize(other.size());
        detail::transfer(this->data(), other.data().get(), this->size(), cudaMemcpyDeviceToHost);
        return *this;
    }
};
}  // namespace thrust
