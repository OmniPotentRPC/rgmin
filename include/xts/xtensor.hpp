#pragma once

/**
 * \file xts/xtensor.hpp
 * \brief xt::xarray adapter onto the rgmin C ABI (dlpk).
 */

#include "optimize.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>
#include <xtensor/xarray.hpp>

namespace xts {
namespace optimize {
namespace xt {
namespace detail {

inline rgmin_status_t load_x(DLManagedTensorVersioned const* t,
                             ::xt::xarray<double>& xv) {
    if (t == nullptr || t->version.major != DLPACK_MAJOR_VERSION) {
        return RGMIN_INVALID_PARAMETER;
    }
    DLTensor const& dl = t->dl_tensor;
    if (dl.ndim != 1 || dl.shape == nullptr || dl.shape[0] < 0 ||
        dl.dtype.code != static_cast<std::uint8_t>(kDLFloat) ||
        dl.dtype.bits != 64 || dl.dtype.lanes != 1) {
        return RGMIN_INVALID_PARAMETER;
    }
    if (dl.device.device_type != kDLCPU) {
        return RGMIN_UNSUPPORTED_DEVICE;
    }
    if (dl.strides != nullptr && dl.strides[0] != 1) {
        return RGMIN_INVALID_PARAMETER;
    }
    const std::size_t n = static_cast<std::size_t>(dl.shape[0]);
    if (n > std::numeric_limits<std::size_t>::max() / sizeof(double) ||
        dl.byte_offset >
            static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        return RGMIN_INVALID_PARAMETER;
    }
    xv.resize({n});
    if (n == 0) {
        return RGMIN_SUCCESS;
    }
    if (dl.data == nullptr) {
        return RGMIN_INVALID_PARAMETER;
    }
    const auto* base = static_cast<const unsigned char*>(dl.data) +
                       static_cast<std::size_t>(dl.byte_offset);
    std::memcpy(xv.data(), base, n * sizeof(double));
    return RGMIN_SUCCESS;
}

template <class Arr>
inline rgmin_status_t store_g(DLManagedTensorVersioned* g, Arr const& gv) {
    ::xt::xarray<double> probe;
    const rgmin_status_t st = load_x(g, probe);
    if (st != RGMIN_SUCCESS) {
        return st;
    }
    if (gv.size() != probe.size()) {
        return RGMIN_INVALID_PARAMETER;
    }
    if (probe.size() == 0) {
        return RGMIN_SUCCESS;
    }
    auto* base = static_cast<unsigned char*>(g->dl_tensor.data) +
                 static_cast<std::size_t>(g->dl_tensor.byte_offset);
    std::vector<double> flat(static_cast<std::size_t>(probe.size()));
    std::copy(gv.begin(), gv.end(), flat.begin());
    std::memcpy(base, flat.data(), flat.size() * sizeof(double));
    return RGMIN_SUCCESS;
}

struct TensorOwner {
    DLManagedTensorVersioned* ptr = nullptr;
    TensorOwner() = default;
    TensorOwner(const TensorOwner&) = delete;
    TensorOwner& operator=(const TensorOwner&) = delete;
    ~TensorOwner() {
        if (ptr != nullptr) {
            rgmin_tensor_free(ptr);
        }
    }
};

}  // namespace detail

template <class E, class G>
inline Report minimize(E&& eval, G&& grad, ::xt::xarray<double>& x,
                       Control const& ctrl, Method method) {
    if (x.dimension() != 1) {
        throw std::runtime_error(
            "xts::optimize::xt::minimize expects a 1-D xarray");
    }
    const auto n = static_cast<std::size_t>(x.size());
    struct Box {
        E eval;
        G grad;
    };
    Box box{std::forward<E>(eval), std::forward<G>(grad)};
    auto eval_c = [](void* user, DLManagedTensorVersioned const* t,
                     double* value_out) -> rgmin_status_t {
        if (user == nullptr || value_out == nullptr) {
            return RGMIN_INVALID_PARAMETER;
        }
        try {
            ::xt::xarray<double> xv;
            const rgmin_status_t st = detail::load_x(t, xv);
            if (st != RGMIN_SUCCESS) {
                return st;
            }
            *value_out = static_cast<Box*>(user)->eval(xv);
            return RGMIN_SUCCESS;
        } catch (...) {
            return RGMIN_INTERNAL_ERROR;
        }
    };
    auto grad_c = [](void* user, DLManagedTensorVersioned const* t,
                     DLManagedTensorVersioned* g) -> rgmin_status_t {
        if (user == nullptr) {
            return RGMIN_INVALID_PARAMETER;
        }
        try {
            ::xt::xarray<double> xv;
            const rgmin_status_t st = detail::load_x(t, xv);
            if (st != RGMIN_SUCCESS) {
                return st;
            }
            return detail::store_g(g, static_cast<Box*>(user)->grad(xv));
        } catch (...) {
            return RGMIN_INTERNAL_ERROR;
        }
    };
    std::vector<double> buf(x.begin(), x.end());
    detail::TensorOwner owned;
    owned.ptr = borrow_cpu_f64(n == 0 ? nullptr : buf.data(), n);
    if (owned.ptr == nullptr) {
        throw std::runtime_error(
            "xts::optimize::xt::minimize: borrow_cpu_f64 failed");
    }
    Report r = minimize_fn(eval_c, grad_c, &box, owned.ptr, ctrl, method);
    if (x.dimension() != 1 || x.size() != buf.size()) {
        throw std::runtime_error(
            "xts::optimize::xt::minimize: x changed shape during solve");
    }
    std::copy(buf.begin(), buf.end(), x.begin());
    return r;
}

}  // namespace xt
}  // namespace optimize
}  // namespace xts
