// Copyright (c) 2026 Rohit Goswami
// SPDX-License-Identifier: MIT
//
// No process-global mutable state. One atomic claim per solver. The GIL
// is dropped around the native step. Callback exceptions are captured
// and rethrown on the calling thread. Arrays must be float64.

#include <rgmin/optimize.hpp>
#include <rgbind/rgbind.hpp>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace nb = nanobind;

namespace rgbind {
template <>
struct status_traits<rgmin_status_t> {
    static int code(rgmin_status_t value) noexcept {
        switch (value) {
        case RGMIN_SUCCESS:
            return static_cast<int>(Status::ok);
        case RGMIN_INVALID_PARAMETER:
            return static_cast<int>(Status::build);
        case RGMIN_UNAVAILABLE:
            return static_cast<int>(Status::unavailable);
        default:
            return static_cast<int>(Status::other);
        }
    }
};
}  // namespace rgbind

namespace {

using Vector = nb::ndarray<double, nb::c_contig, nb::device::cpu>;
using ConstVector = nb::ndarray<const double, nb::c_contig, nb::device::cpu>;
using AtomicNumbers = nb::ndarray<const std::int32_t, nb::c_contig, nb::device::cpu>;

template <class Array>
std::string shape_text(Array const& array) {
    std::ostringstream out;
    out << "(";
    for (std::size_t i = 0; i < static_cast<std::size_t>(array.ndim()); ++i) {
        if (i != 0) {
            out << ", ";
        }
        out << array.shape(i);
    }
    if (array.ndim() == 1) {
        out << ",";
    }
    out << ")";
    return out.str();
}

template <class Array>
void check_vector(Array const& array, std::size_t expected, char const* name) {
    if (array.ndim() != 1) {
        std::ostringstream message;
        message << name << ": expected shape rank 1, got rank " << array.ndim() << " "
                << shape_text(array);
        throw nb::value_error(message.str().c_str());
    }
    if (static_cast<std::size_t>(array.shape(0)) != expected) {
        std::ostringstream message;
        message << name << ": expected shape (" << expected << ",), got " << shape_text(array);
        throw nb::value_error(message.str().c_str());
    }
}

std::string method_name_from_code(int code) {
    switch (code) {
    case RGMIN_POLAK_RIBIERE:
        return "polak_ribiere";
    case RGMIN_FLETCHER_REEVES:
        return "fletcher_reeves";
    case RGMIN_BFGS:
        return "bfgs";
    case RGMIN_LBFGS:
        return "lbfgs";
    case RGMIN_SR1:
        return "sr1";
    case RGMIN_ADAM:
        return "adam";
    case RGMIN_STEEPEST:
        return "sd";
    case RGMIN_SR2:
        return "sr2";
    case RGMIN_PSO:
        return "pso";
    case RGMIN_HESTENES_STIEFEL:
        return "hestenes_stiefel";
    case RGMIN_DAI_YUAN:
        return "dai_yuan";
    case RGMIN_CONJUGATE_DESCENT:
        return "conjugate_descent";
    case RGMIN_HAGER_ZHANG:
        return "hager_zhang";
    case RGMIN_LIU_STOREY:
        return "liu_storey";
    case RGMIN_FR_PR:
        return "fr_pr";
    case RGMIN_NEWTON:
        return "newton";
    case RGMIN_RFO:
        return "rfo";
    case RGMIN_FIRE:
        return "fire";
    case RGMIN_BB:
        return "bb";
    case RGMIN_DOGLEG:
        return "dogleg";
    case RGMIN_FIRE2:
        return "fire2";
    case RGMIN_QUICKMIN:
        return "quickmin";
    case RGMIN_DIIS:
        return "diis";
    case RGMIN_ODE12R:
        return "ode12r";
    case RGMIN_GROMACS_STEEP:
        return "gromacs_steep";
    case RGMIN_GROMACS_CG:
        return "gromacs_cg";
    case RGMIN_RCG:
        return "rcg";
    case RGMIN_GROMACS_LBFGS:
        return "gromacs_lbfgs";
    case RGMIN_MDMIN:
        return "mdmin";
    default:
        throw nb::value_error("unknown method");
    }
}

std::string method_name(nb::handle method) {
    if (!method || method.is_none()) {
        return "lbfgs";
    }
    if (nb::isinstance<nb::str>(method)) {
        return nb::cast<std::string>(method);
    }
    if (nb::isinstance<nb::int_>(method)) {
        return method_name_from_code(nb::cast<int>(method));
    }
    throw nb::type_error("method must be a string or Method");
}

struct Options {
    std::vector<std::pair<std::string, std::string>> text;
    std::vector<std::pair<std::string, double>> numbers;
    std::vector<std::pair<std::string, long long>> integers;
    std::vector<std::pair<std::string, bool>> flags;
};

Options parse_options(nb::dict const& kwargs) {
    Options out;
    for (auto item : kwargs) {
        std::string key = nb::cast<std::string>(item.first);
        nb::handle value = item.second;
        if (nb::isinstance<nb::bool_>(value)) {
            out.flags.emplace_back(key, nb::cast<bool>(value));
        } else if (nb::isinstance<nb::int_>(value)) {
            // nanobind 3.1 load_i64 returns false on overflow without
            // setting a Python error, so cast throws cast_error.
            long long integer = 0;
            try {
                integer = nb::cast<long long>(value);
            } catch (nb::cast_error const&) {
                throw nb::value_error((key + " is out of range").c_str());
            }
            out.integers.emplace_back(key, integer);
        } else if (nb::isinstance<nb::float_>(value)) {
            out.numbers.emplace_back(key, nb::cast<double>(value));
        } else if (nb::isinstance<nb::str>(value)) {
            out.text.emplace_back(key, nb::cast<std::string>(value));
        } else {
            throw nb::type_error(("option '" + key + "' has an unsupported type").c_str());
        }
    }
    return out;
}

rgmin::SolverConfig config_from(std::string const& method, Options const& options) {
    rgmin::SolverConfig config = [&] {
        try {
            return rgmin::SolverConfig::build(method, options.text, options.numbers,
                                              options.integers, options.flags);
        } catch (std::invalid_argument const& error) {
            throw nb::value_error(error.what());
        }
    }();
    // Python sessions are Euclidean, so an ignored kind is a mistake here.
    std::string const ignored = config.ignored_linesearch();
    if (!ignored.empty()) {
        throw nb::value_error(ignored.c_str());
    }
    std::string const ignored_scale = config.ignored_scale();
    if (!ignored_scale.empty()) {
        throw nb::value_error(ignored_scale.c_str());
    }
    return config;
}

void raise_for_status(rgmin_status_t status, rgbind::CallContext* context) {
    if (context != nullptr && context->has_error()) {
        context->rethrow_if_set();
    }
    if (status == RGMIN_SUCCESS) {
        return;
    }
    char const* raw = rgmin_last_error();
    std::string last = raw == nullptr || raw[0] == '\0' ? std::string("Solver step failed") : raw;
    // The C API reports every runtime failure as RGMIN_INVALID_PARAMETER.
    // The message is rgmin_last_error(), raised here as RuntimeError.
    throw std::runtime_error(last);
}

void construct_solver(rgmin::Solver* self, rgmin::SolverConfig const& config, std::size_t n) {
    auto* created = new (self) rgmin::Solver(config.method(), config.control(), n);
    try {
        config.apply(*created);
    } catch (std::invalid_argument const& error) {
        created->~Solver();
        throw nb::value_error(error.what());
    } catch (...) {
        created->~Solver();
        throw;
    }
}

nb::object owned_copy(double const* data, std::size_t n) {
    auto* copy = new double[n == 0 ? 1 : n];
    if (n != 0 && data != nullptr) {
        std::memcpy(copy, data, n * sizeof(double));
    }
    nb::capsule owner(copy, [](void* pointer) noexcept { delete[] static_cast<double*>(pointer); });
    nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::c_contig> array(copy, {n}, owner);
    return nb::cast(std::move(array));
}

double const* tensor_f64(DLManagedTensorVersioned const* tensor) {
    return reinterpret_cast<double const*>(static_cast<char const*>(tensor->dl_tensor.data) +
                                           tensor->dl_tensor.byte_offset);
}

double* tensor_f64_mut(DLManagedTensorVersioned* tensor) {
    return reinterpret_cast<double*>(static_cast<char*>(tensor->dl_tensor.data) +
                                     tensor->dl_tensor.byte_offset);
}

rgmin_status_t map_trampoline(int code) noexcept {
    switch (static_cast<rgbind::TrampolineStatus>(code)) {
    case rgbind::TrampolineStatus::ok:
        return RGMIN_SUCCESS;
    case rgbind::TrampolineStatus::stopped:
    case rgbind::TrampolineStatus::python_error:
    case rgbind::TrampolineStatus::cxx_error:
    case rgbind::TrampolineStatus::bad_user:
        return RGMIN_INVALID_PARAMETER;
    case rgbind::TrampolineStatus::attach_failed:
        return RGMIN_INTERNAL_ERROR;
    }
    return RGMIN_INTERNAL_ERROR;
}

using EvalEntry = int (*)(void*, DLManagedTensorVersioned const*, double*, DLManagedTensorVersioned*);
using HessEntry = int (*)(void*, DLManagedTensorVersioned const*, DLManagedTensorVersioned*);

struct FgSlot {
    void* trampoline = nullptr;
    EvalEntry entry = nullptr;
};

struct HessSlot {
    FgSlot fg;
    void* hess_trampoline = nullptr;
    HessEntry hess_entry = nullptr;
};

extern "C" rgmin_status_t rgmin_py_evalgrad(void* user, DLManagedTensorVersioned const* coordinates,
                                            double* value, DLManagedTensorVersioned* gradient) {
    auto* slot = static_cast<FgSlot*>(user);
    if (slot == nullptr || slot->entry == nullptr) {
        return RGMIN_INVALID_PARAMETER;
    }
    return map_trampoline(slot->entry(slot->trampoline, coordinates, value, gradient));
}

extern "C" rgmin_status_t rgmin_py_evalgrad_hess(void* user, DLManagedTensorVersioned const* coordinates,
                                                 double* value, DLManagedTensorVersioned* gradient) {
    auto* slot = static_cast<HessSlot*>(user);
    if (slot == nullptr) {
        return RGMIN_INVALID_PARAMETER;
    }
    return rgmin_py_evalgrad(&slot->fg, coordinates, value, gradient);
}

extern "C" rgmin_status_t rgmin_py_hess(void* user, DLManagedTensorVersioned const* coordinates,
                                        DLManagedTensorVersioned* hessian) {
    auto* slot = static_cast<HessSlot*>(user);
    if (slot == nullptr || slot->hess_entry == nullptr) {
        return RGMIN_INVALID_PARAMETER;
    }
    return map_trampoline(slot->hess_entry(slot->hess_trampoline, coordinates, hessian));
}

// std::max(finite, NaN) returns the finite argument, because
// (finite < NaN) is false. A non-finite atom norm has to win.
double max_atom_norm(double const* gradient, std::size_t n) {
    double grad_norm = 0.0;
    for (std::size_t i = 0; i < n; i += 3) {
        std::size_t const end = std::min(i + 3, n);
        double scale = 0.0;
        double sum = 1.0;
        for (std::size_t k = i; k < end; ++k) {
            double const value = std::abs(gradient[k]);
            if (!std::isfinite(value)) {
                return value;
            }
            if (value != 0.0) {
                if (scale < value) {
                    double const ratio = scale / value;
                    sum = 1.0 + sum * ratio * ratio;
                    scale = value;
                } else {
                    double const ratio = value / scale;
                    sum += ratio * ratio;
                }
            }
        }
        double const atom_norm = scale == 0.0 ? 0.0 : scale * std::sqrt(sum);
        if (atom_norm > grad_norm) {
            grad_norm = atom_norm;
        }
    }
    return grad_norm;
}

void copy_gradient(nb::handle gradient, std::size_t n, double* destination) {
    ConstVector grad = nb::cast<ConstVector>(gradient);
    check_vector(grad, n, "gradient");
    std::memcpy(destination, grad.data(), n * sizeof(double));
}

void read_gradient(nb::handle gradient, std::size_t n, double* destination) {
    ConstVector grad = nb::cast<ConstVector>(gradient);
    check_vector(grad, n, "gradient");
    double const* source = grad.data();
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(source[i])) {
            throw rgbind::NumericalError("f_and_grad returned a non-finite gradient");
        }
    }
    std::memcpy(destination, source, n * sizeof(double));
}

void read_hessian(nb::handle value, std::size_t n, double* destination) {
    ConstVector hess = nb::cast<ConstVector>(value);
    std::size_t const nn = n * n;
    if (hess.ndim() == 1) {
        check_vector(hess, nn, "hessian");
    } else if (hess.ndim() == 2 && static_cast<std::size_t>(hess.shape(0)) == n &&
               static_cast<std::size_t>(hess.shape(1)) == n) {
        // Row-major n by n.
    } else {
        std::ostringstream message;
        message << "hessian: expected shape (" << n << ", " << n << ") or (" << nn
                << ",), got " << shape_text(hess);
        throw nb::value_error(message.str().c_str());
    }
    double const* source = hess.data();
    for (std::size_t i = 0; i < nn; ++i) {
        if (!std::isfinite(source[i])) {
            throw rgbind::NumericalError("hessian returned a non-finite entry");
        }
    }
    std::memcpy(destination, source, nn * sizeof(double));
}

rgmin::Report finish_step(rgmin_status_t status, rgmin_report_t const& out, rgbind::CallContext* context) {
    raise_for_status(status, context);
    if (!std::isfinite(out.value)) {
        throw rgbind::NumericalError("Solver produced a non-finite value");
    }
    return rgmin::Report{out.value, out.steps, out.grad_norm, out.stop, out.converged != 0};
}

// A zero budget takes no step, and the C API has no evaluation without
// one. The report is f_and_grad at x0 judged as rgmin's Control::classify
// judges a Euclidean gradient: below gtol, then under the noise floor
// c * sqrt(n) * eps_g (c = 3 unless noise_c is positive), else the spent
// budget. project_rigid does not project this gradient, so a start whose
// only gradient is rigid motion reads the larger norm.
rgmin::Report zero_budget_report(nb::callable function, Vector x, rgmin::Control const& control,
                                 rgmin::Method method) {
    std::size_t const n = static_cast<std::size_t>(x.shape(0));
    nb::object result = function(owned_copy(x.data(), n));
    if (!nb::isinstance<nb::tuple>(result) || nb::len(result) != 2) {
        throw nb::type_error("f_and_grad must return (value, gradient)");
    }
    double const value = nb::cast<double>(result[0]);
    if (!std::isfinite(value)) {
        throw rgbind::NumericalError("f_and_grad returned a non-finite value");
    }
    std::vector<double> gradient(n);
    double grad_norm = 0.0;
    if (method == rgmin::Method::GromacsSteep || method == rgmin::Method::GromacsCg ||
        method == rgmin::Method::GromacsLbfgs) {
        // read_gradient rejects a non-finite component before the
        // reduction, which would hide a max that drops NaN.
        copy_gradient(result[1], n, gradient.data());
        grad_norm = max_atom_norm(gradient.data(), n);
        if (!std::isfinite(grad_norm)) {
            throw rgbind::NumericalError("non-finite max-atom gradient norm");
        }
    } else {
        read_gradient(result[1], n, gradient.data());
        double squares = 0.0;
        for (double g : gradient) {
            squares += g * g;
        }
        grad_norm = std::sqrt(squares);
    }
    bool const converged = grad_norm < control.gtol;
    rgmin_stop_t stop = RGMIN_STOP_BUDGET;
    if (converged) {
        stop = RGMIN_STOP_TOLERANCE;
    } else if (std::isfinite(control.noise_eps) && control.noise_eps > 0.0) {
        double const c =
            std::isfinite(control.noise_c) && control.noise_c > 0.0 ? control.noise_c : 3.0;
        if (grad_norm < c * std::sqrt(static_cast<double>(n)) * control.noise_eps) {
            stop = RGMIN_STOP_NOISE_FLOOR;
        }
    }
    return rgmin::Report{value, 0, grad_norm, stop, converged};
}

DLManagedTensorVersioned* borrow_x(Vector x, std::size_t n) {
    DLManagedTensorVersioned* tensor = rgmin_tensor_borrow_cpu_f64(x.data(), n);
    if (tensor == nullptr) {
        char const* message = rgmin_last_error();
        throw nb::value_error(message != nullptr ? message : "rgmin_tensor_borrow_cpu_f64 failed");
    }
    return tensor;
}

// `first_point`, when given, receives the first point the objective is
// asked about. A fresh session projects its start onto the bounds before
// it evaluates, so that point is the start a run is measured from.
rgmin::Report step_recording(rgmin::Solver& solver, nb::callable function, Vector x,
                             std::vector<double>* first_point) {
    std::size_t const n = solver.dim();
    check_vector(x, n, "x");
    rgbind::Claim claim(solver.busy(), "Solver");
    rgbind::CallContext context;
    auto callback = [&](DLManagedTensorVersioned const* coordinates, double* value,
                        DLManagedTensorVersioned* gradient) {
        if (coordinates == nullptr || gradient == nullptr || value == nullptr ||
            coordinates->dl_tensor.data == nullptr || gradient->dl_tensor.data == nullptr) {
            throw std::invalid_argument("f_and_grad received a null tensor");
        }
        if (first_point != nullptr && first_point->empty()) {
            double const* const at = tensor_f64(coordinates);
            first_point->assign(at, at + n);
        }
        nb::object point = owned_copy(tensor_f64(coordinates), n);
        nb::object result = function(point);
        if (!nb::isinstance<nb::tuple>(result) || nb::len(result) != 2) {
            throw nb::type_error("f_and_grad must return (value, gradient)");
        }
        double scalar = nb::cast<double>(result[0]);
        if (!std::isfinite(scalar)) {
            throw rgbind::NumericalError("f_and_grad returned a non-finite value");
        }
        *value = scalar;
        read_gradient(result[1], n, tensor_f64_mut(gradient));
    };
    using Callback = decltype(callback);
    rgbind::trampoline<Callback> tramp(std::move(callback), &context, true);
    FgSlot slot;
    slot.trampoline = &tramp;
    slot.entry = &rgbind::trampoline<Callback>::entry<DLManagedTensorVersioned const*, double*,
                                                      DLManagedTensorVersioned*>;
    DLManagedTensorVersioned* tensor = borrow_x(x, n);
    rgmin_report_t out{};
    rgmin_status_t status = RGMIN_SUCCESS;
    {
        nb::gil_scoped_release release;
        status = rgmin_solver_step_fg(solver.raw(), &rgmin_py_evalgrad, &slot, tensor, &out);
    }
    rgmin_tensor_free(tensor);
    return finish_step(status, out, &context);
}

rgmin::Report step_python(rgmin::Solver& solver, nb::callable function, Vector x) {
    return step_recording(solver, function, x, nullptr);
}

rgmin::Report step_hess_python(rgmin::Solver& solver, nb::callable function, nb::callable hessian,
                               Vector x) {
    std::size_t const n = solver.dim();
    check_vector(x, n, "x");
    rgbind::Claim claim(solver.busy(), "Solver");
    rgbind::CallContext context;
    auto callback = [&](DLManagedTensorVersioned const* coordinates, double* value,
                        DLManagedTensorVersioned* gradient) {
        if (coordinates == nullptr || gradient == nullptr || value == nullptr ||
            coordinates->dl_tensor.data == nullptr || gradient->dl_tensor.data == nullptr) {
            throw std::invalid_argument("f_and_grad received a null tensor");
        }
        nb::object point = owned_copy(tensor_f64(coordinates), n);
        nb::object result = function(point);
        if (!nb::isinstance<nb::tuple>(result) || nb::len(result) != 2) {
            throw nb::type_error("f_and_grad must return (value, gradient)");
        }
        double scalar = nb::cast<double>(result[0]);
        if (!std::isfinite(scalar)) {
            throw rgbind::NumericalError("f_and_grad returned a non-finite value");
        }
        *value = scalar;
        read_gradient(result[1], n, tensor_f64_mut(gradient));
    };
    auto hess_callback = [&](DLManagedTensorVersioned const* coordinates,
                             DLManagedTensorVersioned* hessian_out) {
        if (coordinates == nullptr || hessian_out == nullptr ||
            coordinates->dl_tensor.data == nullptr || hessian_out->dl_tensor.data == nullptr) {
            throw std::invalid_argument("hessian received a null tensor");
        }
        nb::object point = owned_copy(tensor_f64(coordinates), n);
        nb::object result = hessian(point);
        read_hessian(result, n, tensor_f64_mut(hessian_out));
    };
    using Callback = decltype(callback);
    using HessCallback = decltype(hess_callback);
    rgbind::trampoline<Callback> tramp(std::move(callback), &context, true);
    rgbind::trampoline<HessCallback> hess_tramp(std::move(hess_callback), &context, true);
    HessSlot slot;
    slot.fg.trampoline = &tramp;
    slot.fg.entry = &rgbind::trampoline<Callback>::entry<DLManagedTensorVersioned const*, double*,
                                                         DLManagedTensorVersioned*>;
    slot.hess_trampoline = &hess_tramp;
    slot.hess_entry = &rgbind::trampoline<HessCallback>::entry<DLManagedTensorVersioned const*,
                                                               DLManagedTensorVersioned*>;
    DLManagedTensorVersioned* tensor = borrow_x(x, n);
    rgmin_report_t out{};
    rgmin_status_t status = RGMIN_SUCCESS;
    {
        nb::gil_scoped_release release;
        status = rgmin_solver_step_hess_fg(solver.raw(), &rgmin_py_evalgrad_hess, &rgmin_py_hess,
                                           &slot, tensor, &out);
    }
    rgmin_tensor_free(tensor);
    return finish_step(status, out, &context);
}

}  // namespace

NB_MODULE(_core, m) {
    m.attr("__version__") = rgmin_version();
    m.doc() = "Free-threaded bindings for the rgmin geometry optimizer.";
    rgbind::install_policy(m);
    nb::object unmet_type = nb::steal(PyErr_NewExceptionWithDoc(
        "rgmin._core.StopUnmetError",
        "Raised when ``error_on_unmet`` is set and the run stops short of its "
        "criterion. ``report`` is the ``Report`` of that stop.",
        PyExc_RuntimeError, nullptr));
    if (!unmet_type.is_valid()) {
        throw nb::python_error();
    }
    m.attr("StopUnmetError") = unmet_type;
    nb::register_exception_translator([](std::exception_ptr const& ptr, void*) {
        try {
            std::rethrow_exception(ptr);
        } catch (rgmin::StopUnmetError const& error) {
            nb::object type = nb::module_::import_("rgmin._core").attr("StopUnmetError");
            nb::object instance = type(error.what());
            rgmin::Report report = error.report();
            instance.attr("report") = nb::cast(std::move(report));
            PyErr_SetObject(type.ptr(), instance.ptr());
        } catch (rgmin::NotConverged const& error) {
            nb::object type = nb::module_::import_("rgmin._core").attr("NotConverged");
            nb::object instance = type(error.what());
            instance.attr("_report") = nb::cast(error.report());
            PyErr_SetObject(type.ptr(), instance.ptr());
        }
    });

    nb::enum_<rgmin_method_t>(m, "Method", nb::is_arithmetic(),
                              "Geometry-optimization method. Members are UPPER_SNAKE. "
                              "CamelCase names are aliases of the same values.")
        .value("POLAK_RIBIERE", RGMIN_POLAK_RIBIERE)
        .value("FLETCHER_REEVES", RGMIN_FLETCHER_REEVES)
        .value("BFGS", RGMIN_BFGS)
        .value("LBFGS", RGMIN_LBFGS)
        .value("SR1", RGMIN_SR1)
        .value("ADAM", RGMIN_ADAM)
        .value("STEEPEST", RGMIN_STEEPEST)
        .value("SR2", RGMIN_SR2)
        .value("PSO", RGMIN_PSO)
        .value("HESTENES_STIEFEL", RGMIN_HESTENES_STIEFEL)
        .value("DAI_YUAN", RGMIN_DAI_YUAN)
        .value("CONJUGATE_DESCENT", RGMIN_CONJUGATE_DESCENT)
        .value("HAGER_ZHANG", RGMIN_HAGER_ZHANG)
        .value("LIU_STOREY", RGMIN_LIU_STOREY)
        .value("FR_PR", RGMIN_FR_PR)
        .value("NEWTON", RGMIN_NEWTON)
        .value("RFO", RGMIN_RFO)
        .value("FIRE", RGMIN_FIRE)
        .value("BB", RGMIN_BB)
        .value("DOGLEG", RGMIN_DOGLEG)
        .value("FIRE2", RGMIN_FIRE2)
        .value("QUICK_MIN", RGMIN_QUICKMIN)
        .value("DIIS", RGMIN_DIIS)
        .value("ODE12R", RGMIN_ODE12R)
        .value("GROMACS_STEEP", RGMIN_GROMACS_STEEP)
        .value("GROMACS_CG", RGMIN_GROMACS_CG)
        .value("RCG", RGMIN_RCG)
        .value("GROMACS_LBFGS", RGMIN_GROMACS_LBFGS)
        .value("MDMIN", RGMIN_MDMIN)
        .value("PolakRibiere", RGMIN_POLAK_RIBIERE)
        .value("FletcherReeves", RGMIN_FLETCHER_REEVES)
        .value("Bfgs", RGMIN_BFGS)
        .value("Lbfgs", RGMIN_LBFGS)
        .value("Sr1", RGMIN_SR1)
        .value("Adam", RGMIN_ADAM)
        .value("Steepest", RGMIN_STEEPEST)
        .value("Sr2", RGMIN_SR2)
        .value("Pso", RGMIN_PSO)
        .value("HestenesStiefel", RGMIN_HESTENES_STIEFEL)
        .value("DaiYuan", RGMIN_DAI_YUAN)
        .value("ConjugateDescent", RGMIN_CONJUGATE_DESCENT)
        .value("HagerZhang", RGMIN_HAGER_ZHANG)
        .value("LiuStorey", RGMIN_LIU_STOREY)
        .value("FrPr", RGMIN_FR_PR)
        .value("Newton", RGMIN_NEWTON)
        .value("Rfo", RGMIN_RFO)
        .value("Fire", RGMIN_FIRE)
        .value("Bb", RGMIN_BB)
        .value("Dogleg", RGMIN_DOGLEG)
        .value("Fire2", RGMIN_FIRE2)
        .value("QuickMin", RGMIN_QUICKMIN)
        .value("Diis", RGMIN_DIIS)
        .value("Ode12r", RGMIN_ODE12R)
        .value("GromacsSteep", RGMIN_GROMACS_STEEP)
        .value("GromacsCg", RGMIN_GROMACS_CG)
        .value("Rcg", RGMIN_RCG)
        .value("GromacsLbfgs", RGMIN_GROMACS_LBFGS)
        .value("MdMin", RGMIN_MDMIN);

    nb::enum_<rgmin_stop_t>(m, "Stop", nb::is_arithmetic(),
                            "Why a step or a run ended. Members are UPPER_SNAKE. "
                            "CamelCase names are aliases of the same values.")
        .value("TOLERANCE", RGMIN_STOP_TOLERANCE)
        .value("NOISE_FLOOR", RGMIN_STOP_NOISE_FLOOR)
        .value("STEP_TOLERANCE", RGMIN_STOP_STEP_TOLERANCE)
        .value("BUDGET", RGMIN_STOP_BUDGET)
        .value("LINE_SEARCH", RGMIN_STOP_LINE_SEARCH)
        .value("LINE_SEARCH_ROUNDING", RGMIN_STOP_LINE_SEARCH_ROUNDING)
        .value("POLISH_UNMET", RGMIN_STOP_POLISH_UNMET)
        .value("ENERGY_TOLERANCE", RGMIN_STOP_ENERGY_TOLERANCE)
        .value("EVAL_BUDGET", RGMIN_STOP_EVAL_BUDGET)
        .value("MACHINE_PRECISION", RGMIN_STOP_MACHINE_PRECISION)
        .value("OBSERVER", RGMIN_STOP_OBSERVER)
        .value("Tolerance", RGMIN_STOP_TOLERANCE)
        .value("NoiseFloor", RGMIN_STOP_NOISE_FLOOR)
        .value("StepTolerance", RGMIN_STOP_STEP_TOLERANCE)
        .value("Budget", RGMIN_STOP_BUDGET)
        .value("LineSearch", RGMIN_STOP_LINE_SEARCH)
        .value("LineSearchRounding", RGMIN_STOP_LINE_SEARCH_ROUNDING)
        .value("PolishUnmet", RGMIN_STOP_POLISH_UNMET)
        .value("EnergyTolerance", RGMIN_STOP_ENERGY_TOLERANCE)
        .value("EvalBudget", RGMIN_STOP_EVAL_BUDGET)
        .value("MachinePrecision", RGMIN_STOP_MACHINE_PRECISION)
        .value("Observer", RGMIN_STOP_OBSERVER);

    nb::class_<rgmin::Report>(m, "Report", "Result of one optimizer step or of ``minimize``.")
        .def_prop_ro("value", [](rgmin::Report const& report) { return report.value; },
                     "Scalar value at the accepted point.")
        .def_prop_ro("steps", [](rgmin::Report const& report) { return report.steps; },
                     "Number of oracle evaluations used.")
        .def_prop_ro("grad_norm", [](rgmin::Report const& report) { return report.grad_norm; },
                     "Norm of the gradient.")
        .def_prop_ro("stop", [](rgmin::Report const& report) { return report.stop; },
                     "The ``Stop`` reason.")
        .def("converged",
             [](rgmin::Report const& report) { return report.stop == RGMIN_STOP_TOLERANCE; },
             "True when ``stop`` is ``TOLERANCE``.");
    unmet_type.attr("report") = nb::cast(rgmin::Report{});

    nb::object not_converged = nb::steal(PyErr_NewExceptionWithDoc(
        "rgmin._core.NotConverged",
        "Raised when ``require_convergence`` is set and the gradient norm is "
        "still above ``gtol``. ``report`` is the terminal ``Report``.",
        PyExc_RuntimeError, nullptr));
    if (!not_converged.is_valid()) {
        throw nb::python_error();
    }
    m.attr("NotConverged") = not_converged;
    nb::object not_converged_report = nb::cpp_function(
        [](nb::handle self) -> nb::object {
            if (!nb::hasattr(self, "_report")) {
                throw nb::attribute_error("'NotConverged' object has no attribute 'report'");
            }
            return self.attr("_report");
        },
        nb::is_method(), nb::is_getter(), nb::scope(not_converged), nb::name("report"),
        nb::sig("def report(self) -> Report"), "The terminal ``Report`` of the unconverged run.");
    not_converged.attr("report") =
        nb::module_::import_("builtins").attr("property")(not_converged_report);

    nb::class_<rgmin::SolverConfig>(m, "SolverConfig",
                                    "Validated, immutable optimizer options. Unknown keywords raise "
                                    "``ValueError`` listing the valid options. "
                                    "A Cartesian solver installs a per-atom cap of 0.2 "
                                    "(ASE maxstep, eOn max_move) unless the method already "
                                    "limits the step. BFGS, dogleg, and FIRE 2.0 start without "
                                    "that cap. ``maxstep`` or ``atom_maxmove`` replaces it on "
                                    "every method. A non-positive value clears it. A positive "
                                    "``maxmove`` is the Euclidean step limit and leaves the "
                                    "per-atom default off. ``h0`` and ``linesearch=\"ase\"`` "
                                    "are opt-in: ``h0`` scales the initial inverse Hessian of "
                                    "BFGS and L-BFGS, and ``linesearch=\"ase\"`` runs a port of "
                                    "ASE's line search on those two methods, with ``stpmax`` "
                                    "bounding its step multiplier. Omitting both leaves the "
                                    "session defaults. ``cg_probe`` is the secant probe length "
                                    "of a conjugate-gradient method; omitted, that method "
                                    "line-searches. Zero clears it. A negative, NaN, or "
                                    "infinite length is rejected and leaves any installed probe "
                                    "in place. Another method rejects it.")
        .def(
            "__init__",
            [](rgmin::SolverConfig* self, nb::object method, nb::kwargs kwargs) {
                new (self) rgmin::SolverConfig(
                    config_from(method_name(method), parse_options(nb::dict(kwargs))));
            },
            nb::sig("def __init__(self, method: str | Method = 'lbfgs', **kwargs) -> None"))
        .def_prop_ro("method",
                     [](rgmin::SolverConfig const& config) {
                         return static_cast<rgmin_method_t>(config.method());
                     })
        .def_prop_ro("method_name",
                     [](rgmin::SolverConfig const& config) { return config.method_name(); })
        .def("error_on_unmet", &rgmin::SolverConfig::error_on_unmet,
             "Whether an unmet stop raises.")
        .def("backward_polish", &rgmin::SolverConfig::backward_polish,
             "Whether a Hessian one-shot polishes to the backward-error floor.")
        .def("require_convergence", &rgmin::SolverConfig::require_convergence,
             "Whether a run still above ``gtol`` raises ``NotConverged``.")
        .def_static("valid_options", &rgmin::SolverConfig::valid_options)
        .def_static("valid_methods", &rgmin::SolverConfig::valid_methods);

    nb::class_<rgmin::Solver>(m, "Solver", "Move-only optimizer bound to one coordinate length.")
        .def(
            "__init__",
            [](rgmin::Solver* self, std::size_t n, rgmin::SolverConfig const& config) {
                construct_solver(self, config, n);
            },
            nb::arg("n"), nb::arg("config"))
        .def_prop_ro("dim", &rgmin::Solver::dim)
        .def_prop_ro(
            "evals",
            [](rgmin::Solver& solver) {
                rgbind::Claim claim(solver.busy(), "Solver");
                return solver.evals();
            },
            "Objective evaluations the steps of this solver have made.")
        .def_prop_ro(
            "unresolved_curvature",
            [](rgmin::Solver& solver) -> std::optional<std::tuple<double, double, double>> {
                rgbind::Claim claim(solver.busy(), "Solver");
                auto const doubt = solver.unresolved_curvature();
                if (!doubt) {
                    return std::nullopt;
                }
                return std::make_tuple(doubt->hessian, doubt->measured, doubt->error);
            },
            "Doubt of the last ``step_hess`` about its minimum, or ``None``: a curvature "
            "below zero in the Hessian, the one the gradient gives, and its error.")
        .def_prop_ro("method",
                     [](rgmin::Solver const& solver) {
                         return static_cast<rgmin_method_t>(solver.method());
                     })
        .def("step", &step_python, nb::arg("f_and_grad"), nb::arg("x").noconvert(),
             nb::sig("def step(self, f_and_grad: collections.abc.Callable[[ndarray[dtype=float64]], "
                     "tuple[float, ndarray[dtype=float64]]], x: ndarray[dtype=float64]) -> Report"),
             "Take one step. ``f_and_grad(x)`` returns ``(value, gradient)``.")
        .def("step_hess", &step_hess_python, nb::arg("f_and_grad"), nb::arg("hessian"),
             nb::arg("x").noconvert(),
             nb::sig("def step_hess(self, f_and_grad: collections.abc.Callable[[ndarray[dtype=float64]], "
                     "tuple[float, ndarray[dtype=float64]]], hessian: collections.abc.Callable[["
                     "ndarray[dtype=float64]], ndarray[dtype=float64]], "
                     "x: ndarray[dtype=float64]) -> Report"),
             "One Newton, RFO, or dogleg step. ``hessian(x)`` returns an ``(n, n)`` matrix.")
        .def(
            "forget",
            [](rgmin::Solver& solver) {
                rgbind::Claim claim(solver.busy(), "Solver");
                solver.forget();
            },
            "Drop the method memory. The next step starts from the point it is given.")
        .def(
            "pair_count",
            [](rgmin::Solver& solver) {
                rgbind::Claim claim(solver.busy(), "Solver");
                return solver.pair_count();
            },
            "Stored L-BFGS pairs.")
        .def(
            "push_pair",
            [](rgmin::Solver& solver, nb::handle s_obj, nb::handle y_obj) {
                rgbind::Claim claim(solver.busy(), "Solver");
                auto take = [](nb::handle obj, char const* name) {
                    // convert=false: a float32 array or a strided view is refused
                    // rather than silently copied into a float64 vector.
                    nb::ndarray<double, nb::ndim<1>, nb::c_contig> array;
                    if (!nb::try_cast(obj, array, false)) {
                        throw nb::type_error((std::string(name) +
                                              " must be a C-contiguous one-dimensional float64 array")
                                                 .c_str());
                    }
                    return std::vector<double>(array.data(), array.data() + array.size());
                };
                std::vector<double> s = take(s_obj, "s");
                std::vector<double> y = take(y_obj, "y");
                if (s.size() != y.size() || s.size() != solver.dim()) {
                    throw nb::value_error("push_pair vectors must have length dim");
                }
                if (solver.push_pair(s.data(), y.data(), s.size()) != 0) {
                    char const* msg = rgmin_last_error();
                    throw nb::value_error(msg != nullptr && *msg != '\0' ? msg : "push_pair failed");
                }
            },
            nb::arg("s"), nb::arg("y"),
            "Store one L-BFGS pair ``(s, y)``. Each vector must be a C-contiguous float64 "
            "array of length ``dim``; any other dtype or layout raises ``TypeError``. "
            "A pair the curvature gate rejects is declined.")
        .def(
            "set_maxmove",
            [](rgmin::Solver& solver, double cap) {
                rgbind::Claim claim(solver.busy(), "Solver");
                solver.set_maxmove(cap);
            },
            nb::arg("cap"), "Euclidean step cap. A negative or infinite value clears every cap.")
        .def(
            "set_atom_maxmove",
            [](rgmin::Solver& solver, double cap) {
                rgbind::Claim claim(solver.busy(), "Solver");
                solver.set_atom_maxmove(cap);
            },
            nb::arg("cap"),
            "Per-atom step cap. A non-positive value clears it.")
        .def(
            "set_lbfgs_scaled",
            [](rgmin::Solver& solver, double cap) {
                rgbind::Claim claim(solver.busy(), "Solver");
                if (solver.set_lbfgs_scaled(cap) != 0) {
                    char const* msg = rgmin_last_error();
                    throw nb::value_error(msg ? msg : "set_lbfgs_scaled failed");
                }
            },
            nb::arg("cap"),
            "ASE length control. A non-positive cap restores 0.2.")
        .def(
            "set_fixed_h0",
            [](rgmin::Solver& solver, double h0) {
                rgbind::Claim claim(solver.busy(), "Solver");
                if (solver.set_fixed_h0(h0) != 0) {
                    char const* msg = rgmin_last_error();
                    throw nb::value_error(msg ? msg : "set_fixed_h0 failed");
                }
            },
            nb::arg("h0"),
            "Initial inverse-Hessian scale on BFGS or L-BFGS. A non-positive or non-finite "
            "value is refused.")
        .def(
            "set_fire_config",
            [](rgmin::Solver& solver, double dt, double dt_max, std::size_t n_min, double f_inc,
               double f_dec, double alpha, double f_alpha) {
                rgbind::Claim claim(solver.busy(), "Solver");
                if (solver.set_fire_config(dt, dt_max, n_min, f_inc, f_dec, alpha, f_alpha) != 0) {
                    char const* msg = rgmin_last_error();
                    throw nb::value_error(msg ? msg : "set_fire_config failed");
                }
            },
            nb::arg("dt"), nb::arg("dt_max"), nb::arg("n_min"), nb::arg("f_inc"), nb::arg("f_dec"),
            nb::arg("alpha"), nb::arg("f_alpha"),
            "FIRE integrator parameters. The velocity is cleared.")
        .def(
            "set_fire_preset",
            [](rgmin::Solver& solver, std::string const& name) {
                rgbind::Claim claim(solver.busy(), "Solver");
                rgmin_fire_preset_t preset = RGMIN_FIRE_PRESET_DEFAULT;
                if (name == "guenole2020" || name == "fire2") {
                    preset = RGMIN_FIRE_PRESET_GUENOLE2020;
                } else if (name != "default") {
                    throw nb::value_error("fire preset must be default or guenole2020");
                }
                if (solver.set_fire_preset(preset) != 0) {
                    char const* msg = rgmin_last_error();
                    throw nb::value_error(msg ? msg : "set_fire_preset failed");
                }
            },
            nb::arg("name"), "FIRE 2.0 parameter set. ``guenole2020`` is Table 1 of Guenole 2020.")
        .def(
            "set_fire_abc",
            [](rgmin::Solver& solver, bool on) {
                rgbind::Claim claim(solver.busy(), "Solver");
                if (solver.set_fire_abc(on) != 0) {
                    char const* msg = rgmin_last_error();
                    throw nb::value_error(msg ? msg : "set_fire_abc failed");
                }
            },
            nb::arg("on"), "ABC-FIRE on a FIRE 2.0 session.");

    m.def(
        "minimize",
        [](nb::callable function, nb::handle x0_obj, nb::handle method, nb::kwargs kwargs) {
            nb::object callback = nb::none();
            nb::dict filtered;
            for (auto item : kwargs) {
                std::string key = nb::cast<std::string>(item.first);
                if (key == "callback") {
                    callback = nb::borrow(item.second);
                } else {
                    filtered[item.first] = item.second;
                }
            }
            bool const has_callback = !callback.is_none();
            if (has_callback && !nb::isinstance<nb::callable>(callback)) {
                throw nb::type_error("callback must be callable");
            }
            Vector x0;
            try {
                x0 = nb::cast<Vector>(x0_obj, false);
            } catch (nb::cast_error const&) {
                throw nb::type_error("x0 must be a contiguous float64 array");
            }
            if (x0.ndim() != 1) {
                std::ostringstream message;
                message << "x0: expected shape rank 1, got rank " << x0.ndim() << " "
                        << shape_text(x0);
                throw nb::value_error(message.str().c_str());
            }
            rgmin::SolverConfig config =
                config_from(method_name(method), parse_options(filtered));
            std::size_t const n = static_cast<std::size_t>(x0.shape(0));
            rgmin::Solver solver(config.method(), config.control(), n);
            try {
                config.apply(solver);
            } catch (std::invalid_argument const& error) {
                throw nb::value_error(error.what());
            }
            std::size_t const budget = config.control().maxiter;
            rgmin::Report report{};
            if (budget == 0) {
                report = zero_budget_report(function, x0, config.control(), config.method());
            } else {
                std::vector<double> start;
                std::vector<double> previous;
                nb::object simple_namespace;
                if (has_callback) {
                    previous.assign(x0.data(), x0.data() + n);
                    simple_namespace = nb::module_::import_("types").attr("SimpleNamespace");
                }
                bool const every_step = has_callback && config.method() == rgmin::Method::Pso;
                for (std::size_t i = 0; i < budget; ++i) {
                    report = step_recording(solver, function, x0, &start);
                    if (has_callback &&
                        (every_step ||
                         std::memcmp(previous.data(), x0.data(), n * sizeof(double)) != 0)) {
                        double step_length = 0.0;
                        for (std::size_t k = 0; k < n; ++k) {
                            double const delta = x0.data()[k] - previous[k];
                            step_length += delta * delta;
                        }
                        step_length = std::sqrt(step_length);
                        previous.assign(x0.data(), x0.data() + n);
                        nb::object state = simple_namespace();
                        state.attr("x") = owned_copy(x0.data(), n);
                        state.attr("fun") = nb::float_(report.value);
                        state.attr("nit") = nb::int_(i + 1);
                        state.attr("grad_norm") = nb::float_(report.grad_norm);
                        state.attr("step_length") = nb::float_(step_length);
                        try {
                            callback(state);
                        } catch (nb::python_error& error) {
                            if (error.matches(PyExc_StopIteration)) {
                                report.stop = RGMIN_STOP_OBSERVER;
                                break;
                            }
                            throw;
                        }
                    }
                    if (report.stop != RGMIN_STOP_BUDGET) {
                        break;
                    }
                }
                if (report.stop == RGMIN_STOP_BUDGET && config.method() == rgmin::Method::Lbfgs &&
                    start.size() == n && std::equal(start.begin(), start.end(), x0.data())) {
                    report.stop = RGMIN_STOP_LINE_SEARCH;
                }
            }
            if (config.require_convergence() && !report.converged &&
                report.stop != RGMIN_STOP_OBSERVER) {
                throw rgmin::NotConverged(report);
            }
            if (config.error_on_unmet() &&
                (report.stop == RGMIN_STOP_BUDGET || report.stop == RGMIN_STOP_LINE_SEARCH ||
                 report.stop == RGMIN_STOP_LINE_SEARCH_ROUNDING ||
                 report.stop == RGMIN_STOP_MACHINE_PRECISION ||
                 report.stop == RGMIN_STOP_POLISH_UNMET ||
                 report.stop == RGMIN_STOP_EVAL_BUDGET)) {
                std::ostringstream message;
                message << "stop unmet after " << report.steps << " steps (grad_norm "
                        << report.grad_norm << ")";
                throw rgmin::StopUnmetError(message.str(), report);
            }
            return nb::make_tuple(report, x0);
        },
        nb::sig("def minimize(f_and_grad: collections.abc.Callable[[ndarray[dtype=float64]], "
                "tuple[float, ndarray[dtype=float64]]], x0: ndarray[dtype=float64], "
                "method: object, *, callback: collections.abc.Callable[[types.SimpleNamespace], "
                "object] | None = None, **kwargs) -> tuple[Report, ndarray[dtype=float64]]"),
        "Minimize ``f_and_grad`` in place and return ``(report, x)``. "
        "``callback``, when given, is called after each accepted iterate with "
        "an object carrying ``x``, ``fun``, ``nit``, ``grad_norm`` and "
        "``step_length``; raising ``StopIteration`` from it ends the run with "
        "``Stop.OBSERVER``. "
        "``require_convergence=True`` raises ``NotConverged``, a "
        "``RuntimeError`` that carries the terminal ``Report`` as ``.report``, "
        "when the gradient norm is still above ``gtol`` and the stop is not "
        "``OBSERVER``. "
        "``error_on_unmet=True`` raises ``StopUnmetError``, a ``RuntimeError`` "
        "that carries the ``Report`` as ``.report``, when the stop is "
        "``BUDGET``, ``LINE_SEARCH``, ``LINE_SEARCH_ROUNDING``, ``MACHINE_PRECISION``, "
        "``POLISH_UNMET``, or ``EVAL_BUDGET``. "
        "``backward_polish`` "
        "is stored on the session and is not used by this step loop, which "
        "does not form a Hessian.");

    m.def(
        "backward_error_floor",
        [](double value, nb::handle x_obj) {
            Vector x;
            try {
                x = nb::cast<Vector>(x_obj, false);
            } catch (nb::cast_error const&) {
                throw nb::type_error("x must be a contiguous float64 array");
            }
            if (x.ndim() != 1) {
                throw nb::value_error("x must be a rank-1 array");
            }
            return rgmin_backward_error_floor(
                value, x.data(), static_cast<std::size_t>(x.shape(0)));
        },
        nb::arg("value"), nb::arg("x"),
        "First-order floor ``n * eps * (1 + |value| + sum |x_i|)``.");

    m.def(
        "lindh_hessian",
        [](ConstVector positions, AtomicNumbers numbers, std::optional<ConstVector> lattice,
           ConstVector frozen_positions, AtomicNumbers frozen_numbers,
           std::optional<double> r_cut, bool dihedrals, Vector hessian) {
            std::size_t const n = positions.size();
            if ((lattice && lattice->size() != 9) || hessian.size() != n * n ||
                frozen_positions.size() != 3 * frozen_numbers.size()) {
                throw nb::value_error("lindh_hessian: array sizes do not match");
            }
            rgmin_precon_t model;
            rgmin_precon_init(&model, RGMIN_PRECON_LINDH);
            model.numbers = numbers.data();
            model.natoms = numbers.size();
            model.ghost_z = frozen_numbers.data();
            model.ghost_pos = frozen_positions.data();
            model.nghost = frozen_numbers.size();
            model.dihedrals = dihedrals ? 1 : 0;
            if (r_cut) {
                model.r_cut = *r_cut;
            }
            rgmin_status_t status;
            {
                nb::gil_scoped_release released;
                status = rgmin_precon_hessian(&model, lattice ? lattice->data() : nullptr,
                                              positions.data(), n, hessian.data());
            }
            if (status != RGMIN_SUCCESS) {
                throw nb::value_error(rgmin_last_error());
            }
        },
        nb::arg("positions"), nb::arg("numbers"), nb::arg("lattice").none(),
        nb::arg("frozen_positions"), nb::arg("frozen_numbers"), nb::arg("r_cut").none(),
        nb::arg("dihedrals"), nb::arg("hessian"),
        nb::sig("def lindh_hessian(positions: ndarray[dtype=float64], "
                "numbers: ndarray[dtype=int32], lattice: ndarray[dtype=float64] | None, "
                "frozen_positions: ndarray[dtype=float64], "
                "frozen_numbers: ndarray[dtype=int32], r_cut: float | None, "
                "dihedrals: bool, hessian: ndarray[dtype=float64]) -> None"),
        "Lindh model Hessian of the free atoms, written into ``hessian`` by rows. "
        "``rgmin.lindh_hessian`` wraps this function.");

    m.def(
        "gromacs_steep_max_constraint_shrinks",
        [](double istep, double shrink) {
            return rgmin_gromacs_steep_max_constraint_shrinks(istep, shrink);
        },
        nb::arg("istep"), nb::arg("shrink"),
        "Closed-form capped constraint-failure budget for ``gromacs-steep``.");
}
