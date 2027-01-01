#include "rgmin/optimize.hpp"
#include "xts.h"
#include "xts/optimize.hpp"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

extern "C" int32_t scale_h0(void* user, double const* v, double* out, std::size_t n) {
    double const gamma = *static_cast<double const*>(user);
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = gamma * v[i];
    }
    return 0;
}

namespace {

rgmin_status_t quad_eval(void* /*user*/, DLManagedTensorVersioned const* x, double* value) {
    auto const* p = reinterpret_cast<double const*>(
        static_cast<char const*>(x->dl_tensor.data) + x->dl_tensor.byte_offset);
    *value = p[0] * p[0] + p[1] * p[1];
    return RGMIN_SUCCESS;
}

rgmin_status_t quad_grad(void* /*user*/, DLManagedTensorVersioned const* x,
                         DLManagedTensorVersioned* g) {
    auto const* p = reinterpret_cast<double const*>(
        static_cast<char const*>(x->dl_tensor.data) + x->dl_tensor.byte_offset);
    auto* gp = reinterpret_cast<double*>(
        static_cast<char*>(g->dl_tensor.data) + g->dl_tensor.byte_offset);
    gp[0] = 2.0 * p[0];
    gp[1] = 2.0 * p[1];
    return RGMIN_SUCCESS;
}

double const* data(DLManagedTensorVersioned const* t) {
    return reinterpret_cast<double const*>(static_cast<char const*>(t->dl_tensor.data) +
                                           t->dl_tensor.byte_offset);
}

double* data(DLManagedTensorVersioned* t) {
    return reinterpret_cast<double*>(static_cast<char*>(t->dl_tensor.data) +
                                     t->dl_tensor.byte_offset);
}

// f = sum_k (x_k - t_k)^2 over two atoms, tethers t in user.
rgmin_status_t tether_eval(void* user, DLManagedTensorVersioned const* x, double* value) {
    auto const* t = static_cast<double const*>(user);
    double const* p = data(x);
    double acc = 0.0;
    for (int k = 0; k < 6; ++k) {
        acc += (p[k] - t[k]) * (p[k] - t[k]);
    }
    *value = acc;
    return RGMIN_SUCCESS;
}

rgmin_status_t tether_grad(void* user, DLManagedTensorVersioned const* x,
                           DLManagedTensorVersioned* g) {
    auto const* t = static_cast<double const*>(user);
    double const* p = data(x);
    double* gp = data(g);
    for (int k = 0; k < 6; ++k) {
        gp[k] = 2.0 * (p[k] - t[k]);
    }
    return RGMIN_SUCCESS;
}

// Bond of length 1.2 between atoms of mass 1 and 7 tethered at t: the
// minimum is the midpoint of t plus or minus 0.6 along t_0 - t_1.
int constrained() {
    double tethers[6] = {0.3, -0.1, 0.2, -0.1, 0.2, -0.05};
    double const c = std::cos(0.5), s = std::sin(0.5);
    std::vector<double> start{0.5 + 0.6 * c, 0.4 + 0.6 * s, 0.1,
                              0.5 - 0.6 * c, 0.4 - 0.6 * s, 0.1};
    std::uint32_t const pi[1] = {0};
    std::uint32_t const pj[1] = {1};
    double const masses[2] = {1.0, 7.0};
    auto set = xts::optimize::DistanceConstraints::at(pi, pj, 1, start.data(), 6);
    set.with_masses(masses, 2).with_solver(rgmin::ConstraintSolver::Shake);
    double ab[3], dist = 0.0;
    for (int k = 0; k < 3; ++k) {
        ab[k] = tethers[k] - tethers[3 + k];
        dist += ab[k] * ab[k];
    }
    dist = std::sqrt(dist);
    rgmin::Control ctrl;
    ctrl.maxiter = 500;
    ctrl.gtol = std::cbrt(2.220446049250313e-16);
    ctrl.maxmove = 0.2;
    rgmin::Method const methods[] = {rgmin::Method::Lbfgs, rgmin::Method::Fire2,
                                     rgmin::Method::NewtonCg};
    for (rgmin::Method method : methods) {
        rgmin::Solver solver(method, ctrl, 6);
        solver.set_accept(RGMIN_ACCEPT_ENERGY);
        solver.set_distance_constraints(set);
        std::vector<double> x = start;
        rgmin::Report r{};
        for (std::size_t it = 0; it < ctrl.maxiter && !(r.grad_norm < ctrl.gtol && it > 0);
             ++it) {
            DLManagedTensorVersioned* t = rgmin::borrow_cpu_f64(x.data(), 6);
            r = solver.step(tether_eval, tether_grad, tethers, t);
            rgmin_tensor_free(t);
            if (!(set.excess(x.data(), 6) <= 1.0)) {
                std::fprintf(stderr, "method %d left the set\n", static_cast<int>(method));
                return 10;
            }
        }
        double off = 0.0;
        for (int k = 0; k < 6; ++k) {
            double const mid = 0.5 * (tethers[k % 3] + tethers[3 + k % 3]);
            double const want = mid + (k < 3 ? 0.6 : -0.6) * ab[k % 3] / dist;
            off += (x[k] - want) * (x[k] - want);
        }
        // k = 2 and k_min = min(k, k D / L) bound |x - x*| by
        // sqrt(2) |g| / k_min; forming x and x - x* rounds each
        // coordinate at most 9.5 times at the largest |x|.
        double const k_min = std::fmin(2.0, 2.0 * dist / 1.2);
        double scale = 0.0;
        for (double v : x) {
            scale = std::fmax(scale, std::fabs(v));
        }
        double const m = 5.0 * 2.220446049250313e-16;
        double const tol =
            std::sqrt(2.0) * r.grad_norm / k_min + std::sqrt(6.0) * m / (1.0 - m) * scale;
        if (!(r.grad_norm < ctrl.gtol) || std::sqrt(off) > tol) {
            std::fprintf(stderr, "method %d: grad=%g off=%g\n", static_cast<int>(method),
                         r.grad_norm, std::sqrt(off));
            return 11;
        }
    }

    std::uint32_t const same[1] = {0};
    double const one[1] = {1.0};
    try {
        rgmin::DistanceConstraints bad(same, same, one, 1);
        return 12;
    } catch (rgmin::ConstraintError const& e) {
        if (e.kind() != RGMIN_CONSTRAINT_MALFORMED) {
            return 13;
        }
    }
    double const negative[2] = {1.0, -1.0};
    try {
        set.with_masses(negative, 2);
        return 14;
    } catch (xts::optimize::ConstraintError const& e) {
        if (e.kind() != XTS_CONSTRAINT_MASS) {
            return 15;
        }
    }
    // A sideways pull of 3 per atom under a unit step with every cap off:
    // the old bond cannot close the gap, so the step throws and leaves x.
    double const flat[6] = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0};
    auto bond = rgmin::DistanceConstraints::at(pi, pj, 1, flat, 6);
    double pull[6] = {0.0, 3.0, 0.0, 0.0, -3.0, 0.0};
    rgmin::Control unit;
    unit.istep = 1.0;
    unit.maxmove = -1.0;
    rgmin::Solver steepest(rgmin::Method::Steepest, unit, 6);
    steepest.set_accept(RGMIN_ACCEPT_NONE);
    steepest.set_distance_constraints(bond);
    std::vector<double> y(flat, flat + 6);
    for (int k = 0; k < 6; ++k) {
        pull[k] = flat[k] + pull[k] / 2.0;
    }
    DLManagedTensorVersioned* ty = rgmin::borrow_cpu_f64(y.data(), 6);
    try {
        steepest.step(tether_eval, tether_grad, pull, ty);
        rgmin_tensor_free(ty);
        return 16;
    } catch (rgmin::ConstraintError const& e) {
        rgmin_tensor_free(ty);
        if (e.kind() != RGMIN_CONSTRAINT_REVERSED && e.kind() != RGMIN_CONSTRAINT_NOT_CONVERGED) {
            return 17;
        }
    }
    for (int k = 0; k < 6; ++k) {
        if (y[k] != flat[k]) {
            return 18;
        }
    }
    std::printf("constraints ok\n");
    return 0;
}

}  // namespace


rgmin_status_t diag3_hvp(void*, DLManagedTensorVersioned const* /*x*/,
                         DLManagedTensorVersioned const* v, DLManagedTensorVersioned* hv) {
    double const lam[3] = {-3.0, 1.0, 4.0};
    double const* vp = data(v);
    double* hp = data(hv);
    auto const n = v->dl_tensor.shape[0];
    for (int64_t i = 0; i < n && i < 3; ++i) {
        hp[i] = lam[i] * vp[i];
    }
    return RGMIN_SUCCESS;
}

int eigen_block() {
    double x[3] = {};
    double seed[6] = {1.0, 0.0, 0.0, 1.0, 0.0, 0.0};
    double modes[6] = {};
    double values[2] = {};
    rgmin_eigenpair_t pairs[2] = {};
    try {
        xts::optimize::lowest_eigenpairs(diag3_hvp, nullptr, x, seed, modes, values, 3, 2,
                                         nullptr, nullptr, pairs);
    } catch (std::invalid_argument const& err) {
        std::fprintf(stderr, "eigenpairs: %s\n", err.what());
        return 6;
    }
    if (std::fabs(values[0] + 3.0) > 1e-6 || std::fabs(values[1] - 1.0) > 1e-6 ||
        pairs[0].actions == 0) {
        std::fprintf(stderr, "eigenpairs values %g %g\n", values[0], values[1]);
        return 7;
    }
    rgmin_eigenpair_ex_t extended[2] = {};
    double modes_ex[6] = {};
    double values_ex[2] = {};
    try {
        xts::optimize::lowest_eigenpairs_ex(diag3_hvp, nullptr, nullptr, nullptr, x, seed,
                                            modes_ex, values_ex, 3, 2, nullptr, nullptr, extended);
    } catch (std::invalid_argument const& err) {
        std::fprintf(stderr, "eigenpairs ex: %s\n", err.what());
        return 10;
    }
    if (extended[0].converged != 1 || extended[1].converged != 1 || extended[0].residual > 1e-6 ||
        std::fabs(values_ex[0] - values[0]) > 0.0 || std::fabs(modes_ex[0] - modes[0]) > 0.0) {
        std::fprintf(stderr, "extended pair residual %g converged %d\n", extended[0].residual,
                     extended[0].converged);
        return 11;
    }
    return 0;
}

/// Fit U on St(4, 2) and S on SPD(2) to a target by gradient steps on
/// |U - U*|^2 / 2 + |S - S*|^2 / 2. The cost must fall at every step.
int manifold_fit() {
    using xts::optimize::Manifold;
    Manifold const rigid = Manifold::rigid_quotient(2);
    double const rigid_x[6] = {0.0, 0.0, 0.0, 2.0, 0.0, 0.0};
    double const translation[6] = {0.4, -0.2, 0.7, 0.4, -0.2, 0.7};
    double horizontal[6] = {};
    rigid.project(rigid_x, translation, horizontal);
    if (rigid.len() != 6) {
        std::fprintf(stderr, "rigid quotient len %zu\n", rigid.len());
        return 8;
    }
    for (double value : horizontal) {
        if (std::fabs(value) > 1e-12) {
            std::fprintf(stderr, "rigid quotient retained translation %g\n", value);
            return 9;
        }
    }
    Manifold const st = Manifold::stiefel(4, 2, RGMIN_STIEFEL_POLAR);
    Manifold const spd = Manifold::spd(2, RGMIN_SPD_AFFINE_INVARIANT);
    Manifold const m = Manifold::product(st, spd);
    if (m.len() != 12) {
        std::fprintf(stderr, "manifold len %zu\n", m.len());
        return 10;
    }
    double const c = std::cos(0.4);
    double const s = std::sin(0.4);
    std::vector<double> const target = {c, s, 0.0, 0.0, -s, c, 0.0, 0.0, 2.0, 0.3, 0.3, 1.0};
    std::vector<double> x = {1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0};
    std::vector<double> g(12), rgrad(12), next(12);
    auto cost = [&](std::vector<double> const& at) {
        double f = 0.0;
        for (std::size_t i = 0; i < at.size(); ++i) {
            f += 0.5 * (at[i] - target[i]) * (at[i] - target[i]);
        }
        return f;
    };
    double last = cost(x);
    for (int step = 0; step < 100; ++step) {
        for (std::size_t i = 0; i < x.size(); ++i) {
            g[i] = x[i] - target[i];
        }
        m.gradient_step(x.data(), g.data(), 0.1, rgrad.data(), next.data());
        double const f = cost(next);
        if (!(f < last)) {
            std::fprintf(stderr, "manifold step %d: %g after %g\n", step, f, last);
            return 11;
        }
        last = f;
        x.swap(next);
    }
    for (int a = 0; a < 2; ++a) {
        for (int b = 0; b < 2; ++b) {
            double dot = 0.0;
            for (int i = 0; i < 4; ++i) {
                dot += x[i + 4 * a] * x[i + 4 * b];
            }
            if (std::fabs(dot - (a == b ? 1.0 : 0.0)) > 1e-12) {
                std::fprintf(stderr, "U^T U[%d,%d] = %g\n", a, b, dot);
                return 12;
            }
        }
    }
    bool threw = false;
    try {
        std::vector<double> y(12);
        m.log(x.data(), x.data(), y.data());
    } catch (std::runtime_error const&) {
        threw = true;
    }
    if (!threw) {
        return 13;
    }
    std::printf("manifold ok cost=%g\n", last);
    return 0;
}

rgmin_status_t ellipse_eval(void* /*user*/, DLManagedTensorVersioned const* x, double* value) {
    double const* p = data(x);
    *value = p[0] * p[0] + 3.0 * p[1] * p[1];
    return RGMIN_SUCCESS;
}

rgmin_status_t ellipse_grad(void* /*user*/, DLManagedTensorVersioned const* x,
                            DLManagedTensorVersioned* g) {
    double const* p = data(x);
    double* gp = data(g);
    gp[0] = 2.0 * p[0];
    gp[1] = 6.0 * p[1];
    return RGMIN_SUCCESS;
}

/// A Euclidean L-BFGS session ignores brent, so the Python binding
/// rejects it. The sphere L-BFGS arm reads it, so apply() keeps it.
int sphere_linesearch() {
    std::vector<std::vector<double>> paths;
    for (char const* kind : {"brent", "wolfe"}) {
        rgmin::SolverConfig const cfg = rgmin::SolverConfig::build(
            "lbfgs", {{"linesearch", kind}, {"accept", "energy"}}, {}, {}, {});
        bool const brent = std::string(kind) == "brent";
        if (cfg.ignored_linesearch().empty() == brent) {
            std::fprintf(stderr, "%s: ignored_linesearch '%s'\n", kind,
                         cfg.ignored_linesearch().c_str());
            return 30;
        }
        rgmin::Solver solver(cfg.method(), cfg.control(), 2);
        cfg.apply(solver);
        solver.set_sphere_complex(1);
        std::vector<double> x{0.6, 0.8};
        std::vector<double> path;
        DLManagedTensorVersioned* t = rgmin::borrow_cpu_f64(x.data(), 2);
        for (int i = 0; i < 4; ++i) {
            solver.step(ellipse_eval, ellipse_grad, nullptr, t);
            path.insert(path.end(), x.begin(), x.end());
        }
        rgmin_tensor_free(t);
        if (std::fabs(std::hypot(x[0], x[1]) - 1.0) > 1e-12) {
            std::fprintf(stderr, "%s left the sphere: |x| = %.17g\n", kind, std::hypot(x[0], x[1]));
            return 31;
        }
        paths.push_back(path);
    }
    if (paths[0] == paths[1]) {
        std::fprintf(stderr, "the sphere L-BFGS arm ignored the line-search kind\n");
        return 32;
    }
    std::printf("sphere linesearch ok\n");
    return 0;
}

double const kCapWeight[6] = {1.0, 2.0, 1.0, 2.0, 1.0, 2.0};

rgmin_status_t cap_eval(void* /*user*/, DLManagedTensorVersioned const* x, double* value) {
    double const* p = data(x);
    double acc = 0.0;
    for (int k = 0; k < 6; ++k) acc += 0.5 * kCapWeight[k] * p[k] * p[k];
    *value = acc;
    return RGMIN_SUCCESS;
}

rgmin_status_t cap_grad(void* /*user*/, DLManagedTensorVersioned const* x,
                        DLManagedTensorVersioned* g) {
    double const* p = data(x);
    double* gp = data(g);
    for (int k = 0; k < 6; ++k) gp[k] = kCapWeight[k] * p[k];
    return RGMIN_SUCCESS;
}

rgmin_status_t cap_hvp(void* /*user*/, DLManagedTensorVersioned const* /*x*/,
                       DLManagedTensorVersioned const* v, DLManagedTensorVersioned* hv) {
    double const* vp = data(v);
    double* out = data(hv);
    for (int k = 0; k < 6; ++k) out[k] = kCapWeight[k] * vp[k];
    return RGMIN_SUCCESS;
}

// Six steps on the weighted bowl: every value, or where a step threw.
std::string cap_run(rgmin::Solver& solver, bool hvp) {
    std::vector<double> x{3.0, -4.0, 1.5, 2.5, -2.0, 0.5};
    std::string seen;
    char buf[64];
    for (int it = 0; it < 6; ++it) {
        DLManagedTensorVersioned* t = rgmin::borrow_cpu_f64(x.data(), 6);
        try {
            rgmin::Report r = hvp ? solver.step_hvp(cap_eval, cap_grad, cap_hvp, nullptr, t)
                                  : solver.step(cap_eval, cap_grad, nullptr, t);
            std::snprintf(buf, sizeof buf, "%.17g;", r.value);
            seen += buf;
        } catch (std::exception const& e) {
            seen += std::string("threw ") + e.what();
            rgmin_tensor_free(t);
            break;
        }
        rgmin_tensor_free(t);
    }
    return seen;
}

std::string cap_session(rgmin::Method method, double ctrl_maxmove, bool set_maxmove,
                        double maxmove, bool set_atom, double atom) {
    rgmin::Control ctrl;
    ctrl.maxiter = 6;
    ctrl.gtol = 1e-14;
    ctrl.istep = 1.0;
    ctrl.maxmove = ctrl_maxmove;
    rgmin::Solver solver(method, ctrl, 6);
    if (set_maxmove) solver.set_maxmove(maxmove);
    if (set_atom) solver.set_atom_maxmove(atom);
    return cap_run(solver, method == rgmin::Method::NewtonCg);
}

std::string cap_config(char const* method, char const* key, double value) {
    auto cfg = rgmin::SolverConfig::build(method, {}, {{"gtol", 1e-14}, {"istep", 1.0}, {key, value}},
                                          {{"maxiter", 6}}, {});
    rgmin::Solver solver(cfg.method(), cfg.control(), 6);
    cfg.apply(solver);
    return cap_run(solver, cfg.method() == rgmin::Method::NewtonCg);
}

// Zero, -0 and NaN keep the default caps. A negative or infinite
// maxmove turns every cap off, the default per-atom cap included. A
// non-positive or non-finite per-atom cap is no per-atom cap.
int maxmove_off() {
    double const nan = std::nan("");
    double const inf = HUGE_VAL;
    rgmin::Method const methods[] = {rgmin::Method::Fire, rgmin::Method::Fire2,
                                     rgmin::Method::Lbfgs, rgmin::Method::Steepest,
                                     rgmin::Method::NewtonCg};
    for (rgmin::Method method : methods) {
        int const m = static_cast<int>(method);
        std::string const keep = cap_session(method, 0.0, false, 0.0, false, 0.0);
        std::string const off = cap_session(method, -1.0, false, 0.0, false, 0.0);
        for (double cap : {-0.0, nan}) {
            if (cap_session(method, cap, false, 0.0, false, 0.0) != keep ||
                cap_session(method, 0.0, true, cap, false, 0.0) != keep) {
                std::fprintf(stderr, "method %d maxmove %g did not keep the defaults\n", m, cap);
                return 40;
            }
        }
        for (double cap : {-1.0, -inf, inf}) {
            if (cap_session(method, cap, false, 0.0, false, 0.0) != off ||
                cap_session(method, 0.0, true, cap, false, 0.0) != off) {
                std::fprintf(stderr, "method %d maxmove %g left a cap on\n", m, cap);
                return 41;
            }
        }
        std::string const no_atom = cap_session(method, 0.0, false, 0.0, true, 0.0);
        for (double cap : {-1.0, nan, inf, -inf}) {
            std::string const got = cap_session(method, 0.0, false, 0.0, true, cap);
            if (got != no_atom) {
                std::fprintf(stderr, "method %d set_atom_maxmove(%g): %s\n  vs 0: %s\n", m, cap,
                             got.c_str(), no_atom.c_str());
                return 42;
            }
        }
    }
    for (char const* method : {"fire", "lbfgs", "sd", "newton-cg"}) {
        std::string const keep = cap_config(method, "maxmove", 0.0);
        if (cap_config(method, "maxmove", -0.0) != keep) return 43;
        std::string const off = cap_config(method, "maxmove", -1.0);
        if (cap_config(method, "maxmove", -1e9) != off) return 44;
        std::string const cleared = cap_config(method, "maxstep", 0.0);
        if (cap_config(method, "maxstep", -1.0) != cleared ||
            cap_config(method, "atom_maxmove", -0.0) != cleared) {
            return 45;
        }
    }
    // The options restore the eOn length on the default L-BFGS step. The
    // setter of the session clears it.
    std::string const eon = cap_config("lbfgs", "maxstep", 0.2);
    if (cap_config("lbfgs", "maxstep", 0.0) != eon) {
        std::fprintf(stderr, "lbfgs maxstep 0 is not the eOn length\n");
        return 52;
    }
    if (cap_session(rgmin::Method::Lbfgs, 0.0, false, 0.0, true, 0.0) == eon) {
        std::fprintf(stderr, "lbfgs set_atom_maxmove(0) left the eOn length\n");
        return 53;
    }
    if (cap_config("fire", "maxstep", 0.0) == cap_config("fire", "maxstep", 0.2)) {
        std::fprintf(stderr, "fire maxstep 0 left a cap of 0.2\n");
        return 54;
    }
    std::printf("maxmove off ok\n");
    return 0;
}

static_assert(XTS_STOP_ENERGY_TOLERANCE == RGMIN_STOP_ENERGY_TOLERANCE,
              "XTS_STOP_ENERGY_TOLERANCE aliases RGMIN_STOP_ENERGY_TOLERANCE");
static_assert(XTS_STOP_EVAL_BUDGET == RGMIN_STOP_EVAL_BUDGET,
              "XTS_STOP_EVAL_BUDGET aliases RGMIN_STOP_EVAL_BUDGET");
static_assert(XTS_STOP_MACHINE_PRECISION == RGMIN_STOP_MACHINE_PRECISION,
              "XTS_STOP_MACHINE_PRECISION aliases RGMIN_STOP_MACHINE_PRECISION");
static_assert(XTS_STOP_MACHINE_PRECISION == 8, "machine precision is stop 8");
static_assert(XTS_STOP_OBSERVER == RGMIN_STOP_OBSERVER,
              "XTS_STOP_OBSERVER aliases RGMIN_STOP_OBSERVER");
static_assert(XTS_STOP_OBSERVER == 10, "observer stop is stop 10");

rgmin_status_t bowl_eval(void* /*user*/, DLManagedTensorVersioned const* x, double* value) {
    double const* p = data(x);
    *value = 0.5 * (p[0] * p[0] + 4.0 * p[1] * p[1]);
    return RGMIN_SUCCESS;
}

rgmin_status_t bowl_grad(void* /*user*/, DLManagedTensorVersioned const* x,
                         DLManagedTensorVersioned* g) {
    double const* p = data(x);
    double* gp = data(g);
    gp[0] = p[0];
    gp[1] = 4.0 * p[1];
    return RGMIN_SUCCESS;
}

// A session reads both new stops under their XTS_STOP_* names.
static int stop_aliases() {
    rgmin::Control ctrl;
    ctrl.maxiter = 5000;
    ctrl.gtol = 1e-12;
    ctrl.istep = 0.1;
    for (int budget = 0; budget < 2; ++budget) {
        xts::optimize::Solver solver(xts::optimize::Method::Lbfgs, ctrl, 2);
        rgmin_status_t armed =
            budget != 0 ? solver.set_max_evals(6) : solver.set_etol(1e-6);
        if (armed != XTS_SUCCESS) {
            return 20;
        }
        std::vector<double> x{1.0, 1.0};
        xts::optimize::Report report;
        for (int taken = 0; taken < 5000 && report.stop == RGMIN_STOP_BUDGET; ++taken) {
            DLManagedTensorVersioned* t = rgmin::borrow_cpu_f64(x.data(), 2);
            if (t == nullptr) {
                return 21;
            }
            report = solver.step(bowl_eval, bowl_grad, nullptr, t);
            xts_tensor_free(t);
        }
        rgmin_stop_t const want = budget != 0 ? XTS_STOP_EVAL_BUDGET : XTS_STOP_ENERGY_TOLERANCE;
        if (report.stop != want) {
            std::fprintf(stderr, "stop alias: %d, wanted %d\n", static_cast<int>(report.stop),
                         static_cast<int>(want));
            return 22;
        }
        if (budget != 0 && solver.evals() < 6) {
            return 23;
        }
    }
    return 0;
}

rgmin_status_t uphill_eval(void* /*user*/, DLManagedTensorVersioned const* x, double* value) {
    double const v = data(x)[0];
    *value = 0.5 * v * v;
    return RGMIN_SUCCESS;
}

rgmin_status_t uphill_grad(void* /*user*/, DLManagedTensorVersioned const* x,
                           DLManagedTensorVersioned* g) {
    data(g)[0] = -data(x)[0];
    return RGMIN_SUCCESS;
}

// The gradient points uphill, so no trial is accepted. The C one-shot and
// the C++ wrapper over it name that run LINE_SEARCH, as the Python
// minimize and the Rust drivers do.
int no_move_stop() {
    std::vector<double> x{1.0};
    DLManagedTensorVersioned* t = rgmin::borrow_cpu_f64(x.data(), 1);
    if (t == nullptr) {
        return 30;
    }
    rgmin::Control ctrl;
    ctrl.maxiter = 3;
    ctrl.gtol = 1e-8;
    rgmin::Report report =
        rgmin::minimize_fn(uphill_eval, uphill_grad, nullptr, t, ctrl, rgmin::Method::Lbfgs);
    rgmin_tensor_free(t);
    if (report.stop != RGMIN_STOP_LINE_SEARCH || x[0] != 1.0) {
        std::fprintf(stderr, "no-move stop %d x=%g\n", static_cast<int>(report.stop), x[0]);
        return 31;
    }
    std::printf("no-move stop ok\n");
    return 0;
}

rgmin_status_t uphill_hess(void* /*user*/, DLManagedTensorVersioned const* /*x*/,
                           DLManagedTensorVersioned* h) {
    data(h)[0] = -1.0;
    return RGMIN_SUCCESS;
}

// With error_on_unmet the unmet stop is a StopUnmetError that carries the
// C report, from both the gradient and the Hessian one-shot. It is still
// a std::runtime_error to a caller that catches the base.
int unmet_carries_report() {
    for (int with_hess = 0; with_hess < 2; ++with_hess) {
        std::vector<double> x{1.0};
        DLManagedTensorVersioned* t = rgmin::borrow_cpu_f64(x.data(), 1);
        if (t == nullptr) {
            return 50;
        }
        rgmin::Control ctrl;
        ctrl.maxiter = 3;
        ctrl.gtol = 1e-8;
        ctrl.error_on_unmet = true;
        bool derived = false;
        bool base = false;
        rgmin::Report carried;
        try {
            if (with_hess != 0) {
                rgmin::minimize_hess_fn(uphill_eval, uphill_grad, uphill_hess, nullptr, t, ctrl,
                                        rgmin::Method::Lbfgs);
            } else {
                rgmin::minimize_fn(uphill_eval, uphill_grad, nullptr, t, ctrl,
                                   rgmin::Method::Lbfgs);
            }
        } catch (rgmin::StopUnmetError const& error) {
            derived = true;
            carried = error.report();
            try {
                throw;
            } catch (std::runtime_error const&) {
                base = true;
            }
        }
        rgmin_tensor_free(t);
        if (!derived || !base || carried.stop != RGMIN_STOP_LINE_SEARCH ||
            carried.grad_norm != 1.0 || carried.value != 0.5 || x[0] != 1.0) {
            std::fprintf(stderr, "unmet report hess=%d derived=%d base=%d stop %d norm %g\n",
                         with_hess, derived ? 1 : 0, base ? 1 : 0,
                         static_cast<int>(carried.stop), carried.grad_norm);
            return 51;
        }
    }
    std::printf("unmet report ok\n");
    return 0;
}

#if !defined(__has_include) || !__has_include(<eindir-core.h>)
// rgmin.h only forward declares the eindir types. These are the pieces of
// eindir-core's C ABI that the unmet-stop check below calls, as the
// library exports them.
extern "C" {
enum eindir_status_t { EINDIR_SUCCESS = 0, EINDIR_INVALID_PARAMETER = 1, EINDIR_INTERNAL_ERROR = 2 };
struct eindir_abi_stamp_t {
    uint32_t abi_major;
    uint32_t abi_minor;
    uint32_t objective_layout;
    std::size_t objective_size;
    std::size_t objective_align;
    uint32_t dlpack_major;
    uint32_t dlpack_minor;
    uint64_t features;
};
eindir_abi_stamp_t eindir_core_abi_stamp(void);
eindir_objective_t* eindir_objective_new(
    std::size_t dim, DLManagedTensorVersioned const* low, DLManagedTensorVersioned const* high,
    eindir_status_t (*eval)(void*, DLManagedTensorVersioned const*, double*),
    eindir_status_t (*grad)(void*, DLManagedTensorVersioned const*, DLManagedTensorVersioned*),
    void* user, void (*free_fn)(void*));
void eindir_objective_free(eindir_objective_t* objective);
}
#endif

eindir_status_t rose_eindir_eval(void* /*user*/, DLManagedTensorVersioned const* x, double* value) {
    double const a = data(x)[0];
    double const b = data(x)[1];
    *value = 100.0 * (b - a * a) * (b - a * a) + (1.0 - a) * (1.0 - a);
    return EINDIR_SUCCESS;
}

eindir_status_t rose_eindir_grad(void* /*user*/, DLManagedTensorVersioned const* x,
                                 DLManagedTensorVersioned* g) {
    double const a = data(x)[0];
    double const b = data(x)[1];
    data(g)[0] = -400.0 * a * (b - a * a) + 2.0 * (a - 1.0);
    data(g)[1] = 200.0 * (b - a * a);
    return EINDIR_SUCCESS;
}

// The eindir one-shot honours Control::error_on_unmet as the other
// one-shots do: a spent budget is a report until the flag is set, then
// an exception.
int eindir_unmet() {
    // eindir-core 0.8 rejects a non-finite bound. Three L-BFGS steps stay
    // inside this box.
    double low[2] = {-1.0e6, -1.0e6};
    double high[2] = {1.0e6, 1.0e6};
    DLManagedTensorVersioned* tlow = rgmin::borrow_cpu_f64(low, 2);
    DLManagedTensorVersioned* thigh = rgmin::borrow_cpu_f64(high, 2);
    eindir_objective_t* objective = eindir_objective_new(
        2, tlow, thigh, rose_eindir_eval, rose_eindir_grad, nullptr, nullptr);
    rgmin_tensor_free(tlow);
    rgmin_tensor_free(thigh);
    if (objective == nullptr) {
        return 40;
    }
    eindir_abi_stamp_t const stamp = eindir_core_abi_stamp();
    rgmin::Control ctrl;
    ctrl.maxiter = 3;
    ctrl.gtol = 1e-12;

    std::vector<double> quiet{-1.2, 1.0};
    DLManagedTensorVersioned* tq = rgmin::borrow_cpu_f64(quiet.data(), 2);
    rgmin::Report spent = rgmin::minimize_eindir(objective, &stamp, tq, ctrl, rgmin::Method::Lbfgs);
    rgmin_tensor_free(tq);
    if (spent.stop != RGMIN_STOP_BUDGET || spent.steps != 3) {
        std::fprintf(stderr, "eindir spent budget: stop %d steps %zu\n",
                     static_cast<int>(spent.stop), spent.steps);
        eindir_objective_free(objective);
        return 41;
    }

    ctrl.error_on_unmet = true;
    std::vector<double> loud{-1.2, 1.0};
    DLManagedTensorVersioned* tl = rgmin::borrow_cpu_f64(loud.data(), 2);
    bool raised = false;
    rgmin::Report carried;
    try {
        rgmin::minimize_eindir(objective, &stamp, tl, ctrl, rgmin::Method::Lbfgs);
    } catch (rgmin::StopUnmetError const& error) {
        raised = std::string(error.what()).find("unmet after") != std::string::npos;
        carried = error.report();
    }
    rgmin_tensor_free(tl);
    eindir_objective_free(objective);
    if (carried.stop != spent.stop || carried.steps != spent.steps ||
        carried.value != spent.value || carried.grad_norm != spent.grad_norm) {
        std::fprintf(stderr, "eindir report stop %d steps %zu value %g norm %g\n",
                     static_cast<int>(carried.stop), carried.steps, carried.value,
                     carried.grad_norm);
        return 43;
    }
    if (!raised || loud[0] != quiet[0] || loud[1] != quiet[1] || loud[0] == -1.2) {
        std::fprintf(stderr, "eindir error_on_unmet raised=%d x=(%g,%g)\n", raised ? 1 : 0,
                     loud[0], loud[1]);
        return 42;
    }
    std::printf("eindir unmet ok\n");
    return 0;
}

int strict_convergence() {
    rgmin::Report unmet;
    unmet.value = 1.0;
    unmet.steps = 3;
    unmet.grad_norm = 1.0;
    unmet.stop = RGMIN_STOP_BUDGET;
    unmet.converged = false;
    rgmin::OptimizeResult kept = rgmin::OptimizeResult::from_report(unmet);
    if (!kept.success || kept.fun != 1.0 || kept.nit != 3 || kept.grad_norm != 1.0) {
        std::fprintf(stderr, "from_report changed the default success flag\n");
        return 60;
    }

    std::vector<double> origin{0.0, 0.0};
    DLManagedTensorVersioned* at = rgmin::borrow_cpu_f64(origin.data(), 2);
    rgmin::Control met;
    met.maxiter = 0;
    met.gtol = 1e-8;
    met.require_convergence = true;
    rgmin::Report met_report =
        rgmin::minimize_fn(quad_eval, quad_grad, nullptr, at, met, rgmin::Method::Steepest);
    rgmin_tensor_free(at);
    if (met_report.stop != RGMIN_STOP_TOLERANCE || !met_report.converged) {
        std::fprintf(stderr, "strict tolerance stop %d converged %d\n", (int)met_report.stop,
                     met_report.converged);
        return 61;
    }

    std::vector<double> x{1.0, 1.0};
    DLManagedTensorVersioned* t = rgmin::borrow_cpu_f64(x.data(), 2);
    rgmin::Control ctrl;
    ctrl.maxiter = 0;
    ctrl.gtol = 1e-8;
    rgmin::Report lax =
        rgmin::minimize_fn(quad_eval, quad_grad, nullptr, t, ctrl, rgmin::Method::Steepest);
    if (lax.stop != RGMIN_STOP_BUDGET || lax.converged) {
        std::fprintf(stderr, "default zero budget stop %d converged %d\n", (int)lax.stop,
                     lax.converged);
        return 62;
    }
    rgmin_tensor_free(t);
    x = {1.0, 1.0};
    t = rgmin::borrow_cpu_f64(x.data(), 2);
    ctrl.require_convergence = true;
    bool threw = false;
    try {
        rgmin::minimize_fn(quad_eval, quad_grad, nullptr, t, ctrl, rgmin::Method::Steepest);
    } catch (xts::optimize::NotConverged const& error) {
        threw = error.report().stop == RGMIN_STOP_BUDGET && !error.report().converged &&
                error.report().grad_norm > 0.0;
    }
    rgmin_tensor_free(t);
    if (!threw) {
        std::fprintf(stderr, "strict zero budget did not raise NotConverged\n");
        return 63;
    }
    for (bool const on : {true, false}) {
        if (rgmin::SolverConfig::build("sd", {}, {}, {}, {{"require_convergence", on}})
                .require_convergence() != on) {
            std::fprintf(stderr, "require_convergence flag %d was not kept\n", on);
            return 64;
        }
    }
    auto refused = [](auto build) {
        try {
            build();
        } catch (std::invalid_argument const& error) {
            return std::string(error.what()) == "require_convergence must be a bool";
        }
        return false;
    };
    if (!refused([] { rgmin::SolverConfig::build("sd", {}, {}, {{"require_convergence", 1}}, {}); }) ||
        !refused([] { rgmin::SolverConfig::build("sd", {}, {}, {{"require_convergence", 0}}, {}); }) ||
        !refused([] { rgmin::SolverConfig::build("sd", {}, {{"require_convergence", 1.0}}, {}, {}); }) ||
        !refused([] {
            rgmin::SolverConfig::build("sd", {}, {{"require_convergence", std::nan("")}}, {}, {});
        }) ||
        !refused([] { rgmin::SolverConfig::build("sd", {{"require_convergence", "true"}}, {}, {}, {}); })) {
        std::fprintf(stderr, "require_convergence took a value that is not a bool\n");
        return 65;
    }
    struct LevelSetRetract {
        bool saw_trial = false;
        std::size_t origin_after_trial = 0;
    };
    auto retract_eval = [](void* user, const DLManagedTensorVersioned* x, double* out) {
        auto* state = static_cast<LevelSetRetract*>(user);
        double const x0 = static_cast<double const*>(x->dl_tensor.data)[0];
        if (state->origin_after_trial >= 1) {
            *out = x0 - 0.25;
            return RGMIN_SUCCESS;
        }
        if (x0 != 0.0) {
            state->saw_trial = true;
        } else if (state->saw_trial) {
            state->origin_after_trial += 1;
        }
        *out = 0.0;
        return RGMIN_SUCCESS;
    };
    auto retract_grad = [](void* user, const DLManagedTensorVersioned* x,
                           DLManagedTensorVersioned* g) {
        auto const* state = static_cast<LevelSetRetract const*>(user);
        double const x0 = static_cast<double const*>(x->dl_tensor.data)[0];
        double const slope =
            (state->origin_after_trial >= 1 && std::fabs(x0 - 0.25) <= 1e-15) ? 0.25 : 1.0;
        static_cast<double*>(g->dl_tensor.data)[0] = slope;
        return RGMIN_SUCCESS;
    };
    {
        rgmin::SolverConfig cfg = rgmin::SolverConfig::build(
            "lbfgs", {{"linesearch", "wolfe"}}, {{"gtol", 0.5}, {"level_set", 0.0}}, {},
            {{"require_convergence", true}});
        rgmin::Solver solver(cfg.method(), cfg.control(), 1);
        cfg.apply(solver);
        LevelSetRetract state{};
        std::vector<double> lx{0.0};
        DLManagedTensorVersioned* lt = rgmin::borrow_cpu_f64(lx.data(), 1);
        rgmin::Report lr = solver.step(retract_eval, retract_grad, &state, lt);
        rgmin_tensor_free(lt);
        if (lr.stop != RGMIN_STOP_TOLERANCE || !lr.converged || std::fabs(lx[0] - 0.25) > 1e-12) {
            std::fprintf(stderr, "level-set retraction converged mismatch stop=%d conv=%d x=%g\n",
                         static_cast<int>(lr.stop), lr.converged ? 1 : 0, lx[0]);
            return 66;
        }
    }
    std::printf("strict convergence ok\n");
    return 0;
}

int hessian_skip_status() {
    int const skip = RGMIN_HESSIAN_UPDATE_SKIPPED;
    int const others[] = {
        RGMIN_SUCCESS,           RGMIN_INVALID_PARAMETER, RGMIN_INTERNAL_ERROR,
        RGMIN_UNSUPPORTED_DEVICE, RGMIN_UNAVAILABLE,      RGMIN_CONSTRAINT_ERROR,
        RGMIN_UNMET_STOP,        RGMIN_NOT_CONVERGED, RGMIN_HESSIAN_CURVATURE_REFUSED,
    };
    int const refused = RGMIN_HESSIAN_CURVATURE_REFUSED;
    std::fprintf(stderr, "cxx RGMIN_HESSIAN_UPDATE_SKIPPED=%d\n", skip);
    std::fprintf(stderr, "cxx Status::HessianUpdateSkipped=%d\n",
                 static_cast<int>(rgmin::Status::HessianUpdateSkipped));
    std::fprintf(stderr, "cxx XTS_HESSIAN_UPDATE_SKIPPED=%d\n", XTS_HESSIAN_UPDATE_SKIPPED);
    std::fprintf(stderr, "cxx RGMIN_HESSIAN_CURVATURE_REFUSED=%d\n", refused);
    std::fprintf(stderr, "cxx Status::HessianCurvatureRefused=%d\n",
                 static_cast<int>(rgmin::Status::HessianCurvatureRefused));
    if (skip != static_cast<int>(rgmin::Status::HessianUpdateSkipped) ||
        skip != XTS_HESSIAN_UPDATE_SKIPPED ||
        skip != static_cast<int>(xts::optimize::Status::HessianUpdateSkipped)) {
        std::fprintf(stderr, "cxx skip names disagree\n");
        return 40;
    }
    if (refused != static_cast<int>(rgmin::Status::HessianCurvatureRefused) ||
        refused != XTS_HESSIAN_CURVATURE_REFUSED ||
        refused != static_cast<int>(xts::optimize::Status::HessianCurvatureRefused) ||
        refused == skip) {
        std::fprintf(stderr, "cxx floor names disagree\n");
        return 40;
    }
    for (int other : others) {
        if (skip == other) {
            std::fprintf(stderr, "cxx skip collides with %d\n", other);
            return 40;
        }
    }
    double h[1] = {2.0};
    double const s[1] = {1.0};
    double const y[1] = {2.0};
    rgmin_status_t const rc = rgmin_bfgs_hessian_update(1, h, s, y);
    std::fprintf(stderr, "cxx skip call rc=%d\n", static_cast<int>(rc));
    if (rc != RGMIN_HESSIAN_UPDATE_SKIPPED || static_cast<int>(rc) != skip || h[0] != 2.0) {
        std::fprintf(stderr, "cxx skip call status %d want %d\n", static_cast<int>(rc), skip);
        return 40;
    }
    double floor_h[1] = {1e-13};
    double const tiny[1] = {1e-13};
    rgmin_status_t const floor_rc = rgmin_bfgs_hessian_update(1, floor_h, s, tiny);
    if (floor_rc != RGMIN_HESSIAN_CURVATURE_REFUSED || floor_h[0] != 1e-13 ||
        std::strcmp(rgmin_last_error(), "rgmin_bfgs_hessian_update: y.s <= curvature floor") !=
            0) {
        std::fprintf(stderr, "cxx floor call status %d [%s]\n", static_cast<int>(floor_rc),
                     rgmin_last_error());
        return 40;
    }
    return 0;
}

int probe_well_calls = 0;

rgmin_status_t probe_well_eval(void* /*user*/, DLManagedTensorVersioned const* x, double* value) {
    probe_well_calls += 1;
    double const* p = data(x);
    double const r2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
    *value = -0.5 * r2 + 0.25 * r2 * r2;
    return RGMIN_SUCCESS;
}

rgmin_status_t probe_well_grad(void* /*user*/, DLManagedTensorVersioned const* x,
                               DLManagedTensorVersioned* g) {
    probe_well_calls += 1;
    double const* p = data(x);
    double* gp = data(g);
    double const r2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
    double const scale = r2 - 1.0;
    gp[0] = p[0] * scale;
    gp[1] = p[1] * scale;
    gp[2] = p[2] * scale;
    return RGMIN_SUCCESS;
}

// One step of the negative-curvature well. `install` sets the probe.
// `reject` then offers a negative, NaN, and infinite length.
static int well_step(bool install, bool reject, double* x0, int* calls) {
    rgmin::Control ctrl;
    ctrl.maxiter = 4;
    ctrl.gtol = 1e-12;
    ctrl.istep = 0.2;
    ctrl.maxmove = -1.0;
    rgmin::Solver solver(rgmin::Method::PolakRibiere, ctrl, 3);
    solver.set_atom_maxmove(0.2);
    if (install && solver.set_cg_probe(0.01) != RGMIN_SUCCESS) {
        std::fprintf(stderr, "installing the probe failed\n");
        return 1;
    }
    if (reject) {
        double const bad[] = {-0.01, std::nan(""), INFINITY, -INFINITY};
        for (double length : bad) {
            if (solver.set_cg_probe(length) == RGMIN_SUCCESS) {
                std::fprintf(stderr, "solver accepted cg_probe %g\n", length);
                return 1;
            }
        }
    }
    probe_well_calls = 0;
    std::vector<double> x{0.1, 0.0, 0.0};
    DLManagedTensorVersioned* t = rgmin::borrow_cpu_f64(x.data(), 3);
    if (t == nullptr) {
        return 1;
    }
    (void)solver.step(probe_well_eval, probe_well_grad, nullptr, t);
    rgmin_tensor_free(t);
    *x0 = x[0];
    *calls = probe_well_calls;
    return 0;
}

// A rejected length keeps a probe that was already set, and does not
// install one when the session had none.
static int cg_probe_rejection_keeps_the_probe() {
    double probed_x = 0.0;
    double kept_x = 0.0;
    double plain_x = 0.0;
    double bare_x = 0.0;
    int probed_calls = 0;
    int kept_calls = 0;
    int plain_calls = 0;
    int bare_calls = 0;
    if (well_step(true, false, &probed_x, &probed_calls) != 0) return 1;
    if (well_step(true, true, &kept_x, &kept_calls) != 0) return 1;
    if (well_step(false, false, &plain_x, &plain_calls) != 0) return 1;
    if (well_step(false, true, &bare_x, &bare_calls) != 0) return 1;
    if (std::fabs(probed_x - 0.3) > 1e-12 || std::fabs(kept_x - probed_x) > 1e-12) {
        std::fprintf(stderr, "rejected length moved the probe: %g vs %g\n", kept_x, probed_x);
        return 1;
    }
    if (kept_calls != probed_calls) {
        std::fprintf(stderr, "rejected length dropped the probe: %d vs %d calls\n", kept_calls,
                     probed_calls);
        return 1;
    }
    if (bare_calls != plain_calls || std::fabs(bare_x - plain_x) > 1e-12) {
        std::fprintf(stderr, "rejected length installed a probe: %d/%g vs %d/%g\n", bare_calls,
                     bare_x, plain_calls, plain_x);
        return 1;
    }
    if (probed_calls == plain_calls) {
        std::fprintf(stderr, "probe and line search took the same %d calls\n", probed_calls);
        return 1;
    }
    return 0;
}

static int cg_probe_option() {
    try {
        (void)rgmin::SolverConfig::build("lbfgs", {}, {{"cg_probe", 0.01}}, {}, {});
        std::fprintf(stderr, "cg_probe was accepted on lbfgs\n");
        return 1;
    } catch (std::invalid_argument const&) {
    }
    rgmin::SolverConfig cfg = rgmin::SolverConfig::build(
        "polak_ribiere", {},
        {{"cg_probe", 0.01}, {"istep", 0.2}, {"maxmove", -1.0}, {"atom_maxmove", 0.2}},
        {{"maxiter", 4}}, {});
    rgmin::Solver solver(cfg.method(), cfg.control(), 3);
    cfg.apply(solver);
    // apply stored the probe: the negative-curvature well takes the cap
    // and spends a different number of evaluations than the line search.
    double applied_x = 0.0;
    int applied_calls = 0;
    {
        probe_well_calls = 0;
        std::vector<double> x{0.1, 0.0, 0.0};
        DLManagedTensorVersioned* t = rgmin::borrow_cpu_f64(x.data(), 3);
        if (t == nullptr) {
            return 1;
        }
        (void)solver.step(probe_well_eval, probe_well_grad, nullptr, t);
        rgmin_tensor_free(t);
        applied_x = x[0];
        applied_calls = probe_well_calls;
    }
    double plain_x = 0.0;
    int plain_calls = 0;
    if (well_step(false, false, &plain_x, &plain_calls) != 0) {
        return 1;
    }
    if (std::fabs(applied_x - 0.3) > 1e-12 || applied_calls == plain_calls) {
        std::fprintf(stderr, "apply did not store the probe: x=%g calls=%d plain=%d\n", applied_x,
                     applied_calls, plain_calls);
        return 1;
    }
    if (solver.set_cg_probe(0.01) != RGMIN_SUCCESS) {
        std::fprintf(stderr, "set_cg_probe failed\n");
        return 1;
    }
    if (solver.set_cg_probe(0.0) != RGMIN_SUCCESS) {
        std::fprintf(stderr, "clearing cg_probe failed\n");
        return 1;
    }
    double const bad[] = {-0.01, std::nan(""), INFINITY, -INFINITY};
    for (double length : bad) {
        try {
            (void)rgmin::SolverConfig::build(
                "polak_ribiere", {}, {{"cg_probe", length}}, {}, {});
            std::fprintf(stderr, "cg_probe %g was accepted\n", length);
            return 1;
        } catch (std::invalid_argument const&) {
        }
        if (solver.set_cg_probe(length) == RGMIN_SUCCESS) {
            std::fprintf(stderr, "solver accepted cg_probe %g\n", length);
            return 1;
        }
    }
    rgmin::SolverConfig cleared =
        rgmin::SolverConfig::build("polak_ribiere", {}, {{"cg_probe", 0.0}}, {}, {});
    cleared.apply(solver);
    return 0;
}

int sr1_hessian_update_rank_one() {
    using Update = rgmin_status_t (*)(int64_t, double*, const double*, const double*);
    const Update updates[] = {rgmin_sr1_hessian_update, xts_sr1_hessian_update};
    for (Update sr1 : updates) {
        if (sr1 == nullptr || sr1 != updates[0]) {
            std::fprintf(stderr, "cxx sr1 symbol or alias mismatch\n");
            return 81;
        }
        double h[9] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
        double const s[3] = {1.0, 0.0, 0.0};
        double const y[3] = {2.0, 1.0, 0.5};
        double const want[9] = {2.0, 1.0, 0.5, 1.0, 2.0, 0.5, 0.5, 0.5, 1.25};
        rgmin_status_t const rc = sr1(3, h, s, y);
        if (rc != RGMIN_SUCCESS) {
            std::fprintf(stderr, "cxx sr1 rank-one rc %d\n", static_cast<int>(rc));
            return 81;
        }
        for (int i = 0; i < 9; ++i) {
            if (h[i] != want[i]) {
                std::fprintf(stderr, "cxx sr1 hand %d got %g want %g\n", i, h[i], want[i]);
                return 81;
            }
        }
    }
    double kept[4] = {0.0, 0.0, 0.0, 7.5};
    double const saved[4] = {0.0, 0.0, 0.0, 7.5};
    double const axis[2] = {1.0, 0.0};
    double const floor_y[2] = {1e-12, 0.0};
    double const rel_y[2] = {1e-10, 1.0};
    if (rgmin_sr1_hessian_update(2, kept, axis, floor_y) != RGMIN_HESSIAN_CURVATURE_REFUSED ||
        std::strcmp(rgmin_last_error(), "rgmin_sr1_hessian_update: |d.s| <= curvature floor") !=
            0 ||
        std::memcmp(kept, saved, sizeof saved) != 0) {
        std::fprintf(stderr, "cxx sr1 absolute floor [%s]\n", rgmin_last_error());
        return 81;
    }
    if (rgmin_sr1_hessian_update(2, kept, axis, rel_y) != RGMIN_HESSIAN_CURVATURE_REFUSED ||
        std::strcmp(rgmin_last_error(),
                    "rgmin_sr1_hessian_update: |d.s| < relative denominator floor") != 0 ||
        std::memcmp(kept, saved, sizeof saved) != 0) {
        std::fprintf(stderr, "cxx sr1 relative floor [%s]\n", rgmin_last_error());
        return 81;
    }
    if (rgmin_sr1_hessian_update(0, kept, axis, rel_y) != RGMIN_INVALID_PARAMETER ||
        std::strcmp(rgmin_last_error(), "rgmin_sr1_hessian_update: n < 1") != 0 ||
        std::memcmp(kept, saved, sizeof saved) != 0) {
        std::fprintf(stderr, "cxx sr1 n == 0 [%s]\n", rgmin_last_error());
        return 81;
    }
    if (rgmin_sr1_hessian_update(2, nullptr, axis, rel_y) != RGMIN_INVALID_PARAMETER ||
        std::strcmp(rgmin_last_error(), "rgmin_sr1_hessian_update: null") != 0) {
        std::fprintf(stderr, "cxx sr1 null [%s]\n", rgmin_last_error());
        return 81;
    }
    return 0;
}

int lbfgs_curvature_helpers() {
    double s[2] = {1.0, 0.0};
    double y[2] = {2.0, 2.0};
    if (rgmin::lbfgs_bb2_inverse_scale(s, y, 2, 0.01) != 0.25) {
        std::fprintf(stderr, "bb2 scale\n");
        return 48;
    }
    if (xts::optimize::lbfgs_bb2_inverse_scale(s, y, 0, 0.01) != 0.01) {
        std::fprintf(stderr, "bb2 empty alias\n");
        return 48;
    }
    double xs[3] = {1.0, -2.0, 3.0};
    double ys[3] = {1.0, 1.0, 4.0};
    rgmin::lbfgs_exclude_nonpositive_block(xs, ys, 3, 0, 2);
    if (xs[0] != 0.0 || xs[1] != 0.0 || xs[2] != 3.0 || ys[0] != 0.0 || ys[1] != 0.0 ||
        ys[2] != 4.0) {
        std::fprintf(stderr, "excluded span\n");
        return 48;
    }
    double kept = 7.0;
    rgmin::lbfgs_exclude_nonpositive_block(&kept, nullptr, 1, 0, 1);
    if (kept != 7.0) {
        std::fprintf(stderr, "null exclude wrote\n");
        return 48;
    }
    return 0;
}

// The matrix is symmetric, follows the cell and the frozen atoms, and a refusal
// names the C entry.
int model_hessian() {
    std::vector<double> const water{0.0, 0.0, 0.0, 0.96, 0.0, 0.0, -0.24, 0.93, 0.0};
    rgmin::Precon model = rgmin::Precon::lindh({8, 1, 1});
    std::vector<double> const alone = model.hessian(water);
    for (std::size_t i = 0; i < 9; ++i) {
        for (std::size_t j = 0; j < 9; ++j) {
            if (alone[9 * i + j] != alone[9 * j + i]) {
                std::fprintf(stderr, "model Hessian: entry %zu %zu\n", i, j);
                return 70;
            }
        }
    }
    if (!(alone[0] > 0.0)) {
        std::fprintf(stderr, "model Hessian: no stiffness\n");
        return 71;
    }
    // Open along the third axis.
    model.lattice({3.0, 0.2, 0.0, 0.7, 3.1, 0.1, 0.0, 0.0, 0.0});
    std::vector<double> const repeated = model.hessian(water);
    rgmin::Precon moved = std::move(model);
    if (repeated == alone || moved.hessian(water) != repeated) {
        std::fprintf(stderr, "model Hessian: the lattice\n");
        return 72;
    }
    moved.ghosts({78}, {0.1, 0.2, -2.1});
    if (moved.hessian(water) == repeated) {
        std::fprintf(stderr, "model Hessian: the frozen atom\n");
        return 73;
    }
    try {
        moved.ghosts({78}, {0.0, 0.0});
        std::fprintf(stderr, "ghosts took two coordinates\n");
        return 74;
    } catch (std::invalid_argument const&) {
    }
    try {
        (void)rgmin::Precon::exp().hessian(water);
        std::fprintf(stderr, "the exponential metric gave a Hessian\n");
        return 74;
    } catch (std::invalid_argument const& refusal) {
        if (std::strncmp(refusal.what(), "rgmin_precon_hessian: ", 22) != 0) {
            std::fprintf(stderr, "refusal [%s]\n", refusal.what());
            return 74;
        }
    }
    rgmin::Solver session(rgmin::Method::Lbfgs, rgmin::Control{}, 9);
    if (session.set_precon(moved) != RGMIN_SUCCESS) {
        std::fprintf(stderr, "set_precon with a lattice [%s]\n", rgmin_last_error());
        return 75;
    }
    moved.cell(6.0, 6.0, 6.0);
    if (session.set_precon(moved) != RGMIN_INVALID_PARAMETER) {
        std::fprintf(stderr, "set_precon took a cell and a lattice\n");
        return 75;
    }
    return 0;
}

int main() {
    static_assert(!std::is_copy_constructible<rgmin::TensorHandle>::value, "one owner");
    static_assert(std::is_nothrow_move_constructible<rgmin::TensorHandle>::value, "move");
    double borrowed[] = {3.0, -5.0};
    {
        rgmin::TensorHandle first(rgmin::borrow_cpu_f64(borrowed, 2));
        rgmin::TensorHandle second(std::move(first));
        if (first || !second || data(second.get()) != borrowed) return 51;
        data(second.get())[1] = 4.0;
    }
    if (borrowed[0] != 3.0 || borrowed[1] != 4.0) return 52;
    rgmin_eigenpair_t pair{};
    try {
        rgmin::lowest_eigenpairs(diag3_hvp, nullptr, borrowed, borrowed, borrowed, borrowed,
                                std::numeric_limits<std::size_t>::max(), 2, nullptr, nullptr,
                                &pair);
        return 53;
    } catch (std::invalid_argument const& e) {
        if (std::string(e.what()) != "rgmin_lowest_eigenpairs: bad block") return 54;
    }
    int probe = cg_probe_option();
    if (probe != 0) return probe;
    int kept = cg_probe_rejection_keeps_the_probe();
    if (kept != 0) return kept;
    int skip = hessian_skip_status();
    if (skip != 0) return skip;
    int sr1 = sr1_hessian_update_rank_one();
    if (sr1 != 0) return sr1;
    int unmet = eindir_unmet();
    if (unmet != 0) return unmet;
    int still = no_move_stop();
    if (still != 0) return still;
    int carry = unmet_carries_report();
    if (carry != 0) return carry;
    int strict = strict_convergence();
    if (strict != 0) return strict;
    int off = maxmove_off();
    if (off != 0) return off;
    int block = eigen_block();
    if (block != 0) return block;
    int stops = stop_aliases();
    if (stops != 0) return stops;
    std::vector<double> x{1.0, 1.0};
    DLManagedTensorVersioned* t = rgmin::borrow_cpu_f64(x.data(), 2);
    if (t == nullptr) {
        std::fprintf(stderr, "borrow_cpu_f64 returned null\n");
        return 1;
    }
    rgmin::OptimizeControl ctrl;
    ctrl.max_iterations = 80;
    ctrl.gtol = 1e-10;
    rgmin::OptimizeResult r =
        rgmin::optimize(quad_eval, quad_grad, nullptr, t, ctrl, rgmin::Method::Lbfgs);
    if (r.grad_norm > 1e-6 || std::hypot(x[0], x[1]) > 1e-5) {
        std::fprintf(stderr, "optimize stalled: grad=%g x=(%g,%g)\n", r.grad_norm, x[0],
                     x[1]);
        return 2;
    }
    xts::optimize::Solver solver(xts::optimize::Method::Lbfgs, xts::optimize::Control{}, 2);
    double lo[2] = {-1.0, -2.0};
    double hi[2] = {1.0, 2.0};
    int st = solver.set_box(lo, hi, 2);
    int st_ipm = solver.set_highs_solver(RGMIN_HIGHS_IPM);
    int st_x = solver.set_highs_crossover(RGMIN_HIGHS_CROSSOVER_OFF);
    int st_limit = solver.set_highs_time_limit(0.5);
    int st_nan = solver.set_highs_time_limit(std::nan(""));
    int st_inf = solver.set_highs_time_limit(HUGE_VAL);
    if (st_nan != 1 || st_inf != 1 || solver.highs_timeouts() != 0 ||
        (st_limit != 0 && st_limit != 1)) {
        std::fprintf(stderr, "highs time limit wrappers: %d %d %d\n", st_limit, st_nan, st_inf);
        return 24;
    }
    solver.set_accept(RGMIN_ACCEPT_STEP);
    solver.set_fire_variant(RGMIN_FIRE_GUENOLE2020);
    if (solver.set_linesearch(RGMIN_LINESEARCH_WOLFE, 1e-4, 0.9, 20) != RGMIN_SUCCESS) {
        std::fprintf(stderr, "linesearch setup failed\n");
        return 12;
    }
    double sdir_s[2] = {1.0, 0.0};
    double sdir_y[2] = {2.0, 0.0};
    if (solver.push_pair(sdir_s, sdir_y, 2) != 0) {
        return 13;
    }
    std::printf("optimize nit=%zu grad=%g set_box=%d ipm=%d xover=%d pairs=%zu\n", r.nit,
                r.grad_norm, st, st_ipm, st_x, solver.pair_count());

    // Gradient (0.6, 0.8): two-norm 1, infinity norm 0.8. At gtol 0.9 the
    // infinity-norm session stops at the start.
    rgmin::Control stop_ctrl;
    stop_ctrl.gtol = 0.9;
    rgmin::Solver stopper(rgmin::Method::Fire, stop_ctrl, 2);
    double g[2] = {0.0, 0.0};
    if (stopper.report_gradient(g, 2) == RGMIN_SUCCESS ||
        stopper.set_stop_norm(RGMIN_STOP_NORM_INF) != 0) {
        std::fprintf(stderr, "stop norm setup failed\n");
        return 3;
    }
    std::vector<double> y{0.3, 0.4};
    DLManagedTensorVersioned* ty = rgmin::borrow_cpu_f64(y.data(), 2);
    rgmin::Report sr = stopper.step(quad_eval, quad_grad, nullptr, ty);
    rgmin_tensor_free(ty);
    if (stopper.report_gradient(g, 2) != RGMIN_SUCCESS || sr.steps != 0 ||
        std::fabs(sr.grad_norm - 0.8) > 1e-15 || std::fabs(g[0] - 0.6) > 1e-15 ||
        std::fabs(g[1] - 0.8) > 1e-15 || y[0] != 0.3 || y[1] != 0.4) {
        std::fprintf(stderr, "inf stop: steps=%zu grad=%g g=(%g,%g)\n", sr.steps,
                     sr.grad_norm, g[0], g[1]);
        return 4;
    }
    rgmin::Solver fire2(rgmin::Method::Fire2, stop_ctrl, 2);
    rgmin::Solver steep(rgmin::Method::GromacsSteep, stop_ctrl, 2);
    if (stopper.set_fire_abc(true) != 1 ||
        stopper.set_fire_config(0.1, 1.0, 5, 1.1, 0.5, 0.1, 0.99) != 0 ||
        steep.set_fire_config(0.1, 1.0, 20, 1.1, 0.5, 0.25, 0.99) != 1 ||
        fire2.set_fire_preset(RGMIN_FIRE_PRESET_GUENOLE2020) != 0 ||
        fire2.set_fire_config(0.1, 1.0, 20, 1.1, 0.5, 0.0, 0.99) != 0 ||
        fire2.set_fire_abc(true) != 0 ||
        steep.set_gromacs_steep(0.5, 8) != 0 ||
        stopper.set_gromacs_steep(0.5, 8) != 1) {
        std::fprintf(stderr, "fire preset setup failed\n");
        return 5;
    }
    {
        double const shrink = std::nextafter(1.0, 0.0);
        auto const t0 = std::chrono::steady_clock::now();
        std::uint32_t const budget = rgmin_gromacs_steep_max_constraint_shrinks(0.1, shrink);
        auto const elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                    std::chrono::steady_clock::now() - t0)
                                    .count();
        if (budget != 1'000'000u || elapsed_ms > 1000) {
            std::fprintf(stderr, "shrink budget mismatch: budget=%u elapsed_ms=%lld\n", budget,
                         static_cast<long long>(elapsed_ms));
            return 23;
        }
    }
    static_assert(static_cast<int>(rgmin::Method::PolakRibierePlus) == RGMIN_POLAK_RIBIERE_PLUS,
                  "PolakRibierePlus keeps the C enumerator");
    static_assert(static_cast<int>(rgmin::Method::EonCg) == RGMIN_EON_CG,
                  "EonCg keeps the C enumerator");
    static_assert(static_cast<int>(rgmin::Method::GromacsSteep) == RGMIN_GROMACS_STEEP,
                  "GromacsSteep keeps the C enumerator");
    static_assert(static_cast<int>(rgmin::Method::Rcg) == RGMIN_RCG,
                  "Rcg keeps the C enumerator");
    static_assert(XTS_GROMACS_STEEP == RGMIN_GROMACS_STEEP,
                  "xts.h aliases the GROMACS steep selector");
    static_assert(static_cast<int>(rgmin::Method::GromacsCg) == RGMIN_GROMACS_CG,
                  "GromacsCg keeps the C enumerator");
    static_assert(XTS_GROMACS_CG == RGMIN_GROMACS_CG,
                  "xts.h aliases the GROMACS cg selector");
    static_assert(static_cast<int>(rgmin::Method::GromacsLbfgs) == RGMIN_GROMACS_LBFGS,
                  "GromacsLbfgs keeps the C enumerator");
    static_assert(XTS_GROMACS_LBFGS == RGMIN_GROMACS_LBFGS,
                  "xts.h aliases the GROMACS L-BFGS selector");
    static_assert(static_cast<int>(rgmin::Method::MdMin) == RGMIN_MDMIN,
                  "MdMin keeps the C enumerator");
    static_assert(XTS_MDMIN == RGMIN_MDMIN, "xts.h aliases the MDMin selector");
    if (rgmin::method_from_name("eon-cg") != rgmin::Method::EonCg ||
        rgmin::method_from_name("polak-ribiere-plus") != rgmin::Method::PolakRibierePlus ||
        rgmin::method_from_name("gromacs-steep") != rgmin::Method::GromacsSteep ||
        rgmin::method_from_name("gromacs-cg") != rgmin::Method::GromacsCg ||
        rgmin::method_from_name("rcg") != rgmin::Method::Rcg ||
        rgmin::method_from_name("gromacs-lbfgs") != rgmin::Method::GromacsLbfgs ||
        rgmin::method_from_name("mdmin") != rgmin::Method::MdMin) {
        std::fprintf(stderr, "method_from_name missed a public method\n");
        return 6;
    }
    auto const rcg_config = rgmin::SolverConfig::build("rcg", {}, {}, {}, {});
    if (rcg_config.method() != rgmin::Method::Rcg ||
        rcg_config.method_name() != "rcg" ||
        rcg_config.valid_methods().find("rcg") == std::string::npos) {
        std::fprintf(stderr, "SolverConfig missed rcg\n");
        return 47;
    }
    {
        rgmin::SolverConfig const cfg =
            rgmin::SolverConfig::build("gromacs_cg", {}, {}, {{"nstcgsteep", 0}}, {});
        rgmin::Solver cg(cfg.method(), cfg.control(), 3);
        cfg.apply(cg);
        bool negative_refused = false;
        try {
            (void)rgmin::SolverConfig::build("gromacs_cg", {}, {}, {{"nstcgsteep", -1}}, {});
        } catch (std::invalid_argument const&) {
            negative_refused = true;
        }
        if (cg.set_gromacs_cg(0) != 0 || !negative_refused) {
            std::fprintf(stderr, "nstcgsteep = 0 must turn the periodic restart off\n");
            return 46;
        }
    }
    {
        rgmin::SolverConfig cfg = rgmin::SolverConfig::with_gromacs_lbfgs(4);
        if (cfg.method() != rgmin::Method::GromacsLbfgs) {
            std::fprintf(stderr, "with_gromacs_lbfgs must select GROMACS L-BFGS\n");
            return 47;
        }
        rgmin::Solver session(cfg.method(), cfg.control(), 3);
        cfg.apply(session);
        bool zero_refused = false;
        try {
            (void)rgmin::SolverConfig::with_gromacs_lbfgs(0);
        } catch (std::invalid_argument const&) {
            zero_refused = true;
        }
        if (!zero_refused || session.set_gromacs_lbfgs(0) == 0) {
            std::fprintf(stderr, "nbfgscorr = 0 must be refused\n");
            return 47;
        }
    }
    bool refused = false;
    try {
        rgmin::LbfgsPairs empty(0, 4);
        (void)empty;
    } catch (std::runtime_error const&) {
        refused = true;
    }
    if (!refused) {
        std::fprintf(stderr, "a zero dimension must be refused\n");
        return 7;
    }
    rgmin::LbfgsPairs pairs(2, 4);
    double grad[2] = {1.0, -2.0};
    double diag[2] = {0.5, 0.25};
    double dir[2] = {0.0, 0.0};
    pairs.direction_diagonal(grad, diag, dir, 2);
    if (std::fabs(dir[0] + 0.5) > 1e-15 || std::fabs(dir[1] - 0.5) > 1e-15) {
        std::fprintf(stderr, "empty H0 direction (%g, %g)\n", dir[0], dir[1]);
        return 8;
    }
    double gamma = 0.5;
    double via_callback[2] = {0.0, 0.0};
    pairs.direction_apply(grad, scale_h0, &gamma, via_callback, 2);
    if (std::fabs(via_callback[0] + 0.5) > 1e-15 || std::fabs(via_callback[1] - 1.0) > 1e-15) {
        std::fprintf(stderr, "callback H0 direction (%g, %g)\n", via_callback[0], via_callback[1]);
        return 9;
    }
    rgmin::Solver power(rgmin::Method::Lbfgs, rgmin::Control{}, 6);
    if (power.set_power(RGMIN_MANIFOLD_SPHERE, 3, 2) != 0 ||
        power.set_power(RGMIN_MANIFOLD_OBLIQUE, 3, 2) != 1 ||
        power.set_power(RGMIN_MANIFOLD_SO3, 8, 2) != 1) {
        std::fprintf(stderr, "set_power took a shaped token or a bad block\n");
        return 22;
    }
    double s1[2] = {1.0, 0.0};
    double y1[2] = {2.0, 1.0};
    if (!pairs.push_rho(s1, y1, 0.5, 2) || pairs.push_rho(s1, y1, -1.0, 2) ||
        pairs.count() != 1) {
        std::fprintf(stderr, "push_rho keeps one pair and declines a negative rho\n");
        return 19;
    }
    rgmin::LbfgsPairs by_gate(2, 4);
    by_gate.push(s1, y1, 2);
    double from_rho[2] = {0.0, 0.0};
    double from_gate[2] = {0.0, 0.0};
    pairs.direction_diagonal(grad, diag, from_rho, 2);
    by_gate.direction_diagonal(grad, diag, from_gate, 2);
    if (from_rho[0] != from_gate[0] || from_rho[1] != from_gate[1]) {
        std::fprintf(stderr, "rho = 1/(s.y) direction (%g, %g) push (%g, %g)\n", from_rho[0],
                     from_rho[1], from_gate[0], from_gate[1]);
        return 20;
    }
    bool short_refused = false;
    try {
        pairs.push_rho(s1, y1, 0.5, 1);
    } catch (std::runtime_error const&) {
        short_refused = true;
    }
    if (!short_refused || pairs.count() != 1) {
        std::fprintf(stderr, "push_rho must refuse a short pair\n");
        return 21;
    }
    std::vector<int32_t> z{1, 1};
    auto precon = rgmin::Precon::lindh(z).cell(10.0, 10.0, 10.0);
    rgmin::Solver geom(rgmin::Method::Lbfgs, rgmin::Control{}, 6);
    if (geom.set_precon(precon) != RGMIN_SUCCESS) {
        return 14;
    }
    if (!std::isnan(geom.precon_scale())) {
        return 15;
    }
    int model = model_hessian();
    if (model != 0) {
        return model;
    }
    geom.clear_precon();
    auto stamp = xts_abi_stamp();
    if (stamp.abi_minor != RGMIN_ABI_VERSION_MINOR ||
        stamp.layout_revision != RGMIN_ABI_LAYOUT_REVISION) {
        return 16;
    }
    int fit = manifold_fit();
    if (fit != 0) {
        return fit;
    }
    int sphere = sphere_linesearch();
    if (sphere != 0) {
        return sphere;
    }
    int curvature = lbfgs_curvature_helpers();
    if (curvature != 0) {
        return curvature;
    }
    return constrained();
}
