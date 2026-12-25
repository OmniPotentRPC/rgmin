#ifdef COUNT_WITHOUT_WRAP
#define _GNU_SOURCE
#include <dlfcn.h>
#endif
#include "rgmin.h"

#ifdef COUNT_WITHOUT_WRAP
typedef void (*solver_free_fn)(rgmin_solver_t *);
typedef void (*lbfgs_free_fn)(rgmin_lbfgs_pairs_t *);
typedef void (*rigid_free_fn)(rgmin_rigid_workspace_t *);
typedef void (*constraints_free_fn)(rgmin_constraints_t *);
typedef void (*linesearch_free_fn)(rgmin_linesearch_t *);
typedef void (*manifold_free_fn)(rgmin_manifold_handle_t *);
typedef void (*objective_free_fn)(eindir_objective_t *);

static solver_free_fn real_solver_free;
static lbfgs_free_fn real_lbfgs_free;
static rigid_free_fn real_rigid_free;
static constraints_free_fn real_constraints_free;
static linesearch_free_fn real_linesearch_free;
static manifold_free_fn real_manifold_free;
static objective_free_fn real_objective_free;

static void *next_symbol(const char *name) {
    return dlsym(RTLD_NEXT, name);
}
#else
void __real_rgmin_solver_free(rgmin_solver_t *solver);
void __real_rgmin_lbfgs_pairs_free(rgmin_lbfgs_pairs_t *pairs);
void __real_rgmin_rigid_workspace_free(rgmin_rigid_workspace_t *ws);
void __real_rgmin_constraints_free(rgmin_constraints_t *set);
void __real_rgmin_linesearch_free(rgmin_linesearch_t *search);
void __real_rgmin_manifold_free(rgmin_manifold_handle_t *manifold);
void __real_eindir_objective_free(eindir_objective_t *obj);
#endif

static int solver_frees = 0;
static int lbfgs_frees = 0;
static int rigid_frees = 0;
static int constraints_frees = 0;
static int linesearch_frees = 0;
static int manifold_frees = 0;
static int objective_frees = 0;

#ifdef COUNT_WITHOUT_WRAP
void rgmin_solver_free(rgmin_solver_t *solver) {
    if (solver) {
        solver_frees++;
    }
    if (!real_solver_free) {
        real_solver_free = (solver_free_fn)next_symbol("rgmin_solver_free");
    }
    if (real_solver_free) {
        real_solver_free(solver);
    }
}

void rgmin_lbfgs_pairs_free(rgmin_lbfgs_pairs_t *pairs) {
    if (pairs) {
        lbfgs_frees++;
    }
    if (!real_lbfgs_free) {
        real_lbfgs_free = (lbfgs_free_fn)next_symbol("rgmin_lbfgs_pairs_free");
    }
    if (real_lbfgs_free) {
        real_lbfgs_free(pairs);
    }
}

void rgmin_rigid_workspace_free(rgmin_rigid_workspace_t *ws) {
    if (ws) {
        rigid_frees++;
    }
    if (!real_rigid_free) {
        real_rigid_free = (rigid_free_fn)next_symbol("rgmin_rigid_workspace_free");
    }
    if (real_rigid_free) {
        real_rigid_free(ws);
    }
}

void rgmin_constraints_free(rgmin_constraints_t *set) {
    if (set) {
        constraints_frees++;
    }
    if (!real_constraints_free) {
        real_constraints_free = (constraints_free_fn)next_symbol("rgmin_constraints_free");
    }
    if (real_constraints_free) {
        real_constraints_free(set);
    }
}

void rgmin_linesearch_free(rgmin_linesearch_t *search) {
    if (search) {
        linesearch_frees++;
    }
    if (!real_linesearch_free) {
        real_linesearch_free = (linesearch_free_fn)next_symbol("rgmin_linesearch_free");
    }
    if (real_linesearch_free) {
        real_linesearch_free(search);
    }
}

void rgmin_manifold_free(rgmin_manifold_handle_t *manifold) {
    if (manifold) {
        manifold_frees++;
    }
    if (!real_manifold_free) {
        real_manifold_free = (manifold_free_fn)next_symbol("rgmin_manifold_free");
    }
    if (real_manifold_free) {
        real_manifold_free(manifold);
    }
}

void eindir_objective_free(eindir_objective_t *obj) {
    if (obj) {
        objective_frees++;
    }
    if (!real_objective_free) {
        real_objective_free = (objective_free_fn)next_symbol("eindir_objective_free");
    }
    if (real_objective_free) {
        real_objective_free(obj);
    }
}
#else
void __wrap_rgmin_solver_free(rgmin_solver_t *solver) {
    if (solver) {
        solver_frees++;
    }
    __real_rgmin_solver_free(solver);
}

void __wrap_rgmin_lbfgs_pairs_free(rgmin_lbfgs_pairs_t *pairs) {
    if (pairs) {
        lbfgs_frees++;
    }
    __real_rgmin_lbfgs_pairs_free(pairs);
}

void __wrap_rgmin_rigid_workspace_free(rgmin_rigid_workspace_t *ws) {
    if (ws) {
        rigid_frees++;
    }
    __real_rgmin_rigid_workspace_free(ws);
}

void __wrap_rgmin_constraints_free(rgmin_constraints_t *set) {
    if (set) {
        constraints_frees++;
    }
    __real_rgmin_constraints_free(set);
}

void __wrap_rgmin_linesearch_free(rgmin_linesearch_t *search) {
    if (search) {
        linesearch_frees++;
    }
    __real_rgmin_linesearch_free(search);
}

void __wrap_rgmin_manifold_free(rgmin_manifold_handle_t *manifold) {
    if (manifold) {
        manifold_frees++;
    }
    __real_rgmin_manifold_free(manifold);
}

void __wrap_eindir_objective_free(eindir_objective_t *obj) {
    if (obj) {
        objective_frees++;
    }
    __real_eindir_objective_free(obj);
}
#endif

int free_counter_solver(void) { return solver_frees; }
int free_counter_lbfgs(void) { return lbfgs_frees; }
int free_counter_rigid(void) { return rigid_frees; }
int free_counter_constraints(void) { return constraints_frees; }
int free_counter_linesearch(void) { return linesearch_frees; }
int free_counter_manifold(void) { return manifold_frees; }
int free_counter_objective(void) { return objective_frees; }
