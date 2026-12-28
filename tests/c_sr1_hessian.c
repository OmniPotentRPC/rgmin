/* Dense SR1 Hessian update through the public header.
 * Row-major n by n, updated in place. B + d d^T / (d . s), d = y - B s.
 * RGMIN_HESSIAN_CURVATURE_REFUSED leaves the buffer alone when a
 * denominator floor hits. RGMIN_HESSIAN_UPDATE_SKIPPED leaves it
 * alone when the correction stores the same bits. */

#include <math.h>
#include <stdio.h>
#include <string.h>

#include "rgmin.h"
#include "xts.h"

static int same(const double *got, const double *want, size_t n) {
    return memcmp(got, want, n * sizeof(double)) == 0;
}

int main(void) {
    typedef rgmin_status_t (*update)(int64_t, double *, const double *, const double *);
    const update functions[] = {rgmin_sr1_hessian_update, xts_sr1_hessian_update};
    double h[9] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    double s[3] = {1.0, 0.0, 0.0};
    double y[3] = {2.0, 1.0, 0.5};
    double d[3] = {1.0, 1.0, 0.5};
    double want[9];
    double kept[4] = {0.0, 0.0, 0.0, 7.5};
    double saved[4];
    double axis[2] = {1.0, 0.0};
    double y_floor[2] = {1e-12, 0.0};
    double y_rel[2] = {1e-10, 1.0};
    int i, j;

    if (RGMIN_ABI_VERSION_MINOR < 77 ||
        RGMIN_SR1_DENOMINATOR_SKIP != 1e-8 || RGMIN_HESSIAN_CURVATURE_FLOOR != 1e-12) {
        fprintf(stderr, "ABI minor %d\n", RGMIN_ABI_VERSION_MINOR);
        return 2;
    }

    for (i = 0; i < 3; i++) {
        for (j = 0; j < 3; j++) {
            want[i * 3 + j] = (i == j ? 1.0 : 0.0) + d[i] * d[j] / 1.0;
        }
    }
    if (want[0] != 2.0 || want[1] != 1.0 || want[2] != 0.5 || want[4] != 2.0 || want[5] != 0.5 ||
        want[8] != 1.25) {
        fprintf(stderr, "hand product drifted\n");
        return 3;
    }
    for (size_t k = 0; k < sizeof functions / sizeof *functions; ++k) {
        update sr1 = functions[k];
        if (!sr1 || sr1 != functions[0]) {
            fprintf(stderr, "sr1 symbol or alias mismatch\n");
            return 2;
        }
        for (i = 0; i < 9; ++i) h[i] = (i % 4 == 0) ? 1.0 : 0.0;
        if (sr1(3, h, s, y) != RGMIN_SUCCESS || !same(h, want, 9)) {
            fprintf(stderr, "rank-one rc message [%s]\n", rgmin_last_error());
            return 4;
        }
    }

    memcpy(saved, kept, sizeof saved);
    if (rgmin_sr1_hessian_update(2, kept, axis, y_floor) != RGMIN_HESSIAN_CURVATURE_REFUSED ||
        strcmp(rgmin_last_error(), "rgmin_sr1_hessian_update: |d.s| <= curvature floor") != 0 ||
        !same(kept, saved, 4)) {
        fprintf(stderr, "absolute floor rc message [%s]\n", rgmin_last_error());
        return 5;
    }
    if (rgmin_sr1_hessian_update(2, kept, axis, y_rel) != RGMIN_HESSIAN_CURVATURE_REFUSED ||
        strcmp(rgmin_last_error(), "rgmin_sr1_hessian_update: |d.s| < relative denominator floor") !=
            0 ||
        !same(kept, saved, 4)) {
        fprintf(stderr, "relative floor rc message [%s]\n", rgmin_last_error());
        return 6;
    }

    /* d = [1e-13, 1], s = [1, 0], B = 0. nrm2 is at least the largest
     * absolute component, so a product below the factor times those
     * components is also below the relative floor. The absolute check
     * is the one last_error names. */
    {
        double both[4] = {0.0, 0.0, 0.0, 0.0};
        double saved_both[4];
        double s_both[2] = {1.0, 0.0};
        double y_both[2] = {1e-13, 1.0};
        double ds = y_both[0] * s_both[0] + y_both[1] * s_both[1];
        double ad = ds < 0.0 ? -ds : ds;
        double dmax = y_both[0] < 0.0 ? -y_both[0] : y_both[0];
        double ay1 = y_both[1] < 0.0 ? -y_both[1] : y_both[1];
        double smax = s_both[0] < 0.0 ? -s_both[0] : s_both[0];
        double as1 = s_both[1] < 0.0 ? -s_both[1] : s_both[1];
        if (ay1 > dmax) {
            dmax = ay1;
        }
        if (as1 > smax) {
            smax = as1;
        }
        memcpy(saved_both, both, sizeof saved_both);
        if (!(ad <= RGMIN_HESSIAN_CURVATURE_FLOOR &&
              ad < RGMIN_SR1_DENOMINATOR_SKIP * dmax * smax)) {
            fprintf(stderr, "overlap did not trip both floors ds=%g bound=%g\n", ds,
                    RGMIN_SR1_DENOMINATOR_SKIP * dmax * smax);
            return 16;
        }
        if (rgmin_sr1_hessian_update(2, both, s_both, y_both) != RGMIN_HESSIAN_CURVATURE_REFUSED ||
            strcmp(rgmin_last_error(), "rgmin_sr1_hessian_update: |d.s| <= curvature floor") !=
                0 ||
            !same(both, saved_both, 4)) {
            fprintf(stderr, "overlap order rc message [%s]\n", rgmin_last_error());
            return 17;
        }
    }

    if (rgmin_sr1_hessian_update(-3, kept, axis, y_rel) != RGMIN_INVALID_PARAMETER ||
        strcmp(rgmin_last_error(), "rgmin_sr1_hessian_update: n < 1") != 0 ||
        !same(kept, saved, 4)) {
        fprintf(stderr, "n < 1 rc message [%s]\n", rgmin_last_error());
        return 7;
    }
    if (rgmin_sr1_hessian_update(0, kept, axis, y_rel) != RGMIN_INVALID_PARAMETER ||
        strcmp(rgmin_last_error(), "rgmin_sr1_hessian_update: n < 1") != 0 ||
        !same(kept, saved, 4)) {
        fprintf(stderr, "n == 0 rc message [%s]\n", rgmin_last_error());
        return 8;
    }
    if (rgmin_sr1_hessian_update(2, NULL, axis, y_rel) != RGMIN_INVALID_PARAMETER ||
        strcmp(rgmin_last_error(), "rgmin_sr1_hessian_update: null") != 0 ||
        !same(kept, saved, 4)) {
        fprintf(stderr, "null hessian rc message [%s]\n", rgmin_last_error());
        return 9;
    }
    if (rgmin_sr1_hessian_update(2, kept, NULL, y_rel) != RGMIN_INVALID_PARAMETER ||
        strcmp(rgmin_last_error(), "rgmin_sr1_hessian_update: null") != 0 ||
        !same(kept, saved, 4)) {
        fprintf(stderr, "null step rc message [%s]\n", rgmin_last_error());
        return 10;
    }
    if (rgmin_sr1_hessian_update(2, kept, axis, NULL) != RGMIN_INVALID_PARAMETER ||
        strcmp(rgmin_last_error(), "rgmin_sr1_hessian_update: null") != 0 ||
        !same(kept, saved, 4)) {
        fprintf(stderr, "null gradient rc message [%s]\n", rgmin_last_error());
        return 11;
    }

    int64_t n_square = (int64_t)1 << (sizeof(size_t) * 4);
    if (rgmin_sr1_hessian_update(n_square, kept, axis, y_rel) != RGMIN_INTERNAL_ERROR ||
        strcmp(rgmin_last_error(), "rgmin_sr1_hessian_update: n*n overflows") != 0 ||
        !same(kept, saved, 4)) {
        fprintf(stderr, "n*n overflow rc message [%s]\n", rgmin_last_error());
        return 12;
    }
    {
        int64_t n30 = (int64_t)1 << 30;
        const char *fit = sizeof(size_t) < 8 ? "rgmin_sr1_hessian_update: n*n overflows"
                                              : "rgmin_sr1_hessian_update: matrix does not fit";
        if (rgmin_sr1_hessian_update(n30, kept, axis, y_rel) != RGMIN_INTERNAL_ERROR ||
            strcmp(rgmin_last_error(), fit) != 0 || !same(kept, saved, 4)) {
            fprintf(stderr, "matrix fit rc message [%s]\n", rgmin_last_error());
            return 13;
        }
    }

    /* The rank-one term underflows, so every stored bit stays put. */
    {
        double same_h[4] = {0.0, 0.0, 0.0, 5.0};
        double saved_same[4];
        double s_same[2] = {1e154, 0.0};
        double y_same[2] = {1e-165, 0.0};
        memcpy(saved_same, same_h, sizeof saved_same);
        if (rgmin_sr1_hessian_update(-1, same_h, s_same, y_same) != RGMIN_INVALID_PARAMETER) {
            return 14;
        }
        char stale[128];
        snprintf(stale, sizeof stale, "%s", rgmin_last_error());
        if (rgmin_sr1_hessian_update(2, same_h, s_same, y_same) != RGMIN_HESSIAN_UPDATE_SKIPPED ||
            !same(same_h, saved_same, 4) || strcmp(rgmin_last_error(), stale) != 0) {
            fprintf(stderr, "same-bits rc message [%s]\n", rgmin_last_error());
            return 15;
        }
    }
    return 0;
}
