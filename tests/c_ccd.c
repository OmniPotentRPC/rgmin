/* Exercise the public standard coordinates with the same buffer on each call. */
#include "rgmin.h"
#include "xts.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define CHECK(expr) do { if (!(expr)) { fprintf(stderr, "%d: %s\n", __LINE__, #expr); return 1; } } while (0)

int main(void) {
    size_t count = 0, corners = 0;
    double radius = 0.0;
    double z[4] = {9.0, 8.0, 7.0, 6.0};
    CHECK(rgmin_abi_stamp().abi_minor == 87);
    CHECK(rgmin_ccd_layout(2, 0.0, 1, &count, &corners, &radius) == RGMIN_SUCCESS);
    CHECK(count == 9 && corners == 4 && radius == 2.0);
    const double a = radius / sqrt(2.0);
    const double expected[][2] = {
        {0, 0}, {2, 0}, {-2, 0}, {0, 2}, {0, -2}, {-a, -a}, {a, -a}, {-a, a}, {a, a}
    };
    for (size_t i = 0; i < count; ++i) {
        CHECK(rgmin_ccd_point(2, 0.0, 1, i, z, 2) == RGMIN_SUCCESS);
        CHECK(memcmp(z, expected[i], sizeof(expected[i])) == 0);
        CHECK(z[2] == 7.0 && z[3] == 6.0);
    }
    CHECK(xts_ccd_layout(1, 3.0, 1, &count, &corners, &radius) == RGMIN_SUCCESS);
    CHECK(count == 3 && corners == 0 && radius == 3.0);
    CHECK(xts_ccd_point(1, 3.0, 1, 2, z, 1) == RGMIN_SUCCESS && z[0] == -3.0);
    CHECK(rgmin_ccd_layout(64, 1.0, 0, &count, &corners, &radius) == RGMIN_SUCCESS);
    CHECK(count == 129 && corners == 0 && radius == 1.0);
    CHECK(rgmin_ccd_layout(4, 3.0, 1, &count, &corners, &radius) == RGMIN_SUCCESS);
    CHECK(count == 25 && corners == 16 && radius == 3.0);
    CHECK(rgmin_ccd_point(4, 3.0, 1, 14, z, 4) == RGMIN_SUCCESS);
    CHECK(z[0] == 1.5 && z[1] == -1.5 && z[2] == 1.5 && z[3] == -1.5);

    const size_t width = sizeof(size_t) * CHAR_BIT;
    CHECK(rgmin_ccd_layout(width, 1.0, 1, &count, &corners, &radius) == RGMIN_INVALID_PARAMETER);
    CHECK(rgmin_ccd_layout(SIZE_MAX, 1.0, 0, &count, &corners, &radius) == RGMIN_INVALID_PARAMETER);
    CHECK(rgmin_ccd_layout(0, 1.0, 0, &count, &corners, &radius) == RGMIN_INVALID_PARAMETER);
    CHECK(rgmin_ccd_layout(2, NAN, 0, &count, &corners, &radius) == RGMIN_INVALID_PARAMETER);
    CHECK(rgmin_ccd_layout(2, 1.0, 2, &count, &corners, &radius) == RGMIN_INVALID_PARAMETER);
    CHECK(rgmin_ccd_layout(2, 1.0, 0, &count, NULL, &radius) == RGMIN_INVALID_PARAMETER);
    CHECK(count == 25 && corners == 16 && radius == 3.0);
    CHECK(rgmin_ccd_point(4, 3.0, 1, 0, z, 3) == RGMIN_INVALID_PARAMETER);
    CHECK(rgmin_ccd_point(4, 3.0, 1, 25, z, 4) == RGMIN_INVALID_PARAMETER);
    CHECK(rgmin_ccd_point(4, 3.0, 0, 9, z, 4) == RGMIN_INVALID_PARAMETER);
    CHECK(rgmin_ccd_point(4, 3.0, 1, 0, NULL, 4) == RGMIN_INVALID_PARAMETER);
    CHECK(rgmin_ccd_point(SIZE_MAX, 3.0, 0, 0, z, SIZE_MAX) == RGMIN_INVALID_PARAMETER);
    CHECK(z[0] == 1.5 && z[1] == -1.5 && z[2] == 1.5 && z[3] == -1.5);
    double w[4] = {7, 6, 5, 4};
    CHECK(xts_legendre_rule(1, 0, z, w, 4) == RGMIN_SUCCESS);
    CHECK(z[0] == 0.0 && w[0] == 2.0 && w[1] == 6.0);
    CHECK(rgmin_legendre_rule(2, 1, z, w, 2) == RGMIN_SUCCESS);
    CHECK(z[0] == -1.0 && z[1] == 1.0 && w[0] == 1.0 && w[1] == 1.0);
    double before_z[4], before_w[4];
    memcpy(before_z, z, sizeof(z));
    memcpy(before_w, w, sizeof(w));
    CHECK(rgmin_legendre_rule(0, 0, z, w, 4) == RGMIN_INVALID_PARAMETER);
    CHECK(rgmin_legendre_rule(1, 1, z, w, 4) == RGMIN_INVALID_PARAMETER);
    CHECK(rgmin_legendre_rule(3, -1, z, w, 4) == RGMIN_INVALID_PARAMETER);
    CHECK(rgmin_legendre_rule(3, 2, z, w, 4) == RGMIN_INVALID_PARAMETER);
    CHECK(rgmin_legendre_rule(3, 1, z, w, 2) == RGMIN_INVALID_PARAMETER);
    CHECK(rgmin_legendre_rule(3, 0, NULL, w, 4) == RGMIN_INVALID_PARAMETER);
    CHECK(rgmin_legendre_rule(3, 0, z, NULL, 4) == RGMIN_INVALID_PARAMETER);
    CHECK(rgmin_legendre_rule(3, 0, z, z, 3) == RGMIN_INVALID_PARAMETER);
    CHECK(rgmin_legendre_rule(3, 1, z, z+1, 3) == RGMIN_INVALID_PARAMETER);
    CHECK(rgmin_legendre_rule(3, 0, w+1, w, 3) == RGMIN_INVALID_PARAMETER);
    CHECK(rgmin_legendre_rule(SIZE_MAX, 0, z, w, SIZE_MAX) == RGMIN_INVALID_PARAMETER);
    CHECK(memcmp(z, before_z, sizeof(z)) == 0 && memcmp(w, before_w, sizeof(w)) == 0);
    return 0;
}
