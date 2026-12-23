//! Stationary-point record built from a session without another evaluation.
//!
//! The quartic multiwell `V(x, y) = (x^2 - 1)^2 + (y^2 - 1)^2` has critical
//! points where `x(x^2 - 1) = 0` and `y(y^2 - 1) = 0`. The Hessian
//! eigenvalues `12 x^2 - 4` and `12 y^2 - 4` are both positive only at the
//! four points where `|x| = 1` and `|y| = 1`, so that surface has four minima.
//!
//! The Mueller-Brown surface is the four-term form printed by Frewen, Hummer
//! and Kevrekidis, arXiv:0809.4022 equation (2.2),
//! <https://doi.org/10.48550/arXiv.0809.4022>, which cites Mueller and Brown,
//! Theor. Chim. Acta 53, 75 (1979), <https://doi.org/10.1007/BF00547608>.
//! With those coefficients the surface has three minima and two saddles.

use ndarray::{Array1, Array2, ArrayView1, array};
use rgmin::{
    Accept, ApplyHessian, Control, DEFAULT_ATOM_MAXMOVE, EigenParams, LineSearch, LowestCurvature,
    Method, NegativeSpectrum, PathSettings, Report, ShiftedLdlCertificate, ShiftedLdlRefusal,
    Solver, SolverIdentity, StationaryError, StationaryPoint, StopNorm, StopReason,
    certify_shifted_ldlt_inertia, lowest_mode, sym_eigh, vecops,
};

const MB_A: [f64; 4] = [-200.0, -100.0, -170.0, 15.0];
const MB_AA: [f64; 4] = [-1.0, -1.0, -6.5, 0.7];
const MB_B: [f64; 4] = [0.0, 0.0, 11.0, 0.6];
const MB_C: [f64; 4] = [-10.0, -10.0, -6.5, 0.7];
const MB_X0: [f64; 4] = [1.0, 0.0, -0.5, -1.0];
const MB_Y0: [f64; 4] = [0.0, 0.5, 1.5, 1.0];

fn control(maxiter: usize, gtol: f64) -> Control {
    Control::default()
        .with_maxiter(maxiter)
        .with_gtol(gtol)
        .with_istep(0.2)
        .with_maxmove(Some(0.2))
}

fn bits_eq(left: f64, right: f64) {
    assert_eq!(left.to_bits(), right.to_bits(), "{left} vs {right}");
}

fn bits_vec(left: &Array1<f64>, right: &Array1<f64>) {
    assert_eq!(left.len(), right.len());
    for (a, b) in left.iter().zip(right.iter()) {
        bits_eq(*a, *b);
    }
}

fn quartic(x: f64, y: f64) -> (f64, [f64; 2], [[f64; 2]; 2]) {
    let value = (x * x - 1.0).powi(2) + (y * y - 1.0).powi(2);
    let gradient = [4.0 * x * (x * x - 1.0), 4.0 * y * (y * y - 1.0)];
    let hessian = [[12.0 * x * x - 4.0, 0.0], [0.0, 12.0 * y * y - 4.0]];
    (value, gradient, hessian)
}

fn quartic_oracle() -> rgmin::Oracle<impl Fn(ArrayView1<f64>) -> (f64, Array1<f64>) + Send + Sync> {
    rgmin::Oracle::unbounded(2, |point: ArrayView1<f64>| {
        let (value, gradient, _) = quartic(point[0], point[1]);
        (value, array![gradient[0], gradient[1]])
    })
}

fn quench(start: Array1<f64>, maxiter: usize, gtol: f64) -> (Solver, Report, Array1<f64>) {
    let objective = quartic_oracle();
    let mut solver = Solver::new(Method::lbfgs(), control(maxiter, gtol), start.len());
    let mut point = start;
    let report = solver.run(&objective, &mut point).expect("quartic quench");
    (solver, report, point)
}

fn pack(hessian: &Array2<f64>) -> Vec<f64> {
    let n = hessian.nrows();
    let mut packed = vec![0.0; n * n];
    for row in 0..n {
        for column in 0..n {
            packed[row * n + column] = hessian[(row, column)];
        }
    }
    packed
}

fn try_certify(hessian: &Array2<f64>) -> Result<ShiftedLdlCertificate, ShiftedLdlRefusal> {
    let packed = pack(hessian);
    let scale = packed.iter().map(|value| value.abs()).fold(0.0, f64::max);
    certify_shifted_ldlt_inertia(&packed, hessian.nrows(), scale, 0.0)
}

fn certify(hessian: &Array2<f64>) -> ShiftedLdlCertificate {
    try_certify(hessian).expect("inertia")
}

struct DenseHessian(Array2<f64>);

impl ApplyHessian for DenseHessian {
    fn apply_hessian(&self, _point: ArrayView1<f64>, vector: ArrayView1<f64>) -> Array1<f64> {
        self.0.dot(&vector)
    }
}

fn attach_spectrum(solver: &Solver, report: &Report, hessian: &Array2<f64>) -> StationaryPoint {
    let certificate = certify(hessian);
    let mut seed = Array1::zeros(hessian.nrows());
    seed[0] = 1.0;
    let found = lowest_mode(
        &DenseHessian(hessian.clone()),
        report.coords.view(),
        seed.view(),
        &EigenParams::default(),
    )
    .expect("lowest mode");
    let record = solver
        .stationary_point(report)
        .expect("record")
        .with_shifted_certificate(&certificate)
        .expect("inertia on the record")
        .with_lowest_mode(&found)
        .expect("mode on the record");
    match &record.lowest {
        LowestCurvature::Computed { eigenvalue, mode } => {
            bits_eq(*eigenvalue, found.value);
            bits_vec(mode, &found.vector);
        }
        LowestCurvature::NotComputed => panic!("lowest mode was recorded"),
        _ => panic!("lowest mode was recorded in an unknown form"),
    }
    match record.negative {
        NegativeSpectrum::Computed { count, sign_bound } => {
            assert_eq!(count, certificate.negative);
            bits_eq(sign_bound, certificate.shift_applied);
        }
        NegativeSpectrum::NotComputed => panic!("inertia was recorded"),
        _ => panic!("inertia was recorded in an unknown form"),
    }
    assert_eq!(solver.evals(), report.evals);
    record
}

fn nearest(points: &[[f64; 2]], query: [f64; 2]) -> usize {
    points
        .iter()
        .enumerate()
        .min_by(|(_, left), (_, right)| {
            let left = (left[0] - query[0]).hypot(left[1] - query[1]);
            let right = (right[0] - query[0]).hypot(right[1] - query[1]);
            left.total_cmp(&right)
        })
        .map(|(index, _)| index)
        .expect("one point")
}

#[test]
fn caller_numbers_start_with_an_uncomputed_spectrum() {
    let identity = SolverIdentity::new(
        Method::lbfgs(),
        PathSettings::from_control(Control::default()),
    );
    let record = StationaryPoint::new(
        0.0,
        array![1.0, -1.0],
        array![0.0, 0.0],
        StopReason::Converged,
        0,
        identity,
    )
    .expect("caller record");
    assert_eq!(record.format, StationaryPoint::FORMAT);
    assert!(matches!(record.lowest, LowestCurvature::NotComputed));
    assert!(matches!(record.negative, NegativeSpectrum::NotComputed));
    bits_eq(record.gradient_euclidean, 0.0);
    bits_eq(record.gradient_largest_component, 0.0);

    let mismatch = StationaryPoint::new(
        0.0,
        array![0.0, 0.0],
        array![0.0],
        StopReason::Converged,
        0,
        SolverIdentity::new(
            Method::Steepest,
            PathSettings::from_control(Control::default()),
        ),
    )
    .expect_err("shape");
    assert!(matches!(
        mismatch,
        StationaryError::Shape {
            point: 2,
            gradient: 1
        }
    ));

    let missing = StationaryPoint::from_report(
        &Report::new(1.0, array![0.0, 0.0]),
        SolverIdentity::new(
            Method::Steepest,
            PathSettings::from_control(Control::default()),
        ),
    )
    .expect_err("missing gradient");
    assert!(matches!(missing, StationaryError::MissingGradient));
}

#[test]
fn a_spectrum_that_does_not_fit_the_point_is_refused() {
    let record = StationaryPoint::new(
        0.0,
        array![1.0, -1.0],
        array![0.0, 0.0],
        StopReason::Converged,
        0,
        SolverIdentity::new(
            Method::lbfgs(),
            PathSettings::from_control(Control::default()),
        ),
    )
    .expect("caller record");
    assert!(matches!(
        record.clone().with_lowest(1.0, array![1.0]),
        Err(StationaryError::ModeShape { got: 1, dim: 2 })
    ));
    for (eigenvalue, mode) in [
        (f64::NAN, array![1.0, 0.0]),
        (1.0, array![f64::INFINITY, 0.0]),
    ] {
        assert!(matches!(
            record.clone().with_lowest(eigenvalue, mode),
            Err(StationaryError::NonFinite { .. })
        ));
    }
    assert!(matches!(
        record.clone().with_negative_count(3, 0.0),
        Err(StationaryError::Count { count: 3, dim: 2 })
    ));
    for bound in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            record.clone().with_negative_count(0, bound),
            Err(StationaryError::SignBound { .. })
        ));
    }
    let wider = certify(&Array2::eye(3));
    assert!(matches!(
        record.with_shifted_certificate(&wider),
        Err(StationaryError::InertiaDimension { got: 3, dim: 2 })
    ));
}

#[test]
fn the_identity_holds_the_settings_in_force() {
    let mut solver = Solver::new(Method::lbfgs(), Control::default(), 6);
    assert_eq!(solver.method(), &Method::lbfgs());
    let fresh = solver.path_settings();
    assert_eq!(fresh.atom_maxmove, Some(DEFAULT_ATOM_MAXMOVE));
    assert_eq!(fresh.control, Control::default());
    // A session starts from a Wolfe search, a caller without one from Brent.
    assert_ne!(
        fresh.linesearch,
        PathSettings::from_control(Control::default()).linesearch
    );

    let search = LineSearch::brent(25, 1e-8);
    solver.set_stop_norm(StopNorm::Inf);
    solver.set_gtol(1e-3);
    solver.set_atom_maxmove(0.05);
    solver.set_accept(Accept::Energy);
    solver.set_linesearch(search);
    let path = solver.solver_identity().path;
    assert_eq!(path.control.stop_norm, StopNorm::Inf);
    bits_eq(path.control.gtol, 1e-3);
    assert_eq!(path.atom_maxmove, Some(0.05));
    assert_eq!(path.accept, Accept::Energy);
    assert_eq!(path.linesearch, search);
    assert_ne!(path, fresh);
}

#[test]
fn quartic_quenches_stay_in_the_basin_they_start_in() {
    let gtol = 1e-9;
    let exact = [[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]];
    let starts = [[1.4, 1.2], [1.3, -1.5], [-1.2, 1.1], [-1.6, -1.4]];
    let mut ends = [[0.0; 2]; 4];
    for (index, start) in starts.iter().enumerate() {
        let (solver, report, point) = quench(array![start[0], start[1]], 80, gtol);
        assert!(report.converged(), "{report:?}");
        let before = solver.evals();
        let plain = solver.stationary_point(&report).expect("plain record");
        assert_eq!(solver.evals(), before);
        assert!(matches!(plain.lowest, LowestCurvature::NotComputed));
        assert!(matches!(plain.negative, NegativeSpectrum::NotComputed));
        bits_eq(plain.value, report.value);
        bits_vec(&plain.point, &report.coords);
        let gradient = report.grad.clone().expect("session gradient");
        bits_vec(&plain.gradient, &gradient);
        bits_eq(plain.gradient_euclidean, vecops::nrm2(gradient.view()));
        bits_eq(
            plain.gradient_largest_component,
            vecops::nrminf(gradient.view()),
        );
        assert_eq!(plain.stop, report.stop_reason());
        assert_eq!(plain.evals, report.evals);
        assert!(matches!(plain.solver.method, Method::Lbfgs { .. }));
        assert!(plain.gradient_euclidean < gtol);
        let (_, _, hessian) = quartic(point[0], point[1]);
        let matrix = array![
            [hessian[0][0], hessian[0][1]],
            [hessian[1][0], hessian[1][1]]
        ];
        let record = attach_spectrum(&solver, &report, &matrix);
        assert_eq!(negative_count(&record), 0);
        ends[index] = [point[0], point[1]];
        assert_eq!(nearest(&exact, ends[index]), index);
    }
    for (index, start) in starts.iter().enumerate() {
        assert_eq!(nearest(&ends, *start), index);
    }

    let (_, report, point) = quench(array![0.2, 1.7], 80, gtol);
    assert!(report.converged());
    assert_eq!(nearest(&exact, [point[0], point[1]]), 0);
}

#[test]
fn a_short_budget_does_not_converge() {
    let (solver, report, _) = quench(array![4.0, -3.0], 1, 1e-12);
    let record = solver.stationary_point(&report).expect("unmet record");
    assert!(!record.stop.converged());
    assert!(record.stop.is_unmet());
    assert_eq!(record.stop, report.stop_reason());
    assert!(matches!(record.lowest, LowestCurvature::NotComputed));
    assert_eq!(record.evals, report.evals);
}

#[test]
fn mueller_brown_minima_and_saddles_keep_their_indices() {
    let gtol = 1e-9;
    let minima_starts = [[-0.5, 1.4], [0.6, 0.0], [0.0, 0.5]];
    let mut minima = Vec::new();
    for start in minima_starts {
        let objective = mb_oracle();
        let mut solver = Solver::new(Method::lbfgs(), control(200, gtol), 2);
        let mut point = array![start[0], start[1]];
        let report = solver.run(&objective, &mut point).expect("minimum");
        assert!(report.converged(), "{point:?} {report:?}");
        let hessian = mb_hessian(point[0], point[1]);
        let record = attach_spectrum(&solver, &report, &hessian);
        assert_eq!(negative_count(&record), 0);
        minima.push([point[0], point[1]]);
    }
    for (index, start) in minima_starts.iter().enumerate() {
        assert_eq!(nearest(&minima, *start), index);
    }

    let saddle_starts = [[0.21, 0.29], [-0.8, 0.6]];
    let mut saddles = Vec::new();
    for start in saddle_starts {
        let objective = mb_squared_gradient();
        let mut solver = Solver::new(Method::lbfgs(), control(400, gtol), 2);
        let mut point = array![start[0], start[1]];
        let report = solver.run(&objective, &mut point).expect("saddle search");
        assert!(report.converged(), "{point:?}");
        let (_, gradient) = mb_value_gradient(point[0], point[1]);
        assert!(
            gradient[0].hypot(gradient[1]) < gtol,
            "left a stationary point of the surface at {point:?}"
        );
        let hessian = mb_hessian(point[0], point[1]);
        let surface_gradient = array![gradient[0], gradient[1]];
        let identity = solver.solver_identity();
        let built = StationaryPoint::new(
            mb_value_gradient(point[0], point[1]).0,
            point.clone(),
            surface_gradient,
            StopReason::Converged,
            report.evals,
            identity,
        )
        .expect("saddle record");
        let mut seed = Array1::zeros(2);
        seed[0] = 1.0;
        let found = lowest_mode(
            &DenseHessian(hessian.clone()),
            point.view(),
            seed.view(),
            &EigenParams::default(),
        )
        .expect("saddle mode");
        let certificate = certify(&hessian);
        let record = built
            .with_lowest_mode(&found)
            .expect("saddle mode on the record")
            .with_shifted_certificate(&certificate)
            .expect("saddle inertia");
        match &record.lowest {
            LowestCurvature::Computed { eigenvalue, mode } => {
                bits_eq(*eigenvalue, found.value);
                bits_vec(mode, &found.vector);
                assert!(*eigenvalue < 0.0, "saddle curvature {eigenvalue}");
            }
            LowestCurvature::NotComputed => panic!("saddle mode missing"),
            _ => panic!("saddle mode missing"),
        }
        assert_eq!(negative_count(&record), 1);
        saddles.push([point[0], point[1]]);
    }
    assert_eq!(saddles.len(), 2);
    assert_ne!(
        nearest(&saddles, saddle_starts[0]),
        nearest(&saddles, saddle_starts[1])
    );
    assert_eq!(minima.len(), 3);
}

fn negative_count(record: &StationaryPoint) -> usize {
    match record.negative {
        NegativeSpectrum::Computed { count, .. } => count,
        NegativeSpectrum::NotComputed => usize::MAX,
        _ => usize::MAX,
    }
}

fn mb_term(index: usize, x: f64, y: f64) -> (f64, f64, f64, f64, f64, f64) {
    let dx = x - MB_X0[index];
    let dy = y - MB_Y0[index];
    let qx = 2.0 * MB_AA[index] * dx + MB_B[index] * dy;
    let qy = MB_B[index] * dx + 2.0 * MB_C[index] * dy;
    let term = MB_A[index]
        * (MB_AA[index] * dx * dx + MB_B[index] * dx * dy + MB_C[index] * dy * dy).exp();
    (term, qx, qy, MB_AA[index], MB_B[index], MB_C[index])
}

fn mb_value_gradient(x: f64, y: f64) -> (f64, [f64; 2]) {
    let mut value = 0.0;
    let mut gradient = [0.0, 0.0];
    for index in 0..4 {
        let (term, qx, qy, _, _, _) = mb_term(index, x, y);
        value += term;
        gradient[0] += term * qx;
        gradient[1] += term * qy;
    }
    (value, gradient)
}

fn mb_hessian(x: f64, y: f64) -> Array2<f64> {
    let mut hessian = Array2::zeros((2, 2));
    for index in 0..4 {
        let (term, qx, qy, aa, bb, cc) = mb_term(index, x, y);
        hessian[(0, 0)] += term * (qx * qx + 2.0 * aa);
        hessian[(0, 1)] += term * (qx * qy + bb);
        hessian[(1, 1)] += term * (qy * qy + 2.0 * cc);
    }
    hessian[(1, 0)] = hessian[(0, 1)];
    hessian
}

fn mb_oracle() -> rgmin::Oracle<impl Fn(ArrayView1<f64>) -> (f64, Array1<f64>) + Send + Sync> {
    rgmin::Oracle::unbounded(2, |point: ArrayView1<f64>| {
        let (value, gradient) = mb_value_gradient(point[0], point[1]);
        (value, array![gradient[0], gradient[1]])
    })
}

fn mb_squared_gradient()
-> rgmin::Oracle<impl Fn(ArrayView1<f64>) -> (f64, Array1<f64>) + Send + Sync> {
    rgmin::Oracle::unbounded(2, |point: ArrayView1<f64>| {
        let (_, gradient) = mb_value_gradient(point[0], point[1]);
        let hessian = mb_hessian(point[0], point[1]);
        let phi = 0.5 * (gradient[0] * gradient[0] + gradient[1] * gradient[1]);
        let dx = gradient[0] * hessian[(0, 0)] + gradient[1] * hessian[(0, 1)];
        let dy = gradient[0] * hessian[(1, 0)] + gradient[1] * hessian[(1, 1)];
        (phi, array![dx, dy])
    })
}

fn lennard_jones(point: ArrayView1<f64>) -> (f64, Array1<f64>) {
    let atoms = point.len() / 3;
    let mut energy = 0.0;
    let mut gradient = Array1::zeros(point.len());
    for i in 0..atoms {
        for j in (i + 1)..atoms {
            let delta = [0, 1, 2].map(|axis| point[3 * i + axis] - point[3 * j + axis]);
            let distance2 = delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2];
            let sixth = distance2.powi(-3);
            energy += 4.0 * (sixth * sixth - sixth);
            let force = 24.0 * (sixth - 2.0 * sixth * sixth) / distance2;
            for axis in 0..3 {
                gradient[3 * i + axis] += force * delta[axis];
                gradient[3 * j + axis] -= force * delta[axis];
            }
        }
    }
    (energy, gradient)
}

fn lennard_jones_hessian(point: ArrayView1<f64>) -> Array2<f64> {
    let atoms = point.len() / 3;
    let mut hessian = Array2::zeros((point.len(), point.len()));
    for i in 0..atoms {
        for j in (i + 1)..atoms {
            let delta = [0, 1, 2].map(|axis| point[3 * i + axis] - point[3 * j + axis]);
            let distance2 = delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2];
            let slope = 24.0 * (distance2.powi(-4) - 2.0 * distance2.powi(-7));
            let slope_derivative = 24.0 * (-4.0 * distance2.powi(-5) + 14.0 * distance2.powi(-8));
            for row in 0..3 {
                for column in 0..3 {
                    let entry = if row == column { slope } else { 0.0 }
                        + 2.0 * slope_derivative * delta[row] * delta[column];
                    hessian[(3 * i + row, 3 * i + column)] += entry;
                    hessian[(3 * j + row, 3 * j + column)] += entry;
                    hessian[(3 * i + row, 3 * j + column)] -= entry;
                    hessian[(3 * j + row, 3 * i + column)] -= entry;
                }
            }
        }
    }
    hessian
}

fn pentagonal_bipyramid() -> Array1<f64> {
    let contact = 2.0_f64.powf(1.0 / 6.0);
    let radius = contact / (2.0 * (std::f64::consts::PI / 5.0).sin());
    let height = (contact * contact - radius * radius).sqrt();
    let mut point = Array1::zeros(21);
    for atom in 0..5 {
        let angle = 2.0 * std::f64::consts::PI * (atom as f64) / 5.0;
        point[3 * atom] = radius * angle.cos();
        point[3 * atom + 1] = radius * angle.sin();
    }
    point[3 * 5 + 2] = height;
    point[3 * 6 + 2] = -height;
    point[0] += 0.05;
    point
}

#[test]
fn lennard_jones_seven_records_the_quench() {
    let gtol = 1e-6;
    let start = pentagonal_bipyramid();
    let objective =
        rgmin::Oracle::unbounded(start.len(), |point: ArrayView1<f64>| lennard_jones(point));
    let (start_energy, _) = lennard_jones(start.view());
    let mut solver = Solver::new(Method::lbfgs(), control(800, gtol), start.len());
    let mut point = start;
    let report = solver.run(&objective, &mut point).expect("lj7");
    assert!(report.converged(), "{report:?}");
    assert!(report.value < start_energy);
    let before = solver.evals();
    let record = solver.stationary_point(&report).expect("lj7 record");
    assert_eq!(solver.evals(), before);
    bits_eq(record.value, report.value);
    bits_vec(&record.point, &report.coords);
    assert_eq!(record.evals, report.evals);
    assert!(matches!(record.lowest, LowestCurvature::NotComputed));
    assert!(matches!(record.negative, NegativeSpectrum::NotComputed));
    assert!(record.gradient_euclidean < gtol);

    // With `r = w x point`, `H r = w x g`, and a translation gives zero: the
    // six rigid motions of a free cluster have no curvature of their own.
    // The certificate finds eigenvalues without a sign and gives no count.
    let hessian = lennard_jones_hessian(point.view());
    let refusal = try_certify(&hessian).expect_err("rigid motions have no sign");
    let ShiftedLdlRefusal::UnresolvedInertia {
        certified_negative,
        certified_positive,
        unresolved,
        ..
    } = refusal
    else {
        panic!("{refusal}");
    };
    assert!(unresolved >= 3, "{refusal}");
    assert!(certified_positive >= 15, "{refusal}");
    assert_eq!(
        certified_negative + certified_positive + unresolved,
        point.len()
    );

    // The residual of a unit rotation is at most `|g| / sqrt(I)`, with the
    // smallest moment of inertia `I > 1` here, so the six rigid eigenvalues
    // lie within `2 gtol` of zero. The fifteen vibrations are positive.
    let sign_bound = 2.0 * gtol;
    let eigenvalues = sym_eigh(&pack(&hessian), hessian.nrows())
        .expect("eigenvalues")
        .values;
    let rigid = eigenvalues
        .iter()
        .filter(|value| value.abs() <= sign_bound)
        .count();
    assert_eq!(rigid, 6, "{eigenvalues:?}");
    assert!(
        eigenvalues[6..].iter().all(|value| *value > 1.0),
        "{eigenvalues:?}"
    );
    let negative = eigenvalues
        .iter()
        .filter(|value| **value + sign_bound < 0.0)
        .count();
    let record = record
        .with_negative_count(negative, sign_bound)
        .expect("lj7 count");
    assert_eq!(negative_count(&record), 0);
}

#[test]
fn a_frozen_mask_is_part_of_the_solver_identity() {
    let mask = vec![1_u8, 1, 1, 0, 0, 0];
    let gtol = 1e-10;
    let start = array![0.2, -0.1, 0.4, 1.2, 0.0, -0.3];
    let target = array![9.0, 9.0, 9.0, 1.8, 0.4, 0.2];
    let objective = rgmin::Oracle::unbounded(6, {
        let target = target.clone();
        let mask = mask.clone();
        move |point: ArrayView1<f64>| {
            let mut gradient = &point.to_owned() - &target;
            let mut value = 0.0;
            for (index, frozen) in mask.iter().enumerate() {
                if *frozen != 0 {
                    gradient[index] = 0.0;
                } else {
                    value += 0.5 * gradient[index] * gradient[index];
                }
            }
            (value, gradient)
        }
    });
    let mut solver = Solver::new(Method::lbfgs(), control(40, gtol), 6);
    solver.set_frozen(&mask);
    let mut point = start;
    let report = solver.run(&objective, &mut point).expect("frozen");
    assert!(report.converged(), "{report:?}");
    let charged = report.evals;
    let record = solver.stationary_point(&report).expect("frozen record");
    assert_eq!(solver.evals(), charged);
    assert_eq!(record.evals, charged);
    assert_eq!(record.solver.path.frozen.as_deref(), Some(mask.as_slice()));
    bits_eq(record.value, report.value);
    bits_vec(&record.point, &report.coords);
    let gradient = report.grad.clone().expect("session gradient");
    bits_vec(&record.gradient, &gradient);
    assert_eq!(record.stop, report.stop_reason());
    bits_eq(record.gradient_euclidean, vecops::nrm2(gradient.view()));
    bits_eq(
        record.gradient_largest_component,
        vecops::nrminf(gradient.view()),
    );
}

#[test]
fn a_periodic_cell_is_part_of_the_solver_identity() {
    let cell = 4.0;
    let objective =
        rgmin::Oracle::unbounded(6, move |point: ArrayView1<f64>| periodic_pair(point, cell));
    let mut solver = Solver::new(Method::lbfgs(), control(80, 1e-8), 6);
    solver.set_pbc_axes(true, true, true);
    let mut point = array![0.1, 0.0, 0.0, cell - 0.2, 0.05, -0.04];
    let report = solver.run(&objective, &mut point).expect("periodic");
    assert!(report.converged(), "{point:?} {report:?}");
    let record = solver.stationary_point(&report).expect("periodic record");
    assert_eq!(record.solver.path.pbc, [true, true, true]);
    assert!(record.gradient_euclidean < 1e-8);
}

fn minimum_image(delta: f64, cell: f64) -> f64 {
    let mut wrapped = delta % cell;
    if wrapped > 0.5 * cell {
        wrapped -= cell;
    } else if wrapped < -0.5 * cell {
        wrapped += cell;
    }
    wrapped
}

fn periodic_pair(point: ArrayView1<f64>, cell: f64) -> (f64, Array1<f64>) {
    let delta = [0, 1, 2].map(|axis| minimum_image(point[axis] - point[3 + axis], cell));
    let distance2 = delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2];
    let sixth = distance2.powi(-3);
    let energy = 4.0 * (sixth * sixth - sixth);
    let force = 24.0 * (sixth - 2.0 * sixth * sixth) / distance2;
    let mut gradient = Array1::zeros(6);
    for axis in 0..3 {
        gradient[axis] = force * delta[axis];
        gradient[3 + axis] = -force * delta[axis];
    }
    (energy, gradient)
}
