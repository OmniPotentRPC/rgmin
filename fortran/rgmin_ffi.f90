module rgmin_ffi
  use, intrinsic :: iso_c_binding
  implicit none
  private

  integer(c_int32_t), parameter, public :: kDLCPU = 1_c_int32_t
  integer(c_int32_t), parameter, public :: kDLCUDA = 2_c_int32_t
  integer(c_int32_t), parameter, public :: kDLCUDAHost = 3_c_int32_t
  integer(c_int32_t), parameter, public :: kDLOpenCL = 4_c_int32_t
  integer(c_int32_t), parameter, public :: kDLVulkan = 7_c_int32_t
  integer(c_int32_t), parameter, public :: kDLMetal = 8_c_int32_t
  integer(c_int32_t), parameter, public :: kDLVPI = 9_c_int32_t
  integer(c_int32_t), parameter, public :: kDLROCM = 10_c_int32_t
  integer(c_int32_t), parameter, public :: kDLROCMHost = 11_c_int32_t
  integer(c_int32_t), parameter, public :: kDLExtDev = 12_c_int32_t
  integer(c_int32_t), parameter, public :: kDLCUDAManaged = 13_c_int32_t
  integer(c_int32_t), parameter, public :: kDLOneAPI = 14_c_int32_t
  integer(c_int32_t), parameter, public :: kDLWebGPU = 15_c_int32_t
  integer(c_int32_t), parameter, public :: kDLHexagon = 16_c_int32_t
  integer(c_int32_t), parameter, public :: kDLMAIA = 17_c_int32_t
  integer(c_int32_t), parameter, public :: kDLInt = 0_c_int32_t
  integer(c_int32_t), parameter, public :: kDLUInt = 1_c_int32_t
  integer(c_int32_t), parameter, public :: kDLFloat = 2_c_int32_t
  integer(c_int32_t), parameter, public :: kDLOpaqueHandle = 3_c_int32_t
  integer(c_int32_t), parameter, public :: kDLBfloat = 4_c_int32_t
  integer(c_int32_t), parameter, public :: kDLComplex = 5_c_int32_t
  integer(c_int32_t), parameter, public :: kDLBool = 6_c_int32_t
  integer(c_int32_t), parameter, public :: kDLFloat8_e3m4 = 7_c_int32_t
  integer(c_int32_t), parameter, public :: kDLFloat8_e4m3 = 8_c_int32_t
  integer(c_int32_t), parameter, public :: kDLFloat8_e4m3b11fnuz = 9_c_int32_t
  integer(c_int32_t), parameter, public :: kDLFloat8_e4m3fn = 10_c_int32_t
  integer(c_int32_t), parameter, public :: kDLFloat8_e4m3fnuz = 11_c_int32_t
  integer(c_int32_t), parameter, public :: kDLFloat8_e5m2 = 12_c_int32_t
  integer(c_int32_t), parameter, public :: kDLFloat8_e5m2fnuz = 13_c_int32_t
  integer(c_int32_t), parameter, public :: kDLFloat8_e8m0fnu = 14_c_int32_t
  integer(c_int32_t), parameter, public :: kDLFloat6_e2m3fn = 15_c_int32_t
  integer(c_int32_t), parameter, public :: kDLFloat6_e3m2fn = 16_c_int32_t
  integer(c_int32_t), parameter, public :: kDLFloat4_e2m1fn = 17_c_int32_t
  integer(c_int32_t), parameter, public :: DLPACK_MAJOR_VERSION = 1_c_int32_t
  integer(c_int32_t), parameter, public :: DLPACK_MINOR_VERSION = 1_c_int32_t
  integer(c_int32_t), parameter, public :: EINDIR_SUCCESS = 0_c_int32_t
  integer(c_int32_t), parameter, public :: EINDIR_INVALID_PARAMETER = 1_c_int32_t
  integer(c_int32_t), parameter, public :: EINDIR_INTERNAL_ERROR = 2_c_int32_t

  integer(c_int32_t), parameter, public :: RGMIN_SUCCESS = 0_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_INVALID_PARAMETER = 1_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_INTERNAL_ERROR = 2_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_UNSUPPORTED_DEVICE = 3_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_UNAVAILABLE = 4_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_CONSTRAINT_ERROR = 5_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_UNMET_STOP = 6_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_NOT_CONVERGED = 7_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_HESSIAN_UPDATE_SKIPPED = 8_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_HESSIAN_CURVATURE_REFUSED = 9_c_int32_t

  integer(c_int32_t), parameter, public :: RGMIN_POLAK_RIBIERE = 0_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_FLETCHER_REEVES = 1_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_BFGS = 2_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_LBFGS = 3_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_SR1 = 4_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_ADAM = 5_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_STEEPEST = 6_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_SR2 = 7_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_PSO = 8_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_HESTENES_STIEFEL = 9_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_DAI_YUAN = 10_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_CONJUGATE_DESCENT = 11_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_HAGER_ZHANG = 12_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_LIU_STOREY = 13_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_FR_PR = 14_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_NEWTON = 15_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_RFO = 16_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_FIRE = 17_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_BB = 18_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_DOGLEG = 19_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_FIRE2 = 20_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_QUICKMIN = 21_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_DIIS = 22_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_ODE12R = 23_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_NEWTON_CG = 24_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_NEWTON_PCG = 25_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_POLAK_RIBIERE_PLUS = 26_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_EON_CG = 27_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_GROMACS_STEEP = 28_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_GROMACS_CG = 29_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_RCG = 30_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_GROMACS_LBFGS = 31_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_MDMIN = 32_c_int32_t

  integer(c_int32_t), parameter, public :: RGMIN_CONJUGACY_FLETCHER_REEVES = 0_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_CONJUGACY_POLAK_RIBIERE = 1_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_CONJUGACY_HESTENES_STIEFEL = 2_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_CONJUGACY_DAI_YUAN = 3_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_CONJUGACY_CONJUGATE_DESCENT = 4_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_CONJUGACY_HAGER_ZHANG = 5_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_CONJUGACY_LIU_STOREY = 6_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_CONJUGACY_FR_PR = 7_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_CONJUGACY_POLAK_RIBIERE_PLUS = 8_c_int32_t

  integer(c_int32_t), parameter, public :: RGMIN_STOP_TOLERANCE = 0_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_STOP_NOISE_FLOOR = 1_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_STOP_STEP_TOLERANCE = 2_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_STOP_BUDGET = 3_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_STOP_LINE_SEARCH = 4_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_STOP_POLISH_UNMET = 5_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_STOP_ENERGY_TOLERANCE = 6_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_STOP_EVAL_BUDGET = 7_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_STOP_MACHINE_PRECISION = 8_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_STOP_LINE_SEARCH_ROUNDING = 9_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_STOP_OBSERVER = 10_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_OBSERVER_CONTINUE = 0_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_OBSERVER_STOP = 1_c_int32_t

  integer(c_int32_t), parameter, public :: RGMIN_QN_LBFGS = 0_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_QN_NEWTON = 1_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_QN_RFO = 2_c_int32_t

  integer(c_int32_t), parameter, public :: RGMIN_PRECON_NONE = 0_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_PRECON_EXP = 1_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_PRECON_LINDH = 2_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_PRECON_FF = 3_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_PRECON_AUTO = 4_c_int32_t

  integer(c_int32_t), parameter, public :: RGMIN_ACCEPT_NONE = 0_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_ACCEPT_ENERGY = 1_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_ACCEPT_NONMONOTONE = 2_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_ACCEPT_STEP = 3_c_int32_t

  integer(c_int32_t), parameter, public :: RGMIN_FIRE_RGMIN = 0_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_FIRE_GUENOLE2020 = 1_c_int32_t

  integer(c_int32_t), parameter, public :: RGMIN_QUICKMIN_RGMIN = 0_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_QUICKMIN_EON = 1_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_QUICKMIN_PER_ATOM = 2_c_int32_t

  integer(c_int32_t), parameter, public :: RGMIN_STOP_NORM_TWO = 0_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_STOP_NORM_MAX_ATOM = 1_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_STOP_NORM_INF = 2_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_STOP_NORM_RMS = 3_c_int32_t

  integer(c_int32_t), parameter, public :: RGMIN_FIRE_PRESET_DEFAULT = 0_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_FIRE_PRESET_GUENOLE2020 = 1_c_int32_t

  integer(c_int32_t), parameter, public :: RGMIN_RIGID_OFF = 0_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_RIGID_AUTO = 1_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_RIGID_TRANSLATION = 2_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_RIGID_TRANSLATION_ROTATION = 3_c_int32_t

  integer(c_int32_t), parameter, public :: RGMIN_HIGHS_CHOOSE = 0_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_HIGHS_SIMPLEX = 1_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_HIGHS_IPM = 2_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_HIGHS_IPX = 3_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_HIGHS_HIPO = 4_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_HIGHS_PDLP = 5_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_HIGHS_HIPDLP = 6_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_HIGHS_QPASM = 7_c_int32_t

  integer(c_int32_t), parameter, public :: RGMIN_HIGHS_CROSSOVER_CHOOSE = 0_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_HIGHS_CROSSOVER_ON = 1_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_HIGHS_CROSSOVER_OFF = 2_c_int32_t

  integer(c_int32_t), parameter, public :: RGMIN_HIGHS_CB_LOGGING = 0_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_HIGHS_CB_SIMPLEX_INTERRUPT = 1_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_HIGHS_CB_IPM_INTERRUPT = 2_c_int32_t

  integer(c_int32_t), parameter, public :: RGMIN_MANIFOLD_EUCLIDEAN = 0_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_MANIFOLD_SPHERE = 1_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_MANIFOLD_SO3 = 2_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_MANIFOLD_STIEFEL = 3_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_MANIFOLD_SE3 = 4_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_MANIFOLD_RIGID_QUOTIENT = 5_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_MANIFOLD_MW_RIGID = 6_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_MANIFOLD_OBLIQUE = 11_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_MANIFOLD_MULTINOMIAL = 12_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_MANIFOLD_COMPLEX_CIRCLE = 13_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_MANIFOLD_SYMMETRIC = 14_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_MANIFOLD_SKEWSYMMETRIC = 15_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_MANIFOLD_EUCLIDEAN_COMPLEX = 16_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_MANIFOLD_CONSTANT = 17_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_MANIFOLD_MULTINOMIAL_DS = 18_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_MANIFOLD_MULTINOMIAL_SYM = 19_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_MANIFOLD_SPHERE_COMPLEX = 20_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_MANIFOLD_SPD = 7_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_MANIFOLD_GRASSMANN = 8_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_MANIFOLD_HYPERBOLIC = 9_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_MANIFOLD_POINCARE = 10_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_MANIFOLD_POSITIVE = 21_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_MANIFOLD_CENTERED_MATRIX = 22_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_MANIFOLD_UNITARY = 23_c_int32_t

  integer(c_int32_t), parameter, public :: RGMIN_CONSTRAINT_NONE = 0_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_CONSTRAINT_MALFORMED = 1_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_CONSTRAINT_OUT_OF_RANGE = 2_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_CONSTRAINT_MASS = 3_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_CONSTRAINT_UNSUPPORTED = 4_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_CONSTRAINT_NOT_CONVERGED = 5_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_CONSTRAINT_REVERSED = 6_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_CONSTRAINT_DEPENDENT = 7_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_CONSTRAINT_LINCS_UNSAFE = 8_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_CONSTRAINT_SETTLE_DEGENERATE = 9_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_CONSTRAINT_BOUND = 10_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_CONSTRAINT_NON_FINITE = 11_c_int32_t

  integer(c_int32_t), parameter, public :: RGMIN_CONSTRAINT_SOLVER_AUTO = 0_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_CONSTRAINT_SOLVER_SHAKE = 1_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_CONSTRAINT_SOLVER_LINCS = 2_c_int32_t

  integer(c_int32_t), parameter, public :: RGMIN_LINESEARCH_BRENT = 0_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_LINESEARCH_BACKTRACKING = 1_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_LINESEARCH_GOLDSTEIN = 2_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_LINESEARCH_WOLFE = 3_c_int32_t

  integer(c_int32_t), parameter, public :: RGMIN_SCG_ABSOLUTE_INFINITY = 0_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_SCG_RELATIVE_EUCLIDEAN = 1_c_int32_t

  integer(c_int32_t), parameter, public :: RGMIN_EIGEN_LANCZOS = 0_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_EIGEN_RAYLEIGH_RITZ = 1_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_EIGEN_JACOBI_DAVIDSON = 2_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_EIGEN_LOBPCG = 3_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_EIGEN_PRIMME = 4_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_EIGEN_SLEPC = 5_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_EIGEN_CHASE = 6_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_EIGEN_ELPA = 7_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_EIGEN_ELPA2 = 8_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_EIGEN_SLATE = 9_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_EIGEN_MAGMA = 10_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_EIGEN_CUSOLVER = 11_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_EIGEN_DLA_FUTURE = 12_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_EIGEN_EIGENEXA = 13_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_EIGEN_DIMER = 14_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_EIGEN_LIBKRYLOV = 15_c_int32_t

  integer(c_int32_t), parameter, public :: RGMIN_STIEFEL_QR = 0_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_STIEFEL_POLAR = 1_c_int32_t

  integer(c_int32_t), parameter, public :: RGMIN_SPD_AFFINE_INVARIANT = 0_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_SPD_LOG_EUCLIDEAN = 1_c_int32_t

  integer(c_int32_t), parameter, public :: RGMIN_TCG_NEGATIVE_CURVATURE = 0_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_TCG_BOUNDARY = 1_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_TCG_RESIDUAL = 2_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_TCG_MAX_ITER = 3_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_TCG_ZERO_GRADIENT = 4_c_int32_t

  ! Release version. scripts/sync_header_version.py writes these from Cargo.toml.
  integer(c_int32_t), parameter, public :: RGMIN_H_MAJOR = 2_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_H_MINOR = 6_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_H_PATCH = 1_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_ABI_VERSION_MAJOR = 1_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_ABI_VERSION_MINOR = 87_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_ABI_LAYOUT_REVISION = 8_c_int32_t
  integer(c_size_t), parameter, public :: RGMIN_CONTROL_REVISION5_SIZE = 56_c_size_t
  integer(c_size_t), parameter, public :: RGMIN_CONTROL_REVISION6_SIZE = 64_c_size_t
  integer(c_size_t), parameter, public :: RGMIN_CONTROL_REVISION7_SIZE = 72_c_size_t
  integer(c_int32_t), parameter, public :: RGMIN_GEOM_BULK = 0_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_GEOM_SURFACE = 1_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_GEOM_MOLECULE = 2_c_int32_t
  integer(c_int32_t), parameter, public :: RGMIN_GEOM_CLUSTER = 3_c_int32_t
  real(c_double), parameter, public :: RGMIN_HESSIAN_CURVATURE_FLOOR = 1.0e-12_c_double
  real(c_double), parameter, public :: RGMIN_SR1_DENOMINATOR_SKIP = 1.0e-8_c_double

  type, bind(C), public :: DLPackVersion
    integer(c_int32_t) :: major
    integer(c_int32_t) :: minor
  end type DLPackVersion

  type, bind(C), public :: DLDevice
    integer(c_int32_t) :: device_type
    integer(c_int32_t) :: device_id
  end type DLDevice

  type, bind(C), public :: DLDataType
    integer(c_int8_t) :: code
    integer(c_int8_t) :: bits
    integer(c_int16_t) :: lanes
  end type DLDataType

  type, bind(C), public :: DLTensor
    type(c_ptr) :: data
    type(DLDevice) :: device
    integer(c_int32_t) :: ndim
    type(DLDataType) :: dtype
    type(c_ptr) :: shape
    type(c_ptr) :: strides
    integer(c_int64_t) :: byte_offset
  end type DLTensor

  type, bind(C), public :: DLManagedTensorVersioned
    type(DLPackVersion) :: version
    type(c_ptr) :: manager_ctx
    type(c_funptr) :: deleter
    integer(c_int64_t) :: flags
    type(DLTensor) :: dl_tensor
  end type DLManagedTensorVersioned

  type, bind(C), public :: eindir_abi_stamp_t
    integer(c_int32_t) :: abi_major
    integer(c_int32_t) :: abi_minor
    integer(c_int32_t) :: objective_layout
    integer(c_size_t) :: objective_size
    integer(c_size_t) :: objective_align
    integer(c_int32_t) :: dlpack_major
    integer(c_int32_t) :: dlpack_minor
    integer(c_int64_t) :: features
  end type eindir_abi_stamp_t

  type, bind(C), public :: rgmin_abi_stamp_t
    integer(c_int16_t) :: abi_major
    integer(c_int16_t) :: abi_minor
    integer(c_int16_t) :: layout_revision
  end type rgmin_abi_stamp_t

  type, bind(C), public :: rgmin_control_t
    integer(c_size_t) :: maxiter
    real(c_double) :: gtol
    real(c_double) :: istep
    integer(c_size_t) :: memory
    real(c_double) :: maxmove
    real(c_double) :: noise_eps
    real(c_double) :: noise_c
    integer(c_int32_t) :: require_convergence
    real(c_double) :: noise_eps_f
    type(c_funptr) :: observer = c_null_funptr
    type(c_ptr) :: observer_user = c_null_ptr
  end type rgmin_control_t

  type, bind(C), public :: rgmin_report_t
    real(c_double) :: value
    integer(c_size_t) :: steps
    real(c_double) :: grad_norm
    integer(c_int32_t) :: stop
    integer(c_int32_t) :: converged
  end type rgmin_report_t

  type, bind(C), public :: rgmin_exp_t
    real(c_double) :: a
    real(c_double) :: c_stab
    real(c_double) :: mu
    real(c_double) :: r_nn
    real(c_double) :: r_cut
    real(c_double) :: length_x
    real(c_double) :: length_y
    real(c_double) :: length_z
    integer(c_int32_t) :: recalc_mu
  end type rgmin_exp_t

  type, bind(C), public :: rgmin_bond_t
    integer(c_int32_t) :: i
    integer(c_int32_t) :: j
    real(c_double) :: k
  end type rgmin_bond_t

  type, bind(C), public :: rgmin_angle_t
    integer(c_int32_t) :: i
    integer(c_int32_t) :: vertex
    integer(c_int32_t) :: k
    real(c_double) :: k_theta
  end type rgmin_angle_t

  type, bind(C), public :: rgmin_precon_t
    integer(c_int32_t) :: struct_size
    integer(c_int32_t) :: kind
    real(c_double) :: c_stab
    real(c_double) :: mu
    real(c_double) :: r_cut
    real(c_double), dimension(3) :: cell
    type(c_ptr) :: numbers
    integer(c_size_t) :: natoms
    type(c_ptr) :: ghost_z
    type(c_ptr) :: ghost_pos
    integer(c_size_t) :: nghost
    type(c_ptr) :: nbr_i
    type(c_ptr) :: nbr_j
    type(c_ptr) :: nbr_r
    integer(c_size_t) :: npairs
    type(c_ptr) :: anchor_i
    type(c_ptr) :: anchor_r
    integer(c_size_t) :: nanchor
    real(c_double) :: exp_a
    type(c_ptr) :: bonds
    integer(c_size_t) :: nbonds
    type(c_ptr) :: angles
    integer(c_size_t) :: nangles
    integer(c_int32_t) :: dihedrals
    integer(c_int32_t) :: geometry_kind
  end type rgmin_precon_t

  type, bind(C), public :: rgmin_rcg_options_t
    integer(c_int32_t) :: beta
    integer(c_int32_t) :: transport
    integer(c_int32_t) :: linesearch
    real(c_double) :: grad_tol
    integer(c_size_t) :: max_iter
    real(c_double) :: initial_step
  end type rgmin_rcg_options_t

  type, bind(C), public :: rgmin_scg_params_t
    real(c_double) :: sigma0
    real(c_double) :: lambda
    real(c_double) :: lambda_limit
    real(c_double) :: tol_sol
    real(c_double) :: tol_func
    integer(c_int32_t) :: conjugacy
  end type rgmin_scg_params_t

  type, bind(C), public :: rgmin_scg_options_t
    integer(c_int32_t) :: step_tolerance
  end type rgmin_scg_options_t

  type, bind(C), public :: rgmin_rlbfgs_t
    integer(c_size_t) :: memory
    real(c_double) :: cautious_slope
    real(c_double) :: armijo
    real(c_double) :: backtrack
    integer(c_size_t) :: linesearch_max
    real(c_double) :: grad_ratio
  end type rgmin_rlbfgs_t

  type, bind(C), public :: rgmin_eigen_params_t
    integer(c_int32_t) :: kind
    integer(c_int32_t) :: nev
    integer(c_int32_t) :: krylov
    integer(c_int32_t) :: max_iter
    real(c_double) :: tol
  end type rgmin_eigen_params_t

  type, bind(C), public :: rgmin_lowest_mode_t
    real(c_double) :: value
    integer(c_size_t) :: actions
  end type rgmin_lowest_mode_t

  type, bind(C), public :: rgmin_eigen_options_t
    integer(c_int32_t) :: degree
    integer(c_int32_t) :: extra
  end type rgmin_eigen_options_t

  type, bind(C), public :: rgmin_eigenpair_t
    real(c_double) :: value
    integer(c_size_t) :: actions
  end type rgmin_eigenpair_t

  type, bind(C), public :: rgmin_eigenpair_ex_t
    real(c_double) :: value
    integer(c_size_t) :: actions
    real(c_double) :: residual
    integer(c_int32_t) :: converged
  end type rgmin_eigenpair_ex_t

  type, bind(C), public :: rgmin_rtr_tcg_result_t
    real(c_double) :: model_decrease
    real(c_double) :: eta_norm
    integer(c_int32_t) :: stop
    integer(c_size_t) :: iterations
  end type rgmin_rtr_tcg_result_t

  public :: rgmin_method_from_name
  public :: rgmin_control_init
  public :: rgmin_backward_error_floor
  public :: rgmin_version
  public :: rgmin_abi_stamp
  public :: rgmin_abi_compatible
  public :: rgmin_ccd_layout, rgmin_ccd_point, rgmin_legendre_rule
  public :: rgmin_last_error
  public :: rgmin_last_error_message
  public :: rgmin_tensor_borrow_cpu_f64
  public :: rgmin_tensor_free
  public :: rgmin_minimize_opts_sized
  public :: rgmin_minimize_hess_opts_sized
  public :: rgmin_minimize_eindir_sized
  public :: rgmin_minimize_eindir_opts_sized
  public :: rgmin_solver_create_sized
  public :: rgmin_solver_free
  public :: rgmin_solver_forget
  public :: rgmin_solver_rebase
  public :: rgmin_solver_forget_evaluation
  public :: rgmin_solver_set_maxmove
  public :: rgmin_solver_set_qn_step
  public :: rgmin_exp_default
  public :: rgmin_solver_set_exp
  public :: rgmin_solver_clear_exp
  public :: rgmin_solver_exp_mu
  public :: rgmin_solver_set_exp_mu_floor
  public :: rgmin_precon_init
  public :: rgmin_solver_set_precon
  public :: rgmin_solver_set_precon_lattice
  public :: rgmin_precon_hessian
  public :: rgmin_solver_clear_precon
  public :: rgmin_solver_precon_scale
  public :: rgmin_solver_set_accept
  public :: rgmin_solver_set_gromacs_steep
  public :: rgmin_gromacs_steep_max_constraint_shrinks
  public :: rgmin_solver_set_gromacs_cg
  public :: rgmin_solver_set_gromacs_lbfgs
  public :: rgmin_solver_set_fire_variant
  public :: rgmin_solver_set_quickmin_cell
  public :: rgmin_solver_set_quickmin_variant
  public :: rgmin_solver_set_objective_roundoff
  public :: rgmin_solver_set_stop_norm
  public :: rgmin_solver_set_cell_block
  public :: rgmin_solver_set_error_on_unmet
  public :: rgmin_solver_set_backward_polish
  public :: rgmin_solver_set_require_convergence
  public :: rgmin_solver_set_fire_preset
  public :: rgmin_solver_set_fire_abc
  public :: rgmin_solver_set_fire_config
  public :: rgmin_solver_set_fire_cap_two_step_overshoot
  public :: rgmin_solver_set_lbfgs_capped
  public :: rgmin_solver_set_lbfgs_scaled
  public :: rgmin_solver_set_lbfgs_wolfe
  public :: rgmin_solver_set_fixed_h0
  public :: rgmin_solver_set_ase_linesearch
  public :: rgmin_solver_set_lbfgs_trust
  public :: rgmin_solver_lbfgs_trust_radius
  public :: rgmin_solver_set_etol
  public :: rgmin_solver_clear_etol
  public :: rgmin_solver_set_max_evals
  public :: rgmin_solver_clear_max_evals
  public :: rgmin_solver_evals
  public :: rgmin_solver_set_atom_maxmove
  public :: rgmin_solver_set_geometry_step
  public :: rgmin_solver_set_project_rigid
  public :: rgmin_solver_set_rigid_mode
  public :: rgmin_solver_set_rigid_mass_metric
  public :: rgmin_solver_set_rigid_mass_weighted
  public :: rgmin_solver_set_pbc_axes
  public :: rgmin_solver_set_frozen
  public :: rgmin_solver_set_broken_axes
  public :: rgmin_solver_set_extra_updates
  public :: rgmin_solver_set_cautious
  public :: rgmin_solver_set_lbfgs_neb_guards
  public :: rgmin_solver_set_highs
  public :: rgmin_solver_set_box
  public :: rgmin_solver_set_trust
  public :: rgmin_solver_set_highs_trust
  public :: rgmin_solver_add_equality
  public :: rgmin_solver_clear_equalities
  public :: rgmin_solver_set_highs_solver
  public :: rgmin_solver_set_highs_crossover
  public :: rgmin_solver_set_highs_time_limit
  public :: rgmin_solver_highs_timeouts
  public :: rgmin_solver_set_highs_callback
  public :: rgmin_solver_set_manifold
  public :: rgmin_solver_set_oblique
  public :: rgmin_solver_set_stiefel
  public :: rgmin_solver_set_complex_circle
  public :: rgmin_solver_set_euclidean_complex
  public :: rgmin_solver_set_constant
  public :: rgmin_solver_set_multinomial_ds
  public :: rgmin_solver_set_multinomial_sym
  public :: rgmin_solver_set_sphere_complex
  public :: rgmin_solver_set_positive
  public :: rgmin_solver_set_centered_matrix
  public :: rgmin_solver_set_factor_shape
  public :: rgmin_solver_set_unitary
  public :: rgmin_solver_set_power
  public :: rgmin_solver_set_masses
  public :: rgmin_solver_set_periodic
  public :: rgmin_last_constraint_error
  public :: rgmin_constraints_create
  public :: rgmin_constraints_create_at
  public :: rgmin_constraints_free
  public :: rgmin_constraints_set_masses
  public :: rgmin_constraints_set_solver
  public :: rgmin_constraints_set_settle
  public :: rgmin_constraints_set_tolerance
  public :: rgmin_constraints_set_lincs_order
  public :: rgmin_constraints_excess
  public :: rgmin_constraints_constrain
  public :: rgmin_solver_set_distance_constraints
  public :: rgmin_solver_clear_distance_constraints
  public :: rgmin_solver_set_level_set
  public :: rgmin_solver_clear_level_set
  public :: rgmin_solver_step
  public :: rgmin_solver_step_hess
  public :: rgmin_solver_step_fg
  public :: rgmin_solver_step_hess_fg
  public :: rgmin_solver_push_pair
  public :: rgmin_solver_dim
  public :: rgmin_solver_steps
  public :: rgmin_solver_gradient_calls
  public :: rgmin_solver_hvp_calls
  public :: rgmin_solver_pair_count
  public :: rgmin_solver_report_gradient
  public :: rgmin_solver_unresolved_curvature
  public :: rgmin_solver_set_linesearch
  public :: rgmin_solver_set_cg_probe
  public :: rgmin_linesearch_create
  public :: rgmin_linesearch
  public :: rgmin_linesearch_free
  public :: rgmin_lbfgs_pairs_create
  public :: rgmin_lbfgs_pairs_push
  public :: rgmin_lbfgs_pairs_push_rho
  public :: rgmin_lbfgs_pairs_count
  public :: rgmin_lbfgs_pairs_clear
  public :: rgmin_lbfgs_pairs_free
  public :: rgmin_lbfgs_direction
  public :: rgmin_lbfgs_bb2_inverse_scale
  public :: rgmin_lbfgs_exclude_nonpositive_block
  public :: rgmin_solver_search_direction
  public :: rgmin_rcg_options_default
  public :: rgmin_minimize_rcg
  public :: rgmin_scg_params_default
  public :: rgmin_scg_options_default
  public :: rgmin_minimize_scg_with_options_sized
  public :: rgmin_rlbfgs_default
  public :: rgmin_minimize_rlbfgs_sized
  public :: rgmin_eigen_params_default
  public :: rgmin_lowest_eigenpair
  public :: rgmin_minimize_hvp_opts_sized
  public :: rgmin_minimize_hvp_precond_sized
  public :: rgmin_solver_step_hvp
  public :: rgmin_eigen_options_default
  public :: rgmin_lowest_eigenpairs
  public :: rgmin_lowest_eigenpairs_ex
  public :: rgmin_lowest_eigenpair_with_options
  public :: rgmin_rigid_workspace_new
  public :: rgmin_rigid_workspace_free
  public :: rgmin_rigid_workspace_rank
  public :: rgmin_rigid_project
  public :: rgmin_rigid_project_hessian
  public :: rgmin_rigid_align
  public :: rgmin_manifold_stiefel_f
  public :: rgmin_manifold_spd_f
  public :: rgmin_manifold_rigid_quotient_f
  public :: rgmin_manifold_product
  public :: rgmin_manifold_free
  public :: rgmin_manifold_len
  public :: rgmin_manifold_project
  public :: rgmin_manifold_egrad_to_rgrad
  public :: rgmin_manifold_retract
  public :: rgmin_manifold_exp
  public :: rgmin_manifold_log
  public :: rgmin_manifold_transport
  public :: rgmin_manifold_inner
  public :: rgmin_manifold_gradient_step
  public :: rgmin_rtr_tcg_solve
  public :: rgmin_rtr_radius_update
  public :: rgmin_lowest_eigenpair_on_manifold
  public :: rgmin_lowest_eigenpairs_projected
  public :: rgmin_bfgs_hessian_update
  public :: rgmin_sr1_hessian_update
  public :: rgmin_control_default
  public :: rgmin_minimize
  public :: rgmin_minimize_opts
  public :: rgmin_minimize_hess
  public :: rgmin_minimize_hess_opts
  public :: rgmin_minimize_eindir
  public :: rgmin_minimize_eindir_opts
  public :: rgmin_solver_create
  public :: rgmin_minimize_scg
  public :: rgmin_minimize_scg_with_options
  public :: rgmin_minimize_rlbfgs
  public :: rgmin_minimize_hvp
  public :: rgmin_minimize_hvp_opts
  public :: rgmin_minimize_hvp_precond

  public :: eindir_core_version
  public :: eindir_core_abi_family
  public :: eindir_core_abi_stamp
  public :: eindir_core_abi_compatible
  public :: eindir_last_error
  public :: eindir_objective_new
  public :: eindir_objective_free
  public :: eindir_objective_dim
  public :: eindir_objective_eval
  public :: eindir_objective_grad
  public :: eindir_objective_has_grad
  public :: eindir_objective_bounds_low
  public :: eindir_objective_bounds_high

  interface
    function rgmin_method_from_name(name, out) &
      bind(C, name="rgmin_method_from_name") result(fn_result)
      import :: c_ptr, c_int, c_int32_t
      type(c_ptr), value :: name
      type(c_ptr), value :: out
      integer(c_int32_t) :: fn_result
    end function rgmin_method_from_name

    function rgmin_control_init(c, struct_size) bind(C, name="rgmin_control_init") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_size_t
      type(c_ptr), value :: c
      integer(c_size_t), value :: struct_size
      integer(c_int32_t) :: fn_result
    end function rgmin_control_init

    function rgmin_backward_error_floor(value, x, n) &
      bind(C, name="rgmin_backward_error_floor") result(fn_result)
      import :: c_ptr, c_size_t, c_double
      real(c_double), value :: value
      type(c_ptr), value :: x
      integer(c_size_t), value :: n
      real(c_double) :: fn_result
    end function rgmin_backward_error_floor

    function rgmin_version() bind(C, name="rgmin_version") result(fn_result)
      import :: c_ptr
      type(c_ptr) :: fn_result
    end function rgmin_version

    function rgmin_abi_stamp() bind(C, name="rgmin_abi_stamp") result(fn_result)
      import :: rgmin_abi_stamp_t
      type(rgmin_abi_stamp_t) :: fn_result
    end function rgmin_abi_stamp

    function rgmin_abi_compatible(stamp) bind(C, name="rgmin_abi_compatible") result(fn_result)
      import :: c_ptr, c_int, c_int32_t
      type(c_ptr), value :: stamp
      integer(c_int32_t) :: fn_result
    end function rgmin_abi_compatible

    function rgmin_ccd_layout(dimension, radius, include_corners, points, corners, effective_radius) &
      bind(C, name="rgmin_ccd_layout") result(fn_result)
      import :: c_ptr, c_int, c_size_t, c_double, c_int32_t
      integer(c_size_t), value :: dimension
      real(c_double), value :: radius
      integer(c_int32_t), value :: include_corners
      type(c_ptr), value :: points, corners, effective_radius
      integer(c_int) :: fn_result
    end function rgmin_ccd_layout

    function rgmin_ccd_point(dimension, radius, include_corners, index, out, capacity) &
      bind(C, name="rgmin_ccd_point") result(fn_result)
      import :: c_ptr, c_int, c_size_t, c_double, c_int32_t
      integer(c_size_t), value :: dimension, index, capacity
      real(c_double), value :: radius
      integer(c_int32_t), value :: include_corners
      type(c_ptr), value :: out
      integer(c_int) :: fn_result
    end function rgmin_ccd_point

    function rgmin_legendre_rule(count, endpoints, nodes, weights, capacity) &
      bind(C, name="rgmin_legendre_rule") result(fn_result)
      import :: c_ptr, c_int, c_size_t, c_int32_t
      integer(c_size_t), value :: count, capacity
      integer(c_int32_t), value :: endpoints
      type(c_ptr), value :: nodes, weights
      integer(c_int) :: fn_result
    end function rgmin_legendre_rule

    function rgmin_last_error() bind(C, name="rgmin_last_error") result(fn_result)
      import :: c_ptr
      type(c_ptr) :: fn_result
    end function rgmin_last_error

    function rgmin_last_error_message() bind(C, name="rgmin_last_error_message") result(fn_result)
      import :: c_ptr
      type(c_ptr) :: fn_result
    end function rgmin_last_error_message

    function rgmin_tensor_borrow_cpu_f64(data, n) &
      bind(C, name="rgmin_tensor_borrow_cpu_f64") result(fn_result)
      import :: c_ptr, c_size_t
      type(c_ptr), value :: data
      integer(c_size_t), value :: n
      type(c_ptr) :: fn_result
    end function rgmin_tensor_borrow_cpu_f64

    subroutine rgmin_tensor_free(tensor) bind(C, name="rgmin_tensor_free")
      import :: c_ptr
      type(c_ptr), value :: tensor
    end subroutine rgmin_tensor_free

    function rgmin_minimize_opts_sized(eval, grad, user, x, ctrl, ctrl_size, method, &
      error_on_unmet, backward_polish, out) &
      bind(C, name="rgmin_minimize_opts_sized") result(fn_result)
      import :: c_ptr, c_funptr, c_int, c_int32_t, c_size_t
      type(c_funptr), value :: eval
      type(c_funptr), value :: grad
      type(c_ptr), value :: user
      type(c_ptr), value :: x
      type(c_ptr), value :: ctrl
      integer(c_size_t), value :: ctrl_size
      integer(c_int32_t), value :: method
      integer(c_int), value :: error_on_unmet
      integer(c_int), value :: backward_polish
      type(c_ptr), value :: out
      integer(c_int32_t) :: fn_result
    end function rgmin_minimize_opts_sized

    function rgmin_minimize_hess_opts_sized(eval, grad, hess, user, x, ctrl, ctrl_size, method, &
      error_on_unmet, backward_polish, out) &
      bind(C, name="rgmin_minimize_hess_opts_sized") result(fn_result)
      import :: c_ptr, c_funptr, c_int, c_int32_t, c_size_t
      type(c_funptr), value :: eval
      type(c_funptr), value :: grad
      type(c_funptr), value :: hess
      type(c_ptr), value :: user
      type(c_ptr), value :: x
      type(c_ptr), value :: ctrl
      integer(c_size_t), value :: ctrl_size
      integer(c_int32_t), value :: method
      integer(c_int), value :: error_on_unmet
      integer(c_int), value :: backward_polish
      type(c_ptr), value :: out
      integer(c_int32_t) :: fn_result
    end function rgmin_minimize_hess_opts_sized

    function rgmin_minimize_eindir_sized(objective, stamp, x, ctrl, ctrl_size, method, out) &
      bind(C, name="rgmin_minimize_eindir_sized") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_size_t
      type(c_ptr), value :: objective
      type(c_ptr), value :: stamp
      type(c_ptr), value :: x
      type(c_ptr), value :: ctrl
      integer(c_size_t), value :: ctrl_size
      integer(c_int32_t), value :: method
      type(c_ptr), value :: out
      integer(c_int32_t) :: fn_result
    end function rgmin_minimize_eindir_sized

    function rgmin_minimize_eindir_opts_sized(objective, stamp, x, ctrl, ctrl_size, method, &
      error_on_unmet, backward_polish, out) &
      bind(C, name="rgmin_minimize_eindir_opts_sized") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_size_t
      type(c_ptr), value :: objective
      type(c_ptr), value :: stamp
      type(c_ptr), value :: x
      type(c_ptr), value :: ctrl
      integer(c_size_t), value :: ctrl_size
      integer(c_int32_t), value :: method
      integer(c_int), value :: error_on_unmet
      integer(c_int), value :: backward_polish
      type(c_ptr), value :: out
      integer(c_int32_t) :: fn_result
    end function rgmin_minimize_eindir_opts_sized

    function rgmin_solver_create_sized(method, ctrl, ctrl_size, dim) &
      bind(C, name="rgmin_solver_create_sized") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_size_t
      integer(c_int32_t), value :: method
      type(c_ptr), value :: ctrl
      integer(c_size_t), value :: ctrl_size
      integer(c_size_t), value :: dim
      type(c_ptr) :: fn_result
    end function rgmin_solver_create_sized

    subroutine rgmin_solver_free(solver) bind(C, name="rgmin_solver_free")
      import :: c_ptr
      type(c_ptr), value :: solver
    end subroutine rgmin_solver_free

    subroutine rgmin_solver_forget(solver) bind(C, name="rgmin_solver_forget")
      import :: c_ptr
      type(c_ptr), value :: solver
    end subroutine rgmin_solver_forget

    subroutine rgmin_solver_rebase(solver) bind(C, name="rgmin_solver_rebase")
      import :: c_ptr
      type(c_ptr), value :: solver
    end subroutine rgmin_solver_rebase

    subroutine rgmin_solver_forget_evaluation(solver) bind(C, name="rgmin_solver_forget_evaluation")
      import :: c_ptr
      type(c_ptr), value :: solver
    end subroutine rgmin_solver_forget_evaluation

    subroutine rgmin_solver_set_maxmove(solver, maxmove) bind(C, name="rgmin_solver_set_maxmove")
      import :: c_ptr, c_double
      type(c_ptr), value :: solver
      real(c_double), value :: maxmove
    end subroutine rgmin_solver_set_maxmove

    subroutine rgmin_solver_set_qn_step(solver, step) bind(C, name="rgmin_solver_set_qn_step")
      import :: c_ptr, c_int, c_int32_t
      type(c_ptr), value :: solver
      integer(c_int32_t), value :: step
    end subroutine rgmin_solver_set_qn_step

    function rgmin_exp_default() bind(C, name="rgmin_exp_default") result(fn_result)
      import :: rgmin_exp_t
      type(rgmin_exp_t) :: fn_result
    end function rgmin_exp_default

    function rgmin_solver_set_exp(solver, params, pair_i, pair_j, distance, npair, anchor_i, &
      anchor_r, nanchor) bind(C, name="rgmin_solver_set_exp") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_size_t
      type(c_ptr), value :: solver
      type(c_ptr), value :: params
      type(c_ptr), value :: pair_i
      type(c_ptr), value :: pair_j
      type(c_ptr), value :: distance
      integer(c_size_t), value :: npair
      type(c_ptr), value :: anchor_i
      type(c_ptr), value :: anchor_r
      integer(c_size_t), value :: nanchor
      integer(c_int32_t) :: fn_result
    end function rgmin_solver_set_exp

    subroutine rgmin_solver_clear_exp(solver) bind(C, name="rgmin_solver_clear_exp")
      import :: c_ptr
      type(c_ptr), value :: solver
    end subroutine rgmin_solver_clear_exp

    function rgmin_solver_exp_mu(solver) bind(C, name="rgmin_solver_exp_mu") result(fn_result)
      import :: c_ptr, c_double
      type(c_ptr), value :: solver
      real(c_double) :: fn_result
    end function rgmin_solver_exp_mu

    function rgmin_solver_set_exp_mu_floor(solver, on) &
      bind(C, name="rgmin_solver_set_exp_mu_floor") result(fn_result)
      import :: c_ptr, c_int, c_int32_t
      type(c_ptr), value :: solver
      integer(c_int), value :: on
      integer(c_int32_t) :: fn_result
    end function rgmin_solver_set_exp_mu_floor

    subroutine rgmin_precon_init(p, kind) bind(C, name="rgmin_precon_init")
      import :: c_ptr, c_int, c_int32_t
      type(c_ptr), value :: p
      integer(c_int32_t), value :: kind
    end subroutine rgmin_precon_init

    function rgmin_solver_set_precon(s, p) bind(C, name="rgmin_solver_set_precon") result(fn_result)
      import :: c_ptr, c_int, c_int32_t
      type(c_ptr), value :: s
      type(c_ptr), value :: p
      integer(c_int32_t) :: fn_result
    end function rgmin_solver_set_precon

    ! Each Fortran column holds one lattice vector, or zeros for an open axis.
    function rgmin_solver_set_precon_lattice(s, p, lattice) &
      bind(C, name="rgmin_solver_set_precon_lattice") result(fn_result)
      import :: c_ptr, c_int32_t
      type(c_ptr), value :: s, p, lattice
      integer(c_int32_t) :: fn_result
    end function rgmin_solver_set_precon_lattice

    function rgmin_precon_hessian(p, lattice, x, n, hessian) &
      bind(C, name="rgmin_precon_hessian") result(fn_result)
      import :: c_ptr, c_int32_t, c_size_t
      type(c_ptr), value :: p, lattice, x
      integer(c_size_t), value :: n
      type(c_ptr), value :: hessian
      integer(c_int32_t) :: fn_result
    end function rgmin_precon_hessian

    subroutine rgmin_solver_clear_precon(s) bind(C, name="rgmin_solver_clear_precon")
      import :: c_ptr
      type(c_ptr), value :: s
    end subroutine rgmin_solver_clear_precon

    function rgmin_solver_precon_scale(s) &
      bind(C, name="rgmin_solver_precon_scale") result(fn_result)
      import :: c_ptr, c_double
      type(c_ptr), value :: s
      real(c_double) :: fn_result
    end function rgmin_solver_precon_scale

    subroutine rgmin_solver_set_accept(solver, accept) bind(C, name="rgmin_solver_set_accept")
      import :: c_ptr, c_int, c_int32_t
      type(c_ptr), value :: solver
      integer(c_int32_t), value :: accept
    end subroutine rgmin_solver_set_accept

    function rgmin_solver_set_gromacs_steep(solver, shrink, max_constraint_shrinks) &
      bind(C, name="rgmin_solver_set_gromacs_steep") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_double
      type(c_ptr), value :: solver
      real(c_double), value :: shrink
      integer(c_int32_t), value :: max_constraint_shrinks
      integer(c_int32_t) :: fn_result
    end function rgmin_solver_set_gromacs_steep

    function rgmin_gromacs_steep_max_constraint_shrinks(step_size, shrink) &
      bind(C, name="rgmin_gromacs_steep_max_constraint_shrinks") result(fn_result)
      import :: c_int, c_int32_t, c_double
      real(c_double), value :: step_size
      real(c_double), value :: shrink
      integer(c_int32_t) :: fn_result
    end function rgmin_gromacs_steep_max_constraint_shrinks

    function rgmin_solver_set_gromacs_cg(solver, nstcgsteep) &
      bind(C, name="rgmin_solver_set_gromacs_cg") result(fn_result)
      import :: c_ptr, c_int, c_int32_t
      type(c_ptr), value :: solver
      integer(c_int32_t), value :: nstcgsteep
      integer(c_int32_t) :: fn_result
    end function rgmin_solver_set_gromacs_cg

    function rgmin_solver_set_gromacs_lbfgs(solver, nbfgscorr) &
      bind(C, name="rgmin_solver_set_gromacs_lbfgs") result(fn_result)
      import :: c_ptr, c_int, c_int32_t
      type(c_ptr), value :: solver
      integer(c_int32_t), value :: nbfgscorr
      integer(c_int32_t) :: fn_result
    end function rgmin_solver_set_gromacs_lbfgs

    subroutine rgmin_solver_set_fire_variant(solver, variant) &
      bind(C, name="rgmin_solver_set_fire_variant")
      import :: c_ptr, c_int, c_int32_t
      type(c_ptr), value :: solver
      integer(c_int32_t), value :: variant
    end subroutine rgmin_solver_set_fire_variant

    function rgmin_solver_set_quickmin_cell(solver, at) &
      bind(C, name="rgmin_solver_set_quickmin_cell") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_size_t
      type(c_ptr), value :: solver
      integer(c_size_t), value :: at
      integer(c_int32_t) :: fn_result
    end function rgmin_solver_set_quickmin_cell

    subroutine rgmin_solver_set_quickmin_variant(solver, variant) &
      bind(C, name="rgmin_solver_set_quickmin_variant")
      import :: c_ptr, c_int, c_int32_t
      type(c_ptr), value :: solver
      integer(c_int32_t), value :: variant
    end subroutine rgmin_solver_set_quickmin_variant

    function rgmin_solver_set_objective_roundoff(solver, relative) &
      bind(C, name="rgmin_solver_set_objective_roundoff") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_double
      type(c_ptr), value :: solver
      real(c_double), value :: relative
      integer(c_int32_t) :: fn_result
    end function rgmin_solver_set_objective_roundoff

    function rgmin_solver_set_stop_norm(solver, norm) &
      bind(C, name="rgmin_solver_set_stop_norm") result(fn_result)
      import :: c_ptr, c_int, c_int32_t
      type(c_ptr), value :: solver
      integer(c_int32_t), value :: norm
      integer(c_int32_t) :: fn_result
    end function rgmin_solver_set_stop_norm

    function rgmin_solver_set_cell_block(solver, at, maxmove) &
      bind(C, name="rgmin_solver_set_cell_block") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_size_t, c_double
      type(c_ptr), value :: solver
      integer(c_size_t), value :: at
      real(c_double), value :: maxmove
      integer(c_int32_t) :: fn_result
    end function rgmin_solver_set_cell_block

    subroutine rgmin_solver_set_error_on_unmet(solver, on) &
      bind(C, name="rgmin_solver_set_error_on_unmet")
      import :: c_ptr, c_int, c_int32_t
      type(c_ptr), value :: solver
      integer(c_int32_t), value :: on
    end subroutine rgmin_solver_set_error_on_unmet

    subroutine rgmin_solver_set_backward_polish(solver, on) &
      bind(C, name="rgmin_solver_set_backward_polish")
      import :: c_ptr, c_int, c_int32_t
      type(c_ptr), value :: solver
      integer(c_int32_t), value :: on
    end subroutine rgmin_solver_set_backward_polish

    subroutine rgmin_solver_set_require_convergence(solver, on) &
      bind(C, name="rgmin_solver_set_require_convergence")
      import :: c_ptr, c_int, c_int32_t
      type(c_ptr), value :: solver
      integer(c_int32_t), value :: on
    end subroutine rgmin_solver_set_require_convergence

    function rgmin_solver_set_fire_preset(solver, preset) &
      bind(C, name="rgmin_solver_set_fire_preset") result(fn_result)
      import :: c_ptr, c_int, c_int32_t
      type(c_ptr), value :: solver
      integer(c_int32_t), value :: preset
      integer(c_int32_t) :: fn_result
    end function rgmin_solver_set_fire_preset

    function rgmin_solver_set_fire_abc(solver, on) &
      bind(C, name="rgmin_solver_set_fire_abc") result(fn_result)
      import :: c_ptr, c_int, c_int32_t
      type(c_ptr), value :: solver
      integer(c_int32_t), value :: on
      integer(c_int32_t) :: fn_result
    end function rgmin_solver_set_fire_abc

    function rgmin_solver_set_fire_config(solver, dt, dt_max, n_min, f_inc, f_dec, alpha, &
        f_alpha) bind(C, name="rgmin_solver_set_fire_config") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_size_t, c_double
      type(c_ptr), value :: solver
      real(c_double), value :: dt
      real(c_double), value :: dt_max
      integer(c_size_t), value :: n_min
      real(c_double), value :: f_inc
      real(c_double), value :: f_dec
      real(c_double), value :: alpha
      real(c_double), value :: f_alpha
      integer(c_int32_t) :: fn_result
    end function rgmin_solver_set_fire_config

    function rgmin_solver_set_fire_cap_two_step_overshoot(solver, on) &
      bind(C, name="rgmin_solver_set_fire_cap_two_step_overshoot") result(fn_result)
      import :: c_ptr, c_int, c_int32_t
      type(c_ptr), value :: solver
      integer(c_int32_t), value :: on
      integer(c_int32_t) :: fn_result
    end function rgmin_solver_set_fire_cap_two_step_overshoot

    function rgmin_solver_set_lbfgs_capped(solver, max_atom) &
      bind(C, name="rgmin_solver_set_lbfgs_capped") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_double
      type(c_ptr), value :: solver
      real(c_double), value :: max_atom
      integer(c_int32_t) :: fn_result
    end function rgmin_solver_set_lbfgs_capped

    function rgmin_solver_set_lbfgs_scaled(solver, max_atom) &
      bind(C, name="rgmin_solver_set_lbfgs_scaled") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_double
      type(c_ptr), value :: solver
      real(c_double), value :: max_atom
      integer(c_int32_t) :: fn_result
    end function rgmin_solver_set_lbfgs_scaled

    function rgmin_solver_set_lbfgs_wolfe(solver) &
      bind(C, name="rgmin_solver_set_lbfgs_wolfe") result(fn_result)
      import :: c_ptr, c_int, c_int32_t
      type(c_ptr), value :: solver
      integer(c_int32_t) :: fn_result
    end function rgmin_solver_set_lbfgs_wolfe

    function rgmin_solver_set_fixed_h0(solver, h0) &
      bind(C, name="rgmin_solver_set_fixed_h0") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_double
      type(c_ptr), value :: solver
      real(c_double), value :: h0
      integer(c_int32_t) :: fn_result
    end function rgmin_solver_set_fixed_h0

    function rgmin_solver_set_ase_linesearch(solver, stpmax) &
      bind(C, name="rgmin_solver_set_ase_linesearch") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_double
      type(c_ptr), value :: solver
      real(c_double), value :: stpmax
      integer(c_int32_t) :: fn_result
    end function rgmin_solver_set_ase_linesearch

    function rgmin_solver_set_lbfgs_trust(solver, radius) &
      bind(C, name="rgmin_solver_set_lbfgs_trust") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_double
      type(c_ptr), value :: solver
      real(c_double), value :: radius
      integer(c_int32_t) :: fn_result
    end function rgmin_solver_set_lbfgs_trust

    function rgmin_solver_lbfgs_trust_radius(solver) &
      bind(C, name="rgmin_solver_lbfgs_trust_radius") result(fn_result)
      import :: c_ptr, c_double
      type(c_ptr), value :: solver
      real(c_double) :: fn_result
    end function rgmin_solver_lbfgs_trust_radius

    function rgmin_solver_set_etol(solver, etol) &
      bind(C, name="rgmin_solver_set_etol") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_double
      type(c_ptr), value :: solver
      real(c_double), value :: etol
      integer(c_int32_t) :: fn_result
    end function rgmin_solver_set_etol

    subroutine rgmin_solver_clear_etol(solver) bind(C, name="rgmin_solver_clear_etol")
      import :: c_ptr
      type(c_ptr), value :: solver
    end subroutine rgmin_solver_clear_etol

    function rgmin_solver_set_max_evals(solver, max_evals) &
      bind(C, name="rgmin_solver_set_max_evals") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_size_t
      type(c_ptr), value :: solver
      integer(c_size_t), value :: max_evals
      integer(c_int32_t) :: fn_result
    end function rgmin_solver_set_max_evals

    subroutine rgmin_solver_clear_max_evals(solver) bind(C, name="rgmin_solver_clear_max_evals")
      import :: c_ptr
      type(c_ptr), value :: solver
    end subroutine rgmin_solver_clear_max_evals

    function rgmin_solver_evals(solver) bind(C, name="rgmin_solver_evals") result(fn_result)
      import :: c_ptr, c_size_t
      type(c_ptr), value :: solver
      integer(c_size_t) :: fn_result
    end function rgmin_solver_evals

    subroutine rgmin_solver_set_atom_maxmove(solver, maxmove) &
      bind(C, name="rgmin_solver_set_atom_maxmove")
      import :: c_ptr, c_double
      type(c_ptr), value :: solver
      real(c_double), value :: maxmove
    end subroutine rgmin_solver_set_atom_maxmove

    subroutine rgmin_solver_set_geometry_step(solver, enabled) &
      bind(C, name="rgmin_solver_set_geometry_step")
      import :: c_ptr, c_int, c_int32_t
      type(c_ptr), value :: solver
      integer(c_int32_t), value :: enabled
    end subroutine rgmin_solver_set_geometry_step

    subroutine rgmin_solver_set_project_rigid(solver, enabled) &
      bind(C, name="rgmin_solver_set_project_rigid")
      import :: c_ptr, c_int, c_int32_t
      type(c_ptr), value :: solver
      integer(c_int32_t), value :: enabled
    end subroutine rgmin_solver_set_project_rigid

    subroutine rgmin_solver_set_rigid_mode(solver, mode) bind(C, name="rgmin_solver_set_rigid_mode")
      import :: c_ptr, c_int, c_int32_t
      type(c_ptr), value :: solver
      integer(c_int32_t), value :: mode
    end subroutine rgmin_solver_set_rigid_mode

    subroutine rgmin_solver_set_rigid_mass_metric(solver, enabled) &
      bind(C, name="rgmin_solver_set_rigid_mass_metric")
      import :: c_ptr, c_int, c_int32_t
      type(c_ptr), value :: solver
      integer(c_int32_t), value :: enabled
    end subroutine rgmin_solver_set_rigid_mass_metric

    subroutine rgmin_solver_set_rigid_mass_weighted(solver, enabled) &
      bind(C, name="rgmin_solver_set_rigid_mass_weighted")
      import :: c_ptr, c_int, c_int32_t
      type(c_ptr), value :: solver
      integer(c_int32_t), value :: enabled
    end subroutine rgmin_solver_set_rigid_mass_weighted

    subroutine rgmin_solver_set_pbc_axes(solver, x, y, z) bind(C, name="rgmin_solver_set_pbc_axes")
      import :: c_ptr, c_int, c_int32_t
      type(c_ptr), value :: solver
      integer(c_int32_t), value :: x
      integer(c_int32_t), value :: y
      integer(c_int32_t), value :: z
    end subroutine rgmin_solver_set_pbc_axes

    subroutine rgmin_solver_set_frozen(solver, frozen, len) bind(C, name="rgmin_solver_set_frozen")
      import :: c_ptr, c_size_t
      type(c_ptr), value :: solver
      type(c_ptr), value :: frozen
      integer(c_size_t), value :: len
    end subroutine rgmin_solver_set_frozen

    subroutine rgmin_solver_set_broken_axes(solver, tx, ty, tz, rx, ry, rz) &
      bind(C, name="rgmin_solver_set_broken_axes")
      import :: c_ptr, c_int, c_int32_t
      type(c_ptr), value :: solver
      integer(c_int32_t), value :: tx
      integer(c_int32_t), value :: ty
      integer(c_int32_t), value :: tz
      integer(c_int32_t), value :: rx
      integer(c_int32_t), value :: ry
      integer(c_int32_t), value :: rz
    end subroutine rgmin_solver_set_broken_axes

    subroutine rgmin_solver_set_extra_updates(solver, extra) &
      bind(C, name="rgmin_solver_set_extra_updates")
      import :: c_ptr, c_size_t
      type(c_ptr), value :: solver
      integer(c_size_t), value :: extra
    end subroutine rgmin_solver_set_extra_updates

    subroutine rgmin_solver_set_cautious(solver, eps, alpha) &
      bind(C, name="rgmin_solver_set_cautious")
      import :: c_ptr, c_double
      type(c_ptr), value :: solver
      real(c_double), value :: eps
      real(c_double), value :: alpha
    end subroutine rgmin_solver_set_cautious

    subroutine rgmin_solver_set_lbfgs_neb_guards(solver, enabled) &
      bind(C, name="rgmin_solver_set_lbfgs_neb_guards")
      import :: c_ptr, c_int, c_int32_t
      type(c_ptr), value :: solver
      integer(c_int32_t), value :: enabled
    end subroutine rgmin_solver_set_lbfgs_neb_guards

    function rgmin_solver_set_highs(solver, enabled) &
      bind(C, name="rgmin_solver_set_highs") result(fn_result)
      import :: c_ptr, c_int, c_int32_t
      type(c_ptr), value :: solver
      integer(c_int32_t), value :: enabled
      integer(c_int32_t) :: fn_result
    end function rgmin_solver_set_highs

    function rgmin_solver_set_box(solver, lower, upper, n) &
      bind(C, name="rgmin_solver_set_box") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_size_t
      type(c_ptr), value :: solver
      type(c_ptr), value :: lower
      type(c_ptr), value :: upper
      integer(c_size_t), value :: n
      integer(c_int32_t) :: fn_result
    end function rgmin_solver_set_box

    function rgmin_solver_set_trust(solver, radius) &
      bind(C, name="rgmin_solver_set_trust") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_double
      type(c_ptr), value :: solver
      real(c_double), value :: radius
      integer(c_int32_t) :: fn_result
    end function rgmin_solver_set_trust

    function rgmin_solver_set_highs_trust(solver, radius) &
      bind(C, name="rgmin_solver_set_highs_trust") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_double
      type(c_ptr), value :: solver
      real(c_double), value :: radius
      integer(c_int32_t) :: fn_result
    end function rgmin_solver_set_highs_trust

    function rgmin_solver_add_equality(solver, idx, coef, nnz, rhs) &
      bind(C, name="rgmin_solver_add_equality") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_size_t, c_double
      type(c_ptr), value :: solver
      type(c_ptr), value :: idx
      type(c_ptr), value :: coef
      integer(c_size_t), value :: nnz
      real(c_double), value :: rhs
      integer(c_int32_t) :: fn_result
    end function rgmin_solver_add_equality

    function rgmin_solver_clear_equalities(solver) &
      bind(C, name="rgmin_solver_clear_equalities") result(fn_result)
      import :: c_ptr, c_int, c_int32_t
      type(c_ptr), value :: solver
      integer(c_int32_t) :: fn_result
    end function rgmin_solver_clear_equalities

    function rgmin_solver_set_highs_solver(solver, kind) &
      bind(C, name="rgmin_solver_set_highs_solver") result(fn_result)
      import :: c_ptr, c_int, c_int32_t
      type(c_ptr), value :: solver
      integer(c_int32_t), value :: kind
      integer(c_int32_t) :: fn_result
    end function rgmin_solver_set_highs_solver

    function rgmin_solver_set_highs_crossover(solver, kind) &
      bind(C, name="rgmin_solver_set_highs_crossover") result(fn_result)
      import :: c_ptr, c_int, c_int32_t
      type(c_ptr), value :: solver
      integer(c_int32_t), value :: kind
      integer(c_int32_t) :: fn_result
    end function rgmin_solver_set_highs_crossover

    function rgmin_solver_set_highs_time_limit(solver, seconds) &
      bind(C, name="rgmin_solver_set_highs_time_limit") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_double
      type(c_ptr), value :: solver
      real(c_double), value :: seconds
      integer(c_int32_t) :: fn_result
    end function rgmin_solver_set_highs_time_limit

    function rgmin_solver_highs_timeouts(solver) &
      bind(C, name="rgmin_solver_highs_timeouts") result(fn_result)
      import :: c_ptr, c_size_t
      type(c_ptr), value :: solver
      integer(c_size_t) :: fn_result
    end function rgmin_solver_highs_timeouts

    function rgmin_solver_set_highs_callback(solver, cb, user) &
      bind(C, name="rgmin_solver_set_highs_callback") result(fn_result)
      import :: c_ptr, c_funptr, c_int, c_int32_t
      type(c_ptr), value :: solver
      type(c_funptr), value :: cb
      type(c_ptr), value :: user
      integer(c_int32_t) :: fn_result
    end function rgmin_solver_set_highs_callback

    subroutine rgmin_solver_set_manifold(solver, manifold) bind(C, name="rgmin_solver_set_manifold")
      import :: c_ptr, c_int, c_int32_t
      type(c_ptr), value :: solver
      integer(c_int32_t), value :: manifold
    end subroutine rgmin_solver_set_manifold

    subroutine rgmin_solver_set_oblique(solver, n, m) bind(C, name="rgmin_solver_set_oblique")
      import :: c_ptr, c_size_t
      type(c_ptr), value :: solver
      integer(c_size_t), value :: n
      integer(c_size_t), value :: m
    end subroutine rgmin_solver_set_oblique

    subroutine rgmin_solver_set_stiefel(solver, n, p) bind(C, name="rgmin_solver_set_stiefel")
      import :: c_ptr, c_size_t
      type(c_ptr), value :: solver
      integer(c_size_t), value :: n
      integer(c_size_t), value :: p
    end subroutine rgmin_solver_set_stiefel

    subroutine rgmin_solver_set_complex_circle(solver, n) &
      bind(C, name="rgmin_solver_set_complex_circle")
      import :: c_ptr, c_size_t
      type(c_ptr), value :: solver
      integer(c_size_t), value :: n
    end subroutine rgmin_solver_set_complex_circle

    subroutine rgmin_solver_set_euclidean_complex(solver, n) &
      bind(C, name="rgmin_solver_set_euclidean_complex")
      import :: c_ptr, c_size_t
      type(c_ptr), value :: solver
      integer(c_size_t), value :: n
    end subroutine rgmin_solver_set_euclidean_complex

    subroutine rgmin_solver_set_constant(solver, n) bind(C, name="rgmin_solver_set_constant")
      import :: c_ptr, c_size_t
      type(c_ptr), value :: solver
      integer(c_size_t), value :: n
    end subroutine rgmin_solver_set_constant

    subroutine rgmin_solver_set_multinomial_ds(solver, n) &
      bind(C, name="rgmin_solver_set_multinomial_ds")
      import :: c_ptr, c_size_t
      type(c_ptr), value :: solver
      integer(c_size_t), value :: n
    end subroutine rgmin_solver_set_multinomial_ds

    subroutine rgmin_solver_set_multinomial_sym(solver, n) &
      bind(C, name="rgmin_solver_set_multinomial_sym")
      import :: c_ptr, c_size_t
      type(c_ptr), value :: solver
      integer(c_size_t), value :: n
    end subroutine rgmin_solver_set_multinomial_sym

    subroutine rgmin_solver_set_sphere_complex(solver, n) &
      bind(C, name="rgmin_solver_set_sphere_complex")
      import :: c_ptr, c_size_t
      type(c_ptr), value :: solver
      integer(c_size_t), value :: n
    end subroutine rgmin_solver_set_sphere_complex

    subroutine rgmin_solver_set_positive(solver, n) bind(C, name="rgmin_solver_set_positive")
      import :: c_ptr, c_size_t
      type(c_ptr), value :: solver
      integer(c_size_t), value :: n
    end subroutine rgmin_solver_set_positive

    subroutine rgmin_solver_set_centered_matrix(solver, m, n, center_rows) &
      bind(C, name="rgmin_solver_set_centered_matrix")
      import :: c_ptr, c_int, c_int32_t, c_size_t
      type(c_ptr), value :: solver
      integer(c_size_t), value :: m
      integer(c_size_t), value :: n
      integer(c_int32_t), value :: center_rows
    end subroutine rgmin_solver_set_centered_matrix

    subroutine rgmin_solver_set_factor_shape(solver, n, p) &
      bind(C, name="rgmin_solver_set_factor_shape")
      import :: c_ptr, c_size_t
      type(c_ptr), value :: solver
      integer(c_size_t), value :: n
      integer(c_size_t), value :: p
    end subroutine rgmin_solver_set_factor_shape

    subroutine rgmin_solver_set_unitary(solver, n) bind(C, name="rgmin_solver_set_unitary")
      import :: c_ptr, c_size_t
      type(c_ptr), value :: solver
      integer(c_size_t), value :: n
    end subroutine rgmin_solver_set_unitary

    function rgmin_solver_set_power(solver, factor, block, count) &
      bind(C, name="rgmin_solver_set_power") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_size_t
      type(c_ptr), value :: solver
      integer(c_int32_t), value :: factor
      integer(c_size_t), value :: block
      integer(c_size_t), value :: count
      integer(c_int32_t) :: fn_result
    end function rgmin_solver_set_power

    function rgmin_solver_set_masses(solver, masses, n_atoms) &
      bind(C, name="rgmin_solver_set_masses") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_size_t
      type(c_ptr), value :: solver
      type(c_ptr), value :: masses
      integer(c_size_t), value :: n_atoms
      integer(c_int32_t) :: fn_result
    end function rgmin_solver_set_masses

    subroutine rgmin_solver_set_periodic(solver, enabled) bind(C, name="rgmin_solver_set_periodic")
      import :: c_ptr, c_int, c_int32_t
      type(c_ptr), value :: solver
      integer(c_int32_t), value :: enabled
    end subroutine rgmin_solver_set_periodic

    function rgmin_last_constraint_error() &
      bind(C, name="rgmin_last_constraint_error") result(fn_result)
      import :: c_int, c_int32_t
      integer(c_int32_t) :: fn_result
    end function rgmin_last_constraint_error

    function rgmin_constraints_create(pair_i, pair_j, lengths, npair) &
      bind(C, name="rgmin_constraints_create") result(fn_result)
      import :: c_ptr, c_size_t
      type(c_ptr), value :: pair_i
      type(c_ptr), value :: pair_j
      type(c_ptr), value :: lengths
      integer(c_size_t), value :: npair
      type(c_ptr) :: fn_result
    end function rgmin_constraints_create

    function rgmin_constraints_create_at(pair_i, pair_j, npair, x, n) &
      bind(C, name="rgmin_constraints_create_at") result(fn_result)
      import :: c_ptr, c_size_t
      type(c_ptr), value :: pair_i
      type(c_ptr), value :: pair_j
      integer(c_size_t), value :: npair
      type(c_ptr), value :: x
      integer(c_size_t), value :: n
      type(c_ptr) :: fn_result
    end function rgmin_constraints_create_at

    subroutine rgmin_constraints_free(set) bind(C, name="rgmin_constraints_free")
      import :: c_ptr
      type(c_ptr), value :: set
    end subroutine rgmin_constraints_free

    function rgmin_constraints_set_masses(set, masses, n_atoms) &
      bind(C, name="rgmin_constraints_set_masses") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_size_t
      type(c_ptr), value :: set
      type(c_ptr), value :: masses
      integer(c_size_t), value :: n_atoms
      integer(c_int32_t) :: fn_result
    end function rgmin_constraints_set_masses

    function rgmin_constraints_set_solver(set, solver) &
      bind(C, name="rgmin_constraints_set_solver") result(fn_result)
      import :: c_ptr, c_int, c_int32_t
      type(c_ptr), value :: set
      integer(c_int32_t), value :: solver
      integer(c_int32_t) :: fn_result
    end function rgmin_constraints_set_solver

    function rgmin_constraints_set_settle(set, on) &
      bind(C, name="rgmin_constraints_set_settle") result(fn_result)
      import :: c_ptr, c_int, c_int32_t
      type(c_ptr), value :: set
      integer(c_int32_t), value :: on
      integer(c_int32_t) :: fn_result
    end function rgmin_constraints_set_settle

    function rgmin_constraints_set_tolerance(set, tolerance) &
      bind(C, name="rgmin_constraints_set_tolerance") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_double
      type(c_ptr), value :: set
      real(c_double), value :: tolerance
      integer(c_int32_t) :: fn_result
    end function rgmin_constraints_set_tolerance

    function rgmin_constraints_set_lincs_order(set, order) &
      bind(C, name="rgmin_constraints_set_lincs_order") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_size_t
      type(c_ptr), value :: set
      integer(c_size_t), value :: order
      integer(c_int32_t) :: fn_result
    end function rgmin_constraints_set_lincs_order

    function rgmin_constraints_excess(set, x, n) &
      bind(C, name="rgmin_constraints_excess") result(fn_result)
      import :: c_ptr, c_size_t, c_double
      type(c_ptr), value :: set
      type(c_ptr), value :: x
      integer(c_size_t), value :: n
      real(c_double) :: fn_result
    end function rgmin_constraints_excess

    function rgmin_constraints_constrain(set, anchor, x, n) &
      bind(C, name="rgmin_constraints_constrain") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_size_t
      type(c_ptr), value :: set
      type(c_ptr), value :: anchor
      type(c_ptr), value :: x
      integer(c_size_t), value :: n
      integer(c_int32_t) :: fn_result
    end function rgmin_constraints_constrain

    function rgmin_solver_set_distance_constraints(solver, set) &
      bind(C, name="rgmin_solver_set_distance_constraints") result(fn_result)
      import :: c_ptr, c_int, c_int32_t
      type(c_ptr), value :: solver
      type(c_ptr), value :: set
      integer(c_int32_t) :: fn_result
    end function rgmin_solver_set_distance_constraints

    subroutine rgmin_solver_clear_distance_constraints(solver) &
      bind(C, name="rgmin_solver_clear_distance_constraints")
      import :: c_ptr
      type(c_ptr), value :: solver
    end subroutine rgmin_solver_clear_distance_constraints

    function rgmin_solver_set_level_set(solver, target) &
      bind(C, name="rgmin_solver_set_level_set") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_double
      type(c_ptr), value :: solver
      real(c_double), value :: target
      integer(c_int32_t) :: fn_result
    end function rgmin_solver_set_level_set

    subroutine rgmin_solver_clear_level_set(solver) bind(C, name="rgmin_solver_clear_level_set")
      import :: c_ptr
      type(c_ptr), value :: solver
    end subroutine rgmin_solver_clear_level_set

    function rgmin_solver_step(solver, eval, grad, user, x, out) &
      bind(C, name="rgmin_solver_step") result(fn_result)
      import :: c_ptr, c_funptr, c_int, c_int32_t
      type(c_ptr), value :: solver
      type(c_funptr), value :: eval
      type(c_funptr), value :: grad
      type(c_ptr), value :: user
      type(c_ptr), value :: x
      type(c_ptr), value :: out
      integer(c_int32_t) :: fn_result
    end function rgmin_solver_step

    function rgmin_solver_step_hess(solver, eval, grad, hess, user, x, out) &
      bind(C, name="rgmin_solver_step_hess") result(fn_result)
      import :: c_ptr, c_funptr, c_int, c_int32_t
      type(c_ptr), value :: solver
      type(c_funptr), value :: eval
      type(c_funptr), value :: grad
      type(c_funptr), value :: hess
      type(c_ptr), value :: user
      type(c_ptr), value :: x
      type(c_ptr), value :: out
      integer(c_int32_t) :: fn_result
    end function rgmin_solver_step_hess

    function rgmin_solver_step_fg(solver, evalgrad, user, x, out) &
      bind(C, name="rgmin_solver_step_fg") result(fn_result)
      import :: c_ptr, c_funptr, c_int, c_int32_t
      type(c_ptr), value :: solver
      type(c_funptr), value :: evalgrad
      type(c_ptr), value :: user
      type(c_ptr), value :: x
      type(c_ptr), value :: out
      integer(c_int32_t) :: fn_result
    end function rgmin_solver_step_fg

    function rgmin_solver_step_hess_fg(solver, evalgrad, hess, user, x, out) &
      bind(C, name="rgmin_solver_step_hess_fg") result(fn_result)
      import :: c_ptr, c_funptr, c_int, c_int32_t
      type(c_ptr), value :: solver
      type(c_funptr), value :: evalgrad
      type(c_funptr), value :: hess
      type(c_ptr), value :: user
      type(c_ptr), value :: x
      type(c_ptr), value :: out
      integer(c_int32_t) :: fn_result
    end function rgmin_solver_step_hess_fg

    function rgmin_solver_push_pair(solver, s, y, n) &
      bind(C, name="rgmin_solver_push_pair") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_size_t
      type(c_ptr), value :: solver
      type(c_ptr), value :: s
      type(c_ptr), value :: y
      integer(c_size_t), value :: n
      integer(c_int32_t) :: fn_result
    end function rgmin_solver_push_pair

    function rgmin_solver_dim(solver) bind(C, name="rgmin_solver_dim") result(fn_result)
      import :: c_ptr, c_size_t
      type(c_ptr), value :: solver
      integer(c_size_t) :: fn_result
    end function rgmin_solver_dim

    function rgmin_solver_steps(solver) bind(C, name="rgmin_solver_steps") result(fn_result)
      import :: c_ptr, c_size_t
      type(c_ptr), value :: solver
      integer(c_size_t) :: fn_result
    end function rgmin_solver_steps

    function rgmin_solver_gradient_calls(solver) &
      bind(C, name="rgmin_solver_gradient_calls") result(fn_result)
      import :: c_ptr, c_size_t
      type(c_ptr), value :: solver
      integer(c_size_t) :: fn_result
    end function rgmin_solver_gradient_calls

    function rgmin_solver_hvp_calls(solver) bind(C, name="rgmin_solver_hvp_calls") result(fn_result)
      import :: c_ptr, c_size_t
      type(c_ptr), value :: solver
      integer(c_size_t) :: fn_result
    end function rgmin_solver_hvp_calls

    function rgmin_solver_pair_count(solver) &
      bind(C, name="rgmin_solver_pair_count") result(fn_result)
      import :: c_ptr, c_size_t
      type(c_ptr), value :: solver
      integer(c_size_t) :: fn_result
    end function rgmin_solver_pair_count

    function rgmin_solver_report_gradient(solver, out, n) &
      bind(C, name="rgmin_solver_report_gradient") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_size_t
      type(c_ptr), value :: solver
      type(c_ptr), value :: out
      integer(c_size_t), value :: n
      integer(c_int32_t) :: fn_result
    end function rgmin_solver_report_gradient

    function rgmin_solver_unresolved_curvature(solver, hessian, measured, error) &
      bind(C, name="rgmin_solver_unresolved_curvature") result(fn_result)
      import :: c_ptr, c_int32_t
      type(c_ptr), value :: solver
      type(c_ptr), value :: hessian
      type(c_ptr), value :: measured
      type(c_ptr), value :: error
      integer(c_int32_t) :: fn_result
    end function rgmin_solver_unresolved_curvature

    function rgmin_solver_set_linesearch(solver, kind, c1, c2, maxiter) &
      bind(C, name="rgmin_solver_set_linesearch") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_size_t, c_double
      type(c_ptr), value :: solver
      integer(c_int32_t), value :: kind
      real(c_double), value :: c1
      real(c_double), value :: c2
      integer(c_size_t), value :: maxiter
      integer(c_int32_t) :: fn_result
    end function rgmin_solver_set_linesearch

    function rgmin_solver_set_cg_probe(solver, length) &
      bind(C, name="rgmin_solver_set_cg_probe") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_double
      type(c_ptr), value :: solver
      real(c_double), value :: length
      integer(c_int32_t) :: fn_result
    end function rgmin_solver_set_cg_probe

    function rgmin_linesearch_create(kind, x, dir, n, istep, c1, c2, beta, maxiter, tol) &
      bind(C, name="rgmin_linesearch_create") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_size_t, c_double
      integer(c_int32_t), value :: kind
      type(c_ptr), value :: x
      type(c_ptr), value :: dir
      integer(c_size_t), value :: n
      real(c_double), value :: istep
      real(c_double), value :: c1
      real(c_double), value :: c2
      real(c_double), value :: beta
      integer(c_size_t), value :: maxiter
      real(c_double), value :: tol
      type(c_ptr) :: fn_result
    end function rgmin_linesearch_create

    function rgmin_linesearch(search, f, g, x_out, alpha, value, need_eval) &
      bind(C, name="rgmin_linesearch") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_double
      type(c_ptr), value :: search
      real(c_double), value :: f
      type(c_ptr), value :: g
      type(c_ptr), value :: x_out
      type(c_ptr), value :: alpha
      type(c_ptr), value :: value
      type(c_ptr), value :: need_eval
      integer(c_int32_t) :: fn_result
    end function rgmin_linesearch

    subroutine rgmin_linesearch_free(search) bind(C, name="rgmin_linesearch_free")
      import :: c_ptr
      type(c_ptr), value :: search
    end subroutine rgmin_linesearch_free

    function rgmin_lbfgs_pairs_create(n, capacity) &
      bind(C, name="rgmin_lbfgs_pairs_create") result(fn_result)
      import :: c_ptr, c_size_t
      integer(c_size_t), value :: n
      integer(c_size_t), value :: capacity
      type(c_ptr) :: fn_result
    end function rgmin_lbfgs_pairs_create

    function rgmin_lbfgs_pairs_push(pairs, s, y, n, stored) &
      bind(C, name="rgmin_lbfgs_pairs_push") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_size_t
      type(c_ptr), value :: pairs
      type(c_ptr), value :: s
      type(c_ptr), value :: y
      integer(c_size_t), value :: n
      type(c_ptr), value :: stored
      integer(c_int32_t) :: fn_result
    end function rgmin_lbfgs_pairs_push

    function rgmin_lbfgs_pairs_push_rho(pairs, s, y, rho, n, stored) &
      bind(C, name="rgmin_lbfgs_pairs_push_rho") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_size_t, c_double
      type(c_ptr), value :: pairs
      type(c_ptr), value :: s
      type(c_ptr), value :: y
      real(c_double), value :: rho
      integer(c_size_t), value :: n
      type(c_ptr), value :: stored
      integer(c_int32_t) :: fn_result
    end function rgmin_lbfgs_pairs_push_rho

    function rgmin_lbfgs_pairs_count(pairs) &
      bind(C, name="rgmin_lbfgs_pairs_count") result(fn_result)
      import :: c_ptr, c_size_t
      type(c_ptr), value :: pairs
      integer(c_size_t) :: fn_result
    end function rgmin_lbfgs_pairs_count

    subroutine rgmin_lbfgs_pairs_clear(pairs) bind(C, name="rgmin_lbfgs_pairs_clear")
      import :: c_ptr
      type(c_ptr), value :: pairs
    end subroutine rgmin_lbfgs_pairs_clear

    subroutine rgmin_lbfgs_pairs_free(pairs) bind(C, name="rgmin_lbfgs_pairs_free")
      import :: c_ptr
      type(c_ptr), value :: pairs
    end subroutine rgmin_lbfgs_pairs_free

    function rgmin_lbfgs_direction(pairs, grad, h0_diag, apply_h0, user, dir, n) &
      bind(C, name="rgmin_lbfgs_direction") result(fn_result)
      import :: c_ptr, c_funptr, c_int, c_int32_t, c_size_t
      type(c_ptr), value :: pairs
      type(c_ptr), value :: grad
      type(c_ptr), value :: h0_diag
      type(c_funptr), value :: apply_h0
      type(c_ptr), value :: user
      type(c_ptr), value :: dir
      integer(c_size_t), value :: n
      integer(c_int32_t) :: fn_result
    end function rgmin_lbfgs_direction

    function rgmin_lbfgs_bb2_inverse_scale(s, y, n, fallback) &
      bind(C, name="rgmin_lbfgs_bb2_inverse_scale") result(fn_result)
      import :: c_ptr, c_size_t, c_double
      type(c_ptr), value :: s
      type(c_ptr), value :: y
      integer(c_size_t), value :: n
      real(c_double), value :: fallback
      real(c_double) :: fn_result
    end function rgmin_lbfgs_bb2_inverse_scale

    subroutine rgmin_lbfgs_exclude_nonpositive_block(s, y, n, offset, length) &
      bind(C, name="rgmin_lbfgs_exclude_nonpositive_block")
      import :: c_ptr, c_size_t
      type(c_ptr), value :: s
      type(c_ptr), value :: y
      integer(c_size_t), value :: n
      integer(c_size_t), value :: offset
      integer(c_size_t), value :: length
    end subroutine rgmin_lbfgs_exclude_nonpositive_block

    function rgmin_solver_search_direction(solver, grad, dir, n) &
      bind(C, name="rgmin_solver_search_direction") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_size_t
      type(c_ptr), value :: solver
      type(c_ptr), value :: grad
      type(c_ptr), value :: dir
      integer(c_size_t), value :: n
      integer(c_int32_t) :: fn_result
    end function rgmin_solver_search_direction

    function rgmin_rcg_options_default() bind(C, name="rgmin_rcg_options_default") result(fn_result)
      import :: rgmin_rcg_options_t
      type(rgmin_rcg_options_t) :: fn_result
    end function rgmin_rcg_options_default

    function rgmin_minimize_rcg(eval, grad, user, x, options, out) &
      bind(C, name="rgmin_minimize_rcg") result(fn_result)
      import :: c_ptr, c_funptr, c_int, c_int32_t
      type(c_funptr), value :: eval
      type(c_funptr), value :: grad
      type(c_ptr), value :: user
      type(c_ptr), value :: x
      type(c_ptr), value :: options
      type(c_ptr), value :: out
      integer(c_int32_t) :: fn_result
    end function rgmin_minimize_rcg

    function rgmin_scg_params_default() bind(C, name="rgmin_scg_params_default") result(fn_result)
      import :: rgmin_scg_params_t
      type(rgmin_scg_params_t) :: fn_result
    end function rgmin_scg_params_default

    function rgmin_scg_options_default() bind(C, name="rgmin_scg_options_default") result(fn_result)
      import :: rgmin_scg_options_t
      type(rgmin_scg_options_t) :: fn_result
    end function rgmin_scg_options_default

    function rgmin_minimize_scg_with_options_sized(eval, grad, curv, user, x, ctrl, ctrl_size, &
      params, options, out) bind(C, name="rgmin_minimize_scg_with_options_sized") result(fn_result)
      import :: c_ptr, c_funptr, c_int, c_int32_t, c_size_t
      type(c_funptr), value :: eval
      type(c_funptr), value :: grad
      type(c_funptr), value :: curv
      type(c_ptr), value :: user
      type(c_ptr), value :: x
      type(c_ptr), value :: ctrl
      integer(c_size_t), value :: ctrl_size
      type(c_ptr), value :: params
      type(c_ptr), value :: options
      type(c_ptr), value :: out
      integer(c_int32_t) :: fn_result
    end function rgmin_minimize_scg_with_options_sized

    function rgmin_rlbfgs_default() bind(C, name="rgmin_rlbfgs_default") result(fn_result)
      import :: rgmin_rlbfgs_t
      type(rgmin_rlbfgs_t) :: fn_result
    end function rgmin_rlbfgs_default

    function rgmin_minimize_rlbfgs_sized(eval, grad, user, x, ctrl, ctrl_size, params, manifold, &
      out) bind(C, name="rgmin_minimize_rlbfgs_sized") result(fn_result)
      import :: c_ptr, c_funptr, c_int, c_int32_t, c_size_t
      type(c_funptr), value :: eval
      type(c_funptr), value :: grad
      type(c_ptr), value :: user
      type(c_ptr), value :: x
      type(c_ptr), value :: ctrl
      integer(c_size_t), value :: ctrl_size
      type(c_ptr), value :: params
      integer(c_int32_t), value :: manifold
      type(c_ptr), value :: out
      integer(c_int32_t) :: fn_result
    end function rgmin_minimize_rlbfgs_sized

    function rgmin_eigen_params_default() &
      bind(C, name="rgmin_eigen_params_default") result(fn_result)
      import :: rgmin_eigen_params_t
      type(rgmin_eigen_params_t) :: fn_result
    end function rgmin_eigen_params_default

    function rgmin_lowest_eigenpair(hvp, user, x, seed, mode_out, params, out) &
      bind(C, name="rgmin_lowest_eigenpair") result(fn_result)
      import :: c_ptr, c_funptr, c_int, c_int32_t
      type(c_funptr), value :: hvp
      type(c_ptr), value :: user
      type(c_ptr), value :: x
      type(c_ptr), value :: seed
      type(c_ptr), value :: mode_out
      type(c_ptr), value :: params
      type(c_ptr), value :: out
      integer(c_int32_t) :: fn_result
    end function rgmin_lowest_eigenpair

    function rgmin_minimize_hvp_opts_sized(eval, grad, hvp, user, x, ctrl, ctrl_size, method, &
      error_on_unmet, backward_polish, out) &
      bind(C, name="rgmin_minimize_hvp_opts_sized") result(fn_result)
      import :: c_ptr, c_funptr, c_int, c_int32_t, c_size_t
      type(c_funptr), value :: eval
      type(c_funptr), value :: grad
      type(c_funptr), value :: hvp
      type(c_ptr), value :: user
      type(c_ptr), value :: x
      type(c_ptr), value :: ctrl
      integer(c_size_t), value :: ctrl_size
      integer(c_int32_t), value :: method
      integer(c_int), value :: error_on_unmet
      integer(c_int), value :: backward_polish
      type(c_ptr), value :: out
      integer(c_int32_t) :: fn_result
    end function rgmin_minimize_hvp_opts_sized

    function rgmin_minimize_hvp_precond_sized(evalgrad, hvp, precond, user, x, ctrl, ctrl_size, &
      error_on_unmet, backward_polish, out) &
      bind(C, name="rgmin_minimize_hvp_precond_sized") result(fn_result)
      import :: c_ptr, c_funptr, c_int, c_int32_t, c_size_t
      type(c_funptr), value :: evalgrad
      type(c_funptr), value :: hvp
      type(c_funptr), value :: precond
      type(c_ptr), value :: user
      type(c_ptr), value :: x
      type(c_ptr), value :: ctrl
      integer(c_size_t), value :: ctrl_size
      integer(c_int), value :: error_on_unmet
      integer(c_int), value :: backward_polish
      type(c_ptr), value :: out
      integer(c_int32_t) :: fn_result
    end function rgmin_minimize_hvp_precond_sized

    function rgmin_solver_step_hvp(solver, eval, grad, hvp, user, x, out) &
      bind(C, name="rgmin_solver_step_hvp") result(fn_result)
      import :: c_ptr, c_funptr, c_int, c_int32_t
      type(c_ptr), value :: solver
      type(c_funptr), value :: eval
      type(c_funptr), value :: grad
      type(c_funptr), value :: hvp
      type(c_ptr), value :: user
      type(c_ptr), value :: x
      type(c_ptr), value :: out
      integer(c_int32_t) :: fn_result
    end function rgmin_solver_step_hvp

    function rgmin_eigen_options_default() &
      bind(C, name="rgmin_eigen_options_default") result(fn_result)
      import :: rgmin_eigen_options_t
      type(rgmin_eigen_options_t) :: fn_result
    end function rgmin_eigen_options_default

    function rgmin_lowest_eigenpairs(hvp, user, x, seed, modes_out, values_out, params, options, &
      pairs_out, k) bind(C, name="rgmin_lowest_eigenpairs") result(fn_result)
      import :: c_ptr, c_funptr, c_int, c_int32_t, c_size_t
      type(c_funptr), value :: hvp
      type(c_ptr), value :: user
      type(c_ptr), value :: x
      type(c_ptr), value :: seed
      type(c_ptr), value :: modes_out
      type(c_ptr), value :: values_out
      type(c_ptr), value :: params
      type(c_ptr), value :: options
      type(c_ptr), value :: pairs_out
      integer(c_size_t), value :: k
      integer(c_int32_t) :: fn_result
    end function rgmin_lowest_eigenpairs

    function rgmin_lowest_eigenpairs_ex(hvp, user, precond, precond_user, x, seed, modes_out, &
      values_out, params, options, pairs_out, k) &
      bind(C, name="rgmin_lowest_eigenpairs_ex") result(fn_result)
      import :: c_ptr, c_funptr, c_int, c_int32_t, c_size_t
      type(c_funptr), value :: hvp
      type(c_ptr), value :: user
      type(c_funptr), value :: precond
      type(c_ptr), value :: precond_user
      type(c_ptr), value :: x
      type(c_ptr), value :: seed
      type(c_ptr), value :: modes_out
      type(c_ptr), value :: values_out
      type(c_ptr), value :: params
      type(c_ptr), value :: options
      type(c_ptr), value :: pairs_out
      integer(c_size_t), value :: k
      integer(c_int32_t) :: fn_result
    end function rgmin_lowest_eigenpairs_ex

    function rgmin_lowest_eigenpair_with_options(hvp, user, x, seed, mode_out, params, options, &
      out) bind(C, name="rgmin_lowest_eigenpair_with_options") result(fn_result)
      import :: c_ptr, c_funptr, c_int, c_int32_t
      type(c_funptr), value :: hvp
      type(c_ptr), value :: user
      type(c_ptr), value :: x
      type(c_ptr), value :: seed
      type(c_ptr), value :: mode_out
      type(c_ptr), value :: params
      type(c_ptr), value :: options
      type(c_ptr), value :: out
      integer(c_int32_t) :: fn_result
    end function rgmin_lowest_eigenpair_with_options

    function rgmin_rigid_workspace_new() bind(C, name="rgmin_rigid_workspace_new") result(fn_result)
      import :: c_ptr
      type(c_ptr) :: fn_result
    end function rgmin_rigid_workspace_new

    subroutine rgmin_rigid_workspace_free(ws) bind(C, name="rgmin_rigid_workspace_free")
      import :: c_ptr
      type(c_ptr), value :: ws
    end subroutine rgmin_rigid_workspace_free

    function rgmin_rigid_workspace_rank(ws) &
      bind(C, name="rgmin_rigid_workspace_rank") result(fn_result)
      import :: c_ptr, c_size_t
      type(c_ptr), value :: ws
      integer(c_size_t) :: fn_result
    end function rgmin_rigid_workspace_rank

    function rgmin_rigid_project(ws, v, n, pos, masses, n_mass, mode, mass_weighted_coords, &
      mass_metric, pbc_x, pbc_y, pbc_z, frozen, broken_tx, broken_ty, broken_tz, broken_rx, &
      broken_ry, broken_rz) bind(C, name="rgmin_rigid_project") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_size_t
      type(c_ptr), value :: ws
      type(c_ptr), value :: v
      integer(c_size_t), value :: n
      type(c_ptr), value :: pos
      type(c_ptr), value :: masses
      integer(c_size_t), value :: n_mass
      integer(c_int32_t), value :: mode
      integer(c_int32_t), value :: mass_weighted_coords
      integer(c_int32_t), value :: mass_metric
      integer(c_int32_t), value :: pbc_x
      integer(c_int32_t), value :: pbc_y
      integer(c_int32_t), value :: pbc_z
      type(c_ptr), value :: frozen
      integer(c_int32_t), value :: broken_tx
      integer(c_int32_t), value :: broken_ty
      integer(c_int32_t), value :: broken_tz
      integer(c_int32_t), value :: broken_rx
      integer(c_int32_t), value :: broken_ry
      integer(c_int32_t), value :: broken_rz
      integer(c_int32_t) :: fn_result
    end function rgmin_rigid_project

    function rgmin_rigid_project_hessian(ws, h, n, pos, masses, n_mass, mode, &
      mass_weighted_coords, mass_metric, pbc_x, pbc_y, pbc_z, frozen, broken_tx, broken_ty, &
      broken_tz, broken_rx, broken_ry, broken_rz) &
      bind(C, name="rgmin_rigid_project_hessian") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_size_t
      type(c_ptr), value :: ws
      type(c_ptr), value :: h
      integer(c_size_t), value :: n
      type(c_ptr), value :: pos
      type(c_ptr), value :: masses
      integer(c_size_t), value :: n_mass
      integer(c_int32_t), value :: mode
      integer(c_int32_t), value :: mass_weighted_coords
      integer(c_int32_t), value :: mass_metric
      integer(c_int32_t), value :: pbc_x
      integer(c_int32_t), value :: pbc_y
      integer(c_int32_t), value :: pbc_z
      type(c_ptr), value :: frozen
      integer(c_int32_t), value :: broken_tx
      integer(c_int32_t), value :: broken_ty
      integer(c_int32_t), value :: broken_tz
      integer(c_int32_t), value :: broken_rx
      integer(c_int32_t), value :: broken_ry
      integer(c_int32_t), value :: broken_rz
      integer(c_int32_t) :: fn_result
    end function rgmin_rigid_project_hessian

    function rgmin_rigid_align(mobile, reference, n, masses, n_mass, pbc_x, pbc_y, pbc_z, rmsd) &
      bind(C, name="rgmin_rigid_align") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_size_t
      type(c_ptr), value :: mobile
      type(c_ptr), value :: reference
      integer(c_size_t), value :: n
      type(c_ptr), value :: masses
      integer(c_size_t), value :: n_mass
      integer(c_int32_t), value :: pbc_x
      integer(c_int32_t), value :: pbc_y
      integer(c_int32_t), value :: pbc_z
      type(c_ptr), value :: rmsd
      integer(c_int32_t) :: fn_result
    end function rgmin_rigid_align

    function rgmin_manifold_stiefel_f(n, p, retraction) &
      bind(C, name="rgmin_manifold_stiefel") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_size_t
      integer(c_size_t), value :: n
      integer(c_size_t), value :: p
      integer(c_int32_t), value :: retraction
      type(c_ptr) :: fn_result
    end function rgmin_manifold_stiefel_f

    function rgmin_manifold_spd_f(p, metric) bind(C, name="rgmin_manifold_spd") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_size_t
      integer(c_size_t), value :: p
      integer(c_int32_t), value :: metric
      type(c_ptr) :: fn_result
    end function rgmin_manifold_spd_f

    function rgmin_manifold_rigid_quotient_f(n_atoms, periodic) &
      bind(C, name="rgmin_manifold_rigid_quotient") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_size_t
      integer(c_size_t), value :: n_atoms
      integer(c_int32_t), value :: periodic
      type(c_ptr) :: fn_result
    end function rgmin_manifold_rigid_quotient_f

    function rgmin_manifold_product(factors, count) &
      bind(C, name="rgmin_manifold_product") result(fn_result)
      import :: c_ptr, c_size_t
      type(c_ptr), value :: factors
      integer(c_size_t), value :: count
      type(c_ptr) :: fn_result
    end function rgmin_manifold_product

    subroutine rgmin_manifold_free(manifold) bind(C, name="rgmin_manifold_free")
      import :: c_ptr
      type(c_ptr), value :: manifold
    end subroutine rgmin_manifold_free

    function rgmin_manifold_len(manifold) bind(C, name="rgmin_manifold_len") result(fn_result)
      import :: c_ptr, c_size_t
      type(c_ptr), value :: manifold
      integer(c_size_t) :: fn_result
    end function rgmin_manifold_len

    function rgmin_manifold_project(manifold, x, v, out, len) &
      bind(C, name="rgmin_manifold_project") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_size_t
      type(c_ptr), value :: manifold
      type(c_ptr), value :: x
      type(c_ptr), value :: v
      type(c_ptr), value :: out
      integer(c_size_t), value :: len
      integer(c_int32_t) :: fn_result
    end function rgmin_manifold_project

    function rgmin_manifold_egrad_to_rgrad(manifold, x, egrad, out, len) &
      bind(C, name="rgmin_manifold_egrad_to_rgrad") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_size_t
      type(c_ptr), value :: manifold
      type(c_ptr), value :: x
      type(c_ptr), value :: egrad
      type(c_ptr), value :: out
      integer(c_size_t), value :: len
      integer(c_int32_t) :: fn_result
    end function rgmin_manifold_egrad_to_rgrad

    function rgmin_manifold_retract(manifold, x, v, out, len) &
      bind(C, name="rgmin_manifold_retract") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_size_t
      type(c_ptr), value :: manifold
      type(c_ptr), value :: x
      type(c_ptr), value :: v
      type(c_ptr), value :: out
      integer(c_size_t), value :: len
      integer(c_int32_t) :: fn_result
    end function rgmin_manifold_retract

    function rgmin_manifold_exp(manifold, x, v, out, len) &
      bind(C, name="rgmin_manifold_exp") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_size_t
      type(c_ptr), value :: manifold
      type(c_ptr), value :: x
      type(c_ptr), value :: v
      type(c_ptr), value :: out
      integer(c_size_t), value :: len
      integer(c_int32_t) :: fn_result
    end function rgmin_manifold_exp

    function rgmin_manifold_log(manifold, x, y, out, len) &
      bind(C, name="rgmin_manifold_log") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_size_t
      type(c_ptr), value :: manifold
      type(c_ptr), value :: x
      type(c_ptr), value :: y
      type(c_ptr), value :: out
      integer(c_size_t), value :: len
      integer(c_int32_t) :: fn_result
    end function rgmin_manifold_log

    function rgmin_manifold_transport(manifold, x_from, x_to, v, out, len) &
      bind(C, name="rgmin_manifold_transport") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_size_t
      type(c_ptr), value :: manifold
      type(c_ptr), value :: x_from
      type(c_ptr), value :: x_to
      type(c_ptr), value :: v
      type(c_ptr), value :: out
      integer(c_size_t), value :: len
      integer(c_int32_t) :: fn_result
    end function rgmin_manifold_transport

    function rgmin_manifold_inner(manifold, x, u, v, out, len) &
      bind(C, name="rgmin_manifold_inner") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_size_t
      type(c_ptr), value :: manifold
      type(c_ptr), value :: x
      type(c_ptr), value :: u
      type(c_ptr), value :: v
      type(c_ptr), value :: out
      integer(c_size_t), value :: len
      integer(c_int32_t) :: fn_result
    end function rgmin_manifold_inner

    function rgmin_manifold_gradient_step(manifold, x, egrad, t, rgrad_out, x_out, len) &
      bind(C, name="rgmin_manifold_gradient_step") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_size_t, c_double
      type(c_ptr), value :: manifold
      type(c_ptr), value :: x
      type(c_ptr), value :: egrad
      real(c_double), value :: t
      type(c_ptr), value :: rgrad_out
      type(c_ptr), value :: x_out
      integer(c_size_t), value :: len
      integer(c_int32_t) :: fn_result
    end function rgmin_manifold_gradient_step

    function rgmin_rtr_tcg_solve(manifold, hvp, user, x, grad, radius, theta, kappa, maxiter, &
      eta_out, len, out) bind(C, name="rgmin_rtr_tcg_solve") result(fn_result)
      import :: c_ptr, c_funptr, c_int, c_int32_t, c_size_t, c_double
      type(c_ptr), value :: manifold
      type(c_funptr), value :: hvp
      type(c_ptr), value :: user
      type(c_ptr), value :: x
      type(c_ptr), value :: grad
      real(c_double), value :: radius
      real(c_double), value :: theta
      real(c_double), value :: kappa
      integer(c_size_t), value :: maxiter
      type(c_ptr), value :: eta_out
      integer(c_size_t), value :: len
      type(c_ptr), value :: out
      integer(c_int32_t) :: fn_result
    end function rgmin_rtr_tcg_solve

    function rgmin_rtr_radius_update(radius, radius_max, actual_decrease, model_decrease, &
      eta_norm, accepted_out) bind(C, name="rgmin_rtr_radius_update") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_double
      type(c_ptr), value :: radius
      real(c_double), value :: radius_max
      real(c_double), value :: actual_decrease
      real(c_double), value :: model_decrease
      real(c_double), value :: eta_norm
      type(c_ptr), value :: accepted_out
      integer(c_int32_t) :: fn_result
    end function rgmin_rtr_radius_update

    function rgmin_lowest_eigenpair_on_manifold(manifold, hvp, user, x, seed, mode_out, params, &
      options, out) bind(C, name="rgmin_lowest_eigenpair_on_manifold") result(fn_result)
      import :: c_ptr, c_funptr, c_int, c_int32_t
      type(c_ptr), value :: manifold
      type(c_funptr), value :: hvp
      type(c_ptr), value :: user
      type(c_ptr), value :: x
      type(c_ptr), value :: seed
      type(c_ptr), value :: mode_out
      type(c_ptr), value :: params
      type(c_ptr), value :: options
      type(c_ptr), value :: out
      integer(c_int32_t) :: fn_result
    end function rgmin_lowest_eigenpair_on_manifold

    function rgmin_lowest_eigenpairs_projected(manifold, hvp, user, precond, precond_user, x, &
      seed, modes_out, values_out, params, options, pairs_out, k) &
      bind(C, name="rgmin_lowest_eigenpairs_projected") result(fn_result)
      import :: c_ptr, c_funptr, c_int, c_int32_t, c_size_t
      type(c_ptr), value :: manifold
      type(c_funptr), value :: hvp
      type(c_ptr), value :: user
      type(c_funptr), value :: precond
      type(c_ptr), value :: precond_user
      type(c_ptr), value :: x
      type(c_ptr), value :: seed
      type(c_ptr), value :: modes_out
      type(c_ptr), value :: values_out
      type(c_ptr), value :: params
      type(c_ptr), value :: options
      type(c_ptr), value :: pairs_out
      integer(c_size_t), value :: k
      integer(c_int32_t) :: fn_result
    end function rgmin_lowest_eigenpairs_projected

    function rgmin_bfgs_hessian_update(n, hessian, step, gradient_change) &
      bind(C, name="rgmin_bfgs_hessian_update") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_int64_t
      integer(c_int64_t), value :: n
      type(c_ptr), value :: hessian
      type(c_ptr), value :: step
      type(c_ptr), value :: gradient_change
      integer(c_int32_t) :: fn_result
    end function rgmin_bfgs_hessian_update

    function rgmin_sr1_hessian_update(n, hessian, step, gradient_change) &
      bind(C, name="rgmin_sr1_hessian_update") result(fn_result)
      import :: c_ptr, c_int, c_int32_t, c_int64_t
      integer(c_int64_t), value :: n
      type(c_ptr), value :: hessian
      type(c_ptr), value :: step
      type(c_ptr), value :: gradient_change
      integer(c_int32_t) :: fn_result
    end function rgmin_sr1_hessian_update

    function eindir_core_version() bind(C, name="eindir_core_version") result(fn_result)
      import :: c_ptr
      type(c_ptr) :: fn_result
    end function eindir_core_version

    function eindir_core_abi_family() bind(C, name="eindir_core_abi_family") result(fn_result)
      import :: c_ptr
      type(c_ptr) :: fn_result
    end function eindir_core_abi_family

    function eindir_core_abi_stamp() bind(C, name="eindir_core_abi_stamp") result(fn_result)
      import :: eindir_abi_stamp_t
      type(eindir_abi_stamp_t) :: fn_result
    end function eindir_core_abi_stamp

    function eindir_core_abi_compatible(stamp) &
      bind(C, name="eindir_core_abi_compatible") result(fn_result)
      import :: c_ptr, c_int, c_int32_t
      type(c_ptr), value :: stamp
      integer(c_int32_t) :: fn_result
    end function eindir_core_abi_compatible

    function eindir_last_error() bind(C, name="eindir_last_error") result(fn_result)
      import :: c_ptr
      type(c_ptr) :: fn_result
    end function eindir_last_error

    function eindir_objective_new(dim, bounds_low, bounds_high, eval_fn, grad_fn, user_data, &
      free_fn) bind(C, name="eindir_objective_new") result(fn_result)
      import :: c_ptr, c_funptr, c_size_t
      integer(c_size_t), value :: dim
      type(c_ptr), value :: bounds_low
      type(c_ptr), value :: bounds_high
      type(c_funptr), value :: eval_fn
      type(c_funptr), value :: grad_fn
      type(c_ptr), value :: user_data
      type(c_funptr), value :: free_fn
      type(c_ptr) :: fn_result
    end function eindir_objective_new

    subroutine eindir_objective_free(obj) bind(C, name="eindir_objective_free")
      import :: c_ptr
      type(c_ptr), value :: obj
    end subroutine eindir_objective_free

    function eindir_objective_dim(obj) bind(C, name="eindir_objective_dim") result(fn_result)
      import :: c_ptr, c_size_t
      type(c_ptr), value :: obj
      integer(c_size_t) :: fn_result
    end function eindir_objective_dim

    function eindir_objective_eval(obj, x, value_out) &
      bind(C, name="eindir_objective_eval") result(fn_result)
      import :: c_ptr, c_int, c_int32_t
      type(c_ptr), value :: obj
      type(c_ptr), value :: x
      type(c_ptr), value :: value_out
      integer(c_int32_t) :: fn_result
    end function eindir_objective_eval

    function eindir_objective_grad(obj, x, grad_out) &
      bind(C, name="eindir_objective_grad") result(fn_result)
      import :: c_ptr, c_int, c_int32_t
      type(c_ptr), value :: obj
      type(c_ptr), value :: x
      type(c_ptr), value :: grad_out
      integer(c_int32_t) :: fn_result
    end function eindir_objective_grad

    function eindir_objective_has_grad(obj) &
      bind(C, name="eindir_objective_has_grad") result(fn_result)
      import :: c_ptr, c_int, c_int32_t
      type(c_ptr), value :: obj
      integer(c_int32_t) :: fn_result
    end function eindir_objective_has_grad

    function eindir_objective_bounds_low(obj, out) &
      bind(C, name="eindir_objective_bounds_low") result(fn_result)
      import :: c_ptr, c_int, c_int32_t
      type(c_ptr), value :: obj
      type(c_ptr), value :: out
      integer(c_int32_t) :: fn_result
    end function eindir_objective_bounds_low

    function eindir_objective_bounds_high(obj, out) &
      bind(C, name="eindir_objective_bounds_high") result(fn_result)
      import :: c_ptr, c_int, c_int32_t
      type(c_ptr), value :: obj
      type(c_ptr), value :: out
      integer(c_int32_t) :: fn_result
    end function eindir_objective_bounds_high

  end interface

contains

  recursive function rgmin_control_default() result(fn_result)
    type(rgmin_control_t), target :: drafted
    type(rgmin_control_t) :: fn_result
    integer(c_int32_t) :: status
    drafted%maxiter = 0_c_size_t
    drafted%gtol = 0.0_c_double
    drafted%istep = 0.0_c_double
    drafted%memory = 0_c_size_t
    drafted%maxmove = 0.0_c_double
    drafted%noise_eps = 0.0_c_double
    drafted%noise_c = 0.0_c_double
    drafted%require_convergence = 0_c_int32_t
    drafted%noise_eps_f = 0.0_c_double
    drafted%observer = c_null_funptr
    drafted%observer_user = c_null_ptr
    status = rgmin_control_init(c_loc(drafted), c_sizeof(drafted))
    fn_result = drafted
    if (status /= RGMIN_SUCCESS) fn_result = drafted
  end function rgmin_control_default

  recursive function rgmin_minimize(eval, grad, user, x, ctrl, method, out) result(fn_result)
    type(c_funptr), value :: eval
    type(c_funptr), value :: grad
    type(c_ptr), value :: user
    type(c_ptr), value :: x
    type(c_ptr), value :: ctrl
    integer(c_int32_t), value :: method
    type(c_ptr), value :: out
    integer(c_int32_t) :: fn_result
    type(rgmin_control_t) :: ctrl_bytes
    fn_result = rgmin_minimize_opts_sized(eval, grad, user, x, ctrl, c_sizeof(ctrl_bytes), method, &
      0_c_int, 0_c_int, out)
  end function rgmin_minimize

  recursive function rgmin_minimize_opts(eval, grad, user, x, ctrl, method, error_on_unmet, &
    backward_polish, out) result(fn_result)
    type(c_funptr), value :: eval
    type(c_funptr), value :: grad
    type(c_ptr), value :: user
    type(c_ptr), value :: x
    type(c_ptr), value :: ctrl
    integer(c_int32_t), value :: method
    integer(c_int), value :: error_on_unmet
    integer(c_int), value :: backward_polish
    type(c_ptr), value :: out
    integer(c_int32_t) :: fn_result
    type(rgmin_control_t) :: ctrl_bytes
    fn_result = rgmin_minimize_opts_sized(eval, grad, user, x, ctrl, c_sizeof(ctrl_bytes), method, &
      error_on_unmet, backward_polish, out)
  end function rgmin_minimize_opts

  recursive function rgmin_minimize_hess(eval, grad, hess, user, x, ctrl, method, out) result(fn_result)
    type(c_funptr), value :: eval
    type(c_funptr), value :: grad
    type(c_funptr), value :: hess
    type(c_ptr), value :: user
    type(c_ptr), value :: x
    type(c_ptr), value :: ctrl
    integer(c_int32_t), value :: method
    type(c_ptr), value :: out
    integer(c_int32_t) :: fn_result
    type(rgmin_control_t) :: ctrl_bytes
    fn_result = rgmin_minimize_hess_opts_sized(eval, grad, hess, user, x, ctrl, &
      c_sizeof(ctrl_bytes), method, 0_c_int, 0_c_int, out)
  end function rgmin_minimize_hess

  recursive function rgmin_minimize_hess_opts(eval, grad, hess, user, x, ctrl, method, error_on_unmet, &
    backward_polish, out) result(fn_result)
    type(c_funptr), value :: eval
    type(c_funptr), value :: grad
    type(c_funptr), value :: hess
    type(c_ptr), value :: user
    type(c_ptr), value :: x
    type(c_ptr), value :: ctrl
    integer(c_int32_t), value :: method
    integer(c_int), value :: error_on_unmet
    integer(c_int), value :: backward_polish
    type(c_ptr), value :: out
    integer(c_int32_t) :: fn_result
    type(rgmin_control_t) :: ctrl_bytes
    fn_result = rgmin_minimize_hess_opts_sized(eval, grad, hess, user, x, ctrl, &
      c_sizeof(ctrl_bytes), method, error_on_unmet, backward_polish, out)
  end function rgmin_minimize_hess_opts

  recursive function rgmin_minimize_eindir(objective, stamp, x, ctrl, method, out) result(fn_result)
    type(c_ptr), value :: objective
    type(c_ptr), value :: stamp
    type(c_ptr), value :: x
    type(c_ptr), value :: ctrl
    integer(c_int32_t), value :: method
    type(c_ptr), value :: out
    integer(c_int32_t) :: fn_result
    type(rgmin_control_t) :: ctrl_bytes
    fn_result = rgmin_minimize_eindir_sized(objective, stamp, x, ctrl, c_sizeof(ctrl_bytes), &
      method, out)
  end function rgmin_minimize_eindir

  recursive function rgmin_minimize_eindir_opts(objective, stamp, x, ctrl, method, error_on_unmet, &
    backward_polish, out) result(fn_result)
    type(c_ptr), value :: objective
    type(c_ptr), value :: stamp
    type(c_ptr), value :: x
    type(c_ptr), value :: ctrl
    integer(c_int32_t), value :: method
    integer(c_int), value :: error_on_unmet
    integer(c_int), value :: backward_polish
    type(c_ptr), value :: out
    integer(c_int32_t) :: fn_result
    type(rgmin_control_t) :: ctrl_bytes
    fn_result = rgmin_minimize_eindir_opts_sized(objective, stamp, x, ctrl, c_sizeof(ctrl_bytes), &
      method, error_on_unmet, backward_polish, out)
  end function rgmin_minimize_eindir_opts

  recursive function rgmin_solver_create(method, ctrl, dim) result(fn_result)
    integer(c_int32_t), value :: method
    type(c_ptr), value :: ctrl
    integer(c_size_t), value :: dim
    type(c_ptr) :: fn_result
    type(rgmin_control_t) :: ctrl_bytes
    fn_result = rgmin_solver_create_sized(method, ctrl, c_sizeof(ctrl_bytes), dim)
  end function rgmin_solver_create

  recursive function rgmin_minimize_scg(eval, grad, curv, user, x, ctrl, params, out) result(fn_result)
    type(c_funptr), value :: eval
    type(c_funptr), value :: grad
    type(c_funptr), value :: curv
    type(c_ptr), value :: user
    type(c_ptr), value :: x
    type(c_ptr), value :: ctrl
    type(c_ptr), value :: params
    type(c_ptr), value :: out
    integer(c_int32_t) :: fn_result
    type(rgmin_control_t) :: ctrl_bytes
    fn_result = rgmin_minimize_scg_with_options_sized(eval, grad, curv, user, x, ctrl, &
      c_sizeof(ctrl_bytes), params, c_null_ptr, out)
  end function rgmin_minimize_scg

  recursive function rgmin_minimize_scg_with_options(eval, grad, curv, user, x, ctrl, params, options, &
    out) result(fn_result)
    type(c_funptr), value :: eval
    type(c_funptr), value :: grad
    type(c_funptr), value :: curv
    type(c_ptr), value :: user
    type(c_ptr), value :: x
    type(c_ptr), value :: ctrl
    type(c_ptr), value :: params
    type(c_ptr), value :: options
    type(c_ptr), value :: out
    integer(c_int32_t) :: fn_result
    type(rgmin_control_t) :: ctrl_bytes
    fn_result = rgmin_minimize_scg_with_options_sized(eval, grad, curv, user, x, ctrl, &
      c_sizeof(ctrl_bytes), params, options, out)
  end function rgmin_minimize_scg_with_options

  recursive function rgmin_minimize_rlbfgs(eval, grad, user, x, ctrl, params, manifold, out) result(fn_result)
    type(c_funptr), value :: eval
    type(c_funptr), value :: grad
    type(c_ptr), value :: user
    type(c_ptr), value :: x
    type(c_ptr), value :: ctrl
    type(c_ptr), value :: params
    integer(c_int32_t), value :: manifold
    type(c_ptr), value :: out
    integer(c_int32_t) :: fn_result
    type(rgmin_control_t) :: ctrl_bytes
    fn_result = rgmin_minimize_rlbfgs_sized(eval, grad, user, x, ctrl, c_sizeof(ctrl_bytes), &
      params, manifold, out)
  end function rgmin_minimize_rlbfgs

  recursive function rgmin_minimize_hvp(eval, grad, hvp, user, x, ctrl, method, out) result(fn_result)
    type(c_funptr), value :: eval
    type(c_funptr), value :: grad
    type(c_funptr), value :: hvp
    type(c_ptr), value :: user
    type(c_ptr), value :: x
    type(c_ptr), value :: ctrl
    integer(c_int32_t), value :: method
    type(c_ptr), value :: out
    integer(c_int32_t) :: fn_result
    type(rgmin_control_t) :: ctrl_bytes
    fn_result = rgmin_minimize_hvp_opts_sized(eval, grad, hvp, user, x, ctrl, c_sizeof(ctrl_bytes), &
      method, 0_c_int, 0_c_int, out)
  end function rgmin_minimize_hvp

  recursive function rgmin_minimize_hvp_opts(eval, grad, hvp, user, x, ctrl, method, error_on_unmet, &
    backward_polish, out) result(fn_result)
    type(c_funptr), value :: eval
    type(c_funptr), value :: grad
    type(c_funptr), value :: hvp
    type(c_ptr), value :: user
    type(c_ptr), value :: x
    type(c_ptr), value :: ctrl
    integer(c_int32_t), value :: method
    integer(c_int), value :: error_on_unmet
    integer(c_int), value :: backward_polish
    type(c_ptr), value :: out
    integer(c_int32_t) :: fn_result
    type(rgmin_control_t) :: ctrl_bytes
    fn_result = rgmin_minimize_hvp_opts_sized(eval, grad, hvp, user, x, ctrl, c_sizeof(ctrl_bytes), &
      method, error_on_unmet, backward_polish, out)
  end function rgmin_minimize_hvp_opts

  recursive function rgmin_minimize_hvp_precond(evalgrad, hvp, precond, user, x, ctrl, error_on_unmet, &
    backward_polish, out) result(fn_result)
    type(c_funptr), value :: evalgrad
    type(c_funptr), value :: hvp
    type(c_funptr), value :: precond
    type(c_ptr), value :: user
    type(c_ptr), value :: x
    type(c_ptr), value :: ctrl
    integer(c_int), value :: error_on_unmet
    integer(c_int), value :: backward_polish
    type(c_ptr), value :: out
    integer(c_int32_t) :: fn_result
    type(rgmin_control_t) :: ctrl_bytes
    fn_result = rgmin_minimize_hvp_precond_sized(evalgrad, hvp, precond, user, x, ctrl, &
      c_sizeof(ctrl_bytes), error_on_unmet, backward_polish, out)
  end function rgmin_minimize_hvp_precond

end module rgmin_ffi
