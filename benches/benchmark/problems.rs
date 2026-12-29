//! benchmark problems, each with a fixed seed and an answer that is checked

use quadprog::{Solution, solve_qp};
use std::hint::black_box;

/// a group of problems that differ only in size
pub struct Family {
    /// the part of the case name before the slash
    name: &'static str,
    /// the numbers of variables to solve for
    sizes: &'static [usize],
    /// the function that builds the problem with a given number of variables
    build: fn(usize) -> Problem,
}

/// every family, in the order they are run
const FAMILIES: [Family; 11] = [
    Family {
        name: "unconstrained",
        sizes: &ALL_SIZES,
        build: |size| planted(size, &Shape::default()),
    },
    Family {
        name: "factorized",
        sizes: &ALL_SIZES,
        build: |size| {
            planted(
                size,
                &Shape {
                    factorized: true,
                    ..Shape::default()
                },
            )
        },
    },
    Family {
        name: "few-active",
        sizes: &[4, 8, 16, 32, 64, 128, 256],
        build: |size| {
            planted(
                size,
                &Shape {
                    inequalities: 10 * size,
                    active: size.div_ceil(16),
                    ..Shape::default()
                },
            )
        },
    },
    Family {
        name: "many-active",
        sizes: &[4, 7, 8, 9, 16, 17, 32, 64, 100, 128, 200],
        build: |size| {
            planted(
                size,
                &Shape {
                    inequalities: 2 * size,
                    active: 3 * size / 4,
                    ..Shape::default()
                },
            )
        },
    },
    Family {
        name: "drops",
        sizes: &[4, 8, 16, 32, 64, 128, 200],
        build: rotated_drops,
    },
    Family {
        name: "equalities",
        sizes: &[4, 8, 15, 32, 64, 127, 200],
        build: |size| {
            planted(
                size,
                &Shape {
                    equalities: 3 * size / 4,
                    inequalities: size,
                    active: size / 8,
                    ..Shape::default()
                },
            )
        },
    },
    Family {
        name: "bounds",
        sizes: &[1, 2, 3, 5, 8, 16, 33, 64, 128, 256],
        build: |size| {
            planted(
                size,
                &Shape {
                    bounds: true,
                    inequalities: 2 * size,
                    active: size.div_ceil(2),
                    ..Shape::default()
                },
            )
        },
    },
    Family {
        name: "few-constraints",
        sizes: &[16, 31, 64, 128, 256, 500],
        build: |size| {
            planted(
                size,
                &Shape {
                    inequalities: size.div_ceil(16),
                    active: size.div_ceil(32),
                    ..Shape::default()
                },
            )
        },
    },
    Family {
        name: "many-constraints",
        sizes: &[1, 2, 3, 5, 9, 16, 32],
        build: |size| {
            planted(
                size,
                &Shape {
                    inequalities: 100 * size,
                    active: size.div_ceil(2),
                    ..Shape::default()
                },
            )
        },
    },
    Family {
        name: "barbiggs",
        sizes: &[15],
        build: |_| barbiggs(),
    },
    Family {
        name: "medium",
        sizes: &[200],
        build: medium,
    },
];

/// sizes on both sides of the powers of two where vectorized loops change shape
const ALL_SIZES: [usize; 21] = [
    1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 100, 127, 128, 200, 256, 500,
];

/// a named problem that has yet to be built
pub struct Case {
    /// the family and size, such as `bounds/16`
    pub name: String,
    /// the number of variables
    size: usize,
    /// the function that builds the problem with a given number of variables
    build: fn(usize) -> Problem,
}

impl Case {
    /// build the problem, checking that the solver gets it right
    pub fn build(&self) -> Problem {
        (self.build)(self.size)
    }
}

/// get every case whose name contains one of `filters`, or every case if there are none
pub fn matching_cases(filters: &[String]) -> Vec<Case> {
    FAMILIES
        .iter()
        .flat_map(|family| {
            family.sizes.iter().map(|&size| Case {
                name: format!("{}/{size}", family.name),
                size,
                build: family.build,
            })
        })
        .filter(|case| {
            filters.is_empty() || filters.iter().any(|filter| case.name.contains(filter))
        })
        .collect()
}

/// what a solve has to reproduce exactly
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Outcome {
    /// the number of constraints added to the active set
    pub added: usize,
    /// the number of constraints active at the optimum
    pub active: usize,
    /// the bits of the objective value
    objective: u64,
}

impl From<&Solution> for Outcome {
    fn from(solution: &Solution) -> Self {
        Self {
            added: solution.iter,
            active: solution.iact.len(),
            objective: solution.obj.to_bits(),
        }
    }
}

/// the input to a solve
struct Input {
    qmat: Vec<f64>,
    cvec: Vec<f64>,
    amat: Vec<f64>,
    bvec: Vec<f64>,
    equalities: usize,
    factorized: bool,
}

/// a problem along with its verified outcome
pub struct Problem {
    input: Input,
    /// what every solve has to give
    pub outcome: Outcome,
}

impl Problem {
    /// solve once and check the answer, given `Q` as `hessian` since the input may have its factor
    fn verified(input: Input, hessian: &[f64], active: usize) -> Self {
        let solution = input
            .solve(&mut input.qmat.clone())
            .expect("the problem has a solution");
        let size = input.cvec.len();

        let mut residual = input.cvec.clone();
        let mut scale = 1.0_f64;
        let rows = hessian
            .chunks_exact(size)
            .chain(input.amat.chunks_exact(size));
        for (row, multiplier) in rows.zip(solution.sol.iter().chain(&solution.lagr)) {
            for (total, value) in residual.iter_mut().zip(row) {
                *total += multiplier * value;
                scale = scale.max((multiplier * value).abs());
            }
        }
        let tolerance = 1e-9 * scale;
        assert!(
            residual.iter().all(|value| value.abs() <= tolerance),
            "the gradient of the lagrangian is not zero"
        );
        for (index, (row, bound)) in input.amat.chunks_exact(size).zip(&input.bvec).enumerate() {
            let slack = bound - dot(row, &solution.sol);
            let tight = index < input.equalities || solution.iact.contains(&index);
            assert!(
                slack >= -1e-9 * (1.0 + bound.abs())
                    && (!tight || slack <= 1e-9 * (1.0 + bound.abs())),
                "constraint {index} has slack {slack}"
            );
            assert!(index < input.equalities || solution.lagr[index] >= 0.0);
        }
        assert_eq!(
            solution.iact.len(),
            active,
            "wrong number of active constraints"
        );

        Self {
            input,
            outcome: Outcome::from(&solution),
        }
    }

    /// count the values in `Q`
    pub fn matrix_len(&self) -> usize {
        self.input.qmat.len()
    }

    /// overwrite each matrix in `matrices` with a fresh `Q`, since solving destroys it
    pub fn refill(&self, matrices: &mut [f64]) {
        for matrix in matrices.chunks_exact_mut(self.matrix_len()) {
            matrix.copy_from_slice(&self.input.qmat);
        }
    }

    /// solve once for each matrix in `matrices`, and count how many gave the expected outcome
    pub fn solve_each(&self, matrices: &mut [f64]) -> usize {
        matrices
            .chunks_exact_mut(self.matrix_len())
            .filter_map(|matrix| self.input.solve(matrix).ok())
            .filter(|solution| Outcome::from(solution) == self.outcome)
            .count()
    }

    /// hash the input, to tell whether two executables mean the same problem by a name
    pub fn fingerprint(&self) -> u64 {
        let input = &self.input;
        [&input.qmat, &input.cvec, &input.amat, &input.bvec]
            .into_iter()
            .flatten()
            .map(|value| value.to_bits())
            .chain([input.equalities as u64, u64::from(input.factorized)])
            .fold(0xcbf2_9ce4_8422_2325, |hash, bits| {
                (hash ^ bits).wrapping_mul(0x0100_0000_01b3).rotate_left(29)
            })
    }
}

impl Input {
    /// run the solver, hiding the input from the optimizer
    fn solve(&self, matrix: &mut [f64]) -> Result<Solution, quadprog::Error> {
        black_box(solve_qp(
            black_box(matrix),
            black_box(&self.cvec),
            black_box(&self.amat),
            black_box(&self.bvec),
            black_box(self.equalities),
            black_box(self.factorized),
            None,
        ))
    }
}

/// a splitmix64 random number generator
struct Random(u64);

impl Random {
    /// draw a value between `low` and `high`
    fn uniform(&mut self, low: f64, high: f64) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut bits = self.0;
        bits = (bits ^ (bits >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        bits = (bits ^ (bits >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        bits ^= bits >> 31;
        low + (high - low) * ((bits >> 11) as f64 / (1_u64 << 53) as f64)
    }

    /// draw `count` values between `low` and `high`
    fn uniforms(&mut self, count: usize, low: f64, high: f64) -> Vec<f64> {
        (0..count).map(|_| self.uniform(low, high)).collect()
    }
}

/// dot product of two vectors
fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter()
        .zip(right)
        .map(|(first, second)| first * second)
        .sum()
}

/// the constraints of a problem made by [`planted`]
#[derive(Default)]
struct Shape {
    /// whether to pass the solver the inverse cholesky factor instead of `Q`
    factorized: bool,
    /// whether each constraint only limits one variable, all from below and then all from above
    bounds: bool,
    /// the number of equality constraints
    equalities: usize,
    /// the number of inequality constraints
    inequalities: usize,
    /// the number of inequality constraints active at the optimum
    active: usize,
}

/// pick the optimum and its multipliers at random, then derive the problem they solve
fn planted(size: usize, shape: &Shape) -> Problem {
    let mut random = Random(size as u64);
    let factor = lower_triangular(size, &mut random);
    let mut hessian = vec![0.0; size * size];
    for row in 0..size {
        for col in 0..=row {
            let value = dot(
                &factor[row * size..=row * size + col],
                &factor[col * size..=col * size + col],
            );
            hessian[row * size + col] = value;
            hessian[col * size + row] = value;
        }
    }

    let count = shape.equalities + shape.inequalities;
    let amat = if shape.bounds {
        let mut amat = vec![0.0; count * size];
        for index in 0..count {
            amat[index * size + index % size] = if index < size { -1.0 } else { 1.0 };
        }
        amat
    } else {
        random.uniforms(count * size, -1.0, 1.0)
    };

    let optimum = random.uniforms(size, -1.0, 1.0);
    let mut cvec: Vec<f64> = hessian
        .chunks_exact(size)
        .map(|row| -dot(row, &optimum))
        .collect();
    let mut bvec: Vec<f64> = amat
        .chunks_exact(size)
        .map(|row| dot(row, &optimum))
        .collect();
    // spreads the active constraints over all of them
    let stride = shape.inequalities.checked_div(shape.active).unwrap_or(1);
    let is_active = |inequality: usize| {
        if shape.bounds {
            // every other variable, at its lower and upper bound in turn
            let variable = inequality % size;
            variable % 2 == 0 && inequality / size == variable / 2 % 2
        } else {
            inequality % stride == 0 && inequality / stride < shape.active
        }
    };
    for (index, (row, bound)) in amat.chunks_exact(size).zip(&mut bvec).enumerate() {
        let multiplier = if index < shape.equalities {
            random.uniform(-1.0, 1.0)
        } else if is_active(index - shape.equalities) {
            random.uniform(0.5, 1.5)
        } else {
            *bound += random.uniform(0.5, 1.5) * dot(row, row).sqrt();
            continue;
        };
        for (total, value) in cvec.iter_mut().zip(row) {
            *total -= multiplier * value;
        }
    }

    let input = Input {
        qmat: if shape.factorized {
            lower_triangular_inverse(&factor, size)
        } else {
            hessian.clone()
        },
        cvec,
        amat,
        bvec,
        equalities: shape.equalities,
        factorized: shape.factorized,
    };
    Problem::verified(input, &hessian, shape.equalities + shape.active)
}

/// make a well-conditioned lower triangular matrix with a positive diagonal
fn lower_triangular(size: usize, random: &mut Random) -> Vec<f64> {
    let spread = 1.0 / (size as f64).sqrt();
    let mut factor = vec![0.0; size * size];
    for row in 0..size {
        for value in &mut factor[row * size..row * size + row] {
            *value = random.uniform(-spread, spread);
        }
        factor[row * size + row] = random.uniform(1.0, 2.0);
    }
    factor
}

/// invert a lower triangular matrix
fn lower_triangular_inverse(factor: &[f64], size: usize) -> Vec<f64> {
    let mut inverse = vec![0.0; size * size];
    for row in 0..size {
        let (above, below) = inverse.split_at_mut(row * size);
        let current = &mut below[..size];
        current[row] = 1.0;
        for (earlier, scale) in above.chunks_exact(size).zip(&factor[row * size..]) {
            for (total, value) in current.iter_mut().zip(earlier) {
                *total -= scale * value;
            }
        }
        for value in &mut *current {
            *value /= factor[row * size + row];
        }
    }
    inverse
}

/// bound every variable, with one last constraint that makes the solver drop half the bounds
fn drops(size: usize, bound: impl Fn(usize) -> f64) -> Input {
    let mut qmat = vec![0.0; size * size];
    let mut amat = vec![0.0; size * size + size];
    for index in 0..size {
        qmat[index * size + index] = 1.0;
        amat[index * size + index] = -1.0;
        // the tiny differences settle which bound to drop next
        let sign = if index % 2 == 0 { -1.0 } else { 1.0 };
        amat[size * size + index] = sign + index as f64 * 1e-6;
    }
    let mut bvec: Vec<f64> = (0..size).map(bound).collect();
    bvec.push(-1.01);
    Input {
        qmat,
        cvec: vec![0.0; size],
        amat,
        bvec,
        equalities: 0,
        factorized: false,
    }
}

/// check that half the constraints added were dropped again
fn verified_drops(input: Input) -> Problem {
    let size = input.cvec.len();
    let hessian = input.qmat.clone();
    let problem = Problem::verified(input, &hessian, size / 2 + 1);
    assert_eq!(problem.outcome.added - problem.outcome.active, size / 2);
    problem
}

/// make the [`drops`] problem reflected so that none of its constraints has a zero
fn rotated_drops(size: usize) -> Problem {
    // distinct bounds, so that rounding doesn't decide the order they are added in
    let mut input = drops(size, |index| {
        -1.0 - 0.01 * (size - index) as f64 / (size * size) as f64
    });
    let normal = Random(size as u64).uniforms(size, 0.5, 1.5);
    let norm = dot(&normal, &normal);
    for row in input.amat.chunks_exact_mut(size) {
        let scale = 2.0 * dot(row, &normal) / norm;
        for (value, component) in row.iter_mut().zip(&normal) {
            *value -= scale * component;
        }
    }
    verified_drops(input)
}

/// make the [`drops`] problem as is, where most values are zero
fn medium(size: usize) -> Problem {
    verified_drops(drops(size, |_| -1.0))
}

/// make the sparse problem with many drops that the tests also solve
fn barbiggs() -> Problem {
    let qmat = [
        0.00005, 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., //
        0., 0.00005, 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., //
        0., 0., 0.000_075, 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., //
        0., 0., 0., 0.00005, 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., //
        0., 0., 0., 0., 0.00005, 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., //
        0., 0., 0., 0., 0., 0.000_075, 0., 0., 0., 0., 0., 0., 0., 0., 0., //
        0., 0., 0., 0., 0., 0., 0.00005, 0., 0., 0., 0., 0., 0., 0., 0., //
        0., 0., 0., 0., 0., 0., 0., 0.00005, 0., 0., 0., 0., 0., 0., 0., //
        0., 0., 0., 0., 0., 0., 0., 0., 0.000_075, 0., 0., 0., 0., 0., 0., //
        0., 0., 0., 0., 0., 0., 0., 0., 0., 0.00005, 0., 0., 0., 0., 0., //
        0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.00005, 0., 0., 0., 0., //
        0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.000_075, 0., 0., 0., //
        0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.00005, 0., 0., //
        0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.00005, 0., //
        0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.000_075, //
    ];
    let cvec = [
        2.3, 1.7, 2.2, 2.3, 1.7, 2.2, 2.3, 1.7, 2.2, 2.3, 1.7, 2.2, 2.3, 1.7, 2.2,
    ];
    let amat = [
        1., 0., 0., -1., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., //
        0., 1., 0., 0., -1., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., //
        0., 0., 1., 0., 0., -1., 0., 0., 0., 0., 0., 0., 0., 0., 0., //
        -1., 0., 0., 1., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., //
        0., -1., 0., 0., 1., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., //
        0., 0., -1., 0., 0., 1., 0., 0., 0., 0., 0., 0., 0., 0., 0., //
        0., 0., 0., 1., 0., 0., -1., 0., 0., 0., 0., 0., 0., 0., 0., //
        0., 0., 0., 0., 1., 0., 0., -1., 0., 0., 0., 0., 0., 0., 0., //
        0., 0., 0., 0., 0., 1., 0., 0., -1., 0., 0., 0., 0., 0., 0., //
        0., 0., 0., -1., 0., 0., 1., 0., 0., 0., 0., 0., 0., 0., 0., //
        0., 0., 0., 0., -1., 0., 0., 1., 0., 0., 0., 0., 0., 0., 0., //
        0., 0., 0., 0., 0., -1., 0., 0., 1., 0., 0., 0., 0., 0., 0., //
        0., 0., 0., 0., 0., 0., 1., 0., 0., -1., 0., 0., 0., 0., 0., //
        0., 0., 0., 0., 0., 0., 0., 1., 0., 0., -1., 0., 0., 0., 0., //
        0., 0., 0., 0., 0., 0., 0., 0., 1., 0., 0., -1., 0., 0., 0., //
        0., 0., 0., 0., 0., 0., -1., 0., 0., 1., 0., 0., 0., 0., 0., //
        0., 0., 0., 0., 0., 0., 0., -1., 0., 0., 1., 0., 0., 0., 0., //
        0., 0., 0., 0., 0., 0., 0., 0., -1., 0., 0., 1., 0., 0., 0., //
        0., 0., 0., 0., 0., 0., 0., 0., 0., 1., 0., 0., -1., 0., 0., //
        0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 1., 0., 0., -1., 0., //
        0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 1., 0., 0., -1., //
        0., 0., 0., 0., 0., 0., 0., 0., 0., -1., 0., 0., 1., 0., 0., //
        0., 0., 0., 0., 0., 0., 0., 0., 0., 0., -1., 0., 0., 1., 0., //
        0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., -1., 0., 0., 1., //
        -1., -1., -1., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., //
        0., 0., 0., -1., -1., -1., 0., 0., 0., 0., 0., 0., 0., 0., 0., //
        0., 0., 0., 0., 0., 0., -1., -1., -1., 0., 0., 0., 0., 0., 0., //
        0., 0., 0., 0., 0., 0., 0., 0., 0., -1., -1., -1., 0., 0., 0., //
        0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., -1., -1., -1., //
        -1., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., //
        0., -1., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., //
        0., 0., -1., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., //
        0., 0., 0., -1., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., //
        0., 0., 0., 0., -1., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., //
        0., 0., 0., 0., 0., -1., 0., 0., 0., 0., 0., 0., 0., 0., 0., //
        0., 0., 0., 0., 0., 0., -1., 0., 0., 0., 0., 0., 0., 0., 0., //
        0., 0., 0., 0., 0., 0., 0., -1., 0., 0., 0., 0., 0., 0., 0., //
        0., 0., 0., 0., 0., 0., 0., 0., -1., 0., 0., 0., 0., 0., 0., //
        0., 0., 0., 0., 0., 0., 0., 0., 0., -1., 0., 0., 0., 0., 0., //
        0., 0., 0., 0., 0., 0., 0., 0., 0., 0., -1., 0., 0., 0., 0., //
        0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., -1., 0., 0., 0., //
        0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., -1., 0., 0., //
        0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., -1., 0., //
        0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., -1., //
        1., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., //
        0., 1., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., //
        0., 0., 1., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., //
        0., 0., 0., 1., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., //
        0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., //
        0., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 0., 0., 0., 0., //
        0., 0., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 0., 0., 0., //
        0., 0., 0., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 0., 0., //
        0., 0., 0., 0., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 0., //
        0., 0., 0., 0., 0., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0., //
        0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 1., 0., 0., 0., 0., //
        0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 1., 0., 0., 0., //
        0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 1., 0., 0., //
        0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 1., 0., //
        0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 1., //
    ];
    let bvec = [
        7., 7., 7., 6., 7., 6., 7., 7., 7., 6., 7., 6., 7., 7., 7., 6., 7., 6., 7., 7., 7., 6., 7.,
        6., -60., -50., -70., -85., -100., -8., -43., -3., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.,
        0., 0., 21., 57., 16., 90., 120., 60., 90., 120., 60., 90., 120., 60., 90., 120., 60.,
    ];
    let input = Input {
        qmat: qmat.to_vec(),
        cvec: cvec.to_vec(),
        amat: amat.to_vec(),
        bvec: bvec.to_vec(),
        equalities: 0,
        factorized: false,
    };
    let problem = Problem::verified(input, &qmat, 15);
    assert_eq!(problem.outcome.added, 29);
    problem
}
