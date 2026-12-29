//! random problems, checked against the conditions that only the optimum satisfies
//!
//! they only use arithmetic that rounds the same on every platform, which rules out functions like
//! `ln` and `powf`.

use quadprog::{Error, Solution, solve_qp};

/// the number of problems to solve in each family
const PROBLEMS: u64 = 1000;

/// the most variables a problem can have
const MAX_VARS: usize = 12;

/// relative error to allow in each condition, which was at most 3e-11 in 600,000 other solves
const TOLERANCE: f64 = 1e-10;

/// relative error to allow when `Q` or the active constraints are close to singular, which was at
/// most 4e-8 in 600,000 other solves
const ILL_CONDITIONED_TOLERANCE: f64 = 1e-6;

/// a splitmix64 random number generator
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut bits = self.0;
        bits = (bits ^ (bits >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        bits = (bits ^ (bits >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        bits ^ (bits >> 31)
    }

    /// draw an integer from zero up to but excluding `end`
    fn below(&mut self, end: usize) -> usize {
        (self.next() % end as u64) as usize
    }

    /// draw whether an event with a chance of one in `count` happens
    fn one_in(&mut self, count: usize) -> bool {
        self.below(count) == 0
    }

    /// draw an integer from `-limit` to `limit`
    fn integer(&mut self, limit: usize) -> f64 {
        self.below(2 * limit + 1) as f64 - limit as f64
    }

    /// draw a value from `start` to `end`
    fn uniform(&mut self, start: f64, end: f64) -> f64 {
        start + (end - start) * (self.next() >> 11) as f64 / (1_u64 << 53) as f64
    }

    /// draw a value from a distribution close to the standard normal one
    fn normal(&mut self) -> f64 {
        (0..12).map(|_| self.uniform(-0.5, 0.5)).sum()
    }

    /// draw a value from `10^-limit` to `10^limit`, with a random order of magnitude
    fn magnitude(&mut self, limit: usize) -> f64 {
        let power = (0..self.below(limit)).fold(1.0, |power, _| power * 10.0);
        let value = power * self.uniform(1.0, 10.0);
        if self.one_in(2) { value } else { 1.0 / value }
    }

    fn normals(&mut self, len: usize) -> Vec<f64> {
        (0..len).map(|_| self.normal()).collect()
    }

    fn integers(&mut self, len: usize, limit: usize) -> Vec<f64> {
        (0..len).map(|_| self.integer(limit)).collect()
    }

    /// draw a number of variables, often a small one since those have more special cases
    fn num_vars(&mut self) -> usize {
        let max_vars = if self.one_in(3) { 4 } else { MAX_VARS };
        1 + self.below(max_vars)
    }

    /// draw a number of constraints, up to about three for each variable
    fn num_rows(&mut self, num_vars: usize) -> usize {
        self.below(3 * num_vars + 2)
    }

    /// draw costs of a random size
    fn costs(&mut self, len: usize) -> Vec<f64> {
        let size = [1.0, 10.0, 100.0][self.below(3)];
        (0..len).map(|_| size * self.normal()).collect()
    }
}

/// the arguments of [`solve_qp`], and what to expect of the answer
struct Problem {
    qmat: Vec<f64>,
    cvec: Vec<f64>,
    amat: Vec<f64>,
    bvec: Vec<f64>,
    meq: usize,
    is_feasible: bool,
    /// least size to assume for the solution in errors, in case it is zero up to rounding
    min_size: f64,
}

impl Problem {
    /// bound `amat` so that it holds at `point`, with `gap` to spare except for some equalities
    fn around(
        random: &mut Random,
        (qmat, cvec, amat): (Vec<f64>, Vec<f64>, Vec<f64>),
        point: &[f64],
        gap: fn(&mut Random) -> f64,
    ) -> Self {
        let num_vars = point.len();
        let num_rows = amat.len() / num_vars;
        let meq = match random.below(4) {
            0 => 0,
            1 => num_rows.min(num_vars),
            2 => num_rows,
            _ => random.below(num_rows + 1).min(num_vars),
        };
        let mut bvec: Vec<f64> = amat
            .chunks_exact(num_vars)
            .map(|row| dot(row, point))
            .collect();
        for bound in &mut bvec[meq..] {
            *bound += gap(random);
        }
        Self {
            qmat,
            cvec,
            amat,
            bvec,
            meq,
            is_feasible: true,
            min_size: 1.0,
        }
    }

    /// add a constraint that contradicts the sum of some of the others by `gap`
    fn contradict(&mut self, random: &mut Random, gap: f64) {
        let mut coefs = vec![0.0; self.cvec.len()];
        let mut bound = -gap;
        for (row, right) in self.amat.chunks_exact(coefs.len()).zip(&self.bvec) {
            if random.one_in(3) {
                for (coef, val) in coefs.iter_mut().zip(row) {
                    *coef -= val;
                }
                bound -= right;
            }
        }
        self.amat.extend(coefs);
        self.bvec.push(bound);
        self.is_feasible = false;
    }
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(lhs, rhs)| lhs * rhs).sum()
}

/// sum the magnitudes of the terms of a dot product
fn dot_size(left: &[f64], right: &[f64]) -> f64 {
    left.iter()
        .zip(right)
        .map(|(lhs, rhs)| (lhs * rhs).abs())
        .sum()
}

fn norm(vec: &[f64]) -> f64 {
    dot(vec, vec).sqrt()
}

/// make the diagonal matrix with `value()` for each diagonal element
fn diagonal(size: usize, mut value: impl FnMut() -> f64) -> Vec<f64> {
    let mut mat = vec![0.0; size * size];
    for val in mat.iter_mut().step_by(size + 1) {
        *val = value();
    }
    mat
}

/// make a random positive semidefinite matrix of the given rank, plus `shift` times the identity
fn covariance(random: &mut Random, size: usize, rank: usize, shift: f64) -> Vec<f64> {
    let factor = random.normals(size * rank);
    let mut mat = diagonal(size, || shift);
    for (row, left) in factor.chunks_exact(rank).enumerate() {
        for (col, right) in factor.chunks_exact(rank).enumerate() {
            mat[row * size + col] += dot(left, right) / rank as f64;
        }
    }
    mat
}

/// a function that makes a random problem
type Family = fn(&mut Random) -> Problem;

/// compute the inverse of the lower triangular cholesky factor of a matrix
fn inverse_factor(mat: &[f64], size: usize) -> Vec<f64> {
    let mut factor = vec![0.0; size * size];
    let mut inverse = vec![0.0; size * size];
    for row in 0..size {
        for col in 0..=row {
            let (left, right) = (&factor[row * size..][..col], &factor[col * size..][..col]);
            let rest = mat[row * size + col] - dot(left, right);
            factor[row * size + col] = if row == col {
                rest.sqrt()
            } else {
                rest / factor[col * size + col]
            };
        }
        let pivot = factor[row * size + row];
        for col in 0..=row {
            let known: f64 = (col..row)
                .map(|mid| factor[row * size + mid] * inverse[mid * size + col])
                .sum();
            inverse[row * size + col] = (f64::from(u8::from(row == col)) - known) / pivot;
        }
    }
    inverse
}

/// replace one in three rows with a multiple of an earlier one
fn repeat_rows(
    random: &mut Random,
    amat: &mut [f64],
    num_vars: usize,
    mult: fn(&mut Random) -> f64,
) {
    for row in 1..amat.len() / num_vars {
        if random.one_in(3) {
            let (earlier, rest) = amat.split_at_mut(row * num_vars);
            let original = &earlier[random.below(row) * num_vars..];
            let mult = mult(random);
            for (new, val) in rest.iter_mut().zip(&original[..num_vars]) {
                *new = mult * val;
            }
        }
    }
}

/// draw a gap that is usually positive, but zero for one in five constraints
fn some_gap(random: &mut Random) -> f64 {
    if random.one_in(5) {
        0.0
    } else {
        random.uniform(0.0, 2.0)
    }
}

/// draw a gap that is usually zero, so that more constraints meet at a point than determine it
fn rare_gap(random: &mut Random) -> f64 {
    if random.one_in(3) {
        random.uniform(0.0, 2.0)
    } else {
        0.0
    }
}

fn normal_problem(random: &mut Random, gap: fn(&mut Random) -> f64) -> Problem {
    let num_vars = random.num_vars();
    let num_rows = random.num_rows(num_vars);
    let qmat = covariance(random, num_vars, num_vars, 1.0);
    let cvec = random.costs(num_vars);
    let amat = random.normals(num_rows * num_vars);
    let point = random.normals(num_vars);
    Problem::around(random, (qmat, cvec, amat), &point, gap)
}

fn generic(random: &mut Random) -> Problem {
    normal_problem(random, some_gap)
}

fn degenerate(random: &mut Random) -> Problem {
    normal_problem(random, rare_gap)
}

/// make a problem of small integers, whose constraints repeat, cancel or meet in a point exactly
fn integer(random: &mut Random) -> Problem {
    let num_vars = random.num_vars();
    let num_rows = random.num_rows(num_vars);
    let qmat = diagonal(num_vars, || 2.0 + random.integer(1));
    let cvec = random.integers(num_vars, 10);
    let mut amat = random.integers(num_rows * num_vars, 2);
    repeat_rows(random, &mut amat, num_vars, |_| 1.0);
    let point = random.integers(num_vars, 3);
    Problem::around(random, (qmat, cvec, amat), &point, |random| {
        (random.integer(3) - 1.0).max(0.0)
    })
}

/// make a problem with multiples of a row, which differ from it by rounding
fn repeated(random: &mut Random) -> Problem {
    let num_vars = random.num_vars();
    let num_rows = random.num_rows(num_vars);
    let qmat = covariance(random, num_vars, num_vars, 1.0);
    let cvec = random.costs(num_vars);
    let mut amat = random.normals(num_rows * num_vars);
    repeat_rows(random, &mut amat, num_vars, |random| {
        random.uniform(0.1, 3.0)
    });
    let point = random.normals(num_vars);
    Problem::around(random, (qmat, cvec, amat), &point, some_gap)
}

/// make a problem with rows that differ by 1e-1 to 1e-5, since closer ones need a larger tolerance
fn nearly_repeated(random: &mut Random) -> Problem {
    let num_vars = random.num_vars();
    let num_rows = random.num_rows(num_vars);
    let qmat = covariance(random, num_vars, num_vars, 1.0);
    let cvec = random.costs(num_vars);
    let mut amat = random.normals(num_rows * num_vars);
    let changes = amat.clone();
    repeat_rows(random, &mut amat, num_vars, |_| 1.0);
    for (row, change) in amat
        .chunks_exact_mut(num_vars)
        .zip(changes.chunks_exact(num_vars))
    {
        if row != change {
            let size = 0.1 / random.magnitude(4).max(1.0);
            for (val, difference) in row.iter_mut().zip(change) {
                *val += size * difference;
            }
        }
    }
    let point = random.normals(num_vars);
    Problem::around(random, (qmat, cvec, amat), &point, some_gap)
}

/// make a problem where every variable and constraint has a unit of its own
fn scaled(random: &mut Random) -> Problem {
    let mut problem = normal_problem(random, some_gap);
    let num_vars = problem.cvec.len();
    let units: Vec<f64> = (0..num_vars).map(|_| random.magnitude(3)).collect();
    for (row, unit) in problem.qmat.chunks_exact_mut(num_vars).zip(&units) {
        for (val, other_unit) in row.iter_mut().zip(&units) {
            *val *= unit * other_unit;
        }
    }
    for (val, unit) in problem.cvec.iter_mut().zip(&units) {
        *val *= unit;
    }
    let rows = problem.amat.chunks_exact_mut(num_vars);
    for (row, bound) in rows.zip(&mut problem.bvec) {
        let row_unit = random.magnitude(6);
        for (val, unit) in row.iter_mut().zip(&units) {
            *val *= unit * row_unit;
        }
        *bound *= row_unit;
    }
    problem.min_size = 0.0;
    problem
}

/// make a problem with a wide range of curvatures
///
/// one in 3,000,000 gets a wrong answer, but none of those tested here: rounding makes an
/// inequality look independent of the equalities that already fix it at its bound.
fn wide_diagonal(random: &mut Random) -> Problem {
    let num_vars = random.num_vars();
    let num_rows = random.num_rows(num_vars);
    let qmat = diagonal(num_vars, || random.magnitude(6));
    let cvec = random.costs(num_vars);
    let mut amat = random.normals(num_rows * num_vars);
    for val in &mut amat {
        if random.one_in(2) {
            *val = 0.0;
        }
    }
    let point = random.normals(num_vars);
    let mut problem = Problem::around(random, (qmat, cvec, amat), &point, some_gap);
    problem.min_size = 0.0;
    problem
}

fn nearly_singular(random: &mut Random) -> Problem {
    let num_vars = random.num_vars();
    let num_rows = random.num_rows(num_vars);
    let qmat = covariance(random, num_vars, num_vars.div_ceil(2), 1e-8);
    let cvec = random.costs(num_vars);
    let amat = random.normals(num_rows * num_vars);
    let point = random.normals(num_vars);
    Problem::around(random, (qmat, cvec, amat), &point, some_gap)
}

/// make a problem of nonnegative weights with a sum of one, and fewer observations than assets
fn portfolio(random: &mut Random) -> Problem {
    let num_vars = random.num_vars();
    let mut amat = vec![1.0; num_vars];
    amat.extend(diagonal(num_vars, || -1.0));
    let mut bvec = vec![0.0; num_vars + 1];
    bvec[0] = 1.0;
    Problem {
        qmat: covariance(random, num_vars, num_vars.div_ceil(2), 1e-8),
        cvec: random.costs(num_vars),
        amat,
        bvec,
        meq: 1,
        is_feasible: true,
        min_size: 1.0,
    }
}

fn infeasible(random: &mut Random) -> Problem {
    let mut problem = normal_problem(random, some_gap);
    let gap = random.uniform(0.01, 1.0);
    problem.contradict(random, gap);
    problem
}

fn infeasible_integer(random: &mut Random) -> Problem {
    let mut problem = integer(random);
    problem.contradict(random, 1.0);
    problem
}

/// divide an error by the size of the terms it came from
fn relative(error: f64, size: f64) -> f64 {
    if error == 0.0 {
        0.0
    } else {
        error.abs() / size
    }
}

/// measure how far an answer is from each condition for the optimum, relative to the terms involved
fn condition_errors(problem: &Problem, res: &Solution) -> Vec<(&'static str, f64)> {
    let num_vars = problem.cvec.len();
    let mut errors = Vec::new();

    for (ind, cost) in problem.cvec.iter().enumerate() {
        let qrow = &problem.qmat[ind * num_vars..][..num_vars];
        let rows = problem.amat.chunks_exact(num_vars);
        let column: Vec<f64> = rows.map(|row| row[ind]).collect();
        let gradient = dot(qrow, &res.sol) + cost + dot(&column, &res.lagr);
        let size = dot_size(qrow, &res.sol)
            + cost.abs()
            + dot_size(&column, &res.lagr)
            + norm(qrow) * problem.min_size;
        errors.push(("stationarity", relative(gradient, size)));
    }

    let sol_size = norm(&res.sol) + problem.min_size;
    let largest_mult = res.lagr.iter().fold(0.0_f64, |acc, val| acc.max(val.abs()));
    let rows = problem.amat.chunks_exact(num_vars);
    for (ind, ((row, bound), &mult)) in rows.zip(&problem.bvec).zip(&res.lagr).enumerate() {
        let excess = dot(row, &res.sol) - bound;
        let size = bound.abs() + norm(row) * sol_size;
        if ind < problem.meq {
            errors.push(("equality", relative(excess, size)));
        } else {
            errors.push(("inequality", relative(excess.max(0.0), size)));
            errors.push(("multiplier sign", relative(mult.min(0.0), largest_mult)));
            if mult != 0.0 {
                errors.push(("complementarity", relative(excess, size)));
            }
        }
    }

    let mut obj = dot(&problem.cvec, &res.sol);
    let mut size = dot_size(&problem.cvec, &res.sol) + problem.min_size;
    for (val, qrow) in res.sol.iter().zip(problem.qmat.chunks_exact(num_vars)) {
        let term = val * dot(qrow, &res.sol) / 2.0;
        obj += term;
        size += term.abs();
    }
    errors.push(("objective", relative(res.obj - obj, size)));
    errors
}

/// solve one problem from both forms of `Q`, and check the answers
fn check_problem(family: &str, make: Family, index: u64, tolerance: f64) {
    let problem = make(&mut Random(index));
    let factor = inverse_factor(&problem.qmat, problem.cvec.len());
    for (mut qmat, factorized) in [(problem.qmat.clone(), false), (factor, true)] {
        let label = format!("{family} problem {index} with factorized = {factorized}");
        let (cvec, amat, bvec) = (&problem.cvec, &problem.amat, &problem.bvec);
        let res = solve_qp(&mut qmat, cvec, amat, bvec, problem.meq, factorized, None);
        if problem.is_feasible {
            let res = res.unwrap_or_else(|err| panic!("{label}: {err}"));
            for (condition, error) in condition_errors(&problem, &res) {
                // written so that NaN fails
                assert!(
                    error <= tolerance,
                    "{label}: {condition} is off by {error:e}, more than {tolerance:e}"
                );
            }
        } else {
            assert_eq!(res.err(), Some(Error::Infeasible), "{label}");
        }
    }
}

#[test]
fn it_finds_the_optimum() {
    let families: [(&str, Family, f64); 11] = [
        ("generic", generic, TOLERANCE),
        ("degenerate", degenerate, TOLERANCE),
        ("integer", integer, TOLERANCE),
        ("repeated", repeated, TOLERANCE),
        (
            "nearly_repeated",
            nearly_repeated,
            ILL_CONDITIONED_TOLERANCE,
        ),
        ("scaled", scaled, TOLERANCE),
        ("wide_diagonal", wide_diagonal, ILL_CONDITIONED_TOLERANCE),
        (
            "nearly_singular",
            nearly_singular,
            ILL_CONDITIONED_TOLERANCE,
        ),
        ("portfolio", portfolio, ILL_CONDITIONED_TOLERANCE),
        ("infeasible", infeasible, TOLERANCE),
        ("infeasible_integer", infeasible_integer, TOLERANCE),
    ];
    for (family, make, tolerance) in families {
        for index in 0..PROBLEMS {
            check_problem(family, make, index, tolerance);
        }
    }
}
