#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]
#![warn(clippy::pedantic, missing_docs)]

use std::cmp::min;

/// relative size below which a computed difference counts as rounding error
const ROUNDING_TOL: f64 = 1024.0 * f64::EPSILON;

/// how many times below its past peak a value must be before it is recomputed
const STALE_RATIO: f64 = 64.0;

/// values to sum independently in [`dot`], so that it compiles to vector code
const LANES: usize = 8;

/// rows to combine in one pass, which reads and writes the other operand less often
const ROWS: usize = 4;

/// y = a * x + y
fn axpy(a: f64, x: &[f64], y: &mut [f64]) {
    debug_assert_eq!(x.len(), y.len());
    for (yi, xi) in y.iter_mut().zip(x) {
        *yi += a * xi;
    }
}

/// dot product of two vectors
#[inline]
fn dot(x: &[f64], y: &[f64]) -> f64 {
    debug_assert_eq!(x.len(), y.len());
    let split = x.len() - x.len() % LANES;
    let mut result = dot_short(&x[split..], &y[split..]);
    if split > 0 {
        result += dot_lanes(&x[..split], &y[..split]);
    }
    result
}

/// [`dot`] for vectors that don't fill any lanes
#[inline]
fn dot_short(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).fold(0.0, |acc, (xi, yi)| acc + xi * yi)
}

/// [`dot`] for vectors that fill whole lanes
fn dot_lanes(x: &[f64], y: &[f64]) -> f64 {
    let mut sums = [0.0; LANES];
    for (xs, ys) in x.chunks_exact(LANES).zip(y.chunks_exact(LANES)) {
        for ((sum, xi), yi) in sums.iter_mut().zip(xs).zip(ys) {
            *sum += xi * yi;
        }
    }
    ((sums[0] + sums[4]) + (sums[2] + sums[6])) + ((sums[1] + sums[5]) + (sums[3] + sums[7]))
}

/// set each value of `out` to the dot product of a row of a matrix with `vec`
fn dot_each(mat: &[f64], vec: &[f64], out: &mut [f64]) {
    for (val, row) in out.iter_mut().zip(mat.chunks_exact(vec.len())) {
        *val = dot(row, vec);
    }
}

/// get the first [`ROWS`] rows of a matrix with `stride` columns, each cut to `len` values
fn first_rows(mat: &[f64], stride: usize, len: usize) -> [&[f64]; ROWS] {
    std::array::from_fn(|row| &mat[row * stride..][..len])
}

/// add the rows of a matrix, times `mults`, to a vector
fn add_rows(mults: &[f64], mat: &[f64], vec: &mut [f64]) {
    let n = vec.len();
    let mut groups = mults.chunks_exact(ROWS);
    let mut rows = mat;
    for group in groups.by_ref() {
        axpy_rows([group[0], group[1], group[2], group[3]], rows, n, vec);
        rows = &rows[ROWS * n..];
    }
    for (row, &mult) in groups.remainder().iter().enumerate() {
        axpy(mult, &rows[row * n..][..n], vec);
    }
}

/// add multiples of the first [`ROWS`] rows of a matrix with `stride` columns to a vector
fn axpy_rows(mults: [f64; ROWS], mat: &[f64], stride: usize, vec: &mut [f64]) {
    let [first_mult, second_mult, third_mult, fourth_mult] = mults;
    let add = |val: f64, [first, second, third, fourth]: [f64; ROWS]| {
        val + first_mult * first + second_mult * second + third_mult * third + fourth_mult * fourth
    };

    let [first_row, second_row, third_row, fourth_row] = first_rows(mat, stride, vec.len());
    let (first_chunks, second_chunks) =
        (first_row.chunks_exact(ROWS), second_row.chunks_exact(ROWS));
    let (third_chunks, fourth_chunks) =
        (third_row.chunks_exact(ROWS), fourth_row.chunks_exact(ROWS));
    let split = vec.len() - vec.len() % ROWS;
    let (whole, rest) = vec.split_at_mut(split);
    for ((((vals, first), second), third), fourth) in whole
        .chunks_exact_mut(ROWS)
        .zip(first_chunks)
        .zip(second_chunks)
        .zip(third_chunks)
        .zip(fourth_chunks)
    {
        for lane in 0..ROWS {
            vals[lane] = add(
                vals[lane],
                [first[lane], second[lane], third[lane], fourth[lane]],
            );
        }
    }
    for (offset, val) in rest.iter_mut().enumerate() {
        let col = split + offset;
        *val = add(
            *val,
            [
                first_row[col],
                second_row[col],
                third_row[col],
                fourth_row[col],
            ],
        );
    }
}

/// euclidean norm of a vector, even when the squares overflow or underflow
fn norm(vec: &[f64]) -> f64 {
    let squared = dot(vec, vec);
    if squared.is_normal() {
        squared.sqrt()
    } else {
        norm_scaled(vec)
    }
}

/// [`norm`] for vectors whose squares overflow or underflow
#[cold]
#[inline(never)]
fn norm_scaled(vec: &[f64]) -> f64 {
    vec.iter().fold(0.0_f64, |acc, &val| acc.hypot(val))
}

/// scale a vector
fn scal(mult: f64, vec: &mut [f64]) {
    for val in vec {
        *val *= mult;
    }
}

/// Compute a * b, where a is upper triangular.
/// The result is written into b.
/// a is the leading part of a matrix with `stride` rows.
#[inline]
fn triangular_multiply(mat: &[f64], stride: usize, vec: &mut [f64]) {
    if vec.len() < ROWS {
        triangular_multiply_simple(mat, stride, vec);
    } else {
        triangular_multiply_grouped(mat, stride, vec);
    }
}

/// [`triangular_multiply`] one row at a time
#[inline]
fn triangular_multiply_simple(mat: &[f64], stride: usize, vec: &mut [f64]) {
    for ind in 0..vec.len() {
        let row = &mat[ind * stride..][..=ind];
        let val = vec[ind];
        for (result, coef) in vec[..ind].iter_mut().zip(row) {
            *result += val * coef;
        }
        vec[ind] = val * row[ind];
    }
}

/// [`triangular_multiply`] several rows at a time
fn triangular_multiply_grouped(mat: &[f64], stride: usize, vec: &mut [f64]) {
    let split = vec.len() - vec.len() % ROWS;
    for start in (0..split).step_by(ROWS) {
        let rows = &mat[start * stride..];
        let (before, rest) = vec.split_at_mut(start);
        let block: &mut [f64; ROWS] = rest.first_chunk_mut().expect("the block is whole");
        if start > 0 {
            axpy_rows(*block, rows, stride, before);
        }
        let corner = first_rows(&rows[start..], stride, ROWS);
        let mut vals = *block;
        for row in 0..ROWS {
            for col in 0..row {
                vals[col] += vals[row] * corner[row][col];
            }
            vals[row] *= corner[row][row];
        }
        *block = vals;
    }
    let (before, rest) = vec.split_at_mut(split);
    for ind in 0..rest.len() {
        let row = &mat[(split + ind) * stride..][..=split + ind];
        let (row_before, corner) = row.split_at(split);
        let (multiplied, unmultiplied) = rest.split_at_mut(ind);
        let val = unmultiplied[0];
        axpy(val, row_before, before);
        for (result, coef) in multiplied.iter_mut().zip(corner) {
            *result += val * coef;
        }
        unmultiplied[0] = val * corner[ind];
    }
}

/// Compute transpose(a) * b, where a is upper triangular.
/// The result is written into b.
fn triangular_multiply_transpose(mat: &[f64], vec: &mut [f64]) {
    let n = vec.len();
    debug_assert_eq!(mat.len(), n * n);
    for j in (0..n).rev() {
        vec[j] *= mat[j + j * n];
        vec[j] += dot(&vec[..j], &mat[j * n..j * n + j]);
    }
}

/// Solve a * x = b, where a is upper triangular.
/// The solution is written into b.
fn triangular_solve(mat: &[f64], vec: &mut [f64]) {
    let n = vec.len();
    debug_assert_eq!(mat.len(), n * n);
    for k in (0..n).rev() {
        vec[k] /= mat[k + k * n];
        axpy(-vec[k], &mat[k * n..k * n + k], &mut vec[..k]);
    }
}

/// Solve transpose(a) * x = b, where a is upper triangular.
/// The solution is written into b.
/// a is the leading part of a matrix with `stride` rows.
#[inline]
fn triangular_solve_transpose(mat: &[f64], stride: usize, vec: &mut [f64]) {
    if vec.len() < ROWS {
        triangular_solve_transpose_simple(mat, stride, vec);
    } else {
        triangular_solve_transpose_grouped(mat, stride, vec);
    }
}

/// [`triangular_solve_transpose`] one row at a time
#[inline]
fn triangular_solve_transpose_simple(mat: &[f64], stride: usize, vec: &mut [f64]) {
    for ind in 0..vec.len() {
        let row = &mat[ind * stride..][..=ind];
        vec[ind] = (vec[ind] - dot_short(&row[..ind], &vec[..ind])) / row[ind];
    }
}

/// [`triangular_solve_transpose`] several rows at a time
fn triangular_solve_transpose_grouped(mat: &[f64], stride: usize, vec: &mut [f64]) {
    let split = vec.len() - vec.len() % ROWS;
    for start in (0..split).step_by(ROWS) {
        let rows = &mat[start * stride..];
        let (before, rest) = vec.split_at_mut(start);
        let block: &mut [f64; ROWS] = rest.first_chunk_mut().expect("the block is whole");
        // storing the values one at a time would stall reading them together for the next block
        let mut vals = *block;
        for (row, val) in vals.iter_mut().enumerate() {
            *val -= dot(&rows[row * stride..][..start], before);
        }
        let corner = first_rows(&rows[start..], stride, ROWS);
        for row in 0..ROWS {
            for col in 0..row {
                vals[row] -= vals[col] * corner[row][col];
            }
            vals[row] /= corner[row][row];
        }
        *block = vals;
    }
    let (before, rest) = vec.split_at_mut(split);
    for ind in 0..rest.len() {
        let row = &mat[(split + ind) * stride..][..=split + ind];
        let (row_before, corner) = row.split_at(split);
        let (solved, unsolved) = rest.split_at_mut(ind);
        let sum = dot(row_before, before) + dot_short(&corner[..ind], solved);
        unsolved[0] = (unsolved[0] - sum) / corner[ind];
    }
}

/// Invert a, where a is upper triangular.
/// The inverse is written into a.
fn triangular_invert(mat: &mut [f64], n: usize) {
    debug_assert_eq!(mat.len(), n * n);
    for k in 0..n {
        let (inverted, rest) = mat.split_at_mut(k * n);
        let (row, diag) = rest[..=k].split_at_mut(k);
        triangular_multiply(inverted, n, row);
        diag[0] = 1.0 / diag[0];
        scal(-diag[0], row);
    }
}

/// Find the upper triangular matrix r such that a = transpose(r) * r, where a is positive definite.
/// The result is written into the upper triangle of a.
/// Errs if a is not positive definite.
fn cholesky(mat: &mut [f64], n: usize) -> Result<(), Error> {
    debug_assert_eq!(n * n, mat.len());
    for j in 0..n {
        let (factored, rest) = mat.split_at_mut(j * n);
        let (row, diag) = rest[..=j].split_at_mut(j);
        triangular_solve_transpose(factored, n, row);
        let s = diag[0] - dot(row, row);
        if s <= 0.0 {
            return Err(Error::NotPositiveDefinite);
        }
        diag[0] = s.sqrt();
    }

    Ok(())
}

/// get length len slices to the left and right of split
///
/// for a matrix this will be neighboring rows.
fn left_right_slices<T>(slice: &mut [T], split: usize, len: usize) -> (&mut [T], &mut [T]) {
    let (left, right) = slice.split_at_mut(split);
    (&mut left[split - len..], &mut right[..len])
}

/// rotate two rows of an orthogonal factor, given the cosine and sine of the rotation
///
/// the noise of a row is the squared size of the values its rounding errors came from, which
/// exceeds its own once large values have canceled.
fn rotate_rows(
    cos: f64,
    sin: f64,
    (left, right): (&mut [f64], &mut [f64]),
    (left_noise, right_noise): (&mut f64, &mut f64),
) {
    for (li, ri) in left.iter_mut().zip(right) {
        let temp = cos * *li + sin * *ri;
        *ri = sin * *li - cos * *ri;
        *li = temp;
    }
    let (cos_sq, sin_sq) = (cos * cos, sin * sin);
    let temp = cos_sq * *left_noise + sin_sq * *right_noise;
    *right_noise = sin_sq * *left_noise + cos_sq * *right_noise;
    *left_noise = temp;
}

/// reflect the rows of `mat` so that only the first has a nonzero product with a constraint
///
/// takes the products in `dv` and the sum of the rows times them in `zv`, and overwrites both.
/// returns the new product of the first row, and updates `noise` as in [`rotate_rows`].
fn qr_insert(dv: &mut [f64], zv: &mut [f64], mat: &mut [f64], noise: &mut [f64]) -> f64 {
    let n = zv.len();
    // starting from the largest value keeps the rounding errors of large rows out of small ones
    let mut pivot = 0;
    for (ind, val) in dv.iter().enumerate().skip(1) {
        if val.abs() > dv[pivot].abs() {
            pivot = ind;
        }
    }
    let (top, rest) = mat.split_at_mut(n);
    if pivot > 0 {
        top.swap_with_slice(&mut rest[(pivot - 1) * n..pivot * n]);
        dv.swap(0, pivot);
        noise.swap(0, pivot);
    }
    if dv[1..].iter().all(|&val| val == 0.0) {
        dv[0]
    } else {
        let size = norm(dv).copysign(-dv[0]);
        let gap = size - dv[0];
        let total: f64 = dv
            .iter()
            .zip(noise.iter())
            .map(|(val, row_noise)| (val / size).powi(2) * row_noise)
            .sum();
        // the top row becomes the scaled sum, and the others lose multiples of how much it changed
        for (new, old) in zv.iter_mut().zip(top) {
            let reflected = *new / size;
            *new = reflected - *old;
            *old = reflected;
        }
        let (top_noise, rest_noise) = noise.split_at_mut(1);
        let subtracted = total + (1.0 - 2.0 * dv[0] / size) * top_noise[0];
        for ((&val, row_noise), row) in dv[1..].iter().zip(rest_noise).zip(rest.chunks_exact_mut(n))
        {
            // sparse constraints have many zeros
            if val != 0.0 {
                let mult = val / gap;
                axpy(-mult, zv, row);
                *row_noise =
                    (1.0 - 2.0 * mult * val / size) * *row_noise + mult * mult * subtracted;
            }
        }
        top_noise[0] = total;
        size
    }
}

/// Drop the col-1-th column of rmat.
/// Apply orthogonal transformations to the rows of rmat to restore rmat to upper triangular form.
/// Apply the same orthogonal transformations to the columns of qmat.
/// Apply the same transformations to `dv`, what the rows of qmat map a constraint to.
/// `noise` is updated as in [`rotate_rows`].
///
/// Note that rmat is an r by r upper triangular matrix stored as packed columns.
/// So the input size is r*(r+1)/2 and the output size is (r-1)*r/2.
fn qr_delete(
    r: usize,
    col: usize,
    qmat: &mut [f64],
    rmat: &mut [f64],
    dv: &mut [f64],
    noise: &mut [f64],
) {
    let n = dv.len();
    debug_assert_eq!(qmat.len(), n * n);
    debug_assert!(r * (r + 1) / 2 <= rmat.len());

    for i in col..r {
        // On this iteration, reduce the (i+1, i+1) element of R to zero,
        // and then move column (i+1) to position i.

        // R[l] is the (i+1, i+1) element of R.
        let di = i * (i + 1) / 2;
        let l = di + i;
        if rmat[l] == 0.0 {
            continue;
        }

        let (left, right) = left_right_slices(qmat, i * n, n);
        if rmat[l - 1] == 0.0 {
            // Simply swap.
            let mut ind = l;
            for j in i + 1..=r {
                rmat.swap(ind - 1, ind);
                ind += j;
            }

            left.swap_with_slice(right);
            dv.swap(i - 1, i);
            noise.swap(i - 1, i);
        } else {
            // Compute a Givens rotation.
            let h = rmat[l - 1].hypot(rmat[l]).copysign(rmat[l - 1]);
            let gc = rmat[l - 1] / h;
            let gs = rmat[l] / h;
            // this saves a fourth multiplication in the inner loop below
            let nu = rmat[l] / (rmat[l - 1] + h);

            let mut ind = l;
            for j in i + 1..=r {
                let temp = gc * rmat[ind - 1] + gs * rmat[ind];
                rmat[ind] = nu * (rmat[ind - 1] + temp) - rmat[ind];
                rmat[ind - 1] = temp;
                ind += j;
            }

            let temp = gc * dv[i - 1] + gs * dv[i];
            dv[i] = gs * dv[i - 1] - gc * dv[i];
            dv[i - 1] = temp;
            let (left_noise, right_noise) = noise.split_at_mut(i);
            rotate_rows(
                gc,
                gs,
                (left, right),
                (&mut left_noise[i - 1], &mut right_noise[0]),
            );
        }

        let (left, right) = left_right_slices(rmat, di, i);
        left.swap_with_slice(right);
    }
}

/// solve transpose(r) * x = b in place, where r is upper triangular, stored as packed columns
fn packed_solve_transpose(rmat: &[f64], vec: &mut [f64]) {
    for ind in 0..vec.len() {
        let start = ind * (ind + 1) / 2;
        vec[ind] -= dot(&rmat[start..start + ind], &vec[..ind]);
        vec[ind] /= rmat[start + ind];
    }
}

/// solve r * x = b in place, where r is upper triangular, stored as packed columns
fn packed_solve(rmat: &[f64], vec: &mut [f64]) {
    for ind in (0..vec.len()).rev() {
        let start = ind * (ind + 1) / 2;
        vec[ind] /= rmat[start + ind];
        axpy(-vec[ind], &rmat[start..start + ind], &mut vec[..ind]);
    }
}

/// recompute the optimum given the active constraints, without the rounding errors of past steps
///
/// returns the objective value and the size of the values the rounding errors of `sol` come from.
/// `coords` is work space.
#[allow(clippy::too_many_arguments)]
fn recompute(
    qmat: &[f64],
    noise: &[f64],
    rmat: &[f64],
    cvec: &[f64],
    bvec: &[f64],
    (meq, iact): (usize, &[usize]),
    coords: &mut [f64],
    sol: &mut [f64],
    uv: &mut [f64],
) -> (f64, f64) {
    let n = cvec.len();
    let (fixed, free) = coords.split_at_mut(iact.len());
    for (coord, &act) in fixed.iter_mut().zip(iact) {
        *coord = bvec[act];
    }
    packed_solve_transpose(rmat, fixed);

    let mut sol_scale = 0.0;
    sol.fill(0.0);
    for (((&coord, grow), row_noise), uvi) in fixed
        .iter()
        .zip(qmat.chunks_exact(n))
        .zip(noise)
        .zip(uv.iter_mut())
    {
        *uvi = -coord - dot(grow, cvec);
        sol_scale += coord.abs() * row_noise.sqrt();
        axpy(coord, grow, sol);
    }
    packed_solve(rmat, uv);
    for (uvi, &act) in uv.iter_mut().zip(iact) {
        if act >= meq {
            *uvi = uvi.max(0.0);
        }
    }

    let cnorm = norm(cvec);
    let rows = qmat.chunks_exact(n).zip(noise).skip(iact.len());
    for (coord, (grow, row_noise)) in free.iter_mut().zip(rows) {
        *coord = -dot(grow, cvec);
        sol_scale += cnorm * row_noise;
        axpy(*coord, grow, sol);
    }

    // stationarity gives x'Qx = -c'x - u'b
    let mut obj = dot(cvec, sol) / 2.0;
    for (uvi, &act) in uv.iter().zip(iact) {
        obj -= uvi * bvec[act] / 2.0;
    }
    (obj, sol_scale)
}

/// Errors returned by [`solve_qp`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// `qmat` was not the appropriate size given `cvec`.
    InvalidQSize,
    /// `amat` was not the appropriate size given `cvec` and `bvec`.
    InvalidASize,
    /// `Q` was not positive definite.
    NotPositiveDefinite,
    /// The optimization problem was infeasible.
    Infeasible,
    /// The solver reached its iteration limit before finding the optimum.
    IterationLimit,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::InvalidQSize => "qmat was not appropriate size given cvec",
            Self::InvalidASize => "amat was not appropriate size given cvec and bvec",
            Self::NotPositiveDefinite => "matrix not positive definite",
            Self::Infeasible => "optimization is infeasible",
            Self::IterationLimit => "reached the iteration limit",
        })
    }
}

impl std::error::Error for Error {}

/// The solution to a quadratic program.
#[derive(Debug, Clone)]
#[must_use]
pub struct Solution {
    /// The objective value at the optimum.
    pub obj: f64,
    /// The primal solution vector.
    pub sol: Vec<f64>,
    /// The Lagrange multiplier for each constraint, in the order they appear in `amat`.
    ///
    /// They satisfy `Q x + c + A' lagr = 0`, and only those of equalities can be negative.
    pub lagr: Vec<f64>,
    /// The indices of the constraints made active, which can omit others that hold exactly.
    pub iact: Vec<usize>,
    /// The number of constraints added to the active set over the course of the solve.
    pub iter: usize,
}

/// invert the [`cholesky`] factor unless it already is, clear its other triangle, and set `noise`
fn init_basis(qmat: &mut [f64], inverted: bool, noise: &mut [f64]) {
    let n = noise.len();
    if !inverted {
        triangular_invert(qmat, n);
    }
    for (j, (grow, row_noise)) in qmat.chunks_exact_mut(n).zip(noise).enumerate() {
        let (filled, empty) = grow.split_at_mut(j + 1);
        empty.fill(0.0);
        *row_noise = dot(filled, filled);
    }
}

/// find the constraint farthest from holding, or `bvec.len()` if all hold up to rounding errors
fn most_violated(lhs: &[f64], bvec: &[f64], norms: &[f64], meq: usize, sol_scale: f64) -> usize {
    let mut worst = bvec.len();
    let mut max_violation = 0.0;
    for (ind, ((left, right), size)) in lhs.iter().zip(bvec).zip(norms).enumerate() {
        let excess = left - right;
        let violation = if ind < meq { excess.abs() } else { excess };
        // most constraints fail the first test, which is the quicker one. The second is relative to
        // the terms of the left side, so it works at any scale.
        if violation > max_violation * size
            && violation > ROUNDING_TOL * (right.abs() + size * sol_scale)
        {
            worst = ind;
            max_violation = violation / size;
        }
    }
    worst
}

/// check whether `rows` by `cols` is `len` values, even when the product overflows
fn is_matrix_size(len: usize, rows: usize, cols: usize) -> bool {
    rows.checked_mul(cols) == Some(len)
}

/// Solve a strictly convex quadratic program.
///
/// The program takes the form of:
///
/// ```text
///     minimize     1/2 x' Q x + c' x
///     subject to   A1 x  = b1
///                  A2 x <= b2
/// ```
///
/// where `A1` is the first `meq` rows of `amat`, and `b1` is the first `meq` elements of `bvec`.
/// Both `qmat` and `amat` must be in row-major order, e.g. the first elements of amat correspond
/// to its first row.
///
/// `Q` must be symmetric, but only its lower triangle is read. If `meq` exceeds the number of
/// constraints, they are all equalities. An element of `b2` can be [`f64::INFINITY`], meaning no
/// bound. Other infinities and NaN aren't checked for, and a NaN can make a constraint be ignored.
///
/// If `factorized` is true, qmat should instead be the inverse of the lower triangular Cholesky
/// factor of `Q`, i.e. `L^-1` in row-major order where `L L' = Q`. Note that `L^-1` is lower
/// triangular; its upper triangle is zero.
///
/// Note that `Q` is mutable, and is used for part of the computation. If you need to use `Q`
/// afterward, make a copy first.
///
/// `max_iter` limits how many times a constraint is added to the active set, as counted by
/// [`Solution::iter`], since rounding errors at extreme magnitudes can make the solver cycle
/// forever. [`None`] means `1000 + 100 * (cvec.len() + bvec.len())`, far more than any tested
/// problem needed. `Some(0)` only allows an unconstrained optimum that satisfies the constraints.
///
/// # Errors
///
/// Returns [`Error::InvalidQSize`] or [`Error::InvalidASize`] if `qmat` or `amat` have
/// inconsistent sizes given `cvec` and `bvec`, [`Error::NotPositiveDefinite`] if `Q` is not
/// positive definite, [`Error::Infeasible`] if the problem is infeasible, or
/// [`Error::IterationLimit`] if the solver has to add more than `max_iter` constraints.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn solve_qp(
    qmat: &mut [f64],
    cvec: &[f64],
    amat: &[f64],
    bvec: &[f64],
    meq: usize,
    factorized: bool,
    max_iter: Option<usize>,
) -> Result<Solution, Error> {
    let n = cvec.len();
    let q = bvec.len();
    let r = min(n, q);
    if !is_matrix_size(qmat.len(), n, n) {
        return Err(Error::InvalidQSize);
    }
    if !is_matrix_size(amat.len(), q, n) {
        return Err(Error::InvalidASize);
    }

    if n == 0 {
        // with no variables every constraint reads `0 = b` or `0 <= b`
        let feasible = bvec
            .iter()
            .enumerate()
            .all(|(ind, &bvi)| if ind < meq { bvi == 0.0 } else { bvi >= 0.0 });
        return if feasible {
            Ok(Solution {
                obj: 0.0,
                sol: Vec::new(),
                lagr: vec![0.0; q],
                iact: Vec::new(),
                iter: 0,
            })
        } else {
            Err(Error::Infeasible)
        };
    }

    let mut sol: Vec<f64> = cvec.iter().map(|val| -val).collect();
    if factorized {
        // G is already L^-T
        triangular_multiply_transpose(qmat, &mut sol);
        // now sol contains L^-1 a
        triangular_multiply(qmat, n, &mut sol);
        // now sol contains L^-T L^-1 a = G^-1 a
    } else {
        cholesky(qmat, n)?;
        // now the upper triangle of G contains L^T
        triangular_solve_transpose(qmat, n, &mut sol);
        // now sol contains L^-1 a
        triangular_solve(qmat, &mut sol);
        // now sol contains L^-T L^-1 a = G^-1 a
    }

    // Calculate the objective value at the unconstrained minimum.
    let mut obj = dot(cvec, &sol) / 2.0;
    if q == 0 {
        return Ok(Solution {
            obj,
            sol,
            lagr: Vec::new(),
            iact: Vec::new(),
            iter: 0,
        });
    }

    // NOTE we allocate all the work space in one go to remove unnecessary applications
    let mut work = vec![0.0; n + n + n + r + r + r * (r + 1) / 2 + q + q];
    let (dv, rest) = work.split_at_mut(n);
    let (zv, rest) = rest.split_at_mut(n);
    let (noise, rest) = rest.split_at_mut(n);
    let (rv_mem, rest) = rest.split_at_mut(r);
    let (uv, rest) = rest.split_at_mut(r);
    let (rmat, rest) = rest.split_at_mut(r * (r + 1) / 2);
    let (sv, nbv) = rest.split_at_mut(q);

    let mut iact: Vec<usize> = Vec::with_capacity(r);

    // Calculate the norm of each column of the C matrix.
    // This will be used in our pivoting rule.
    for (nbvi, arow) in nbv.iter_mut().zip(amat.chunks_exact(n)) {
        *nbvi = norm(arow);
    }

    // whether J exists, and whether J and R lack the last active constraint, since only a further
    // step needs them
    let mut has_basis = false;
    let mut is_behind = false;
    let max_iter = max_iter.unwrap_or_else(|| {
        let size = n.saturating_add(q);
        size.saturating_mul(100).saturating_add(1000)
    });
    let mut iter = 0_usize;
    // peaks of `obj` and the norm of `sol` since the last recompute, whose rounding errors persist
    let mut sol_scale = 0.0_f64;
    let mut obj_scale = 0.0_f64;
    // the part of `sol_scale` that computing `sol` afresh can't remove
    let mut sol_floor = 0.0_f64;
    let mut recomputes = 0_usize;
    // constraints that follow from the active ones, so any violation is rounding error
    let mut implied: Vec<usize> = Vec::new();

    'solve: loop {
        // NOTE Here we store the left sides so that we can efficiently zero out active
        // constraints incase of numerical imprecision. To avoid this memoty we'd have to either
        // hash the indices (still extra  or suffer quadratic running time.

        // calculate the left sides C^T xv and store the result in sv
        dot_each(amat, &sol, sv);

        // force constraints in the active set, or implied by it, to hold exactly as a safeguard
        // against rounding errors.
        for &ind in iact.iter().chain(&implied) {
            sv[ind] = bvec[ind];
        }

        // Choose a violated constraint to add to the active set.
        // We choose the constraint with the largest violation.
        let sol_norm = norm(&sol);
        sol_scale = sol_scale.max(sol_norm);
        obj_scale = obj_scale.max(obj.abs());
        let iadd = most_violated(sv, bvec, nbv, meq, sol_scale);

        // when the largest `sol` was much larger than this one, recompute this one to check it to
        // its own rounding errors. Limiting how often ensures termination: after the last time, the
        // tolerance only grows, so each step corrects a real violation and raises the objective.
        let is_stale = sol_scale > STALE_RATIO * sol_norm.max(sol_floor)
            || obj_scale > STALE_RATIO * obj.abs()
            || obj.is_nan();
        if iadd == q && !(is_stale && recomputes < q) {
            break;
        }

        if !has_basis {
            init_basis(qmat, factorized, noise);
            has_basis = true;
        } else if is_behind {
            let last = iact.len() - 1;
            dv[last] = qr_insert(
                &mut dv[last..],
                zv,
                &mut qmat[last * n..],
                &mut noise[last..],
            );
            let start = last * (last + 1) / 2;
            rmat[start..=start + last].clone_from_slice(&dv[..=last]);
            is_behind = false;
        }

        if iadd == q {
            recomputes += 1;
            (obj, sol_floor) = recompute(
                qmat,
                noise,
                rmat,
                cvec,
                bvec,
                (meq, &iact),
                dv,
                &mut sol,
                &mut uv[..iact.len()],
            );
            sol_scale = sol_floor;
            obj_scale = 0.0;
            implied.clear();
            continue 'solve;
        }

        let aadd = &amat[iadd * n..(iadd + 1) * n];
        let mut slack = bvec[iadd] - sv[iadd];
        let mut u = 0.0;
        let reverse_step = slack > 0.0;

        // Set dv = J^T n, where n is the column of C corresponding to the constraint
        // that we are adding to the active set.
        dot_each(qmat, aadd, dv);

        // set zv = J_2 d_2, (the negative of) the step direction for the primal variable xv
        zv.fill(0.0);
        add_rows(&dv[iact.len()..], &qmat[iact.len() * n..], zv);

        let mut dropped = false;
        let mut idel: usize; // the constraint to remove from the active set
        while {
            // Set rv = R^-1 d_1. This is (the negative of) the step direction for the dual variable uv.
            let rv = &mut rv_mem[..iact.len()];
            rv.clone_from_slice(&dv[..iact.len()]);
            packed_solve(rmat, rv);

            // Find the largest step length t1 before dual feasibility is violated.
            // Store in idel the index of the constraint to remove from the active set, if we get
            // that far.
            idel = r;
            let mut t1 = f64::INFINITY;
            for (i, ((uvi, rvi), act)) in uv.iter().zip(rv.iter()).zip(iact.iter()).enumerate() {
                if act >= &meq && ((!reverse_step && *rvi > 0.0) || (reverse_step && *rvi < 0.0)) {
                    let temp = uvi / rvi.abs();
                    if temp < t1 {
                        t1 = temp;
                        idel = i;
                    }
                }
            }

            // Find the step length t2 to bring the slack variable to zero for the constraint we
            // are adding to the active set.
            // Store in ztn the rate at which the slack variable is increased. This is used to
            // update the objective value below.
            // The step is zero when the constraint depends on the active ones: d_2 is negligible
            // next to d and within the rounding errors of J_2. Without a J_2 it always does, which
            // these comparisons miss if they overflow.
            let (fixed_dv, free_dv) = dv.split_at(iact.len());
            let free = dot(free_dv, free_dv);
            let (ztn, t2) = if iact.len() == n
                || (free <= f64::EPSILON * (free + dot(fixed_dv, fixed_dv))
                    && free
                        <= (ROUNDING_TOL * nbv[iadd]).powi(2)
                            * noise[iact.len()..].iter().sum::<f64>())
            {
                (0.0, f64::INFINITY)
            } else {
                let temp_ztn = dot(zv, aadd);
                (temp_ztn, slack.abs() / temp_ztn)
            };
            // a multiple this small is rounding error, and dropping its constraint would not help
            if t2 == f64::INFINITY
                && !dropped
                && idel < iact.len()
                && rv[idel].abs() * nbv[iact[idel]] <= ROUNDING_TOL * nbv[iadd]
            {
                t1 = f64::INFINITY;
            }
            if t1 == f64::INFINITY && t2 == f64::INFINITY {
                // the constraint's left side is the sum of the active ones' times rv, so the right
                // sides alone tell whether it contradicts them.
                let mut gap = bvec[iadd];
                // applying the tolerance to each term first keeps large ones from overflowing
                let mut gap_tol = ROUNDING_TOL * gap.abs() + ROUNDING_TOL * nbv[iadd] * sol_scale;
                for (rvi, &act) in rv.iter().zip(&iact) {
                    gap -= rvi * bvec[act];
                    gap_tol += ROUNDING_TOL * rvi.abs() * (bvec[act].abs() + nbv[act] * sol_scale);
                }
                let violation = if reverse_step { gap } else { -gap };
                let contradicts = dropped
                    || violation > gap_tol && {
                        // rounding errors in rv leave a difference from that sum, which moves the
                        // gap by up to its size times the solution, or is too large to trust either
                        zv.clone_from_slice(aadd);
                        for (rvi, act) in rv.iter().zip(&iact) {
                            axpy(-rvi, &amat[act * n..(act + 1) * n], zv);
                        }
                        let difference = norm(zv);
                        difference > f64::EPSILON.sqrt() * nbv[iadd]
                            || violation > gap_tol + difference * norm(&sol)
                    };
                if contradicts {
                    return Err(Error::Infeasible);
                }
                implied.push(iadd);
                continue 'solve;
            }

            // We will take a full step if t2 <= t1.
            let partial_step = t2 > t1;
            let step_length = if partial_step { t1 } else { t2 };
            let step = if reverse_step {
                -step_length
            } else {
                step_length
            };

            // NOTE executing the next two steps only matters if t2 < inf, but the code is cleaner
            // without the check and doesn't run any slower

            // Update primal variable
            axpy(-step, zv, &mut sol);
            // Update objective value
            obj += step * ztn * (step / 2.0 + u);

            // Update dual variable
            axpy(-step, rv, &mut uv[..iact.len()]);
            u += step;

            partial_step
        } {
            // Remove constraint idel from the active set.
            qr_delete(iact.len(), idel + 1, qmat, rmat, dv, noise);
            dropped = true;
            // NOTE for some reason swap_remove doesn't perform better
            uv.copy_within(idel + 1..iact.len(), idel);
            iact.remove(idel);

            // that moved one row into J_2, which adds its part to the step
            let freed = iact.len();
            axpy(dv[freed], &qmat[freed * n..(freed + 1) * n], zv);

            // NOTE we only need to execute this if t2 < inf but executing it doesn't actually take
            // any more time, and the code is simpler

            // We took a step in primal space, but only took a partial step.
            // So we need to update the slack variable that we are currently bringing to zero.
            slack = bvec[iadd] - dot(&sol, aadd);
        }

        // every other pass of either loop drops a constraint, adds to `implied` or recomputes, and
        // those run out unless constraints are added, so this bounds the whole solve.
        if iter == max_iter {
            return Err(Error::IterationLimit);
        }

        // Add constraint iadd to the active set.
        iter += 1;
        implied.clear();
        uv[iact.len()] = u;
        iact.push(iadd);
        is_behind = true;
    }

    // copy into lagrangian
    let mut lagr = vec![0.0; q];
    for (act, &mut uvi) in iact.iter().copied().zip(uv) {
        // rounding can leave an inequality multiplier slightly negative
        lagr[act] = if act < meq { uvi } else { uvi.max(0.0) };
    }

    Ok(Solution {
        obj,
        sol,
        lagr,
        iact,
        iter,
    })
}

#[cfg(test)]
#[allow(
    clippy::unreadable_literal,
    clippy::many_single_char_names,
    clippy::needless_pass_by_value,
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::implicit_clone
)]
mod tests {
    use super::{
        Error, Solution, add_rows, axpy, cholesky, dot, dot_each, is_matrix_size, norm, qr_delete,
        qr_insert, solve_qp, triangular_invert,
    };
    use approx::assert_relative_eq;

    #[test]
    fn qr_delete_skips_zero_subdiagonal() {
        // Degenerate case: the element qr_delete would rotate to zero is already zero,
        // so the inner loop hits the early-continue branch.
        let mut qmat = [1.0, 0.0, 0.0, 1.0];
        let mut rmat = [0.0, 1.0, 0.0];
        qr_delete(2, 0, &mut qmat, &mut rmat, &mut [1.0, 1.0], &mut [1.0, 1.0]);
    }

    fn assert_slices_eq(actual: &[f64], expected: &[f64]) {
        assert_eq!(actual.len(), expected.len());
        for (a, e) in actual.iter().zip(expected) {
            assert_relative_eq!(a, e, epsilon = 1e-6);
        }
    }

    fn verify_solution(
        res: &Solution,
        obj: f64,
        sol: Vec<f64>,
        lagr: Vec<f64>,
        mut iact: Vec<usize>,
        iter: usize,
    ) {
        assert_relative_eq!(res.obj, obj, epsilon = 1e-6);
        assert_slices_eq(&res.sol, &sol);
        assert_slices_eq(&res.lagr, &lagr);
        let mut res_iact = res.iact.to_owned();
        res_iact.sort_unstable();
        iact.sort_unstable();
        assert_eq!(res_iact, iact);
        assert_eq!(res.iter, iter);
    }

    /// check that `Q x + c + A' lagr = 0`, and that inequality multipliers are nonnegative
    fn verify_stationarity(res: &Solution, qmat: &[f64], cvec: &[f64], amat: &[f64], meq: usize) {
        let n = cvec.len();
        let mut residual = cvec.to_owned();
        let mut scale: Vec<f64> = cvec.iter().map(|val| val.abs()).collect();
        // Q is symmetric, so its rows are also its columns
        let rows = qmat.chunks_exact(n).chain(amat.chunks_exact(n));
        for (row, &mult) in rows.zip(res.sol.iter().chain(&res.lagr)) {
            axpy(mult, row, &mut residual);
            let magnitudes: Vec<f64> = row.iter().map(|val| val.abs()).collect();
            axpy(mult.abs(), &magnitudes, &mut scale);
        }
        let tol = 1e-12 * scale.into_iter().fold(0.0, f64::max);
        assert!(
            residual.iter().all(|val| val.abs() <= tol),
            "residual {residual:?} exceeds {tol}"
        );
        assert!(res.lagr[meq..].iter().all(|&val| val >= 0.0));
    }

    #[test]
    fn it_works_on_one() {
        let q = [
            1., 0., 0., //
            0., 1., 0., //
            0., 0., 1., //
        ];
        let c = [0., -5., 0.];
        let a = [
            4., 3., 0., //
            -2., -1., 0., //
            0., 2., -1., //
        ];
        let b = [8., -2., 0.];
        let res = solve_qp(&mut q.clone(), &c, &a, &b, 0, false, None).unwrap();
        verify_stationarity(&res, &q, &c, &a, 0);
        verify_solution(
            &res,
            -2.38095238095238,
            vec![0.476190476190476, 1.04761904761905, 2.0952380952381],
            vec![0., 0.238095238095238, 2.0952380952381],
            vec![1, 2],
            2,
        );
    }

    #[test]
    fn it_works_on_two() {
        let q = [
            0.0004523032,
            0.000509733,
            0.0005724848,
            0.0005049878,
            -0.00001126059,
            0.0001955939,
            0.0003306526,
            0.000509733,
            0.0006951339,
            0.0006417501,
            0.0006697231,
            -0.000001935067,
            0.0002421462,
            0.0003854708,
            0.0005724848,
            0.0006417501,
            0.0008401752,
            0.0006540224,
            -0.00001253942,
            0.0002540068,
            0.0004705115,
            0.0005049878,
            0.0006697231,
            0.0006540224,
            0.0008528426,
            0.00001678568,
            0.0002643017,
            0.0003590997,
            -0.00001126059,
            -0.000001935067,
            -0.00001253942,
            0.00001678568,
            0.0000602922,
            0.00002831196,
            -0.00002742019,
            0.0001955939,
            0.0002421462,
            0.0002540068,
            0.0002643017,
            0.00002831196,
            0.0001417604,
            0.0001441332,
            0.0003306526,
            0.0003854708,
            0.0004705115,
            0.0003590997,
            -0.00002742019,
            0.0001441332,
            0.002275453,
        ];
        let c = [
            -0.00006712571,
            -0.0000422238,
            -0.00007134523,
            -0.00002902528,
            -0.00002797279,
            -0.00004038785,
            -0.00004581844,
        ];
        let a = [
            1., 1., 1., 1., 1., 1., 1., //
            -1., 0., 0., 0., 0., 0., 0., //
            0., -1., 0., 0., 0., 0., 0., //
            0., 0., -1., 0., 0., 0., 0., //
            0., 0., 0., -1., 0., 0., 0., //
            0., 0., 0., 0., -1., 0., 0., //
            0., 0., 0., 0., 0., -1., 0., //
            0., 0., 0., 0., 0., 0., -1., //
            1., 0., 0., 0., 0., 0., 0., //
            0., 1., 0., 0., 0., 0., 0., //
            0., 0., 1., 0., 0., 0., 0., //
            0., 0., 0., 1., 0., 0., 0., //
            0., 0., 0., 0., 1., 0., 0., //
            0., 0., 0., 0., 0., 1., 0., //
            0., 0., 0., 0., 0., 0., 1., //
        ];
        let b = [
            1., 0., 0., 0., 0., 0., 0., 0., 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5,
        ];
        let res = solve_qp(&mut q.clone(), &c, &a, &b, 1, false, None).unwrap();
        verify_stationarity(&res, &q, &c, &a, 1);
        verify_solution(
            &res,
            -2.88432729012647e-6,
            vec![
                0.0904705192225456,
                0.,
                0.,
                0.,
                0.5,
                0.40008532705569,
                0.00944415372176443,
            ],
            vec![
                -4.95410837845179e-5,
                0.,
                5.3902979003092e-5,
                3.07049499047245e-5,
                8.46476095366474e-5,
                0.,
                0.,
                0.,
                0.,
                0.,
                0.,
                0.,
                3.73182859218225e-5,
                0.,
                0.,
            ],
            vec![0, 2, 3, 4, 12],
            6,
        );
    }

    #[test]
    fn it_works_on_two_factorized() {
        let mut q = [
            47.020275545798654,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            -102.58810490189579,
            91.02986883145324,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            -120.75917430108004,
            2.6404344059002356,
            93.0572207588979,
            0.0,
            0.0,
            0.0,
            0.0,
            1.5558516312248016,
            -58.905941717492986,
            -10.778525176969659,
            70.2851188646282,
            0.0,
            0.0,
            0.0,
            19.310094620296482,
            -0.8579437739207997,
            -0.30003501316972114,
            -13.136491216427537,
            132.42308366971724,
            0.0,
            0.0,
            -38.15757340089673,
            -11.439622545483955,
            -6.707146720447394,
            -13.934623557372694,
            -84.27712229143113,
            168.80633800351532,
            0.0,
            1.8570104614383582,
            -5.010863752334357,
            -10.434912920178098,
            2.9218242844540985,
            9.962345883650197,
            -5.4978393185935435,
            22.380407666506038,
        ];
        let c = [
            -0.00006712571,
            -0.0000422238,
            -0.00007134523,
            -0.00002902528,
            -0.00002797279,
            -0.00004038785,
            -0.00004581844,
        ];
        let a = [
            1., 1., 1., 1., 1., 1., 1., //
            -1., 0., 0., 0., 0., 0., 0., //
            0., -1., 0., 0., 0., 0., 0., //
            0., 0., -1., 0., 0., 0., 0., //
            0., 0., 0., -1., 0., 0., 0., //
            0., 0., 0., 0., -1., 0., 0., //
            0., 0., 0., 0., 0., -1., 0., //
            0., 0., 0., 0., 0., 0., -1., //
            1., 0., 0., 0., 0., 0., 0., //
            0., 1., 0., 0., 0., 0., 0., //
            0., 0., 1., 0., 0., 0., 0., //
            0., 0., 0., 1., 0., 0., 0., //
            0., 0., 0., 0., 1., 0., 0., //
            0., 0., 0., 0., 0., 1., 0., //
            0., 0., 0., 0., 0., 0., 1., //
        ];
        let b = [
            1., 0., 0., 0., 0., 0., 0., 0., 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5,
        ];
        let mut chol = q;
        let res = solve_qp(&mut q, &c, &a, &b, 1, true, None).unwrap();
        triangular_invert(&mut chol, 7);
        let qmat: Vec<f64> = chol
            .chunks_exact(7)
            .flat_map(|left| chol.chunks_exact(7).map(|right| dot(left, right)))
            .collect();
        verify_stationarity(&res, &qmat, &c, &a, 1);
        verify_solution(
            &res,
            -2.88432729012647e-6,
            vec![
                0.0904705192225456,
                0.,
                0.,
                0.,
                0.5,
                0.40008532705569,
                0.00944415372176443,
            ],
            vec![
                -4.95410837845179e-5,
                0.,
                5.3902979003092e-5,
                3.07049499047245e-5,
                8.46476095366474e-5,
                0.,
                0.,
                0.,
                0.,
                0.,
                0.,
                0.,
                3.73182859218225e-5,
                0.,
                0.,
            ],
            vec![0, 2, 3, 4, 12],
            6,
        );
    }

    #[test]
    fn it_works_on_three() {
        let q = [
            2., 0., 0., 0., 0., 0., //
            0., 2., 0., 0., 0., 0., //
            0., 0., 2., 0., 0., 0., //
            0., 0., 0., 2., 0., 0., //
            0., 0., 0., 0., 2., 0., //
            0., 0., 0., 0., 0., 2., //
        ];
        let c = [10., 10., 30., 20., 30., 20.];
        let a = [
            -1., 0., 0., 0., 0., 0., //
            1., 0., 0., 0., 0., 0., //
            0., -1., -1., -1., 0., 0., //
            0., 1., 1., 1., 0., 0., //
            0., 0., 0., 0., -1., -1., //
            0., 0., 0., 0., 1., 1., //
            1., 1., 0., 0., 0., 0., //
            0., 0., 1., 0., 1., 0., //
            0., 0., 0., 1., 0., 1., //
            -1., 0., 0., 0., 0., 0., //
            0., -1., 0., 0., 0., 0., //
            0., 0., -1., 0., 0., 0., //
            0., 0., 0., -1., 0., 0., //
            0., 0., 0., 0., -1., 0., //
            0., 0., 0., 0., 0., -1., //
        ];
        let b = [
            -3.999, 4.001, -4.999, 5.001, -0.999, 1.001, 7.001, 1.001, 2.001, 0.001, 0.001, 0.001,
            0.001, 0.001, 0.001,
        ];
        let res = solve_qp(&mut q.clone(), &c, &a, &b, 0, false, None).unwrap();
        verify_stationarity(&res, &q, &c, &a, 0);
        verify_solution(
            &res,
            167.630019,
            vec![3.999, 3.002, 0.747, 1.25, 0.248, 0.751],
            vec![
                33.488, 0., 31.494, 0., 30.496, 0., 15.49, 0., 8.994, 0., 0., 0., 0., 0., 0.,
            ],
            vec![0, 2, 4, 6, 8],
            7,
        );
    }

    #[test]
    fn it_works_on_four_unconstrained() {
        let q = [
            13., 18., -6., //
            18., 27., -9., //
            -6., -9., 4., //
        ];
        let c = [4., 0., 100.];
        let res = solve_qp(&mut q.clone(), &c, &[], &[], 0, false, None).unwrap();
        verify_stationarity(&res, &q, &c, &[], 0);
        verify_solution(
            &res,
            -5008.,
            vec![-4., -30.6666666666666, -100.],
            vec![],
            vec![],
            0,
        );
    }

    #[test]
    fn it_works_on_four() {
        let q = [
            13., 18., -6., //
            18., 27., -9., //
            -6., -9., 4., //
        ];
        let c = [4., 0., 100.];
        let a = [0., 0., 1.];
        let b = [25.];
        let res = solve_qp(&mut q.clone(), &c, &a, &b, 1, false, None).unwrap();
        verify_stationarity(&res, &q, &c, &a, 1);
        verify_solution(&res, 2804.5, vec![-4., 11., 25.], vec![-125.], vec![0], 1);
    }

    #[test]
    fn it_works_on_five() {
        let q = [
            2., 0., 0., 0., 0., 0., //
            0., 2., 0., 0., 0., 0., //
            0., 0., 2., 0., 0., 0., //
            0., 0., 0., 2., 0., 0., //
            0., 0., 0., 0., 2., 0., //
            0., 0., 0., 0., 0., 2., //
        ];
        let c = [10., 10., 30., 20., 30., 20.];
        let a = [
            1., 0., 0., 0., 0., 0., //
            0., 1., 1., 1., 0., 0., //
            0., 0., 0., 0., 1., 1., //
            1., 1., 0., 0., 0., 0., //
            0., 0., 1., 0., 1., 0., //
            0., 0., 0., 1., 0., 1., //
            -1., 0., 0., 0., 0., 0., //
            0., -1., 0., 0., 0., 0., //
            0., 0., -1., 0., 0., 0., //
            0., 0., 0., -1., 0., 0., //
            0., 0., 0., 0., -1., 0., //
            0., 0., 0., 0., 0., -1., //
        ];
        let b = [4., 5., 1., 7.001, 1.001, 2.001, 0., 0., 0., 0., 0., 0.];
        let res = solve_qp(&mut q.clone(), &c, &a, &b, 3, false, None).unwrap();
        verify_stationarity(&res, &q, &c, &a, 3);
        verify_solution(
            &res,
            167.72550375,
            vec![4., 3.001, 0.74875, 1.25025, 0.24925, 0.75075],
            vec![
                -33.4955, -31.4975, -30.4985, 15.4955, 0., 8.997, 0., 0., 0., 0., 0., 0.,
            ],
            vec![0, 1, 2, 3, 5],
            7,
        );
    }

    #[test]
    fn it_works_on_six() {
        let q = [
            1., 0., 0., 0., 0., //
            0., 1., 0., 0., 0., //
            0., 0., 1., 0., 0., //
            0., 0., 0., 1., 0., //
            0., 0., 0., 0., 1., //
        ];
        let c = [5., 0.5, 0., -0.2, -2.];
        let a = [
            -1., 0., 0., 0., 0., //
            0., -1., 0., 0., 0., //
            0., 0., -1., 0., 0., //
            0., 0., 0., -1., 0., //
            0., 0., 0., 0., -1., //
            1., 0., 0., 0., 0., //
            0., 1., 0., 0., 0., //
            0., 0., 1., 0., 0., //
            0., 0., 0., 1., 0., //
            0., 0., 0., 0., 1., //
        ];
        let b = [1., 1., 1., 1., 1., 1., 1., 1., 1., 1.];
        let res = solve_qp(&mut q.clone(), &c, &a, &b, 0, false, None).unwrap();
        verify_stationarity(&res, &q, &c, &a, 0);
        verify_solution(
            &res,
            -6.145,
            vec![-1., -0.5, 0., 0.2, 1.],
            vec![4., 0., 0., 0., 0., 0., 0., 0., 0., 1.],
            vec![0, 9],
            2,
        );
    }

    #[test]
    fn it_works_on_seven() {
        let q = [
            1., 0., 0., 0., 0., //
            0., 1., 0., 0., 0., //
            0., 0., 1., 0., 0., //
            0., 0., 0., 1., 0., //
            0., 0., 0., 0., 1., //
        ];
        let c = [
            -0.73727161,
            -0.75526241,
            -0.04741426,
            0.11260887,
            0.11260887,
        ];
        let a = [
            3.6, -3.4, -3.8, 1.6, 1.6, //
            0., -1.9, -1.7, -4., -4., //
            -9.72, -8.67, 0., 0., 0., //
        ];
        let b = [1.02, 0.03, 0.081];
        let res = solve_qp(&mut q.clone(), &c, &a, &b, 3, false, None).unwrap();
        verify_stationarity(&res, &q, &c, &a, 3);
        verify_solution(
            &res,
            0.0393038880729888,
            vec![0.07313507, -0.09133482, -0.08677699, 0.03638213, 0.03638213],
            vec![-0.0440876, 0.01961271, -0.08465554],
            vec![0, 1, 2],
            3,
        );
    }

    #[test]
    fn it_works_on_generated() {
        let m = 10_usize;
        let n = 2 * m; // enforce even
        let n2 = n * n;
        let mut q = vec![0.0; n2];
        for i in (0..n2).step_by(n + 1) {
            q[i] = 1.0;
        }
        let c = vec![0.0; n];
        let mut a = vec![0.0; n2 + n];
        for i in (0..n2).step_by(n + 1) {
            a[i] = -1.0;
        }
        for i in (0..n).step_by(2) {
            a[n2 + i] = -1.0 + i as f64 * 1e-6;
        }
        for i in (1..n).step_by(2) {
            a[n2 + i] = 1.0 + i as f64 * 1e-6;
        }
        let mut b = vec![-1.0; n + 1];
        b[n] = -1.01;

        let res = solve_qp(&mut q.clone(), &c, &a, &b, 0, false, None).unwrap();
        verify_stationarity(&res, &q, &c, &a, 0);
        assert!(res.obj > m as f64);
        assert_eq!(res.iact.len(), m + 1);
        assert_eq!(res.iter, n + 1);
    }

    #[test]
    fn it_works_for_barbiggs() {
        let q = [
            0.00005, 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., //
            0., 0.00005, 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., //
            0., 0., 0.000075, 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., //
            0., 0., 0., 0.00005, 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., //
            0., 0., 0., 0., 0.00005, 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., //
            0., 0., 0., 0., 0., 0.000075, 0., 0., 0., 0., 0., 0., 0., 0., 0., //
            0., 0., 0., 0., 0., 0., 0.00005, 0., 0., 0., 0., 0., 0., 0., 0., //
            0., 0., 0., 0., 0., 0., 0., 0.00005, 0., 0., 0., 0., 0., 0., 0., //
            0., 0., 0., 0., 0., 0., 0., 0., 0.000075, 0., 0., 0., 0., 0., 0., //
            0., 0., 0., 0., 0., 0., 0., 0., 0., 0.00005, 0., 0., 0., 0., 0., //
            0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.00005, 0., 0., 0., 0., //
            0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.000075, 0., 0., 0., //
            0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.00005, 0., 0., //
            0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.00005, 0., //
            0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.000075, //
        ];
        let c = [
            2.3, 1.7, 2.2, 2.3, 1.7, 2.2, 2.3, 1.7, 2.2, 2.3, 1.7, 2.2, 2.3, 1.7, 2.2,
        ];
        let a = [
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
        let b = [
            7., 7., 7., 6., 7., 6., 7., 7., 7., 6., 7., 6., 7., 7., 7., 6., 7., 6., 7., 7., 7., 6.,
            7., 6., -60., -50., -70., -85., -100., -8., -43., -3., 0., 0., 0., 0., 0., 0., 0., 0.,
            0., 0., 0., 0., 21., 57., 16., 90., 120., 60., 90., 120., 60., 90., 120., 60., 90.,
            120., 60.,
        ];
        let res = solve_qp(&mut q.clone(), &c, &a, &b, 0, false, None).unwrap();
        verify_stationarity(&res, &q, &c, &a, 0);
        verify_solution(
            &res,
            663.2301125,
            vec![
                8., 49., 3., 1., 56., 0., 1., 63., 6., 3., 70., 12., 5., 77., 18.,
            ],
            vec![
                2.30005, 0., 0., 0., 0.08715, 0., 0., 0., 0., 0., 1.78995, 0.29775, 0., 0., 0., 0.,
                1.19305, 0.19815, 0., 0., 0., 0., 0.5964, 0.0989, 1.6153, 0., 2.30005, 2.30015,
                2.30025, 2.98515, 0., 0.584925, 0., 0., 1.90225, 0., 0., 0., 0., 0., 0., 0., 0.,
                0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.,
            ],
            vec![0, 4, 10, 11, 16, 17, 22, 23, 24, 26, 27, 28, 29, 31, 34],
            29,
        );
    }

    #[test]
    fn it_errors_for_invalid_q_size() {
        let err = solve_qp(&mut [1., 0., 0.], &[0., 5.], &[], &[], 0, false, None).unwrap_err();
        assert_eq!(err, Error::InvalidQSize);
        assert_eq!(err.to_string(), "qmat was not appropriate size given cvec");
    }

    #[test]
    fn it_errors_for_invalid_c_size() {
        let err =
            solve_qp(&mut [1., 0., 0., 1.], &[0., 5.], &[0.], &[], 0, false, None).unwrap_err();
        assert_eq!(err, Error::InvalidASize);
        assert_eq!(
            err.to_string(),
            "amat was not appropriate size given cvec and bvec"
        );
    }

    #[test]
    fn matrix_sizes_that_overflow_do_not_match() {
        assert!(is_matrix_size(6, 2, 3));
        assert!(!is_matrix_size(5, 2, 3));
        // the product wraps to zero
        let half = 1 << (usize::BITS / 2);
        assert!(!is_matrix_size(0, half, half));
    }

    #[test]
    fn it_errors_for_non_positive_definite_q() {
        let err = solve_qp(&mut [-1.], &[0.], &[], &[], 0, false, None).unwrap_err();
        assert_eq!(err, Error::NotPositiveDefinite);
        assert_eq!(err.to_string(), "matrix not positive definite");
    }

    #[test]
    fn it_errors_for_invalid_constraints() {
        let err = solve_qp(&mut [1.], &[0.], &[-1., 1.], &[-1., -1.], 0, false, None).unwrap_err();
        assert_eq!(err, Error::Infeasible);
        assert_eq!(err.to_string(), "optimization is infeasible");
    }

    // an absolute tolerance calls these infeasible
    #[test]
    fn it_works_at_any_scale_of_q() {
        for scale in [1e-12, 1e-6, 1., 1e6, 1e12] {
            let q = [scale, 0., 0., scale];
            let res = solve_qp(
                &mut q.clone(),
                &[0., 0.],
                &[-1., 0.],
                &[-1.],
                0,
                false,
                None,
            )
            .unwrap();
            verify_stationarity(&res, &q, &[0., 0.], &[-1., 0.], 0);
            assert_slices_eq(&res.sol, &[1., 0.]);
            assert!(approx::relative_eq!(res.obj, scale / 2., epsilon = 0.0));
            assert_eq!(res.iact, [0]);

            // x + y <= -1 and x + y >= 1
            let mut q = [scale, 0., 0., 3. * scale];
            let a = [1., 1., -1., -1.];
            let err = solve_qp(&mut q, &[0., 0.], &a, &[-1., -1.], 0, false, None).unwrap_err();
            assert_eq!(err, Error::Infeasible);
        }
    }

    // rounding leaves the repeated constraint violated by more than machine epsilon
    #[test]
    fn it_works_with_repeated_constraints() {
        let a = [2., 1., 2., 1.];
        let b = [-1e6 / 3., -1e6 / 3.];
        let q = [5., 1., 1., 3.];
        for meq in 0..=2 {
            let res = solve_qp(&mut q.clone(), &[7., 11.], &a, &b, meq, false, None).unwrap();
            verify_stationarity(&res, &q, &[7., 11.], &a, meq);
            let lhs = 2. * res.sol[0] + res.sol[1];
            assert!(approx::relative_eq!(lhs, b[0], max_relative = 1e-12));
        }
        let res = solve_qp(&mut [5.], &[0.], &[2., 2.], &[-1e6, -1e6], 1, false, None).unwrap();
        verify_stationarity(&res, &[5.], &[0.], &[2., 2.], 1);
        assert_slices_eq(&res.sol, &[-5e5]);
    }

    // later values carry the rounding errors of the unconstrained minimum until they're recomputed
    #[test]
    fn it_works_far_from_the_unconstrained_minimum() {
        let lower = [1., 0., 0., -1.];
        let equal = [1., 0., 0., 1.];
        for (curvature, cost, a, b, meq, expected) in [
            (1e-8, -100., lower, [1., -0.002], 0, 0.002),
            (1e-12, -1., lower, [1., -0.1], 0, 0.1),
            (1e-8, -1e4, equal, [1., 0.2], 2, 0.2),
        ] {
            let q = [curvature, 0., 0., 1.];
            let c = [cost, 0.];
            let res = solve_qp(&mut q.clone(), &c, &a, &b, meq, false, None).unwrap();
            verify_stationarity(&res, &q, &c, &a, meq);
            for (&actual, value) in res.sol.iter().zip([1., expected]) {
                assert_relative_eq!(actual, value, max_relative = 1e-12);
            }
            let obj = curvature / 2. + cost + expected * expected / 2.;
            assert_relative_eq!(res.obj, obj, max_relative = 1e-12);
        }

        // x <= 1, y >= 0.1 and y <= -0.1
        let a = [1., 0., 0., -1., 0., 1.];
        let b = [1., -0.1, -0.1];
        let err =
            solve_qp(&mut [1e-12, 0., 0., 1.], &[-1., 0.], &a, &b, 0, false, None).unwrap_err();
        assert_eq!(err, Error::Infeasible);
    }

    #[test]
    fn it_recomputes_canceled_values() {
        let res = solve_qp(&mut [1e-8], &[-100.], &[1.], &[0.1], 0, false, None).unwrap();
        assert_relative_eq!(res.sol[0], 0.1, max_relative = 1e-12);
        assert_relative_eq!(res.obj, -10., max_relative = 1e-10);
        assert_relative_eq!(res.lagr[0], 100. - 1e-9, max_relative = 1e-14);
    }

    #[test]
    fn it_works_when_squares_overflow() {
        let res = solve_qp(&mut [1.], &[-1e200], &[1.], &[1.], 0, false, None).unwrap();
        assert_relative_eq!(res.sol[0], 1., max_relative = 1e-12);
        assert_relative_eq!(res.obj, -1e200, max_relative = 1e-12);
        assert_relative_eq!(res.lagr[0], 1e200, max_relative = 1e-12);
    }

    #[test]
    fn norm_works_when_squares_overflow_or_underflow() {
        for scale in [0., 1e-200, 1., 1e200] {
            let size = norm(&[3. * scale, -4. * scale]);
            assert_relative_eq!(size, 5. * scale, epsilon = 0., max_relative = 1e-15);
        }
        assert_eq!(norm(&[f64::INFINITY, 1.]), f64::INFINITY);
    }

    // the first constraint only holds at 1e-308, and the others at 1.5
    #[test]
    fn it_errors_for_contradicting_constraints_when_squares_overflow() {
        let (a, b) = ([1e308, 1., -1.], [1., 1.5, -1.5]);
        let err = solve_qp(&mut [1.8], &[0.5], &a, &b, 3, false, None).unwrap_err();
        assert_eq!(err, Error::Infeasible);
    }

    // the second constraint looks dependent on the first next to the largest terms, but isn't
    #[test]
    fn it_works_with_nearly_dependent_constraints() {
        for (q, a, b) in [
            ([1e-10, 0., 0., 1e6], [1., 0., 1., 1.], [10., 9.]),
            ([1e-16, 0., 0., 1.], [1., 0., 1., 1.], [10., 9.]),
            ([1., 0., 0., 1.], [1., 0., 1., 1e-8], [10., 9.99999999]),
        ] {
            let res = solve_qp(&mut q.clone(), &[0., 0.], &a, &b, 1, false, None).unwrap();
            verify_stationarity(&res, &q, &[0., 0.], &a, 1);
            assert_slices_eq(&res.sol, &[10., -1.]);
        }
    }

    // the third constraint is 1e6 times the difference of the first two, magnifying rounding errors
    #[test]
    fn it_works_with_implied_constraints() {
        let q = [1., 0., 0., 1.];
        let a = [1., 0., 1., 1e-6, 0., 1.];
        let b = [1. / 3., 1. / 3. + 0.7e-6, 0.7];
        let res = solve_qp(&mut q.clone(), &[0., 0.], &a, &b, 2, false, None).unwrap();
        verify_stationarity(&res, &q, &[0., 0.], &a, 2);
        assert_slices_eq(&res.sol, &[1. / 3., 0.7]);

        for (b, meq) in [([1. / 3., 1. / 3. + 0.7e-6, 0.71], 3), ([1., 1., -1e-3], 2)] {
            let err = solve_qp(&mut q.clone(), &[0., 0.], &a, &b, meq, false, None).unwrap_err();
            assert_eq!(err, Error::Infeasible);
        }
    }

    // equalities fix an inequality at its bound, but rounding obscures how it depends on them. In
    // the second case one multiple is only rounding.
    #[test]
    fn it_works_with_implied_constraints_and_a_wide_range_of_q() {
        let check = |diagonal: &[f64], c: &[f64], a: &[f64], b: &[f64], meq, expected: &[f64]| {
            let mut q = vec![0.; c.len() * c.len()];
            for (val, &curvature) in q.iter_mut().step_by(c.len() + 1).zip(diagonal) {
                *val = curvature;
            }
            let res = solve_qp(&mut q, c, a, b, meq, false, None).unwrap();
            for (&actual, &value) in res.sol.iter().zip(expected) {
                assert_relative_eq!(actual, value, epsilon = 1e-9);
            }
        };

        let a = [
            -0.4, 0.3, 0., //
            -0.2, 0., 0., //
            0., 0.4, -0.7, //
            0., 0., -0.6, //
            0., -1., 0.4, //
            2., 0., 1., //
        ];
        let b = [0.4, 0.2, 1.4, 1.2, 0., -3.95];
        check(&[1e6, 1e-5, 1e5], &[0., 1., 0.], &a, &b, 3, &[-1., 0., -2.]);

        let q = [70., 1e-5, 0.005, 5e5, 2., 0.5];
        let c = [0., 0., 0., 0., -60., -82.];
        let a = [
            1.4, 0., 0., -1., 0., 0., //
            0., 0., 0.5, 0., 0., 0., //
            0., 0., 0., 0.2, 0., 2., //
            0., -2., 0., 0., 0., 0.5, //
            1., 0., -2., 0., 0., 0., //
            0., -1., 0., 0., 1., -2., //
            0., 0., 0., -0.6, 0., -0.8, //
            0., 0., 0., 0., 1., 0., //
            0., 1., 0., 3., 0., 0., //
        ];
        let b = [-2., 0., 2.4, 0.5, 0., -1.4, -1.8, 3., 6.];
        check(&q, &c, &a, &b, 5, &[0., 0., 0., 2., 0.6, 1.]);
    }

    /// make the `n` by `n` matrix with `value(row, col)` for elements
    fn matrix(n: usize, value: impl Fn(usize, usize) -> f64) -> Vec<f64> {
        (0..n * n).map(|ind| value(ind / n, ind % n)).collect()
    }

    // the sizes cover every number of rows left over from working on several at once
    #[test]
    fn inverse_factor_is_accurate_at_every_size() {
        for n in 1..=20 {
            let q = matrix(n, |row, col| {
                f64::from(u8::from(row == col)) + 1. / (1 + row + col) as f64
            });
            let mut inverse = q.clone();
            cholesky(&mut inverse, n).unwrap();
            triangular_invert(&mut inverse, n);
            // the rows J have J Q J' = I
            let below = |row: usize| &inverse[row * n..=row * n + row];
            let mut product = matrix(n, |_, _| 0.);
            for (ind, val) in product.iter_mut().enumerate() {
                let (left, right) = (below(ind / n), below(ind % n));
                *val = left
                    .iter()
                    .zip(q.chunks_exact(n))
                    .map(|(coef, row)| coef * dot(&row[..right.len()], right))
                    .sum();
            }
            assert_slices_eq(
                &product,
                &matrix(n, |row, col| f64::from(u8::from(row == col))),
            );

            // so x = -J' J c has Q x + c = 0
            let c: Vec<f64> = (0..n).map(|ind| ind as f64 - 3.).collect();
            for (mut input, factorized) in [(q.clone(), false), (inverse.clone(), true)] {
                let res = solve_qp(&mut input, &c, &[], &[], 0, factorized, None).unwrap();
                verify_stationarity(&res, &q, &c, &[], 0);
            }
        }
    }

    #[test]
    fn qr_insert_maps_the_constraint_to_the_first_row() {
        for n in 1..=9 {
            let mut mat = matrix(n, |row, col| {
                f64::from(u8::from(row == col)) + (row * col % 5) as f64 / 10.
            });
            let old = mat.clone();
            let constraint: Vec<f64> = (0..n).map(|ind| (ind * ind % 4) as f64 - 1.).collect();
            let mut dv = vec![0.; n];
            dot_each(&mat, &constraint, &mut dv);
            let mut zv = vec![0.; n];
            add_rows(&dv, &mat, &mut zv);

            let size = qr_insert(&mut dv, &mut zv, &mut mat, &mut vec![1.; n]);
            let mut mapped = vec![0.; n];
            dot_each(&mat, &constraint, &mut mapped);
            let mut expected = vec![0.; n];
            expected[0] = size;
            assert_slices_eq(&mapped, &expected);
            // an orthogonal transformation keeps the products of the columns
            let products = |mat: &[f64]| {
                matrix(n, |left, right| {
                    mat.chunks_exact(n).map(|row| row[left] * row[right]).sum()
                })
            };
            assert_slices_eq(&products(&mat), &products(&old));
        }
    }

    #[test]
    fn it_ignores_infinite_bounds_and_the_upper_triangle() {
        let q = [2., 1., 1., 2.];
        let c = [-6., -6.];
        let a = [1., 0., 0., 1.];
        let b = [f64::INFINITY, 1.];
        let mut lower = [2., f64::NAN, 1., 2.];
        let res = solve_qp(&mut lower, &c, &a, &b, 0, false, None).unwrap();
        verify_stationarity(&res, &q, &c, &a, 0);
        verify_solution(&res, -11.25, vec![2.5, 1.], vec![0., 1.5], vec![1], 1);

        let mut inverse = [1., f64::NAN, 0., 1.];
        let res = solve_qp(&mut inverse, &c, &a, &b, 0, true, None).unwrap();
        assert_slices_eq(&res.sol, &[6., 1.]);
    }

    #[test]
    fn it_treats_every_constraint_as_an_equality_for_large_meq() {
        let q = [1., 0., 0., 1.];
        let a = [1., 0., 0., 1.];
        let res = solve_qp(&mut q.clone(), &[0., 0.], &a, &[1., 2.], 5, false, None).unwrap();
        verify_stationarity(&res, &q, &[0., 0.], &a, 2);
        verify_solution(&res, 2.5, vec![1., 2.], vec![-1., -2.], vec![0, 1], 2);
    }

    #[test]
    fn it_works_without_variables() {
        let res = solve_qp(&mut [], &[], &[], &[0., 1.], 1, false, None).unwrap();
        verify_solution(&res, 0., vec![], vec![0., 0.], vec![], 0);
        for b in [[1., 0.], [0., -1.]] {
            let err = solve_qp(&mut [], &[], &[], &b, 1, false, None).unwrap_err();
            assert_eq!(err, Error::Infeasible);
        }
    }

    // Regression test for the reverse_step direction bug: when an equality constraint
    // enters with positive slack while inequalities are active, the t1 test must condition
    // on rv[i] < 0 (not > 0). Otherwise the solver truncates the step at a multiplier that
    // is increasing, removes that constraint from the active set with a nonzero multiplier,
    // and returns wrong Lagrange multipliers.
    //
    // Problem: minimize 1/2 (x^2 + y^2) subject to x + y = 1, x <= -1.
    // KKT solution at (-1, 2): lagr = [-2, 3].
    #[test]
    fn it_handles_reverse_step_with_active_inequality() {
        let q = [1., 0., 0., 1.];
        let c = [0., 0.];
        let a = [
            1., 1., //
            1., 0., //
        ];
        let b = [1., -1.];
        let res = solve_qp(&mut q.clone(), &c, &a, &b, 1, false, None).unwrap();
        verify_stationarity(&res, &q, &c, &a, 1);
        verify_solution(&res, 2.5, vec![-1., 2.], vec![-2., 3.], vec![0, 1], 2);
    }

    // the equalities are approached from opposite sides: Q x = [1, -4, -1] = -A' [-2, 3, 1]
    #[test]
    fn it_keeps_the_sign_of_equality_multipliers() {
        let q = [
            1., 0., 0., //
            0., 2., 0., //
            0., 0., 4., //
        ];
        let c = [0., 0., 0.];
        let a = [
            1., 0., 1., //
            0., 1., 1., //
            1., 1., 0., //
        ];
        let b = [0.75, -2.25, -1.];
        let res = solve_qp(&mut q.clone(), &c, &a, &b, 2, false, None).unwrap();
        verify_stationarity(&res, &q, &c, &a, 2);
        verify_solution(
            &res,
            4.625,
            vec![1., -2., -0.25],
            vec![-2., 3., 1.],
            vec![0, 1, 2],
            3,
        );
    }

    // Regression test for https://github.com/erikbrinkman/quadprog-rs/issues/1.
    // In 0.0.1 this input made the solver loop indefinitely.
    #[test]
    fn it_terminates_on_issue_1() {
        let mut qmat = [
            1e3, 0., 0., 0., 0., //
            -1e2, 1e2, 0., 0., 0., //
            1e1, -1e1, 1e-24, 0., 0., //
            1., -1e1, 1e-9, 1e-9, 0., //
            1e1, -1e1, 0., 1e-9, 2e-9, //
        ];
        let cvec = [-1e-6, -1e-5, -1e21, 1e21, -1e20];
        let amat = [
            0., 0., 0., -1., 0., //
            0., 0., 0., 0., -1., //
        ];
        let bvec = [-1e-18, -1e-18];

        let _ = solve_qp(&mut qmat, &cvec, &amat, &bvec, 0, true, None).unwrap();
    }

    // the squares of the large coefficients overflow
    #[test]
    fn it_errors_when_it_cycles() {
        let a = [-1., 1., -1e160, -1e160];
        let b = [1., 0., 3., -1e200];
        let err = solve_qp(&mut [3.], &[4.], &a, &b, 1, true, None).unwrap_err();
        assert_eq!(err, Error::IterationLimit);
        assert_eq!(err.to_string(), "reached the iteration limit");
    }

    #[test]
    fn it_stops_at_the_iteration_limit() {
        // x >= 1, y >= 2 and x + y >= 4
        let a = [-1., 0., 0., -1., -1., -1.];
        let b = [-1., -2., -4.];
        let solve = |c: &[f64], max_iter| {
            solve_qp(&mut [1., 0., 0., 1.], c, &a, &b, 0, false, Some(max_iter))
        };
        let needed = solve(&[0., 0.], usize::MAX).unwrap().iter;
        assert!(needed > 0);
        let res = solve(&[0., 0.], needed).unwrap();
        assert_slices_eq(&res.sol, &[2., 2.]);
        for max_iter in 0..needed {
            let err = solve(&[0., 0.], max_iter).unwrap_err();
            assert_eq!(err, Error::IterationLimit);
        }

        // the unconstrained optimum is feasible
        let res = solve(&[-3., -3.], 0).unwrap();
        assert_slices_eq(&res.sol, &[3., 3.]);
    }
}
