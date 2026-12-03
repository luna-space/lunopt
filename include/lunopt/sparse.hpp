// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
#pragma once
// The problem interface in its sparse form, the sparse SQP's (docs/algorithm.md sections 1 and 2): the dense form's
// unknowns and constraints (dense.hpp), an objective, the constraint functions g( z ) alone (the solver's trial points)
// and with their sparse Jacobian (its accepted points; the KKT system (7) is made of it and of W), and the Lagrangian's
// Hessian
//
//   W = sigma grad^2 f + sum_i y_i grad^2 g_i                                                                     (5)
//
// as a sparse matrix of which only the lower triangle is read. `sparse_by_ad` (ad.hpp) makes all of it from two
// functions generic over the scalar type, by dual numbers (dense inside, for small problems and tests); a large problem
// (a collocation) assembles its blocks itself.
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/SparseCore>

#include "lunopt/dense.hpp"
#include "lunopt/error.hpp"
#include "lunopt/sqp.hpp"

namespace lunopt
{

using SparseMatrix = Eigen::SparseMatrix< double >;

// g( z ) and J = dg / dz (m x n).
struct SparseEvaluation
{
    Eigen::VectorXd g;
    SparseMatrix jacobian;
};

using SparseValues = std::function< std::expected< Eigen::VectorXd, Error >( const Eigen::VectorXd& z ) >;
using SparseDerivatives = std::function< std::expected< SparseEvaluation, Error >( const Eigen::VectorXd& z ) >;
// (5) at z for the weights sigma (the objective's) and y (the constraints'): the lower triangle is read.
using SparseHessian = std::function< std::expected< SparseMatrix, Error >(
    const Eigen::VectorXd& z, double sigma, const Eigen::VectorXd& y ) >;
// f( z ) alone, for a problem whose objective costs less without its gradient (a gradient that comes with the
// constraints' whole Jacobian, as pygmo's): the trial points take it, and an accepted point its gradient as well.
using SparseObjectiveValue = std::function< std::expected< double, Error >( const Eigen::VectorXd& z ) >;
// A low-rank part of the Lagrangian's Hessian, W = hessian + u c u^T (u: n x r, c: r x r symmetric; r = 0: none), for a
// Hessian that is a sparse matrix and a few dense directions (a limited-memory quasi-Newton's compact form): the solver
// never forms u c u^T, it solves the KKT system (7) by the Sherman-Morrison-Woodbury formula on the sparse part's
// factor. NOLINTBEGIN(readability-redundant-member-init): explicit {} so that designated initialisers may omit them
struct LowRank
{
    Eigen::MatrixXd u{};
    Eigen::MatrixXd c{};
};
// NOLINTEND(readability-redundant-member-init)
// At z for the weights sigma and y, called right after `hessian` at the same arguments.
using SparseLowRank = std::function< std::expected< LowRank, Error >(
    const Eigen::VectorXd& z, double sigma, const Eigen::VectorXd& y ) >;

// The constraints' weights y the solver asks the Hessian (5) with at a new point (docs/algorithm.md section 7).
enum class HessianWeights : std::uint8_t
{
    Step,         // the multipliers of the QP (6) whose step led there
    LeastSquares, // the least-squares multipliers at the point, over the unknowns the QP's answer holds at no bound
};

// NOLINTBEGIN(readability-redundant-member-init): explicit {} so that designated initialisers may omit them
struct SparseProblem
{
    std::vector< Variable > variables{};
    std::vector< Constraint > constraints{};
    Objective objective{};
    SparseValues values{};
    SparseDerivatives derivatives{};
    SparseHessian hessian{};
    SparseObjectiveValue objective_value{}; // optional: else the trial points take `objective`, the gradient too
    SparseLowRank low_rank{};               // optional: W's low-rank part beside `hessian`
    // A Hessian that keeps what it was asked with (a quasi-Newton update of the Lagrangian's) wants LeastSquares.
    HessianWeights weights{ HessianWeights::Step };

    [[nodiscard]] std::size_t unknowns() const noexcept { return variables.size(); }
    [[nodiscard]] std::size_t equations() const noexcept { return constraints.size(); }
};
// NOLINTEND(readability-redundant-member-init)

} // namespace lunopt
