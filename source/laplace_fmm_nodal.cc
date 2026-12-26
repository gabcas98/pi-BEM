// ---------------------------------------------------------------------
//
// Copyright (C) 2026 by the pi-BEM authors.
//
// This file is part of the pi-BEM library.
//
// The pi-BEM is free software; you can use it, redistribute
// it, and/or modify it under the terms of the GNU Lesser General
// Public License version 2.1 as published by the Free Software Foundation.
// The full text of the license can be found in the file LICENSE at
// the top level of the pi-BEM distribution.
//
// ---------------------------------------------------------------------

// The evaluations of LaplaceFMM for sources that are linear in the values at
// the nodes of a mesh, for several vectors at once.

#include <deal.II/base/exceptions.h>
#include <deal.II/base/mpi.h>

#include <deal.II/lac/lapack_templates.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <numeric>
#include <set>

#if defined(__AVX__)
#  include <immintrin.h>
#endif

#include "../include/laplace_fmm.h"

using namespace dealii;
namespace LE = LaplaceExpansions;
namespace YE = YukawaExpansions;

namespace
{
  double
  seconds_since(const std::chrono::steady_clock::time_point &start)
  {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                         start)
      .count();
  }

  // C += A B for matrices stored by row: A m x k, B k x n
  void
  add_product(const unsigned int m,
              const unsigned int n,
              const unsigned int k,
              const double      *a,
              const double      *b,
              double            *c)
  {
    if (m == 0 || n == 0 || k == 0)
      return;
    // By column they are their transposes: C^T += B^T A^T
    const types::blas_int im = m, in = n, ik = k;
    const double          one = 1.;
    const char            op  = 'N';
    gemm(&op, &op, &in, &im, &ik, &one, b, &in, a, &ik, &one, c, &in);
  }

  // The coefficients of an expansion in the real basis of the translations,
  // scaled with the half side of its box, and the complex ones: see
  // LaplaceFMM::real_multipoles() and complex_locals().
  void
  to_real_multipole(const unsigned int         p,
                    const std::vector<double> &factors,
                    const double               half_side,
                    const LE::complex         *M,
                    double                    *real)
  {
    double scale = 1.;
    for (unsigned int n = 0; n <= p; ++n, scale /= half_side)
      {
        const unsigned int c  = LE::index(n, 0);
        real[YE::index(n, 0)] = scale * factors[c] * M[c].real();
        for (unsigned int m = 1; m <= n; ++m)
          {
            const double f              = scale * factors[c + m];
            real[YE::index(n, m)]       = f * M[c + m].real();
            real[YE::index(n, -int(m))] = -f * M[c + m].imag();
          }
      }
  }

  void
  to_complex_multipole(const unsigned int         p,
                       const std::vector<double> &factors,
                       const double               half_side,
                       const double              *real,
                       LE::complex               *M)
  {
    double scale = 1.;
    for (unsigned int n = 0; n <= p; ++n, scale /= half_side)
      {
        const unsigned int c = LE::index(n, 0);
        M[c]                 = real[YE::index(n, 0)] / (scale * factors[c]);
        for (unsigned int m = 1; m <= n; ++m)
          M[c + m] =
            LE::complex(real[YE::index(n, m)], -real[YE::index(n, -int(m))]) /
            (scale * factors[c + m]);
      }
  }

  void
  to_real_local(const unsigned int         p,
                const std::vector<double> &factors,
                const double               half_side,
                const LE::complex         *L,
                double                    *real)
  {
    double scale = 1. / half_side;
    for (unsigned int n = 0; n <= p; ++n, scale /= half_side)
      {
        const unsigned int c  = LE::index(n, 0);
        real[YE::index(n, 0)] = L[c].real() / (scale * factors[c]);
        for (unsigned int m = 1; m <= n; ++m)
          {
            const LE::complex value     = L[c + m] / (scale * factors[c + m]);
            real[YE::index(n, m)]       = value.real();
            real[YE::index(n, -int(m))] = value.imag();
          }
      }
  }

  void
  to_complex_local(const unsigned int         p,
                   const std::vector<double> &factors,
                   const double               half_side,
                   const double              *real,
                   LE::complex               *L)
  {
    double scale = 1. / half_side;
    for (unsigned int n = 0; n <= p; ++n, scale /= half_side)
      {
        const unsigned int c = LE::index(n, 0);
        L[c]                 = scale * factors[c] * real[YE::index(n, 0)];
        for (unsigned int m = 1; m <= n; ++m)
          L[c + m] =
            scale * factors[c + m] *
            LE::complex(real[YE::index(n, m)], real[YE::index(n, -int(m))]);
      }
  }

  // A register of the processor that this file is compiled for. It can be wider
  // than VectorizedArray, the one of the processor deal.II was compiled for,
  // often the oldest of its architecture.
  struct Lanes
  {
#if defined(__AVX512F__)
    static constexpr unsigned int n = 8;
#elif defined(__AVX__)
    static constexpr unsigned int n = 4;
#else
    static constexpr unsigned int n = 2;
#endif
    typedef double Register __attribute__((vector_size(n * sizeof(double))));

    Register data;

    Lanes() = default;

    Lanes(const Register &values)
      : data(values)
    {}

    Lanes(const double value)
      : data(value - Register{})
    {}

    void
    load(const double *values)
    {
      std::memcpy(&data, values, sizeof(data));
    }

    void
    store(double *values) const
    {
      std::memcpy(values, &data, sizeof(data));
    }

    Lanes &
    operator+=(const Lanes &other)
    {
      data += other.data;
      return *this;
    }

    friend Lanes
    operator*(const Lanes &a, const Lanes &b)
    {
      return a.data * b.data;
    }

    friend Lanes
    operator-(const Lanes &a, const Lanes &b)
    {
      return a.data - b.data;
    }

    friend Lanes
    operator+(const Lanes &a, const Lanes &b)
    {
      return a.data + b.data;
    }
  };

  // The lanes of the translations.
  constexpr unsigned int n_lanes = 16;
  // The highest order that the operators have.
  constexpr unsigned int maximum_order = 30;

  // The number of rows of a product computed together.
  constexpr unsigned int n_rows_together = 4;

  // G rows of Y = A X, for expansions in lanes: the entry of the row g and of
  // the column c of A is at A[g * row + c * column]. Two registers of lanes at
  // a time, so that the sums of four rows stay in registers.
  template <unsigned int G>
  inline void
  product_rows(const double      *A,
               const unsigned int row,
               const unsigned int column,
               const unsigned int n_columns,
               const double      *X,
               double *const     *Y)
  {
    constexpr unsigned int lanes = Lanes::n;
    constexpr unsigned int L     = 2;
    for (unsigned int first = 0; first < n_lanes; first += L * lanes)
      {
        Lanes sums[G][L];
        for (unsigned int g = 0; g < G; ++g)
          for (unsigned int l = 0; l < L; ++l)
            sums[g][l] = 0.;
        for (unsigned int c = 0; c < n_columns; ++c)
          {
            Lanes x[L];
            for (unsigned int l = 0; l < L; ++l)
              x[l].load(X + c * n_lanes + first + l * lanes);
            for (unsigned int g = 0; g < G; ++g)
              {
                const Lanes a = A[g * row + c * column];
                for (unsigned int l = 0; l < L; ++l)
                  sums[g][l] += a * x[l];
              }
          }
        for (unsigned int g = 0; g < G; ++g)
          for (unsigned int l = 0; l < L; ++l)
            sums[g][l].store(Y[g] + first + l * lanes);
      }
  }

  // Y = A X or Y = A^T X for a block of the rotations, s x s by row.
  template <bool transpose>
  inline void
  rotation_product(const double      *A,
                   const unsigned int s,
                   const double      *X,
                   double            *Y)
  {
    constexpr unsigned int G      = n_rows_together;
    const unsigned int     row    = transpose ? 1 : s;
    const unsigned int     column = transpose ? s : 1;
    unsigned int           r      = 0;
    for (; r + G <= s; r += G)
      {
        double *y[G];
        for (unsigned int g = 0; g < G; ++g)
          y[g] = Y + (r + g) * n_lanes;
        product_rows<G>(A + r * row, row, column, s, X, y);
      }
    for (; r < s; ++r)
      {
        double *y = Y + r * n_lanes;
        product_rows<1>(A + r * row, row, column, s, X, &y);
      }
  }

  // The rotation of the coefficients by an angle about the z-axis.
  inline void
  rotate_about_z(const unsigned int p,
                 const double      *cosine,
                 const double      *sine,
                 const double       sign,
                 double            *X)
  {
    for (unsigned int n = 1; n <= p; ++n)
      for (unsigned int m = 1; m <= n; ++m)
        {
          double *const x = X + YE::index(n, m) * n_lanes;
          double *const y = X + YE::index(n, -int(m)) * n_lanes;
          const double  c = cosine[m], s = sign * sine[m];
#pragma omp simd
          for (unsigned int j = 0; j < n_lanes; ++j)
            {
              const double u = x[j], w = y[j];
              x[j] = c * u - s * w;
              y[j] = s * u + c * w;
            }
        }
  }

  // The translation of Operators::translate_blocks(); X is overwritten.
  void
  translate(const unsigned int p,
            const double      *cos_phi,
            const double      *sin_phi,
            const double      *rotation,
            const double      *z_translation,
            double            *X,
            double            *Y)
  {
    rotate_about_z(p, cos_phi, sin_phi, -1., X);
    const double *R = rotation;
    for (unsigned int n = 0; n <= p; ++n)
      {
        const unsigned int s = 2 * n + 1;
        rotation_product<false>(R, s, X + n * n * n_lanes, Y + n * n * n_lanes);
        R += s * s;
      }

    // The blocks of the orders m and -m, on the degrees from m to p: the
    // coefficients of an order are gathered, their distance is not constant.
    constexpr unsigned int G = n_rows_together;
    alignas(64) double     column[(maximum_order + 1) * n_lanes];
    const double          *T = z_translation;
    for (unsigned int m = 0; m <= p; ++m)
      {
        const unsigned int size = p + 1 - m;
        for (int sign = (m == 0 ? 1 : -1); sign <= 1; sign += 2)
          {
            const int order = sign * int(m);
            for (unsigned int n = m; n <= p; ++n)
              std::copy_n(Y + YE::index(n, order) * n_lanes,
                          n_lanes,
                          column + (n - m) * n_lanes);
            unsigned int r = 0;
            for (; r + G <= size; r += G)
              {
                double *x[G];
                for (unsigned int g = 0; g < G; ++g)
                  x[g] = X + YE::index(m + r + g, order) * n_lanes;
                product_rows<G>(T + r * size, size, 1, size, column, x);
              }
            for (; r < size; ++r)
              {
                double *x = X + YE::index(m + r, order) * n_lanes;
                product_rows<1>(T + r * size, size, 1, size, column, &x);
              }
          }
        T += size * size;
      }

    R = rotation;
    for (unsigned int n = 0; n <= p; ++n)
      {
        const unsigned int s = 2 * n + 1;
        rotation_product<true>(R, s, X + n * n * n_lanes, Y + n * n * n_lanes);
        R += s * s;
      }
    rotate_about_z(p, cos_phi, sin_phi, 1., Y);
  }

  // 1 / sqrt(r2), and zero at the same point: the estimate of the processor and
  // two steps of Newton, which are faster than a root and a division and give
  // 14 digits.
  inline Lanes
  inverse_distance(const Lanes &r2)
  {
    // The squares of two points at the same place, as in the other sums
    constexpr double same_point = 1e-36;
    Lanes            inverse;
#if defined(__AVX512F__)
    inverse.data = _mm512_rsqrt14_pd(r2.data);
#elif defined(__AVX__)
    inverse.data = _mm256_cvtps_pd(_mm_rsqrt_ps(_mm256_cvtpd_ps(r2.data)));
#else
    for (unsigned int l = 0; l < Lanes::n; ++l)
      inverse.data[l] = 1. / std::sqrt(r2.data[l]);
    return Lanes(r2.data > same_point ? inverse.data : Lanes(0.).data);
#endif
    for (unsigned int step = 0; step < 2; ++step)
      inverse = 0.5 * inverse * (3. - r2 * inverse * inverse);
    return Lanes(r2.data > same_point ? inverse.data : Lanes(0.).data);
  }

  // The next values of an array of which `available` are left.
  inline Lanes
  load(const double *values, const unsigned int available)
  {
    Lanes result;
    if (available >= Lanes::n)
      result.load(values);
    else
      {
        double padded[Lanes::n] = {};
        std::copy_n(values, available, padded);
        result.load(padded);
      }
    return result;
  }

  // Send the values, `size` numbers for each of the listed items, that `pack`
  // writes and `unpack` reads.
  template <typename Pack, typename Unpack>
  void
  exchange(const std::vector<std::vector<unsigned int>> &sent,
           const std::vector<std::vector<unsigned int>> &received,
           const std::size_t                             size,
           const Pack                                   &pack,
           const Unpack                                 &unpack,
           const MPI_Comm                                comm)
  {
    const unsigned int       n = sent.size();
    std::vector<double>      send_buffer, receive_buffer;
    std::vector<MPI_Request> requests;
    std::vector<std::size_t> send_start(n + 1, 0), receive_start(n + 1, 0);
    for (unsigned int p = 0; p < n; ++p)
      {
        send_start[p + 1]    = send_start[p] + sent[p].size() * size;
        receive_start[p + 1] = receive_start[p] + received[p].size() * size;
      }
    send_buffer.resize(send_start[n]);
    receive_buffer.resize(receive_start[n]);
    constexpr int tag = 7301;
    for (unsigned int p = 0; p < n; ++p)
      if (!received[p].empty())
        {
          requests.emplace_back();
          const int ierr =
            MPI_Irecv(receive_buffer.data() + receive_start[p],
                      static_cast<int>(received[p].size() * size),
                      MPI_DOUBLE,
                      p,
                      tag,
                      comm,
                      &requests.back());
          AssertThrowMPI(ierr);
        }
    for (unsigned int p = 0; p < n; ++p)
      if (!sent[p].empty())
        {
          double *buffer = send_buffer.data() + send_start[p];
          for (const unsigned int item : sent[p])
            {
              pack(item, buffer);
              buffer += size;
            }
          requests.emplace_back();
          const int ierr = MPI_Isend(send_buffer.data() + send_start[p],
                                     static_cast<int>(sent[p].size() * size),
                                     MPI_DOUBLE,
                                     p,
                                     tag,
                                     comm,
                                     &requests.back());
          AssertThrowMPI(ierr);
        }
    const int ierr =
      MPI_Waitall(requests.size(), requests.data(), MPI_STATUSES_IGNORE);
    AssertThrowMPI(ierr);
    for (unsigned int p = 0; p < n; ++p)
      {
        const double *buffer = receive_buffer.data() + receive_start[p];
        for (const unsigned int item : received[p])
          {
            unpack(item, buffer);
            buffer += size;
          }
      }
  }
} // namespace



void
LaplaceFMM::set_nodal_sources(NodalSources                     sources,
                              const std::vector<unsigned int> &wanted_points)
{
  AssertThrow(data.kappa == 0. && data.wavenumber == 0.,
              ExcMessage("The nodal sources are for the Laplace kernel."));
  AssertDimension(sources.weights.size(), sources.normals.size());
  AssertDimension(sources.cell_nodes.size() * sources.shape.m(),
                  sources.weights.size() * sources.shape.n());
  nodal         = NodalData();
  nodal.sources = std::move(sources);
  nodal.wanted_start.assign(1, 0);
  for (const auto &list :
       Utilities::MPI::all_gather(mpi_communicator, wanted_points))
    {
      nodal.wanted.insert(nodal.wanted.end(), list.begin(), list.end());
      nodal.wanted_start.push_back(nodal.wanted.size());
    }

  // The translations of the unit coefficients between a box of half side two
  // and its children: with the scaled coefficients they are those of every
  // level.
  const unsigned int       p  = data.order;
  const unsigned int       nr = YE::n_coefficients(p);
  LE::Workspace            w(p);
  std::vector<double>      unit(nr), real(nr);
  std::vector<LE::complex> from(LE::n_coefficients(p)), to(from.size());
  for (unsigned int o = 0; o < 8; ++o)
    {
      Tensor<1, 3> child;
      for (unsigned int d = 0; d < 3; ++d)
        child[d] = ((o >> d) & 1) ? 1. : -1.;
      nodal.m2m[o].resize(nr * nr);
      nodal.l2l[o].resize(nr * nr);
      for (unsigned int c = 0; c < nr; ++c)
        {
          std::fill(unit.begin(), unit.end(), 0.);
          unit[c] = 1.;
          to_complex_multipole(p, real_outgoing, 1., unit.data(), from.data());
          std::fill(to.begin(), to.end(), 0.);
          LE::multipole_to_multipole(w, from.data(), child, to.data());
          to_real_multipole(p, real_outgoing, 2., to.data(), real.data());
          for (unsigned int r = 0; r < nr; ++r)
            nodal.m2m[o][r * nr + c] = real[r];

          to_complex_local(p, real_local, 2., unit.data(), from.data());
          std::fill(to.begin(), to.end(), 0.);
          LE::local_to_local(w, from.data(), child, to.data());
          to_real_local(p, real_local, 1., to.data(), real.data());
          for (unsigned int r = 0; r < nr; ++r)
            nodal.l2l[o][r * nr + c] = real[r];
        }
    }
}



void
LaplaceFMM::setup_nodal() const
{
  const NodalSources &sources = nodal.sources;
  const unsigned int  p       = data.order;
  const unsigned int  nr      = YE::n_coefficients(p);
  const unsigned int  nq = sources.shape.m(), dpc = sources.shape.n();
  const unsigned int  n_sources = sources.weights.size();
  const unsigned int  n_boxes   = boxes.size();

  // The matrices of the own leaves.
  nodal.leaves.assign(my_leaves.size(), {});
  LE::Workspace             w(p);
  std::vector<LE::complex>  complex_expansion(LE::n_coefficients(p));
  std::vector<double>       charge(nr), dipole(nr);
  std::vector<unsigned int> place(sources.n_nodes, invalid);
  for (std::size_t l = 0; l < my_leaves.size(); ++l)
    {
      const Box       &box  = boxes[my_leaves[l]];
      NodalData::Leaf &leaf = nodal.leaves[l];
      for (unsigned int i = box.begin; i < box.end; ++i)
        if (permutation[i] < n_sources)
          for (unsigned int j = 0; j < dpc; ++j)
            {
              const unsigned int node =
                sources.cell_nodes[permutation[i] / nq * dpc + j];
              if (place[node] == invalid)
                {
                  place[node] = leaf.nodes.size();
                  leaf.nodes.push_back(node);
                }
            }
      const unsigned int nn = leaf.nodes.size();
      leaf.charges.assign(std::size_t(nr) * nn, 0.);
      leaf.dipoles.assign(std::size_t(nr) * nn, 0.);
      for (unsigned int i = box.begin; i < box.end; ++i)
        if (permutation[i] < n_sources)
          {
            const unsigned int cell   = permutation[i] / nq;
            const unsigned int q      = permutation[i] % nq;
            const double       weight = sources.weights[permutation[i]];
            const Tensor<1, 3> offset = sorted_points[i] - box.center;
            std::fill(complex_expansion.begin(), complex_expansion.end(), 0.);
            LE::add_charge(w, weight, offset, complex_expansion.data());
            to_real_multipole(p,
                              real_outgoing,
                              box.half_side,
                              complex_expansion.data(),
                              charge.data());
            std::fill(complex_expansion.begin(), complex_expansion.end(), 0.);
            LE::add_dipole(w,
                           weight * sources.normals[permutation[i]],
                           offset,
                           complex_expansion.data());
            to_real_multipole(p,
                              real_outgoing,
                              box.half_side,
                              complex_expansion.data(),
                              dipole.data());
            for (unsigned int j = 0; j < dpc; ++j)
              {
                const unsigned int column =
                  place[sources.cell_nodes[cell * dpc + j]];
                const double value = sources.shape(q, j);
                for (unsigned int c = 0; c < nr; ++c)
                  {
                    leaf.charges[c * nn + column] += value * charge[c];
                    leaf.dipoles[c * nn + column] += value * dipole[c];
                  }
              }
          }
      for (const unsigned int node : leaf.nodes)
        place[node] = invalid;

      const unsigned int nt = box.target_end - box.begin;
      leaf.potentials.resize(std::size_t(nt) * nr);
      for (unsigned int c = 0; c < nr; ++c)
        {
          std::fill(charge.begin(), charge.end(), 0.);
          charge[c] = 1.;
          to_complex_local(p,
                           real_local,
                           box.half_side,
                           charge.data(),
                           complex_expansion.data());
          for (unsigned int i = 0; i < nt; ++i)
            leaf.potentials[i * nr + c] =
              LE::evaluate_local(w,
                                 complex_expansion.data(),
                                 sorted_points[box.begin + i] - box.center);
        }
    }

  // The multipoles that a process does not have: the sources of its
  // translations, and the subtrees below the shared boxes, whose multipoles
  // every process sums up on its own.
  nodal.shared_boxes.clear();
  for (unsigned int b = n_boxes; b-- > 0;)
    if (owner[b] == invalid)
      nodal.shared_boxes.push_back(b);
  std::vector<std::set<unsigned int>> sent(n_mpi_processes),
    received(n_mpi_processes);
  const auto need = [&](const unsigned int process, const unsigned int b) {
    if (owner[b] == invalid || owner[b] == process)
      return;
    if (owner[b] == this_mpi_process)
      sent[process].insert(b);
    if (process == this_mpi_process)
      received[owner[b]].insert(b);
  };
  const auto need_everywhere = [&](const unsigned int b) {
    for (unsigned int q = 0; q < n_mpi_processes; ++q)
      need(q, b);
  };
  for (const auto &[a, b] : m2l_pairs)
    if (owner[a] == invalid)
      need_everywhere(b);
    else
      need(owner[a], b);
  for (unsigned int b = 1; b < n_boxes; ++b)
    if (owner[b] != invalid && owner[boxes[b].parent] == invalid)
      need_everywhere(b);
  nodal.sent_boxes.clear();
  nodal.received_boxes.clear();
  for (unsigned int q = 0; q < n_mpi_processes; ++q)
    {
      nodal.sent_boxes.emplace_back(sent[q].begin(), sent[q].end());
      nodal.received_boxes.emplace_back(received[q].begin(), received[q].end());
    }
  nodal.multipole_place.assign(n_boxes, invalid);
  nodal.n_multipoles = 0;
  for (const unsigned int b : my_boxes)
    nodal.multipole_place[b] = nodal.n_multipoles++;
  for (const auto &list : nodal.received_boxes)
    for (const unsigned int b : list)
      nodal.multipole_place[b] = nodal.n_multipoles++;
  nodal.local_place.assign(n_boxes, invalid);
  nodal.n_locals = 0;
  for (const unsigned int b : my_target_boxes)
    nodal.local_place[b] = nodal.n_locals++;

  // The potentials: from the process of the leaf to those that want them.
  std::vector<unsigned int> position(points.size(), invalid);
  std::vector<unsigned int> process(points.size(), invalid);
  nodal.target_place.assign(n_boxes, invalid);
  nodal.n_targets = 0;
  for (const unsigned int b : my_leaves)
    {
      nodal.target_place[b] = nodal.n_targets;
      nodal.n_targets += boxes[b].target_end - boxes[b].begin;
    }
  for (unsigned int b = 0; b < n_boxes; ++b)
    if (boxes[b].is_leaf())
      for (unsigned int i = boxes[b].begin; i < boxes[b].target_end; ++i)
        {
          process[permutation[i]] = owner[b];
          position[permutation[i]] =
            nodal.target_place[b] + (i - boxes[b].begin);
        }
  nodal.sent_points.assign(n_mpi_processes, {});
  nodal.received_points.assign(n_mpi_processes, {});
  for (unsigned int q = 0; q < n_mpi_processes; ++q)
    for (unsigned int k = nodal.wanted_start[q]; k < nodal.wanted_start[q + 1];
         ++k)
      {
        const unsigned int i = nodal.wanted[k];
        AssertThrow(process[i] != invalid,
                    ExcMessage("A wanted point is not a target."));
        if (process[i] == this_mpi_process)
          nodal.sent_points[q].push_back(position[i]);
        if (q == this_mpi_process)
          nodal.received_points[process[i]].push_back(k -
                                                      nodal.wanted_start[q]);
      }

  // The sources near the own targets: the points after the targets of a leaf
  // are its sources.
  nodal.source_place.assign(n_boxes, invalid);
  nodal.near_sources.clear();
  for (auto &component : nodal.near_normals)
    component.clear();
  for (const auto &[a, b] : my_p2p_pairs)
    if (boxes[a].target_end > boxes[a].begin &&
        nodal.source_place[b] == invalid)
      {
        nodal.source_place[b] = nodal.near_sources.size();
        for (unsigned int i = boxes[b].target_end; i < boxes[b].end; ++i)
          {
            Assert(permutation[i] < n_sources, ExcInternalError());
            nodal.near_sources.push_back(permutation[i]);
            for (unsigned int d = 0; d < 3; ++d)
              nodal.near_normals[d].push_back(
                sources.normals[permutation[i]][d]);
          }
      }

  // The angles and the order of the translations.
  nodal.cos_phi.clear();
  nodal.sin_phi.clear();
  YE::Operators::Angles angles;
  for (const auto &group : m2l_groups)
    {
      rotations->angles(-group.tau, angles);
      nodal.cos_phi.insert(nodal.cos_phi.end(),
                           angles.cos_phi.begin(),
                           angles.cos_phi.end());
      nodal.sin_phi.insert(nodal.sin_phi.end(),
                           angles.sin_phi.begin(),
                           angles.sin_phi.end());
    }
  nodal.group.resize(my_m2l_pairs.size());
  for (unsigned int g = 0; g < m2l_groups.size(); ++g)
    for (unsigned int k = m2l_groups[g].begin; k < m2l_groups[g].end; ++k)
      nodal.group[m2l_order[k]] = g;
  nodal.by_target.resize(my_m2l_pairs.size());
  std::iota(nodal.by_target.begin(), nodal.by_target.end(), 0u);
  std::sort(nodal.by_target.begin(),
            nodal.by_target.end(),
            [&](const unsigned int i, const unsigned int j) {
              return my_m2l_pairs[i] < my_m2l_pairs[j];
            });
  nodal.ready = true;
}



template <unsigned int K>
void
LaplaceFMM::nodal_multipole_to_local() const
{
  // As multipole_to_local(): the pairs of a group in the lanes of the same
  // translation, each with its K vectors.
  constexpr unsigned int B       = n_lanes;
  constexpr unsigned int n_pairs = B / K;
  const unsigned int     p       = data.order;
  const unsigned int     nr      = YE::n_coefficients(p);
  const std::size_t      stride  = std::size_t(nr) * K;
  AlignedVector<double>  X(nr * B), Y(nr * B);
  // Between the unit of the group and the half side of the box.
  std::vector<double> powers(p + 1);
  const auto          set_powers = [&](const double ratio, const double first) {
    double power = first;
    for (unsigned int n = 0; n <= p; ++n, power *= ratio)
      powers[n] = power;
  };
  const auto apply = [&](const unsigned int  g,
                         const unsigned int *pairs,
                         const unsigned int  count) {
    const M2LGroup &group = m2l_groups[g];
    if (count < n_pairs)
      std::fill(X.begin(), X.end(), 0.);
    for (unsigned int j = 0; j < count; ++j)
      {
        const unsigned int  b = my_m2l_pairs[pairs[j]].second;
        const double *const M =
          &nodal.multipoles[nodal.multipole_place[b] * stride];
        set_powers(boxes[b].half_side / m2l_unit[pairs[j]], 1);
        for (unsigned int n = 0; n <= p; ++n)
          for (unsigned int c = n * n; c < (n + 1) * (n + 1); ++c)
            {
              double *const       x = &X[c * B + j * K];
              const double *const m = M + c * K;
#pragma omp simd
              for (unsigned int s = 0; s < K; ++s)
                x[s] = powers[n] * m[s];
            }
      }
    translate(p,
              &nodal.cos_phi[g * (p + 1)],
              &nodal.sin_phi[g * (p + 1)],
              &m2l_rotations[group.rotation],
              &yukawa_tz[m2l_tz[pairs[0]]],
              X.data(),
              Y.data());
    for (unsigned int j = 0; j < count; ++j)
      {
        const unsigned int a     = my_m2l_pairs[pairs[j]].first;
        double *const      L     = &nodal.locals[nodal.local_place[a] * stride];
        const double       ratio = boxes[a].half_side / m2l_unit[pairs[j]];
        set_powers(ratio, ratio);
        for (unsigned int n = 0; n <= p; ++n)
          for (unsigned int c = n * n; c < (n + 1) * (n + 1); ++c)
            {
              const double *const y = &Y[c * B + j * K];
              double *const       l = L + c * K;
#pragma omp simd
              for (unsigned int s = 0; s < K; ++s)
                l[s] += powers[n] * y[s];
            }
      }
  };
  // One pair fills the lanes: the order is that of the targets, whose
  // expansions stay in the cache, and near to that of the sources.
  if constexpr (n_pairs == 1)
    for (const unsigned int &pair : nodal.by_target)
      apply(nodal.group[pair], &pair, 1);
  else
    for (unsigned int g = 0; g < m2l_groups.size(); ++g)
      for (unsigned int first = m2l_groups[g].begin; first < m2l_groups[g].end;
           first += n_pairs)
        apply(g,
              &m2l_order[first],
              std::min(n_pairs, m2l_groups[g].end - first));
}



template <unsigned int K>
void
LaplaceFMM::nodal_particle_to_particle() const
{
  constexpr unsigned int lanes = Lanes::n;
  // The kernels of a target and of the sources of a leaf, up to a multiple of
  // the lanes.
  AlignedVector<double> single, dipole;
  // The pairs of a source leaf follow one another in the order of the
  // targets: the values of the sources of a leaf are contiguous.
  for (const auto &[a, b] : my_p2p_pairs)
    {
      const Box         &A = boxes[a], &B = boxes[b];
      const unsigned int first = B.target_end, count = B.end - first;
      if (A.target_end == A.begin || count == 0)
        continue;
      const std::size_t   place     = nodal.source_place[b];
      const double *const source    = &nodal.near_values[2 * K * place];
      const unsigned int  n_batches = (count + lanes - 1) / lanes;
      if (single.size() < n_batches * lanes)
        {
          single.resize_fast(n_batches * lanes);
          dipole.resize_fast(n_batches * lanes);
        }
      for (unsigned int i = A.begin; i < A.target_end; ++i)
        {
          for (unsigned int l = 0; l < n_batches; ++l)
            {
              const unsigned int j  = l * lanes;
              Lanes              r2 = 0., projection = 0.;
              for (unsigned int d = 0; d < 3; ++d)
                {
                  const Lanes r =
                    Lanes(sorted_coordinates[d][i]) -
                    load(&sorted_coordinates[d][first + j], count - j);
                  r2 += r * r;
                  projection +=
                    r * load(&nodal.near_normals[d][place + j], count - j);
                }
              const Lanes inverse = inverse_distance(r2);
              inverse.store(&single[j]);
              (projection * inverse * inverse * inverse).store(&dipole[j]);
            }

          double *const u =
            &nodal.potentials[std::size_t(nodal.target_place[a] + i - A.begin) *
                              K];
          if constexpr (K == 1)
            {
              // The charges and the dipoles alternate
              const double *const g = single.data(), *const h = dipole.data();
              double sum = 0;
#pragma omp simd reduction(+ : sum)
              for (unsigned int j = 0; j < count; ++j)
                sum += g[j] * source[2 * j] + h[j] * source[2 * j + 1];
              u[0] += sum;
            }
          else if constexpr (K >= lanes)
            {
              // Two registers of vectors at a time, for sums that stay there
              constexpr unsigned int width = std::min(K, 2 * lanes);
              constexpr unsigned int L     = width / lanes;
              for (unsigned int v = 0; v < K; v += width)
                {
                  Lanes sum[L];
                  for (unsigned int l = 0; l < L; ++l)
                    sum[l] = 0.;
                  for (unsigned int j = 0; j < count; ++j)
                    {
                      const double *const q =
                        source + 2 * K * std::size_t(j) + v;
                      const Lanes g = single[j], h = dipole[j];
                      for (unsigned int l = 0; l < L; ++l)
                        {
                          Lanes charge, moment;
                          charge.load(q + l * lanes);
                          moment.load(q + K + l * lanes);
                          sum[l] += g * charge + h * moment;
                        }
                    }
                  for (unsigned int l = 0; l < L; ++l)
                    {
                      Lanes total;
                      total.load(u + v + l * lanes);
                      total += sum[l];
                      total.store(u + v + l * lanes);
                    }
                }
            }
          else
            {
              double sum[K] = {};
              for (unsigned int j = 0; j < count; ++j)
                {
                  const double *const q = source + 2 * K * std::size_t(j);
                  const double        g = single[j], h = dipole[j];
                  for (unsigned int s = 0; s < K; ++s)
                    sum[s] += g * q[s] + h * q[K + s];
                }
              for (unsigned int s = 0; s < K; ++s)
                u[s] += sum[s];
            }
        }
    }
}



template <unsigned int K>
void
LaplaceFMM::evaluate_nodal(const double *charge_values,
                           const double *dipole_values,
                           double       *potentials) const
{
  const NodalSources &sources = nodal.sources;
  const unsigned int  nr      = YE::n_coefficients(data.order);
  const std::size_t   stride  = std::size_t(nr) * K;
  const auto          octant  = [&](const Box &box) {
    const Box   &parent = boxes[box.parent];
    unsigned int o      = 0;
    for (unsigned int d = 0; d < 3; ++d)
      if (box.center[d] > parent.center[d])
        o |= 1u << d;
    return o;
  };
  const auto multipole = [&](const unsigned int b) {
    return &nodal.multipoles[nodal.multipole_place[b] * stride];
  };
  const auto local = [&](const unsigned int b) {
    return &nodal.locals[nodal.local_place[b] * stride];
  };

  // The multipoles of the own leaves, and of the boxes above them up to the
  // shared ones.
  auto start = std::chrono::steady_clock::now();
  nodal.multipoles.resize_fast(nodal.n_multipoles * stride);
  std::fill_n(nodal.multipoles.begin(), my_boxes.size() * stride, 0.);
  std::vector<double> leaf_charges, leaf_dipoles;
  for (std::size_t l = 0; l < my_leaves.size(); ++l)
    {
      const NodalData::Leaf &leaf = nodal.leaves[l];
      const unsigned int     nn   = leaf.nodes.size();
      leaf_charges.resize(std::size_t(nn) * K);
      leaf_dipoles.resize(std::size_t(nn) * K);
      for (unsigned int j = 0; j < nn; ++j)
        for (unsigned int s = 0; s < K; ++s)
          {
            const std::size_t i     = std::size_t(leaf.nodes[j]) * K + s;
            leaf_charges[j * K + s] = charge_values[i];
            leaf_dipoles[j * K + s] = dipole_values[i];
          }
      double *const M = multipole(my_leaves[l]);
      add_product(nr, K, nn, leaf.charges.data(), leaf_charges.data(), M);
      add_product(nr, K, nn, leaf.dipoles.data(), leaf_dipoles.data(), M);
    }
  for (auto b = my_boxes.rbegin(); b != my_boxes.rend(); ++b)
    if (owner[*b] != invalid && boxes[*b].parent != invalid &&
        owner[boxes[*b].parent] != invalid)
      add_product(nr,
                  K,
                  nr,
                  nodal.m2m[octant(boxes[*b])].data(),
                  multipole(*b),
                  multipole(boxes[*b].parent));
  const double upward_time = seconds_since(start);

  start = std::chrono::steady_clock::now();
  exchange(
    nodal.sent_boxes,
    nodal.received_boxes,
    stride,
    [&](const unsigned int b, double *buffer) {
      std::copy_n(multipole(b), stride, buffer);
    },
    [&](const unsigned int b, const double *buffer) {
      std::copy_n(buffer, stride, multipole(b));
    },
    mpi_communicator);
  phase_time[1] += seconds_since(start);

  start = std::chrono::steady_clock::now();
  for (const unsigned int b : nodal.shared_boxes)
    for (unsigned int c = 0; c < boxes[b].n_children; ++c)
      {
        const unsigned int child = boxes[b].first_child + c;
        add_product(nr,
                    K,
                    nr,
                    nodal.m2m[octant(boxes[child])].data(),
                    multipole(child),
                    multipole(b));
      }
  phase_time[0] += upward_time + seconds_since(start);

  start = std::chrono::steady_clock::now();
  nodal.locals.resize_fast(nodal.n_locals * stride);
  nodal.locals.fill(0.);
  nodal_multipole_to_local<K>();
  phase_time[2] += seconds_since(start);

  start = std::chrono::steady_clock::now();
  nodal.potentials.resize_fast(std::size_t(nodal.n_targets) * K);
  nodal.potentials.fill(0.);
  for (const unsigned int b : my_target_boxes)
    if (boxes[b].parent != invalid)
      add_product(nr,
                  K,
                  nr,
                  nodal.l2l[octant(boxes[b])].data(),
                  local(boxes[b].parent),
                  local(b));
  for (std::size_t l = 0; l < my_leaves.size(); ++l)
    {
      const Box         &box = boxes[my_leaves[l]];
      const unsigned int nt  = box.target_end - box.begin;
      if (nt == 0)
        continue;
      add_product(
        nt,
        K,
        nr,
        nodal.leaves[l].potentials.data(),
        local(my_leaves[l]),
        &nodal.potentials[std::size_t(nodal.target_place[my_leaves[l]]) * K]);
    }
  phase_time[3] += seconds_since(start);

  // The sources near the own targets.
  start                 = std::chrono::steady_clock::now();
  const unsigned int nq = sources.shape.m(), dpc = sources.shape.n();
  nodal.near_values.resize_fast(nodal.near_sources.size() * 2 * K);
  nodal.near_values.fill(0.);
  for (std::size_t k = 0; k < nodal.near_sources.size(); ++k)
    {
      const unsigned int        point = nodal.near_sources[k];
      const unsigned int *const nodes =
        &sources.cell_nodes[std::size_t(point / nq) * dpc];
      double *const v = &nodal.near_values[k * 2 * K];
      for (unsigned int j = 0; j < dpc; ++j)
        {
          const double weight =
            sources.weights[point] * sources.shape(point % nq, j);
          const std::size_t i = std::size_t(nodes[j]) * K;
#pragma omp simd
          for (unsigned int s = 0; s < K; ++s)
            {
              v[s] += weight * charge_values[i + s];
              v[K + s] += weight * dipole_values[i + s];
            }
        }
    }
  nodal_particle_to_particle<K>();
  phase_time[4] += seconds_since(start);

  start = std::chrono::steady_clock::now();
  exchange(
    nodal.sent_points,
    nodal.received_points,
    K,
    [&](const unsigned int i, double *buffer) {
      std::copy_n(&nodal.potentials[std::size_t(i) * K], K, buffer);
    },
    [&](const unsigned int i, const double *buffer) {
      std::copy_n(buffer, K, potentials + std::size_t(i) * K);
    },
    mpi_communicator);
  phase_time[5] += seconds_since(start);
}



void
LaplaceFMM::evaluate_nodal(const unsigned int         n_vectors,
                           const std::vector<double> &charge_values,
                           const std::vector<double> &dipole_values,
                           std::vector<double>       &potentials) const
{
  AssertThrow(!nodal.wanted_start.empty(),
              ExcMessage("No nodal sources: call set_nodal_sources()."));
  const std::size_t n_values = std::size_t(nodal.sources.n_nodes) * n_vectors;
  AssertThrow(charge_values.size() == n_values &&
                dipole_values.size() == n_values,
              ExcDimensionMismatch(charge_values.size(), n_values));
  if (!nodal.ready)
    setup_nodal();
  const std::array<double, 6> times_before = phase_time;
  potentials.resize(std::size_t(nodal.wanted_start[this_mpi_process + 1] -
                                nodal.wanted_start[this_mpi_process]) *
                    n_vectors);
  const auto evaluate = [&](const auto width) {
    evaluate_nodal<decltype(width)::value>(charge_values.data(),
                                           dipole_values.data(),
                                           potentials.data());
  };
  switch (n_vectors)
    {
      case 1:
        evaluate(std::integral_constant<unsigned int, 1>());
        break;
      case 2:
        evaluate(std::integral_constant<unsigned int, 2>());
        break;
      case 4:
        evaluate(std::integral_constant<unsigned int, 4>());
        break;
      case 8:
        evaluate(std::integral_constant<unsigned int, 8>());
        break;
      case 16:
        evaluate(std::integral_constant<unsigned int, 16>());
        break;
      default:
        AssertThrow(false, ExcMessage("1, 2, 4, 8 or 16 vectors at once."));
    }
  ++n_evaluations;

  // The costs of the phases, and the split of the work with them, depend on
  // the number of vectors.
  if (n_mpi_processes > 1 &&
      std::find(nodal.balanced.begin(), nodal.balanced.end(), n_vectors) ==
        nodal.balanced.end())
    {
      nodal.balanced.push_back(n_vectors);
      std::array<double, 6> times;
      for (unsigned int i = 0; i < times.size(); ++i)
        times[i] = phase_time[i] - times_before[i];
      rebalance(times);
    }
}
