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

#include "../include/near_field_preconditioner.h"

#include <deal.II/base/exceptions.h>
#include <deal.II/base/mpi.h>

#include <Epetra_MpiComm.h>
#include <Ifpack_AdditiveSchwarz.h>
#include <Ifpack_Amesos.h>
#include <Teuchos_ParameterList.hpp>

#include <algorithm>
#include <cmath>

void
NearFieldPreconditioner::clear()
{
  // The factors refer to the matrix, and all to the map.
  factors.reset();
  matrix.reset();
  source.reset();
  result.reset();
  map.reset();
}



void
NearFieldPreconditioner::initialize(const IndexSet    &owned_rows,
                                    const MPI_Comm     comm,
                                    const RowFunction &row)
{
  clear();
  const Epetra_MpiComm   communicator(comm);
  std::vector<long long> own;
  for (const auto i : owned_rows)
    {
      own.push_back(2 * static_cast<long long>(i));
      own.push_back(2 * static_cast<long long>(i) + 1);
    }
  map    = std::make_unique<Epetra_Map>(-1LL,
                                     static_cast<int>(own.size()),
                                     own.data(),
                                     0LL,
                                     communicator);
  matrix = std::make_unique<Epetra_CrsMatrix>(Copy, *map, 0);

  std::vector<types::global_dof_index> columns;
  std::vector<std::complex<double>>    values;
  std::vector<long long>               real_columns;
  std::vector<double>                  real_row, imaginary_row;
  int                                  ierr = 0;
  for (const auto i : owned_rows)
    {
      columns.clear();
      values.clear();
      row(i, columns, values);
      AssertDimension(columns.size(), values.size());
      real_columns.resize(2 * columns.size());
      real_row.resize(2 * columns.size());
      imaginary_row.resize(2 * columns.size());
      for (std::size_t k = 0; k < columns.size(); ++k)
        {
          real_columns[2 * k]      = 2 * static_cast<long long>(columns[k]);
          real_columns[2 * k + 1]  = real_columns[2 * k] + 1;
          real_row[2 * k]          = values[k].real();
          real_row[2 * k + 1]      = -values[k].imag();
          imaginary_row[2 * k]     = values[k].imag();
          imaginary_row[2 * k + 1] = values[k].real();
        }
      for (const bool imaginary : {false, true})
        ierr = std::min(ierr,
                        matrix->InsertGlobalValues(
                          2 * static_cast<long long>(i) + imaginary,
                          static_cast<int>(real_columns.size()),
                          imaginary ? imaginary_row.data() : real_row.data(),
                          real_columns.data()));
    }
  AssertThrow(ierr >= 0, ExcInternalError());
  ierr = matrix->FillComplete();
  AssertThrow(ierr == 0, ExcInternalError());

  factors =
    std::make_unique<Ifpack_AdditiveSchwarz<Ifpack_Amesos>>(matrix.get(), 0);
  Teuchos::ParameterList parameters;
  parameters.set("amesos: solver type", "Amesos_Klu");
  ierr = factors->SetParameters(parameters);
  AssertThrow(ierr == 0, ExcInternalError());
  ierr = factors->Initialize();
  AssertThrow(ierr == 0, ExcInternalError());
  ierr = factors->Compute();
  AssertThrow(Utilities::MPI::max(std::abs(ierr), comm) == 0,
              ExcMessage("The factorization of the near field of the FMM "
                         "failed."));
  source = std::make_unique<Epetra_Vector>(*map);
  result = std::make_unique<Epetra_Vector>(*map);
}



void
NearFieldPreconditioner::vmult(
  TrilinosWrappers::MPI::BlockVector       &dst,
  const TrilinosWrappers::MPI::BlockVector &src) const
{
  Assert(is_initialized(), ExcNotInitialized());
  AssertDimension(src.n_blocks(), 2);
  const int n = map->NumMyElements() / 2;
  for (unsigned int part = 0; part < 2; ++part)
    {
      const auto &block = src.block(part).trilinos_vector();
      AssertDimension(block.MyLength(), n);
      for (int k = 0; k < n; ++k)
        (*source)[2 * k + part] = block[0][k];
    }
  const int ierr = factors->ApplyInverse(*source, *result);
  AssertThrow(ierr == 0, ExcInternalError());
  for (unsigned int part = 0; part < 2; ++part)
    {
      double *block = dst.block(part).begin();
      for (int k = 0; k < n; ++k)
        block[k] = (*result)[2 * k + part];
    }
}
