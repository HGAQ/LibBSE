#include "librpa_api.h"
#include <../src/math/scalapack_connector.h>

// Distributed operations used by the eigensolvers independently of dataset I/O.
namespace LibRPA_API
{

void redistribute(int rows, int columns,
                  const libbse::Complex *source, int source_row, int source_column,
                  const librpa_int::ArrayDesc &source_descriptor,
                  libbse::Complex *target, int target_row, int target_column,
                  const librpa_int::ArrayDesc &target_descriptor)
{
    librpa_int::ScalapackConnector::pgemr2d_f(
        rows, columns, source, source_row, source_column, source_descriptor.desc,
        target, target_row, target_column, target_descriptor.desc,
        source_descriptor.ictxt());
}

void redistribute(int rows, int columns,
                  const double *source, int source_row, int source_column,
                  const librpa_int::ArrayDesc &source_descriptor,
                  double *target, int target_row, int target_column,
                  const librpa_int::ArrayDesc &target_descriptor)
{
    librpa_int::ScalapackConnector::pgemr2d_f(
        rows, columns, source, source_row, source_column, source_descriptor.desc,
        target, target_row, target_column, target_descriptor.desc,
        source_descriptor.ictxt());
}

void distributed_transpose_rows(
    int first_source_row, bool conjugate, const libbse::Complex *source,
    const librpa_int::ArrayDesc &source_descriptor, libbse::Complex *target,
    const librpa_int::ArrayDesc &target_descriptor)
{
    if (conjugate)
        librpa_int::ScalapackConnector::ptranc_f(
            target_descriptor.m(), target_descriptor.n(), libbse::Complex(1.0),
            source, first_source_row + 1, 1, source_descriptor.desc,
            libbse::Complex(0.0), target, 1, 1, target_descriptor.desc);
    else
        librpa_int::ScalapackConnector::ptranu_f(
            target_descriptor.m(), target_descriptor.n(), libbse::Complex(1.0),
            source, first_source_row + 1, 1, source_descriptor.desc,
            libbse::Complex(0.0), target, 1, 1, target_descriptor.desc);
}

void multiply(char trans_a, char trans_b, int m, int n, int k,
              double alpha,
              const double *a, const librpa_int::ArrayDesc &a_descriptor,
              const double *b, const librpa_int::ArrayDesc &b_descriptor,
              double beta,
              double *c, const librpa_int::ArrayDesc &c_descriptor)
{
    librpa_int::ScalapackConnector::pgemm_f(
        trans_a, trans_b, m, n, k, alpha,
        a, 1, 1, a_descriptor.desc, b, 1, 1, b_descriptor.desc,
        beta, c, 1, 1, c_descriptor.desc);
}

void multiply(char trans_a, char trans_b, int m, int n, int k,
              libbse::Complex alpha,
              const libbse::Complex *a, const librpa_int::ArrayDesc &a_descriptor,
              const libbse::Complex *b, const librpa_int::ArrayDesc &b_descriptor,
              libbse::Complex beta,
              libbse::Complex *c, const librpa_int::ArrayDesc &c_descriptor)
{
    librpa_int::ScalapackConnector::pgemm_f(
        trans_a, trans_b, m, n, k, alpha,
        a, 1, 1, a_descriptor.desc, b, 1, 1, b_descriptor.desc,
        beta, c, 1, 1, c_descriptor.desc);
}

} // namespace LibRPA_API
