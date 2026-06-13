/// Errors that can be thrown while computing an eigendecomposition.
public enum EigError: Error, Equatable {

    /// The input was not a square matrix (rows of differing length, or
    /// row count not matching column count).
    case nonSquareMatrixInput

    /// The underlying LAPACK routine reported a failure.
    ///
    /// - A negative `code` means the `-code`-th argument had an illegal value.
    /// - A positive `code` means the algorithm failed to converge; for `dgeev`
    ///   the eigenvalues in elements `code..<n` did converge.
    case lapackError(code: Int32)

    /// An iterative method (e.g. power iteration) did not converge within the
    /// allowed number of iterations.
    case didNotConverge

}
