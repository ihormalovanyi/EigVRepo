import Accelerate

@available(macOS 13.3, iOS 16.4, macCatalyst 16.4, *)
/// Computes the eigenvalues and optionally the left and/or right eigenvectors
/// of a real square matrix.
///
/// Symmetric matrices are automatically routed to LAPACK's divide-and-conquer
/// symmetric solver (`dsyevd`), which is faster and more accurate than the
/// general solver and returns real eigenvalues with orthonormal eigenvectors.
/// Non-symmetric matrices use the general solver (`dgeev`), reconstructing the
/// complex conjugate eigenpairs from LAPACK's packed real/imaginary layout.
///
/// Eigenvectors are returned as the columns of the result: the `k`-th
/// eigenvector is `[result[0][k], result[1][k], ...]` (the same convention as
/// NumPy's `numpy.linalg.eig`).
///
/// - Parameters:
///   - matrix: A square matrix represented as an array of rows.
///   - left: Whether to compute the left eigenvectors.
///   - right: Whether to compute the right eigenvectors.
/// - Throws: `EigError` if the input is not square or LAPACK reports a failure.
/// - Returns: The eigenvalues and the optional left/right eigenvector matrices.
public func eig(_ matrix: [[Double]], left: Bool = false, right: Bool = true) throws(EigError) -> (values: [Complex], left: [[Complex]]?, right: [[Complex]]?) {
    let n = matrix.count

    // Ensure the matrix is square.
    guard matrix.allSatisfy({ $0.count == n }) else {
        throw EigError.nonSquareMatrixInput
    }

    // A 0x0 matrix has no eigenvalues.
    guard n > 0 else {
        let empty: [[Complex]] = []
        return (values: [], left: left ? empty : nil, right: right ? empty : nil)
    }

    // A real symmetric matrix has real eigenvalues and orthonormal eigenvectors;
    // the divide-and-conquer solver is substantially faster and more accurate.
    if isSymmetric(matrix) {
        return try symmetricEig(matrix, left: left, right: right)
    }

    return try generalEig(matrix, left: left, right: right)
}

// MARK: - General (non-symmetric) solver

@available(macOS 13.3, iOS 16.4, macCatalyst 16.4, *)
private func generalEig(_ matrix: [[Double]], left: Bool, right: Bool) throws(EigError) -> (values: [Complex], left: [[Complex]]?, right: [[Complex]]?) {
    // https://netlib.org/lapack/explore-html/dgeev

    let n = matrix.count

    // Job options: 'V' (86) compute vectors, 'N' (78) do not.
    var jobvl: Int8 = left ? 86 : 78
    var jobvr: Int8 = right ? 86 : 78

    var order = Int32(n)
    var lda = order

    // Column-major flat copy (LAPACK is column-major; it overwrites `a`).
    var a = columnMajor(matrix)

    // Real and imaginary parts of the eigenvalues.
    var wr = [Double](repeating: 0, count: n)
    var wi = [Double](repeating: 0, count: n)

    // Eigenvector storage. When a side is not requested LAPACK only needs a
    // leading dimension of 1 and does not reference the array.
    var vl = [Double](repeating: 0, count: left ? n * n : 1)
    var ldvl = Int32(left ? n : 1)
    var vr = [Double](repeating: 0, count: right ? n * n : 1)
    var ldvr = Int32(right ? n : 1)

    var info: Int32 = 0

    // Query the optimal workspace size. Hard-coding the minimum (4n) forces the
    // unblocked path; the optimal size enables the faster blocked algorithm.
    var lwork: Int32 = -1
    var workQuery = Double(0)
    dgeev_(&jobvl, &jobvr, &order, &a, &lda, &wr, &wi, &vl, &ldvl, &vr, &ldvr, &workQuery, &lwork, &info)
    guard info == 0 else { throw EigError.lapackError(code: info) }

    lwork = Int32(workQuery)
    var work = [Double](repeating: 0, count: Int(max(lwork, 1)))

    // Compute the eigenvalues and (optionally) eigenvectors.
    dgeev_(&jobvl, &jobvr, &order, &a, &lda, &wr, &wi, &vl, &ldvl, &vr, &ldvr, &work, &lwork, &info)
    guard info == 0 else { throw EigError.lapackError(code: info) }

    let values = Array(zip(wr, wi)).map(Complex.init)
    let leftVectors = left ? complexVectors(wi: wi, vx: vl, n: n) : nil
    let rightVectors = right ? complexVectors(wi: wi, vx: vr, n: n) : nil

    return (values, leftVectors, rightVectors)
}

// MARK: - Symmetric solver

@available(macOS 13.3, iOS 16.4, macCatalyst 16.4, *)
private func symmetricEig(_ matrix: [[Double]], left: Bool, right: Bool) throws(EigError) -> (values: [Complex], left: [[Complex]]?, right: [[Complex]]?) {
    // https://netlib.org/lapack/explore-html/dsyevd

    let n = matrix.count
    let wantVectors = left || right

    var jobz: Int8 = wantVectors ? 86 : 78  // 'V' or 'N'
    var uplo: Int8 = 85                      // 'U' — use the upper triangle
    var order = Int32(n)
    var lda = order

    // For a symmetric matrix the column-major copy equals the row-major data;
    // on output (jobz == 'V') its columns hold the orthonormal eigenvectors.
    var a = columnMajor(matrix)

    // Eigenvalues, returned in ascending order.
    var w = [Double](repeating: 0, count: n)

    var info: Int32 = 0

    // Workspace query for both the real and integer workspaces.
    var lwork: Int32 = -1
    var liwork: Int32 = -1
    var workQuery = Double(0)
    var iworkQuery = Int32(0)
    dsyevd_(&jobz, &uplo, &order, &a, &lda, &w, &workQuery, &lwork, &iworkQuery, &liwork, &info)
    guard info == 0 else { throw EigError.lapackError(code: info) }

    lwork = Int32(workQuery)
    liwork = iworkQuery
    var work = [Double](repeating: 0, count: Int(max(lwork, 1)))
    var iwork = [Int32](repeating: 0, count: Int(max(liwork, 1)))

    dsyevd_(&jobz, &uplo, &order, &a, &lda, &w, &work, &lwork, &iwork, &liwork, &info)
    guard info == 0 else { throw EigError.lapackError(code: info) }

    let values = w.map { Complex($0, 0) }
    // Left and right eigenvectors coincide for a symmetric matrix.
    let vectors = wantVectors ? realVectors(a, n: n) : nil

    return (values, left ? vectors : nil, right ? vectors : nil)
}

// MARK: - Helpers

/// Returns `true` if the matrix equals its transpose exactly.
func isSymmetric(_ matrix: [[Double]]) -> Bool {
    let n = matrix.count
    guard n > 1 else { return true }  // 0x0 and 1x1 are trivially symmetric
    for i in 0..<n {
        for j in (i + 1)..<n where matrix[i][j] != matrix[j][i] {
            return false
        }
    }
    return true
}

/// Flattens a row-major matrix into a column-major buffer (`a[row + n*col]`).
func columnMajor(_ matrix: [[Double]]) -> [Double] {
    let n = matrix.count
    var a = [Double](repeating: 0, count: n * n)
    for col in 0..<n {
        for row in 0..<n {
            a[row + n * col] = matrix[row][col]
        }
    }
    return a
}

/// Reconstructs eigenvectors from `dgeev`'s packed layout.
///
/// For a real eigenvalue (column `c`, `wi[c] == 0`) the eigenvector is real.
/// For a complex conjugate pair the real part is column `c` and the imaginary
/// part column `c + 1`; the two eigenvectors are `re ± i·im`.
func complexVectors(wi: [Double], vx: [Double], n: Int) -> [[Complex]] {
    (0..<n).map { row in
        var vector: [Complex] = []
        var col = 0
        while col < n {
            let real = vx[row + n * col]
            if wi[col] == 0 {
                vector.append(Complex(real, 0))
                col += 1
            } else {
                let imag = vx[row + n * (col + 1)]
                vector.append(Complex(real, imag))
                vector.append(Complex(real, -imag))
                col += 2
            }
        }
        return vector
    }
}

/// Wraps a real column-major eigenvector matrix as `[[Complex]]`.
func realVectors(_ vx: [Double], n: Int) -> [[Complex]] {
    (0..<n).map { row in
        (0..<n).map { col in Complex(vx[row + n * col], 0) }
    }
}
