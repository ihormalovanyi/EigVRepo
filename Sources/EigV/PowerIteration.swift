import Accelerate

/// The dominant eigenvalue of a matrix together with its (unit-norm) eigenvector.
public struct EigenPair: Equatable {

    /// The eigenvalue (a Rayleigh quotient, so real for the dominant pair of a
    /// matrix whose dominant eigenvalue is real).
    public let value: Double

    /// The corresponding eigenvector, normalised to unit length.
    public let vector: [Double]

    public init(value: Double, vector: [Double]) {
        self.value = value
        self.vector = vector
    }

}

/// Computes the dominant (largest-magnitude) eigenpair of a real square matrix
/// using power iteration.
///
/// This is the right tool when you only need the top eigenvector — PageRank,
/// the stationary distribution of a Markov chain, the leading principal
/// component, etc. — and is far cheaper than a full `eig` decomposition. The
/// heavy step is a matrix–vector product (`vDSP_mmulD`), which is exactly the
/// operation that also parallelises well on a GPU (see `EigVMetal`).
///
/// Assumes the matrix has a single dominant eigenvalue that is real (the usual
/// case for the applications above). The starting vector is the (normalised)
/// all-ones vector, so the result is deterministic.
///
/// - Parameters:
///   - matrix: A square matrix represented as an array of rows.
///   - maxIterations: Maximum number of iterations before giving up.
///   - tolerance: Convergence threshold on the change of the eigenvalue estimate.
/// - Throws: `EigError.nonSquareMatrixInput` or `EigError.didNotConverge`.
/// - Returns: The dominant eigenvalue and its unit eigenvector.
public func dominantEigenpair(_ matrix: [[Double]], maxIterations: Int = 1000, tolerance: Double = 1e-10) throws(EigError) -> EigenPair {
    let n = matrix.count
    guard n > 0, matrix.allSatisfy({ $0.count == n }) else {
        throw EigError.nonSquareMatrixInput
    }

    let a = matrix.flatMap { $0 }                       // row-major n*n
    var x = normalized([Double](repeating: 1, count: n))
    var y = [Double](repeating: 0, count: n)
    var lambda = 0.0

    for _ in 0..<maxIterations {
        // y = A·x  (A is n×n, x is n×1 — row-major matrix·vector product)
        vDSP_mmulD(a, 1, x, 1, &y, 1, vDSP_Length(n), 1, vDSP_Length(n))

        // Rayleigh quotient λ ≈ xᵀ·A·x (x has unit norm).
        var nextLambda = 0.0
        vDSP_dotprD(x, 1, y, 1, &nextLambda, vDSP_Length(n))

        x = normalized(y)

        if abs(nextLambda - lambda) <= tolerance {
            return EigenPair(value: nextLambda, vector: x)
        }
        lambda = nextLambda
    }

    throw EigError.didNotConverge
}

/// Returns a copy of `v` scaled to unit Euclidean norm (unchanged if zero).
func normalized(_ v: [Double]) -> [Double] {
    var sumOfSquares = 0.0
    vDSP_svesqD(v, 1, &sumOfSquares, vDSP_Length(v.count))
    let norm = sumOfSquares.squareRoot()
    guard norm > 0 else { return v }

    var out = [Double](repeating: 0, count: v.count)
    var inverse = 1.0 / norm
    vDSP_vsmulD(v, 1, &inverse, &out, 1, vDSP_Length(v.count))
    return out
}
