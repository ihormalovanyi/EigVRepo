import Testing
@testable import EigV

#if os(macOS)

// Eigenvalues are floating-point and have no guaranteed order, so compare as
// sets within a tolerance rather than with bit-exact `==`.
private func sortedValues(_ values: [Complex]) -> [Complex] {
    values.sorted { ($0.real, $0.imaginary) < ($1.real, $1.imaginary) }
}

private func approxEqual(_ lhs: [Complex], _ rhs: [Complex], tolerance: Double = 1e-9) -> Bool {
    guard lhs.count == rhs.count else { return false }
    return zip(sortedValues(lhs), sortedValues(rhs)).allSatisfy {
        $0.isApproximatelyEqual(to: $1, tolerance: tolerance)
    }
}

@Suite struct EigVTests {

    @available(macOS 13.3, *)
    @Test func diagonalMatrixEigenvalues() throws {
        let result = try eig([[1.0, 0.0], [0.0, 2.0]])
        #expect(approxEqual(result.values, [Complex(1, 0), Complex(2, 0)]))
    }

    @available(macOS 13.3, *)
    @Test func symmetricMatrixEigenvalues() throws {
        let result = try eig([[2.0, 1.0], [1.0, 2.0]])
        #expect(approxEqual(result.values, [Complex(1, 0), Complex(3, 0)]))
    }

    @available(macOS 13.3, *)
    @Test func nonSquareMatrixThrows() {
        #expect(throws: EigError.nonSquareMatrixInput) {
            try eig([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        }
    }

    @available(macOS 13.3, *)
    @Test func complexEigenvalues() throws {
        let result = try eig([[0.0, -1.0], [1.0, 0.0]])
        #expect(approxEqual(result.values, [Complex(0, 1), Complex(0, -1)]))
    }

    @available(macOS 13.3, *)
    @Test func eigenvectorsRequested() throws {
        let result = try eig([[2.0, 0.0], [0.0, 3.0]], left: true, right: true)
        #expect(result.left != nil)
        #expect(result.right != nil)
        #expect(result.right?.count == 2)
    }

    @available(macOS 13.3, *)
    @Test func emptyMatrixReturnsEmpty() throws {
        let result = try eig([[Double]]())
        #expect(result.values.isEmpty)
    }

    @available(macOS 13.3, *)
    @Test func dominantEigenpairDiagonal() throws {
        let pair = try dominantEigenpair([[2.0, 0.0], [0.0, 3.0]])
        #expect(abs(pair.value - 3.0) < 1e-6)
        #expect(pair.vector.count == 2)
    }

    @available(macOS 13.3, *)
    @Test func dominantEigenpairSymmetric() throws {
        let pair = try dominantEigenpair([[2.0, 1.0], [1.0, 2.0]])
        #expect(abs(pair.value - 3.0) < 1e-6)
    }

    @available(macOS 13.3, *)
    @Test func dominantEigenpairMatchesEig() throws {
        let matrix = [[4.0, 1.0], [2.0, 3.0]]
        let all = try eig(matrix).values
        let dominant = all.max { $0.magnitude < $1.magnitude }!
        let pair = try dominantEigenpair(matrix)
        #expect(abs(dominant.real - pair.value) < 1e-6)
        #expect(abs(dominant.imaginary) < 1e-9)
    }

    @Test func isSymmetricDetection() {
        #expect(isSymmetric([[1.0, 2.0], [2.0, 1.0]]))
        #expect(!isSymmetric([[1.0, 2.0], [3.0, 1.0]]))
    }

    @Test func complexApproximateEquality() {
        #expect(Complex(1, 2).isApproximatelyEqual(to: Complex(1, 2 + 1e-12)))
        #expect(!Complex(1, 2).isApproximatelyEqual(to: Complex(1, 3)))
    }
}

#endif
