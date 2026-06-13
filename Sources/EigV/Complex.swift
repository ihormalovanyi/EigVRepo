/// A minimal complex-number value used to express eigenvalues and the
/// components of (possibly complex) eigenvectors.
public struct Complex: CustomStringConvertible, Equatable {

    /// The real part of the complex number.
    public let real: Double

    /// The imaginary part of the complex number.
    public let imaginary: Double

    public init(_ real: Double, _ imaginary: Double) {
        self.real = real
        self.imaginary = imaginary
    }

    /// The modulus (absolute value) of the complex number.
    public var magnitude: Double {
        (real * real + imaginary * imaginary).squareRoot()
    }

    /// Compares two complex numbers component-wise within an absolute tolerance.
    ///
    /// Eigenvalue computations are floating-point and rarely bit-exact, so this
    /// should be preferred over `==` when validating results.
    public func isApproximatelyEqual(to other: Complex, tolerance: Double = 1e-9) -> Bool {
        abs(real - other.real) <= tolerance && abs(imaginary - other.imaginary) <= tolerance
    }

    /// A textual representation in the form `a+bj` (matching NumPy's convention).
    public var description: String {
        let sign = imaginary.sign == .minus ? "-" : "+"
        return "\(real)\(sign)\(abs(imaginary))j"
    }

}
