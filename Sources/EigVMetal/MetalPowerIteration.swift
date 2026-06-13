// EXPERIMENTAL — GPU power iteration via Metal Performance Shaders.
//
// This target demonstrates the one part of eigenvalue work that *does* map well
// onto a GPU: repeated matrix–vector products (power iteration). It deliberately
// uses Float32 because the Metal Shading Language has no Float64 (`double`) —
// Apple GPUs are FP32/FP16 only — so expect lower precision than the CPU paths
// in the `EigV` target.
//
// It is a prototype: for a single call the CPU↔GPU transfer and the per-iteration
// CPU normalisation usually outweigh any benefit; it pays off only for very large
// matrices kept resident on the GPU. It has NOT been compiled/run in CI — verify
// on a Mac with a Metal-capable GPU before relying on it.

#if canImport(MetalPerformanceShaders)
import Metal
import MetalPerformanceShaders

/// Errors thrown by the experimental Metal power-iteration routine.
public enum MetalEigError: Error {
    /// No Metal device / command queue is available.
    case noDevice
    /// A Metal buffer or command buffer could not be created.
    case allocationFailed
    /// The input was not a non-empty square matrix.
    case invalidInput
    /// Power iteration did not converge within the iteration budget.
    case didNotConverge
}

/// Computes the dominant eigenvalue/eigenvector of a real square matrix using
/// power iteration, with the matrix–vector product running on the GPU via
/// `MPSMatrixVectorMultiplication` (Float32).
///
/// - Parameters:
///   - matrix: A square matrix of `Float` rows.
///   - maxIterations: Maximum number of iterations.
///   - tolerance: Convergence threshold on the eigenvalue estimate.
/// - Returns: The dominant eigenvalue and its unit eigenvector (Float32).
@available(macOS 13.0, iOS 16.0, macCatalyst 16.0, *)
public func metalDominantEigenpair(_ matrix: [[Float]], maxIterations: Int = 1000, tolerance: Float = 1e-5) throws -> (value: Float, vector: [Float]) {
    let n = matrix.count
    guard n > 0, matrix.allSatisfy({ $0.count == n }) else {
        throw MetalEigError.invalidInput
    }

    guard let device = MTLCreateSystemDefaultDevice(),
          let queue = device.makeCommandQueue() else {
        throw MetalEigError.noDevice
    }

    // --- Upload the matrix (row-major, honouring MPS' required row stride). ---
    let aData = matrix.flatMap { $0 }
    let rowBytes = MPSMatrixDescriptor.rowBytes(forColumns: n, dataType: .float32)
    let matrixDescriptor = MPSMatrixDescriptor(rows: n, columns: n, rowBytes: rowBytes, dataType: .float32)

    guard let aBuffer = device.makeBuffer(length: rowBytes * n, options: .storageModeShared) else {
        throw MetalEigError.allocationFailed
    }
    let aContents = aBuffer.contents()
    for row in 0..<n {
        let rowPointer = aContents.advanced(by: row * rowBytes).assumingMemoryBound(to: Float.self)
        for col in 0..<n {
            rowPointer[col] = aData[row * n + col]
        }
    }
    let matrixA = MPSMatrix(buffer: aBuffer, descriptor: matrixDescriptor)

    // --- Input/output vectors (shared storage so the CPU can read them back). ---
    let vectorDescriptor = MPSVectorDescriptor(length: n, dataType: .float32)
    let vectorBytes = n * MemoryLayout<Float>.stride
    guard let xBuffer = device.makeBuffer(length: vectorBytes, options: .storageModeShared),
          let yBuffer = device.makeBuffer(length: vectorBytes, options: .storageModeShared) else {
        throw MetalEigError.allocationFailed
    }

    let xPointer = xBuffer.contents().assumingMemoryBound(to: Float.self)
    let yPointer = yBuffer.contents().assumingMemoryBound(to: Float.self)

    // Start from the normalised all-ones vector.
    let start = 1.0 / Float(n).squareRoot()
    for i in 0..<n { xPointer[i] = start }

    let vectorX = MPSVector(buffer: xBuffer, descriptor: vectorDescriptor)
    let vectorY = MPSVector(buffer: yBuffer, descriptor: vectorDescriptor)
    let matVec = MPSMatrixVectorMultiplication(device: device, rows: n, columns: n)

    var lambda: Float = 0

    for _ in 0..<maxIterations {
        guard let commandBuffer = queue.makeCommandBuffer() else {
            throw MetalEigError.allocationFailed
        }
        matVec.encode(commandBuffer: commandBuffer, inputMatrix: matrixA, inputVector: vectorX, resultVector: vectorY)
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()

        // Rayleigh quotient and normalisation on the CPU (shared memory).
        var dot: Float = 0
        var sumOfSquares: Float = 0
        for i in 0..<n {
            dot += xPointer[i] * yPointer[i]
            sumOfSquares += yPointer[i] * yPointer[i]
        }
        let norm = sumOfSquares.squareRoot()
        guard norm > 0 else { throw MetalEigError.didNotConverge }

        let inverse = 1.0 / norm
        for i in 0..<n { xPointer[i] = yPointer[i] * inverse }

        if abs(dot - lambda) <= tolerance {
            return (dot, (0..<n).map { xPointer[$0] })
        }
        lambda = dot
    }

    throw MetalEigError.didNotConverge
}
#endif
