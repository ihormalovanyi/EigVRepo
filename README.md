# EigV

EigV is a lightweight Swift package for computing the **eigenvalues and eigenvectors** of a real square matrix, built on Apple's Accelerate framework (LAPACK + vDSP).

Eigenvalues/eigenvectors are the fundamental step behind Google's PageRank, a lot of ML (PCA, spectral methods), Markov processes, and plenty of physics/quantum mechanics. Python does it in one line because NumPy wraps LAPACK; EigV gives you the same LAPACK power natively in Swift.

## Features

- **`eig(_:left:right:)`** — full eigendecomposition of a real square matrix.
  - **Symmetric matrices** are detected automatically and routed to LAPACK's divide-and-conquer solver `dsyevd` — faster and more accurate, with real eigenvalues and orthonormal eigenvectors.
  - **Non-symmetric matrices** use the general solver `dgeev`, reconstructing complex conjugate eigenpairs from LAPACK's packed real/imaginary storage.
  - Uses LAPACK's **optimal workspace query** so larger matrices take the fast blocked path instead of the unblocked minimum.
- **`dominantEigenpair(_:maxIterations:tolerance:)`** — power iteration for the largest-magnitude eigenpair. The right tool when you only need the top eigenvector (PageRank, a Markov stationary distribution, the leading principal component) and far cheaper than a full decomposition.
- **`EigVMetal` (experimental)** — a GPU prototype of power iteration on Metal Performance Shaders. See the GPU note below.

Eigenvectors follow NumPy's convention: the `k`-th eigenvector is the `k`-th column of the returned matrix, i.e. `[result[0][k], result[1][k], …]`.

## Platforms

Apple platforms only — Accelerate is Apple-only (macOS 13.3+, iOS 16.4+, macCatalyst 16.4+). The experimental Metal target additionally requires a Metal-capable GPU.

## Usage

```swift
import EigV

// Eigenvalues (and right eigenvectors by default).
let result = try eig([[2.0, 1.0],
                      [1.0, 2.0]])
print(result.values)          // [1.0+0.0j, 3.0+0.0j]

// Only the dominant eigenpair (e.g. PageRank-style problems).
let pair = try dominantEigenpair([[0.0, 1.0],
                                  [1.0, 1.0]])
print(pair.value, pair.vector)
```

## A note on performance and GPU / Metal

**vs. Python.** NumPy's `numpy.linalg.eig` also calls LAPACK `dgeev` under the hood, so any speed difference is mostly Python interpreter/marshaling overhead, not a better algorithm. On Apple Silicon, Accelerate's LAPACK runs on the AMX matrix units and is already excellent for the sizes most people use.

**Can a GPU make the full decomposition faster? For the general (non-symmetric) problem, not realistically:**

- Metal Performance Shaders has **no eigensolver** — only LU, Cholesky and solves. You would have to implement the QR algorithm yourself in Metal shaders.
- The Hessenberg reduction + shifted QR iteration is inherently **sequential and BLAS-2 bound** — a poor fit for GPUs (this is why even cuSOLVER long lacked a non-symmetric eigensolver and MAGMA does it hybrid CPU/GPU).
- The Metal Shading Language has **no `double` (FP64)** — Apple GPUs are FP32/FP16 — so a Metal eigensolver would lose precision, which matters for the ill-conditioned problems eig is often used on.
- For a single call, **CPU↔GPU transfer overhead** usually erases any gain.

**Where the GPU does help is the level above.** Power iteration / Lanczos are just repeated matrix–vector products, which parallelise beautifully. That is why `dominantEigenpair` exists, and why the experimental `EigVMetal` target runs power iteration on MPS (Float32). For very large matrices kept resident on the GPU that path can win; for typical sizes the CPU paths are faster. `EigVMetal` is a prototype and is not exercised by CI — verify it on a Mac before relying on it.

## Support

You can Buy Me a Coffee — it helps me keep doing cool stuff and writing it up here:

https://buymeacoffee.com/swiua
