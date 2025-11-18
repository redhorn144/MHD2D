import numpy as np
from scipy.linalg import cholesky, eigh
from numba import jit


def zwuni(N):
    """
    Computes the N+1 uniform nodes z and weights w on [-1,1].

    Parameters:
        N (int): Number of intervals (will produce N+1 nodes).

    Returns:
        z (np.ndarray): Uniform nodes on [-1,1], shape (N+1,).
        w (np.ndarray): Corresponding weights, shape (N+1,).
    """
    n = N + 1
    z = np.linspace(-1, 1, n)
    w = np.full(n, 2 / N)
    w[0] *= 0.5
    w[-1] *= 0.5
    return z, w

def zwgll(p):

    """
    Computes the p+1 Gauss-Lobatto-Legendre nodes z on [-1,1]
    and the corresponding weights w.

    Parameters:
        p (int): Degree of Legendre polynomial.

    Returns:
        z (np.ndarray): GLL nodes on [-1,1], shape (p+1,).
        w (np.ndarray): Corresponding weights, shape (p+1,).
    """
    n = p + 1
    z = np.zeros(n)
    w = np.zeros(n)
    z[0] = -1
    z[-1] = 1

    if p > 1:
        if p == 2:
            z[1] = 0
        else:
            M = np.zeros((p-1, p-1))
            for i in range(p-2):
                val = 0.5 * np.sqrt((i+1)*(i+3)/((i+1.5)*(i+2.5)))
                M[i, i+1] = val
                M[i+1, i] = val
            z[1:p] = np.sort(np.linalg.eigvalsh(M))
    # Compute weights
    w[0] = 2 / (p * n)
    w[-1] = w[0]
    for i in range(1, p):
        x = z[i]
        z0 = 1.0
        z1 = x
        for j in range(1, p):
            z2 = x * z1 * (2*j+1)/(j+1) - z0 * j/(j+1)
            z0 = z1
            z1 = z2
        w[i] = 2 / (p * n * z2 * z2)
    return z, w

def lin_interp_mat(xo, xi):

    """
    Compute the linear interpolation matrix from xi to xo.

    Parameters:
        xo (np.ndarray): Output nodes (interpolation points).
        xi (np.ndarray): Input nodes (original grid).

    Returns:
        J (np.ndarray): Interpolation matrix of shape (len(xo), len(xi)).
    """
    xo = np.asarray(xo)
    xi = np.asarray(xi)
    isort = np.argsort(xo)
    xo_sorted = xo[isort]
    m = len(xo)
    n = len(xi)
    J = np.zeros((m, n))

    j0 = 0
    j1 = 1
    x0 = xi[j0]
    x1 = xi[j1]
    for i in range(m):
        while j1 < n - 1 and xo_sorted[i] > x1:
            j0 = j1
            j1 = j0 + 1
            x0 = x1
            x1 = xi[j1]
        J[i, j0] = (xo_sorted[i] - x1) / (x0 - x1)
        J[i, j1] = 1 - J[i, j0]
    # Undo sorting
    J_unsorted = np.zeros_like(J)
    J_unsorted[isort, :] = J
    return J_unsorted

def interp_mat(xo, xi):
    """
    Compute the interpolation matrix from xi to xo using the fast evaluation scheme.

    Parameters:
        xo (np.ndarray): Output nodes (interpolation points).
        xi (np.ndarray): Input nodes (original grid).

    Returns:
        J (np.ndarray): Interpolation matrix of shape (len(xo), len(xi)).
    """
    xo = np.asarray(xo)
    xi = np.asarray(xi)
    no = len(xo)
    ni = len(xi)

    # Compute barycentric weights
    a = np.ones(ni)
    for i in range(ni):
        for j in range(i):
            a[i] *= (xi[i] - xi[j])
        for j in range(i + 1, ni):
            a[i] *= (xi[i] - xi[j])
    a = 1.0 / a

    J = np.zeros((no, ni))
    for i in range(no):
        x = xo[i]
        s = np.ones(ni)
        t = np.ones(ni)
        for j in range(1, ni):
            s[j] = s[j - 1] * (x - xi[j - 1])
            t[ni - 1 - j] = t[ni - j] * (x - xi[ni - j])
        J[i, :] = a * s * t
    return J

def femhat(N, igll):
    """
    1D FEM Stiffness, Mass, and Convection matrix analogies to semhat.

    Parameters:
        N (int): Number of intervals (polynomial degree).
        igll (int): If 1, use GLL nodes; else use uniform nodes.

    Returns:
        Ah, Bh, Ch, Dh (np.ndarray): FEM matrices (n x n).
        z (np.ndarray): Nodes.
        w (np.ndarray): Weights (diagonal of Bh).
    """
    if igll == 1:
        z, w = zwgll(N)
    else:
        z, w = zwuni(N)

    consistent = True  # Will produce zeros on diagonal of Dh.
    n = N + 1

    Ah = np.zeros((n, n))
    Bh = np.zeros((n, n))
    Ch = np.zeros((n, n))
    Dh = np.zeros((n, n))
    Bf = np.zeros((n, n))

    for e in range(N):
        i0 = e
        i1 = e + 1
        h = z[i1] - z[i0]
        hi = 1.0 / h

        Ah[i0, i0] += hi
        Ah[i0, i1] -= hi
        Ah[i1, i0] -= hi
        Ah[i1, i1] += hi

        Bf[i0, i0] += 2 * h / 3
        Bf[i0, i1] += h / 3
        Bf[i1, i0] += h / 3
        Bf[i1, i1] += 2 * h / 3

        Bh[i0, i0] += h
        Bh[i1, i1] += h

        Ch[i0, i0] -= 1
        Ch[i0, i1] += 1
        Ch[i1, i0] -= 1
        Ch[i1, i1] += 1

        if consistent:
            Dh[i0, i0] -= 1
            Dh[i0, i1] += 1
            Dh[i1, i0] -= 1
            Dh[i1, i1] += 1
        else:
            Dh[i0, i0] -= hi
            Dh[i0, i1] += hi
            Dh[i1, i0] -= hi
            Dh[i1, i1] += hi

    # Symmetrize Ah
    Ah = (Ah + Ah.T) / 2
    Bh = Bh.copy()
    Ch = Ch.copy()
    Dh = Dh.copy()
    w = np.diag(Bh)

    if consistent:
        Dh = np.linalg.solve(Bh, Dh)

    Ah = (Ah + Ah.T) / 2
    Bh = Bh.copy()
    Ch = Ch.copy()
    Dh = Dh.copy()

    return Ah, Bh, Ch, Dh, z, w

def deriv_mat(x):
    """
    Compute the polynomial interpolation derivative matrix from x to x.

    Parameters:
        x (np.ndarray): Nodes.

    Returns:
        d (np.ndarray): Derivative matrix.
    """
    x = np.asarray(x)
    n = len(x)
    a = np.ones(n)
    s = 4 / (np.max(x) - np.min(x))
    d = x[:, None] - x[None, :]

    for i in range(n):
        for j in range(i):
            a[i] *= s * d[i, j]
        for j in range(i + 1, n):
            a[i] *= s * d[i, j]
    a = 1.0 / a

    np.fill_diagonal(d, 1.0)
    d = 1.0 / d

    dd = np.zeros(n)
    for i in range(n):
        d[i, i] = 0.0
        dd[i] = np.sum(d[i, :])

    for j in range(n):
        xj = x[j]
        aj = a[j]
        adx = a * (x - xj)
        adx[j] = 1.0
        d[:, j] = aj / adx
        d[j, j] = dd[j]

    return d

def semhat(N):
    """
    Compute the single element 1D SEM Stiffness, Mass, and Convection matrices,
    as well as the points and weights for a polynomial of degree N.

    Returns:
        Ah, Bh, Ch, Dh, z, w
    """
    z, w = zwgll(N)
    Bh = np.diag(w)
    Dh = deriv_mat(z)
    Ah = Dh.T @ Bh @ Dh
    Ch = Bh @ Dh
    return Ah, Bh, Ch, Dh, z, w

def semtranslate(N, a, b):
    """
    Compute the single element 1D SEM Stiffness, Mass, and Convection matrices,
    as well as the points and weights for a polynomial of degree N on [a,b].

    Parameters:
        N (int): Polynomial degree.
        a (float): Left endpoint of the interval.
        b (float): Right endpoint of the interval.
    Returns:
        Ah, Bh, Ch, Dh, z, w
    """
    Ah, Bh, Ch, Dh, z, w = semhat(N)
    h = b - a
    Dh = 2 / h * Dh
    Ah = 2 / h * Ah
    Bh = h / 2 * Bh
    Ch = 2 / h * Ch
    z = (b - a) / 2 * z + (a + b) / 2
    w = h / 2 * w
    return Ah, Bh, Ch, Dh, z, w

def gen_eig_ortho(A, B):
    """
    Return matrix of eigenvectors S and eigenvalues Lam.
    
    The columns of S are the eigenvectors, sk, k=1,...,n
    The eigenvectors are orthonormalized w.r.t. the B inner-product:
    sj^T B sk = delta_jk
    
    Parameters:
        A (np.ndarray): Matrix A in generalized eigenvalue problem.
        B (np.ndarray): Matrix B in generalized eigenvalue problem.
    
    Returns:
        S (np.ndarray): Matrix of eigenvectors.
        Lam (np.ndarray): Vector of eigenvalues.
    """
    # Ensure matrices are symmetric
    A = (A + A.T) / 2
    B = (B + B.T) / 2
    
    # Solve generalized eigenvalue problem
    lam, S = eigh(A, B)
    
    # Sort eigenvalues and eigenvectors
    i = np.argsort(lam)
    lam = lam[i]
    S = S[:, i]
    
    # Orthonormalize eigenvectors w.r.t. B inner product
    # S = S / chol(S^T * B * S)
    C = cholesky(S.T @ B @ S)
    S = np.linalg.solve(C.T, S.T).T
    
    # Second orthogonalization (may not be necessary but follows original)
    C = cholesky(S.T @ B @ S)
    S = np.linalg.solve(C.T, S.T).T
    
    return S, lam


@jit(nopython=True, cache=True)
def advect(U, Cr, Cs, Jh, Dt):
    """
    Compute advection operator CdU.
    
    Parameters:
        U (np.ndarray): Input field.
        Cr (np.ndarray): Convection matrix in r-direction.
        Cs (np.ndarray): Convection matrix in s-direction.
        Jh (np.ndarray): Interpolation matrix.
        Dt (np.ndarray): Derivative matrix transpose.
    
    Returns:
        CdU (np.ndarray): Advected field.
    """
    CdU = Jh.T @ (Cr * (Dt @ U @ Jh.T) + Cs * (Jh @ U @ Dt.T)) @ Jh
    return CdU

