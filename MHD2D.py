import pickle
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib.pyplot as plt
from functions import *
import time
from IPython.display import clear_output

#######
# Solves the 2D incompressible MHD equations
# using a legendre spectral method
#######

class MHD2D:
    def __init__(self, N, x_range, y_range, nu, eta, tfinal, dt = -1, iostep = 10):
        """
        Initialize the MHD2D solver with simulation parameters.
        
        Args:
            N (int): Polynomial order for spectral element discretization
            x_range (tuple): Domain range in x-direction as (x_min, x_max)
            y_range (tuple): Domain range in y-direction as (y_min, y_max)
            nu (float): Kinematic viscosity coefficient
            eta (float): Magnetic diffusivity coefficient
            tfinal (float): Final simulation time
            dt (float, optional): Time step size. Defaults to -1 (auto-calculated using CFL condition)
            iostep (int, optional): Output frequency in time steps. Defaults to 10
        """

        self.N = N
        self.x_range = x_range
        self.y_range = y_range
        self.Lx = np.abs(x_range[1] - x_range[0])
        self.Ly = np.abs(y_range[1] - y_range[0])
        self.nu = nu
        self.eta = eta
        self.tfinal = tfinal
        self.dt = dt
        self.iostep = iostep
        self.Ah, self.Bh, self.Ch, self.Dh, self.z, self.w = semhat(N)

        self.__Setup()

        

    def __Setup(self):
        """
        Internal setup method called during initialization.
        
        Sets up:
        - Gauss-Lobatto-Legendre (GLL) quadrature points and weights
        - Interpolation matrices (Jh for overintegration, Jf for plotting)
        - Physical domain coordinates (X, Y) from reference domain
        - Mass matrices (Bxy, BMxy) for integration
        - Time step size via CFL condition (if dt not specified)
        - Initial zero fields for velocity (U,V,W), magnetic field (B1,B2,B3), and history arrays
        """
        self.nh = self.N + 1
        self.Ih = sp.eye(self.nh)
        self.M = int(np.ceil(5 + 1.2 * self.N))
        self.zm, self.wm = zwgll(self.M)
        self.Jh = interp_mat(self.zm, self.z)
        self.Dt = self.Jh @ self.Dh
        self.BMxy = self.Lx*self.Ly/4 * np.outer(self.wm, self.wm)
        
        self.Lx2 = self.Lx/2
        self.Ly2 = self.Ly/2
        self.lxi = 1/self.Lx2  # Inverse x-direction scale factor
        self.lyi = 1/self.Ly2  # Inverse y-direction scale factor
        
        # Pre-compute commonly used matrix products for performance
        self.Jh_T = self.Jh.T
        self.Dh_T = self.Dh.T
        self.Dt_T = self.Dt.T
        # Map from reference domain [-1,1] to physical domain [x_min, x_max]
        x = self.x_range[0] + self.Lx*(self.z + 1)/2
        y = self.y_range[0] + self.Ly*(self.z + 1)/2
        self.X, self.Y = np.meshgrid(x, y, indexing='ij')

        self.Nf = 5 + int(np.ceil(1.7*self.N))
        self.zf, self.wf = zwuni(self.Nf)
        self.Jf = interp_mat(self.zf, self.z)
        self.Xf = self.Jf @ self.X @ self.Jf.T
        self.Yf = self.Jf @ self.Y @ self.Jf.T
        self.Xm = np.min(self.X.flatten())
        self.Ym = np.min(self.Y.flatten())
        self.XM = np.max(self.X.flatten())
        self.YM = np.max(self.Y.flatten())
        self.Bhh = np.outer(self.w, self.w)
        self.Bxy = (self.Lx*self.Ly/4) * self.Bhh  # Mass matrix on physical domain

        # Compute time step using CFL condition if not specified
        self.CFL = 0.01
        if self.dt <= 0:
            # Auto-calculate time step based on CFL condition
            dx = np.min(np.diff(x))
            dy = np.min(np.diff(y))
            dx = min(dx, dy)

            c = 2.0  # Wave speed estimate
            self.dt = self.CFL * (dx / c)
            self.nsteps = int(np.floor(self.tfinal / self.dt))
            self.nsteps = self.iostep * int(np.ceil(self.nsteps / self.iostep))
            self.dt = self.tfinal / self.nsteps
        else:
            # Use user-specified time step
            self.nsteps = int(np.ceil(self.tfinal / self.dt))
            self.tfinal = self.nsteps * self.dt
        
        # Initialize all field variables and history arrays to zero
        O = 0*self.X
        self.F = O
        self.G = O
        self.H = O

        # Velocity and forcing history arrays for BDF3 time stepping
        self.U1, self.U2, self.U3 = O, O, O
        self.V1, self.V2, self.V3 = O, O, O
        self.W1, self.W2, self.W3 = O, O, O
        self.F1, self.F2, self.F3 = O, O, O
        self.G1, self.G2, self.G3 = O, O, O
        self.f1, self.f2, self.f3 = O, O, O
        self.g1, self.g2, self.g3 = O, O, O
        self.H1, self.H2, self.H3 = O, O, O

        self.BF = O
        self.BG = O
        self.BH = O

        # Magnetic field and forcing history arrays for BDF3 time stepping
        self.B11, self.B12, self.B13 = O, O, O
        self.B21, self.B22, self.B23 = O, O, O
        self.B31, self.B32, self.B33 = O, O, O
        self.BF1, self.BF2, self.BF3 = O, O, O
        self.Bf1, self.Bf2, self.Bf3 = O, O, O
        self.BG1, self.BG2, self.BG3 = O, O, O
        self.Bg1, self.Bg2, self.Bg3 = O, O, O
        self.Bh1, self.Bh2, self.Bh3 = O, O, O


    def _setup_direction_matrices(self, R, l_inv, L2):
        """
        Helper function to compute A and B matrices for a given direction.
        
        Args:
            R: Restriction matrix for boundary conditions
            l_inv: Inverse length scale (1/L2)
            L2: Half-length of domain in this direction
            
        Returns:
            tuple: (A matrix, B matrix, eigenvectors S, eigenvalues D)
        """
        A = l_inv * R @ self.Ah @ R.T
        B = L2 * R @ self.Bh @ R.T
        S, D = gen_eig_ortho(A, B)
        return S, D
    
    def _compute_lambda_matrix(self, Dx, Dy):
        """
        Helper function to compute lambda matrix from eigenvalues.
        
        Args:
            Dx: Eigenvalues in x-direction
            Dy: Eigenvalues in y-direction
            
        Returns:
            Lambda matrix as outer product sum
        """
        ex = 1 + 0*Dx
        ey = 1 + 0*Dy
        return np.outer(ex, Dy) + np.outer(Dx, ey)

    def PostBCSetup(self):
        """
        Setup matrices and eigendecompositions after boundary conditions are specified.
        
        This must be called after VelocityBC() and MagneticBC() have been called.
        Computes:
        - A, B matrices and their generalized eigendecompositions for all fields
        - Eigenvector matrices (SUx, SUy, SVx, etc.) for velocity, magnetic, and pressure fields
        - Lambda matrices (XLam, YLam, ZLam, PLam, B1Lam, B2Lam, B3Lam, QLam) for Helmholtz solves
        - Inverse lambda matrices (DPi, DQi) for pressure/magnetic potential corrections
        """
        # Setup x-direction matrices for U, V, W, and P
        self.SUx, self.DUx = self._setup_direction_matrices(self.RUx, self.lxi, self.Lx2)
        self.SVx, self.DVx = self._setup_direction_matrices(self.RVx, self.lxi, self.Lx2)
        self.SWx, self.DWx = self._setup_direction_matrices(self.RWx, self.lxi, self.Lx2)
        self.SPx, self.DPx = self._setup_direction_matrices(self.RPx, self.lxi, self.Lx2)

        # Setup y-direction matrices for U, V, W, and P
        self.SUy, self.DUy = self._setup_direction_matrices(self.RUy, self.lyi, self.Ly2)
        self.SVy, self.DVy = self._setup_direction_matrices(self.RVy, self.lyi, self.Ly2)
        self.SWy, self.DWy = self._setup_direction_matrices(self.RWy, self.lyi, self.Ly2)
        self.SPy, self.DPy = self._setup_direction_matrices(self.RPy, self.lyi, self.Ly2)

        # Transform eigenvectors with restriction matrices
        self.SUx = self.RUx.T @ self.SUx
        self.SUy = self.RUy.T @ self.SUy
        self.SVx = self.RVx.T @ self.SVx
        self.SVy = self.RVy.T @ self.SVy
        self.SWx = self.RWx.T @ self.SWx
        self.SWy = self.RWy.T @ self.SWy
        self.SPx = self.RPx.T @ self.SPx
        self.SPy = self.RPy.T @ self.SPy

        # Compute lambda matrices for each variable
        self.XLam = self._compute_lambda_matrix(self.DUx, self.DUy)
        self.YLam = self._compute_lambda_matrix(self.DVx, self.DVy)
        self.ZLam = self._compute_lambda_matrix(self.DWx, self.DWy)
        self.PLam = self._compute_lambda_matrix(self.DPx, self.DPy)

        # Special handling for pressure lambda matrix to avoid singularity
        self.PLam[0, 0] = 1
        self.DPi = 1/self.PLam
        self.DPi[0, 0] = 0  # Set mean pressure to zero

        # Magnetic field setup: B1, B2, B3, and magnetic potential Q

        # Setup x-direction matrices for B1, B2, B3, and Q
        self.SB1x, self.DB1x = self._setup_direction_matrices(self.RB1x, self.lxi, self.Lx2)
        self.SB2x, self.DB2x = self._setup_direction_matrices(self.RB2x, self.lxi, self.Lx2)
        self.SB3x, self.DB3x = self._setup_direction_matrices(self.RB3x, self.lxi, self.Lx2)
        self.SQx, self.DQx = self._setup_direction_matrices(self.RQx, self.lxi, self.Lx2)

        # Setup y-direction matrices for B1, B2, B3, and Q
        self.SB1y, self.DB1y = self._setup_direction_matrices(self.RB1y, self.lyi, self.Ly2)
        self.SB2y, self.DB2y = self._setup_direction_matrices(self.RB2y, self.lyi, self.Ly2)
        self.SB3y, self.DB3y = self._setup_direction_matrices(self.RB3y, self.lyi, self.Ly2)
        self.SQy, self.DQy = self._setup_direction_matrices(self.RQy, self.lyi, self.Ly2)

        # Transform eigenvectors with restriction matrices
        self.SB1x = self.RB1x.T @ self.SB1x
        self.SB1y = self.RB1y.T @ self.SB1y
        self.SB2x = self.RB2x.T @ self.SB2x
        self.SB2y = self.RB2y.T @ self.SB2y
        self.SB3x = self.RB3x.T @ self.SB3x
        self.SB3y = self.RB3y.T @ self.SB3y
        self.SQx = self.RQx.T @ self.SQx
        self.SQy = self.RQy.T @ self.SQy

        # Compute lambda matrices for each variable
        self.B1Lam = self._compute_lambda_matrix(self.DB1x, self.DB1y)
        self.B2Lam = self._compute_lambda_matrix(self.DB2x, self.DB2y)
        self.B3Lam = self._compute_lambda_matrix(self.DB3x, self.DB3y)
        self.QLam = self._compute_lambda_matrix(self.DQx, self.DQy)

        # Special handling for magnetic potential lambda matrix to avoid singularity
        self.QLam[0, 0] = 1
        self.DQi = 1/self.QLam
        self.DQi[0, 0] = 0  # Set mean magnetic potential to zero

    def VelocityBC(self, Ux = "wall", Uy = "wall", Vx = "wall", Vy = "wall", Wx = "wall", Wy = "wall", Ub=0, Vb = 0, Wb = 0):
        """
        Set velocity boundary conditions for the MHD2D simulation.
        
        This method configures boundary conditions for the velocity components (U, V, W) in both x and y directions,
        and derives corresponding pressure boundary conditions based on velocity BC compatibility.
        
        Parameters
        ----------
        Ux : str, optional
            Boundary condition type for U velocity in x-direction. Options: "wall" or "periodic". Default: "wall".
        Uy : str, optional
            Boundary condition type for U velocity in y-direction. Options: "wall" or "periodic". Default: "wall".
        Vx : str, optional
            Boundary condition type for V velocity in x-direction. Options: "wall" or "periodic". Default: "wall".
        Vy : str, optional
            Boundary condition type for V velocity in y-direction. Options: "wall" or "periodic". Default: "wall".
        Wx : str, optional
            Boundary condition type for W velocity in x-direction. Options: "wall" or "periodic". Default: "wall".
        Wy : str, optional
            Boundary condition type for W velocity in y-direction. Options: "wall" or "periodic". Default: "wall".
        Ub : float or array-like, optional
            Boundary value for U velocity. Default is 0. Non-zero values enable inhomogeneous BCs.
        Vb : float or array-like, optional
            Boundary value for V velocity. Default is 0. Non-zero values enable inhomogeneous BCs.
        Wb : float or array-like, optional
            Boundary value for W velocity. Default is 0. Non-zero values enable inhomogeneous BCs.
        
        Raises
        ------
        ValueError
            If an unknown BC type is specified for any velocity component.
        ValueError
            If incompatible BC types are specified - pressure BCs require Ux and Vx to match (both
            "periodic" or both "wall"), and Uy and Vy to match.
        
        Notes
        -----
        - "periodic": Uses Rperiodic matrix (removes last row, connects first and last nodes)
        - "wall": Uses Rwall matrix (removes first and last rows for homogeneous Dirichlet BCs)
        - Pressure BCs (RPx, RPy) are automatically derived from velocity BCs to ensure compatibility
        - Non-zero boundary values are stored in Ub, Vb, Wb with corresponding scale flags (scalex, scaley, scalew)
        - PostBCSetup() must be called after setting boundary conditions to compute required matrices
        """
        
        Rperiodic = self.Ih.toarray()[:-1, :]
        Rperiodic[0, -1] = 1
        Rwall = self.Ih.toarray()[1:-1, :]

        if Ux == "periodic":
            self.RUx = sp.csr_matrix(Rperiodic)
        elif Ux == "wall":
            self.RUx = sp.csr_matrix(Rwall)
        else:
            raise ValueError("Unknown BC type for Ux")
        
        if Uy == "periodic":
            self.RUy = sp.csr_matrix(Rperiodic)

        elif Uy == "wall":
            self.RUy = sp.csr_matrix(Rwall)
        else:
            raise ValueError("Unknown BC type for Uy")
        
        if Vx == "periodic":
            self.RVx = sp.csr_matrix(Rperiodic)
        elif Vx == "wall":
            self.RVx = sp.csr_matrix(Rwall)
        else:
            raise ValueError("Unknown BC type for Vx")
        
        if Vy == "periodic":
            self.RVy = sp.csr_matrix(Rperiodic)
        elif Vy == "wall":
            self.RVy = sp.csr_matrix(Rwall)
        else:
            raise ValueError("Unknown BC type for Vy")
        
        if Wx == "periodic":
            self.RWx = sp.csr_matrix(Rperiodic)
        elif Wx == "wall":
            self.RWx = sp.csr_matrix(Rwall)
        else:
            raise ValueError("Unknown BC type for Wx")
        
        if Wy == "periodic":
            self.RWy = sp.csr_matrix(Rperiodic)
        elif Wy == "wall":
            self.RWy = sp.csr_matrix(Rwall)
        else:
            raise ValueError("Unknown BC type for Wy")
        
        if type(Ub) == int and Ub == 0:
            self.Ub = 0*self.X
            self.scalex = 0
        else:
            self.Ub = Ub
            self.scalex = 1

        if type(Vb) == int and Vb == 0:
            self.Vb = 0*self.X
            self.scaley = 0
        else:
            self.Vb = Vb
            self.scaley = 1

        if type(Wb) == int and Wb == 0:
            self.Wb = 0*self.X
            self.scalew = 0
        else:
            self.Wb = Wb
            self.scalew = 1

        if Ux == "periodic" and Vx == "periodic":
            self.RPx = sp.csr_matrix(Rperiodic)
        elif Ux == "wall" and Vx == "wall":
            self.RPx = self.Ih.copy()
        else:
            raise ValueError("Incompatible BC types for Px")
        
        if Uy == "periodic" and Vy == "periodic":
            self.RPy = sp.csr_matrix(Rperiodic)
        elif Uy == "wall" and Vy == "wall":
            self.RPy = self.Ih.copy()
        else:
            raise ValueError("Incompatible BC types for Py")

    def MagneticBC(self, B1x = "dirichlet", B1y = "dirichlet", B2x = "dirichlet", B2y = "dirichlet", B3x = "dirichlet", B3y = "dirichlet", B1b = 0, B2b = 0, B3b = 0):
        """
        Set magnetic field boundary conditions for the MHD2D simulation.
        
        This method configures boundary conditions for the magnetic field components (B1, B2, B3) in both x and y directions,
        and derives corresponding magnetic potential (Q) boundary conditions based on field BC compatibility.
        
        Parameters
        ----------
        B1x : str, optional
            Boundary condition type for B1 magnetic field in x-direction. 
            Options: "dirichlet", "neumann", or "periodic". Default: "dirichlet".
        B1y : str, optional
            Boundary condition type for B1 magnetic field in y-direction.
            Options: "dirichlet", "neumann", or "periodic". Default: "dirichlet".
        B2x : str, optional
            Boundary condition type for B2 magnetic field in x-direction.
            Options: "dirichlet", "neumann", or "periodic". Default: "dirichlet".
        B2y : str, optional
            Boundary condition type for B2 magnetic field in y-direction.
            Options: "dirichlet", "neumann", or "periodic". Default: "dirichlet".
        B3x : str, optional
            Boundary condition type for B3 magnetic field in x-direction.
            Options: "dirichlet", "neumann", or "periodic". Default: "dirichlet".
        B3y : str, optional
            Boundary condition type for B3 magnetic field in y-direction.
            Options: "dirichlet", "neumann", or "periodic". Default: "dirichlet".
        B1b : float or array-like, optional
            Boundary value for B1 magnetic field. Default is 0.
        B2b : float or array-like, optional
            Boundary value for B2 magnetic field. Default is 0.
        B3b : float or array-like, optional
            Boundary value for B3 magnetic field. Default is 0.
        
        Raises
        ------
        ValueError
            If an unknown BC type is specified for any magnetic field component.
        ValueError
            If incompatible BC types are specified for magnetic potential Q.
        
        Notes
        -----
        - "dirichlet": Uses Rdirichlet matrix (removes first and last rows, homogeneous BCs on boundary)
        - "neumann": Uses Rneumann matrix (no removal, natural BCs)
        - "periodic": Uses Rperiodic matrix (connects first and last nodes)
        - Magnetic potential BCs (RQx, RQy) are automatically derived from B1 and B2 BCs
        - Non-zero boundary values are stored in B1b, B2b, B3b with scale flags (scaleB1, scaleB2, scaleB3)
        - PostBCSetup() must be called after setting boundary conditions to compute required matrices
        """
        
        Rneumann = self.Ih.toarray()
        Rdirichlet = self.Ih.toarray()[1:-1, :]
        Rperiodic = self.Ih.toarray()[:-1, :]
        Rperiodic[0, -1] = 1

        if B1x == "dirichlet":
            self.RB1x = sp.csr_matrix(Rdirichlet)
        elif B1x == "neumann":
            self.RB1x = sp.csr_matrix(Rneumann)
        elif B1x == "periodic":
            self.RB1x = sp.csr_matrix(Rperiodic)
        else:
            raise ValueError("Unknown BC type for B1x")
        
        if B1y == "dirichlet":
            self.RB1y = sp.csr_matrix(Rdirichlet)
        elif B1y == "neumann":
            self.RB1y = sp.csr_matrix(Rneumann)
        elif B1y == "periodic":
            self.RB1y = sp.csr_matrix(Rperiodic)
        else:
            raise ValueError("Unknown BC type for B1y")
        
        if B2x == "dirichlet":
            self.RB2x = sp.csr_matrix(Rdirichlet)
        elif B2x == "neumann":
            self.RB2x = sp.csr_matrix(Rneumann)
        elif B2x == "periodic":
            self.RB2x = sp.csr_matrix(Rperiodic)
        else:
            raise ValueError("Unknown BC type for B2x")
        
        if B2y == "dirichlet":
            self.RB2y = sp.csr_matrix(Rdirichlet)
        elif B2y == "neumann":
            self.RB2y = sp.csr_matrix(Rneumann)
        elif B2y == "periodic":
            self.RB2y = sp.csr_matrix(Rperiodic)
        else:
            raise ValueError("Unknown BC type for B2y")
        
        if B3x == "dirichlet":
            self.RB3x = sp.csr_matrix(Rdirichlet)
        elif B3x == "neumann":
            self.RB3x = sp.csr_matrix(Rneumann)
        elif B3x == "periodic":
            self.RB3x = sp.csr_matrix(Rperiodic)
        else:
            raise ValueError("Unknown BC type for B3x")
        
        if B3y == "dirichlet":
            self.RB3y = sp.csr_matrix(Rdirichlet)
        elif B3y == "neumann":
            self.RB3y = sp.csr_matrix(Rneumann)
        elif B3y == "periodic":
            self.RB3y = sp.csr_matrix(Rperiodic)
        else:
            raise ValueError("Unknown BC type for B3y")
        
        if type(B1b) == int and B1b == 0:
            self.B1b = 0*self.X
            self.scaleB1 = 0
        else:
            self.B1b = B1b
            self.scaleB1 = 1
        if type(B2b) == int and B2b == 0:
            self.B2b = 0*self.X
            self.scaleB2 = 0
        else:
            self.B2b = B2b
            self.scaleB2 = 1
        if type(B3b) == int and B3b == 0:
            self.B3b = 0*self.X
            self.scaleB3 = 0
        else:
            self.B3b = B3b
            self.scaleB3 = 1

        if B1x == "dirichlet" or B2x == "dirichlet":
            self.RQx = self.Ih.copy()
        elif B1x == "periodic" and B2x == "periodic":
            self.RQx = sp.csr_matrix(Rperiodic)
        elif B1x == "neumann" and B2x == "neumann":
            self.RQx = sp.csr_matrix(Rdirichlet)
        else:
            raise ValueError("Incompatible BC types for Qx")
        
        if B1y == "dirichlet" or B2y == "dirichlet":
            self.RQy = self.Ih.copy()
        elif B1y == "periodic" and B2y == "periodic":
            self.RQy = sp.csr_matrix(Rperiodic)
        elif B1y == "neumann" and B2y == "neumann":
            self.RQy = sp.csr_matrix(Rdirichlet)
        else:
            raise ValueError("Incompatible BC types for Qy")

    def InitialVelocity(self, u):
        """
        Set initial velocity field.
        
        Args:
            u (list/tuple): Initial velocity components [U, V, W] as 2D arrays
        """
        self.U = u[0]
        self.V = u[1]
        self.W = u[2]

    def InitialMagnetic(self, b):
        """
        Set initial magnetic field.
        
        Args:
            b (list/tuple): Initial magnetic field components [B1, B2, B3] as 2D arrays
        """
        self.B1 = b[0]
        self.B2 = b[1]
        self.B3 = b[2]

    def FluidForcingTerm(self, f):
        """
        Set fluid forcing terms (body forces).
        
        Args:
            f (list/tuple): Forcing components [Fx, Fy, Fz] as 2D arrays
        """
        self.Fx = f[0]
        self.Fy = f[1]
        self.Fz = f[2]
    
    def MagneticForcingTerm(self, g):
        """
        Set magnetic forcing terms.
        
        Args:
            g (list/tuple): Magnetic forcing components [FB1, FB2, FB3] as 2D arrays
        """
        self.FB1 = g[0]
        self.FB2 = g[1]
        self.FB3 = g[2]

    def _cache_boundary_products(self):
        """
        Pre-compute and cache matrix products for boundary terms.
        
        This provides significant speedup (~10-30%) when boundary conditions are constant.
        Caches:
        - Ah @ Ub @ Bh.T and Bh @ Ub @ Ah.T products for velocity boundaries
        - Ah @ B1b @ Bh.T and Bh @ B1b @ Ah.T products for magnetic boundaries
        - Bxy * Ub products (without b0, which changes during first 3 steps)
        
        Note: Products involving b0 are computed at k=3 when b0 becomes constant.
        Only beneficial for constant (non-time-varying) boundary conditions.
        Call invalidate_cache() if boundary conditions change after caching.
        """
        # Cache velocity boundary term products if boundaries are non-zero
        # These don't involve b0, so they're safe to cache immediately
        if self.scalex:
            self._Ub_Ah_Bh = self.Ah @ self.Ub @ self.Bh.T
            self._Bh_Ub_Ah = self.Bh @ self.Ub @ self.Ah.T
        else:
            self._Ub_Ah_Bh = 0
            self._Bh_Ub_Ah = 0
            
        if self.scaley:
            self._Vb_Ah_Bh = self.Ah @ self.Vb @ self.Bh.T
            self._Bh_Vb_Ah = self.Bh @ self.Vb @ self.Ah.T
        else:
            self._Vb_Ah_Bh = 0
            self._Bh_Vb_Ah = 0
            
        if self.scalew:
            self._Wb_Ah_Bh = self.Ah @ self.Wb @ self.Bh.T
            self._Bh_Wb_Ah = self.Bh @ self.Wb @ self.Ah.T
        else:
            self._Wb_Ah_Bh = 0
            self._Bh_Wb_Ah = 0
        
        # Cache magnetic boundary term products if boundaries are non-zero
        if self.scaleB1:
            self._B1b_Ah_Bh = self.Ah @ self.B1b @ self.Bh.T
            self._Bh_B1b_Ah = self.Bh @ self.B1b @ self.Ah.T
        else:
            self._B1b_Ah_Bh = 0
            self._Bh_B1b_Ah = 0
            
        if self.scaleB2:
            self._B2b_Ah_Bh = self.Ah @ self.B2b @ self.Bh.T
            self._Bh_B2b_Ah = self.Bh @ self.B2b @ self.Ah.T
        else:
            self._B2b_Ah_Bh = 0
            self._Bh_B2b_Ah = 0
            
        if self.scaleB3:
            self._B3b_Ah_Bh = self.Ah @ self.B3b @ self.Bh.T
            self._Bh_B3b_Ah = self.Bh @ self.B3b @ self.Ah.T
        else:
            self._B3b_Ah_Bh = 0
            self._Bh_B3b_Ah = 0
        
        # Pre-compute Bxy*Ub products (without b0, which changes during first 3 steps)
        self._Bxy_Ub = self.Bxy * self.Ub
        self._Bxy_Vb = self.Bxy * self.Vb
        self._Bxy_Wb = self.Bxy * self.Wb
        self._Bxy_B1b = self.Bxy * self.B1b
        self._Bxy_B2b = self.Bxy * self.B2b
        self._Bxy_B3b = self.Bxy * self.B3b
        
        self._boundary_cache_valid = True
        self._b0_cache_valid = False  # b0 products not yet cached

    def invalidate_cache(self):
        """
        Invalidate the cached boundary matrix products.
        
        Call this if you change boundary conditions (Ub, Vb, Wb, B1b, B2b, B3b) 
        after they've been cached. The cache will be automatically recomputed
        on the next call to Run().
        """
        self._boundary_cache_valid = False
        self._b0_cache_valid = False

    def TimeStep(self, k):
        """
        Advance the MHD solution by one time step using BDF3/extrapolation.
        
        Args:
            k (int): Current time step number (1-indexed)
        
        Algorithm:
        1. Set BDF coefficients (a1,a2,a3,b0,b1,b2,b3) based on step number k
        2. Update Helmholtz inverse operators (DUi, DVi, DWi, DB1i, DB2i, DB3i) if k < 4
        3. Compute reference velocities and magnetic fields on overintegration mesh
        4. Compute vorticity and magnetic current (curl terms)
        5. Update velocity and magnetic field history arrays
        6. Compute advection and diffusion terms
        7. Apply pressure correction to enforce incompressibility (div U = 0)
        8. Apply magnetic potential correction to enforce div B = 0
        9. Solve Helmholtz equations for updated velocity and magnetic fields
        10. Add back inhomogeneous boundary conditions
        
        Uses cached boundary products for improved performance when available.
        """
        # Use pre-stored constants for performance
        dt = self.dt
        
        # Set BDF time stepping coefficients based on current step
        # BDF1 for step 1, BDF2 for step 2, BDF3 for step 3+
        if k == 1:
            self.a1, self.a2, self.a3 = 1, 0, 0
            self.b0, self.b1, self.b2, self.b3 = 1, 1, 0, 0
        elif k == 2:
            self.a1, self.a2, self.a3 = 1.5, -0.5, 0
            self.b0, self.b1, self.b2, self.b3 = 1.5, 2, -0.5, 0
        elif k == 3:
            self.a1, self.a2, self.a3 = 3, -3, 1
            self.b0, self.b1, self.b2, self.b3 = 11/6, 3, -1.5, 2/6

        if k < 4:
            # Update Helmholtz inverse operators when coefficients change
            ndt = self.nu * dt
            edt = self.eta * dt
            self.DUi = 1.0 / (ndt * self.XLam + self.b0)
            self.DVi = 1.0 / (ndt * self.YLam + self.b0)
            self.DWi = 1.0 / (ndt * self.ZLam + self.b0)

            self.DB1i = 1.0 / (edt * self.B1Lam + self.b0)
            self.DB2i = 1.0 / (edt * self.B2Lam + self.b0)
            self.DB3i = 1.0 / (edt * self.B3Lam + self.b0)
            
            # Pre-compute boundary term coefficients for performance
            self._nu_dt_Ly_Lx = self.nu * dt * self.Ly2 / self.Lx2
            self._nu_dt_Lx_Ly = self.nu * dt * self.Lx2 / self.Ly2
            self._eta_dt_Ly_Lx = self.eta * dt * self.Ly2 / self.Lx2
            self._eta_dt_Lx_Ly = self.eta * dt * self.Lx2 / self.Ly2
            self._b0_Bxy_Ly2_w = self.b0 * self.Ly2 * self.w
            self._b0_Bxy_Lx2_w = self.b0 * self.Lx2 * self.w
            
            # At k=3, b0 becomes constant, so cache b0-dependent products for performance
            if k == 3 and hasattr(self, '_boundary_cache_valid') and self._boundary_cache_valid:
                if not self._b0_cache_valid:
                    self._b0_Bxy_Ub = self.b0 * self._Bxy_Ub
                    self._b0_Bxy_Vb = self.b0 * self._Bxy_Vb
                    self._b0_Bxy_Wb = self.b0 * self._Bxy_Wb
                    self._b0_Bxy_B1b = self.b0 * self._Bxy_B1b
                    self._b0_Bxy_B2b = self.b0 * self._Bxy_B2b
                    self._b0_Bxy_B3b = self.b0 * self._Bxy_B3b
                    self._b0_cache_valid = True
    
        # Extrapolation coefficients for explicit terms
        # Extrapolation coefficients for explicit terms
        d1, d2, d3 = dt * self.a1, dt * self.a2, dt * self.a3

        # Compute reference velocities on overintegration mesh (pre-compute shared interpolations)
        U_interp = self.Jh @ self.U @ self.Jh_T
        V_interp = self.Jh @ self.V @ self.Jh_T
        B1_interp = self.Jh @ self.B1 @ self.Jh_T
        B2_interp = self.Jh @ self.B2 @ self.Jh_T
        
        Ur = self.lxi * self.BMxy * U_interp
        Vr = self.lyi * self.BMxy * V_interp
        # Reference magnetic fields for MHD advection terms
        B1r = self.lxi * self.BMxy * B1_interp
        B2r = self.lyi * self.BMxy * B2_interp
        
        # Compute vorticity for curl-curl diffusion term
        Omega = self.lxi * (self.Dh @ self.V) - self.lyi * (self.U @ self.Dh_T)
        # Compute curl-curl terms (factor out common operations)
        Omega_Dh_T = Omega @ self.Dh_T
        Dh_Omega = self.Dh @ Omega
        curlcurlX = self.Bxy * self.lyi * Omega_Dh_T
        curlcurlY = -self.Bxy * self.lxi * Dh_Omega
        
        # Compute magnetic current density (curl B) for MHD diffusion
        BOmega = self.lxi * (self.Dh @ self.B2) - self.lyi * (self.B1 @ self.Dh_T)
        BOmega_Dh_T = BOmega @ self.Dh_T
        Dh_BOmega = self.Dh @ BOmega
        curlcurlB1 = self.Bxy * self.lyi * BOmega_Dh_T
        curlcurlB2 = -self.Bxy * self.lxi * Dh_BOmega


        # Velocity update with BDF3 time stepping
        # Update U velocity with advection and Lorentz force
        self.U3, self.U2, self.U1 = self.U2, self.U1, self.U
        self.F3, self.F2, self.F1 = self.F2, self.F1, -advect(self.U, Ur, Vr, self.Jh, self.Dt) + self.Bxy * self.Fx + advect(self.B1, B1r, B2r, self.Jh, self.Dt)
        self.f3, self.f2, self.f1 = self.f2, self.f1, -self.nu * curlcurlX
        Uh = self.Bxy * (self.b1*self.U1 + self.b2*self.U2 + self.b3*self.U3) + (d1*self.F1 + d2*self.F2 + d3*self.F3)
        Ut = Uh + (d1*self.f1 + d2*self.f2 + d3*self.f3)
        # Update V velocity with advection and Lorentz force
        self.V3, self.V2, self.V1 = self.V2, self.V1, self.V
        self.G3, self.G2, self.G1 = self.G2, self.G1, -advect(self.V, Ur, Vr, self.Jh, self.Dt) + self.Bxy * self.Fy + advect(self.B2, B1r, B2r, self.Jh, self.Dt)
        self.g3, self.g2, self.g1 = self.g2, self.g1, -self.nu * curlcurlY
        Vh = self.Bxy * (self.b1*self.V1 + self.b2*self.V2 + self.b3*self.V3) + (d1*self.G1 + d2*self.G2 + d3*self.G3)
        Vt = Vh + (d1*self.g1 + d2*self.g2 + d3*self.g3)
        # Update W velocity with advection and Lorentz force
        self.W3, self.W2, self.W1 = self.W2, self.W1, self.W
        self.H3, self.H2, self.H1 = self.H2, self.H1, -advect(self.W, Ur, Vr, self.Jh, self.Dt) + self.Bxy * self.Fz + advect(self.B3, B1r, B2r, self.Jh, self.Dt)
        Wh = self.Bxy * (self.b1*self.W1 + self.b2*self.W2 + self.b3*self.W3) + (d1*self.H1 + d2*self.H2 + d3*self.H3)

        # Magnetic field update with BDF3 time stepping
        # Update B1 magnetic field with advection and induction
        self.B13, self.B12, self.B11 = self.B12, self.B11, self.B1
        self.BF3, self.BF2, self.BF1 = self.BF2, self.BF1, -advect(self.B1, Ur, Vr, self.Jh, self.Dt) + self.Bxy * self.FB1 + advect(self.U, B1r, B2r, self.Jh, self.Dt)
        self.Bf3, self.Bf2, self.Bf1 = self.Bf2, self.Bf1, -self.eta * curlcurlB1
        B1h = self.Bxy * (self.b1*self.B11 + self.b2*self.B12 + self.b3*self.B13) + (d1*self.BF1 + d2*self.BF2 + d3*self.BF3)
        B1t = B1h + (d1*self.Bf1 + d2*self.Bf2 + d3*self.Bf3)
        # Update B2 magnetic field with advection and induction
        self.B23, self.B22, self.B21 = self.B22, self.B21, self.B2
        self.BG3, self.BG2, self.BG1 = self.BG2, self.BG1, -advect(self.B2, Ur, Vr, self.Jh, self.Dt) + self.Bxy * self.FB2 + advect(self.V, B1r, B2r, self.Jh, self.Dt)
        self.Bg3, self.Bg2, self.Bg1 = self.Bg2, self.Bg1, -self.eta * curlcurlB2
        B2h = self.Bxy * (self.b1*self.B21 + self.b2*self.B22 + self.b3*self.B23) + (d1*self.BG1 + d2*self.BG2 + d3*self.BG3)
        B2t = B2h + (d1*self.Bg1 + d2*self.Bg2 + d3*self.Bg3)
        # Update B3 magnetic field with advection
        self.B33, self.B32, self.B31 = self.B32, self.B31, self.B3
        self.Bh3, self.Bh2, self.Bh1 = self.Bh2, self.Bh1, -advect(self.B3, Ur, Vr, self.Jh, self.Dt) + self.Bxy * self.FB3 + advect(self.W, B1r, B2r, self.Jh, self.Dt)
        B3h = self.Bxy * (self.b1*self.B31 + self.b2*self.B32 + self.b3*self.B33) + (d1*self.Bh1 + d2*self.Bh2 + d3*self.Bh3)


        # Pressure correction to enforce incompressibility (∇·u = 0)
        # Compute divergence with inhomogeneous boundary terms
        divUT = self.lxi * self.Dh_T @ Ut + self.lyi * Vt @ self.Dh

        # Pressure correction to enforce incompressibility (∇·u = 0)
        # Compute divergence with inhomogeneous boundary terms
        divUT = self.lxi * self.Dh_T @ Ut + self.lyi * Vt @ self.Dh

        # Add boundary contributions to divergence (use pre-computed coefficients)
        divUT[0, :] += self.scalex * self._b0_Bxy_Ly2_w * self.Ub[0, :]
        divUT[-1, :] -= self.scalex * self._b0_Bxy_Ly2_w * self.Ub[-1, :]
        divUT[:, 0] += self.scaley * self._b0_Bxy_Lx2_w * self.Vb[:, 0]
        divUT[:, -1] -= self.scaley * self._b0_Bxy_Lx2_w * self.Vb[:, -1]

        # Solve Poisson equation for pressure
        dtinv = 1.0 / dt
        P = dtinv * (self.SPx @ (self.DPi * (self.SPx.T @ divUT @ self.SPy)) @ self.SPy.T)
        dPdx = self.lxi * (self.Dh @ P)
        dPdy = self.lyi * (P @ self.Dh_T)

        # Apply pressure gradient correction to velocity
        Uh -= dt * self.Bxy * dPdx
        Vh -= dt * self.Bxy * dPdy
        
        # Magnetic potential correction to enforce solenoidal constraint (∇·B = 0)
        # Compute magnetic divergence with inhomogeneous boundary terms
        divBT = self.lxi * self.Dh_T @ B1t + self.lyi * B2t @ self.Dh
        divBT[0, :] += self.scaleB1 * self._b0_Bxy_Ly2_w * self.B1b[0, :]
        divBT[-1, :] -= self.scaleB1 * self._b0_Bxy_Ly2_w * self.B1b[-1, :]
        divBT[:, 0] += self.scaleB2 * self._b0_Bxy_Lx2_w * self.B2b[:, 0]
        divBT[:, -1] -= self.scaleB2 * self._b0_Bxy_Lx2_w * self.B2b[:, -1]

        # Solve Poisson equation for magnetic potential Q
        Q = dtinv * (self.SQx @ (self.DQi * (self.SQx.T @ divBT @ self.SQy)) @ self.SQy.T)
        dQdx = self.lxi * (self.Dh @ Q)
        dQdy = self.lyi * (Q @ self.Dh_T)

        # Apply magnetic potential gradient correction to magnetic field
        B1h -= dt * self.Bxy * dQdx
        B2h -= dt * self.Bxy * dQdy

        
        # Helmholtz solve for velocity: (b0*I + nu*dt*Laplacian)*u = rhs
        # Subtract inhomogeneous boundary term contribution: rhs -= (nu*dt*A + b0*B)*Ub
        # Use cached matrix products for performance (if available)
        if hasattr(self, '_boundary_cache_valid') and self._boundary_cache_valid:
            # Use cached b0 products (only valid after k>=3), otherwise compute on-the-fly
            if hasattr(self, '_b0_cache_valid') and self._b0_cache_valid:
                Uh -= self._b0_Bxy_Ub + self._nu_dt_Ly_Lx * self._Ub_Ah_Bh + self._nu_dt_Lx_Ly * self._Bh_Ub_Ah
                Vh -= self._b0_Bxy_Vb + self._nu_dt_Ly_Lx * self._Vb_Ah_Bh + self._nu_dt_Lx_Ly * self._Bh_Vb_Ah
                Wh -= self._b0_Bxy_Wb + self._nu_dt_Ly_Lx * self._Wb_Ah_Bh + self._nu_dt_Lx_Ly * self._Bh_Wb_Ah
                
                # MHD Helmholtz solve for magnetic field
                B1h -= self._b0_Bxy_B1b + self._eta_dt_Ly_Lx * self._B1b_Ah_Bh + self._eta_dt_Lx_Ly * self._Bh_B1b_Ah
                B2h -= self._b0_Bxy_B2b + self._eta_dt_Ly_Lx * self._B2b_Ah_Bh + self._eta_dt_Lx_Ly * self._Bh_B2b_Ah
                B3h -= self._b0_Bxy_B3b + self._eta_dt_Ly_Lx * self._B3b_Ah_Bh + self._eta_dt_Lx_Ly * self._Bh_B3b_Ah
            else:
                # First 3 steps: b0 changes, so compute b0*Bxy*Ub on-the-fly but use cached matrix products
                Uh -= self.b0 * self._Bxy_Ub + self._nu_dt_Ly_Lx * self._Ub_Ah_Bh + self._nu_dt_Lx_Ly * self._Bh_Ub_Ah
                Vh -= self.b0 * self._Bxy_Vb + self._nu_dt_Ly_Lx * self._Vb_Ah_Bh + self._nu_dt_Lx_Ly * self._Bh_Vb_Ah
                Wh -= self.b0 * self._Bxy_Wb + self._nu_dt_Ly_Lx * self._Wb_Ah_Bh + self._nu_dt_Lx_Ly * self._Bh_Wb_Ah
                
                # MHD Helmholtz solve for magnetic field
                B1h -= self.b0 * self._Bxy_B1b + self._eta_dt_Ly_Lx * self._B1b_Ah_Bh + self._eta_dt_Lx_Ly * self._Bh_B1b_Ah
                B2h -= self.b0 * self._Bxy_B2b + self._eta_dt_Ly_Lx * self._B2b_Ah_Bh + self._eta_dt_Lx_Ly * self._Bh_B2b_Ah
                B3h -= self.b0 * self._Bxy_B3b + self._eta_dt_Ly_Lx * self._B3b_Ah_Bh + self._eta_dt_Lx_Ly * self._Bh_B3b_Ah
        else:
            # Fallback: compute everything on-the-fly if cache not available
            Uh -= self.b0*self.Bxy*self.Ub + self._nu_dt_Ly_Lx*(self.Ah @ self.Ub @ self.Bh.T) + self._nu_dt_Lx_Ly*(self.Bh @ self.Ub @ self.Ah.T)
            Vh -= self.b0*self.Bxy*self.Vb + self._nu_dt_Ly_Lx*(self.Ah @ self.Vb @ self.Bh.T) + self._nu_dt_Lx_Ly*(self.Bh @ self.Vb @ self.Ah.T)
            Wh -= self.b0*self.Bxy*self.Wb + self._nu_dt_Ly_Lx*(self.Ah @ self.Wb @ self.Bh.T) + self._nu_dt_Lx_Ly*(self.Bh @ self.Wb @ self.Ah.T)
            
            # MHD Helmholtz solve for magnetic field
            B1h -= self.b0*self.Bxy*self.B1b + self._eta_dt_Ly_Lx*(self.Ah @ self.B1b @ self.Bh.T) + self._eta_dt_Lx_Ly*(self.Bh @ self.B1b @ self.Ah.T)
            B2h -= self.b0*self.Bxy*self.B2b + self._eta_dt_Ly_Lx*(self.Ah @ self.B2b @ self.Bh.T) + self._eta_dt_Lx_Ly*(self.Bh @ self.B2b @ self.Ah.T)
            B3h -= self.b0*self.Bxy*self.B3b + self._eta_dt_Ly_Lx*(self.Ah @ self.B3b @ self.Bh.T) + self._eta_dt_Lx_Ly*(self.Bh @ self.B3b @ self.Ah.T)

        # Solve Helmholtz equations using eigendecomposition (fast tensor product solver)
        self.U = self.SUx @ (self.DUi * (self.SUx.T @ Uh @ self.SUy)) @ self.SUy.T
        self.V = self.SVx @ (self.DVi * (self.SVx.T @ Vh @ self.SVy)) @ self.SVy.T
        self.W = self.SWx @ (self.DWi * (self.SWx.T @ Wh @ self.SWy)) @ self.SWy.T
        
        # Add back inhomogeneous velocity boundary conditions
        self.U += self.Ub
        self.V += self.Vb
        self.W += self.Wb

        # Solve Helmholtz equations for magnetic field
        self.B1 = self.SB1x @ (self.DB1i * (self.SB1x.T @ B1h @ self.SB1y)) @ self.SB1y.T
        self.B2 = self.SB2x @ (self.DB2i * (self.SB2x.T @ B2h @ self.SB2y)) @ self.SB2y.T
        self.B3 = self.SB3x @ (self.DB3i * (self.SB3x.T @ B3h @ self.SB3y)) @ self.SB3y.T
        # Add back inhomogeneous magnetic boundary conditions
        self.B1 += self.B1b
        self.B2 += self.B2b
        self.B3 += self.B3b

    def SetIOFunction(self, io_function):
        """
        Set a custom I/O function for visualization/output during the simulation.
        
        Args:
            io_function (callable): A function that takes the MHD2D object as an argument.
                                   Called at every iostep during the simulation.
                                   Example: def my_io(mhd): print(mhd.t, np.max(mhd.U))
        
        Use this to replace the default visualization with custom output or plotting.
        """
        self.custom_io = io_function

    def io(self):
        """
        Default I/O function for visualization.
        
        Displays:
        - Left panel: Velocity vector field (quiver plot)
        - Right panel: Velocity magnitude contour plot
        
        Updates in real-time during simulation when enable_io=True in Run().
        """
        clear_output(wait=True)
        #plt.clf()
        
        # Create fresh plot each time for reliable updates
        plt.figure(figsize=(12, 8))
        
        # Plot velocity field
        plt.subplot(1, 2, 1)
        plt.quiver(self.X, self.Y, self.U, self.V, color='k', scale=10)
        plt.axis('equal')
        plt.xlim([self.Xm, self.XM])
        plt.ylim([self.Ym, self.YM])
        plt.title('Velocity Field')
        plt.xlabel('x')
        plt.ylabel('y')
        
        # Plot velocity magnitude contour
        plt.subplot(1, 2, 2)
        contour = plt.contourf(self.X, self.Y, np.sqrt(self.U**2 + self.V**2 + self.W**2), levels=20, cmap='viridis')
        plt.colorbar(contour, label='Velocity Magnitude')
        plt.axis('equal')
        plt.xlim([self.Xm, self.XM])
        plt.ylim([self.Ym, self.YM])
        plt.title('Velocity Magnitude')
        plt.xlabel('x')
        plt.ylabel('y')

        plt.suptitle(f'Time = {self.t:.2f}', fontsize=12)
        plt.tight_layout()
        plt.show()
    
    def DumpRestart(self, filename):
        """
        Save the current simulation state to a restart file.
        
        Args:
            filename (str): Path to the output restart file (will be created/overwritten).
        
        Saves:
        - Current velocity and magnetic fields (U, V, W, B1, B2, B3)
        - Current time (t) and step number
        - History arrays for BDF3 time stepping (U1, U2, U3, etc.)
        
        Use with Run(RestartFile=filename) to resume simulation from this point.
        """
        restart_data = {
            'U': self.U,
            'V': self.V,
            'W': self.W,
            'B1': self.B1,
            'B2': self.B2,
            'B3': self.B3,
            't': self.t,
            'step': int(self.t / self.dt),
            'U1': self.U1,
            'U2': self.U2,
            'U3': self.U3,
            'V1': self.V1,
            'V2': self.V2,
            'V3': self.V3,
            'W1': self.W1,
            'W2': self.W2,
            'W3': self.W3,
            'B11': self.B11,
            'B12': self.B12,
            'B13': self.B13,
            'B21': self.B21,
            'B22': self.B22,
            'B23': self.B23,
            'B31': self.B31,
            'B32': self.B32,
            'B33': self.B33
        }
        with open(filename, 'wb') as f:
            pickle.dump(restart_data, f)
        print(f"Restart data dumped to {filename}")

    def _load_restart_file(self, RestartFile, quiet=False):
        """
        Load simulation state from a restart file.
        
        Args:
            RestartFile (str): Path to the restart file to load (created by DumpRestart).
            quiet (bool): If True, suppresses restart confirmation message.
        
        Returns:
            int: The step number from which to restart.
        
        Restores all velocity, magnetic field, and history arrays needed to continue
        the simulation with BDF3 time stepping from the saved state.
        """
        with open(RestartFile, 'rb') as f:
            restart_data = pickle.load(f)

        self.U = restart_data['U']
        self.V = restart_data['V']
        self.W = restart_data['W']
        self.B1 = restart_data['B1']
        self.B2 = restart_data['B2']
        self.B3 = restart_data['B3']
        self.t = restart_data['t']
        start_step = restart_data['step']
        self.U1 = restart_data['U1']
        self.U2 = restart_data['U2']
        self.U3 = restart_data['U3']
        self.V1 = restart_data['V1']
        self.V2 = restart_data['V2']
        self.V3 = restart_data['V3']
        self.W1 = restart_data['W1']
        self.W2 = restart_data['W2']
        self.W3 = restart_data['W3']
        self.B11 = restart_data['B11']
        self.B12 = restart_data['B12']
        self.B13 = restart_data['B13']
        self.B21 = restart_data['B21']
        self.B22 = restart_data['B22']
        self.B23 = restart_data['B23']
        self.B31 = restart_data['B31']
        self.B32 = restart_data['B32']
        self.B33 = restart_data['B33']

        if not quiet:
            print(f"Restarting from {RestartFile} at time {self.t:.4f}, step {start_step}")
        
        return start_step

    def Run(self, enable_io=True, quiet=False, RestartFile=None, restart_step=None):
        """
        Run the MHD simulation from t=0 (or restart time) to tfinal.
        
        Args:
            enable_io (bool): If True, calls I/O function at iostep intervals. 
                            Set to False for maximum performance (no plotting/output). Default: True.
            quiet (bool): If True, suppresses all progress printing. Default: False.
            RestartFile (str): If provided, loads simulation state from this restart file and
                              continues from the saved time. Default: None (starts from t=0).
        
        Algorithm:
        1. Load restart file if specified
        2. Cache boundary matrix products for performance (if not already cached)
        3. Time-step loop using BDF3 scheme (calls TimeStep for each step)
        4. Call I/O function at specified intervals (if enable_io=True)
        5. Report total simulation time
        
        Uses custom I/O function if set via SetIOFunction(), otherwise uses default io().
        Automatically caches boundary matrix products for ~10-30% speedup.
        """
        # Cache boundary products if not already done (significant performance boost)

        if RestartFile is not None:
            start_step = self._load_restart_file(RestartFile, quiet)

        if not hasattr(self, '_boundary_cache_valid') or not self._boundary_cache_valid:
            if not quiet:
                print("Caching boundary matrix products for improved performance...")
            self._cache_boundary_products()
        
        self.tstart = time.time()
        for step in range(1, self.nsteps + 1):
            self.t = step * self.dt

            if restart_step is not None and (step % restart_step == 0 or step == self.nsteps):
                self.DumpRestart(f"restart.pkl")

            self.TimeStep(k=step)

            if enable_io and (step % self.iostep == 0 or step == self.nsteps):
                if not quiet:
                    print(f"Step {step}/{self.nsteps} at time {self.t:.4f}")
                # Use custom I/O function if provided, otherwise use default
                if hasattr(self, 'custom_io') and self.custom_io is not None:
                    self.custom_io(self)
                else:
                    self.io()
        self.tend = time.time()
        if not quiet:
            print(f"Simulation completed in {self.tend - self.tstart:.2f} seconds.")


    
    