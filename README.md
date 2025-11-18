# MHD 2D

This repository contains python scripts that solve the incompressible MHD equations on a 2D rectangular domain. It solves for all 3 components of the velocity and magnetic field but treats spatial derivatives in the z-dimension as 0. It uses a Legendre spectral method. 

****
### Dependencies

- `numpy` - Numerical computing with arrays
- `scipy` - Scientific computing (sparse matrices, linear algebra, general eigenvalue problems)
- `matplotlib` - Plotting and visualization
- `IPython` - Interactive display utilities for notebooks
- `numba` - JIT compilation for performance optimization
- `pickle` - Serialization for restart files
- `time` - Performance timing

All testing was done on python 3.12.4 

****
The important class is in the file `MHD2D.py`.
### Naming conventions

- **`__` (double leading underscore)** — Triggers Python name mangling; use for class-private members that should not be accessed from outside the class.
- **`_` (single leading underscore)** — Convention for internal/protected members. They are publicly accessible in Python but treated as implementation details and should be considered private.
- **No leading underscore** — Public API (intended for external use).

Treat single-underscore names as effectively private even though Python does not enforce it.  

**Important:** It is important to call all 4 forcing/field initialization functions along with the both BC functions and then (only __after__) call ```PostBCSetup```.

## Summary of MHD2D Class Functions

### Initialization & Setup
- **`__init__`** - Initialize solver with domain, resolution, physical parameters, and time stepping
- **`__Setup`** - Set up quadrature points, interpolation matrices, physical coordinates, and initialize fields
- **`PostBCSetup`** - Compute eigendecompositions and matrices after boundary conditions are specified
- **`_setup_direction_matrices`** - Helper to compute A/B matrices and eigendecompositions for one direction
- **`_compute_lambda_matrix`** - Helper to compute lambda matrices from eigenvalues

### Boundary Conditions
- **`VelocityBC`** - Set velocity boundary conditions (wall/periodic) for U, V, W components
- **`MagneticBC`** - Set magnetic field boundary conditions (dirichlet/neumann/periodic) for B1, B2, B3

### Initial Conditions & Forcing
- **`InitialVelocity`** - Set initial velocity field [U, V, W]
- **`InitialMagnetic`** - Set initial magnetic field [B1, B2, B3]
- **`FluidForcingTerm`** - Set fluid body forces [Fx, Fy, Fz]
- **`MagneticForcingTerm`** - Set magnetic forcing terms [FB1, FB2, FB3]

### Time Integration
- **`TimeStep`** - Advance solution by one time step using BDF3 scheme with pressure/magnetic potential corrections
- **`Run`** - Main simulation loop from t=0 to tfinal with optional I/O and restart capability

### Performance Optimization
- **`_cache_boundary_products`** - Pre-compute matrix products for boundary terms (~10-30% speedup)
- **`invalidate_cache`** - Invalidate cached boundary products if conditions change

### I/O & Restart
- **`SetIOFunction`** - Set custom visualization/output function
- **`io`** - Default I/O function showing velocity vector field and magnitude contour plots
- **`DumpRestart`** - Save current simulation state to restart file
- **`_load_restart_file`** - Load simulation state from restart file

Below is a short (copilot generated) summary of the methods in the file:

****

### Functions.py 

This file contains a few helper functions that are used by ```MHD2D.py```. 

****

### Hartmann.ipynb
This is a jupyter notebook that shows a sample use case for this code.