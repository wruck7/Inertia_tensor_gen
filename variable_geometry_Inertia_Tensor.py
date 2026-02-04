import numpy as np

## Grid Generator: returns a tuple of grids, allows us to define any shape using stand coordinate math
def generate_grid(bounds, shape = (50, 50, 50), transform = None):
	"""
	Generates 3D coordinate system as a tuple of (I, J, K) matrices, 
	          the cartesian coordinates for the that grid, 
	          and a scalar volume element for the native coordinates
	
	INPUTS:
    - bounds: Tuple minimums and maximums of native input coordinates ((i_min, j_min, k_min), (i_max, j_max, k_max))
    - shape: Tuple (n_i, n_j, n_k) representing the resolution per native axis.
    - transform: Function that takes (G1, G2, G3) and returns (X, Y, Z)
                 If none, assumes cartesian

    SAMPLE TRANSFORMS:
    1. Spherical: (R, Theta, Phi)->(X, Y, Z)
    	 def spherical_to_cartesian(r, theta, phi):
    	     r_sin_theta = r * np.sin(theta)
    	     x = r_sin_theta * np.cos(phi)
    	     y = r_sin_theta * np.sin(phi)
    	     z = r * np.cos(theta)
    	     return x, y, z
		2. Cylindrical: (R, Phi, Z)->(X, Y, Z)
    	 def cylindrical_to_cartesian(r, phi, z):
    	     x = r * np.cos(phi)
    	     y = r * np.sin(phi)
    	     return x, y, z

    RETURNS:
    - nat_grids: Tuple of native coordinates as 3D np.ndarrays (like R, Theta, Phi) containing cell center coordinates
    - car_grids: Tuple of Cartesian 3D np.ndarrays (X, Y, Z) containing cell center coordinates
    - dV: Float, the constant scalar volume element (like dr * dtheta * dphi)
	"""
	
	## Convert inputs to numpy arrays for vectorized arithmetic
	b_min, b_max = np.array(bounds[0]), np.array(bounds[1])
	res = np.array(shape)

	## ectorized step size calculation
	steps = (b_max - b_min) / res

	## generate 1D coordinate vectors using broadcasting
	## np.arange(res[i]) + 0.5) * steps[i] shifts the evaluation to the cell midpoint

	coords_1d = [b_min[i] + (np.arange(res[i]) + 0.5) * steps[i] for i in range(3)]
	
	## indexing='ij' ensures X varies along axis 0, Y along axis 1, and Z along axis 2
	nat_grids=np.meshgrid(*coords_1d, indexing='ij')

	## Calculate the scalar volume element
	dV = np.prod(steps)

	car_grids = transform(*nat_grids) if transform else nat_grids

	return tuple(nat_grids), tuple(car_grids), dV

def calculate_COM(dm, car_grids, mass):
	"""
	Calculates the Center of Mass (COM) using a vectorized 3D Riemann Sum

	INPUTS:
	- dm: 3D np.ndarray, the discrete mass element (rho * Jacobian * dV) for each cell.
	- car_grids: Tuple of Cartesian 3D np.ndarrays (X, Y, Z) containing cell center coordinates
	- mass: Float, total integrated mass of the object.

	RETURNS
	- np.ndarray: The [x_cm, y_cm, z_cm] vector.
	"""

	## Find sum(dm * position) over all spatial indices(i, j, k)
	## for each coordinate axis (m). This is the equivalent of \int r dm. 

	moments = np.array([np.einsum("ijk, ijk->", dm, grid, optimize = True) for grid in car_grids])

	## Normalize by total mass to find the weighted average

	return moments / mass


## Inertial tensor calculator
def calculate_inertia_tensor(dm, car_grids):
	"""
	Calculates the 3D Inertial Tensor (I) using a vectorized 3D Riemann Sum.

	INPUTS:
	- dm: 3D np.ndarray, the discrete mass element (rho * Jacobian * dV) for each cell.
  - car_grids: Tuple of Cartesian 3D np.ndarrays (X, Y, Z) containing cell center coordinates

	RETURNS
	- np.ndarray: The symmetric 3x3 Inertia Tensor matrix
	[[I_xx, Ixy, Ixz]
	 [I_yx, Iyy, Iyz]
	 [I_zx, Izy, Izz]]
	"""
	X, Y, Z = car_grids

	dmX, dmY, dmZ = dm * X, dm * Y, dm * Z
	Pxx = np.einsum('ijk, ijk ->', dmX, X, optimize = True)
	Pyy = np.einsum('ijk, ijk ->', dmY, Y, optimize = True)
	Pzz = np.einsum('ijk, ijk ->', dmZ, Z, optimize = True)

	Pxy = np.einsum('ijk, ijk ->', dmX, Y, optimize = True)
	Pxz = np.einsum('ijk, ijk ->', dmX, Z, optimize = True)
	Pyz = np.einsum('ijk, ijk ->', dmY, Z, optimize = True)

	P = np.array([[Pxx, Pxy, Pxz], 
		            [Pxy, Pyy, Pyz], 
		            [Pxz, Pyz, Pzz]])

	diag_sum = np.trace(P)
	return np.eye(3) * diag_sum - P

def run_simulation(density_factory, bounds, shape, transform = None, jacobian_func = None, **factory_kwargs):
	"""
	More modular simulator

	Accepts different grid cylindrical grids and density configurations

	INPUTS:
	- density_factory: Function, a user-defined generator that accepts coordinate grids
	                   and returns a 3D density distribution (rho)
  - bounds: Tuple, defines the physical limits of the simulation space.
              Cartesian: ((x_min, y_min, z_min), (x_max, y_max, z_max))
  - shape: Tuple (n_1, n_2, n_3), the numerical resolution (number of increments)
             for each respective axis. Higher values increase integration accuracy.
	- transform: Function that takes (G1, G2, G3) and returns (X, Y, Z)
                 If none, assumes cartesian

    SAMPLE TRANSFORMS:
    1. Spherical: (R, Theta, Phi) -> (X, Y, Z)
    	 def spherical_to_cartesian(r, theta, phi):
    	     r_sin_theta = r * np.sin(theta)
    	     x = r_sin_theta * np.cos(phi)
    	     y = r_sin_theta * np.sin(phi)
    	     z = r * np.cos(theta)
    	     return x, y, z
		2. Cylindrical: (R, Phi, Z) -> (X, Y, Z)
    	 def cylindrical_to_cartesian(r, phi, z):
    	     x = r * np.cos(phi)
    	     y = r * np.sin(phi)
    	     return x, y, z
  - jacobian_func: Function that calculates the differential volume scaling factor
									 for curvilinear coordinates. Necessary for non-carteisian integration
		SAMPLE JACOBIANS:
		1. Cartesian: None (Defaults to 1.0)
		2. Spherical: lambda r, theta, phi : r**2 * np.sin(theta)
		3. Cylindrical: lambda r, phi, z : r
  - **factory_kwargs: Dictionary/Keyword arguments, used to pass parameters
	                    (like radius, width, or constants) into the density factory.
	
	RETURNS:
	- mass: Float, the total integrated mass of the object calculated by a 3D Riemann Sum
	- COM: np.ndarray (3,), the [x, y, z] Center of mass vector relative to the grid origin
	- tensor: np.ndarray (3, 3), the symmetric 3D Inertial Tensor matrix calculated about the grid origin
	"""

	## 1. Grid constructor
	nat_grids, car_grids, dV = generate_grid(bounds, shape, transform)

	## 2. Input density factors
	rho = density_factory(nat_grids, **factory_kwargs)

	## 3. Pre-calculate the weighted mass element (dm)
	J = jacobian_func(*nat_grids) if jacobian_func else 1.0
	dm = rho * J * dV

	## 4. Calculate mass
	mass = np.einsum("ijk ->", dm, optimize = True)

	## 5. Null mass exception
	if mass == 0:
		return 0.0, np.zeros(3), np.zeros((3, 3))

	## 6. Calculate COM
	COM = calculate_COM(dm, car_grids, mass)

	## 7. Calculate Inertia tensor
	tensor = calculate_inertia_tensor(dm, car_grids)

	## 8. Return values
	## print("Mass: {}\nCenter of mass: {}\nInertia tensor:\n{}".format(np.round(mass, 4), np.round(COM, 4), np.round(tensor, 4)))
	return mass, COM, tensor


##TESTS:

print("\n", "-" *100)

print("Cartesian tests:")

def cartesian_cube_density_factory(grids, rho = 1.0, L = 1.0):
	X, Y, Z = grids
	#Test whether a point is within the cube region
	region = (-L/2 <=X) & (X<=L/2) & (-L/2<=Y) & (Y<=L/2) & (-L/2<=Z) & (Z<=L/2)
	return np.where(region, rho, 0.0)

print("By cartesian simulator, the mass, center of mass, and inertia tensor of a solid cube centered at the origin is\n")
shapes=run_simulation(cartesian_cube_density_factory, bounds=((-1,-1,-1), (1,1,1)), shape=(200,200,200))


def cartesian_cube_density_factory(grids, rho=1.0, L=1.0):
	X, Y, Z =grids
	#Test whether a point is within the cube region
	region = (0<=X) & (X<=L) & (0<=Y) & (Y<=L) & (0<=Z) & (Z<=L)
	return np.where(region, rho, 0.0)

print("\n\nBy cartesian simulator, the mass, center of mass, and inertia tensor of a solid cube with the origin in a corner is\n")

shapes=run_simulation(cartesian_cube_density_factory, bounds=((0,0,0), (1,1,1)), shape=(200,200,200))



def cartesian_sphere_density_factory(grids, rho=1.0, R=1):
	X, Y, Z =grids
	#Test whether a point is within the cube region
	dist_sq=X**2+Y**2+Z**2
	region = dist_sq<=R**2
	return np.where(region, rho, 0.0)

print("\n\nBy cartesian simulator, the mass, center of mass, and inertia tensor of a solid sphere centered at the origin is\n")

shapes=run_simulation(cartesian_sphere_density_factory, bounds=((-1,-1,-1), (1,1,1)), shape=(200,200,200))



def cartesian_hollow_sphere_density_factory(grids, rho=1.0, R=1):
	X, Y, Z =grids
	#Test whether a point is within the cube region
	dist_sq=X**2+Y**2+Z**2
	region = (dist_sq<=R**2) & ((0.8*R)**2 <= dist_sq)
	return np.where(region, rho, 0.0)

print("\n\nBy cartesian simulator, the mass, center of mass, and inertia tensor of a hollow sphere centered at the origin is\n")

shapes=run_simulation(cartesian_hollow_sphere_density_factory, bounds=((-1,-1,-1), (1,1,1)), shape=(200,200,200))

print("-" *100, "\n")