'''
# NumPy – Complete Functions Guide

## 1. Import NumPy

```python
import numpy as np
```

## 2. Array Creation Functions

```python
np.array()          # Create array
np.asarray()        # Convert to array
np.asanyarray()     # Convert to ndarray or subclass
np.zeros()          # Create array filled with zeros
np.ones()           # Create array filled with ones
np.empty()          # Create uninitialized array
np.full()           # Create array filled with a specific value
np.zeros_like()     # Create zero array like another array
np.ones_like()      # Create one array like another array
np.empty_like()     # Create empty array like another array
np.full_like()      # Create filled array like another array
np.arange()         # Create range of values
np.linspace()       # Create evenly spaced values
np.logspace()       # Create logarithmically spaced values
np.geomspace()      # Create geometrically spaced values
np.eye()            # Create identity-like matrix
np.identity()       # Create identity matrix
np.diag()           # Create or extract diagonal
np.tri()            # Create triangular matrix
np.tril()           # Lower triangular matrix
np.triu()           # Upper triangular matrix
np.vander()         # Create Vandermonde matrix
np.fromfunction()   # Create array from a function
np.fromiter()       # Create array from iterator
np.fromstring()     # Create array from string
np.frombuffer()     # Create array from buffer
```

## 3. Array Information Functions

```python
arr.ndim             # Number of dimensions
arr.shape            # Array dimensions
arr.size             # Total number of elements
arr.dtype            # Data type
arr.itemsize         # Bytes per element
arr.nbytes           # Total bytes consumed
arr.T                # Transpose array
arr.data             # Buffer containing array data
arr.strides          # Bytes to step in each dimension
arr.flags            # Memory layout information

np.shape()           # Get array shape
np.size()            # Get number of elements
np.ndim()            # Get dimensions
np.info()            # Display object information
np.iscomplexobj()    # Check complex object
np.isrealobj()       # Check real object
np.isfortran()       # Check Fortran memory layout
```

## 4. Array Reshaping Functions

```python
np.reshape()         # Change array shape
np.ravel()           # Flatten array
np.flatten()         # Flatten using ndarray method
np.transpose()       # Transpose array
np.swapaxes()        # Swap two axes
np.moveaxis()        # Move axis position
np.rollaxis()        # Roll axis
np.expand_dims()     # Add new dimension
np.squeeze()         # Remove dimensions of size one
np.resize()          # Return resized array
np.atleast_1d()      # Convert to at least 1D
np.atleast_2d()      # Convert to at least 2D
np.atleast_3d()      # Convert to at least 3D
```

## 5. Array Joining and Splitting Functions

```python
np.concatenate()     # Join arrays
np.stack()           # Join along a new axis
np.vstack()          # Vertical stack
np.hstack()          # Horizontal stack
np.dstack()          # Depth-wise stack
np.column_stack()    # Stack as columns
np.row_stack()       # Stack as rows (deprecated alias)
np.block()           # Assemble arrays from blocks

np.split()           # Split array into equal sections
np.array_split()     # Split into sections
np.vsplit()          # Vertical split
np.hsplit()          # Horizontal split
np.dsplit()          # Depth-wise split
```

## 6. Array Arithmetic Functions

```python
np.add()             # Addition
np.subtract()        # Subtraction
np.multiply()        # Multiplication
np.divide()          # Division
np.true_divide()     # True division
np.floor_divide()    # Floor division
np.power()           # Power
np.float_power()     # Floating-point power
np.mod()             # Modulus
np.remainder()       # Remainder
np.divmod()          # Quotient and remainder
np.negative()        # Negative values
np.positive()        # Positive values
np.absolute()        # Absolute values
np.fabs()            # Absolute floating-point values
np.sign()            # Sign of values
np.reciprocal()      # Reciprocal values
np.square()          # Square values
np.sqrt()            # Square root
np.cbrt()            # Cube root
np.hypot()           # Hypotenuse
```

## 7. Mathematical Functions

```python
np.exp()             # Exponential
np.exp2()            # Base-2 exponential
np.expm1()           # exp(x) - 1
np.log()             # Natural logarithm
np.log2()            # Base-2 logarithm
np.log10()           # Base-10 logarithm
np.log1p()           # log(1 + x)
np.logaddexp()       # Logarithm of sum of exponentials
np.logaddexp2()      # Base-2 logarithm of sum
np.sin()             # Sine
np.cos()             # Cosine
np.tan()             # Tangent
np.arcsin()          # Inverse sine
np.arccos()          # Inverse cosine
np.arctan()          # Inverse tangent
np.arctan2()         # Two-argument inverse tangent
np.sinh()            # Hyperbolic sine
np.cosh()            # Hyperbolic cosine
np.tanh()            # Hyperbolic tangent
np.degrees()         # Convert radians to degrees
np.radians()         # Convert degrees to radians
np.rad2deg()         # Convert radians to degrees
np.deg2rad()         # Convert degrees to radians
np.ceil()            # Round up
np.floor()           # Round down
np.trunc()           # Remove decimal part
np.rint()            # Round to nearest integer
np.round()           # Round values
np.fix()             # Round toward zero
np.clip()            # Limit values to a range
np.nan_to_num()      # Replace NaN and infinity
```

## 8. Statistical Functions

```python
np.mean()            # Average
np.median()          # Median
np.average()         # Weighted average
np.std()             # Standard deviation
np.var()             # Variance
np.min()             # Minimum value
np.max()             # Maximum value
np.argmin()          # Index of minimum
np.argmax()          # Index of maximum
np.ptp()             # Range of values
np.percentile()      # Percentile
np.quantile()        # Quantile
np.sum()             # Sum
np.prod()            # Product
np.cumsum()          # Cumulative sum
np.cumprod()         # Cumulative product
np.diff()            # Difference between elements
np.gradient()        # Gradient
np.cross()           # Cross product
np.corrcoef()        # Correlation coefficient
np.cov()             # Covariance
np.histogram()       # Calculate histogram
np.histogram2d()     # Two-dimensional histogram
np.bincount()        # Count occurrences of integers
```

## 9. Logical and Comparison Functions

```python
np.greater()         # Greater than
np.greater_equal()   # Greater than or equal
np.less()            # Less than
np.less_equal()      # Less than or equal
np.equal()           # Equal
np.not_equal()       # Not equal
np.logical_and()     # Logical AND
np.logical_or()      # Logical OR
np.logical_not()     # Logical NOT
np.logical_xor()     # Logical XOR
np.all()             # Check whether all are true
np.any()             # Check whether any are true
np.where()           # Select values based on condition
np.select()          # Select from multiple conditions
np.isin()            # Check membership
np.isclose()         # Check approximate equality
np.array_equal()     # Check exact array equality
np.array_equiv()     # Check equivalent arrays
```

## 10. Sorting and Searching Functions

```python
np.sort()            # Sort array
np.argsort()         # Get sorting indices
np.lexsort()         # Indirect stable sort by multiple keys
np.partition()       # Partial sorting
np.argpartition()    # Indices for partial sorting
np.searchsorted()    # Find insertion position
np.argmax()          # Index of maximum
np.argmin()          # Index of minimum
np.nonzero()         # Indices of nonzero elements
np.flatnonzero()     # Flattened nonzero indices
np.count_nonzero()   # Count nonzero elements
np.unique()          # Find unique values
np.extract()         # Extract matching elements
np.where()           # Find positions using condition
```

## 11. Random Number Functions

```python
np.random.rand()         # Random values in [0, 1)
np.random.randn()        # Standard normal random values
np.random.randint()      # Random integers
np.random.random()       # Random floating-point values
np.random.random_sample()# Random samples
np.random.choice()       # Random selection
np.random.uniform()      # Uniform distribution
np.random.normal()       # Normal distribution
np.random.standard_normal() # Standard normal distribution
np.random.binomial()     # Binomial distribution
np.random.poisson()      # Poisson distribution
np.random.exponential()  # Exponential distribution
np.random.gamma()        # Gamma distribution
np.random.beta()         # Beta distribution
np.random.chisquare()    # Chi-square distribution
np.random.shuffle()      # Shuffle array in place
np.random.permutation()  # Random permutation
np.random.seed()         # Set legacy random seed

# Modern random number generator
rng = np.random.default_rng(42)
rng.random()             # Random floating-point values
rng.integers()           # Random integers
rng.normal()             # Normal distribution
rng.choice()             # Random selection
rng.shuffle()            # Shuffle array
rng.permutation()        # Random permutation
```

## 12. Linear Algebra Functions

```python
np.dot()             # Dot product
np.matmul()          # Matrix multiplication
np.inner()           # Inner product
np.outer()           # Outer product
np.vdot()            # Vector dot product
np.linalg.inv()      # Matrix inverse
np.linalg.det()      # Determinant
np.linalg.eig()      # Eigenvalues and eigenvectors
np.linalg.eigh()     # Eigenvalues for symmetric matrices
np.linalg.eigvals()  # Eigenvalues
np.linalg.svd()      # Singular value decomposition
np.linalg.qr()       # QR decomposition
np.linalg.norm()     # Vector or matrix norm
np.linalg.solve()    # Solve linear equations
np.linalg.lstsq()    # Least-squares solution
np.linalg.pinv()     # Pseudo-inverse
np.linalg.matrix_rank() # Matrix rank
np.linalg.matrix_power() # Matrix power
np.linalg.cholesky() # Cholesky decomposition
np.trace()           # Sum of diagonal elements
```

## 13. Handling Missing and Special Values

```python
np.isnan()           # Check NaN values
np.isinf()           # Check infinite values
np.isfinite()        # Check finite values
np.nan               # NaN value
np.inf               # Positive infinity
np.isnat()           # Check NaT values
np.nanmean()         # Mean ignoring NaN
np.nanmedian()       # Median ignoring NaN
np.nanstd()          # Standard deviation ignoring NaN
np.nanvar()          # Variance ignoring NaN
np.nanmin()          # Minimum ignoring NaN
np.nanmax()          # Maximum ignoring NaN
np.nansum()          # Sum ignoring NaN
np.nanprod()         # Product ignoring NaN
np.nanpercentile()   # Percentile ignoring NaN
np.nanquantile()     # Quantile ignoring NaN
```

## 14. Array Indexing and Manipulation

```python
arr[0]               # First element
arr[-1]              # Last element
arr[1:5]             # Slicing
arr[::2]             # Step slicing
arr[0, 1]            # Access 2D element
arr[:, 0]            # First column
arr[0, :]            # First row
arr[arr > 10]        # Boolean indexing
arr[[0, 2, 4]]       # Fancy indexing

np.take()            # Take elements by indices
np.put()             # Put values at indices
np.put_along_axis()  # Put values along an axis
np.take_along_axis() # Take values along an axis
np.delete()          # Delete elements
np.insert()          # Insert elements
np.append()          # Append elements
np.copy()            # Copy array
np.flip()            # Reverse array
np.fliplr()          # Flip left to right
np.flipud()          # Flip upside down
np.roll()            # Roll elements
np.rot90()           # Rotate array 90 degrees
np.tile()            # Repeat array
np.repeat()          # Repeat elements
np.pad()             # Add padding
np.broadcast_to()    # Broadcast to a shape
np.broadcast_arrays()# Broadcast arrays
```

## 15. Set Operations

```python
np.unique()          # Unique elements
np.union1d()         # Union of arrays
np.intersect1d()     # Intersection
np.setdiff1d()       # Difference
np.setxor1d()        # Symmetric difference
np.isin()            # Membership testing
```

## 16. Data Type Functions

```python
np.dtype()           # Create data type
np.astype()          # No general np.astype function; use arr.astype()
arr.astype()         # Convert data type
np.can_cast()        # Check whether casting is possible
np.result_type()     # Determine result data type
np.common_type()     # Find common data type
np.iinfo()           # Integer type information
np.finfo()           # Floating-point type information
np.issubdtype()      # Check data type category
np.issubclass_()     # Check type relationship
```

## 17. Mathematical Constants

```python
np.pi               # Pi
np.e                # Euler's number
np.euler_gamma      # Euler-Mascheroni constant
np.inf              # Infinity
np.nan              # Not a Number
np.newaxis          # Add a new dimension
np.PZERO            # Positive zero
np.NZERO            # Negative zero
```

## 18. File Input and Output Functions

```python
np.save()            # Save array to .npy
np.load()            # Load .npy or .npz
np.savez()           # Save multiple arrays
np.savez_compressed()# Save compressed arrays
np.savetxt()         # Save array as text
np.loadtxt()         # Load text data
np.genfromtxt()      # Load text with missing-value handling
np.fromfile()        # Read binary or text file
np.tofile()          # Write array to file
np.memmap()          # Memory-mapped array
```

## 19. Useful NumPy Utility Functions

```python
np.copyto()          # Copy values into an array
np.may_share_memory()# Check possible shared memory
np.shares_memory()   # Check shared memory
np.array_split()     # Split array
np.broadcast()       # Create broadcast object
np.nditer()          # Iterate over array
np.ndenumerate()     # Iterate with indices
np.ndindex()         # Generate multidimensional indices
np.meshgrid()        # Create coordinate grids
np.mgrid             # Multidimensional grid
np.ogrid             # Open multidimensional grid
np.argwhere()        # Find indices of true elements
np.apply_along_axis()# Apply function along axis
np.apply_over_axes() # Apply function over axes
np.vectorize()       # Vectorize a Python function
np.frompyfunc()      # Create universal function
np.diff()            # Calculate differences
np.ediff1d()         # Differences of flattened array
np.interp()          # One-dimensional interpolation
```

## 20. Complete Practical Example

```python
import numpy as np

# Create array
arr = np.array([10, 20, 30, 40, 50])

# Array information
print("Array:", arr)
print("Shape:", arr.shape)
print("Size:", arr.size)
print("Dimensions:", arr.ndim)
print("Data Type:", arr.dtype)

# Mathematical operations
print("Addition:", np.add(arr, 5))
print("Subtraction:", np.subtract(arr, 5))
print("Multiplication:", np.multiply(arr, 2))
print("Division:", np.divide(arr, 2))
print("Square:", np.square(arr))
print("Square Root:", np.sqrt(arr))

# Statistical operations
print("Mean:", np.mean(arr))
print("Median:", np.median(arr))
print("Standard Deviation:", np.std(arr))
print("Variance:", np.var(arr))
print("Minimum:", np.min(arr))
print("Maximum:", np.max(arr))
print("Sum:", np.sum(arr))

# Reshaping
matrix = arr.reshape(5, 1)
print("Reshaped Array:", matrix)

# Sorting
print("Sorted:", np.sort(arr))

# Filtering
print("Values greater than 20:", arr[arr > 20])

# Random numbers
rng = np.random.default_rng(42)
print("Random:", rng.random(5))
```

## 21. Official NumPy Documentation

Official Website:
https://numpy.org/

NumPy Reference:
https://numpy.org/doc/stable/reference/

NumPy Quickstart:
https://numpy.org/doc/stable/user/quickstart.html

NumPy API Reference:
https://numpy.org/doc/stable/reference/routines.html


'''
