# Credit Task A

## Tasks
Imagine you are in an n-dimensional space where each object is described by an n-dimensional vector of real numbers from any range, not necessarily $<0.0; 1,0>$. Generate a sufficient number of these objects into one large matrix $M0$ $[m\times n]$, where $m>2^{20}$ and $n$ is big enough with respect to available memory. Think about the orientation of the matrix (row/column matrix). 

1. Discretize the given matrix according to the rules you specify, so that each object/vector is ultimately represented by a vector of elements of data type uint8_t or uint32_t. You can set these rules arbitrarily, but all settings must be specified in the form of method parameters, while ensuring that the data topology is not changed. In other words, normalization and other operations must be performed over the same space and all vectors are converted identically. The output will be a new matrix $M1$ with the same orientation.
2. Find the object that is farthest to the origin of the new vector space (the zero vector).
3. Find the element farthest to this found element.
4. Using our helper routines, experimentally verify the runtime of each kernel.

Maximize the number of operations that can take place in parallel.

## Method of submitting solutions
Your solution should be simple enough and can be written in a single *.cu file. You can use our template project. In that case, send me to my email only the single file.
Deadlines:
- **23th. March 2025 - for the full-time students**
- **23th. March 2025 - for students in the combined form of study**
