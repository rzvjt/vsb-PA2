# Parallel Algorithms 2

Credit tasks from the Parallel Algorithms 2 course, written in CUDA C++17.
Built and tested on Fedora Linux with CUDA 12 on an RTX 3050 (sm_86).

## Building

```sh
make            # build everything into build/
make run        # build and run all tasks (or run-a, run-b, run-c)
make SAN=1 run  # debug build, run under compute-sanitizer
make clean      # remove build/
```

Dependencies (Fedora):

```sh
sudo dnf install freeglut-devel glew-devel mesa-libGLU-devel freeimage-devel opencv-devel
```

## Tasks

- **[A](CreditTaskA/CreditTaskA.md)** - Discretize a large random vector matrix, find the vector farthest from the origin and the vector farthest from it.
- **[B](CreditTaskB/CreditTaskB.md)** - Spread an outbreak across a map with textures and CUDA-OpenGL interop. Output: [data/map_out.png](data/map_out.png).
- **[C](CreditTaskC/CreditTaskC.md)** - Find rotated patterns in an image.

B and C read their images from `data/` by default; you can also pass paths as arguments.

## Structure

```
PA2/
├── CreditTaskA/   # Source + assignment
├── CreditTaskB/
├── CreditTaskC/
├── data/          # Input images and reference output
├── .gitignore
├── Makefile
└── README.md
```
