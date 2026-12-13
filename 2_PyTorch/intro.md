# Tensors

A **tensor** (`torch.Tensor`) is a specialized, multi-dimensional array used as the fundamental data structure to encode model inputs, outputs, and parameters.

While tensors behave very similarly to NumPy `ndarrays`, they provide two critical capabilities built specifically for deep learning:
- **Hardware Acceleration**: Unlike NumPy arrays which only run on CPUs, PyTorch tensors can run on GPUs and other specialized hardware accelerators to perform massive parallel computations.
- **Automatic Differentiation**: Tensors integrate directly with PyTorch’s `autograd` engine, allowing them to automatically track operations and compute gradients during neural network training.

### Tensor Dimensions

Tensors generalize scalars, vectors, and matrices into any number of dimensions:
- **0D Tensor (Scalar)**. A single number (e.g., `torch.tensor(7)`).
- **1D Tensor (Vector)**. A simple list of numbers (e.g., `torch.tensor([1, 2, 3])`).
- **2D Tensor (Matrix)**. A grid with rows and columns (e.g., `torch.tensor([[1, 2], [3, 4]])`).
- **ND Tensor**. Higher-dimensional arrays, such as a 3D tensor representing a color image (`[channels, height, width]`) or a 4D tensor representing a batch of images.

### Key Attributes & Usage

Every tensor is defined by three core attributes:
1. Shape (`tensor.shape`). The dimensions of the tensor (e.g., torch.Size([3, 4])).
2. Data Type (`tensor.dtype`). The type of elements stored inside, such as torch.float32 (default) or torch.int64. All elements in a single tensor must share the same data type.
3. Device (`tensor.device`). Where the tensor is stored in memory, such as 'cpu' or 'cuda'.

## Tensor Operations
PyTorch provides over 1,200 tensor operations that fall into five main categories: **arithmetic and matrix math, indexing and slicing, reshaping, joining and splitting, and device management**.

### 1. Arithmetic & Matrix Operations

PyTorch distinguishes between element-wise operations and linear algebra matrix products. When shapes differ, PyTorch automatically applies **broadcasting** rules (matching dimensions from right to left) to expand smaller tensors without copying data.

*   **Element-wise Math:** Standard operators (`+`, `-`, `*`, `/`, `**`) or functions (`torch.add`, `torch.mul`) apply operations to corresponding elements one by one.
*   **Matrix Multiplication:** Use the `@` operator or `torch.matmul(a, b)` for dot products and matrix multiplication (not `*`).
*   **Reductions:** Operations like `tensor.sum()`, `tensor.mean()`, `tensor.max()`, and `tensor.argmax()` compress values across the whole tensor or along a specific `dim`.
*   **In-Place Operations:** Methods ending with an underscore (`_`), such as `x.add_(5)`, mutate the tensor directly in memory. Avoid these during training, as they can break gradient tracking.

```python
import torch

a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
b = torch.tensor([[5.0, 6.0], [7.0, 8.0]])

elem_mul = a * b          # Element-wise: tensor([[5., 12.], [21., 32.]])
mat_mul = a @ b           # Matrix product: tensor([[19., 22.], [43., 50.]])
col_sum = a.sum(dim=0)    # Sum down rows: tensor([4., 6.])
```

### 2. Indexing & Slicing

Tensors support standard NumPy-style indexing and slicing to read or update specific sub-regions.

*   **Standard Slicing:** Access rows, columns, or ranges using `[row, col]` syntax.
*   **Boolean Masking:** Pass a boolean condition (e.g., `x[x > 2]`) to filter elements into a 1D tensor.
*   **Extracting Scalars:** Call `.item()` on a single-element tensor to extract a plain Python number.

```python
x = torch.tensor([[10, 20, 30], [40, 50, 60]])

first_row = x[0]          # tensor([10, 20, 30])
last_col = x[:, -1]       # tensor([30, 60])
filtered = x[x > 25]      # tensor([30, 40, 50, 60])
val = x[0, 1].item()      # 20 (plain Python int)
```

### 3. Reshaping & Dimension Manipulation

Most shape changes are "view" operations that alter how PyTorch reads the tensor's layout without copying underlying memory.

| Function | Behavior | Example |
| :--- | :--- | :--- |
| `x.reshape(shape)` | Changes tensor shape while keeping total elements constant; copies data only if non-contiguous. | `x.reshape(3, 2)` |
| `x.view(shape)` | Zero-copy reshape; faster than `reshape()`, but requires memory to be contiguous. | `x.view(-1)` (flattens to 1D) |
| `x.squeeze(dim)` | Removes dimensions of size `1`. | `torch.zeros(1, 3, 1).squeeze()` -> `(3,)` |
| `x.unsqueeze(dim)` | Inserts a new dimension of size `1` (often used to add a batch dimension). | `torch.zeros(3).unsqueeze(0)` -> `(1, 3)` |
| `x.permute(*dims)` | Reorders all dimensions at once (e.g., changing image channels). | `img.permute(1, 2, 0)` |
| `x.transpose(d0, d1)` | Swaps two specific dimensions. | `x.transpose(0, 1)` |

### 4. Joining & Splitting

Use these operations to combine multiple tensors into batches or break them into smaller pieces:

*   **Concatenate (`torch.cat`):** Joins tensors along an *existing* dimension (shapes must match on all other dimensions).
*   **Stack (`torch.stack`):** Joins tensors along a *new* dimension (all input tensors must have the exact same shape).
*   **Split / Chunk (`torch.split`, `torch.chunk`):** Divides a tensor into smaller sub-tensors by specific chunk sizes or a target number of pieces.

```python
t1 = torch.ones(2, 3)
t2 = torch.zeros(2, 3)

joined = torch.cat([t1, t2], dim=0)     # Shape: (4, 3)
stacked = torch.stack([t1, t2], dim=0)  # Shape: (2, 2, 3)
parts = torch.chunk(joined, 2, dim=0)   # Tuple of two (2, 3) tensors
```

### 5. Moving Tensors Across Devices (CPU / GPU)

Every tensor involved in an operation must live on the same device, or PyTorch will raise a runtime error. Use `.to()` to transfer tensors between CPU and GPU memory:

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Move tensor to GPU (if available)
x = torch.randn(3, 3).to(device)

# Move back to CPU (required before converting to NumPy)
x_cpu = x.cpu()
```