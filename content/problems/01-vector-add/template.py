import torch
import triton
import triton.language as tl


@triton.jit
def add_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    # TODO: Implement the vector addition kernel
    # Hints:
    # 1. Get the program ID with tl.program_id(axis=0)
    # 2. Calculate offsets for this block
    # 3. Create a mask for boundary handling
    # 4. Load x and y, add them, and store the result
    pass


def vector_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # TODO: Implement the wrapper function
    # 1. Create output tensor
    # 2. Calculate grid size
    # 3. Launch the kernel
    # 4. Return result
    output = torch.empty_like(x)
    n_elements = output.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)
    add_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=1024)
    return output
