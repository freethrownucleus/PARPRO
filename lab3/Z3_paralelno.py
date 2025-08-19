import pyopencl as cl
import numpy as np
import time
import math


kernel_code = """
// azurira vrijednosti mreznih tocaka (psi matrice) temeljem susjednih tocaka
__kernel void jacobi_step(__global double *new_psi, __global const double *old_psi, const int m, const int n)
{
    int i = get_global_id(0) + 1;
    int j = get_global_id(1) + 1;
    
    if (i <= m && j <= n) {
        new_psi[i * (m + 2) + j] = 0.25 * (old_psi[(i - 1) * (m + 2) + j] +
                                           old_psi[(i + 1) * (m + 2) + j] +
                                           old_psi[i * (m + 2) + j - 1] +
                                           old_psi[i * (m + 2) + j + 1]);
    }
}

// kvadratna razlika izmedu novih i starih vrijednosti psi matrice
__kernel void compute_deltasq(__global double *newArr, __global double *oldArr, __global double *delta_sq, const unsigned int m, const unsigned int n)
{
    int i = get_global_id(0) + 1;
    int j = get_global_id(1) + 1;
    double diff = newArr[i * (m + 2) + j] - oldArr[i * (m + 2) + j];
    delta_sq[i * (m + 2) + j] = diff * diff;
}

__kernel void copy_psi(__global const double *src, __global double *dest, int m, int n)
{
    int i = get_global_id(0) + 1;
    int j = get_global_id(1) + 1;
    dest[i * (m + 2) + j] = src[i * (m + 2) + j];
}
"""

#postavlja rubne uvjete za psi matricno polje na osnovu zadanih parametara b, h i w
def set_boundary_conditions(psi, m, n, b, h, w):
    for i in range(b + 1, b + w):
        psi[i * (m + 2)] = i - b
    for i in range(b + w, m + 1):
        psi[i * (m + 2)] = w
    for i in range(1, h + 1):
        psi[(m + 1) * (m + 2) + i] = w
    for i in range(h + 1, h + w):
        psi[(m + 1) * (m + 2) + i] = w - i + h
    return psi

#skalira velicinu mreze i postavlja pocetne uvjete za psi
def initialize_grid(scale, b_base=10, h_base=15, w_base=5, m_base=32, n_base=32):
    b = b_base * scale
    h = h_base * scale
    w = w_base * scale
    m = m_base * scale
    n = n_base * scale
    psi = np.zeros((m + 2) * (n + 2))
    psi = set_boundary_conditions(psi, m, n, b, h, w)
    return psi, m, n


platform = cl.get_platforms()[0]
device = platform.get_devices()[0]
context = cl.Context([device])
queue = cl.CommandQueue(context)

program = cl.Program(context, kernel_code).build()


def run_simulation(psi, m, n, num_iterations, print_freq=100, tolerance=0.0):
    new_psi = np.zeros((m + 2) * (n + 2))
    initial_norm = np.sqrt(np.dot(psi, psi))
    error = float('inf')

    psi_buf = cl.Buffer(context, cl.mem_flags.READ_WRITE | cl.mem_flags.COPY_HOST_PTR, hostbuf=psi)
    new_psi_buf = cl.Buffer(context, cl.mem_flags.READ_WRITE, new_psi.nbytes)
    delta_sq_buf = cl.Buffer(context, cl.mem_flags.WRITE_ONLY, new_psi.nbytes)

    start_time = time.time()
    for iteration in range(1, num_iterations + 1):
        program.jacobi_step(queue, (m, n), None, new_psi_buf, psi_buf, np.int32(m), np.int32(n))
        queue.finish()

        if iteration == 1 or iteration % 100 == 0:
            program.compute_deltasq(queue, (m, n), None, new_psi_buf, psi_buf, delta_sq_buf, np.int32(m), np.int32(n))
            delta_sq = np.zeros_like(new_psi)
            cl.enqueue_copy(queue, delta_sq, delta_sq_buf).wait()
            error = math.sqrt(np.sum(delta_sq)) / initial_norm

            print(f"{iteration}. iteracija, pogreška: {error}")

        program.copy_psi(queue, (m, n), None, new_psi_buf, psi_buf, np.int32(m), np.int32(n))
        queue.finish()

    end_time = time.time()
    print(f"Ukupno vrijeme: {end_time - start_time} sekundi")
    print(f"Konacna pogreška: {error}")


if __name__ == "__main__":
    scale = 64
    num_iterations = 1000
    print(f"Ulazni parametri: mjerilo={scale}, iteracije={num_iterations}")

    psi, m, n = initialize_grid(scale)
    run_simulation(psi, m, n, num_iterations)
