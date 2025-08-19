import numpy as np
import time
import math


def set_boundary_conditions(psi, m, n, b, h, w):
    psi[b + 1:b + w, 0] = np.arange(1, w)
    psi[b + w:m + 1, 0] = w
    psi[m + 1, 1:h + 1] = w
    psi[m + 1, h + 1:h + w] = w - np.arange(1, w)
    return psi


def initialize_grid(scale, b_base=10, h_base=15, w_base=5, m_base=32, n_base=32):
    b = b_base * scale
    h = h_base * scale
    w = w_base * scale
    m = m_base * scale
    n = n_base * scale
    psi = np.zeros((m + 2, n + 2))
    psi = set_boundary_conditions(psi, m, n, b, h, w)
    return psi, m, n


def jacobi_step(new_psi, old_psi, m, n):
    new_psi[1:m+1, 1:n+1] = 0.25 * (old_psi[:-2, 1:n+1] + old_psi[2:, 1:n+1] + old_psi[1:m+1, :-2] + old_psi[1:m+1, 2:])
    

def compute_error(new_psi, old_psi, m, n):
    delta_sq = (new_psi[1:m+1, 1:n+1] - old_psi[1:m+1, 1:n+1])**2
    return np.sqrt(np.sum(delta_sq))


def run_simulation(psi, m, n, num_iterations, print_freq=100, tolerance=0.0):
    new_psi = np.copy(psi)
    initial_norm = np.sqrt(np.sum(psi**2))
    error = float('inf')

    start_time = time.time()
    for iteration in range(1, num_iterations + 1):
        jacobi_step(new_psi, psi, m, n)
        error = compute_error(new_psi, psi, m, n) / initial_norm

        if iteration == 1 or iteration % print_freq == 0:
            print(f"{iteration}. iteracija, pogreška: {error}")

        if error < tolerance:
            print(f"Kovergirano nakon {iteration}. iteracije s pogreškom: {error}")
            break

        psi, new_psi = new_psi, psi

    end_time = time.time()
    print(f"Ukupno vrijeme: {end_time - start_time} sekundi")
    print(f"Konacna pogreška: {error}")
    

if __name__ == "__main__":
    scale = 64
    num_iterations = 1000
    print(f"Ulazni parametri: mjerilo={scale}, iteracije={num_iterations}")

    psi, m, n = initialize_grid(scale)
    run_simulation(psi, m, n, num_iterations)
