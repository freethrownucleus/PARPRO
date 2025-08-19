import pyopencl as cl
import numpy as np
import time

kernel_code = """
int is_prime(int num) {
    if (num <= 1) return 0;
    if (num == 2) return 1;
    if (num % 2 == 0) return 0;
    for (int i = 3; i * i <= num; i += 2) {
        if (num % i == 0) return 0;
    }
    return 1;
}

__kernel void count_primes_atomic(__global const int* array, __global int* prime_count, int N, int G) {
    int global_id = get_global_id(0);

    int start = (N / G) * global_id;
    int end = start + (N / G);
    if (global_id == G - 1) {
        end = N;
    }

    int local_prime_count = 0;
    for (int i = start; i < end; ++i) {
        if (is_prime(array[i])) {
            local_prime_count++;
        }
    }

    atomic_add(prime_count, local_prime_count);
}

__kernel void count_primes_non_atomic(__global const int* array, __global int* prime_count, int N, int G) {
    int global_id = get_global_id(0);

    int start = (N / G) * global_id;
    int end = start + (N / G);
    if (global_id == G - 1) {
        end = N;
    }

    int local_prime_count = 0;
    for (int i = start; i < end; ++i) {
        if (is_prime(array[i])) {
            local_prime_count++;
        }
    }

    prime_count[global_id] = local_prime_count;
}
"""

def count_primes_with_opencl(N, G, L, use_atomic=True):
    array = np.arange(1, N + 1, dtype=np.int32)
    prime_count = np.zeros(G if not use_atomic else 1, dtype=np.int32)

    platform = cl.get_platforms()[0]
    device = platform.get_devices()[0]
    context = cl.Context([device])
    queue = cl.CommandQueue(context)
    #kompajliramo OpenCL program iz kernela (kernel_code) unutar konteksta
    program = cl.Program(context, kernel_code).build()

    mf = cl.mem_flags
    array_buf = cl.Buffer(context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=array)
    prime_count_buf = cl.Buffer(context, mf.WRITE_ONLY | mf.COPY_HOST_PTR, hostbuf=prime_count)

    global_size = (G,)
    local_size = (L,)
    kernel = program.count_primes_atomic if use_atomic else program.count_primes_non_atomic
    kernel.set_args(array_buf, prime_count_buf, np.int32(N), np.int32(G))

    start_time = time.time()
    cl.enqueue_nd_range_kernel(queue, kernel, global_size, local_size)
    queue.finish()
    end_time = time.time()

    cl.enqueue_copy(queue, prime_count, prime_count_buf).wait()
    
    total_primes = prime_count.sum() if not use_atomic else prime_count[0]
    
    return total_primes, end_time - start_time

def main():
    N = eval(input("Unesite broj elemenata reda (N): "))
    possible_G = [64, 128, 256, 512, 1024]
    possible_L = [16, 32, 64, 128, 256]
    
    best_time_atomic = float('inf')
    best_G_atomic = None
    best_L_atomic = None
    best_time_non_atomic = float('inf')
    best_G_non_atomic = None
    best_L_non_atomic = None

    for G in possible_G:
        for L in possible_L:
            if G % L == 0:  
                prime_count_atomic, duration_atomic = count_primes_with_opencl(N, G, L, use_atomic=True)
                print(f"Atomic - G: {G}, L: {L}, Vrijeme: {duration_atomic:.5f} sekundi, Prosti brojevi: {prime_count_atomic}")
                if duration_atomic < best_time_atomic:
                    best_time_atomic = duration_atomic
                    best_G_atomic = G
                    best_L_atomic = L
                
                prime_count_non_atomic, duration_non_atomic = count_primes_with_opencl(N, G, L, use_atomic=False)
                print(f"Non-Atomic - G: {G}, L: {L}, Vrijeme: {duration_non_atomic:.5f} sekundi, Prosti brojevi: {prime_count_non_atomic}")
                if duration_non_atomic < best_time_non_atomic:
                    best_time_non_atomic = duration_non_atomic
                    best_G_non_atomic = G
                    best_L_non_atomic = L

    print(f"\nOptimalni parametri za atomic - G: {best_G_atomic}, L: {best_L_atomic}, Vrijeme: {best_time_atomic:.5f} sekundi")
    print(f"Optimalni parametri za non-atomic - G: {best_G_non_atomic}, L: {best_L_non_atomic}, Vrijeme: {best_time_non_atomic:.5f} sekundi")

if __name__ == "__main__":
    main()
