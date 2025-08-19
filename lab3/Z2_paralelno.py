import pyopencl as cl
import numpy as np
import time

PI25DT = 3.141592653589793238462643

platforms = cl.get_platforms()
devices = platforms[0].get_devices()
context = cl.Context(devices)
queue = cl.CommandQueue(context)

kernel_code = """
__kernel void compute_pi(__global const int *n, __global double *results, const int M) {
    int gid = get_global_id(0);
    double h = 1.0 / (double)(*n);
    double sum = 0.0;
    for (int i = gid * M + 1; i <= *n; i += get_global_size(0) * M) {
        for (int j = 0; j < M && (i + j) <= *n; j++) {
            double x = h * ((double)(i + j) - 0.5);
            sum += 4.0 / (1.0 + x * x);
        }
    }
    results[gid] = h * sum;
}
"""

program = cl.Program(context, kernel_code).build()

def compute_pi(n, M, L):
    if n == 0:
        return None
    
    results = np.zeros(L, dtype=np.float64)  
    
    n_buf = cl.Buffer(context, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=np.array([n], dtype=np.int32))
    results_buf = cl.Buffer(context, cl.mem_flags.WRITE_ONLY, results.nbytes)
    
    global_size = (L,)
    local_size = (L,)
    start_time = time.time()
    program.compute_pi(queue, global_size, local_size, n_buf, results_buf, np.int32(M))
    queue.finish()
    execution_time = time.time() - start_time
    
    cl.enqueue_copy(queue, results, results_buf).wait()
    
    pi = np.sum(results)
    
    return pi, execution_time

def main():
    print("PARALELNO")
    
    possible_M = [128, 256, 512, 1024, 2048]
    possible_L = [16, 32, 64, 128, 256]

    while True:
        n = eval(input("Unesite broj elemenata reda (N): "))
        if n == 0:
            break

        best_time = float('inf')
        best_M = None
        best_L = None
        
        for M in possible_M:
            for L in possible_L:
                if L <= n:  #osiguravamo da L ne bude veće od N
                    pi, exec_time = compute_pi(n, M, L)
                    print(f"M: {M}, L: {L}, π je približno {pi:.16f}, greška je {abs(pi - PI25DT):.16f}")
                    print(f"Vrijeme izvršavanja: {exec_time:.6f} sekundi")

                    if exec_time < best_time:
                        best_time = exec_time
                        best_M = M
                        best_L = L

        if best_M is not None and best_L is not None:
            print(f"\nOptimalni parametri - M: {best_M}, L: {best_L}, Vrijeme: {best_time:.6f} sekundi")

if __name__ == "__main__":
    main()
