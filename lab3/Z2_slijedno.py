import time

PI25DT = 3.141592653589793238462643


def compute_pi(n):
    if n == 0:
        return None

    h = 1.0 / n
    sum = 0.0
    
    start_time = time.time()
    
    for i in range(1, n + 1):
        x = h * (i - 0.5)
        sum += 4.0 / (1.0 + x * x)
    
    pi = h * sum
    
    execution_time = time.time() - start_time
    
    return pi, execution_time


def main():
    print("SLIJEDNO")
    
    n = eval(input("Unesi broj elemenata reda: "))  
    pi, exec_time = compute_pi(n)
    
    if pi is not None:
        print(f"π je približno {pi:.16f}, greška je {abs(pi - PI25DT):.16f}")
        print(f"Vrijeme izvršavanja: {exec_time:.6f} sekundi")

if __name__ == "__main__":
    main()
