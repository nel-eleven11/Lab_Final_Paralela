#include <cstdio>
#include <ctime>
#include <curand_kernel.h>

__global__ void imprimir_brillos(unsigned long long seed) {
    int num_bloque = blockIdx.x;
    int num_hilo_de_bloque = threadIdx.x;
    int gid = num_bloque * blockDim.x + num_hilo_de_bloque;

    // Estado Philox por hilo
    curandStatePhilox4_32_10_t state;
    curand_init(seed, gid, 0, &state);

    // Entero uniforme en [0, 9]
    int brillo = curand(&state) % 10;

    printf("Galaxia %d - Estrella %d - Brillo %d\n",
           num_bloque, num_hilo_de_bloque, brillo);
}

int main() {
    unsigned long long seed = static_cast<unsigned long long>(time(nullptr));

    dim3 grid(2);   // 2 bloques
    dim3 block(10); // 10 hilos por bloque

    imprimir_brillos<<<grid, block>>>(seed);
    cudaDeviceSynchronize();
    return 0;
}