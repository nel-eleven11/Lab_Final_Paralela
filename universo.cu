#include <cstdio>
#include <ctime>
#include <curand_kernel.h>

__global__ void imprimir_galaxia_sincronizada(unsigned long long seed) {
    int num_bloque = blockIdx.x;
    int num_hilo_de_bloque = threadIdx.x;
    int gid = num_bloque * blockDim.x + num_hilo_de_bloque;

    extern __shared__ int brillo_shared[];

    curandStatePhilox4_32_10_t state;
    curand_init(seed, gid, 0, &state);

    int brillo = curand(&state) % 10;
    brillo_shared[num_hilo_de_bloque] = brillo;

    __syncthreads();

    if (num_bloque != 0 && num_hilo_de_bloque == 0) {
        unsigned long long start = clock64();
        while (clock64() - start < 1e9);
    }

    __syncthreads();

    if (num_hilo_de_bloque == 0) {
        printf("Galaxia %d completa: \n", num_bloque);
        for (int i = 0; i < blockDim.x; ++i) {
            printf("* Estrella %d - Brillo %d\n",
                   i, brillo_shared[i]);
        }
    }
}

int main() {
    unsigned long long seed = static_cast<unsigned long long>(time(nullptr));
    dim3 grid(2);
    dim3 block(10);
    size_t shmem = block.x * sizeof(int);

    imprimir_galaxia_sincronizada<<<grid, block, shmem>>>(seed);
    cudaDeviceSynchronize();
    return 0;
}