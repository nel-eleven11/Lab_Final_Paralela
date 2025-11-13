#include <cstdio>
#include <ctime>
#include <curand_kernel.h>


__global__ void imprimir_galaxia_sincronizada(unsigned long long seed) {
    int num_bloque = blockIdx.x;
    int num_hilo_de_bloque = threadIdx.x;
    int dim = blockDim.x;
    int gid = num_bloque * blockDim.x + num_hilo_de_bloque;
    
    extern __shared__ int brillo_shared[];
    __shared__ float promedio_brillo;
    if(num_hilo_de_bloque == 0){
        promedio_brillo = 0.0f;
    }
    
    __syncthreads();

    curandStatePhilox4_32_10_t state;
    curand_init(seed, gid, 0, &state);

    int brillo = curand(&state) % 10;
    brillo_shared[num_hilo_de_bloque] = brillo;
    float promedio_hilo = float(brillo_shared[num_hilo_de_bloque])/float(dim);
    atomicAdd(&promedio_brillo, promedio_hilo);

    __syncthreads();

    if (num_hilo_de_bloque == 0) {
        printf("Galaxia %d completa - Brillo promedio: %.2f \n", num_bloque, promedio_brillo);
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