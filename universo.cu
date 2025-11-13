#include <cstdio>
#include <ctime>
#include <curand_kernel.h>
#include <cuda_runtime.h>

__global__ void imprimir_galaxia_sincronizada(unsigned long long seed,
                                              float* promedios_galaxia) {
    int num_bloque = blockIdx.x;
    int num_hilo_de_bloque = threadIdx.x;
    int dim = blockDim.x;
    int gid = num_bloque * blockDim.x + num_hilo_de_bloque;
    
    extern __shared__ int brillo_shared[];
    __shared__ float promedio_brillo;
    if (num_hilo_de_bloque == 0) {
        promedio_brillo = 0.0f;
    }
    
    __syncthreads();

    curandStatePhilox4_32_10_t state;
    curand_init(seed, gid, 0, &state);

    int brillo = curand(&state) % 10;
    brillo_shared[num_hilo_de_bloque] = brillo;

    float promedio_hilo = float(brillo_shared[num_hilo_de_bloque]) / float(dim);
    atomicAdd(&promedio_brillo, promedio_hilo);

    __syncthreads();

    if (num_hilo_de_bloque == 0) {
        promedios_galaxia[num_bloque] = promedio_brillo;
        printf("Galaxia %d completa - Brillo promedio: %.2f \n",
               num_bloque, promedio_brillo);
    }
}

int main() {
    unsigned long long seed = static_cast<unsigned long long>(time(nullptr));
    dim3 grid(10);   
    dim3 block(256); 
    size_t shmem = block.x * sizeof(int);

    int num_galaxias = grid.x;

    float* d_promedios;
    cudaMalloc(&d_promedios, num_galaxias * sizeof(float));

    imprimir_galaxia_sincronizada<<<grid, block, shmem>>>(seed, d_promedios);
    cudaDeviceSynchronize();

    float* h_promedios = new float[num_galaxias];
    cudaMemcpy(h_promedios, d_promedios,
               num_galaxias * sizeof(float),
               cudaMemcpyDeviceToHost);

    int mejor_idx = 0;
    float mejor_valor = h_promedios[0];
    for (int i = 1; i < num_galaxias; ++i) {
        if (h_promedios[i] > mejor_valor) {
            mejor_valor = h_promedios[i];
            mejor_idx = i;
        }
    }

    printf("La galaxia con mayor brillo promedio es la %d con %.2f\n",
           mejor_idx, mejor_valor);

    delete[] h_promedios;
    cudaFree(d_promedios);

    return 0;
}
