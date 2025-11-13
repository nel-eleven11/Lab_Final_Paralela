#include <stdio.h>
#include <curand.h>
#include <curand_kernel.h>

__global__ void helloFromGPU() {
    printf("Hello World from GPU! Hilo: %d\n", threadIdx.x);
}

int main() {
// Llamada al kernel: <<<número de bloques, número de hilos por bloque>>>
    helloFromGPU<<<1, 10>>>();
// Sincronización: espera a que todos los hilos terminen de ejecutarse
    cudaDeviceSynchronize();
return 0;
}   