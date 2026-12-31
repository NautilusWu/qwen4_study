// Minimal GPU test for the CUDA 13.4 toolchain on this driver: versions, device, one sm_121a kernel, checked result.
#include <cstdio>
#include <cuda_runtime.h>
__global__ void axpy(int n, float a, const float* x, float* y) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) y[i] = a * x[i] + y[i];
}
int main() {
  int drv = 0, rt = 0; cudaDriverGetVersion(&drv); cudaRuntimeGetVersion(&rt);
  cudaDeviceProp p; cudaError_t e = cudaGetDeviceProperties(&p, 0);
  printf("driver_api %d runtime %d device_query %s\n", drv, rt, cudaGetErrorString(e));
  if (e != cudaSuccess) return 2;
  printf("device %s sm_%d%d\n", p.name, p.major, p.minor);
  const int n = 1 << 20; float *x, *y; cudaMallocManaged(&x, n * 4); cudaMallocManaged(&y, n * 4);
  for (int i = 0; i < n; i++) { x[i] = 1.0f; y[i] = 2.0f; }
  axpy<<<(n + 255) / 256, 256>>>(n, 3.0f, x, y); e = cudaDeviceSynchronize();
  int bad = 0; for (int i = 0; i < n; i++) bad += (y[i] != 5.0f);
  printf("kernel %s mismatches %d\n", cudaGetErrorString(e), bad);
  return (e == cudaSuccess && bad == 0) ? 0 : 1;
}
