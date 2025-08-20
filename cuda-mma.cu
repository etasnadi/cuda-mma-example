#include <stdint.h>
#include <cuda_fp16.h>
#include <stdio.h>

template<uint32_t M, uint32_t N>
__device__ inline void load_m16n8_fp16_shmem(__half* shmem, uint32_t& r0, uint32_t& r1){
    uint32_t laneId = threadIdx.x % warpSize;
    uint32_t offset = 0;

    if(laneId < 16){
        offset = laneId*N;
    }

    asm(
        ".reg .u64 shmem_addr_16x8;"
        ".reg .u32 shmem_addr_32_16x8;"
        "cvta.to.shared.u64 shmem_addr_16x8, %2;"
        "cvt.u32.u64 shmem_addr_32_16x8, shmem_addr_16x8;"
        "ldmatrix.sync.aligned.m8n8.x2.shared::cta.b16 {%0, %1}, [shmem_addr_32_16x8];"
            : "=r"(r0), "=r"(r1)
            : "l"(&shmem[offset])
    );
}

template<uint32_t M, uint32_t N>
__device__ inline void load_m8n8_fp16_shmem(__half* shmem, uint32_t& r0){
    uint32_t laneId = threadIdx.x % warpSize;
    uint32_t offset = 0;

    if(laneId < 8){
        offset = laneId*N;
    }

    asm(
        ".reg .u64 shmem_addr_8x8;"
        ".reg .u32 shmem_addr_32_8x8;"
        "cvta.to.shared.u64 shmem_addr_8x8, %1;"
        "cvt.u32.u64 shmem_addr_32_8x8, shmem_addr_8x8;"
        "ldmatrix.sync.aligned.m8n8.x1.trans.shared::cta.b16 {%0}, [shmem_addr_32_8x8];"
            : "=r"(r0)
            : "l"(&shmem[offset])
    );
}

// fp16 multiplication of matrices
// A: MxK -> 16x8   -> 4 elems per thread -> one instruction loads 2xfp16 elems
// B: KxN -> 8x8    -> 2 elems per thread -> 4 bytes
// C: MxN -> 16x8   -> 4 elems per thread -> 8 bytes
template<uint32_t M, uint32_t K, uint32_t N>
__global__ void mul_mma(__half* a, __half* b, half* c){
    alignas(16) __shared__ __half ash[M*K];
    alignas(16) __shared__ __half bsh[K*N];
    //alignas(16) __shared__ __half csh[M*N];

    uint32_t laneId = threadIdx.x % warpSize;

    // Load shmem
    uint32_t ay = laneId / K;
    uint32_t ax = laneId % K;

    uint32_t arpw = warpSize/K;
    for(int pass = 0; pass < (M*K)/warpSize; pass++){
        uint32_t idx = pass*arpw*K + ay*K+ax;
        ash[idx] = a[idx];
    }

    uint32_t by = laneId / N;
    uint32_t bx = laneId % N;

    uint32_t brpw = warpSize / N;
    for(int pass = 0; pass < (K*N)/warpSize; pass ++){
        uint32_t idx = pass*brpw*N + by*N+bx;
        bsh[idx] = b[idx];
    }
    __syncthreads();

    // Storage for fragments
    uint32_t a_r0;
    uint32_t a_r1;

    uint32_t b_r0;
    
    uint32_t cd_r0 = 0;
    uint32_t cd_r1 = 0;

    // Load matrices from shmem
    load_m16n8_fp16_shmem<M, K>(ash, a_r0, a_r1);
    load_m8n8_fp16_shmem<M, K>(bsh, b_r0);

    // Call mm
    asm volatile(
        // d, a, b, c; d=a*b+c; d=c
        "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3}, {%4}, {%5, %6};"
        : "=r"(cd_r0), "=r"(cd_r1)
        : "r"(a_r0), "r"(a_r1), "r"(b_r0), "r"(cd_r0), "r"(cd_r1)
    );

    // Manual store
    // Indices for m16n8k8:
    // https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-fragment-mma-1688
    uint32_t groupID = laneId >> 2;
    uint32_t threadID_in_group = laneId % 4;

    uint32_t row00 = groupID;
    uint32_t row01 = groupID;
    uint32_t row10 = groupID+8;
    uint32_t row11 = groupID+8;

    uint32_t col00 = (threadID_in_group * 2) + (0 & 0x1);
    uint32_t col01 = (threadID_in_group * 2) + (1 & 0x1);
    uint32_t col10 = (threadID_in_group * 2) + (2 & 0x1);
    uint32_t col11 = (threadID_in_group * 2) + (3 & 0x1);

    c[row00 * N + col00] = ((__half*) &cd_r0)[0];
    c[row01 * N + col01] = ((__half*) &cd_r0)[1];
    c[row10 * N + col10] = ((__half*) &cd_r1)[0];
    c[row11 * N + col11] = ((__half*) &cd_r1)[1];

    // Stmatrix store (only stores to shmem, not before sm_90)

    /*
    uint32_t offset = 0;

    if(laneId < 16){
        offset = laneId*N;
    }

    asm volatile(
        ".reg .u64 shmem_addr;"
        ".reg .u32 shmem_addr_32;"
        "cvta.to.shared.u64 shmem_addr, %0;"
        "cvt.u32.u64 shmem_addr_32, shmem_addr;"
        "stmatrix.sync.aligned.m8n8.x2.shared::cta.b16 [shmem_addr_32], {%1, %2};"
        :
        : "l"(csh + offset), "r"(cd_r0), "r"(cd_r1)
    );
    */
}

void mma_test(){
    printf("--------------------------------------\n");
    // Possible multiplications:
    // .m8n8k4
    // .m16n8k8
    // .m16n8k16

    // Use m16n8k8  fp16
    const uint32_t M = 16;
    const uint32_t K = 8;
    const uint32_t N = 8;
    __half *d_a, *h_a;
    __half *d_b, *h_b;
    __half *d_c, *h_c, *h_refc;
    
    h_a = new __half[M*K];
    h_b = new __half[K*N];
    h_c = new __half[M*N];
    h_refc = new __half[M*N];
    
    cudaMalloc(&d_a, M*K*sizeof(__half));
    cudaMalloc(&d_b, K*N*sizeof(__half));
    cudaMalloc(&d_c, M*N*sizeof(__half));

    // Initialize
    int idx = 0;
    for(int i = 0; i < int(M); i++){
        for(int j = 0; j < int(K); j++){
            h_a[i*K+j] = __half( 1.0/ ((idx%13)+1) );
            idx += 1;
        }
    }
    idx = 0;
    for(int i = 0; i < int(K); i++){
        for(int j = 0; j < int(N); j++){
            h_b[i*N+j] = __half( 1.0/ ((idx%9)+1) );
            idx += 1;
        }
    }

    // Compute result
    cudaMemcpy(d_a, h_a, M*K*sizeof(__half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, K*N*sizeof(__half), cudaMemcpyHostToDevice);
    mul_mma<M, N, K><<<1, 32>>>(d_a, d_b, d_c);
    cudaMemcpy(h_c, d_c, M*N*sizeof(__half), cudaMemcpyDeviceToHost);
    
    // Compute reference
    for(int i = 0; i < int(M); i++){
        for(int j = 0; j < int(N); j++){
            __half dot = 0.0;
            for(int k = 0; k < int(K); k++){
                dot += h_a[i*K+k]*h_b[k*N+j];
            }
            h_refc[i*N+j] = dot;
        }
    }    

    // Compare reference and result
    double msqe = 0.0;
    printf("Reference:\n");
    for(int i = 0; i < int(M); i++){
        for(int j = 0; j < int(N); j++){
            printf("%.4f ", float(h_refc[i*N+j]));
        }
        printf("\n");
    }
    printf("Result:\n");
    for(int i = 0; i < int(M); i++){
        for(int j = 0; j < int(N); j++){
            double diff = float(h_refc[i*N+j]) - float(h_c[i*N+j]);
            msqe += diff*diff;
            printf("%.4f ", float(h_c[i*N+j]));
        }
        printf("\n");
    }
    printf("MSE: %f\n", msqe);

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    delete[] h_a;
    delete[] h_b;
    delete[] h_c;
    delete[] h_refc;
}

int main(int argc, char** argv){
    mma_test();
}