#include "cuda_runtime.h"
#include "nccl.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define NCCLCHECK(cmd)                                                         \
  do {                                                                         \
    ncclResult_t res = cmd;                                                    \
    if (res != ncclSuccess) {                                                  \
      fprintf(stderr, "Failed, NCCL error %s:%d '%s'\n", __FILE__, __LINE__,   \
              ncclGetErrorString(res));                                        \
      fprintf(stderr, "Failed NCCL operation: %s\n", #cmd);                    \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

#define CUDACHECK(cmd)                                                         \
  do {                                                                         \
    cudaError_t err = cmd;                                                     \
    if (err != cudaSuccess) {                                                  \
      fprintf(stderr, "Failed: Cuda error %s:%d '%s'\n", __FILE__, __LINE__,   \
              cudaGetErrorString(err));                                        \
      fprintf(stderr, "Failed CUDA operation: %s\n", #cmd);                    \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

int main(int argc, char *argv[]){

    int num_gpus = 0;
    CUDACHECK(cudaGetDeviceCount(&num_gpus));

    ncclComm_t *nccl_comms;
    cudaStream_t *streams;
    float **sendbuffer;
    float **recvbuffer;

    nccl_comms = (ncclComm_t *)malloc(num_gpus*sizeof(ncclComm_t));
    streams = (cudaStream_t *)malloc(num_gpus*sizeof(cudaStream_t));
    sendbuffer = (float **)malloc(num_gpus*sizeof(float*));
    recvbuffer = (float **)malloc(num_gpus*sizeof(float*));

    //Nccl Init
    NCCLCHECK(ncclCommInitAll(nccl_comms, num_gpus, NULL));

    const size_t size =32*1024*1024;

    for (int i=0; i<num_gpus; i++){
        CUDACHECK(cudaSetDevice(i));
        CUDACHECK(cudaStreamCreate(&stream[i]));

        CUDACHECK(cudaMalloc((void**)&sendbuffer[i],size*sizeof(float)));
        CUDACHECK(cudaMalloc((void**)&recvbuffer[i],size*sizeof(float)));

        CUDACHECK(cudaMemset(sendbuffer[i], 0, size*sizeof(float)));
        float rank_val=(float)i;
        CUDACHECK(cudaMemcpy(sendbuffer[i], &rank_val, sizeof(float),cudaMemcpyHostToDevice));
    }
    printf("Starting collective sum operation across all devices\n");

    NCCLCHECK(ncclGroupStart());
    for(int i = 0; i< num_gpus; ++i){
        NCCLCHECK(ncclAllReduce(sendbuffer[i], recvbuffer[i], size, ncclFloat, ncclSum, nccl_comms[i], streams[i]));
    }
    NCCLCHECK(ncclGroupEnd());

    for(int i=0; i<num_gpus; ++i){
        CUDACHECK(cudaSetDevice(i));
        CUDACHECK(cudaStreamSynchronize(streams[i]));
    }

    //Verify
    float expected = (float)(num_gpus * (num_gpus - 1) / 2);
    printf("Verifying results (expected sum: %.0f)\n", expected);

    bool success = true;
    for (int i = 0; i < num_gpus; i++) {
        float result;
        CUDACHECK(cudaSetDevice(i));
        CUDACHECK(cudaMemcpy(&result, recvbuff[i], sizeof(float),
                            cudaMemcpyDeviceToHost));

        if (result != expected) {
        printf("  Device %d received incorrect result: %.0f (expected %.0f)\n", i,
                result, expected);
        success = false;
        } else {
        printf("  Device %d correctly received sum: %.0f\n", i, result);
        }
    }

    //Free memory
    for(int i=0; i< num_gpus; i++){
        NCCLCHECK(ncclCommDestroy(nccl_comms[i]));
    }
    
    for(int i =0; i<num_gpus; i++){
        CUDACHECK(cudaSetDevice(i));
        CUDACHECK(cudaFree(sendbuffer[i]));
        CUDACHECK(cudaFree(recvbuffer[i]));
        CUDACHECK(cudaStreamDestroy(streams[i]));
    }

    free(nccl_comms);
    free(streams);
    free(sendbuff);
    free(recvbuff);

    return 0;
}