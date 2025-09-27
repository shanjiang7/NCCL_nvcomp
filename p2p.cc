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
    ncclComm_t *nccl_comms = NULL;
    cudaStream_t *streams = NULL;
    float **h_sendbuff = NULL;
    float **h_recvbuff = NULL;
    float **d_recvbuff = NULL;
    float **d_sendbuff = NULL;

    CUDACHECK(cudaGetDeviceCount(&num_gpus));

    if (num_gpus < 2) {
        printf("At least 2 GPU are necessary to create inter-GPU traffic\n");
        printf("Found only %d GPU(s) - pattern will be limited\n", num_gpus);
    }

    printf("Using %d GPUs for ring communication\n", num_gpus);

    int *devices = (int*)malloc(num_gpus*sizeof(int));
    for(int i=0; i<num_gpus; ++i){
        devices[i]=i;
    }

    nccl_comms = (ncclComm_t *)malloc(num_gpus*sizeof(ncclComm_t));
    streams = (cudaStream_t *)malloc(num_gpus*sizeof(cudaStream_t));
    h_sendbuff = (float **)malloc(num_gpus*sizeof(float*));
    h_recvbuff = (float **)malloc(num_gpus*sizeof(float*));
    d_recvbuff = (float **)malloc(num_gpus*sizeof(float*));
    d_recvbuff = (float **)malloc(num_gpus*sizeof(float*));


    //Use ncclCommInitAll for single process multi gpu
    printf("Initializing NCCL communicators\n");
    NCCLCHECK(ncclCommInitAll(nccl_comms, num_gpus, devices));

    //Create cuda stream
    for(int i=0; i<num_gpus; ++i){
        CUDACHECK(cudaSetDevice(device[i]));
        CUDACHECK(cudaStreamCreate(&streams[i]));

        int rank, size, device;
        NCCLCHECK(ncclCommUserRank(nccl_comms[i], &rank));
        NCCLCHECK(ncclCommCount(nccl_comms[i], &size));
        NCCLCHECK(ncclCommCuDevice(nccl_comms[i], &device));
        printf("  GPU %d -> NCCL rank %d/%d on CUDA device %d\n", i, rank, size, device);
    }

    //set topology
    const size_t count = 256 * 1024 * 1024;
    const size_bytes = sizeof(float)*count;

    //allocate buffer for GPU
    for(int i=0; i<num_gpus; ++i){
        CUDACHECK(cudaSetDevice(devices[i]));
        h_recvbuff[i]=(float *)malloc(size_bytes);
        h_sendbuff[i]=(float *)malloc(size_bytes);
        CUDACHECK(cudaMalloc((void **)&d_recvbuff[i], size_bytes));
        CUDACHECK(cudaMalloc((void **)&d_sendbuff[i], size_bytes));

        for (size_t j = 0; j < count; j++) {
        h_sendbuff[i][j] = (float)(i * 1000 + j % 1000);
        }

        CUDACHECK(cudaMemcpy(d_sendbuff[i],h_sendbuff[i]), size_bytes, cudaMemcpyHostToDevice);
        
    }

    //Execute p2p communication
    NCCLCHECK(ncclGroupStart());
    for(int i=0; i<num_gpus; ++i){
        int next = (i+1)%num_gpus;
        int prev = (i-1+num_gpus)%num_gpus;
        printf("  GPU %d sends to GPU %d, receives from GPU %d\n", i, next, prev);
        NCCLCHECK(ncclSend(d_sendbuff, count, ncclFloat, next, nccl_comms[i], streams[i]));
        NCCLCHECK(ncclReceive(d_recvbuff, count, ncclFloat, prev,nccl_comms[i], streams[i]));
    }
    NCCLCHECK(ncclGroupend());

    for(int i=0; i<num_gpus; ++i){
        CUDACHECK(cudaSetDevice(devices[i]));
        CUDACHECK(cudaStreamSynchronize(streams[i]));
    }

    //Verification

    printf("Verifying data correctness\n");
    bool all_correct = true;

    for (int i = 0; i < num_gpus; i++) {
        CUDACHECK(cudaSetDevice(devices[i]));
        CUDACHECK(cudaMemcpy(h_recvbuff[i], d_recvbuff[i], size_bytes,
                            cudaMemcpyDeviceToHost));

        int prev = (i - 1 + num_gpus) % num_gpus;
        // Verify that GPU i received data from GPU prev
        float expected = (float)(prev * 1000);
        bool correct = (h_recvbuff[i][0] == expected);

        printf("  GPU %d received data from GPU %d: %s\n", i, prev,
            correct ? "CORRECT" : "ERROR");

        if (!correct) {
        all_correct = false;
        printf("  Expected %.0f, got %.0f\n", expected, h_recvbuff[i][0]);
        }
    }

    if (all_correct) {
        printf("SUCCESS - All GPUs received correct data\n");
    } else {
        printf("FAILURE - Data verification failed\n");
    }

    //Clean

    for(int i=0; i<num_gpus; ++i){
        CUDACHECK(cudaSetDevice(devices[i]));
        free(h_recvbuff[i]);
        free(h_sendbuff[i]);
        CUDACHECK(cudaFree(d_recvbuff[i]));
        CUDACHECK(cudaFree(d_sendbuff[i]));
    }

    for (int i = 0; i < num_gpus; i++) {
        NCCLCHECK(ncclCommDestroy(nccl_comms[i]));
        CUDACHECK(cudaSetDevice(devices[i]));
        CUDACHECK(cudaStreamDestroy(streams[i]));
    }

    free(devices);
    free(nccl_comms);
    free(streams);
    free(h_sendbuff);
    free(h_recvbuff);
    free(d_sendbuff);
    free(d_recvbuff);

    return 0;
}