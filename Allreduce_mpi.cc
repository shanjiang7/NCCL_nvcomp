#include "cuda_runtime.h"
#include "nccl.h"
#include "mpi.h"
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

int get_local_rank(MPI_Comm comm){
    int world_rank;
    MPI_Comm_rank(comm, &world_rank);

    MPI_Comm node_comm;
    MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, world_rank, MPI_INFO_NULL, &node_comm);

    int local_rank;
    MPI_Comm_rank(node_comm, &local_rank);
    MPI_Comm_free(&node_comm);
    return local_rank;
}

int main(int argc, char *argv[]){
    int mpi_rank, mpi_size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);

    int local_rank;
    local_rank=get_local_rank(MPI_COMM_WORLD);

    int num_gpus=0;
    CUDACHECK(cudaGetDeviceCount(&num_gpus));
    CUDACHECK(cudaSetDevice(local_rank));

    ncclUniqueId nccl_id;
    ncclComm_t nccl_comm;
    cudaStream_t stream;

    if(mpi_rank=0){
        NCCLCHECK(ncclGetUniqueId(&nccl_id));
    }
    MPI_Bcast(&nccl_id, NCCL_UNIQUE_ID_BYTES, MPI_CHAR, 0, MPI_COMM_WORLD);
    NCCLCHECK(ncclCommInitRank(&nccl_comm, mpi_size, nccl_id, mpi_rank));

    CUDACHECK(cudaStreamCreate(&stream));

    int comm_rank, comm_size, comm_device;
    NCCLCHECK(ncclCommUserRank(nccl_comm, &comm_rank));
    NCCLCHECK(ncclCommCount(nccl_comm,&comm_size));
    NCCLCHECK(ncclCommCuDevice(nccl_comm, &comm_device));
    printf("Process %d: NCCL rank %d/%d on GPU device %d\n", 
    mpi_rank, comm_rank, comm_size, comm_device);

    const size_t size= 32*1024*1024;
    const size_t size_bytes = size * sizeof(float);
    float *d_sendbuff, *d_recvbuff;
    float *h_sendbuff, *h_recvbuff;

    h_recvbuff=(float*)malloc(size_bytes);
    h_sendbuff=(float*)malloc(size_bytes);
    CUDACHECK(cudaMalloc((void**)&d_sendbuff, size_bytes));
    CUDACHECK(cudaMalloc((void**)&d_recvbuff, size_bytes));

    memset(h_sendbuff,0, size_bytes);
    h_sendbuff[0]=(float)mpi_rank;

    CUDACHECK(cudaMemcpy(d_sendbuff,h_sendbuff, size_bytes, cudaMemcpyHostToDevice));

    //Perform Allreduce
    NCCLCHECK(ncclAllReduce(d_sendbuff, d_recvbuff, size, ncclFloat, ncclSum, nccl_comm, stream));

    CUDACHECK(cudaStreamSynchronize(stream));

    MPI_Barrier(MPI_COMM_WORLD);

    if (mpi_rank == 0) {
        printf("Multi-node AllReduce completed\n");
    }

    //Verify results
    CUDACHECK(cudaMemcpy(h_recvbuff, d_recvbuff, sizeof(float), cudaMemcpyDeviceToHost));
    
    // Expected result: sum of all ranks = 0 + 1 + 2 + ... + (mpi_size-1)
    float expected = (float)(mpi_size * (mpi_size - 1) / 2);
    float result = h_recvbuff[0];
    
    printf("Process %d: received %.0f, expected %.0f %s\n", 
            mpi_rank, result, expected, 
            (result == expected) ? "[CORRECT]" : "[ERROR]");
    
    // Collect verification results
    int local_success = (result == expected) ? 1 : 0;
    int global_success;
    MPI_Allreduce(&local_success, &global_success, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    
    if (mpi_rank == 0) {
        if (global_success) {
        printf("SUCCESS: All processes received correct results!\n");
        } else {
        printf("FAILURE: Some processes received incorrect results\n");
        }
    }

    //Clean
    free(h_recvbuff);
    free(h_sendbuff);
    CUDACHECK(cudaFree(d_recvbuff));
    CUDACHECK(cudaFree(d_sendbuff));

    CUDACHECK(cudaStreamDestroy(stream));
    NCCLCHECK(ncclCommDestroy(nccl_comm));

    MPI_Finalize();
    return 0;

}
