#include <algorithm>
#include <iostream>
#include <stdexcept>

constexpr uint BLOCK_SIZE_COL = 512;
constexpr uint BLOCK_SIZE_ROW = 512;
constexpr uint BLOCK_SIZE_2D = 32;



class CudaException : public std::runtime_error {
    public: CudaException(const cudaError_t error): 
        std::runtime_error(cudaGetErrorString(error)) {}
};


__forceinline__
void checkCuda(cudaError_t err) {
    if (err != cudaSuccess) {
        throw CudaException(err);
    }
}


__forceinline__
void checkCudaLastError() {
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw CudaException(err);
    }
}


__forceinline__
void cudaStartMeasuringTime(cudaEvent_t* start, cudaEvent_t* stop) {
    checkCuda(cudaEventCreate(start));
    checkCuda(cudaEventCreate(stop));
    checkCuda(cudaEventRecord(*start, 0));
}


__forceinline__
float cudaStopMeasuringTime(const cudaEvent_t start, const cudaEvent_t stop) {
    checkCuda(cudaEventRecord(stop, 0));
    checkCuda(cudaEventSynchronize(stop));
    float elapsedTime;
    checkCuda(cudaEventElapsedTime(&elapsedTime, start, stop));
    checkCuda(cudaEventDestroy(start));
    checkCuda(cudaEventDestroy(stop));
    return elapsedTime;
}


__forceinline__ __device__ __host__
float random_lcg(uint *seed) {
    *seed += 0x9e3779b9;
    uint z = *seed;
    z = (z ^ (z >> 16)) * 0x85ebca6b;
    z = (z ^ (z >> 13)) * 0xc2b2ae35;
    constexpr float MAX_UINT = 4294967295.0f;
    return (z ^ (z >> 16)) / MAX_UINT - 0.5;
}


__global__
void fillRandomData(
        float* __restrict__ data,
        const uint globalSeed,
        const uint colStride,
        const uint numVectors) {
    const uint idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint vectorIdx = idx % colStride;
    if (vectorIdx >= numVectors) return;
    uint stateDimension = idx / colStride + globalSeed;
    uint stateIndividual = idx + globalSeed;
    constexpr float SCALE_FACTOR = 200.0f;
    constexpr float SHIFT_FACTOR = 5.0f;
    const float scale = random_lcg(&stateDimension) * SCALE_FACTOR;
    const float shift = random_lcg(&stateDimension) * SHIFT_FACTOR;
    const float value = (random_lcg(&stateIndividual) + shift) * scale;
    data[idx] = value;
}


__global__
void calcVariancePart(
        float* __restrict__ varOut,
        const float* __restrict__ dataIn,
        const float* __restrict__ meansIn,
        const uint colStride,
        const uint numVectors) {
    const uint idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint vectorIdx = idx % colStride;
    const uint dimIdx = idx / colStride;
    if (vectorIdx >= numVectors) return;
    const float value = dataIn[idx];
    const float mean = meansIn[dimIdx] / numVectors;
    const float diff = value - mean;
    varOut[idx] = diff * diff;
}


__global__
void discretizeDataAndFlipOrdering(
        uint* __restrict__ outData,
        const float* __restrict__ inData,
        const float* __restrict__ means,
        const float* __restrict__ variances,
        const uint rowStride,
        const uint colStride,
        const uint numVectors,
        const uint numDimensions) {
    const uint vectorIdx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint dimIdx = blockIdx.y * blockDim.y + threadIdx.y;
    const uint outIndex = vectorIdx * rowStride + dimIdx;
    if (vectorIdx >= numVectors || dimIdx >= numDimensions) return;
    const uint inIndex = dimIdx * colStride + vectorIdx;
    const float stdDev = sqrtf(variances[dimIdx] / (numVectors - 1));
    float normalized = (inData[inIndex] - means[dimIdx] / numVectors) / stdDev;
    constexpr uint DISCRETE_RANGE = 0xFF;
    constexpr uint RANGE_WIDTH = 6;
    constexpr float SCALE_FACTOR = static_cast<float>(DISCRETE_RANGE) / RANGE_WIDTH;
    float scaled = (normalized + (RANGE_WIDTH / 2.0f)) * SCALE_FACTOR;
    const uint discrete = static_cast<uint>(min(static_cast<float>(DISCRETE_RANGE), max(0.0f, scaled)));
    outData[outIndex] = discrete;
}


__global__
void calcSquare(
        uint* __restrict__ squareOut,
        const uint* __restrict__ dataIn) {
    const uint idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint value = dataIn[idx];
    squareOut[idx] = value * value;
}


__global__
void calcDistancePart(
        uint* __restrict__ distOut,
        const uint* __restrict__ dataIn,
        const uint* __restrict__ refVector,
        const uint rowStride,
        const uint numDimensions) {
    const uint idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint dimIdx = idx % rowStride;
    if (dimIdx >= numDimensions) return;
    const uint value = dataIn[idx];
    const uint ref = refVector[dimIdx];
    int diff = static_cast<int>(value) - static_cast<int>(ref);
    distOut[idx] = static_cast<uint>(diff * diff);
}


template <typename Type, uint StepSize>
__forceinline__ __device__
void sharedReduceSum(Type* sharedSum, Type* threadVal) {
    *threadVal += sharedSum[threadIdx.x + StepSize];
    sharedSum[threadIdx.x] = *threadVal;
    __syncthreads();
}


template <typename Type>
__forceinline__ __device__ 
Type warpReduce(Type threadVal) {
    for (int offset = 16; offset > 0; offset /= 2) {
        threadVal += __shfl_down_sync(0xFFFFFFFF, threadVal, offset);
    }
    return threadVal; 
}


template <>
__forceinline__ __device__ 
uint warpReduce<uint>(uint threadVal) {
    return __reduce_add_sync(0xFFFFFFFF, threadVal);
}


template <typename Type, uint BSHalved>
__forceinline__ __device__
Type reduceSumCheckBounds(
        const Type* inVals,
        const uint blocksPerDim,
        const uint trueWidth) {
    const uint idx = blockIdx.x * 2 * blockDim.x + threadIdx.x;
    Type threadVal = 0;
    const uint strideMod = (idx + BSHalved) % (blocksPerDim * BSHalved * 2);
    if (strideMod < trueWidth) threadVal = inVals[idx] + inVals[idx + BSHalved];
    else if (strideMod - BSHalved < trueWidth) threadVal = inVals[idx];
    return threadVal;
}


template <typename Type, uint BSHalved, bool PadOutput = true>
__global__
void parallelReduceSum(
        Type* __restrict__ outVals,
        const Type* __restrict__ inVals,
        const uint blocksPerDim,
        const uint blocksStride,
        const uint trueWidth) {
    __shared__ Type shSum[BSHalved];
    if constexpr (BSHalved < 64) return;
    Type threadVal = reduceSumCheckBounds<Type, BSHalved>(inVals, blocksPerDim, trueWidth);
    shSum[threadIdx.x] = threadVal;
    __syncthreads();
    if constexpr (BSHalved >= 2048) {
        if (threadIdx.x >= 1024) return;
        sharedReduceSum<Type, 1024>(shSum, &threadVal);
    }
    if constexpr (BSHalved >= 1024) {
        if (threadIdx.x >= 512) return;
        sharedReduceSum<Type, 512>(shSum, &threadVal);
    }
    if constexpr (BSHalved >= 512) {
        if (threadIdx.x >= 256) return;
        sharedReduceSum<Type, 256>(shSum, &threadVal);
    }
    if constexpr (BSHalved >= 256) {
        if (threadIdx.x >= 128) return;
        sharedReduceSum<Type, 128>(shSum, &threadVal);
    }
    if constexpr (BSHalved >= 128) {
        if (threadIdx.x >= 64) return;
        sharedReduceSum<Type, 64>(shSum, &threadVal);
    }
    if (threadIdx.x >= 32) return;
    threadVal += shSum[threadIdx.x + 32];
    threadVal = warpReduce<Type>(threadVal);
    if (threadIdx.x == 0) {
        if constexpr (PadOutput) {
            const uint blockPrefix = blockIdx.x / blocksPerDim * blocksStride;
            outVals[blockPrefix + blockIdx.x % blocksPerDim] = threadVal;
        }
        else outVals[blockIdx.x] = threadVal;
    }
}


template <uint StepSize>
__forceinline__ __device__
void sharedReduceMax(
        uint* sharedMax,
        uint* sharedIdx,
        uint* threadMax,
        uint* threadIdxVal) {
    uint far = sharedMax[threadIdx.x + StepSize];
    uint farIdx = sharedIdx[threadIdx.x + StepSize];
    if (far > *threadMax) {
        *threadMax = far;
        *threadIdxVal = farIdx;
    }
    sharedMax[threadIdx.x] = *threadMax;
    sharedIdx[threadIdx.x] = *threadIdxVal;
    __syncthreads();
}


template <uint BSHalved>
__forceinline__ __device__
void reduceMaxIdx(
        uint* __restrict__ outIdx,
        uint* __restrict__ outVal,
        const uint* __restrict__ inVals,
        uint* sharedMax,
        uint* sharedIdx,
        uint threadMax,
        uint threadIdxVal) {
    sharedMax[threadIdx.x] = threadMax;
    sharedIdx[threadIdx.x] = threadIdxVal;
    __syncthreads();
    if constexpr (BSHalved >= 2048) {
        if (threadIdx.x >= 1024) return;
        sharedReduceMax<1024>(sharedMax, sharedIdx, &threadMax, &threadIdxVal);
    }
    if constexpr (BSHalved >= 1024) {
        if (threadIdx.x >= 512) return;
        sharedReduceMax<512>(sharedMax, sharedIdx, &threadMax, &threadIdxVal);
    }
    if constexpr (BSHalved >= 512) {
        if (threadIdx.x >= 256) return;
        sharedReduceMax<256>(sharedMax, sharedIdx, &threadMax, &threadIdxVal);
    }
    if constexpr (BSHalved >= 256) {
        if (threadIdx.x >= 128) return;
        sharedReduceMax<128>(sharedMax, sharedIdx, &threadMax, &threadIdxVal);
    }
    if constexpr (BSHalved >= 128) {
        if (threadIdx.x >= 64) return;
        sharedReduceMax<64>(sharedMax, sharedIdx, &threadMax, &threadIdxVal);
    }
    if (threadIdx.x >= 32) return;
    const uint far = sharedMax[threadIdx.x + 32];
    const uint farIdx = sharedIdx[threadIdx.x + 32];
    if (far > threadMax) {
        threadMax = far;
        threadIdxVal = farIdx;
    }
    const uint maximum = __reduce_max_sync(0xFFFFFFFF, threadMax);
    if (threadMax == maximum) outIdx[blockIdx.x] = threadIdxVal;
    if (threadIdx.x == 0) outVal[blockIdx.x] = maximum;
}


template <uint BSHalved>
__forceinline__ __device__
void reduceMaxCheckBounds(
        uint* idxVal, 
        uint* maxVal,
        const uint* inVals,
        const uint trueWidth) {
    const uint idx = blockIdx.x * 2 * blockDim.x + threadIdx.x;
    *idxVal = 0; *maxVal = 0;
    if (idx + BSHalved < trueWidth) {
        *idxVal = idx;
        *maxVal = inVals[idx];
        const uint farVal = inVals[idx + BSHalved];
        if (farVal > *maxVal) {
            *maxVal = farVal;
            *idxVal = BSHalved + idx;
        }
    }
    else if (idx < trueWidth) {
        *idxVal = idx;
        *maxVal = inVals[idx];
    }
}


template <uint BSHalved>
__global__
void parallelReduceMaxIdx(
        uint* __restrict__ outIdx,
        uint* __restrict__ outVal,
        const uint* __restrict__ inVals,
        const uint trueWidth) {
    __shared__ uint sMax[BSHalved];
    __shared__ uint sIdx[BSHalved];
    if constexpr (BSHalved < 64) return;
    uint idxVal, maxVal;
    reduceMaxCheckBounds<BSHalved>(&idxVal, &maxVal, inVals, trueWidth);
    reduceMaxIdx<BSHalved>(outIdx, outVal, inVals, sMax, sIdx, maxVal, idxVal);
}


template <uint BSHalved>
__global__
void parallelReduceMaxIdx(
        uint* __restrict__ outIdx,
        uint* __restrict__ outVal,
        const uint* __restrict__ inVals,
        const uint* __restrict__ inIdx,
        const uint trueWidth) {
    __shared__ uint sMax[BSHalved];
    __shared__ uint sIdx[BSHalved];   
    if constexpr (BSHalved < 64) return; 
    uint idxVal, maxVal;
    reduceMaxCheckBounds<BSHalved>(&idxVal, &maxVal, inVals, trueWidth);
    reduceMaxIdx<BSHalved>(outIdx, outVal, inVals, sMax, sIdx, maxVal, inIdx[idxVal]);
}


__forceinline__
uint roundToMultiple(const uint value, const uint multiple) {
    return ((value + multiple - 1) / multiple) * multiple;
}


float* generateVectors(const uint numVectors, const uint numDimensions, uint& colStride) {
    const uint numBlocksCol = (numVectors + BLOCK_SIZE_COL - 1) / BLOCK_SIZE_COL;
    colStride = numBlocksCol * BLOCK_SIZE_COL;
    float* dVectors;
    checkCuda(cudaMalloc(&dVectors, colStride * numDimensions * sizeof(float)));
    fillRandomData<<<numBlocksCol * numDimensions, BLOCK_SIZE_COL>>>(
        dVectors, 42, colStride, numVectors
    ); checkCudaLastError();
    return dVectors;
}


template <typename Type, uint BlockSize>
Type* reduceSum(Type* dData, const uint width, const uint height, const uint stride) {
    Type *dDataTemp;
    const uint tempSize = roundToMultiple(stride / BlockSize, BlockSize);
    checkCuda(cudaMalloc(&dDataTemp, tempSize * height * sizeof(Type))); 
    uint trueWidth = width;
    uint blocksPerDim = (width + BlockSize - 1) / BlockSize;
    while (blocksPerDim > 1) {
        const uint blocksStride = roundToMultiple(blocksPerDim, BlockSize);
        parallelReduceSum<Type, BlockSize / 2><<<height * blocksPerDim, BlockSize / 2>>>(
            dDataTemp, dData, blocksPerDim, blocksStride, trueWidth
        ); checkCudaLastError();
        trueWidth = blocksPerDim;
        blocksPerDim = roundToMultiple(trueWidth, BlockSize) / BlockSize;
        std::swap(dData, dDataTemp);
    }
    const uint blocksStride = roundToMultiple(blocksPerDim, BlockSize);
    parallelReduceSum<Type, BlockSize / 2, false><<<height, BlockSize / 2>>>(
        dDataTemp, dData, blocksPerDim, blocksStride, trueWidth
    ); checkCudaLastError();
    checkCuda(cudaFree(dData));
    return dDataTemp;
}


float* computeMeans(
        const float* dVectors, 
        const uint colStride,
        const uint numVectors, 
        const uint numDimensions) {
    float *dMeans;
    const uint meansSize = colStride * numDimensions;
    checkCuda(cudaMalloc(&dMeans, meansSize * sizeof(float)));
    checkCuda(cudaMemcpy(dMeans, dVectors, meansSize * sizeof(float), cudaMemcpyDeviceToDevice));
    return reduceSum<float, BLOCK_SIZE_COL>(dMeans, numVectors, numDimensions, colStride);
}


float* computeVariances(
        const float* dVectors, 
        const float* dMeans, 
        const uint colStride,
        const uint numVectors, 
        const uint numDimensions) {
    float *dVariances;
    checkCuda(cudaMalloc(&dVariances, colStride * numDimensions * sizeof(float)));
    const uint numBlocksCol = (numVectors + BLOCK_SIZE_COL - 1) / BLOCK_SIZE_COL;
    calcVariancePart<<<numBlocksCol * numDimensions, BLOCK_SIZE_COL>>>(
        dVariances, dVectors, dMeans, colStride, numVectors
    ); checkCudaLastError();
    return reduceSum<float, BLOCK_SIZE_COL>(dVariances, numVectors, numDimensions, colStride);
}


uint* discretizeVectors(
        float* dVectors, 
        float* dMeans, 
        float* dVariances,
        const uint numVectors, 
        const uint numDimensions,
        const uint colStride, 
        uint& rowStride) {
    const uint numBlocksRow = (numDimensions + BLOCK_SIZE_ROW - 1) / BLOCK_SIZE_ROW;
    rowStride = numBlocksRow * BLOCK_SIZE_ROW;
    uint* dDiscreteVectors;
    checkCuda(cudaMalloc(&dDiscreteVectors, rowStride * numVectors * sizeof(uint)));
    const uint numBlocksCol2D = (numVectors + BLOCK_SIZE_2D - 1) / BLOCK_SIZE_2D;
    const uint numBlocksRow2D = (numDimensions + BLOCK_SIZE_2D - 1) / BLOCK_SIZE_2D;
    const dim3 grid(numBlocksCol2D, numBlocksRow2D);
    const dim3 block(BLOCK_SIZE_2D, BLOCK_SIZE_2D);
    discretizeDataAndFlipOrdering<<<grid, block>>>(
        dDiscreteVectors, dVectors, dMeans, dVariances, 
        rowStride, colStride, numVectors, numDimensions
    ); checkCudaLastError();
    checkCuda(cudaFree(dVectors));
    checkCuda(cudaFree(dMeans));
    checkCuda(cudaFree(dVariances));
    return dDiscreteVectors;
}


uint* computeSquaredDistances(
        const uint* dData, 
        const uint rowStride, 
        const uint numVectors, 
        const uint numDimensions) {
    uint* dDistances;
    checkCuda(cudaMalloc(&dDistances, rowStride * numVectors * sizeof(uint)));
    const uint numBlocksRow = (numDimensions + BLOCK_SIZE_ROW - 1) / BLOCK_SIZE_ROW;
    calcSquare<<<numBlocksRow * numVectors, BLOCK_SIZE_ROW>>>(dDistances, dData);
    checkCudaLastError();
    return reduceSum<uint, BLOCK_SIZE_ROW>(dDistances, numDimensions, numVectors, rowStride);
}


__forceinline__
void chooseMaxReduction(
        uint* dIdxTemp,
        uint* dDistancesTemp,
        const uint* dDistances,
        const uint* dIdx,
        const uint blocks, 
        const uint numBlocks,
        const uint trueWidth) {
    if (blocks == numBlocks) parallelReduceMaxIdx<BLOCK_SIZE_COL / 2> 
        <<<blocks, BLOCK_SIZE_COL / 2>>>(dIdxTemp, dDistancesTemp, dDistances, trueWidth);
    else parallelReduceMaxIdx<BLOCK_SIZE_COL / 2>
        <<<blocks, BLOCK_SIZE_COL / 2>>>(dIdxTemp, dDistancesTemp, dDistances, dIdx, trueWidth);
    checkCudaLastError();
}


std::pair<uint, double> findFurthestVector(uint* dDistances, const uint colStride, const uint numVectors) {
    uint *dIdx, *dIdxTemp, *dDistancesTemp;
    const uint idxSize = roundToMultiple(colStride / BLOCK_SIZE_COL, BLOCK_SIZE_COL);
    const uint idxSwapSize = roundToMultiple(idxSize / BLOCK_SIZE_COL, BLOCK_SIZE_COL);
    checkCuda(cudaMalloc(&dIdx, idxSwapSize * sizeof(uint)));
    checkCuda(cudaMalloc(&dIdxTemp, idxSize * sizeof(uint)));
    checkCuda(cudaMalloc(&dDistancesTemp, idxSize * sizeof(uint)));
    const uint numBlocks = (colStride + BLOCK_SIZE_COL - 1) / BLOCK_SIZE_COL;
    uint trueWidth = numVectors;
    uint blocks = numBlocks;
    while (blocks > 1) {
        chooseMaxReduction(dIdxTemp, dDistancesTemp, dDistances, dIdx, blocks, numBlocks, trueWidth);
        trueWidth = blocks;
        blocks = roundToMultiple(trueWidth, BLOCK_SIZE_COL) / BLOCK_SIZE_COL;
        std::swap(dDistances, dDistancesTemp);
        std::swap(dIdx, dIdxTemp);
    }
    chooseMaxReduction(dIdxTemp, dDistancesTemp, dDistances, dIdx, blocks, numBlocks, trueWidth);
    checkCuda(cudaFree(dIdx));
    checkCuda(cudaFree(dDistances));
    uint hIndex, hSquaredDistance;
    checkCuda(cudaMemcpy(&hIndex, dIdxTemp, sizeof(uint), cudaMemcpyDeviceToHost));
    checkCuda(cudaMemcpy(&hSquaredDistance, dDistancesTemp, sizeof(uint), cudaMemcpyDeviceToHost));
    checkCuda(cudaFree(dIdxTemp));
    checkCuda(cudaFree(dDistancesTemp));
    return {hIndex, std::sqrt(hSquaredDistance)};
}


uint* copyFurthestVector(
        const uint* dDiscreteVectors, 
        const uint furthestIdx,
        const uint rowStride, 
        const uint numDimensions) {
    uint* dFurthest;
    checkCuda(cudaMalloc(&dFurthest, numDimensions * sizeof(uint)));
    const uint* srcPtr = dDiscreteVectors + furthestIdx * rowStride;
    checkCuda(cudaMemcpy(dFurthest, srcPtr, numDimensions * sizeof(uint), cudaMemcpyDeviceToDevice));
    return dFurthest;
}


uint* computeDistances(
        uint* dDiscreteVectors, 
        uint* dRefVector,
        const uint numVectors,
        const uint numDimensions,
        const uint rowStride) {
    uint* dDistances;
    checkCuda(cudaMalloc(&dDistances, rowStride * numVectors * sizeof(uint)));
    const uint numBlocksRow = (numDimensions + BLOCK_SIZE_ROW - 1) / BLOCK_SIZE_ROW;
    calcDistancePart<<<numBlocksRow * numVectors, BLOCK_SIZE_ROW>>>(
        dDistances, dDiscreteVectors, dRefVector, rowStride, numDimensions
    ); checkCudaLastError();
    checkCuda(cudaFree(dRefVector));
    checkCuda(cudaFree(dDiscreteVectors));
    return reduceSum<uint, BLOCK_SIZE_ROW>(dDistances, numDimensions, numVectors, rowStride);
}



int main() {
    try {
        // Problem dimensions
        constexpr uint NUM_VECTORS = 50000;
        constexpr uint NUM_DIMENSIONS = 5000;
        // Measuring runtime
        cudaEvent_t globalStart, globalStop;
        cudaStartMeasuringTime(&globalStart, &globalStop);
        cudaEvent_t start, stop;
        // Generate floating point vectors
        cudaStartMeasuringTime(&start, &stop);
        uint colStride = 0;
        float* dVectors = generateVectors(NUM_VECTORS, NUM_DIMENSIONS, colStride);
        const float vectorGenerateTime = cudaStopMeasuringTime(start, stop);
        std::cout << "Time to generate vectors: " << vectorGenerateTime << " ms\n";
        // Compute dimension means
        cudaStartMeasuringTime(&start, &stop);
        float* dMeans = computeMeans(dVectors, colStride, NUM_VECTORS, NUM_DIMENSIONS);
        const float computeMeansTime = cudaStopMeasuringTime(start, stop);
        std::cout << "Time to compute means: " << computeMeansTime << " ms\n";
        // Compute dimension variances
        cudaStartMeasuringTime(&start, &stop);
        float* dVariances = computeVariances(dVectors, dMeans, colStride, NUM_VECTORS, NUM_DIMENSIONS);
        const float computeVariancesTime = cudaStopMeasuringTime(start, stop);
        std::cout << "Time to compute variances: " << computeVariancesTime << " ms\n";
        // Discretize vectors and flip ordering
        cudaStartMeasuringTime(&start, &stop);
        uint rowStride = 0;
        uint* dDiscreteVectors = discretizeVectors(dVectors, dMeans, dVariances, NUM_VECTORS, NUM_DIMENSIONS, colStride, rowStride);
        const float discretizeTime = cudaStopMeasuringTime(start, stop);
        std::cout << "Time to discretize vectors: " << discretizeTime << " ms\n";
        // Compute squared distances to origin
        cudaStartMeasuringTime(&start, &stop);
        uint* dDistances = computeSquaredDistances(dDiscreteVectors, rowStride, NUM_VECTORS, NUM_DIMENSIONS);
        const float computeSquaredDistancesTime = cudaStopMeasuringTime(start, stop);
        std::cout << "Time to compute squared distances to origin: " << computeSquaredDistancesTime << " ms\n";
        // Find furthest vector from origin
        cudaStartMeasuringTime(&start, &stop);
        auto [furthestVectorIdx, furthestVectorDist] = findFurthestVector(dDistances, colStride, NUM_VECTORS);
        const float findFurthestVectorTime = cudaStopMeasuringTime(start, stop);
        std::cout << "Time to find furthest vector: " << findFurthestVectorTime << " ms\n";
        std::cout << "Furthest vector index: " << furthestVectorIdx << "\n";
        std::cout << "Furthest vector distance: " << furthestVectorDist << "\n";
        // Compute distances to furthest vector
        cudaStartMeasuringTime(&start, &stop);
        uint* dFurthestVector = copyFurthestVector(dDiscreteVectors, furthestVectorIdx, rowStride, NUM_DIMENSIONS);
        uint* dFurthestDistances = computeDistances(dDiscreteVectors, dFurthestVector, NUM_VECTORS, NUM_DIMENSIONS, rowStride);        
        const float computeDistancesTime = cudaStopMeasuringTime(start, stop);
        std::cout << "Time to compute distances to furthest vector: " << computeDistancesTime << " ms\n";
        // Find the vector furthest from the furthest vector
        cudaStartMeasuringTime(&start, &stop);
        auto [furthestFurthestVectorIdx, furthestFurthestVectorDist] = findFurthestVector(dFurthestDistances, colStride, NUM_VECTORS);
        const float findFurthestToFurthestVectorTime = cudaStopMeasuringTime(start, stop);
        std::cout << "Time to find furthest to furthest vector: " << findFurthestToFurthestVectorTime << " ms\n";
        std::cout << "Furthest to furthest vector index: " << furthestFurthestVectorIdx << "\n";
        std::cout << "Furthest to furthest vector distance: " << furthestFurthestVectorDist << "\n";
        // Total program runtime
        const float totalTime = cudaStopMeasuringTime(globalStart, globalStop);
        std::cout << "Total program runtime: " << totalTime << " ms\n";
    } 
    catch (const CudaException& er) {
        std::cerr << "CUDA error: " << er.what() << "\n";
        return -1;
    }
    return 0;
}
