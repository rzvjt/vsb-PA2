#include <stdexcept>
#include <utility>
#include <opencv2/opencv.hpp>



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


__forceinline__
uint roundToMultipleDivided(const uint value, const uint multiple) {
    return ((value + multiple - 1) / multiple);
}


__global__
void convertImage(
        uint* __restrict__ imageOut,
        u_int8_t* __restrict__ cvMatIn,
        const uint size) {
    const uint tIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (tIdx >= size) return;
    imageOut[tIdx] = cvMatIn[tIdx] >= 128 ? 1 : 0;
}


__global__
void rotate90(
        uint* __restrict__ imageOut,
        const uint* __restrict__ imageIn,
        const uint outYSize,
        const uint outXSize) {
    const uint outYIdx = blockIdx.y * blockDim.y + threadIdx.y;
    const uint outXIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (outYIdx >= outYSize || outXIdx >= outXSize) return;
    const uint outIdx = outYIdx * outXSize + outXIdx;
    const uint inYIdx = outXSize - outXIdx - 1;
    const uint inIdx = inYIdx * outYSize + outYIdx;
    imageOut[outIdx] = imageIn[inIdx];
}


// Naive matching kernel as the images are too large for
// anything more sophisticated, like im2col + GEMM or shared memory tiling
__global__
void matchPattern(
        const uint* __restrict__ src,
        const uint srcW,
        const uint srcH,
        const uint* __restrict__ pat,
        const uint patW,
        const uint patH,
        uint* __restrict__ result,
        uint* __restrict__ foundLock) {
    const uint x = blockIdx.x * blockDim.x + threadIdx.x;
    const uint y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x + patW > srcW || y + patH > srcH) return;
    bool matched = true;
    for (uint i = 0; i < patH && matched; ++i) {
        for (uint j = 0; j < patW && matched; ++j) {
            const uint srcIdx = (y + i) * srcW + (x + j);
            const uint patIdx = i * patW + j;
            if (src[srcIdx] != pat[patIdx]) {
                matched = false;
            }
        }
    }
    if (matched && atomicCAS(foundLock, 0, 1) == 0) {
        result[0] = y;
        result[1] = x;
    }
}


struct DeviceImage {
    uint* dData;
    uint dimYSize;
    uint dimXSize;
};


template<uint BLOCK_SIZE>
DeviceImage loadImage(const std::string& filename) {
    cv::Mat hostImage = cv::imread(filename, cv::IMREAD_GRAYSCALE);
    if (hostImage.empty()) {
        throw std::runtime_error("cannot load image '" + filename + "'");
    }
    if (hostImage.type() != CV_8UC1) {
        hostImage.convertTo(hostImage, CV_8UC1);
    }
    DeviceImage image;
    image.dimYSize = hostImage.cols;
    image.dimXSize = hostImage.rows;
    const uint size = image.dimXSize * image.dimYSize;
    checkCuda(cudaMalloc(&image.dData, size * sizeof(uint)));
    u_int8_t* dCvMat;
    checkCuda(cudaMalloc(&dCvMat, size * sizeof(u_int8_t)));
    checkCuda(cudaMemcpy(dCvMat, hostImage.data, size * sizeof(u_int8_t), cudaMemcpyHostToDevice));
    const uint blockCount = roundToMultipleDivided(size, BLOCK_SIZE);
    convertImage<<<blockCount, BLOCK_SIZE>>>(image.dData, dCvMat, size);
    checkCudaLastError();
    checkCuda(cudaFree(dCvMat));
    return image;
}


template <uint BLOCK_Y_SIZE, uint BLOCK_X_SIZE>
DeviceImage rotateKernelConsume(DeviceImage& kernel) {
    DeviceImage rotatedKernel;
    rotatedKernel.dimYSize = kernel.dimXSize;
    rotatedKernel.dimXSize = kernel.dimYSize;
    const uint kernelSize = kernel.dimXSize * kernel.dimYSize;
    checkCuda(cudaMalloc(&rotatedKernel.dData, kernelSize * sizeof(uint)));
    const uint blockXCount = roundToMultipleDivided(rotatedKernel.dimXSize, BLOCK_X_SIZE);
    const uint blockYCount = roundToMultipleDivided(rotatedKernel.dimYSize, BLOCK_Y_SIZE);
    rotate90<<<dim3(blockXCount, blockYCount), dim3(BLOCK_X_SIZE, BLOCK_Y_SIZE)>>>(
        rotatedKernel.dData, kernel.dData, rotatedKernel.dimYSize, rotatedKernel.dimXSize);
    checkCudaLastError();
    checkCuda(cudaFree(kernel.dData));
    return rotatedKernel;
}


template <uint BLOCK_Y_SIZE, uint BLOCK_X_SIZE>
std::pair<long, long> findPositionNaive(const DeviceImage& src, const DeviceImage& pattern) {
    if (pattern.dimXSize > src.dimXSize || pattern.dimYSize > src.dimYSize) return {-1, -1};
    uint* dResult;
    uint* dLock;
    checkCuda(cudaMalloc(&dResult, 2 * sizeof(uint)));
    checkCuda(cudaMalloc(&dLock, sizeof(uint)));
    uint hResult[] = { src.dimYSize, src.dimXSize };
    uint zero = 0;
    checkCuda(cudaMemcpy(dResult, hResult, 2 * sizeof(uint), cudaMemcpyHostToDevice));
    checkCuda(cudaMemcpy(dLock, &zero, sizeof(uint), cudaMemcpyHostToDevice));
    const uint gridX = roundToMultipleDivided(src.dimXSize - pattern.dimXSize + 1, BLOCK_X_SIZE);
    const uint gridY = roundToMultipleDivided(src.dimYSize - pattern.dimYSize + 1, BLOCK_Y_SIZE);
    matchPattern<<<dim3(gridX, gridY), dim3(BLOCK_X_SIZE, BLOCK_Y_SIZE)>>>(
        src.dData, src.dimXSize, src.dimYSize,
        pattern.dData, pattern.dimXSize, pattern.dimYSize,
        dResult, dLock
    ); checkCudaLastError();
    checkCuda(cudaMemcpy(hResult, dResult, 2 * sizeof(uint), cudaMemcpyDeviceToHost));
    checkCuda(cudaFree(dResult));
    checkCuda(cudaFree(dLock));
    if (hResult[0] == src.dimYSize && hResult[1] == src.dimXSize) return {-1, -1};
    return {hResult[0], hResult[1]};
}


template <uint BLOCK_Y_SIZE, uint BLOCK_X_SIZE>
void findPattern(const DeviceImage& source, const std::string& patternFilename) {
    constexpr uint BLOCK_SIZE = BLOCK_Y_SIZE * BLOCK_X_SIZE;
    DeviceImage pattern = loadImage<BLOCK_SIZE>(patternFilename);
    auto [y0, x0] = findPositionNaive<BLOCK_Y_SIZE, BLOCK_X_SIZE>(source, pattern);
    if (y0 != -1) {
        std::cout << patternFilename << " matched at: (" << y0 << ", " << x0 << ") rotation 0°\n";
        checkCuda(cudaFree(pattern.dData));
        return;
    }
    DeviceImage pattern90 = rotateKernelConsume<BLOCK_Y_SIZE, BLOCK_X_SIZE>(pattern);
    auto [y90, x90] = findPositionNaive<BLOCK_Y_SIZE, BLOCK_X_SIZE>(source, pattern90);
    if (y90 != -1) {
        std::cout << patternFilename << " matched at: (" << y90 << ", " << x90 << ") rotation 90°\n";
        checkCuda(cudaFree(pattern90.dData));
        return;
    }
    DeviceImage pattern180 = rotateKernelConsume<BLOCK_Y_SIZE, BLOCK_X_SIZE>(pattern90);
    auto [y180, x180] = findPositionNaive<BLOCK_Y_SIZE, BLOCK_X_SIZE>(source, pattern180);
    if (y180 != -1) {
        std::cout << patternFilename << " matched at: (" << y180 << ", " << x180 << ") rotation 180°\n";
        checkCuda(cudaFree(pattern180.dData));
        return;
    }
    DeviceImage pattern270 = rotateKernelConsume<BLOCK_Y_SIZE, BLOCK_X_SIZE>(pattern180);
    auto [y270, x270] = findPositionNaive<BLOCK_Y_SIZE, BLOCK_X_SIZE>(source, pattern270);
    if (y270 != -1) {
        std::cout << patternFilename << " matched at: (" << y270 << ", " << x270 << ") rotation 270°\n";
    } 
    else {
        std::cout << patternFilename << " did not match.\n";
    }
    checkCuda(cudaFree(pattern270.dData));
}



int main(int argc, char* argv[]) {
    if (argc > 4) {
        std::cerr << "Usage: " << argv[0] << " [src.png] [pattern0.png] [pattern1.png]\n";
        return 1;
    }
    const std::string srcPath      = argc > 1 ? argv[1] : "data/src.png";
    const std::string pattern0Path = argc > 2 ? argv[2] : "data/pattern0.png";
    const std::string pattern1Path = argc > 3 ? argv[3] : "data/pattern1.png";
    try {
        // Time measuring
        cudaEvent_t globalStart, globalStop;
        cudaStartMeasuringTime(&globalStart, &globalStop);
        cudaEvent_t start, stop;
        // Loading the source image
        cudaStartMeasuringTime(&start, &stop);
        DeviceImage src = loadImage<256>(srcPath);
        float loadTime = cudaStopMeasuringTime(start, stop);
        std::cout << "Loaded source image in " << loadTime << " ms\n";
        // Search the first pattern within source
        cudaStartMeasuringTime(&start, &stop);
        findPattern<16, 16>(src, pattern0Path);
        float t0 = cudaStopMeasuringTime(start, stop);
        std::cout << "Pattern0 search time: " << t0 << " ms\n";
        // Search the second pattern within source
        cudaStartMeasuringTime(&start, &stop);
        findPattern<16, 16>(src, pattern1Path);
        float t1 = cudaStopMeasuringTime(start, stop);
        std::cout << "Pattern1 search time: " << t1 << " ms\n";
        // Cleanup and get total time
        checkCuda(cudaFree(src.dData));
        float total = cudaStopMeasuringTime(globalStart, globalStop);
        std::cout << "Total runtime: " << total << " ms\n";
    }
    catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
