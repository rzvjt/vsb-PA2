#include <GL/glew.h>
#include <GL/freeglut.h>
#include <GL/glu.h>
#include <cuda_gl_interop.h>
#include <FreeImage.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define TPB_1D 16

#define WHITE_COLOR make_uchar4(255, 255, 255, 255)
#define GREEN_COLOR make_uchar4(0, 255, 0, 255)
#define RED_COLOR make_uchar4(255, 0, 0, 255)

int* d_changeCounter = nullptr;
int h_changeCounter = 0;
const char* outputFileName = "map_out.png";

cudaDeviceProp deviceProp;
using DT = uchar4;

struct GLData {
    uint imageWidth = 0;
    uint imageHeight = 0;
    uint imageBPP = 0;
    uint imagePitch = 0;
    uint pboID = 0;
    uint textureID = 0;
    uint viewportWidth = 1024;
    uint viewportHeight = 1024;
};
GLData gl;

struct CudaData {
    cudaTextureDesc texDesc;
    cudaArray_t texArrayData = nullptr;
    cudaResourceDesc resDesc;
    cudaChannelFormatDesc texChannelDesc;
    cudaTextureObject_t texObj = 0;
    cudaGraphicsResource_t texResource = nullptr;
    cudaGraphicsResource_t pboResource = nullptr;
    CudaData() {
        memset(&texDesc, 0, sizeof(cudaTextureDesc));
        memset(&resDesc, 0, sizeof(cudaResourceDesc));
        memset(&texChannelDesc, 0, sizeof(cudaChannelFormatDesc));
    }
};
CudaData cd;



#define checkCudaErrors(err) __checkCudaErrors(err, __FILE__, __LINE__)
inline void __checkCudaErrors(cudaError err, const char *file, const int line) {
    if (cudaSuccess != err) {
        fprintf(stderr, "%s(%i) : CUDA Runtime API error %d: %s.\n",
                file, line, (int)err, cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }
}


void saveImage(const char* filename, int width, int height) {
    if (width <= 0 || height <= 0 || gl.textureID == 0) {
       fprintf(stderr, "saveImage error: Invalid parameters or texture ID.\n");
       return;
    }
    glFinish();
    size_t bufferSize = (size_t)width * height * 4;
    std::vector<unsigned char> h_imageData(bufferSize);
    if (h_imageData.empty()) {
        fprintf(stderr, "saveImage error: Failed to allocate host memory buffer.\n");
        return;
    }
    glBindTexture(GL_TEXTURE_2D, gl.textureID);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_BGRA, GL_UNSIGNED_BYTE, h_imageData.data());
    GLenum glErr = glGetError();
    glBindTexture(GL_TEXTURE_2D, 0);
    if (glErr != GL_NO_ERROR) {
        fprintf(stderr, "OpenGL Error during glGetTexImage: %s\n", gluErrorString(glErr));
        return;
    }
    const uint pitch = width * 4;
    const uint bpp = 32;
    const uint redMask = 0x00FF0000;
    const uint greenMask = 0x0000FF00;
    const uint blueMask = 0x000000FF;
    FIBITMAP* bitmap = FreeImage_ConvertFromRawBits(
        h_imageData.data(), width, height, pitch, bpp,
        redMask, greenMask, blueMask, TRUE
    );
    if (!bitmap) {
        fprintf(stderr, "Error: FreeImage_ConvertFromRawBits failed.\n");
        return;
    }
    FreeImage_FlipVertical(bitmap);
    FREE_IMAGE_FORMAT format = FreeImage_GetFIFFromFilename(filename);
    if (format == FIF_UNKNOWN) format = FIF_PNG;
    if (FreeImage_Save(format, bitmap, filename, 0)) printf("Successfully saved image to %s\n", filename);
    else fprintf(stderr, "Error saving image %s using FreeImage.\n", filename);
    FreeImage_Unload(bitmap);
}


void initializeCUDA(cudaDeviceProp& prop) {
    int deviceCount = 0;
    checkCudaErrors(cudaGetDeviceCount(&deviceCount));
    if (deviceCount == 0) {
        fprintf(stderr, "CUDA error: No CUDA devices found.\n");
        exit(EXIT_FAILURE);
    }
    int dev = 0;
    checkCudaErrors(cudaSetDevice(dev));
    checkCudaErrors(cudaGetDeviceProperties(&prop, dev));
}


__global__ void applyFilter(
        const cudaTextureObject_t srcTex,
        const uint pboWidth,
        const uint pboHeight,
        uchar4* pbo,
        int* d_changeCounter) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < pboWidth && y < pboHeight) {
        DT currentPixel = tex2D<DT>(srcTex, (float)x, (float)y);
        int index = (y * pboWidth + x);
        bool isWhite = (currentPixel.x == WHITE_COLOR.x 
            && currentPixel.y == WHITE_COLOR.y 
            && currentPixel.z == WHITE_COLOR.z 
            && currentPixel.w == WHITE_COLOR.w
        );
        if (isWhite) {
            pbo[index] = currentPixel;
            return;
        }
        bool isGreen = (currentPixel.x == GREEN_COLOR.x 
            && currentPixel.y == GREEN_COLOR.y 
            && currentPixel.z == GREEN_COLOR.z 
            && currentPixel.w == GREEN_COLOR.w
        );
        bool redNeighborFound = false;
        int dx[] = { 0,  0, -1,  1};
        int dy[] = {-1,  1,  0,  0};
        for (int k = 0; k < 4; ++k) {
            int nx = x + dx[k];
            int ny = y + dy[k];
            if (nx >= 0 && nx < pboWidth && ny >= 0 && ny < pboHeight) {
                DT neighborPixel = tex2D<DT>(srcTex, (float)nx, (float)ny);
                if (neighborPixel.x == RED_COLOR.x &&
                    neighborPixel.y == RED_COLOR.y &&
                    neighborPixel.z == RED_COLOR.z &&
                    neighborPixel.w == RED_COLOR.w) {
                    redNeighborFound = true;
                    break;
                }
            }
        }
        DT pixelToWrite;
        if (redNeighborFound) {
            pixelToWrite = RED_COLOR;
            if (isGreen) atomicAdd(d_changeCounter, 1); // idk
        } 
        else pixelToWrite = currentPixel;
        pbo[index] = pixelToWrite;
    }
}


void cudaWorker() {
    if (!cd.pboResource || !cd.texObj || gl.imageWidth == 0 || gl.imageHeight == 0 || !d_changeCounter) {
        fprintf(stderr, "cudaWorker prerequisites not met. Skipping.\n");
        return;
    }
    size_t pboSize = 0;
    DT* d_pboData = nullptr;
    checkCudaErrors(cudaMemset(d_changeCounter, 0, sizeof(int)));
    checkCudaErrors(cudaGraphicsMapResources(1, &cd.pboResource, 0));
    checkCudaErrors(cudaGraphicsResourceGetMappedPointer((void**)&d_pboData, &pboSize, cd.pboResource));
    if (!d_pboData) {
        fprintf(stderr, "Error: Failed to map PBO resource.\n");
        checkCudaErrors(cudaGraphicsUnmapResources(1, &cd.pboResource, 0));
        return;
    }
    dim3 blockDim(TPB_1D, TPB_1D);
    dim3 gridDim((gl.imageWidth + blockDim.x - 1) / blockDim.x, (gl.imageHeight + blockDim.y - 1) / blockDim.y);
    applyFilter<<<gridDim, blockDim>>>(cd.texObj, gl.imageWidth, gl.imageHeight, d_pboData, d_changeCounter);
    checkCudaErrors(cudaGetLastError());
    checkCudaErrors(cudaDeviceSynchronize());
    checkCudaErrors(cudaMemcpy(&h_changeCounter, d_changeCounter, sizeof(int), cudaMemcpyDeviceToHost));
    checkCudaErrors(cudaGraphicsUnmapResources(1, &cd.pboResource, 0));
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, gl.pboID);
    glBindTexture(GL_TEXTURE_2D, gl.textureID);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, gl.imageWidth, gl.imageHeight, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    GLenum glErr = glGetError();
    if (glErr != GL_NO_ERROR) fprintf(stderr, "OpenGL Error after PBO->Texture update: %s\n", gluErrorString(glErr));
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
    glBindTexture(GL_TEXTURE_2D, 0);
    if (h_changeCounter > 0) {
        saveImage(outputFileName, gl.imageWidth, gl.imageHeight);
        exit(EXIT_SUCCESS);
    }
}


void initCUDAObjects() {
    if (gl.textureID == 0 || gl.pboID == 0) {
        fprintf(stderr, "Error: Cannot initialize CUDA objects, GL objects invalid.\n");
        return;
    }
    checkCudaErrors(cudaGraphicsGLRegisterImage(&cd.texResource, gl.textureID, GL_TEXTURE_2D, cudaGraphicsRegisterFlagsReadOnly));
    checkCudaErrors(cudaGraphicsMapResources(1, &cd.texResource, 0));
    checkCudaErrors(cudaGraphicsSubResourceGetMappedArray(&cd.texArrayData, cd.texResource, 0, 0));
    memset(&cd.resDesc, 0, sizeof(cd.resDesc));
    cd.resDesc.resType = cudaResourceTypeArray;
    cd.resDesc.res.array.array = cd.texArrayData;
    memset(&cd.texDesc, 0, sizeof(cd.texDesc));
    cd.texDesc.readMode = cudaReadModeElementType;
    cd.texDesc.normalizedCoords = 0;
    cd.texDesc.filterMode = cudaFilterModePoint;
    cd.texDesc.addressMode[0] = cudaAddressModeClamp;
    cd.texDesc.addressMode[1] = cudaAddressModeClamp;
    checkCudaErrors(cudaGetChannelDesc(&cd.texChannelDesc, cd.texArrayData));
    checkCudaErrors(cudaCreateTextureObject(&cd.texObj, &cd.resDesc, &cd.texDesc, NULL));
    checkCudaErrors(cudaGraphicsUnmapResources(1, &cd.texResource, 0));
    checkCudaErrors(cudaGraphicsGLRegisterBuffer(&cd.pboResource, gl.pboID, cudaGraphicsRegisterFlagsWriteDiscard));
}


void releaseCUDA() {
    if (d_changeCounter) {
        cudaFree(d_changeCounter);
        d_changeCounter = nullptr;
    }
    if (cd.pboResource) {
        cudaGraphicsUnregisterResource(cd.pboResource);
        cd.pboResource = nullptr;
    }
    if (cd.texObj) {
        cudaDestroyTextureObject(cd.texObj);
        cd.texObj = 0;
    }
    if (cd.texResource) {
        cudaGraphicsUnregisterResource(cd.texResource);
        cd.texResource = nullptr;
    }
}


void prepareGLObjects(const char* imageFileName) {
    FREE_IMAGE_FORMAT fif = FreeImage_GetFileType(imageFileName, 0);
    if (fif == FIF_UNKNOWN) fif = FreeImage_GetFIFFromFilename(imageFileName);
    if ((fif == FIF_UNKNOWN) || !FreeImage_FIFSupportsReading(fif)) {
        fprintf(stderr, "Error: Unknown/unsupported file type for '%s'.\n", imageFileName);
        exit(EXIT_FAILURE);
    }
    FIBITMAP* dib = FreeImage_Load(fif, imageFileName, 0);
    if (!dib) {
        fprintf(stderr, "Error loading image '%s'.\n", imageFileName);
        exit(EXIT_FAILURE);
    }
    uint originalWidth = FreeImage_GetWidth(dib);
    uint originalHeight = FreeImage_GetHeight(dib);
    FIBITMAP* dibFinal = FreeImage_ConvertTo32Bits(dib);
    FreeImage_Unload(dib);
    if (!dibFinal) {
        fprintf(stderr, "Error converting image to 32 bits.\n");
        exit(EXIT_FAILURE);
    }
    gl.imageWidth = FreeImage_GetWidth(dibFinal);
    gl.imageHeight = FreeImage_GetHeight(dibFinal);
    gl.imageBPP = FreeImage_GetBPP(dibFinal);
    gl.imagePitch = FreeImage_GetPitch(dibFinal);
    unsigned char* imageData = FreeImage_GetBits(dibFinal);
    if (gl.imageWidth == 0 || gl.imageHeight == 0 || imageData == nullptr) {
        fprintf(stderr, "Error: Invalid final image data.\n");
        FreeImage_Unload(dibFinal);
        exit(EXIT_FAILURE);
    }
    glEnable(GL_TEXTURE_2D);
    glGenTextures(1, &gl.textureID);
    glBindTexture(GL_TEXTURE_2D, gl.textureID);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, gl.imageWidth, gl.imageHeight, 0, GL_BGRA, GL_UNSIGNED_BYTE, imageData);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glBindTexture(GL_TEXTURE_2D, 0);
    FreeImage_Unload(dibFinal);
    glGenBuffers(1, &gl.pboID);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, gl.pboID);
    glBufferData(GL_PIXEL_UNPACK_BUFFER, gl.imageWidth * gl.imageHeight * 4, NULL, GL_DYNAMIC_COPY);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
    GLenum glErr = glGetError();
    if (glErr != GL_NO_ERROR) fprintf(stderr, "OpenGL Error after prepareGLObjects: %s\n", gluErrorString(glErr));
}


void displayCallback() {
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    if (gl.textureID == 0 || gl.imageWidth <= 1 || gl.imageHeight <= 1) return;
    float viewportAspect = (float)gl.viewportWidth / (float)gl.viewportHeight;
    float textureAspect = (float)gl.imageWidth / (float)gl.imageHeight;
    float quadWidth, quadHeight, xOffset = 0.0f, yOffset = 0.0f;
    if (viewportAspect >= textureAspect) {
        quadHeight = (float)gl.viewportHeight;
        quadWidth = quadHeight * textureAspect;
        xOffset = ((float)gl.viewportWidth - quadWidth) / 2.0f;
    } 
    else {
        quadWidth = (float)gl.viewportWidth;
        quadHeight = quadWidth / textureAspect;
        yOffset = ((float)gl.viewportHeight - quadHeight) / 2.0f;
    }
    glEnable(GL_TEXTURE_2D);
    glBindTexture(GL_TEXTURE_2D, gl.textureID);
    glBegin(GL_QUADS);
    glTexCoord2d(0, 0); 
    glVertex2d(xOffset, yOffset);
    glTexCoord2d(1, 0); 
    glVertex2d(xOffset + quadWidth, yOffset);
    glTexCoord2d(1, 1); 
    glVertex2d(xOffset + quadWidth, yOffset + quadHeight);
    glTexCoord2d(0, 1); 
    glVertex2d(xOffset, yOffset + quadHeight);
    glEnd();
    glDisable(GL_TEXTURE_2D);
    glBindTexture(GL_TEXTURE_2D, 0);
    glutSwapBuffers();
}


void resizeCallback(GLsizei w, GLsizei h) {
    gl.viewportWidth = w > 0 ? w : 1;
    gl.viewportHeight = h > 0 ? h : 1;
    glViewport(0, 0, gl.viewportWidth, gl.viewportHeight);
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    gluOrtho2D(0, gl.viewportWidth, 0, gl.viewportHeight);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    glutPostRedisplay();
}


void idleCallback() {
    cudaWorker();
    glutPostRedisplay();
}


void initGL(int argc, char** argv) {
    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_RGBA | GLUT_DEPTH | GLUT_DOUBLE);
    glutInitWindowSize(gl.viewportWidth, gl.viewportHeight);
    glutInitWindowPosition(100, 100);
    glutCreateWindow("CUDA-GL Interop Immediate Save/Exit");
    glutDisplayFunc(displayCallback);
    glutReshapeFunc(resizeCallback);
    glutIdleFunc(idleCallback);
    GLenum err = glewInit();
    if (GLEW_OK != err) {
        fprintf(stderr, "Error initializing GLEW: %s\n", glewGetErrorString(err));
        exit(EXIT_FAILURE);
    }
    GLint maxTextureSize;
    glGetIntegerv(GL_MAX_TEXTURE_SIZE, &maxTextureSize);
    glClearColor(0.2f, 0.2f, 0.2f, 1.0f);
    glViewport(0, 0, gl.viewportWidth, gl.viewportHeight);
}


void releaseOpenGL() {
    if (gl.textureID > 0) {
        glDeleteTextures(1, &gl.textureID);
        gl.textureID = 0;
    }
    if (gl.pboID > 0) {
        glDeleteBuffers(1, &gl.pboID);
        gl.pboID = 0;
    }
}


void releaseResources() {
    releaseCUDA();
    releaseOpenGL();
    FreeImage_DeInitialise();
}



int main(int argc, char* argv[]) {
    atexit(releaseResources);
    if (argc > 3) {
        fprintf(stderr, "Usage: %s [input.png] [output.png]\n", argv[0]);
        return EXIT_FAILURE;
    }
    const char* imageFileName = argc > 1 ? argv[1] : "data/map.png";
    if (argc > 2) outputFileName = argv[2];
    initializeCUDA(deviceProp);
    checkCudaErrors(cudaMalloc(&d_changeCounter, sizeof(int)));
    checkCudaErrors(cudaMemset(d_changeCounter, 0, sizeof(int)));
    FreeImage_Initialise();
    initGL(argc, argv);
    prepareGLObjects(imageFileName);
    initCUDAObjects();
    glutMainLoop();
    return 0;
}
