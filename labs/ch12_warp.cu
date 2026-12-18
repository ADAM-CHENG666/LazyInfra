#include <cuda_runtime.h>
#include <math_constants.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>

__global__ void rms_norm_rows(const float* x, const float* gamma,
                              float* y, float* inverse_rms, int width, float eps) {
    const size_t row = static_cast<size_t>(blockIdx.x) * width;
    const int lane = threadIdx.x;
    float square_sum = 0.0f;
    for (int col = lane; col < width; col += 32) {
        const float value = x[row + col];
        square_sum += value * value;
    }
    // 0xffffffffu 的 32 位全为 1，表示这个 warp 的 32 个线程都参与。
    // offset 是向高编号 lane 取数的距离，依次为 16、8、4、2、1。
    for (int offset = 16; offset > 0; offset /= 2) {
        square_sum += __shfl_down_sync(0xffffffffu, square_sum, offset);
    }
    // lane 0 已汇总整行平方和，再把它广播给所有 lane。
    const float total = __shfl_sync(0xffffffffu, square_sum, 0);
    const float r = rsqrtf(total / width + eps);
    if (lane == 0) inverse_rms[blockIdx.x] = r;
    for (int col = lane; col < width; col += 32) {
        y[row + col] = x[row + col] * r * gamma[col];
    }
}

__global__ void row_softmax(const float* x, float* y, int rows, int n) {
    int row = blockIdx.x;
    int lane = threadIdx.x;  // blockDim.x 固定为 32
    if (row >= rows) return;
    float values[32];
    float maximum = -CUDART_INF_F;
    for (int j = 0; j < 32; ++j) {
        int col = lane + 32 * j;
        values[j] = col < n ? x[(size_t)row * n + col] : -CUDART_INF_F;
        maximum = fmaxf(maximum, values[j]);
    }
    for (int offset = 16; offset > 0; offset /= 2)
        maximum = fmaxf(maximum,
                       __shfl_xor_sync(0xffffffff, maximum, offset));
    float sum = 0.0f;
    for (int j = 0; j < 32; ++j) {
        values[j] = expf(values[j] - maximum);
        sum += values[j];
    }
    for (int offset = 16; offset > 0; offset /= 2)
        sum += __shfl_xor_sync(0xffffffff, sum, offset);
    for (int j = 0; j < 32; ++j) {
        int col = lane + 32 * j;
        if (col < n) y[(size_t)row * n + col] = values[j] / sum;
    }
}

void check_cuda(cudaError_t result) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(result));
        std::exit(EXIT_FAILURE);
    }
}

void expect_near(float actual, double expected) {
    if (!(std::fabs(actual - expected) < 1e-5)) {
        std::fprintf(stderr, "Expected %.8g, got %.8g\n", expected, actual);
        std::exit(EXIT_FAILURE);
    }
}

void test_rmsnorm(int width, bool include_zero_row = false) {
    const float eps = include_zero_row ? 1.0f / 1024.0f : 0.0f;
    constexpr int rows = 2;
    const int count = rows * width;
    float* storage = nullptr;
    check_cuda(cudaMallocManaged(&storage, (2 * count + width + rows) * sizeof(float)));
    float* x = storage;
    float* y = x + count;
    float* gamma = y + count;
    float* inverse_rms = gamma + width;
    for (int i = 0; i < count; ++i) {
        x[i] = (include_zero_row && i < width) ? 0.0f : static_cast<float>(i + 3);
    }
    for (int col = 0; col < width; ++col) gamma[col] = 1.0f + (width == 2 ? 0.0f : 0.01f * col);
    rms_norm_rows<<<rows, 32>>>(x, gamma, y, inverse_rms, width, eps);
    check_cuda(cudaGetLastError());
    check_cuda(cudaDeviceSynchronize());
    for (int row = 0; row < rows; ++row) {
        double square_sum = 0.0;
        for (int col = 0; col < width; ++col) {
            const double value = x[row * width + col];
            square_sum += value * value;
        }
        const double r = 1.0 / std::sqrt(square_sum / width + eps);
        expect_near(inverse_rms[row], r);
        for (int col = 0; col < width; ++col) {
            const int i = row * width + col;
            expect_near(y[i], x[i] * r * gamma[col]);
        }
    }
    check_cuda(cudaFree(storage));
}

void test_softmax() {
    constexpr int rows = 2;
    constexpr int width = 35;
    constexpr int count = rows * width;
    float* x = nullptr;
    check_cuda(cudaMallocManaged(&x, 2 * count * sizeof(float)));
    float* y = x + count;
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < width; ++col) {
            x[row * width + col] = 8.0f * row + (col == width - 1 ? std::log(2.0f) : 0.0f);
            y[row * width + col] = -1.0f;
        }
    }
    row_softmax<<<rows, 32>>>(x, y, rows, width);
    check_cuda(cudaGetLastError());
    check_cuda(cudaDeviceSynchronize());
    for (int row = 0; row < rows; ++row) {
        float total = 0.0f;
        for (int col = 0; col < width; ++col) {
            const float value = y[row * width + col];
            expect_near(value, (col == width - 1 ? 2.0 : 1.0) / 36.0);
            total += value;
        }
        expect_near(total, 1.0);
    }
    check_cuda(cudaFree(x));
}

int main() {
    test_rmsnorm(2);
    test_rmsnorm(3);
    test_rmsnorm(35);
    test_rmsnorm(2, true);  // 全零行的逆尺度应为 32，输出应全为 0。
    test_softmax();
    std::puts("RMSNorm (2, 3, 35 columns and zero row) and Softmax (35 columns) passed.");
}
