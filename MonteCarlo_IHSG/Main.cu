#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <thrust/device_ptr.h>
#include <thrust/functional.h>
#include <thrust/reduce.h>
#include <thrust/sort.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <vector>

typedef float real;

static const long long CPU_MAX_TIMING = 10000000;  // N maks CPU pada bagian A
static const long long CPU_MAX_ACC = 100000;       // N maks CPU pada bagian B

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err__ = (call);                                           \
        if (err__ != cudaSuccess) {                                           \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,     \
                    cudaGetErrorString(err__));                               \
            exit(EXIT_FAILURE);                                               \
        }                                                                     \
    } while (0)

typedef std::chrono::high_resolution_clock Clock;
static double msSince(Clock::time_point a) {
    return std::chrono::duration<double, std::milli>(Clock::now() - a).count();
}

// Data: baca JKSE.csv 
struct Data {
    std::vector<std::string> date;
    std::vector<double> close;
};

static std::vector<std::string> splitCSV(const std::string& line) {
    std::vector<std::string> out;
    std::string cur;
    for (char c : line) {
        if (c == ',') { out.push_back(cur); cur.clear(); }
        else cur.push_back(c);
    }
    out.push_back(cur);
    return out;
}

static bool loadCSV(const char* path, Data& d) {
    std::ifstream f(path);
    if (!f) return false;
    std::string line;
    int closeCol = -1;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::vector<std::string> cols = splitCSV(line);
        if (closeCol < 0) {  // cari baris header yang memuat kolom "Close"
            for (size_t i = 0; i < cols.size(); ++i)
                if (cols[i] == "Close") closeCol = (int)i;
            continue;
        }
        if ((int)cols.size() <= closeCol) continue;
        const char* s = cols[closeCol].c_str();
        char* end = nullptr;
        double v = strtod(s, &end);
        if (end == s || v <= 0) continue;  // baris non-numerik dilewati
        d.date.push_back(cols[0]);
        d.close.push_back(v);
    }
    return d.close.size() > 2;
}

// Estimasi mu dan sigma tahunan dari W log-return yang berakhir di indeks t
static void estimateParams(const Data& d, int t, int W, double& mu, double& sigma) {
    double sum = 0, sum2 = 0;
    for (int k = t - W + 1; k <= t; ++k) {
        double r = std::log(d.close[k] / d.close[k - 1]);
        sum += r;
        sum2 += r * r;
    }
    double m = sum / W;
    double var = (sum2 - W * m * m) / (W - 1);
    sigma = std::sqrt(std::max(var, 0.0)) * std::sqrt(252.0);
    mu = m * 252.0 + 0.5 * sigma * sigma;
}

// Simulasi: satu thread = satu lintasan
struct Sim {
    real S0, drift, vol;
    int steps;
    unsigned long long seed;
};

static Sim makeSim(double S0, double mu, double sigma, int steps, unsigned long long seed) {
    Sim s;
    double dt = 1.0 / 252.0;
    s.S0 = (real)S0;
    s.drift = (real)((mu - 0.5 * sigma * sigma) * dt);
    s.vol = (real)(sigma * std::sqrt(dt));
    s.steps = steps;
    s.seed = seed;
    return s;
}

__device__ inline float randn(curandState* s, float) { return curand_normal(s); }
__device__ inline double randn(curandState* s, double) { return curand_normal_double(s); }

// Menentukan kernel CUDA dengan opsi profiling SM via template boolean
template <bool PROFILE>
__global__ void gbmKernel(real* out, int nPaths, int nSteps, real S0, real drift,
    real vol, unsigned long long seed, int* blockSM) {
    if (PROFILE && threadIdx.x == 0) {                                                                    // Jika mode PROFILE aktif dan thread pertama dalam block (threadIdx.x == 0
        unsigned int smid;                                                                                // Deklarasi variabel register untuk menampung SM ID
        asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));                                                 // Assembly inline CUDA (PTX) untuk membaca ID Streaming Multiprocessor tempat block berjalan
        blockSM[blockIdx.x] = (int)smid;                                                                  // Menyimpan ID SM tempat block ini dieksekusi ke array output host/device
    }
    int id = blockIdx.x * blockDim.x + threadIdx.x;                                                                 // Menghitung indeks global thread unik berdasarkan block ID dan thread ID
    if (id >= nPaths) return;                                                                                      // thread cadangan: langsung selesai (idle)

    curandState state;                                                                                           // Deklarasi state generator angka acak cuRAND untuk thread ini
    curand_init(seed, (unsigned long long)id, 0, &state);                                                        // Inisialisasi generator cuRAND dengan seed dan sequence ID berbasis global thread ID
    real logSum = 0;                                                                                             // Inisialisasi variabel akumulator logaritma pergerakan harga saham
    for (int t = 0; t < nSteps; ++t) logSum += drift + vol * randn(&state, real(0));                             // Loop simulasi Monte Carlo sebanyak nSteps (langkah waktu)
    out[id] = S0 * exp(logSum);                                                                                  // Menghitung harga akhir saham (Geometric Brownian Motion) dan menyimpannya ke memori global           
}

// Fungsi simulasi GBM versi CPU (single-threaded) untuk pembanding performa
static void simCPU(std::vector<real>& out, int n, const Sim& s) {
    std::mt19937_64 rng(s.seed);                                                                                        // Inisialisasi RNG standar C++ (Mersenne Twister 64-bit) dengan seed
    std::normal_distribution<real> nd(0, 1);                                                                           // Definisi distribusi normal standar dengan mean=0 dan stddev=1
    for (int i = 0; i < n; ++i) {                                                                                     // Loop eksekusi serial untuk setiap jalur simulasi (path)
        real logSum = 0;                                                                                             // Inisialisasi akumulator logaritma harga
        for (int t = 0; t < s.steps; ++t) logSum += s.drift + s.vol * nd(rng);                                      // Loop akumulasi perubahan stokastik per langkah waktu
        out[i] = s.S0 * std::exp(logSum);                                                                          // Simpan hasil perhitungan GBM versi CPU ke vector output
    }
}

// Fungsi helper untuk meluncurkan gbmKernel versi biasa (tanpa profiling SM)
static void launchKernel(real* d_out, int n, const Sim& s, int block) {
    int blocks = (n + block - 1) / block;                                                                               // Menghitung jumlah block yang dibutuhkan (pembulatan ke atas)
    gbmKernel<false> << <blocks, block >> > (d_out, n, s.steps, s.S0, s.drift, s.vol, s.seed, nullptr);                // Eksekusi kernel CUDA dengan template PROFILE=false
    CUDA_CHECK(cudaGetLastError());                                                                                   // Memeriksa apakah terjadi kesalahan saat peluncuran kernel CUDA
}

// Pengukuran waktu GPU (cudaEvent)
static double timeKernel(real* d_out, int n, const Sim& s, int block, int reps) {
    cudaEvent_t a, b;                                                                                   // Deklarasi handler event CUDA untuk penanda waktu mulai dan selesai
    CUDA_CHECK(cudaEventCreate(&a));                                                                    // Membuat objek event CUDA pertama (start)
    CUDA_CHECK(cudaEventCreate(&b));                                                                    // Membuat objek event CUDA kedua (stop)
    launchKernel(d_out, n, s, block);                                                                   // Eksekusi kernel 1x untuk pemanasan (warm-up) agar waktu alokasi awal tidak terhitung
    CUDA_CHECK(cudaDeviceSynchronize());                                                                // Menunggu seluruh instruksi GPU selesai sebelum mulai mencatat waktu
    CUDA_CHECK(cudaEventRecord(a));                                                                     // Merekam event penanda waktu mulai (event a)
    for (int r = 0; r < reps; ++r) launchKernel(d_out, n, s, block);                                    // Melakukan iterasi pengujian kernel sebanyak 'reps' kali
    CUDA_CHECK(cudaEventRecord(b));                                                                     // Merekam event penanda waktu selesai (event b)
    CUDA_CHECK(cudaEventSynchronize(b));                                                                // Sinkronisasi: menunggu hingga event b benar-benar selesai tercatat oleh GPU
    float ms;                                                                                           // Deklarasi variabel penampung durasi waktu dalam milidetik
    CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));                                                        // Menghitung selisih waktu antara event a dan event b dalam ms
    cudaEventDestroy(a);                                                                                // Menghapus objek event CUDA start dari memori
    cudaEventDestroy(b);                                                                                // Menghapus objek event CUDA stop dari memori
    return ms / reps;                                                                                   // Mengembalikan rata-rata waktu eksekusi kernel per pengulangan (ms)
}

// Fungsi pengukur waktu transfer data antara Host (CPU) dan Device (GPU)
static double timeCopy(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind, int reps) {
    cudaEvent_t a, b;                                                                                           // Deklarasi event CUDA awal dan akhir
    CUDA_CHECK(cudaEventCreate(&a));                                                                            // Inisialisasi event penanda awal
    CUDA_CHECK(cudaEventCreate(&b));                                                                            // Inisialisasi event penanda akhir
    CUDA_CHECK(cudaMemcpy(dst, src, bytes, kind));                                                              // Eksekusi transfer data warm-up 1x
    CUDA_CHECK(cudaEventRecord(a));                                                                             // Rekam event awal transfer
    for (int r = 0; r < reps; ++r) CUDA_CHECK(cudaMemcpy(dst, src, bytes, kind));                               // Loop pengulangan copy data sebanyak 'reps' kali untuk akurasi benchmarking
    CUDA_CHECK(cudaEventRecord(b));                                                                             // Rekam event akhir transfer
    CUDA_CHECK(cudaEventSynchronize(b));                                                                        // Tunggu hingga operasi penyalinan data selesai sepenuhnya
    float ms;                                                                                                   // Variabel penampung durasi milidetik
    CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));                                                                // Hitung total durasi waktu penyalinan data
    cudaEventDestroy(a);                                                                                        // Hapus event awal
    cudaEventDestroy(b);                                                                                        // Hapus event akhir
    return ms / reps;                                                                                           // Kembalikan rata-rata durasi penyalinan data per iterasi
}

// Struct penampung statistik distribusi alokasi block pada Streaming Multiprocessor (SM)
struct SmInfo {
    int used = 0, minB = 0, maxB = 0;                                                                               // Jumlah SM yang aktif, jumlah block minimal pada satu SM, dan jumlah block maksimal pada satu SM
    double avgB = 0;                                                                                                // Rata-rata jumlah block yang ditangani oleh tiap SM
};

// Fungsi profil untuk menganalisis penyebaran block ke SM GPU secara nyata
static SmInfo profileSM(int* d_blockSM, std::vector<int>& h_blockSM, real* d_out, int n,
    const Sim& s, int block) {
    int blocks = (n + block - 1) / block;                                                                                       // Menghitung jumlah block yang dibutuhkan
    gbmKernel<true> << <blocks, block >> > (d_out, n, s.steps, s.S0, s.drift, s.vol, s.seed, d_blockSM);                        // Peluncuran kernel dalam mode profil (PROFILE=true) untuk mencatat indeks SM per block
    CUDA_CHECK(cudaGetLastError());                                                                                             // Validasi kesalahan pada kernel launch
    CUDA_CHECK(cudaDeviceSynchronize());                                                                                        // Tunggu sampai GPU selesai memproses semua block
    CUDA_CHECK(cudaMemcpy(h_blockSM.data(), d_blockSM, (size_t)blocks * sizeof(int), cudaMemcpyDeviceToHost));                  // Menyalin data hasil pencatatan SM tempat tiap block dieksekusi dari GPU ke RAM Host
    std::map<int, int> cnt;                                                                                                     // Map untuk menghitung berapa banyak block yang dieksekusi pada setiap ID SM
    for (int i = 0; i < blocks; ++i) cnt[h_blockSM[i]]++;                                                                       // Loop penghitungan frekuensi block per SM
    SmInfo r;                                                                                                                   // Inisialisasi objek struct penampung hasil analisis
    r.used = (int)cnt.size();                                                                                                   // Menyimpan total SM unik yang berpartisipasi mengeksekusi minimal 1 block
    r.minB = 1 << 30;                                                                                                           // Inisialisasi variabel minB dengan nilai maksimum integer
    long long sum = 0;                                                                                                          // Akumulator total block yang tercatat
    for (auto& kv : cnt) {                                                                                                      // Iterasi setiap entri pada map (key: SM ID, value: jumlah block)
        r.minB = std::min(r.minB, kv.second);                                                                                   // Cari nilai minimum block per SM
        r.maxB = std::max(r.maxB, kv.second);                                                                                   // Cari nilai maksimum block per SM
        sum += kv.second;                                                                                                       // Jumlahkan total block yang diproses seluruh SM
    }
    r.avgB = (double)sum / r.used;                                                                                              // Hitung rata-rata beban block per SM yang aktif
    return r;                                                                                                                   // Kembalikan struct berisi hasil profil distribusi SM
}

// Benchmark perbandingan transfer memori CPU <-> GPU (Pageable Memory vs Pinned Memory)
static void transferBenchmark(real* d_buf, real* h_pin, std::vector<real>& h_page) {
    FILE* csv = fopen("transfer.csv", "w");                                                                                     // Membuka/membuat file CSV untuk menyimpan hasil benchmark transfer memori
    fprintf(csv, "bytes,h2d_pageable_ms,h2d_pinned_ms,d2h_pageable_ms,d2h_pinned_ms,"                                           
        "h2d_pageable_GBs,h2d_pinned_GBs,d2h_pageable_GBs,d2h_pinned_GBs\n");                                                   
    printf("\n== Transfer data CPU <-> GPU (ms dan GB/s) ==\n");
    printf("%12s | %10s %10s | %10s %10s | %8s %8s | %8s %8s\n", "bytes", "H2D page",
        "H2D pin", "D2H page", "D2H pin", "H2D pg", "H2D pn", "D2H pg", "D2H pn");
    const int sizes[] = { 1000, 10000, 100000, 1000000, 10000000 };                                                             // Variasi ukuran data (banyaknya elemen real) yang akan diuji
    for (int n : sizes) {                                                                                                       // Iterasi untuk setiap variasi ukuran data
        size_t bytes = (size_t)n * sizeof(real);                                                                                // Hitung total ukuran memori dalam byte
        int reps = 10;                                                                                                          // Tetapkan jumlah iterasi pengujian
        double hp = timeCopy(d_buf, h_page.data(), bytes, cudaMemcpyHostToDevice, reps);                                        // Ukur waktu Host-to-Device (H2D) menggunakan memori bawaan/standard (Pageable)
        double hn = timeCopy(d_buf, h_pin, bytes, cudaMemcpyHostToDevice, reps);                                                // Ukur waktu Host-to-Device (H2D) menggunakan memori terpesan khusus (Pinned/Page-locked)
        double dp = timeCopy(h_page.data(), d_buf, bytes, cudaMemcpyDeviceToHost, reps);                                        // Ukur waktu Device-to-Host (D2H) menggunakan memori bawaan (Pageable)
        double dn = timeCopy(h_pin, d_buf, bytes, cudaMemcpyDeviceToHost, reps);                                                // Ukur waktu Device-to-Host (D2H) menggunakan memori terpesan (Pinned)
        auto gbs = [&](double ms) { return (double)bytes / (ms * 1e6); };                                                       // Lambda helper untuk menghitung throughput/bandwidth transfer dalam satuan GB/s
        printf("%12zu | %10.4f %10.4f | %10.4f %10.4f | %8.2f %8.2f | %8.2f %8.2f\n", bytes, hp,
            hn, dp, dn, gbs(hp), gbs(hn), gbs(dp), gbs(dn));
        fprintf(csv, "%zu,%.5f,%.5f,%.5f,%.5f,%.3f,%.3f,%.3f,%.3f\n", bytes, hp, hn, dp, dn,
            gbs(hp), gbs(hn), gbs(dp), gbs(dn));
    }
    fclose(csv);
}

// BAGIAN A: Profiling detail performa per kombinasi (Jumlah Path N, Ukuran Block)
static void partProfil(const cudaDeviceProp& prop, const Sim& sim, double analytic,
    real* d_out, int* d_blockSM, real* h_pin, std::vector<real>& h_page,
    std::vector<int>& h_blockSM) {                                                                                             // Daftar variasi jumlah path simulasi Monte Carlo
    const std::vector<int> Ns = { 10000, 100000, 1000000, 10000000 };                                                          // Daftar variasi ukuran thread per block yang akan diuji
    const std::vector<int> blocks = { 128, 256, 512 };
    const int REPEATS = 5;                                                                                                     // Jumlah pengulangan eksekusi kernel untuk mengukur konsistensi waktu

    FILE* csv = fopen("profil.csv", "w");
    fprintf(csv, "N,block,num_blocks,threads_launched,thread_util_pct,blocks_per_SM_limit,"
        "theoretical_occupancy_pct,resident_capacity_blocks,waves,sm_total,sm_used,"
        "sm_used_pct,blocks_per_sm_min,blocks_per_sm_avg,blocks_per_sm_max,"
        "cpu_ms,kernel_ms,d2h_pageable_ms,d2h_pinned_ms,transfer_share_pct,"
        "speedup_kernel,speedup_total\n");
    printf("\n== BAGIAN A: profil GPU per konfigurasi ==\n");
    printf("%9s %5s %7s %8s %7s %8s %6s %9s %9s %9s %9s %7s %7s\n", "N", "block", "#block",
        "thr_util", "occ_teo", "SM_used", "waves", "CPU(ms)", "kern(ms)", "D2H pg", "D2H pn",
        "xfer%", "spd_tot");

    for (int n : Ns) {                                                                                                           // Loop luar: Iterasi untuk setiap nilai N (banyaknya path)
        double cpuMs = -1;                                                                                                      // Hanya jalankan pembanding CPU jika N berada dalam batas wajar (mencegah lag lama)
        if (n <= CPU_MAX_TIMING) {
            // Sediakan kontainer memori CPU
            std::vector<real> h_cpu(n);
            // Catat timestamp waktu mulai eksekusi CPU
            auto c0 = Clock::now();
            // Eksekusi fungsi simulasi versi CPU
            simCPU(h_cpu, n, sim);
            // Hitung total milidetik yang dihabiskan oleh CPU
            cpuMs = msSince(c0);
        }
        // Loop dalam: Iterasi untuk setiap ukuran block (thread count)
        for (int b : blocks) {
            // Hitung total grid block CUDA yang diluncurkan
            int nb = (n + b - 1) / b;
            // Hitung total thread fisik yang dialokasikan di GPU
            long long launched = (long long)nb * b;
            // Hitung efisiensi pemanfaatan thread (% thread aktif yang memproses data asli vs padding)
            double threadUtil = 100.0 * n / launched;

            // Variabel untuk menampung batas maksimum block aktif per SM
            int bps = 0;
            // Panggil API CUDA Occupancy Calculator untuk menghitung jumlah block max yang dapat dimuat per SM
            CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, gbmKernel<false>, b, 0));
            // Hitung persentase occupancy teoritis berdasarkan kemampuan arsitektur GPU
            double occ = std::min(100.0, 100.0 * bps * b / prop.maxThreadsPerMultiProcessor);
            // Hitung total kapasitas eksekusi block simultan seluruh SM di GPU
            long long capacity = (long long)bps * prop.multiProcessorCount;
            // Hitung berapa kali pergantian gelombang eksekusi ("wave") block di GPU
            double waves = (double)nb / capacity;

            // Ukur waktu eksekusi kernel murni pada GPU
            double kMs = timeKernel(d_out, n, sim, b, REPEATS);
            // Hitung total ukuran byte output data
            size_t bytes = (size_t)n * sizeof(real);
            // Ukur durasi copy data GPU ke CPU (D2H) pakai memori biasa (Pageable)
            double dPage = timeCopy(h_page.data(), d_out, bytes, cudaMemcpyDeviceToHost, REPEATS);
            // Ukur durasi copy data GPU ke CPU (D2H) pakai memori khusus (Pinned)
            double dPin = timeCopy(h_pin, d_out, bytes, cudaMemcpyDeviceToHost, REPEATS);
            // Hitung persentase porsi waktu transfer data terhadap total runtime (Kernel + Transfer)
            double share = 100.0 * dPage / (kMs + dPage);

            // Analisis distribusi penyebaran real block ke tiap-tiap SM GPU
            SmInfo sm = profileSM(d_blockSM, h_blockSM, d_out, n, sim, b);
            // Hitung persentase SM yang benar-benar aktif digunakan
            double smPct = 100.0 * sm.used / prop.multiProcessorCount;
            // Hitung peningkatan kecepatan (Speedup) kernel GPU murni dibanding CPU
            double spdK = cpuMs > 0 ? cpuMs / kMs : -1;
            // Hitung peningkatan kecepatan (Speedup) total (termasuk overhead transfer data) dibanding CPU
            double spdT = cpuMs > 0 ? cpuMs / (kMs + dPage) : -1;

            // Format dan tampilkan baris statistik ke konsol terminal
            printf("%9d %5d %7d %7.2f%% %6.1f%% %4d/%-3d %6.2f %9.2f %9.3f %9.3f %9.3f %6.1f%% %7.1f\n",
                n, b, nb, threadUtil, occ, sm.used, prop.multiProcessorCount, waves, cpuMs,
                kMs, dPage, dPin, share, spdT);
            // Cetak data detail lengkap ke file profil.csv
            fprintf(csv, "%d,%d,%d,%lld,%.3f,%d,%.2f,%lld,%.3f,%d,%d,%.1f,%d,%.2f,%d,%.3f,%.4f,%.4f,%.4f,%.2f,%.2f,%.2f\n",
                n, b, nb, launched, threadUtil, bps, occ, capacity, waves,
                prop.multiProcessorCount, sm.used, smPct, sm.minB, sm.avgB, sm.maxB, cpuMs,
                kMs, dPage, dPin, share, spdK, spdT);
        }
        // Akumulator untuk validasi hasil perhitungan Monte Carlo
        double sum = 0;
        // Hitung total dari seluruh nilai hasil perhitungan GPU
        for (int i = 0; i < n; ++i) sum += h_page[i];
        // Tampilkan rata-rata Monte Carlo hasil kalkulasi GPU vs nilai acuan analitis (Black-Scholes)
        printf("   -> N=%d: rata-rata GPU = %.2f, analitis = %.2f\n\n", n, sum / n, analytic);
    }
    // Tutup file profil.csv
    fclose(csv);
}

// BAGIAN B: akurasi prediksi (MAPE) dan backtesting VaR dengan rolling window
struct PointStat {
    double pred;    // rata-rata harga akhir
    double q05;     // kuantil 5% harga akhir (batas VaR 95%)
    double simMs;   // waktu simulasi (pembangkitan lintasan)
    double statMs;  // waktu statistik (rata-rata dan kuantil)
};

static PointStat runPointGPU(real* d_out, int n, const Sim& s, int block) {
    auto t0 = Clock::now();
    launchKernel(d_out, n, s, block);
    CUDA_CHECK(cudaDeviceSynchronize());
    double simMs = msSince(t0);
    auto t1 = Clock::now();
    thrust::device_ptr<real> p = thrust::device_pointer_cast(d_out);
    double sum = thrust::reduce(p, p + n, 0.0, thrust::plus<double>());
    thrust::sort(p, p + n);
    size_t idx = (size_t)std::floor(0.05 * n);
    if (idx >= (size_t)n) idx = n - 1;
    real q;
    CUDA_CHECK(cudaMemcpy(&q, d_out + idx, sizeof(real), cudaMemcpyDeviceToHost));
    double statMs = msSince(t1);
    return { sum / n, (double)q, simMs, statMs };
}

static PointStat runPointCPU(std::vector<real>& buf, int n, const Sim& s) {
    auto t0 = Clock::now();
    simCPU(buf, n, s);
    double simMs = msSince(t0);
    auto t1 = Clock::now();
    double sum = 0;
    for (int i = 0; i < n; ++i) sum += buf[i];
    size_t idx = (size_t)std::floor(0.05 * n);
    if (idx >= (size_t)n) idx = n - 1;
    std::nth_element(buf.begin(), buf.begin() + idx, buf.begin() + n);
    double q = (double)buf[idx];
    double statMs = msSince(t1);
    return { sum / n, q, simMs, statMs };
}

// Uji Kupiec (proportion of failures): x pelanggaran dari n pengamatan, tingkat harapan p
static double kupiecLR(int x, int n, double p) {
    if (n <= 0) return 0;
    auto term = [](double cnt, double prob) { return cnt > 0 ? cnt * std::log(prob) : 0.0; };
    double ph = (double)x / n;
    double llNull = term(n - x, 1 - p) + term(x, p);
    double llAlt = term(n - x, 1 - ph) + term(x, ph);
    return std::max(0.0, -2.0 * (llNull - llAlt));
}

struct Acc {
    int points = 0;
    double mapeMean = -1, mapeSd = 0, violPct = 0, kLR = 0, kP = 1;
    double msSim = 0, msStat = 0;
};

static Acc evalConfig(const Data& d, bool gpu, int n, int W, int wi, int h, int tMin, int tMax,
    int stride, int reps, real* d_out, std::vector<real>& hbuf, int block) {
    Acc a;
    std::vector<double> mapes, viols;
    double totalSim = 0, totalStat = 0;
    long sims = 0;
    int kx = 0, kn = 0;
    for (int rep = 0; rep < reps; ++rep) {
        double apeSum = 0;
        int cnt = 0, vio = 0;
        for (int t = tMin; t <= tMax; t += stride) {
            if (t < W) continue;  
            double mu, sigma;
            estimateParams(d, t, W, mu, sigma);
            Sim s = makeSim(d.close[t], mu, sigma, h,
                1234ULL + (unsigned long long)rep * 1000003ULL +
                (unsigned long long)t * 7919ULL + (unsigned long long)wi * 104729ULL);
            PointStat ps = gpu ? runPointGPU(d_out, n, s, block) : runPointCPU(hbuf, n, s);
            totalSim += ps.simMs;
            totalStat += ps.statMs;
            ++sims;
            double actual = d.close[t + h];
            apeSum += std::fabs(actual - ps.pred) / actual;
            if (actual < ps.q05) ++vio;  
            ++cnt;
        }
        if (cnt == 0) return a;
        mapes.push_back(100.0 * apeSum / cnt);
        viols.push_back(100.0 * vio / cnt);
        if (rep == 0) { kx = vio; kn = cnt; a.points = cnt; }
    }
    double m = 0, v = 0;
    for (double x : mapes) m += x;
    m /= mapes.size();
    for (double x : mapes) v += (x - m) * (x - m);
    a.mapeMean = m;
    a.mapeSd = mapes.size() > 1 ? std::sqrt(v / (mapes.size() - 1)) : 0;
    double vm = 0;
    for (double x : viols) vm += x;
    a.violPct = vm / viols.size();
    a.kLR = kupiecLR(kx, kn, 0.05);
    a.kP = std::erfc(std::sqrt(a.kLR / 2.0));  // chi-kuadrat 1 derajat kebebasan
    a.msSim = totalSim / sims;
    a.msStat = totalStat / sims;
    return a;
}

// Diagnostik: pembanding naif, volatilitas estimasi vs realisasi
static void partDiagnostik(const Data& d, int h, int tMin, int tMax, int stride,
    const std::vector<int>& windows) {
    FILE* csv = fopen("diagnostik.csv", "w");
    fprintf(csv, "item,window_days,value\n");

    // Pembanding naif: prediksi harga h hari ke depan = harga hari ini
    double ape = 0;
    int cnt = 0;
    double h1 = 0, h2 = 0;
    for (int t = tMin; t <= tMax; t += stride) {
        ape += std::fabs(d.close[t + h] - d.close[t]) / d.close[t + h];
        double x = std::log(d.close[t + h] / d.close[t]);
        h1 += x;
        h2 += x * x;
        ++cnt;
    }
    double naive = 100.0 * ape / cnt;
    double volH = 100.0 * std::sqrt(std::max(0.0, (h2 - h1 * h1 / cnt) / (cnt - 1))) /
        std::sqrt((double)h / 252.0);

    // Volatilitas realisasi harian pada periode uji (tahunan, %)
    double s1 = 0, s2 = 0;
    int m = 0;
    for (int k = tMin + 1; k <= tMax + h; ++k) {
        double r = std::log(d.close[k] / d.close[k - 1]);
        s1 += r;
        s2 += r * r;
        ++m;
    }
    double volD = 100.0 * std::sqrt(std::max(0.0, (s2 - s1 * s1 / m) / (m - 1)) * 252.0);

    printf("\n== DIAGNOSTIK ==\n");
    printf("Pembanding naif (prediksi = harga hari ini): MAPE %.4f%% pada %d titik uji\n", naive, cnt);
    printf("Volatilitas realisasi periode uji: harian %.2f%%/tahun, horizon %d hari %.2f%%/tahun\n",
        volD, h, volH);
    printf("%8s %16s %14s\n", "window", "sigma est (%)", "mu est (%)");
    fprintf(csv, "mape_naif_pct,0,%.4f\n", naive);
    fprintf(csv, "volatilitas_realisasi_harian_pct,0,%.4f\n", volD);
    fprintf(csv, "volatilitas_realisasi_horizon_pct,0,%.4f\n", volH);
    for (int W : windows) {
        double sg = 0, mm = 0;
        int c = 0;
        for (int t = tMin; t <= tMax; t += stride) {
            if (t < W) continue;
            double mu, sigma;
            estimateParams(d, t, W, mu, sigma);
            sg += sigma;
            mm += mu;
            ++c;
        }
        if (c == 0) continue;
        printf("%8d %16.2f %14.2f\n", W, 100.0 * sg / c, 100.0 * mm / c);
        fprintf(csv, "sigma_estimasi_rata2_pct,%d,%.4f\n", W, 100.0 * sg / c);
        fprintf(csv, "mu_estimasi_rata2_pct,%d,%.4f\n", W, 100.0 * mm / c);
    }
    fclose(csv);
}

static void partAkurasi(const Data& d, int h, int testDays, int stride, int reps, real* d_out,
    std::vector<real>& hbuf) {
    const std::vector<int> Ns = { 1000, 10000, 100000, 1000000, 10000000 };
    const std::vector<int> windows = { 126, 252, 1260 };
    const int BLOCK = 256;
    int n = (int)d.close.size();
    int tMax = n - 1 - h;
    int tMin = std::max(1, tMax - testDays);

    FILE* csv = fopen("akurasi.csv", "w");
    fprintf(csv, "N,window_days,platform,reps,test_points,mape_mean_pct,mape_sd_pct,"
        "var95_violation_pct,kupiec_LR,kupiec_p,ms_total,ms_simulation,ms_statistics\n");
    printf("\n== BAGIAN B: akurasi prediksi dan backtesting VaR 95%% ==\n");
    printf("Data: %d hari (%s sampai %s), horizon %d hari, uji t=%d..%d tiap %d hari, %d pengulangan\n",
        n, d.date.front().c_str(), d.date.back().c_str(), h, tMin, tMax, stride, reps);

    partDiagnostik(d, h, tMin, tMax, stride, windows);

    printf("\n%9s %7s %5s %6s %9s %8s %9s %8s %8s %9s %9s %9s\n", "N", "window", "plat", "titik",
        "MAPE%", "sd", "viol%", "LR", "p", "ms_total", "ms_sim", "ms_stat");

    for (int N : Ns) {
        for (int pass = 0; pass < 2; ++pass) {
            bool gpu = (pass == 0);
            if (!gpu && N > CPU_MAX_ACC) continue;
            for (size_t wi = 0; wi < windows.size(); ++wi) {
                Acc a = evalConfig(d, gpu, N, windows[wi], (int)wi, h, tMin, tMax, stride, reps,
                    d_out, hbuf, BLOCK);
                if (a.points == 0) {
                    printf("%9d %7d %5s  (data tidak cukup untuk jendela ini)\n", N, windows[wi],
                        gpu ? "GPU" : "CPU");
                    continue;
                }
                double tot = a.msSim + a.msStat;
                printf("%9d %7d %5s %6d %9.3f %8.3f %9.2f %8.3f %8.3f %9.3f %9.3f %9.3f\n", N,
                    windows[wi], gpu ? "GPU" : "CPU", a.points, a.mapeMean, a.mapeSd, a.violPct,
                    a.kLR, a.kP, tot, a.msSim, a.msStat);
                fprintf(csv, "%d,%d,%s,%d,%d,%.4f,%.4f,%.2f,%.4f,%.4f,%.4f,%.4f,%.4f\n", N,
                    windows[wi], gpu ? "GPU" : "CPU", reps, a.points, a.mapeMean, a.mapeSd,
                    a.violPct, a.kLR, a.kP, tot, a.msSim, a.msStat);
            }
        }
    }
    fclose(csv);
}



int main(int argc, char** argv) {
    const char* path = argc > 1 ? argv[1] : "JKSE.csv";
    std::string mode = argc > 2 ? argv[2] : "semua";
    int horizon = argc > 3 ? atoi(argv[3]) : 5;
    int testDays = argc > 4 ? atoi(argv[4]) : 250;
    int stride = argc > 5 ? atoi(argv[5]) : 5;
    int reps = argc > 6 ? atoi(argv[6]) : 5;
    int steps = argc > 7 ? atoi(argv[7]) : 252;

    Data d;
    if (!loadCSV(path, d)) {
        fprintf(stderr, "Gagal membaca %s (butuh kolom Close). Jalankan dari folder yang berisi file CSV.\n", path);
        return 1;
    }
    int n = (int)d.close.size();
    printf("Data    : %s, %d hari bursa (%s sampai %s)\n", path, n, d.date.front().c_str(),
        d.date.back().c_str());

    // Parameter bagian A: dari 252 log-return terakhir
    double mu = 0.1, sigma = 0.25;
    int Wa = std::min(252, n - 1);
    estimateParams(d, n - 1, Wa, mu, sigma);
    double S0 = d.close.back();
    printf("Param A : S0=%.2f, mu=%.4f, sigma=%.4f (jendela %d hari), steps=%d\n", S0, mu, sigma, Wa, steps);
    Sim simA = makeSim(S0, mu, sigma, steps, 12345ULL);
    double analytic = S0 * std::exp(mu * (double)steps / 252.0);

    // Info perangkat
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    cudaFuncAttributes attr;
    CUDA_CHECK(cudaFuncGetAttributes(&attr, gbmKernel<false>));
    printf("GPU     : %s (compute capability %d.%d), %d SM\n", prop.name, prop.major, prop.minor,
        prop.multiProcessorCount);
    printf("          maks thread/SM %d, maks thread/block %d, warp %d, register/SM %d, register/thread (kernel) %d, VRAM %.2f GB\n",
        prop.maxThreadsPerMultiProcessor, prop.maxThreadsPerBlock, prop.warpSize,
        prop.regsPerMultiprocessor, attr.numRegs, prop.totalGlobalMem / 1073741824.0);

    // Inisialisasi dan alokasi 
    auto t0 = Clock::now();
    CUDA_CHECK(cudaFree(0));
    double ctxMs = msSince(t0);
    const int maxN = 10000000;
    const int maxBlocks = (maxN + 127) / 128;
    real* d_out = nullptr;
    int* d_blockSM = nullptr;
    real* h_pin = nullptr;
    auto t1 = Clock::now();
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)maxN * sizeof(real)));
    CUDA_CHECK(cudaMalloc(&d_blockSM, (size_t)maxBlocks * sizeof(int)));
    CUDA_CHECK(cudaMallocHost((void**)&h_pin, (size_t)maxN * sizeof(real)));
    double allocMs = msSince(t1);
    printf("Inisialisasi konteks CUDA %.1f ms | alokasi memori %.1f ms (sekali, tidak masuk waktu kernel)\n",
        ctxMs, allocMs);

    std::vector<real> h_page(maxN, 0);
    std::vector<int> h_blockSM(maxBlocks);

    if (mode == "nsight") {
        // Hanya meluncurkan kernel yang diukur, supaya mudah diprofil dengan Nsight Compute.
        int N = argc > 3 ? atoi(argv[3]) : 1000000;
        int blk = argc > 4 ? atoi(argv[4]) : 256;
        int st = argc > 5 ? atoi(argv[5]) : steps;
        if (N < 1 || N > maxN) N = 1000000;
        Sim s = makeSim(S0, mu, sigma, st, 12345ULL);
        for (int i = 0; i < 3; ++i) launchKernel(d_out, N, s, blk);
        CUDA_CHECK(cudaDeviceSynchronize());
        printf("Mode nsight: N=%d, block=%d, steps=%d, 3 peluncuran kernel gbmKernel<false>\n", N, blk, st);
        cudaFree(d_out);
        cudaFree(d_blockSM);
        cudaFreeHost(h_pin);
        return 0;
    }
    if (mode == "semua" || mode == "profil") {
        transferBenchmark(d_out, h_pin, h_page);
        partProfil(prop, simA, analytic, d_out, d_blockSM, h_pin, h_page, h_blockSM);
    }
    if (mode == "semua" || mode == "akurasi") {
        partAkurasi(d, horizon, testDays, stride, reps, d_out, h_page);
    }

    cudaFree(d_out);
    cudaFree(d_blockSM);
    cudaFreeHost(h_pin);
    printf("\nSelesai. Berkas keluaran (sesuai mode): profil.csv, transfer.csv, akurasi.csv, diagnostik.csv\n");
    return 0;
}