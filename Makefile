NVCC ?= /usr/local/cuda/bin/nvcc
ARCH ?= sm_75
CXXFLAGS = -O3 -arch=$(ARCH) -Xcompiler -Wall,-Wextra

all: tls_gpu

tls_gpu: tls_gpu.cu
	$(NVCC) $(CXXFLAGS) tls_gpu.cu -o tls_gpu

clean:
	rm -f tls_gpu *.bin
