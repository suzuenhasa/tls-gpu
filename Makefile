NVCC ?= /usr/local/cuda/bin/nvcc
ARCH ?= sm_75
CXXFLAGS = -O3 -arch=$(ARCH) -Xcompiler -Wall,-Wextra

all: tls-gpu

tls-gpu: tls_gpu.cu
	$(NVCC) $(CXXFLAGS) tls_gpu.cu -o tls-gpu

clean:
	rm -f tls-gpu *.bin
