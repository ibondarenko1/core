# Reproducing the ensemble handle comparison

This benchmark compares two builds of Triton Core with the same server executable, CPU identity backend, compiler flags and model repository. The baseline uses commit `f9244883a05eb9868a0940ae692df179e1f9b64b`. The candidate uses `95b3638488d977c37492fe71a5d0c2bd18056e74`.

Four HTTP clients use persistent loopback connections. Each inference sends one FP32 value and requests one named output. One ensemble contains one identity model. The other contains 32 distinctly named identity models on independent branches. Each client selects one branch, so both ensembles execute one leaf per request. The client checks every returned name and value.

## Run

Use a Linux x86-64 environment with glibc, compatible Triton server and identity backend binaries, Python 3, a C compiler and taskset. The recorded run used two vCPUs for the server (0 and 2) and one for the client (4), on an Intel Core i7-12700 host. Adjust the CPU IDs to match the machine when reproducing elsewhere.

1. Build both core revisions in Release mode with the same options. The recorded builds enabled ensembles, logging and statistics and used a CPU build.
2. Mount the server installation at `/installation` so that `bin/tritonserver` and `backends/identity/libtriton_identity.so` are available. Make a writable work directory at `/run/experiment`. Place the two `libtritonserver.so` files in its `before/` and `after/` subdirectories.
3. Copy `bench.py` and `count.c` from this directory into the work directory. From that directory run the following commands.

```sh
cc -std=c11 -Wall -Werror -shared -fPIC -O2 count.c -o count.so
taskset -c 4 python3 bench.py
```

The runner verifies the core library path loaded by each process. It creates the models, starts a fresh server for each build in each pair, and writes one JSON record per measurement. Use a fresh work directory when retaining previous measurements.

## Reading the results

`measurements.jsonl` contains six paired timing trials, with 24,000 measured requests per build and graph width in each trial. Each group has 48 additional untimed warmup requests. Throughput is completed responses per second across four clients. Latency is measured at the client. The PR uses the median across trials for both throughput and p95 latency.

The final pair, marked `diagnostic: true`, measures allocations independently of the timing comparison. The interposer counts successful calls to glibc malloc in the server process. The client reads the counter before and after 4,000 requests. This includes ordinary server activity during the interval. It does not measure allocated bytes or GPU allocations. `pilot.jsonl` contains the initial four shorter timing pairs and their diagnostic pair.

The workload isolates request setup for a graph with inexpensive computation. The numbers apply to this topology and concurrency.
