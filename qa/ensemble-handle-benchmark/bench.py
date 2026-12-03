import concurrent.futures, contextlib, http.client, json, math, os, pathlib, statistics, struct, subprocess, threading, time, urllib.request

D = pathlib.Path("/run/experiment")
repo = D / "models"


def prepare():
    repo.mkdir(exist_ok=True)
    for i in range(32):
        name = f"leaf{i:02d}"
        root = repo / name
        (root / "1").mkdir(parents=True, exist_ok=True)
        (root / "config.pbtxt").write_text(
            f'name:"{name}" backend:"identity" max_batch_size:0\ninput [{{name:"INPUT0" data_type:TYPE_FP32 dims:[1]}}]\noutput [{{name:"OUTPUT0" data_type:TYPE_FP32 dims:[1]}}]\ninstance_group [{{kind:KIND_CPU count:1}}]'
        )
    for width in (1, 32):
        name = f"graph{width}"
        root = repo / name
        (root / "1").mkdir(parents=True, exist_ok=True)
        outputs = ",".join(
            f'{{name:"Y{i}" data_type:TYPE_FP32 dims:[1]}}' for i in range(width)
        )
        steps = ",".join(
            f'{{model_name:"leaf{i:02d}" model_version:1 input_map {{key:"INPUT0" value:"X"}} output_map {{key:"OUTPUT0" value:"Y{i}"}}}}'
            for i in range(width)
        )
        (root / "config.pbtxt").write_text(
            f'name:"{name}" platform:"ensemble" max_batch_size:0\ninput [{{name:"X" data_type:TYPE_FP32 dims:[1]}}]\noutput [{outputs}]\nensemble_scheduling {{step [{steps}]}}'
        )


PORT = 18393


@contextlib.contextmanager
def server(arm, trial, diag):
    env = os.environ.copy()
    counter = D / f"{arm}-{trial}.count"
    env["LD_LIBRARY_PATH"] = f"{D}/{arm}:/installation/lib:" + env.get(
        "LD_LIBRARY_PATH", ""
    )
    if diag:
        counter.write_bytes(bytes(8))
        env.update(LD_PRELOAD=str(D / "count.so"), MALLOC_COUNT_FILE=str(counter))
    log = D / f"{arm}-{trial}.log"
    cmd = [
        "taskset",
        "-c",
        "0,2",
        "/installation/bin/tritonserver",
        "--model-repository=" + str(repo),
        "--model-control-mode=none",
        "--backend-directory=/installation/backends",
        "--model-load-thread-count=2",
        "--http-thread-count=4",
        "--http-port=" + str(PORT),
        "--http-address=127.0.0.1",
        "--exit-timeout-secs=5",
    ]
    with log.open("wb") as f:
        proc = subprocess.Popen(cmd, env=env, stdout=f, stderr=f)
    try:
        for _ in range(300):
            if proc.poll() is not None:
                raise RuntimeError(log.read_text()[-2000:])
            try:
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{PORT}/v2/models/graph32/ready", timeout=0.6
                ):
                    break
            except OSError:
                time.sleep(0.05)
        else:
            raise RuntimeError(log.read_text()[-2000:])
        maps = pathlib.Path(f"/proc/{proc.pid}/maps").read_text()
        core_paths = {
            line.split()[-1]
            for line in maps.splitlines()
            if "libtritonserver.so" in line
        }
        if core_paths != {str(D / arm / "libtritonserver.so")}:
            raise RuntimeError(f"Unexpected loaded core in {arm}: {core_paths}")
        if diag and str(D / "count.so") not in maps:
            raise RuntimeError("Allocation counter did not load")
        yield (lambda: struct.unpack("<Q", counter.read_bytes())[0]) if diag else None
    finally:
        if proc.poll() is None:
            proc.terminate()
        try:
            proc.wait(timeout=12)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise
        if proc.returncode:
            raise RuntimeError(log.read_text()[-2500:])


def run(width, n, read_count):
    workers = 4
    start = threading.Barrier(workers + 1)
    ready = threading.Barrier(workers + 1)

    def worker(worker_id):
        conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=8)
        target = worker_id % width
        value = 100 + worker_id
        out = "Y" + str(target)
        req = json.dumps(
            {
                "inputs": [
                    {"name": "X", "datatype": "FP32", "shape": [1], "data": [value]}
                ],
                "outputs": [{"name": out}],
            }
        ).encode()

        def one():
            conn.request(
                "POST",
                f"/v2/models/graph{width}/infer",
                body=req,
                headers={"Content-Type": "application/json"},
            )
            r = conn.getresponse()
            data = r.read()
            if r.status != 200:
                raise ValueError(data)
            (z,) = json.loads(data)["outputs"]
            if z["name"] != out or z["data"] != [value]:
                raise ValueError(z)

        try:
            for _ in range(12):
                one()
            ready.wait(timeout=8)
            start.wait(timeout=8)
            t = time.perf_counter_ns()
            lat = []
            for _ in range(n // workers):
                now = time.perf_counter_ns()
                one()
                lat.append((time.perf_counter_ns() - now) / 1000)
            end = time.perf_counter_ns()
            return t, end, lat
        finally:
            conn.close()

    with concurrent.futures.ThreadPoolExecutor(workers) as ex:
        jobs = [ex.submit(worker, i) for i in range(workers)]
        ready.wait(timeout=12)
        mc = read_count() if read_count else None
        start.wait(timeout=8)
        rows = [j.result(timeout=40) for j in jobs]
        allocs = (read_count() - mc) / n if read_count else None
    lat = sorted(x for _, _, items in rows for x in items)
    return dict(
        n=n,
        rps=n * 1e9 / (max(r[1] for r in rows) - min(r[0] for r in rows)),
        p95_us=lat[math.ceil(0.95 * len(lat)) - 1],
        malloc_per_request=allocs,
    )


prepare()
with (D / "measurements.jsonl").open("w", buffering=1) as out:
    for t, order in enumerate(["AB", "BA", "BA", "AB", "AB", "BA", "AB"]):
        diag = t == 6
        for label in order:
            arm = {"A": "before", "B": "after"}[label]
            with server(arm, t, diag) as counter:
                for w in (1, 32) if t % 2 == 0 else (32, 1):
                    row = dict(
                        trial=t,
                        arm=arm,
                        width=w,
                        diagnostic=diag,
                        **run(w, 4000 if diag else 24000, counter),
                    )
                    print(json.dumps(row), file=out, flush=True)
print("Complete", flush=True)
