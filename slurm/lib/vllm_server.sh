# Starts and stops the variant's vLLM server inside a Booster job, on a port of the job's own.

# Start the server in the background with the variant's Hydra overrides, one tensor-parallel rank per GPU of the job, and wait until it answers; sets PORT.
start_vllm_server() {
    PORT=$((20000 + SLURM_JOB_ID % 20000))
    PATH="$VENVS/serve/bin:$PATH" LD_LIBRARY_PATH="$VENVS/serve/lib/python3.12/site-packages/nvidia/cu13/lib:$LD_LIBRARY_PATH" "$VENVS/serve/bin/python" scripts/serve.py "endpoint.port=$PORT" "vllm.tensor_parallel_size=${SLURM_GPUS_ON_NODE:-1}" "$@" &
    SERVER_PID=$!
    until curl --silent --fail "http://127.0.0.1:$PORT/health" >/dev/null; do
        if ! kill -0 "$SERVER_PID" 2>/dev/null; then
            echo "The vLLM server exited before it was ready" >&2
            exit 1
        fi
        sleep 10
    done
}

# Stop the server started by start_vllm_server and wait for it to exit.
stop_vllm_server() {
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
}
