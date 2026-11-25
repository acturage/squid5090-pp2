# PP2 1M release

This is the verified two-GPU pipeline-parallel release of `squid5090` for
`thinkingmachines/Inkling-2-Mini`. It contains one executable, `squid5090`, which
provides the CLI and the OpenAI-compatible server. The model weights are not
embedded in the binary; they remain in the model directory.

## Verified architecture

- Two RTX 5060 Ti 16 GB GPUs, CUDA `sm_120a`.
- GPU0 owns physical layers 0–11; GPU1 owns 12–23.
- Six visit segments and five ownership transitions per token.
- Every visit's KV cache and convolution state stay on the owning GPU.
- Only recurrent activation state crosses PCIe.
- Batch-1 transfer volume: 400,896 bytes/token across all five transitions.
- Split weights: 6.59 GiB on GPU0, 6.83 GiB on GPU1.
- Peak measured VRAM at 1,048,576-token allocation: 12.2 / 12.7 GiB.
- Endpoint advertises `max_model_len: 1048576`.

## Correctness gates

- Seven PP2 unit tests pass.
- Greedy token parity with the frozen single-GPU binary passes at 32k context,
  MTP off.
- Additional parity runs passed at 64k and at up to 512 generated tokens.
- PP2 serves through the existing OpenAI chat/completions and SSE code.

## Deliberate limits

- MTP is disabled.
- CUDA graphs are disabled.
- Prefix cache is not implemented for PP2; requests report zero cached tokens.
- PP2 uses the exact per-8 prefill path. Filling a 1M-token prompt can take a very
  long time; the short-prompt capacity tests do not measure filled-context speed.
- NVFP4 is required.
- This release is for the verified Blackwell pair. An Ampere build is possible
  with `-Dcuda-arch=86`, but is not part of this freeze.

## Build

From the source archive:

```sh
cd squid5090-pp2
/home/iron/opt/zig-x86_64-linux-0.17.1/zig build \
  -Doptimize=ReleaseFast \
  -Dcuda-path=/opt/cuda
```

Run the gates:

```sh
/home/iron/opt/zig-x86_64-linux-0.17.1/zig test src/pp2.zig
tools/pp2_parity.sh
```

The parity script defaults to iron's model and frozen baseline binary paths.
Override them as arguments when building elsewhere:

```sh
tools/pp2_parity.sh /path/to/model /path/to/baseline /path/to/pp2/squid5090
```

## Run the 1M server

```sh
./zig-out/bin/squid5090 serve /home/iron/models/inkling-2-mini \
  --host 10.41.0.100 --port 8081 \
  --model-name inkling2-squid \
  --mode nvfp4 --kv q4 --ctx 1048576 \
  --temp 0.0 --top-p 0.95 --top-k 0 \
  --embed-host --effort none --pp2 --no-graph
```

Check the model list:

```sh
curl -s http://10.41.0.100:8081/v1/models
```

Check both GPUs:

```sh
nvidia-smi \
  --query-compute-apps=gpu_uuid,pid,process_name,used_memory \
  --format=csv,noheader
```

The same process should appear once per GPU.

## Install the service

The unit in `systemd/inkling-squid-pp2.service` is the exact iron service. Its
CUDA UUIDs and paths are machine-specific; edit them if the release is moved.

```sh
mkdir -p ~/.config/systemd/user
cp systemd/inkling-squid-pp2.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user stop inkling-squid.service
systemctl --user disable inkling-squid.service
systemctl --user enable --now inkling-squid-pp2.service
```

## Roll back to the original single-card service

```sh
systemctl --user stop inkling-squid-pp2.service
systemctl --user disable inkling-squid-pp2.service
systemctl --user enable --now inkling-squid.service
```

The original repository and binary remain untouched at:

- `/home/iron/Projects/squid5090`
- `/home/iron/Projects/squid5090/bin/squid5090-3ee093c`
