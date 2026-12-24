# Benchmark results

How much real CUDA code CudaPort handles, measured on GitHub's Macs with [`benchmark/run.py`](benchmark/run.py).
Every result is listed, including the bad ones.

**Real programs** are the 578 CUDA programs of [HeCBench](https://github.com/ORNL/HeCBench), unchanged, at a fixed version.
**Random programs** are generated: each compares thousands of GPU answers with the CPU's, bit by bit.

## Progress

| Date | Version | Random programs right | Real programs that build | Pass their own check | Finish, but have no check |
| --- | --- | --- | --- | --- | --- |
| 2026-12-24 | [`d8540aa`](https://github.com/yuhengc01/CudaPort/commit/d8540aa) | 199 of 200 | 184 of 578 | 27 | 14 |

## What happened to all 578 programs

| Result | `d8540aa` |
| --- | --- |
| Gave the right answers, by the program's own check | 27 |
| Finished, but the program does not check itself | 14 |
| Reported something wrong | 12 |
| Crashed or stopped with an error | 8 |
| The GPU reported an error | 4 |
| Stopped after 20 seconds | 79 |
| Stopped for using more than 3 GB | 21 |
| Needs a data file that is not included | 19 |
| Does not build yet | 394 |

## How to read this

- These are virtual Macs with a slow GPU, and the programs were written for large NVIDIA cards. "Stopped after 20 seconds"
  says nothing about whether the answers would have been right.
- Virtual Macs cannot share memory between the CPU and the GPU, so programs that need this fail there. Real Macs can.
- In the run of `d8540aa` the GPU of one Mac stopped working partway. Some of the 12 programs that reported something wrong
  ran after that, so they had no GPU. They will be tested again.

## Run it yourself

```bash
benchmark/run.py random --count 20
benchmark/run.py real nn bitonic-sort
```
