# CoopUQ under communication conditions: OOD, 3 trials

Mean over trials ± standard deviation over trials. Each trial: 8 episodes x 600 steps in each of the 9 OOD environments (unseen layouts, denser crowds, faster pedestrians; families weighted equally). Forecast metrics against the simulator's occupancy.

Generated with `cosim/colab/aggregate_trials.py` and `cosim/colab/plot_trials.py` (feature deadline 100 ms, ns-3 RLC buffer capped at 8 MiB). ns-3 radio and throughput statistics are from trials 2 and 3 only; trial 1 ran before link-level logging was added.

## Figures

![Success and collision rates](figures/ood_trials/outcomes.png)

![ns-3 n78 link statistics](figures/ood_trials/network.png)

![Forecast SSIM, ego and all-robot lidar maps](figures/ood_trials/forecast.png)

## Tables

| robots | condition | trials | robot episodes / trial | SR ↑ | CR obstacle ↓ | CR human ↓ | CR robot ↓ | TR ↓ | WMSE@1 ↓ | SSIM@1 ↑ | WMSE@5 ↓ | SSIM@5 ↑ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 | Perfect | 1,2,3 | 1121 ± 25 | 0.842 ± 0.012 | 0.042 ± 0.005 | 0.099 ± 0.009 | 0.004 ± 0.003 | 0.014 ± 0.003 | 0.377 ± 0.000 | 0.190 ± 0.001 | 0.402 ± 0.000 | 0.148 ± 0.002 |
| 3 | Fixed 150 ms | 1,2,3 | 1122 ± 18 | 0.782 ± 0.013 | 0.066 ± 0.003 | 0.134 ± 0.011 | 0.006 ± 0.002 | 0.012 ± 0.001 | 0.380 ± 0.000 | 0.187 ± 0.001 | 0.403 ± 0.001 | 0.148 ± 0.002 |
| 3 | ns-3 n78 | 1,2,3 | 1114 ± 25 | 0.784 ± 0.007 | 0.063 ± 0.003 | 0.133 ± 0.005 | 0.007 ± 0.003 | 0.013 ± 0.005 | 0.381 ± 0.000 | 0.186 ± 0.000 | 0.404 ± 0.000 | 0.146 ± 0.001 |
| 5 | Perfect | 1,2,3 | 1776 ± 12 | 0.807 ± 0.009 | 0.046 ± 0.002 | 0.118 ± 0.007 | 0.015 ± 0.002 | 0.014 ± 0.002 | 0.370 ± 0.000 | 0.200 ± 0.001 | 0.402 ± 0.001 | 0.144 ± 0.001 |
| 5 | Fixed 150 ms | 1,2,3 | 1709 ± 25 | 0.739 ± 0.003 | 0.069 ± 0.005 | 0.158 ± 0.007 | 0.023 ± 0.004 | 0.011 ± 0.002 | 0.375 ± 0.001 | 0.197 ± 0.001 | 0.403 ± 0.000 | 0.146 ± 0.001 |
| 5 | ns-3 n78 | 1,2,3 | 1939 ± 23 | 0.822 ± 0.008 | 0.056 ± 0.006 | 0.091 ± 0.010 | 0.020 ± 0.005 | 0.011 ± 0.002 | 0.398 ± 0.000 | 0.146 ± 0.001 | 0.419 ± 0.000 | 0.117 ± 0.001 |
| 10 | Perfect | 1,2,3 | 3103 ± 72 | 0.769 ± 0.016 | 0.046 ± 0.002 | 0.136 ± 0.013 | 0.034 ± 0.001 | 0.016 ± 0.003 | 0.351 ± 0.001 | 0.235 ± 0.002 | 0.398 ± 0.001 | 0.147 ± 0.001 |
| 10 | Fixed 150 ms | 1,2,3 | 2945 ± 30 | 0.582 ± 0.011 | 0.104 ± 0.004 | 0.215 ± 0.006 | 0.072 ± 0.004 | 0.027 ± 0.002 | 0.362 ± 0.001 | 0.220 ± 0.003 | 0.400 ± 0.001 | 0.147 ± 0.004 |
| 10 | ns-3 n78 | 1,2,3 | 4101 ± 55 | 0.763 ± 0.010 | 0.078 ± 0.000 | 0.105 ± 0.004 | 0.047 ± 0.007 | 0.006 ± 0.001 | 0.403 ± 0.000 | 0.130 ± 0.001 | 0.427 ± 0.000 | 0.096 ± 0.001 |

## Forecasts against LiDAR occupancy

| robots | condition | ego WMSE@1 | ego SSIM@1 | all-robot WMSE@1 | all-robot SSIM@1 |
|---|---|---|---|---|---|
| 3 | Perfect | 0.109 ± 0.000 | 0.700 ± 0.004 | 0.129 ± 0.001 | 0.752 ± 0.002 |
| 3 | Fixed 150 ms | 0.108 ± 0.001 | 0.702 ± 0.004 | 0.134 ± 0.002 | 0.742 ± 0.003 |
| 3 | ns-3 n78 | 0.108 ± 0.001 | 0.701 ± 0.001 | 0.135 ± 0.001 | 0.740 ± 0.002 |
| 5 | Perfect | 0.120 ± 0.001 | 0.630 ± 0.002 | 0.151 ± 0.000 | 0.714 ± 0.001 |
| 5 | Fixed 150 ms | 0.118 ± 0.000 | 0.632 ± 0.001 | 0.159 ± 0.000 | 0.697 ± 0.001 |
| 5 | ns-3 n78 | 0.107 ± 0.000 | 0.761 ± 0.001 | 0.214 ± 0.001 | 0.607 ± 0.003 |
| 10 | Perfect | 0.132 ± 0.001 | 0.520 ± 0.003 | 0.179 ± 0.001 | 0.656 ± 0.002 |
| 10 | Fixed 150 ms | 0.131 ± 0.001 | 0.517 ± 0.001 | 0.190 ± 0.001 | 0.636 ± 0.002 |
| 10 | ns-3 n78 | 0.122 ± 0.000 | 0.730 ± 0.000 | 0.276 ± 0.000 | 0.463 ± 0.001 |

## Feature exchange: freshness and end-to-end latency

End-to-end latency: from the sending robot's socket through the gNB relay to the receiving robot, delivered messages only (chunk percentiles, step-weighted). Delivery ratio: delivered / (messages x receivers).

| robots | condition | fresh | stale | dropped | delivery ratio | ≤100 ms | ≤200 ms | latency mean (ms) | p50 | p90 | p99 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 | Fixed 150 ms | 0.000 ± 0.000 | 0.981 ± 0.000 | 0.019 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 150 ± 0 | 150 ± 0 | 150 ± 0 | 150 ± 0 |
| 3 | ns-3 n78 | 0.002 ± 0.004 | 0.979 ± 0.004 | 0.019 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 115 ± 0 | 118 ± 0 | 118 ± 0 | 121 ± 3 |
| 5 | Fixed 150 ms | 0.000 ± 0.000 | 0.983 ± 0.000 | 0.017 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 150 ± 0 | 150 ± 0 | 150 ± 0 | 150 ± 0 |
| 5 | ns-3 n78 | 0.000 ± 0.000 | 0.002 ± 0.000 | 0.998 ± 0.000 | 0.013 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 888 ± 0 | 885 ± 2 | 1403 ± 5 | 1413 ± 6 |
| 10 | Fixed 150 ms | 0.000 ± 0.000 | 0.985 ± 0.000 | 0.015 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 150 ± 0 | 150 ± 0 | 150 ± 0 | 150 ± 0 |
| 10 | ns-3 n78 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 0.003 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 2481 ± 1 | 2480 ± 0 | 3243 ± 0 | 3251 ± 6 |

## ns-3: throughput and radio

Offered / delivered: feature messages (application layer, all receivers). UL / DL: UDP bytes received at the gNB relay / at the robots per second (per cell); UL bytes lost: share of the sent bytes (incl. 24-byte fragment headers) that never reached the gNB (dropped at the capped RLC buffer). Grid: PRB x symbol share in use.

| robots | condition | offered (Mbit/s) | delivered (Mbit/s) | UL cell (Mbit/s) | DL cell (Mbit/s) | UL / robot | DL / robot | UL BLER | DL BLER | UL MCS | DL MCS | UL bytes lost | UL grid | DL grid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 | ns-3 n78 | 126 ± 0 | 126 ± 0 | 64 ± 0 | 128 ± 0 | 21.4 ± 0.0 | 42.7 ± 0.0 | 0.000 ± 0.000 | 0.000 ± 0.000 | 28.0 ± 0.0 | 28.0 ± 0.0 | 0.000 ± 0.000 | 41.9% ± 0.2% | 41.2% ± 0.1% |
| 5 | ns-3 n78 | 420 ± 0 | 6 ± 0 | 107 ± 0 | 244 ± 1 | 21.4 ± 0.0 | 48.7 ± 0.2 | 0.000 ± 0.000 | 0.000 ± 0.000 | 28.0 ± 0.0 | 28.0 ± 0.0 | 0.000 ± 0.000 | 64.9% ± 0.7% | 73.6% ± 0.3% |
| 10 | ns-3 n78 | 1889 ± 0 | 6 ± 0 | 155 ± 0 | 224 ± 0 | 15.5 ± 0.0 | 22.4 ± 0.0 | 0.000 ± 0.000 | 0.000 ± 0.000 | 28.0 ± 0.0 | 28.0 ± 0.0 | 0.275 ± 0.000 | 88.4% ± 0.0% | 69.6% ± 0.0% |
