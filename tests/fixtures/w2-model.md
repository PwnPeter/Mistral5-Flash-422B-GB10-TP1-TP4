# Legacy cost model regression fixture

The Opus Wave 2 model fitted to Wave 1, preserved for test_architecture.py.
Its values are arithmetic checks for the old kernels and the legacy pager.
The working memory row uses the Wave 4 planner including both projection allowances.

## 1. Expected result

| | Wave 1, Opus / Astra [M] | TP4 [E] | TP3 [E] | TP2 [E] | TP1 [E] |
|---|---:|---:|---:|---:|---:|
| Decode step, 2 drafts | 36.2 / 36.95 ms | 35.0–36.0 ms | 46.5–47.0 ms | 68–91 ms | 178–396 ms |
| Chat, 1 user, prose | 52.4 / 51.5 | 53–55 | 40–41 | 23–29 | 6–12 |
| Chat, 1 user, code | 51.4 / 52.5 | 54–56 | 41–42 | 23–29 | 6–12 |
| Chat, 1 user, JSON | 79.1 / 77.2 | 79–80 | 60 | 29–41 | 7–15 |
| Raw, 1 user, prose | 55.5 / 54.5 | 56–57 | 42–43 | 24–29 | 6–12 |
| Raw, 1 user, code | 72.3 / 73.6 | 75–76 | 57 | 28–39 | 7–14 |
| Raw, 1 user, JSON | 88.4 / 89.5 | 90–91 | 68–69 | 33–47 | 7–17 |
| Chat, 4 users, prose | 130.9 / 121.3 | **126–136** | 95–102 | 35–66 | 7–17 |
| Chat, 4 users, code | 125.3 / 120.1 | 123–135 | 92–101 | 35–65 | 7–17 |
| Raw, 4 users, prose | 136.2 / 135.8 | 137–142 | 103–107 | 37–69 | 7–18 |
| Raw, 4 users, code | 168.0 / 184.5 | **178–180** | 133–134 | 41–82 | 8–20 |
| Prefill, 6.5K tokens | 2,965 / 3,100 | 3,250–3,550 | 2,400–2,600 | 1,050–1,250 | 300–320 |
| Prefill, 25.6K tokens | 3,176 / 3,269 | **3,450–3,900** | 2,600–2,850 | 1,550–1,850 | 560–650 |
| Prefill, 51.2K tokens | 3,120 / 3,131 | 3,350–4,000 | 2,550–2,950 | 1,550–1,900 | 580–670 |
| Prefill, 96.7K tokens | about 2,780 / 2,840 | 3,000–3,800 | 2,300–2,800 | 1,500–1,850 | 590–700 |
| Prompt of 97K, answer of 512 | 44 / 43 s | **34–42 s** | 46–54 s | 69–85 s | 180–245 s |
| Four of those at once | 158 / 155 s | **120–149 s** | 161–193 s | 244–326 s | – |
| Key/value cache, tokens | 1.98M | 1.98M | 0.47M | 0.42M | 0.14M |
| Experts in memory | all | all | all | 344 of 512 | 138 of 512 |
| Memory left free | 24 / 23 GiB | 23 GiB | 15 GiB | 12 GiB | 12 GiB |


### 1.1 Against the targets

| Target for four Sparks | Expected | On paper |
|---|---|---|
| Prefill 3,400 to 3,800 tokens/s | 3,450–3,900 at 25.6K | met; at 6.5K only by the high end |
| Prefill ≥ 2,800 tokens/s at 100K | 3,000–3,800 | met |
| Step ≤ 33.5 ms | 35.0–36.0 ms | **missed** |
| Chat, 1 user ≥ 60 | 53–55 with prose, 79–80 with JSON | **missed**, but for JSON |
| Chat, 4 users ≥ 145 | 126–136 | **missed** |
| Raw, 4 users ≥ 200 | 178–180 with code | **missed** |
Estimated transfer time at 237 GB/s was 34.7 ms.

### 2.1 New since Wave 1

| | What it does | Worth |
|---|---|---|
| **Prompts in two halves** (0304) | one half computes while the other's sums are on the wire. Wave 1 had it, and it crashed | 8 to 17% of TP4's prefill [E] |
| **b12x's index for long prompts** (0313) | finds the 2,048 best earlier tokens with a quarter of the multiplications | 5% at 25K tokens, 17% at 97K [E], if its trial passes |
| **An MoE routes during a sum** (0311) | Astra's overlap, for the prompts that are not cut in two | live, Astra's engine read prompts 0.4 to 4.5% faster than mine [M] |
| **Prefix-cache states inside a step** (0307) | a prompt no longer ends with a step of its own for the prefix cache | 35 to 45 ms of every prompt [E] |
| **All drafts in one CUDA graph** (0308) | their attention metadata is updated in place, not built anew by the CPU | 0.3 to 1 ms of a step [E] |
| **One to three drafts, by what they cost** (0314) | every depth is timed as it is used; Wave 1 had 2 or 3, and on three Sparks always 3 | up to 7% for four users who write prose [E] |


### 4.1 What a Spark reads

| Weights | How many in all | TP4 | TP3 | TP2 | TP1 |
|---|---|---:|---:|---:|---:|
| GDP projections | 40 layers × 33,280 × 5,632 | 1.933 | 2.706 | 3.866 | 7.732 |
| Shared experts | 36 × 2 × 7,168 × 5,632 | 0.749 | 1.017 | 1.499 | 2.997 |
| Latent projections | 36 × 2 × 1,536 × 5,632; the first half is on every Spark | 0.401 | 0.428 | 0.482 | 0.642 |
| Attention projections | 12 × (2 × 8,192 + 512) × 5,632; the 512 are on every Spark | 0.321 | 0.428 | 0.607 | 1.178 |
| Dense layers | 4 × 2 × 22,528 × 5,632 | 0.262 | 0.351 | 0.523 | 1.047 |
| Output head | 262,144 × 5,632, BF12 | 0.554 | 0.739 | 1.108 | 2.217 |
| Expert router | 36 × 512 × 5,632, BF16, on every Spark | 0.208 | 0.208 | 0.208 | 0.208 |
| Sparse-attention index | 12 × 1,160 × 5,632, BF16, on every Spark | 0.157 | 0.157 | 0.157 | 0.157 |
| GDP step sizes, decays, convolutions | 40 × (160 × 5,632 + 4 × 28,160), BF16 | 0.020 | 0.028 | 0.041 | 0.081 |
| **All that is read once** | | **4.605** | **6.062** | **8.490** | **16.258** |
| **Experts, for each token verified** | 36 × 10 × 2 × 1,536 × 7,168, MXFP4 | **1.053** | **1.429** | **2.106** | **4.211** |
| **One pass of the draft model** | its attention, MoE and 2-bit head | **0.228** | **0.297** | **0.426** | **0.821** |


### 4.2 From bytes to milliseconds

| | TP4 | TP3 | TP2 | TP1 |
|---|---:|---:|---:|---:|
| Read with 2 drafts | 8.22 GB | 10.94 GB | 15.66 GB | 30.53 GB |
| Half of the collectives, 2 drafts | 1.40 ms | 1.30 ms | 0.85 ms | 0.00 ms |
| Step for one user, 1 draft | 30.5 ms | 40.0 ms | 56.1 ms | 107.6 ms |
| **Step for one user, 2 drafts** | **36.1 ms** | **47.5 ms** | **66.9 ms** | **128.8 ms** |
| Step for one user, 3 drafts | 41.6 ms | 54.9 ms | 77.7 ms | 150.1 ms |
| Step for four users, 1 draft | 48.5 ms | 64.3 ms | 91.7 ms | 178.2 ms |
| Step for four users, 2 drafts | 60.3 ms | 80.1 ms | 114.8 ms | 224.1 ms |
| Step for four users, 3 drafts | 70.9 ms | 94.5 ms | – | – |
A step reads the experts of 5.8, 8.0 or 10.0 tokens.

### 5.1 What a prompt token takes

| | TP4 | TP3 | TP2 | TP1 |
|---|---:|---:|---:|---:|
| Multiplications, without the index | 5.54 | 7.47 | 10.73 | 21.11 |
| Computing | 218 µs | 304 µs | 423 µs | 832 µs |
| Sums over the cables | 79 µs | 96 µs | 53 µs | – |
| Absent experts from the drive, at 25.6K tokens | – | – | 276 µs | 1227 µs |
| Index at 25.6K tokens, DeepGEMM | 17 µs | 17 µs | 17 µs | 17 µs |
| The same, b12x | 4 µs | 4 µs | 4 µs | 4 µs |
| Index at 97K tokens, DeepGEMM | 66 µs | 66 µs | 66 µs | 66 µs |
| The same at 97K, b12x | 14 µs | 14 µs | 14 µs | 14 µs |
Baseline throughput was 25.4 × 10¹² multiplications per second.

### 7.1 Silent units

| | In the model | With silent units | On each Spark | More |
|---|---:|---:|---:|---:|
| Attention heads | 32 | 33 | 11 | 3.12% |
| GDP heads | 40 | 42 | 14 | 5.00% |
| Neurons of a dense layer | 22,528 | 22,656 | 7,552 | 0.57% |
| Neurons of an expert, routed or shared | 7,168 | 7,296 | 2,432 | 1.79% |
| Tokens of the vocabulary | 262,144 | 262,272 | 87,424 | 0.05% |
A step reads 2.3% more due to the silent units.

### 7.3 Against the alternatives

| | Neurons split (built) | Whole experts on one Spark each (EP3) | Whole layers on one Spark each (PP3) |
|---|---:|---:|---:|
| Step, 1 user, 2 drafts | **47.5 ms** | 52.0 ms | 128.8 ms |
| Chat, 1 user, prose, 2 drafts | **40** | 36 | 15 |
| Chat, 4 users, prose, 2 drafts | **94** | 87 | 44 |
Expected overload was 27% and 48%.

### 8.3 What the share in memory means

| | | | | |
|---|---:|---:|---:|---:|
| **TP2, in memory** | 98% | 95% | 92% | 90% |
| TP2, step with 1 draft | 57 ms | 60 ms | 65 ms | 70 ms |
| TP2, step with 2 drafts | 68 ms | 72 ms | 80 ms | 88 ms |
| TP2, chat prose, 1 user | 28 | 27 | 25 | 23 |
| TP2, chat prose, 4 users | 69 | 60 | 48 | 41 |
| **TP2 over NFS, in memory** | 98% | 95% | 92% | 90% |
| TP2 over NFS, step with 1 draft | 78 ms | 116 ms | 158 ms | 187 ms |
| TP2 over NFS, step with 2 drafts | 97 ms | 152 ms | 215 ms | 258 ms |
| TP2 over NFS, chat prose, 1 user | 21 | 14 | 10 | 9 |
| TP2 over NFS, chat prose, 4 users | 41 | 22 | 14 | 12 |
| **TP1, in memory** | 90% | 80% | 70% | 60% |
| TP1, step with 1 draft | 133 ms | 192 ms | 261 ms | 334 ms |
| TP1, step with 2 drafts | 168 ms | 260 ms | 364 ms | 470 ms |
| TP1, chat prose, 1 user | 12 | 8 | 6 | 5 |
| TP1, chat prose, 4 users | 21 | 12 | 8 | 6 |
TP2: 89 to 96%, TP1: 67 to 84%.
