# SPDX-License-Identifier: Apache-2.0
"""Mistral 5 Flash on one to four DGX Sparks without a switch: the launcher, and what the vLLM patches call into."""

# MiB per rank, after crediting any released GDP weights.
STRANDS_CAP_MIB = 5632
