#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Idempotent per-case staging helper for BenchCAD 2.1 Harbor containers.
# Safe to run on both agent and separate-verifier containers.
set -euo pipefail

# Separate-verifier image marker: skip agent workspace staging.
if [[ -f /opt/benchcad/.is_verifier_image ]]; then
  exit 0
fi

# Already staged in this container.
if [[ -f /work/.benchcad_staged ]]; then
  exit 0
fi

CASE_NAME="${BENCHCAD_CASE:-}"
if [[ -z "${CASE_NAME}" && -f /work/.benchcad_case ]]; then
  CASE_NAME="$(tr -d ' \t\r\n' < /work/.benchcad_case)"
fi

if [[ -z "${CASE_NAME}" ]]; then
  exit 0
fi

SRC="/opt/benchcad-inputs/${CASE_NAME}"
if [[ ! -d "${SRC}" ]]; then
  echo "benchcad-stage-case: case directory not found: ${SRC}" >&2
  exit 1
fi

mkdir -p /work /task
cp -a "${SRC}/." /work/
cp -a "${SRC}/." /task/
rm -f /work/.benchcad_case /task/.benchcad_case

# Match BenchCAD 2.1 read-only /task contract and remove all other cases
# so the agent container only retains inputs for the active case.
chmod -R a-w /task
rm -rf /opt/benchcad-inputs
touch /work/.benchcad_staged
exit 0
