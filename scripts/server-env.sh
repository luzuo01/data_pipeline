#!/usr/bin/env bash
# Source this file in the lab shell before starting the API, worker or package client.
export GENIE_PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$GENIE_PROJECT_ROOT/.venv/bin:$PATH"
export DOCKER_HOST="${DOCKER_HOST:-unix:///data/by/genie_sim/dockerhub-sidebuild-20261119/docker.sock}"
