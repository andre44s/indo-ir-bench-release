#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

export JAVA_HOME="$PWD/env/lib/jvm"
export JVM_PATH="$JAVA_HOME/lib/server/libjvm.so"
export PATH="$JAVA_HOME/bin:$PATH"

env/bin/python eval/run_all.py "$@"
