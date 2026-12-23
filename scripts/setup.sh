#!/bin/bash
# fetch the upstream code (not redistributed here) and add the microgravity layer
set -e; cd "$(dirname "$0")/.."
[ -d repo ] || { git clone https://github.com/Garfield-kh/TinyAstral repo; git -C repo checkout -q 8ed991a; git -C repo apply ../patches/tinyastral.patch; }
cp microg/*.py repo/harness/adapters/
[ -d guava ] || { git clone --recurse-submodules https://github.com/hdacnw/guava-release guava; git -C guava checkout -q 8eeed90; git -C guava submodule update --init --recursive; }
echo "next: put the planner weights in weights/4b and the SAM3 checkpoint in weights/sam3.pt (see README)"
