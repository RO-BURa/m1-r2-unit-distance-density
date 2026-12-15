#!/bin/sh
# builds the two small C libraries used by the LP solver (not needed for verify_m1.py)
set -e
cd "$(dirname "$0")"
gcc -O3 -march=native -fopenmp -shared -fPIC price.c -o libprice.so
gcc -O3 -march=native -fopenmp -shared -fPIC wcols.c -o libwcols.so
echo built
