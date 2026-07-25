#!/bin/sh
# Sincronizza gli header del core C++ dalla fonte di verita'
# (CPP/persistence_15/_persistence) verso questo package Python.
# Il package R ha la sua copia in R/persistence/src/.
set -e
SRC="$(dirname "$0")/../../CPP/persistence_15/_persistence"
DST="$(dirname "$0")/src/cpp"
cp "$SRC"/*.h "$DST"/
echo "Core headers synced from $SRC"
