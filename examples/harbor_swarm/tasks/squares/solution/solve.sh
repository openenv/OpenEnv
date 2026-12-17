#!/bin/bash
for n in 1 2 3 4 5 6; do echo $((n * n)) > "/app/out/$n.txt"; done
