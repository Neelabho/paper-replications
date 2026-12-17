#!/bin/bash
# Double-click this in Finder. It opens Terminal and runs setup.sh.
cd "$(dirname "$0")"
bash setup.sh
status=$?
echo
if [ $status -eq 0 ]; then echo "All done. You can close this window."; else echo "Setup stopped with an error (code $status). Copy the text above and send it to Claude."; fi
read -n 1 -s -r -p "Press any key to close..."
