#!/usr/bin/env bash
# Installs the application on the connected tablet and copies the models and input tensors
# prepared by experiments/e6_prepare_tablet.py. Afterwards, on the tablet: enable airplane mode,
# disconnect the charger and press the button. With "pull", brings the results back.
#
#   ./run_on_tablet.sh          install and copy
#   ./run_on_tablet.sh pull     copy tablet_runs_*.csv to the work folder
#
# Needs adb and the Android SDK (ANDROID_HOME), and a JDK between 17 and 21 (JAVA_HOME).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
work="${FIGURINES_WORK:-$here/../../work}/tablet"
target=/sdcard/Android/data/mx.ipn.escom.benchfig/files

if [ "${1:-}" = pull ]; then
  for f in $(adb shell "ls $target" | tr -d '\r' | grep '^tablet_runs_.*\.csv$'); do adb pull "$target/$f" "$work/"; done
  exit
fi
(cd "$here/app" && gradle :app:installDebug)          # Gradle 8.7
adb shell mkdir -p "$target/models" "$target/inputs"
adb push "$work/models/." "$target/models/"
adb push "$work/inputs/." "$target/inputs/"
