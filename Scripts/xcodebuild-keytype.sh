#!/usr/bin/env bash
set -euo pipefail

# KeyType pins its Swift packages in Package.resolved. Xcode's fresh-checkout
# fingerprint prompts cannot be answered by non-interactive builds, so pass the
# documented command-line opt-outs explicitly at this repository boundary.
exec xcodebuild \
  -onlyUsePackageVersionsFromResolvedFile \
  -skipPackagePluginValidation \
  -skipMacroValidation \
  "$@"
