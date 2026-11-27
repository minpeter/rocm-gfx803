#!/bin/bash
# Trim macOS Tahoe headless VM desktop GPU/CPU overhead without affecting iOS Simulator rendering.
# Run inside the macOS guest (as the logged-in user):
#   bash trim-desktop-overhead.sh
set -euo pipefail

# 1. Remove legacy software-encoder stream throttle LaunchAgent (native VA-API HW VideoToolbox
#    encodes at <1 ms/frame and handles 60 fps / 8 Mbps cleanly).
if [ -x "$HOME/.macbox/macbox-guest" ]; then
  "$HOME/.macbox/macbox-guest" stream-settings remove || true
fi

# 2. Switch desktop wallpaper from Tahoe's 4K Aerial video (3840x2160 NV12 NoModifier copies)
#    to a lightweight static solid image via AppKit NSWorkspace (non-fatal if no GUI session yet).
SOLID="/System/Library/Desktop Pictures/Solid Colors/Black.png"
if [ -f "$SOLID" ]; then
  swift -e 'import AppKit
let url = URL(fileURLWithPath: "/System/Library/Desktop Pictures/Solid Colors/Black.png")
for s in NSScreen.screens {
  try NSWorkspace.shared.setDesktopImageURL(url, for: s, options: [:])
}' || echo "WARN: wallpaper switch skipped (no active GUI session)" >&2
fi

# 3. Disable unnecessary macOS desktop animations, Siri, crash reporter dialogs, and background
#    SoftwareUpdate / MobileAsset checks (uses sudo -n so SSH sessions never hang on prompts).
defaults write NSGlobalDomain NSAutomaticWindowAnimationsEnabled -bool false
defaults write NSGlobalDomain NSWindowResizeTime -float 0.001
defaults write com.apple.dock launchanim -bool false
defaults write com.apple.dock expose-animation-duration -float 0.1
defaults write com.apple.finder DisableAllAnimations -bool true
defaults write com.apple.assistant.support "Assistant Enabled" -bool false
defaults write com.apple.Siri StatusMenuVisible -bool false
defaults write com.apple.Siri UserHasDeclinedEnable -bool true
defaults write com.apple.CrashReporter DialogType -string none
sudo -n defaults write "/Library/Application Support/CrashReporter/DiagnosticMessagesHistory.plist" AutoSubmit -bool false 2>/dev/null || true
sudo -n softwareupdate --schedule off 2>/dev/null || true
sudo -n defaults write /Library/Preferences/com.apple.SoftwareUpdate AutomaticCheckEnabled -bool false 2>/dev/null || true
sudo -n defaults write /Library/Preferences/com.apple.SoftwareUpdate CriticalUpdateInstall -bool false 2>/dev/null || true
sudo -n defaults write /Library/Preferences/com.apple.SoftwareUpdate ConfigDataInstall -bool false 2>/dev/null || true

echo "Done. Reboot macOS so WallpaperAerial and update schedulers stay unloaded."
