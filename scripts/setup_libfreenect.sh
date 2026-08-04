#!/usr/bin/env bash

set -euo pipefail

if [[ "${EUID}" -eq 0 ]]; then
  echo "Run this script as your normal user, not as root. It will call sudo when needed." >&2
  exit 1
fi

echo "Installing Kinect userspace packages..."
sudo apt-get update
sudo apt-get install -y libfreenect-bin libfreenect-dev v4l-utils

echo "Blacklisting the generic gspca Kinect kernel module..."
sudo tee /etc/modprobe.d/blacklist-gspca-kinect.conf >/dev/null <<'EOF'
blacklist gspca_kinect
EOF

echo "Unloading the currently bound gspca Kinect modules..."
sudo modprobe -r gspca_kinect gspca_main || true

echo "Reloading module metadata and udev rules..."
sudo depmod -a
sudo udevadm control --reload-rules
sudo udevadm trigger

echo
echo "Setup complete. Next steps:"
echo "1. Unplug and reconnect the Kinect power/USB adapter."
echo "2. Run: freenect-glview"
echo "3. If permissions fail, install libfreenect udev rules or reboot once."
