#!/bin/bash
set -eu
export PYTHONPATH="$PWD/work/qt" QT_QPA_PLATFORM=offscreen LD_LIBRARY_PATH="$PWD/work/qtlib/usr/lib/x86_64-linux-gnu"
export FONTCONFIG_FILE="$PWD/work/qtlib/fonts.conf" XDG_RUNTIME_DIR="$PWD/work/qtlib/xdg"
if [[ ${1:-} == install ]];then
  uv pip install --target work/qt PySide6-Essentials==6.12.1
  mkdir -p work/qtlib/xdg
  cd work/qtlib
  apt-get download libgl1 libglx0 libglvnd0 libegl1 libxkbcommon0 libfontconfig1 fonts-dejavu-core libx11-6 libxcb1 libxau6 libxdmcp6
  for f in *.deb; do dpkg-deb -x "$f" .; done
  echo "<fontconfig><dir>$PWD/usr/share/fonts</dir><cachedir>$PWD/fonts</cachedir></fontconfig>" > fonts.conf
  sha256sum *.deb > sums
  exit
fi
exec python "$@"
