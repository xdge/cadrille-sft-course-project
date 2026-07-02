#!/bin/bash
XROOT="$HOME/cadrille/.xvfb/root"
export PATH="$XROOT/usr/bin:$PATH"
export LD_LIBRARY_PATH="$XROOT/usr/lib/x86_64-linux-gnu:$XROOT/usr/lib:${LD_LIBRARY_PATH}"
export LIBGL_DRIVERS_PATH="$XROOT/usr/lib/x86_64-linux-gnu/dri"
export LIBGL_ALWAYS_SOFTWARE=1
export XKB_CONFIG_ROOT="$XROOT/usr/share/X11/xkb"
export DISPLAY=:99
if ! pgrep -f "Xvfb :99" >/dev/null 2>&1; then
  LD_PRELOAD="$XROOT/xkbshim.so" XKBCOMP_REAL="$XROOT/xkbcomp_wrap.sh" \
    "$XROOT/usr/bin/Xvfb" :99 -screen 0 1024x768x24 +extension GLX +render -nolisten tcp \
    -xkbdir "$XROOT/usr/share/X11/xkb" >/tmp/xvfb.log 2>&1 &
  sleep 4
fi
exec "$@"
