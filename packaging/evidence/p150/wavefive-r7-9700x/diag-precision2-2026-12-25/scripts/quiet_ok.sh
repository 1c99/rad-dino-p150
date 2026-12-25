#!/bin/bash
# Exit 0 only when no quiet window is active: the marker is gone, or 16:00 KST has passed (lead, 2026-12-25).
[ ! -f "$HOME/jobs/QUIET_WINDOW" ] && exit 0
[ "$(date +%s)" -ge "$(date -d "16:00" +%s)" ] && exit 0
echo "quiet window active ($(date +%T)); not starting" >&2
exit 1
