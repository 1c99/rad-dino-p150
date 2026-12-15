"""In every bash block of SERVING.md that starts a server and runs a client, the server --port equals the client --url port.

    python3 packaging/check_serving_ports.py      # prints CONSISTENT, exit 0
"""
import re
import sys
from pathlib import Path

text = (Path(__file__).resolve().parents[1] / "SERVING.md").read_text()
bad = 0
for i, block in enumerate(re.findall(r"```bash\n(.*?)```", text, re.S)):
    server = set(re.findall(r"--port (\d+)", block))
    client = set(re.findall(r"--url https?://[\w.]+:(\d+)", block))
    if server and client and server != client:
        print(f"MISMATCH bash block {i}: server {sorted(server)} client {sorted(client)}")
        bad += 1
print("CONSISTENT" if not bad else f"{bad} mismatched block(s)")
sys.exit(1 if bad else 0)
