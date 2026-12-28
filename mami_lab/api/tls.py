"""A self-made HTTPS certificate for this computer. Browsers give a page the camera only over HTTPS, so a phone can be
used as a camera only with one. It stays on this computer (<data>/tls) and the phone asks once whether to accept it.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from mami_lab.config import paths

DAYS = 800  # iOS refuses certificates that are valid for more than 825 days
RENEW_S = 14 * 86400

_CONF = """[req]
distinguished_name = dn
x509_extensions = ext
prompt = no
[dn]
CN = {host}
O = MAMI Lab
[ext]
basicConstraints = critical,CA:FALSE
keyUsage = critical,digitalSignature,keyEncipherment
extendedKeyUsage = serverAuth
subjectAltName = DNS:{host},DNS:localhost,IP:127.0.0.1
"""


def ensure_certificate(host: str) -> tuple[Path, Path]:
    """(certificate, key) for `host`, made or renewed when needed. Raises RuntimeError when that is not possible."""
    openssl = shutil.which("openssl")
    if openssl is None:
        raise RuntimeError("openssl not found")
    d = paths.tls_dir()
    crt, key, conf = d / "mami-lab.crt", d / "mami-lab.key", d / "mami-lab.cnf"
    want = _CONF.format(host=host)
    if crt.exists() and key.exists() and conf.exists() and conf.read_text() == want:
        check = [openssl, "x509", "-checkend", str(RENEW_S), "-noout", "-in", str(crt)]
        if subprocess.run(check, capture_output=True).returncode == 0:
            return crt, key
    d.mkdir(parents=True, exist_ok=True, mode=0o700)
    key.unlink(missing_ok=True)
    key.touch(mode=0o600)  # before openssl writes to it, so that the key is never readable by others
    conf.write_text(want)
    # RSA: macOS' openssl writes elliptic curve keys in a form that Safari and curl refuse
    make = [openssl, "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-sha256"]
    make += ["-days", str(DAYS), "-config", str(conf), "-keyout", str(key), "-out", str(crt)]
    r = subprocess.run(make, capture_output=True, text=True)
    if r.returncode != 0:
        conf.unlink(missing_ok=True)
        raise RuntimeError(f"openssl: {r.stderr.strip()[-300:]}")
    key.chmod(0o600)
    return crt, key
