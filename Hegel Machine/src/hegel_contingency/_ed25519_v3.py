"""RFC 8032 §5.1 Ed25519 for Stream D receipts.

Prefer cryptography. The stdlib fallback supports offline HPC workers. Python
integer arithmetic is variable-time, so isolate signing from untrusted tenants.
"""
from functools import lru_cache
from hashlib import sha512

try:
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ed25519 as _backend
except ImportError:
    _backend = None

_P = 2**255 - 19
_L = 2**252 + 27742317777372353535851937790883648493
_D = -121665 * pow(121666, -1, _P) % _P
_I = pow(2, (_P - 1) // 4, _P)
_IDENTITY = (0, 1, 1, 0)


def _add(left, right):
    # Complete addition in extended Edwards coordinates (RFC 8032 §5.1.4).
    x, y, z, t = left
    u, v, w, s = right
    a, b = (y - x) * (v - u), (y + x) * (v + u)
    c, d = 2 * _D * t * s % _P, 2 * z * w
    e, f, g, h = b - a, d - c, d + c, b + a
    return e * f % _P, g * h % _P, f * g % _P, e * h % _P


def _mul(n, point):
    result = _IDENTITY
    while n:
        if n & 1:
            result = _add(result, point)
        point = _add(point, point)
        n >>= 1
    return result


def _encode(point):
    x, y, z, _ = point
    inv = pow(z, -1, _P)
    return ((y * inv % _P) | ((x * inv % _P & 1) << 255)).to_bytes(32, "little")


def _decode(encoded):
    sign, y = divmod(int.from_bytes(encoded, "little"), 2**255)
    if y >= _P:
        return None
    xx = (y*y - 1) * pow(_D*y*y + 1, -1, _P) % _P
    x = pow(xx, (_P + 3) // 8, _P)
    if x*x % _P != xx:
        x = x * _I % _P
    if x*x % _P != xx or (x == 0 and sign):
        return None
    if x & 1 != sign:
        x = _P - x
    return x, y, 1, x * y % _P


_BASE = _decode(b"\x58" + b"\x66" * 31)


@lru_cache(maxsize=16)
def _public_point(key):
    point = _decode(key)
    if point is None or point == _IDENTITY:
        return None
    x, y, z, _ = _mul(_L, point)
    return point if x == 0 and y == z else None


def ed25519_valid_public_key(public_key: bytes) -> bool:
    """Require a canonical, nonidentity point in the base point subgroup."""
    return (isinstance(public_key, bytes) and len(public_key) == 32
            and _public_point(public_key) is not None)


def _expand(seed):
    if not isinstance(seed, bytes) or len(seed) != 32:
        raise ValueError("Ed25519 requires a 32-byte seed")
    if _backend is not None:
        return _backend.Ed25519PrivateKey.from_private_bytes(seed)
    hashed = sha512(seed).digest()
    scalar = (int.from_bytes(hashed[:32], "little") & (2**254 - 8)) | 2**254
    return scalar, hashed[32:], _encode(_mul(scalar, _BASE))


def ed25519_public_key_from_seed(seed: bytes) -> bytes:
    key = _expand(seed)
    if _backend is not None:
        return key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    return key[2]


def _hash_scalar(data):
    return int.from_bytes(sha512(data).digest(), "little") % _L


def ed25519_sign(seed: bytes, message: bytes) -> bytes:
    key = _expand(seed)
    if _backend is not None:
        return key.sign(message)
    scalar, prefix, public = key
    r = _hash_scalar(prefix + message)
    encoded_r = _encode(_mul(r, _BASE))
    k = _hash_scalar(encoded_r + public + message)
    return encoded_r + ((r + k * scalar) % _L).to_bytes(32, "little")


def ed25519_verify(public_key: bytes, message: bytes, signature: bytes) -> bool:
    if (not isinstance(message, bytes) or not isinstance(signature, bytes)
            or len(signature) != 64 or not ed25519_valid_public_key(public_key)):
        return False
    s = int.from_bytes(signature[32:], "little")
    if s >= _L:
        return False
    if _backend is not None:
        try:
            _backend.Ed25519PublicKey.from_public_bytes(public_key).verify(signature, message)
            return True
        except (InvalidSignature, ValueError):
            return False
    # Compare the canonical encoding of [S]B - [k]A to R (§5.1.7).
    k = _hash_scalar(signature[:32] + public_key + message)
    expected = _add(_mul(s, _BASE), _mul((-k) % _L, _public_point(public_key)))
    return _encode(expected) == signature[:32]
