"""Ed25519 interoperability for the dependency-free Stream D worker."""
import unittest
from unittest.mock import patch

from hegel_contingency import _ed25519_v3 as ed

try:
    from cryptography.hazmat.primitives.asymmetric import ed25519
except ImportError:
    ed25519 = None

_BACKENDS = (None, ed25519) if ed25519 is not None else (None,)


# Seed, message, public key and signature from RFC 8032 §7.1, tests 1–3.
# https://www.rfc-editor.org/rfc/rfc8032.html#section-7.1
_VECTORS = (
    ("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60", "",
     "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
     "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
     "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"),
    ("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb", "72",
     "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c",
     "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da"
     "085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00"),
    ("c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7", "af82",
     "fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025",
     "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac"
     "18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a"),
)


class Ed25519V3Test(unittest.TestCase):
    def test_rfc_8032_vectors(self):
        for backend in _BACKENDS:
            for i, vector in enumerate(_VECTORS):
                seed, message, key, sig = map(bytes.fromhex, vector)
                with self.subTest(i=i, backend=backend), patch.object(ed, "_backend", backend):
                    self.assertEqual(ed.ed25519_public_key_from_seed(seed), key)
                    self.assertEqual(ed.ed25519_sign(seed, message), sig)
                    self.assertTrue(ed.ed25519_verify(key, message, sig))
                    self.assertFalse(ed.ed25519_verify(key, message + b"!", sig))

    def test_cross_sign_and_verify(self):
        self.assertIs(ed._backend, ed25519)
        seed = bytes(range(32))
        for message in (seed, bytes(range(256)) * 8):
            key = ed.ed25519_public_key_from_seed(seed)
            sig = ed.ed25519_sign(seed, message)
            with patch.object(ed, "_backend", None):
                fallback_key = ed.ed25519_public_key_from_seed(seed)
                fallback_sig = ed.ed25519_sign(seed, message)
                self.assertTrue(ed.ed25519_verify(key, message, sig))
            self.assertEqual((key, sig), (fallback_key, fallback_sig))
            self.assertTrue(ed.ed25519_verify(fallback_key, message, fallback_sig))
            if ed25519 is not None:
                private = ed25519.Ed25519PrivateKey.from_private_bytes(seed)
                private.public_key().verify(fallback_sig, message)
                self.assertEqual(private.sign(message), fallback_sig)

    def test_malformed_keys_and_signatures(self):
        seed, message, key, sig = map(bytes.fromhex, _VECTORS[0])
        for backend in _BACKENDS:
            with self.subTest(backend=backend), patch.object(ed, "_backend", backend):
                for bad_seed in (seed[:-1], seed + seed, seed.hex()):
                    with self.assertRaises(ValueError):
                        ed.ed25519_sign(bad_seed, message)
                    with self.assertRaises(ValueError):
                        ed.ed25519_public_key_from_seed(bad_seed)
                for encoding in (0, 1, 2**255 + 1, 2**255 - 19, 2**256 - 1):
                    self.assertFalse(ed.ed25519_valid_public_key(encoding.to_bytes(32, "little")))
                self.assertFalse(ed.ed25519_verify(key[:-1], message, sig))
                for bad_sig in (sig[:-1], sig + b"!", bytes(64), sig[:32] + b"\xff" * 32,
                                b"\xff" * 32 + sig[32:], sig[32:] + sig[:32]):
                    self.assertFalse(ed.ed25519_verify(key, message, bad_sig))
