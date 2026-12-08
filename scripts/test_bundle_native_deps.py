#!/usr/bin/env python3
"""CPU-only checks for native-library packaging command contracts."""
import importlib.util
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location('native_bundle', Path(__file__).with_name('bundle-native-deps.py'))
bundle = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bundle)


class MacSigningContract(unittest.TestCase):
    def test_modified_library_gets_fresh_adhoc_signature_and_strict_verification(self):
        with tempfile.TemporaryDirectory() as directory:
            binary = Path(directory) / 'libonnxruntime.dylib'
            binary.write_bytes(b'packaging fixture')
            commands = []
            with patch.object(bundle, 'parse_otool', return_value=[]), \
                 patch.object(bundle, 'get_macos_install_id', return_value='@rpath/libonnxruntime.dylib'), \
                 patch.object(bundle, 'run', side_effect=lambda command, capture=False: commands.append(command) or ''):
                bundle.bundle_macos(binary, Path(directory))
            signing = [command for command in commands if command[0] == 'codesign']
            self.assertEqual(signing, [
                ['codesign', '--remove-signature', str(binary)],
                ['codesign', '--force', '--sign', '-', '--timestamp=none', str(binary)],
                ['codesign', '--verify', '--strict', str(binary)],
            ])

    def test_signature_verification_failure_is_not_ignored(self):
        with tempfile.TemporaryDirectory() as directory:
            binary = Path(directory) / 'library.dylib'
            binary.write_bytes(b'packaging fixture')

            def run(command, capture=False):
                if command[:2] == ['codesign', '--verify']:
                    raise subprocess.CalledProcessError(1, command)
                return ''

            with patch.object(bundle, 'parse_otool', return_value=[]), \
                 patch.object(bundle, 'get_macos_install_id', return_value=None), \
                 patch.object(bundle, 'run', side_effect=run):
                with self.assertRaises(subprocess.CalledProcessError):
                    bundle.bundle_macos(binary, Path(directory))


if __name__ == '__main__':
    unittest.main()
