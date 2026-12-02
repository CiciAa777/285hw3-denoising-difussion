import hashlib
import tempfile
import unittest
import zipfile
from pathlib import Path

from histoddpm.common import write_json
from histoddpm.download_data import extract_collection


class ExtractionTests(unittest.TestCase):
    def test_only_expected_collection_is_extracted_and_verified(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root/"manifest.json"
            write_json(manifest, [{"path": "data/histopathology/a.png", "sha256": hashlib.sha256(b"image bytes").hexdigest()}])
            with zipfile.ZipFile(root/"archive.zip", "w") as archive:
                archive.writestr("data/Histopathology/a.png", b"image bytes")
                archive.writestr("data/Microscopy/unrelated.png", b"do not extract")
            self.assertEqual(extract_collection(root/"archive.zip", root/"images", manifest), 1)
            self.assertEqual([p.name for p in (root/"images").iterdir()], ["a.png"])
            # Identical existing data can be reused without overwriting.
            self.assertEqual(extract_collection(root/"archive.zip", root/"images", manifest), 1)

    def test_changed_content_and_unsafe_paths_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root/"manifest.json"
            write_json(manifest, [{"path": "a.png", "sha256": hashlib.sha256(b"expected").hexdigest()}])
            with zipfile.ZipFile(root/"bad.zip", "w") as archive:
                archive.writestr("data/Histopathology/a.png", b"changed")
            with self.assertRaises(ValueError):
                extract_collection(root/"bad.zip", root/"images", manifest)
            with zipfile.ZipFile(root/"unsafe.zip", "w") as archive:
                archive.writestr("data/Histopathology/../a.png", b"expected")
            with self.assertRaises(ValueError):
                extract_collection(root/"unsafe.zip", root/"images", manifest)


if __name__ == "__main__":
    unittest.main()
