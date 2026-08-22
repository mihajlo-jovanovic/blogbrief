"""An in-memory stand-in for the GCS seam, shared across the test tree.

`FakeStorage` lived in `tests/unit/test_state_sync.py` while the push and pull
agents were its only callers. The render stage now uploads through the same
seam, so a second suite needs it and it moved here rather than have an
integration test import from a unit test module.

It records the exact call order, which is half the point: plan §4.2's
atomicity claim is about *when* the final object name is written, and a fake
that only kept the final bytes could not tell a safe upload from an unsafe one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class FakeStorage:
    """An in-memory bucket that remembers every call, in order."""

    objects: dict[str, bytes] = field(default_factory=dict)
    calls: list[tuple[str, ...]] = field(default_factory=list)
    fail_upload_of: str | None = None
    fail_copy_of: str | None = None
    fail_delete: bool = False

    def exists(self, object_name: str) -> bool:
        self.calls.append(("exists", object_name))
        return object_name in self.objects

    def download(self, object_name: str, destination: Path) -> None:
        self.calls.append(("download", object_name, str(destination)))
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(self.objects[object_name])

    def upload(self, object_name: str, source: Path) -> None:
        self.calls.append(("upload", object_name, str(source)))
        if self.fail_upload_of is not None and self.fail_upload_of in object_name:
            raise RuntimeError("simulated mid-upload network failure")
        self.objects[object_name] = source.read_bytes()

    def copy(self, source_object: str, destination_object: str) -> None:
        self.calls.append(("copy", source_object, destination_object))
        if self.fail_copy_of is not None and self.fail_copy_of in destination_object:
            raise RuntimeError("simulated copy failure")
        self.objects[destination_object] = self.objects[source_object]

    def delete(self, object_name: str) -> None:
        self.calls.append(("delete", object_name))
        if self.fail_delete:
            raise RuntimeError("simulated delete failure")
        self.objects.pop(object_name, None)

    def names(self, kind: str) -> list[str]:
        return [call[1] for call in self.calls if call[0] == kind]
