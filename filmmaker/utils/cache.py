"""
Filmmaker Pipeline — Utils: Content-Addressable Caching

SHA-256 based cache with per-stage manifests.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Optional


class CacheManager:
    """
    Content-addressable cache manager.
    
    Cache key format: stage:content_hash:config_hash
    - content_hash: SHA-256 of input data (file contents, prompts, etc.)
    - config_hash: SHA-256 of relevant configuration parameters
    """
    
    def __init__(self, manifest_path: Path, key_length: int = 16) -> None:
        self.manifest_path = manifest_path
        self.key_length = key_length
        self.manifest: dict = {}
        self._load()
    
    def _load(self) -> None:
        if self.manifest_path.exists():
            try:
                self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            except Exception:
                self.manifest = {}
    
    def save(self) -> None:
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        self.manifest_path.write_text(
            json.dumps(self.manifest, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )
    
    def _hash(self, *parts: str) -> str:
        content = "|".join(parts)
        return hashlib.sha256(content.encode()).hexdigest()[:self.key_length]
    
    def make_key(self, stage: str, *content_parts: str, config_hash: str = "") -> str:
        """Generate cache key: stage:content_hash:config_hash"""
        content_hash = self._hash(*content_parts)
        return f"{stage}:{content_hash}:{config_hash}" if config_hash else f"{stage}:{content_hash}"
    
    def is_cached(self, stage: str, key: str, output_paths: list[Path]) -> bool:
        """Check if outputs are cached and valid."""
        if os.environ.get("FILMMAKER_FORCE_REBUILD", "").lower() in ("true", "1", "yes"):
            return False
        
        entry = self.manifest.get(stage, {}).get(key)
        if not entry:
            return False
        
        for p in output_paths:
            if not p.exists() or p.stat().st_size == 0:
                return False
        
        return True
    
    def mark_cached(self, stage: str, key: str, output_paths: list[Path], metadata: dict = None) -> None:
        """Record successful stage completion."""
        self.manifest.setdefault(stage, {})[key] = {
            "outputs": [str(p) for p in output_paths],
            "metadata": metadata or {},
            "timestamp": time.time(),
        }
        self.save()
    
    def get_cached_outputs(self, stage: str, key: str) -> list[Path]:
        """Get cached output paths for a key."""
        entry = self.manifest.get(stage, {}).get(key)
        if entry:
            return [Path(p) for p in entry.get("outputs", [])]
        return []
    
    def clear_stage(self, stage: str) -> None:
        """Clear all cache entries for a stage."""
        if stage in self.manifest:
            del self.manifest[stage]
            self.save()
    
    def clear_all(self) -> None:
        """Clear entire cache."""
        self.manifest = {}
        self.save()
    
    def stats(self) -> dict:
        """Get cache statistics."""
        total_entries = sum(len(v) for v in self.manifest.values())
        return {
            "stages": len(self.manifest),
            "total_entries": total_entries,
            "manifest_size_bytes": self.manifest_path.stat().st_size if self.manifest_path.exists() else 0,
        }


import time  # for timestamp in mark_cached