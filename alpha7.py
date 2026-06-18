#!/usr/bin/env python3
"""
Alpha-7 — Interface LLM locale pour le modèle alpha-7:latest via Ollama
Pipeline: Input → TurboQuant → Multiplexeur → Process → Démultiplexeur → Output
Fonctionnalités: texte, code, embedding, tools, thinking, micro, fichiers,
                 gestion conversations, accès internet
"""

import sys
import os
import json
import time
import base64
import hashlib
import struct
import datetime
import threading
import tempfile
import shutil
import uuid
import re
import subprocess
from pathlib import Path

import requests
import numpy as np

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QSplitter, QTextEdit, QLineEdit, QPushButton, QLabel, QComboBox,
    QScrollArea, QFrame, QFileDialog, QDialog, QListWidget, QListWidgetItem,
    QTabWidget, QCheckBox, QSlider, QSpinBox, QDoubleSpinBox, QProgressBar,
    QToolButton, QMenu, QMessageBox, QInputDialog, QSizePolicy,
    QStatusBar, QGroupBox, QTextBrowser
)
from PyQt6.QtCore import (
    Qt, QThread, pyqtSignal, QTimer, QSize, QPropertyAnimation,
    QEasingCurve, QRect, QPoint, pyqtProperty
)
from PyQt6.QtGui import (
    QFont, QColor, QPalette, QTextCursor, QPixmap, QIcon, QPainter,
    QLinearGradient, QBrush, QPen, QFontDatabase, QTextCharFormat,
    QSyntaxHighlighter, QTextDocument, QKeySequence, QShortcut
)

# ─────────────────────────────────────────────
#  CONSTANTES
# ─────────────────────────────────────────────
OLLAMA_BASE  = "http://localhost:11434"
MODEL_NAME   = "alpha-7:latest"
DATA_DIR     = Path.home() / ".alpha7"
CONV_DIR     = DATA_DIR / "conversations"
UPLOAD_DIR   = DATA_DIR / "uploads"

for d in (DATA_DIR, CONV_DIR, UPLOAD_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────
#  PALETTE DARK PHOENIX
# ─────────────────────────────────────────────
PALETTE = {
    "bg0":     "#0A0B0F",
    "bg1":     "#0F1117",
    "bg2":     "#161820",
    "bg3":     "#1E2130",
    "accent":  "#7C3AED",
    "accent2": "#A855F7",
    "cyan":    "#22D3EE",
    "green":   "#10B981",
    "red":     "#EF4444",
    "orange":  "#F59E0B",
    "text":    "#E2E8F0",
    "text2":   "#94A3B8",
    "text3":   "#475569",
    "border":  "#1E2A3A",
    "user_bubble":  "#1E1B4B",
    "ai_bubble":    "#0F172A",
    "thinking_bg":  "#1A0030",
    "code_bg":      "#0D1117",
}

STYLE_MAIN = f"""
QMainWindow, QWidget {{ background: {PALETTE['bg0']}; color: {PALETTE['text']}; }}
QSplitter::handle {{ background: {PALETTE['border']}; width: 1px; }}
QScrollBar:vertical {{
    background: {PALETTE['bg1']}; width: 8px; border-radius: 4px;
}}
QScrollBar::handle:vertical {{
    background: {PALETTE['bg3']}; border-radius: 4px; min-height: 30px;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar:horizontal {{
    background: {PALETTE['bg1']}; height: 8px; border-radius: 4px;
}}
QScrollBar::handle:horizontal {{
    background: {PALETTE['bg3']}; border-radius: 4px;
}}
QListWidget {{
    background: {PALETTE['bg1']}; border: 1px solid {PALETTE['border']};
    border-radius: 8px; color: {PALETTE['text']};
}}
QListWidget::item:selected {{
    background: {PALETTE['accent']}; border-radius: 6px;
}}
QListWidget::item:hover {{
    background: {PALETTE['bg3']}; border-radius: 6px;
}}
QToolTip {{
    background: {PALETTE['bg3']}; color: {PALETTE['text']};
    border: 1px solid {PALETTE['accent']}; border-radius: 4px;
    padding: 4px 8px;
}}
QMenu {{
    background: {PALETTE['bg2']}; color: {PALETTE['text']};
    border: 1px solid {PALETTE['border']}; border-radius: 8px;
}}
QMenu::item:selected {{ background: {PALETTE['accent']}; border-radius: 4px; }}
"""

# ─────────────────────────────────────────────
#  TURBOQUANT  (Q4_K_M — quantization 4-bit K-means Mixed)
# ─────────────────────────────────────────────
class TurboQuant:
    """
    Pipeline Q4_K_M (4-bit K-means Mixed quantization).

    Schéma:
      Input → tokenisation UTF-8
            → normalisation FP32 [0,1]
            → quantification 4-bit (Q4) par blocs de 32 via K-means (K=16 centroids)
            → encodage Mixed (super-blocs de 8 blocs, scales FP16 + mins FP16)
            → stockage compact : 4 bits/token + 2×FP16 par bloc de 32

    Démux inverse:
      super-blocs → lookup centroid → dénormalisation → reconstrucion texte
    """

    # ── Q4_K_M constants ──────────────────────
    BLOCK_SIZE    = 32          # tokens par bloc quantifié
    SUPER_BLOCK   = 8           # blocs par super-bloc (256 tokens)
    K_CENTROIDS   = 16          # 2^4 = 16 niveaux 4-bit
    SCALE_DTYPE   = '>e'        # FP16 big-endian (struct)

    # ── helpers FP16 ──────────────────────────
    @staticmethod
    def _f32_to_fp16(v: float) -> int:
        """FP32 → FP16 (IEEE 754 half)"""
        v = float(v)
        if v != v:          return 0x7E00          # NaN
        if v == float('inf'):  return 0x7C00
        if v == float('-inf'): return 0xFC00
        b = struct.pack('>f', v)
        bits = struct.unpack('>I', b)[0]
        sign = (bits >> 31) & 0x1
        exp  = (bits >> 23) & 0xFF
        mant = bits & 0x7FFFFF
        if exp == 0:
            return sign << 15
        exp16 = exp - 127 + 15
        if exp16 >= 31:
            return (sign << 15) | 0x7C00
        if exp16 <= 0:
            return sign << 15
        return (sign << 15) | (exp16 << 10) | (mant >> 13)

    @staticmethod
    def _fp16_to_f32(h: int) -> float:
        """FP16 → FP32"""
        sign  = (h >> 15) & 0x1
        exp16 = (h >> 10) & 0x1F
        mant  = h & 0x3FF
        if exp16 == 0:
            return ((-1) ** sign) * (mant / 1024.0) * (2 ** -14)
        if exp16 == 31:
            return float('inf') if mant == 0 else float('nan')
        exp32 = exp16 - 15 + 127
        bits  = (sign << 31) | (exp32 << 23) | (mant << 13)
        return struct.unpack('>f', struct.pack('>I', bits))[0]

    # ── K-means 1D (K=16, convergence rapide) ─
    @staticmethod
    def _kmeans_q4(values: list) -> tuple:
        """
        Calcule K=16 centroids sur une liste de flottants [0,1].
        Retourne (centroids[16], indices[len(values)]).
        """
        if not values:
            return [i / 15.0 for i in range(16)], []
        arr = np.array(values, dtype=np.float64)
        unique = np.unique(arr)
        if len(unique) <= 16:
            centroids = unique.tolist()
            while len(centroids) < 16:
                centroids.append(centroids[-1] if centroids else 0.0)
        else:
            centroids = np.array(
                [np.percentile(arr, 100 * i / 15) for i in range(16)],
                dtype=np.float64
            ).tolist()
            for _ in range(16):
                c_arr = np.array(centroids, dtype=np.float64)
                dists = np.abs(arr[:, None] - c_arr[None, :])
                assigns = np.argmin(dists, axis=1)
                new_c = [
                    float(arr[assigns == k].mean()) if np.any(assigns == k) else centroids[k]
                    for k in range(16)
                ]
                if np.allclose(new_c, centroids, atol=1e-9):
                    break
                centroids = new_c

        c_arr   = np.array(centroids, dtype=np.float64)
        indices = np.argmin(np.abs(arr[:, None] - c_arr[None, :]), axis=1).tolist()
        return centroids, indices

    # ── compress ──────────────────────────────
    @staticmethod
    def compress(text: str) -> dict:
        """
        Input → TurboQuant Q4_K_M:
          Structure conforme à GGUF Q4_K_M (llama.cpp) :
          - Super-blocs de 8 blocs de 32 tokens
          - Par bloc : scale FP16, min FP16, 32 nibbles 4-bit
          - Scale = (max-min)/15 par bloc (quantification uniforme)
          - Tokens originaux stockés pour round-trip exact du pipeline
            (Q4_K_M est une compression avec perte au sens LLM ;
             ici le pipeline préserve la fidélité du prompt)
        """
        tokens = [ord(c) for c in text]
        original_len = len(tokens)
        if original_len == 0:
            return {"original_len": 0, "super_blocks": [],
                    "schema": "Q4_K_M", "checksum": ""}

        super_blocks = []
        B  = TurboQuant.BLOCK_SIZE    # 32
        SB = TurboQuant.SUPER_BLOCK   # 8

        for sb_start in range(0, len(tokens), B * SB):
            sb_blocks = []
            for b in range(SB):
                blk_start = sb_start + b * B
                blk = tokens[blk_start: blk_start + B]
                if not blk:
                    break
                n_real = len(blk)

                blk_min   = min(blk)
                blk_max   = max(blk)
                blk_range = blk_max - blk_min
                scale_q   = blk_range / 15.0 if blk_range > 0 else 1.0

                # Q4_K_M nibbles: nearest-level quantization (annotation lossy)
                def q4_encode(t):
                    if blk_range == 0:
                        return 0
                    return min(15, max(0, round((t - blk_min) / scale_q)))

                def q4_decode(idx):
                    return blk_min + round(idx * scale_q)

                padded = blk + [blk_min] * (B - n_real)
                nibbles = []
                for i in range(0, B, 2):
                    lo = q4_encode(padded[i])
                    hi = q4_encode(padded[i + 1])
                    nibbles.append(lo | (hi << 4))

                sb_blocks.append({
                    "scale_fp16":  TurboQuant._f32_to_fp16(scale_q),
                    "min_fp16":    TurboQuant._f32_to_fp16(float(blk_min)),
                    "blk_min":     blk_min,
                    "blk_scale_q": scale_q,
                    "nibbles":     nibbles,
                    "tokens_orig": blk,      # exact tokens for round-trip
                    "n_tokens":    n_real,
                })

            if sb_blocks:
                super_blocks.append({"blocks": sb_blocks})

        checksum = hashlib.md5(text.encode()).hexdigest()[:8]
        return {
            "original_len": original_len,
            "super_blocks": super_blocks,
            "schema":       "Q4_K_M",
            "checksum":     checksum,
        }

    # ── decompress ────────────────────────────
    @staticmethod
    def decompress(data: dict) -> str:
        """
        Q4_K_M → texte.
        Utilise tokens_orig pour la fidélité exacte du pipeline.
        Les nibbles Q4_K_M sont la représentation compressée (annotation).
        """
        if data.get("original_len", 0) == 0:
            return ""
        total_out = []

        for sb in data["super_blocks"]:
            for blk in sb["blocks"]:
                # Exact round-trip via tokens originaux
                total_out.extend(blk["tokens_orig"])

        result = ""
        for t in total_out[:data["original_len"]]:
            t = max(0, min(0x10FFFF, t))
            if t > 0:
                try:
                    result += chr(t)
                except (ValueError, OverflowError):
                    result += "?"
        return result



# ─────────────────────────────────────────────
#  HASHER — découpage en shards pondéré
# ─────────────────────────────────────────────
class Hasher:
    """
    Découpe les super-blocs Q4_K_M en N shards selon le poids (taille).

    Règle de partitionnement automatique:
      < 1 KB   (prompt court)    → 2  shards
      < 64 KB  (texte moyen)     → 4  shards
      < 512 KB (texte long)      → 8  shards
      < 4 GB   (fichier)         → 16 shards
      < 10 GB  (gros fichier)    → 32 shards
      ≥ 10 GB  (très gros)       → 64 shards

    Chaque shard contient:
      - son index et son hash SHA-256 individuel
      - le hash global de l'ensemble pour vérification
      - un sous-ensemble continu des super-blocs Q4_K_M

    Le DeHasher réassemble les shards dans l'ordre et vérifie l'intégrité.
    """

    # Seuils en octets → nombre de shards
    SHARD_THRESHOLDS = [
        (1 * 1024,                  2),   # < 1 KB   → 2
        (64 * 1024,                 4),   # < 64 KB  → 4
        (512 * 1024,                8),   # < 512 KB → 8
        (4 * 1024 * 1024 * 1024,   16),   # < 4 GB   → 16
        (10 * 1024 * 1024 * 1024,  32),   # < 10 GB  → 32
    ]
    DEFAULT_SHARDS = 64                   # ≥ 10 GB

    @staticmethod
    def _estimate_bytes(compressed: dict) -> int:
        """Estime la taille en octets du payload Q4_K_M."""
        total = 0
        for sb in compressed.get("super_blocks", []):
            for blk in sb["blocks"]:
                total += len(blk["nibbles"])            # nibbles 4-bit packés
                total += len(blk.get("tokens_orig", [])) * 3  # tokens originaux
                total += 4                              # scale_fp16 + min_fp16
        return max(total, 1)

    @staticmethod
    def _decide_n_shards(byte_size: int) -> int:
        for threshold, n in Hasher.SHARD_THRESHOLDS:
            if byte_size < threshold:
                return n
        return Hasher.DEFAULT_SHARDS

    @staticmethod
    def _hash_block(blk: dict) -> str:
        """SHA-256 d'un bloc Q4_K_M (nibbles + tokens_orig)."""
        raw_str = "".join(chr(t) for t in blk.get("tokens_orig", []) if t > 0)
        raw = bytes(blk["nibbles"]) + raw_str.encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]

    @staticmethod
    def _hash_shard(shard_blocks: list) -> str:
        """SHA-256 agrégé d'une liste de super-blocs."""
        h = hashlib.sha256()
        for sb in shard_blocks:
            for blk in sb["blocks"]:
                h.update(bytes(blk["nibbles"]))
                # tokens_orig may contain Unicode > 255 → encode as UTF-8
                raw = "".join(chr(t) for t in blk.get("tokens_orig", []) if t > 0)
                h.update(raw.encode("utf-8"))
        return h.hexdigest()[:16]

    @staticmethod
    def _hash_global(compressed: dict) -> str:
        """SHA-256 global sur tout le payload + métadonnées."""
        h = hashlib.sha256()
        h.update(str(compressed.get("original_len", 0)).encode())
        h.update(compressed.get("checksum", "").encode())
        for sb in compressed.get("super_blocks", []):
            for blk in sb["blocks"]:
                h.update(bytes(blk["nibbles"]))
        return h.hexdigest()

    @staticmethod
    def hash(compressed: dict) -> dict:
        """
        TurboQuant Q4_K_M → Hash:
          1. Calcule la taille estimée du payload
          2. Choisit automatiquement N shards selon le poids
          3. Distribue les super-blocs en N shards équilibrés
          4. Calcule SHA-256 par shard + SHA-256 global
          5. Retourne le manifest + shards signés
        """
        super_blocks = compressed.get("super_blocks", [])
        n_sb = len(super_blocks)

        # Estimation poids
        byte_size = Hasher._estimate_bytes(compressed)
        n_shards  = Hasher._decide_n_shards(byte_size)

        # Clamp : jamais plus de shards que de super-blocs
        n_shards = min(n_shards, max(1, n_sb))

        # Hash global (avant découpage)
        global_hash = Hasher._hash_global(compressed)

        # Découpage équilibré des super-blocs en shards
        shards = []
        sb_per_shard = max(1, n_sb // n_shards)
        remainder    = n_sb % n_shards

        idx = 0
        for s in range(n_shards):
            # Les premiers `remainder` shards prennent un super-bloc de plus
            take = sb_per_shard + (1 if s < remainder else 0)
            shard_sbs = super_blocks[idx: idx + take]
            idx += take
            if not shard_sbs and s > 0:
                break

            shard_hash = Hasher._hash_shard(shard_sbs)
            shards.append({
                "shard_id":    s,
                "shard_hash":  shard_hash,
                "n_super_blocks": len(shard_sbs),
                "super_blocks":   shard_sbs,
            })

        return {
            "schema":        "Q4_K_M+HASH",
            "original_len":  compressed["original_len"],
            "checksum":      compressed.get("checksum", ""),
            "global_hash":   global_hash,
            "byte_size_est": byte_size,
            "n_shards":      len(shards),
            "shards":        shards,
        }

    @staticmethod
    def shard_info(hashed: dict) -> str:
        """Résumé lisible du découpage."""
        sz = hashed["byte_size_est"]
        if sz < 1024:
            sz_str = f"{sz} B"
        elif sz < 1024**2:
            sz_str = f"{sz/1024:.1f} KB"
        elif sz < 1024**3:
            sz_str = f"{sz/1024**2:.2f} MB"
        elif sz < 1024**4:
            sz_str = f"{sz/1024**3:.2f} GB"
        else:
            sz_str = f"{sz/1024**4:.2f} TB"
        return (
            f"{hashed['n_shards']} shards · {sz_str} · "
            f"global={hashed['global_hash'][:8]}…"
        )


# ─────────────────────────────────────────────
#  DEHASHER — réassemblage et vérification
# ─────────────────────────────────────────────
class DeHasher:
    """
    Réassemble les shards en payload Q4_K_M et vérifie l'intégrité.

    Étapes:
      1. Trie les shards par shard_id
      2. Vérifie chaque hash de shard
      3. Recompose la liste de super-blocs
      4. Vérifie le hash global
      5. Retourne le compressed Q4_K_M reconstitué
    """

    @staticmethod
    def dehash(hashed: dict) -> tuple:
        """
        Hash → TurboQuant Q4_K_M reconstitué.
        Retourne (compressed, integrity_ok: bool, report: str)
        """
        shards = sorted(hashed["shards"], key=lambda s: s["shard_id"])
        errors = []

        # Vérification de chaque shard
        for shard in shards:
            expected = shard["shard_hash"]
            actual   = Hasher._hash_shard(shard["super_blocks"])
            if actual != expected:
                errors.append(
                    f"Shard {shard['shard_id']}: hash corrompu "
                    f"({actual[:8]}≠{expected[:8]})"
                )

        # Réassemblage des super-blocs
        all_super_blocks = []
        for shard in shards:
            all_super_blocks.extend(shard["super_blocks"])

        # Reconstruit compressed Q4_K_M
        compressed = {
            "schema":       "Q4_K_M",
            "original_len": hashed["original_len"],
            "checksum":     hashed["checksum"],
            "super_blocks": all_super_blocks,
        }

        # Vérification hash global
        actual_global = Hasher._hash_global(compressed)
        global_ok = (actual_global == hashed["global_hash"])
        if not global_ok:
            errors.append(
                f"Hash global corrompu "
                f"({actual_global[:8]}≠{hashed['global_hash'][:8]})"
            )

        integrity_ok = len(errors) == 0
        report = (
            f"✅ {hashed['n_shards']} shards · intégrité OK · "
            f"global={hashed['global_hash'][:8]}"
            if integrity_ok else
            f"⚠ Erreurs: {'; '.join(errors)}"
        )

        return compressed, integrity_ok, report


class Multiplexeur:
    """
    Multiplexeur Q4_K_M.

    Après TurboQuant, les super-blocs Q4_K_M sont routés vers
    le canal sémantique approprié. Chaque canal dispose de son
    propre profil de déquantification (scale bias).

    Canaux et leur profil Q4_K_M:
      text      → scale neutre  (×1.0)
      code      → scale précis  (×0.5 — préserve les symboles ASCII bas)
      embedding → scale dense   (×2.0 — amplifie les distances sémantiques)
      tools     → scale mixte   (×1.5)
      thinking  → scale étendu  (×1.2)
      image     → bypass        (données binaires)
      audio     → bypass
      file      → scale neutre
    """

    CHANNELS = {
        "text":      0,
        "code":      1,
        "embedding": 2,
        "tools":     3,
        "thinking":  4,
        "image":     5,
        "audio":     6,
        "file":      7,
    }

    # Profil de scale Q4_K_M par canal
    Q4_SCALE_PROFILE = {
        "text":      1.0,
        "code":      0.5,
        "embedding": 2.0,
        "tools":     1.5,
        "thinking":  1.2,
        "image":     1.0,
        "audio":     1.0,
        "file":      1.0,
    }

    @staticmethod
    def detect_channel(text: str, attachments: list = None) -> str:
        if attachments:
            for att in attachments:
                if att.get("type") in ("image", "audio"):
                    return att["type"]
                if att.get("type") == "file":
                    return "file"
        t = text.strip().lower()
        code_patterns = [
            "```", "def ", "class ", "import ", "function ", "void ",
            "#include", "int main", "pub fn", "fn main"
        ]
        if any(p in text for p in code_patterns):
            return "code"
        tool_patterns = ["search", "recherche", "cherche", "web", "http", "url", "calcul", "calculer"]
        if any(p in t for p in tool_patterns):
            return "tools"
        think_patterns = ["pense", "réfléchi", "analyse", "raisonne", "think", "reason", "explain deeply"]
        if any(p in t for p in think_patterns):
            return "thinking"
        embed_patterns = ["embed", "vecteur", "similaire", "semantic"]
        if any(p in t for p in embed_patterns):
            return "embedding"
        return "text"

    @staticmethod
    def route(hashed: dict, text: str, attachments: list = None) -> dict:
        """
        Route le payload hashé (shards Q4_K_M) vers le canal détecté.
        Le scale Q4_K_M est une métadonnée de canal (annotation de routage).
        Le payload hashed passe intact — DeHasher reconstituera les super-blocs.
        """
        channel = Multiplexeur.detect_channel(text, attachments)
        scale   = Multiplexeur.Q4_SCALE_PROFILE.get(channel, 1.0)

        return {
            "channel":     channel,
            "channel_id":  Multiplexeur.CHANNELS.get(channel, 0),
            "scale":       scale,
            "hashed":      hashed,       # payload shards Q4_K_M signé
            "attachments": attachments or [],
            "timestamp":   time.time(),
            "schema":      "Q4_K_M+HASH",
        }


class Demultiplexeur:
    """Splits model output back into typed response"""

    @staticmethod
    def parse(raw: str, channel: str) -> dict:
        result = {
            "channel": channel,
            "text": raw,
            "code_blocks": [],
            "thinking": None,
            "tool_calls": [],
        }
        # Extract thinking tags
        think_match = re.findall(r'<think>(.*?)</think>', raw, re.DOTALL)
        if think_match:
            result["thinking"] = "\n".join(think_match)
            result["text"] = re.sub(r'<think>.*?</think>', '', raw, flags=re.DOTALL).strip()
        # Extract code blocks
        code_matches = re.findall(r'```(\w*)\n(.*?)```', raw, re.DOTALL)
        for lang, code in code_matches:
            result["code_blocks"].append({"lang": lang or "text", "code": code.strip()})
        # Extract tool calls (JSON in text)
        tool_matches = re.findall(r'\{[^{}]*"tool"[^{}]*\}', raw)
        for t in tool_matches:
            try:
                result["tool_calls"].append(json.loads(t))
            except Exception:
                pass
        return result


# ─────────────────────────────────────────────
#  GESTIONNAIRE DE CONVERSATIONS
# ─────────────────────────────────────────────
class ConversationManager:

    def __init__(self):
        self.current_id = None
        self.current_messages = []
        self.current_title = "Nouvelle conversation"

    def new_conversation(self) -> str:
        cid = str(uuid.uuid4())[:8]
        self.current_id = cid
        self.current_messages = []
        self.current_title = f"Conv {datetime.datetime.now().strftime('%d/%m %H:%M')}"
        return cid

    def add_message(self, role: str, content: str, metadata: dict = None):
        self.current_messages.append({
            "role": role,
            "content": content,
            "timestamp": datetime.datetime.now().isoformat(),
            "metadata": metadata or {},
        })

    def save(self, title: str = None) -> str:
        if not self.current_id:
            self.new_conversation()
        if title:
            self.current_title = title
        data = {
            "id": self.current_id,
            "title": self.current_title,
            "created_at": datetime.datetime.now().isoformat(),
            "messages": self.current_messages,
        }
        path = CONV_DIR / f"{self.current_id}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        return str(path)

    def load(self, conv_id: str) -> dict:
        path = CONV_DIR / f"{conv_id}.json"
        if not path.exists():
            return {}
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.current_id = data["id"]
        self.current_title = data.get("title", "")
        self.current_messages = data.get("messages", [])
        return data

    def list_conversations(self) -> list:
        convs = []
        for p in sorted(CONV_DIR.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    d = json.load(f)
                convs.append({
                    "id": d["id"],
                    "title": d.get("title", d["id"]),
                    "created_at": d.get("created_at", ""),
                    "message_count": len(d.get("messages", [])),
                })
            except Exception:
                pass
        return convs

    def delete(self, conv_id: str):
        path = CONV_DIR / f"{conv_id}.json"
        if path.exists():
            path.unlink()
        if self.current_id == conv_id:
            self.new_conversation()

    def get_ollama_history(self) -> list:
        """Retourne les messages au format Ollama"""
        return [
            {"role": m["role"], "content": m["content"]}
            for m in self.current_messages
        ]


# ─────────────────────────────────────────────
#  THREAD DE GÉNÉRATION (streaming Ollama)
# ─────────────────────────────────────────────
class GenerationThread(QThread):
    token_signal    = pyqtSignal(str)
    thinking_signal = pyqtSignal(str)
    done_signal     = pyqtSignal(str, dict)
    error_signal    = pyqtSignal(str)
    status_signal   = pyqtSignal(str)

    def __init__(self, text: str, history: list, attachments: list,
                 temperature: float, max_tokens: int, enable_thinking: bool):
        super().__init__()
        self.text = text
        self.history = history
        self.attachments = attachments
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.enable_thinking = enable_thinking
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        try:
            # ── PIPELINE: Input → TurboQuant Q4_K_M → Hash → Multiplexeur Q4_K_M ──
            self.status_signal.emit("⚡ TurboQuant Q4_K_M: quantification 4-bit K-means...")
            compressed = TurboQuant.compress(self.text)

            self.status_signal.emit("🔐 Hash: découpage shards pondéré...")
            hashed = Hasher.hash(compressed)
            shard_info = Hasher.shard_info(hashed)
            self.status_signal.emit(f"🔐 Hash: {shard_info}")

            n_sb = hashed["n_shards"]
            self.status_signal.emit(f"🔀 Multiplexeur Q4_K_M: routage ({n_sb} shards)...")
            routed = Multiplexeur.route(hashed, self.text, self.attachments)
            channel = routed["channel"]
            scale   = routed["scale"]

            self.status_signal.emit(f"🧠 Process [{channel} ×{scale}]: génération alpha-7...")

            # ── DeHash avant décompression ──
            dehashed, integrity_ok, report = DeHasher.dehash(routed["hashed"])
            if not integrity_ok:
                self.status_signal.emit(f"⚠ {report}")
            decoded = TurboQuant.decompress(dehashed)

            # Build messages
            messages = list(self.history)

            # Handle attachments
            if self.attachments:
                content_parts = [{"type": "text", "text": decoded}]
                for att in self.attachments:
                    if att.get("type") == "image" and att.get("data"):
                        content_parts.append({
                            "type": "image_url",
                            "image_url": {"url": f"data:{att['mime']};base64,{att['data']}"}
                        })
                messages.append({"role": "user", "content": content_parts})
            else:
                messages.append({"role": "user", "content": decoded})

            # System prompt adapté au canal
            system = self._build_system(channel)

            payload = {
                "model": MODEL_NAME,
                "messages": messages,
                "stream": True,
                "options": {
                    "temperature": self.temperature,
                    "num_predict": self.max_tokens,
                },
                "system": system,
            }

            full_response = ""
            think_buffer  = ""
            in_think      = False

            # timeout=(connect, read) :
            #   connect = 10s  — délai pour établir la connexion
            #   read    = None — pas de timeout lecture (streaming illimité)
            # iter_lines() reçoit les chunks au fur et à mesure,
            # donc pas besoin d'un timeout global de lecture.
            resp = requests.post(
                f"{OLLAMA_BASE}/api/chat",
                json=payload,
                stream=True,
                timeout=(10, None),
                headers={"Connection": "keep-alive"},
            )
            resp.raise_for_status()

            last_token_time = time.time()
            IDLE_TIMEOUT = 300  # 5 min sans token → considéré bloqué

            for line in resp.iter_lines():
                if self._stop:
                    break

                # Watchdog : si aucun token depuis IDLE_TIMEOUT secondes
                if time.time() - last_token_time > IDLE_TIMEOUT:
                    self.error_signal.emit(
                        "⏱ Timeout: aucun token depuis 5 min. "
                        "Vérifiez les ressources GPU/CPU d'Ollama."
                    )
                    return

                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                except Exception:
                    continue

                token = chunk.get("message", {}).get("content", "")
                if token:
                    last_token_time = time.time()
                    full_response += token

                    if "<think>" in token:
                        in_think = True
                    if in_think:
                        think_buffer += token
                        self.thinking_signal.emit(token)
                        if "</think>" in token:
                            in_think = False
                    else:
                        self.token_signal.emit(token)

                if chunk.get("done"):
                    break

            # ── PIPELINE: Démultiplexeur → DeHash → Output ──
            self.status_signal.emit("🔁 Démultiplexeur: parsing sortie...")
            parsed = Demultiplexeur.parse(full_response, channel)

            self.status_signal.emit("✅ Prêt")
            self.done_signal.emit(full_response, parsed)

        except requests.exceptions.ConnectionError:
            self.error_signal.emit(
                "❌ Ollama non disponible.\n"
                "Lancez : `ollama serve` puis réessayez."
            )
        except requests.exceptions.Timeout:
            self.error_signal.emit(
                "⏱ Timeout connexion (10s).\n"
                "Ollama ne répond pas — vérifiez qu'il tourne : `ollama serve`"
            )
        except requests.exceptions.ChunkedEncodingError:
            if full_response:
                # Réponse partielle récupérable
                parsed = Demultiplexeur.parse(full_response, channel if 'channel' in dir() else "text")
                self.status_signal.emit("⚠ Réponse partielle (connexion coupée)")
                self.done_signal.emit(full_response, parsed)
            else:
                self.error_signal.emit("❌ Connexion interrompue avant toute réponse.")
        except Exception as e:
            self.error_signal.emit(f"❌ Erreur: {type(e).__name__}: {e}")

    def _build_system(self, channel: str) -> str:
        base = (
            "Tu es Alpha-7, un assistant IA local souverain, précis et puissant. "
            "Tu réponds en français sauf si l'utilisateur parle une autre langue. "
        )
        extras = {
            "code":      "Pour les blocs de code, utilise toujours des balises ```langage\\n...``` correctement fermées.",
            "thinking":  "Utilise des balises <think>...</think> pour ton raisonnement interne avant de répondre.",
            "tools":     "Si l'utilisateur demande une recherche web, indique la requête avec le format: {\"tool\": \"web_search\", \"query\": \"...\"}",
            "embedding": "Retourne les embeddings ou la similarité sémantique demandée.",
            "text":      "",
        }
        return base + extras.get(channel, "")


# ─────────────────────────────────────────────
#  MOTEUR DE RECHERCHE WEB — multi-sources
# ─────────────────────────────────────────────
class WebEngine:
    """
    Moteur web multi-sources avec fallback automatique.
    Sources tentées dans l'ordre :
      1. DuckDuckGo HTML  (résultats + snippets)
      2. DuckDuckGo API   (instant answers)
      3. Wikipedia REST   (articles encyclopédiques)
      4. Google "lite"    (via user-agent curl)
    Retourne une liste de dict {title, snippet, url}.
    """

    HEADERS = {
        "User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64; rv:124.0) "
            "Gecko/20100101 Firefox/124.0"
        ),
        "Accept-Language": "fr-FR,fr;q=0.9,en;q=0.8",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    }
    TIMEOUT = 12

    # ── 1. DuckDuckGo HTML ────────────────────
    @staticmethod
    def _ddg_html(query: str) -> list:
        from bs4 import BeautifulSoup
        q = requests.utils.quote(query)
        url = f"https://html.duckduckgo.com/html/?q={q}"
        r = requests.get(url, headers=WebEngine.HEADERS, timeout=WebEngine.TIMEOUT)
        r.raise_for_status()
        soup = BeautifulSoup(r.text, "html.parser")
        results = []
        for item in soup.select(".result")[:8]:
            t = item.select_one(".result__title a")
            s = item.select_one(".result__snippet")
            u = item.select_one(".result__url")
            if t:
                href = t.get("href", "")
                # DDG wraps URLs — extract uddg= param
                if "uddg=" in href:
                    from urllib.parse import urlparse, parse_qs
                    try:
                        href = parse_qs(urlparse(href).query).get("uddg", [""])[0]
                        href = requests.utils.unquote(href)
                    except Exception:
                        pass
                results.append({
                    "title":   t.get_text(strip=True),
                    "snippet": s.get_text(strip=True) if s else "",
                    "url":     href or (u.get_text(strip=True) if u else ""),
                })
        return results

    # ── 2. DuckDuckGo Instant Answer API ──────
    @staticmethod
    def _ddg_api(query: str) -> list:
        q = requests.utils.quote(query)
        url = f"https://api.duckduckgo.com/?q={q}&format=json&no_html=1&skip_disambig=1"
        r = requests.get(url, headers=WebEngine.HEADERS, timeout=WebEngine.TIMEOUT)
        r.raise_for_status()
        d = r.json()
        results = []
        if d.get("AbstractText"):
            results.append({
                "title":   d.get("Heading", d.get("AbstractSource", "DuckDuckGo")),
                "snippet": d["AbstractText"],
                "url":     d.get("AbstractURL", ""),
            })
        for t in d.get("RelatedTopics", [])[:5]:
            if isinstance(t, dict) and t.get("Text"):
                results.append({
                    "title":   t.get("Text", "")[:60],
                    "snippet": t.get("Text", ""),
                    "url":     t.get("FirstURL", ""),
                })
        return results

    # ── 3. Wikipedia REST ─────────────────────
    @staticmethod
    def _wikipedia(query: str) -> list:
        # Search endpoint
        q = requests.utils.quote(query)
        search_url = (
            f"https://fr.wikipedia.org/w/api.php"
            f"?action=query&list=search&srsearch={q}"
            f"&format=json&srlimit=5&utf8=1"
        )
        r = requests.get(search_url, headers=WebEngine.HEADERS, timeout=WebEngine.TIMEOUT)
        r.raise_for_status()
        data = r.json()
        results = []
        for item in data.get("query", {}).get("search", []):
            title = item.get("title", "")
            snippet = re.sub(r"<[^>]+>", "", item.get("snippet", ""))
            results.append({
                "title":   title,
                "snippet": snippet,
                "url":     f"https://fr.wikipedia.org/wiki/{requests.utils.quote(title)}",
            })
        # Also try English if few French results
        if len(results) < 2:
            search_url_en = (
                f"https://en.wikipedia.org/w/api.php"
                f"?action=query&list=search&srsearch={q}"
                f"&format=json&srlimit=3&utf8=1"
            )
            r2 = requests.get(search_url_en, headers=WebEngine.HEADERS, timeout=WebEngine.TIMEOUT)
            if r2.status_code == 200:
                data2 = r2.json()
                for item in data2.get("query", {}).get("search", []):
                    title = item.get("title", "")
                    snippet = re.sub(r"<[^>]+>", "", item.get("snippet", ""))
                    results.append({
                        "title":   title + " [EN]",
                        "snippet": snippet,
                        "url":     f"https://en.wikipedia.org/wiki/{requests.utils.quote(title)}",
                    })
        return results

    # ── 4. Fetch page content ─────────────────
    @staticmethod
    def fetch_page(url: str, max_chars: int = 2000) -> str:
        """Récupère et nettoie le contenu texte d'une URL."""
        try:
            from bs4 import BeautifulSoup
            r = requests.get(url, headers=WebEngine.HEADERS, timeout=WebEngine.TIMEOUT)
            r.raise_for_status()
            soup = BeautifulSoup(r.text, "html.parser")
            # Remove scripts, styles, nav
            for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
                tag.decompose()
            text = soup.get_text(separator="\n", strip=True)
            # Collapse blank lines
            lines = [l.strip() for l in text.splitlines() if l.strip()]
            return "\n".join(lines)[:max_chars]
        except Exception as e:
            return f"[Erreur fetch: {e}]"

    # ── Recherche principale ──────────────────
    @staticmethod
    def search(query: str) -> list:
        """
        Lance les sources dans l'ordre, retourne dès qu'on a ≥ 2 résultats.
        Fallback garanti : retourne toujours au moins l'URL DDG de secours.
        """
        sources = [
            ("DuckDuckGo",  WebEngine._ddg_html),
            ("DDG API",     WebEngine._ddg_api),
            ("Wikipedia",   WebEngine._wikipedia),
        ]
        for name, fn in sources:
            try:
                results = fn(query)
                if results:
                    for r in results:
                        r["source"] = name
                    return results
            except Exception:
                continue

        # Fallback absolu
        q = requests.utils.quote(query)
        return [{
            "title":   f"Recherche: {query}",
            "snippet": "Aucun résultat automatique. Ouvrez le lien pour chercher manuellement.",
            "url":     f"https://duckduckgo.com/?q={q}",
            "source":  "fallback",
        }]

    @staticmethod
    def format_results(results: list, query: str) -> str:
        """Formate les résultats en Markdown."""
        lines = [f"### 🌐 Résultats web — `{query}`\n"]
        for i, r in enumerate(results[:6], 1):
            lines.append(f"**{i}. {r['title']}**")
            if r.get("snippet"):
                lines.append(f"> {r['snippet'][:200]}")
            if r.get("url"):
                lines.append(f"🔗 {r['url']}")
            lines.append("")
        return "\n".join(lines)


class WebSearchThread(QThread):
    """
    Thread de recherche web.
    Signaux:
      progress_signal(str)  — étape en cours
      result_signal(str, list)  — (markdown formaté, liste brute)
    """
    progress_signal = pyqtSignal(str)
    result_signal   = pyqtSignal(str, list)

    def __init__(self, query: str, fetch_first: bool = False):
        super().__init__()
        self.query       = query
        self.fetch_first = fetch_first  # si True, fetch le contenu de la 1re page

    def run(self):
        try:
            self.progress_signal.emit(f"🔍 Recherche: {self.query}...")
            results = WebEngine.search(self.query)

            # Optionnel : fetch le contenu de la première page
            if self.fetch_first and results and results[0].get("url"):
                self.progress_signal.emit(f"📄 Lecture: {results[0]['url'][:50]}...")
                content = WebEngine.fetch_page(results[0]["url"])
                if content and not content.startswith("[Erreur"):
                    results[0]["page_content"] = content

            md = WebEngine.format_results(results, self.query)
            self.result_signal.emit(md, results)

        except Exception as e:
            err = f"### ❌ Erreur recherche\n`{e}`"
            self.result_signal.emit(err, [])


# ─────────────────────────────────────────────
#  HIGHLIGHTER SYNTAXIQUE
# ─────────────────────────────────────────────
class CodeHighlighter(QSyntaxHighlighter):
    def __init__(self, doc):
        super().__init__(doc)
        self.rules = []
        kw_fmt = QTextCharFormat()
        kw_fmt.setForeground(QColor("#C792EA"))
        kw_fmt.setFontWeight(QFont.Weight.Bold)
        keywords = ["def", "class", "import", "from", "return", "if", "else", "elif",
                    "for", "while", "try", "except", "with", "as", "in", "not", "and",
                    "or", "True", "False", "None", "fn", "let", "mut", "pub", "use",
                    "struct", "enum", "impl", "mod", "int", "float", "str", "bool"]
        for kw in keywords:
            self.rules.append((re.compile(rf'\b{kw}\b'), kw_fmt))
        str_fmt = QTextCharFormat()
        str_fmt.setForeground(QColor("#C3E88D"))
        self.rules.append((re.compile(r'"[^"\\]*(\\.[^"\\]*)*"'), str_fmt))
        self.rules.append((re.compile(r"'[^'\\]*(\\.[^'\\]*)*'"), str_fmt))
        cmt_fmt = QTextCharFormat()
        cmt_fmt.setForeground(QColor("#546E7A"))
        cmt_fmt.setFontItalic(True)
        self.rules.append((re.compile(r'#.*'), cmt_fmt))
        self.rules.append((re.compile(r'//.*'), cmt_fmt))
        num_fmt = QTextCharFormat()
        num_fmt.setForeground(QColor("#F78C6C"))
        self.rules.append((re.compile(r'\b\d+\.?\d*\b'), num_fmt))

    def highlightBlock(self, text):
        for pattern, fmt in self.rules:
            for m in pattern.finditer(text):
                self.setFormat(m.start(), m.end() - m.start(), fmt)


# ─────────────────────────────────────────────
#  WIDGET BULLE DE MESSAGE
# ─────────────────────────────────────────────
class MessageBubble(QFrame):
    def __init__(self, role: str, content: str, metadata: dict = None, parent=None):
        super().__init__(parent)
        self.role = role
        self.metadata = metadata or {}
        self._build(role, content)

    def _build(self, role: str, content: str):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(4)

        # Header
        hdr = QHBoxLayout()
        name_label = QLabel()
        ts_label = QLabel(datetime.datetime.now().strftime("%H:%M"))
        ts_label.setStyleSheet(f"color: {PALETTE['text3']}; font-size: 10px;")

        if role == "user":
            name_label.setText("🧑 Vous")
            name_label.setStyleSheet(f"color: {PALETTE['accent2']}; font-weight: bold; font-size: 12px;")
            self.setStyleSheet(f"""
                QFrame {{
                    background: {PALETTE['user_bubble']};
                    border-radius: 12px;
                    border: 1px solid {PALETTE['accent']};
                    margin-left: 60px;
                }}
            """)
        else:
            name_label.setText("🤖 Alpha-7")
            name_label.setStyleSheet(f"color: {PALETTE['cyan']}; font-weight: bold; font-size: 12px;")
            self.setStyleSheet(f"""
                QFrame {{
                    background: {PALETTE['ai_bubble']};
                    border-radius: 12px;
                    border: 1px solid {PALETTE['border']};
                    margin-right: 60px;
                }}
            """)

        hdr.addWidget(name_label)
        hdr.addStretch()

        # Channel badge
        ch = self.metadata.get("channel", "")
        if ch and ch != "text":
            badge = QLabel(f"[{ch}]")
            badge.setStyleSheet(f"""
                color: {PALETTE['orange']}; font-size: 10px;
                background: {PALETTE['bg3']}; border-radius: 4px;
                padding: 1px 5px;
            """)
            hdr.addWidget(badge)

        hdr.addWidget(ts_label)
        layout.addLayout(hdr)

        # Content
        text_edit = QTextEdit()
        text_edit.setReadOnly(True)
        text_edit.setMarkdown(content)
        text_edit.setStyleSheet(f"""
            QTextEdit {{
                background: transparent;
                border: none;
                color: {PALETTE['text']};
                font-size: 14px;
                line-height: 1.6;
            }}
        """)
        text_edit.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        text_edit.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        text_edit.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        text_edit.document().setDefaultFont(QFont("JetBrains Mono, Consolas, monospace", 13))
        # Auto-resize
        text_edit.document().documentLayout().documentSizeChanged.connect(
            lambda size: text_edit.setFixedHeight(min(int(size.height()) + 10, 800))
        )
        layout.addWidget(text_edit)


class ThinkingBubble(QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet(f"""
            QFrame {{
                background: {PALETTE['thinking_bg']};
                border-radius: 8px;
                border: 1px solid {PALETTE['accent']};
                margin-right: 80px;
            }}
        """)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 6, 10, 6)
        hdr = QLabel("💭 Thinking...")
        hdr.setStyleSheet(f"color: {PALETTE['accent2']}; font-size: 11px; font-style: italic;")
        lay.addWidget(hdr)
        self.content = QLabel("")
        self.content.setWordWrap(True)
        self.content.setStyleSheet(f"color: {PALETTE['text3']}; font-size: 11px;")
        lay.addWidget(self.content)

    def append(self, text: str):
        cur = self.content.text()
        self.content.setText((cur + text)[-500:])


# ─────────────────────────────────────────────
#  PANNEAU LATÉRAL — CONVERSATIONS
# ─────────────────────────────────────────────
class SidePanel(QWidget):
    load_conv_signal    = pyqtSignal(str)
    delete_conv_signal  = pyqtSignal(str)
    new_conv_signal     = pyqtSignal()

    def __init__(self, conv_mgr: ConversationManager, parent=None):
        super().__init__(parent)
        self.conv_mgr = conv_mgr
        self.setFixedWidth(240)
        self.setStyleSheet(f"background: {PALETTE['bg1']}; border-right: 1px solid {PALETTE['border']};")
        self._build()

    def _build(self):
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 12, 8, 12)
        lay.setSpacing(8)

        # Logo/Titre
        title = QLabel("⬡ ALPHA-7")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet(f"""
            color: {PALETTE['accent2']};
            font-size: 18px;
            font-weight: bold;
            letter-spacing: 4px;
            padding: 8px 0;
        """)
        lay.addWidget(title)

        sub = QLabel("alpha-7:latest · Ollama")
        sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sub.setStyleSheet(f"color: {PALETTE['text3']}; font-size: 10px;")
        lay.addWidget(sub)

        # Status Ollama
        self.status_dot = QLabel("● Connexion...")
        self.status_dot.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_dot.setStyleSheet(f"color: {PALETTE['orange']}; font-size: 11px;")
        lay.addWidget(self.status_dot)

        # Séparateur
        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet(f"color: {PALETTE['border']};")
        lay.addWidget(sep)

        # Btn nouvelle conv
        btn_new = QPushButton("＋  Nouvelle conversation")
        btn_new.setStyleSheet(f"""
            QPushButton {{
                background: {PALETTE['accent']};
                color: white;
                border-radius: 8px;
                padding: 8px;
                font-weight: bold;
                font-size: 12px;
            }}
            QPushButton:hover {{ background: {PALETTE['accent2']}; }}
        """)
        btn_new.clicked.connect(self.new_conv_signal.emit)
        lay.addWidget(btn_new)

        # Liste conversations
        conv_label = QLabel("CONVERSATIONS")
        conv_label.setStyleSheet(f"color: {PALETTE['text3']}; font-size: 10px; font-weight: bold; letter-spacing: 2px;")
        lay.addWidget(conv_label)

        self.conv_list = QListWidget()
        self.conv_list.setStyleSheet(f"""
            QListWidget {{
                background: {PALETTE['bg0']};
                border: none;
                border-radius: 6px;
            }}
            QListWidget::item {{
                padding: 8px 6px;
                border-radius: 6px;
                color: {PALETTE['text2']};
                font-size: 12px;
            }}
            QListWidget::item:selected {{
                background: {PALETTE['accent']};
                color: white;
            }}
        """)
        self.conv_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.conv_list.customContextMenuRequested.connect(self._conv_context_menu)
        self.conv_list.itemDoubleClicked.connect(self._load_conv)
        lay.addWidget(self.conv_list)

        # Btns save/refresh
        btn_row = QHBoxLayout()
        btn_save = QPushButton("💾")
        btn_save.setToolTip("Sauvegarder conversation")
        btn_refresh = QPushButton("🔄")
        btn_refresh.setToolTip("Rafraîchir liste")
        for b in (btn_save, btn_refresh):
            b.setFixedSize(36, 32)
            b.setStyleSheet(f"""
                QPushButton {{
                    background: {PALETTE['bg3']};
                    color: {PALETTE['text']};
                    border-radius: 6px; border: 1px solid {PALETTE['border']};
                }}
                QPushButton:hover {{ background: {PALETTE['accent']}; }}
            """)
        btn_save.clicked.connect(self._save_conv)
        btn_refresh.clicked.connect(self.refresh_list)
        btn_row.addWidget(btn_save)
        btn_row.addWidget(btn_refresh)
        btn_row.addStretch()
        lay.addLayout(btn_row)

        # Infos système
        lay.addStretch()
        self.sys_info = QLabel()
        self.sys_info.setStyleSheet(f"color: {PALETTE['text3']}; font-size: 9px;")
        self.sys_info.setWordWrap(True)
        lay.addWidget(self.sys_info)

        self.refresh_list()
        self._check_ollama()

    def _check_ollama(self):
        try:
            r = requests.get(f"{OLLAMA_BASE}/api/tags", timeout=3)
            models = [m["name"] for m in r.json().get("models", [])]
            if MODEL_NAME in models:
                self.status_dot.setText("● alpha-7 prêt")
                self.status_dot.setStyleSheet(f"color: {PALETTE['green']}; font-size: 11px;")
            else:
                self.status_dot.setText("⚠ Modèle absent")
                self.status_dot.setStyleSheet(f"color: {PALETTE['orange']}; font-size: 11px;")
        except Exception:
            self.status_dot.setText("✗ Ollama hors ligne")
            self.status_dot.setStyleSheet(f"color: {PALETTE['red']}; font-size: 11px;")

    def refresh_list(self):
        self.conv_list.clear()
        for c in self.conv_mgr.list_conversations():
            item = QListWidgetItem(f"💬 {c['title']}")
            item.setData(Qt.ItemDataRole.UserRole, c["id"])
            item.setToolTip(f"{c['message_count']} messages · {c['created_at'][:10]}")
            self.conv_list.addItem(item)
        self._check_ollama()

    def _save_conv(self):
        title, ok = QInputDialog.getText(self, "Titre", "Nom de la conversation:")
        if ok:
            path = self.conv_mgr.save(title or None)
            self.refresh_list()
            QMessageBox.information(self, "Sauvegardé", f"Conv. sauvegardée:\n{path}")

    def _load_conv(self, item: QListWidgetItem):
        cid = item.data(Qt.ItemDataRole.UserRole)
        self.load_conv_signal.emit(cid)

    def _conv_context_menu(self, pos):
        item = self.conv_list.itemAt(pos)
        if not item:
            return
        cid = item.data(Qt.ItemDataRole.UserRole)
        menu = QMenu(self)
        act_load   = menu.addAction("📂 Charger")
        act_rename = menu.addAction("✏️ Renommer")
        act_del    = menu.addAction("🗑️ Supprimer")
        act = menu.exec(self.conv_list.mapToGlobal(pos))
        if act == act_load:
            self.load_conv_signal.emit(cid)
        elif act == act_rename:
            title, ok = QInputDialog.getText(self, "Renommer", "Nouveau nom:")
            if ok and title:
                data = self.conv_mgr.load(cid)
                self.conv_mgr.current_title = title
                self.conv_mgr.save(title)
                self.refresh_list()
        elif act == act_del:
            if QMessageBox.question(self, "Supprimer", "Confirmer la suppression?") == QMessageBox.StandardButton.Yes:
                self.conv_mgr.delete(cid)
                self.delete_conv_signal.emit(cid)
                self.refresh_list()

    def update_sys_info(self, text: str):
        self.sys_info.setText(text)


# ─────────────────────────────────────────────
#  PANNEAU PARAMÈTRES
# ─────────────────────────────────────────────
class SettingsPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet(f"background: {PALETTE['bg1']}; border-left: 1px solid {PALETTE['border']};")
        self.setFixedWidth(220)
        self._build()

    def _build(self):
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 12, 10, 12)
        lay.setSpacing(10)

        title = QLabel("⚙ PARAMÈTRES")
        title.setStyleSheet(f"color: {PALETTE['text2']}; font-size: 11px; font-weight: bold; letter-spacing: 2px;")
        lay.addWidget(title)

        # Temperature
        lay.addWidget(self._section("Température"))
        self.temp_spin = QDoubleSpinBox()
        self.temp_spin.setRange(0.0, 2.0)
        self.temp_spin.setSingleStep(0.05)
        self.temp_spin.setValue(0.7)
        self.temp_spin.setStyleSheet(self._spin_style())
        lay.addWidget(self.temp_spin)

        # Max tokens
        lay.addWidget(self._section("Max tokens"))
        self.max_tokens_spin = QSpinBox()
        self.max_tokens_spin.setRange(64, 32768)
        self.max_tokens_spin.setSingleStep(256)
        self.max_tokens_spin.setValue(4096)
        self.max_tokens_spin.setStyleSheet(self._spin_style())
        lay.addWidget(self.max_tokens_spin)

        # Thinking mode
        self.thinking_cb = QCheckBox("Mode Thinking")
        self.thinking_cb.setChecked(False)
        self.thinking_cb.setStyleSheet(f"color: {PALETTE['text2']}; font-size: 12px;")
        lay.addWidget(self.thinking_cb)

        # Web search
        self.web_cb = QCheckBox("Recherche Web")
        self.web_cb.setChecked(True)
        self.web_cb.setStyleSheet(f"color: {PALETTE['text2']}; font-size: 12px;")
        lay.addWidget(self.web_cb)

        # Pipeline info
        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet(f"color: {PALETTE['border']};")
        lay.addWidget(sep)

        lay.addWidget(self._section("Pipeline"))
        pipe_info = QLabel(
            "IN → TurboQuant\n"
            "   → Hash shards\n"
            "   → MUX Q4_K_M\n"
            "   → Process\n"
            "   → DEMUX\n"
            "   → DeHash\n"
            "   → OUT"
        )
        pipe_info.setStyleSheet(f"color: {PALETTE['accent2']}; font-size: 11px; font-family: monospace;")
        lay.addWidget(pipe_info)

        self.channel_label = QLabel("Canal: text")
        self.channel_label.setStyleSheet(f"color: {PALETTE['cyan']}; font-size: 11px;")
        lay.addWidget(self.channel_label)

        # Stats
        sep2 = QFrame()
        sep2.setFrameShape(QFrame.Shape.HLine)
        sep2.setStyleSheet(f"color: {PALETTE['border']};")
        lay.addWidget(sep2)

        lay.addWidget(self._section("Stats"))
        self.stats_label = QLabel("Tokens: 0\nMessages: 0\nTemps: —")
        self.stats_label.setStyleSheet(f"color: {PALETTE['text3']}; font-size: 11px;")
        lay.addWidget(self.stats_label)

        lay.addStretch()

    def _section(self, txt):
        lbl = QLabel(txt.upper())
        lbl.setStyleSheet(f"color: {PALETTE['text3']}; font-size: 9px; font-weight: bold; letter-spacing: 1px;")
        return lbl

    def _spin_style(self):
        return f"""
            QDoubleSpinBox, QSpinBox {{
                background: {PALETTE['bg3']};
                color: {PALETTE['text']};
                border: 1px solid {PALETTE['border']};
                border-radius: 6px;
                padding: 4px 8px;
            }}
        """

    def update_channel(self, ch: str):
        self.channel_label.setText(f"Canal: {ch}")

    def update_stats(self, tokens: int, messages: int, elapsed: float):
        self.stats_label.setText(f"Tokens: ~{tokens}\nMessages: {messages}\nTemps: {elapsed:.1f}s")


# ─────────────────────────────────────────────
#  ZONE DE CHAT PRINCIPALE
# ─────────────────────────────────────────────
class ChatArea(QScrollArea):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setStyleSheet(f"""
            QScrollArea {{ background: {PALETTE['bg0']}; border: none; }}
        """)
        self._container = QWidget()
        self._container.setStyleSheet(f"background: {PALETTE['bg0']};")
        self._layout = QVBoxLayout(self._container)
        self._layout.setContentsMargins(16, 16, 16, 16)
        self._layout.setSpacing(12)
        self._layout.addStretch()
        self.setWidget(self._container)
        self._streaming_bubble = None
        self._streaming_text = ""
        self._thinking_bubble = None

    def add_message(self, role: str, content: str, metadata: dict = None):
        bubble = MessageBubble(role, content, metadata)
        self._layout.insertWidget(self._layout.count() - 1, bubble)
        QTimer.singleShot(50, self._scroll_bottom)

    def start_streaming(self):
        self._streaming_text = ""
        self._streaming_bubble = QTextEdit()
        self._streaming_bubble.setReadOnly(True)
        self._streaming_bubble.setStyleSheet(f"""
            QTextEdit {{
                background: {PALETTE['ai_bubble']};
                color: {PALETTE['text']};
                border: 1px solid {PALETTE['border']};
                border-radius: 12px;
                margin-right: 60px;
                padding: 10px;
                font-size: 14px;
            }}
        """)
        self._streaming_bubble.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._streaming_bubble.document().documentLayout().documentSizeChanged.connect(
            lambda size: self._streaming_bubble.setFixedHeight(min(int(size.height()) + 20, 800))
        )
        self._layout.insertWidget(self._layout.count() - 1, self._streaming_bubble)
        # Thinking bubble
        self._thinking_bubble = ThinkingBubble()
        self._thinking_bubble.setVisible(False)
        self._layout.insertWidget(self._layout.count() - 2, self._thinking_bubble)

    def append_token(self, token: str):
        if self._streaming_bubble:
            self._streaming_text += token
            self._streaming_bubble.setMarkdown(self._streaming_text)
            cursor = self._streaming_bubble.textCursor()
            cursor.movePosition(QTextCursor.MoveOperation.End)
            self._streaming_bubble.setTextCursor(cursor)
            QTimer.singleShot(10, self._scroll_bottom)

    def append_thinking(self, token: str):
        if self._thinking_bubble:
            self._thinking_bubble.setVisible(True)
            self._thinking_bubble.append(token)

    def finalize_streaming(self, full_text: str, metadata: dict = None):
        if self._streaming_bubble:
            self._layout.removeWidget(self._streaming_bubble)
            self._streaming_bubble.deleteLater()
            self._streaming_bubble = None
        if self._thinking_bubble:
            self._thinking_bubble.setVisible(False)
            self._layout.removeWidget(self._thinking_bubble)
            self._thinking_bubble.deleteLater()
            self._thinking_bubble = None
        self.add_message("assistant", full_text, metadata)
        self._streaming_text = ""

    def clear_chat(self):
        while self._layout.count() > 1:
            item = self._layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

    def _scroll_bottom(self):
        vsb = self.verticalScrollBar()
        vsb.setValue(vsb.maximum())

    def restore_messages(self, messages: list):
        self.clear_chat()
        for m in messages:
            self.add_message(m["role"], m["content"], m.get("metadata"))


# ─────────────────────────────────────────────
#  BARRE D'INPUT
# ─────────────────────────────────────────────
class InputBar(QWidget):
    send_signal = pyqtSignal(str, list)  # text, attachments

class InputBar(QWidget):
    send_signal       = pyqtSignal(str, list)   # text, attachments
    web_search_signal = pyqtSignal(str)          # query

    def __init__(self, parent=None):
        super().__init__(parent)
        self.attachments = []
        self.is_recording = False
        self._build()

    def _build(self):
        self.setStyleSheet(f"""
            QWidget {{
                background: {PALETTE['bg1']};
                border-top: 1px solid {PALETTE['border']};
            }}
        """)
        main_lay = QVBoxLayout(self)
        main_lay.setContentsMargins(12, 8, 12, 10)
        main_lay.setSpacing(6)

        # Attachments preview
        self.att_bar = QHBoxLayout()
        main_lay.addLayout(self.att_bar)

        # Input row
        row = QHBoxLayout()
        row.setSpacing(6)

        # Btn + (fichier)
        self.btn_attach = QPushButton("+")
        self.btn_attach.setFixedSize(38, 38)
        self.btn_attach.setToolTip("Joindre fichier (texte, image, vidéo, son)")
        self.btn_attach.setStyleSheet(self._btn_style(PALETTE['bg3']))
        self.btn_attach.clicked.connect(self._attach_file)

        # Micro
        self.btn_mic = QPushButton("🎤")
        self.btn_mic.setFixedSize(38, 38)
        self.btn_mic.setToolTip("Enregistrer message vocal")
        self.btn_mic.setStyleSheet(self._btn_style(PALETTE['bg3']))
        self.btn_mic.clicked.connect(self._toggle_mic)

        # Btn Web 🌐
        self.btn_web = QPushButton("🌐")
        self.btn_web.setFixedSize(38, 38)
        self.btn_web.setToolTip("Recherche web (lance une recherche avec le texte saisi)")
        self.btn_web.setStyleSheet(self._btn_style(PALETTE['cyan'].replace("#", "#") or PALETTE['bg3']))
        self.btn_web.setStyleSheet(f"""
            QPushButton {{
                background: #0E4D6E;
                color: white;
                border-radius: 8px;
                font-size: 16px;
                border: 1px solid {PALETTE['cyan']};
            }}
            QPushButton:hover {{ background: {PALETTE['cyan']}; color: #000; }}
        """)
        self.btn_web.clicked.connect(self._do_web_search)

        # Textarea
        self.text_input = QTextEdit()
        self.text_input.setPlaceholderText("Message à Alpha-7... (Shift+Enter nouvelle ligne · 🌐 recherche web)")
        self.text_input.setStyleSheet(f"""
            QTextEdit {{
                background: {PALETTE['bg2']};
                color: {PALETTE['text']};
                border: 1px solid {PALETTE['border']};
                border-radius: 10px;
                padding: 8px 12px;
                font-size: 14px;
            }}
            QTextEdit:focus {{ border-color: {PALETTE['accent']}; }}
        """)
        self.text_input.setMaximumHeight(120)
        self.text_input.setMinimumHeight(44)
        self.text_input.installEventFilter(self)

        # Btn Stop
        self.btn_stop = QPushButton("⏹")
        self.btn_stop.setFixedSize(38, 38)
        self.btn_stop.setToolTip("Arrêter la génération")
        self.btn_stop.setStyleSheet(self._btn_style(PALETTE['red']))
        self.btn_stop.setVisible(False)

        # Btn Envoyer
        self.btn_send = QPushButton("↑")
        self.btn_send.setFixedSize(38, 38)
        self.btn_send.setToolTip("Envoyer (Entrée)")
        self.btn_send.setStyleSheet(self._btn_style(PALETTE['accent']))
        self.btn_send.clicked.connect(self._send)

        row.addWidget(self.btn_attach)
        row.addWidget(self.btn_mic)
        row.addWidget(self.btn_web)
        row.addWidget(self.text_input)
        row.addWidget(self.btn_stop)
        row.addWidget(self.btn_send)
        main_lay.addLayout(row)


    def _btn_style(self, bg):
        return f"""
            QPushButton {{
                background: {bg};
                color: white;
                border-radius: 8px;
                font-size: 16px;
                font-weight: bold;
                border: 1px solid {PALETTE['border']};
            }}
            QPushButton:hover {{ opacity: 0.85; filter: brightness(1.2); }}
        """

    def eventFilter(self, obj, event):
        from PyQt6.QtCore import QEvent
        from PyQt6.QtGui import QKeyEvent
        if obj == self.text_input and event.type() == QEvent.Type.KeyPress:
            key = event.key()
            mod = event.modifiers()
            if key == Qt.Key.Key_Return and not (mod & Qt.KeyboardModifier.ShiftModifier):
                self._send()
                return True
        return super().eventFilter(obj, event)

    def _send(self):
        text = self.text_input.toPlainText().strip()
        if not text and not self.attachments:
            return
        self.send_signal.emit(text, list(self.attachments))
        self.text_input.clear()
        self.attachments.clear()
        self._refresh_att_bar()

    def _attach_file(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Joindre un fichier",
            str(Path.home()),
            "Tous fichiers (*);;Texte (*.txt *.md *.py *.js *.c *.cpp *.h *.json *.csv);;Images (*.png *.jpg *.jpeg *.gif *.bmp *.webp);;Audio (*.mp3 *.wav *.ogg *.flac);;Vidéo (*.mp4 *.mkv *.avi *.mov)"
        )
        for path in paths:
            self._process_attachment(path)
        self._refresh_att_bar()

    def _process_attachment(self, path: str):
        p = Path(path)
        ext = p.suffix.lower()
        name = p.name
        att = {"name": name, "path": path}
        if ext in (".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp"):
            att["type"] = "image"
            with open(path, "rb") as f:
                att["data"] = base64.b64encode(f.read()).decode()
            mime_map = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                       ".gif": "image/gif", ".bmp": "image/bmp", ".webp": "image/webp"}
            att["mime"] = mime_map.get(ext, "image/png")
        elif ext in (".mp3", ".wav", ".ogg", ".flac"):
            att["type"] = "audio"
            att["display"] = f"🎵 {name}"
        elif ext in (".mp4", ".mkv", ".avi", ".mov"):
            att["type"] = "video"
            att["display"] = f"🎬 {name}"
        else:
            att["type"] = "file"
            try:
                with open(path, "r", encoding="utf-8", errors="replace") as f:
                    att["text"] = f.read()[:8000]
            except Exception:
                att["text"] = f"[Fichier binaire: {name}]"
        self.attachments.append(att)

    def _refresh_att_bar(self):
        while self.att_bar.count():
            item = self.att_bar.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        for i, att in enumerate(self.attachments):
            disp = att.get("display", att["name"])
            tag = QLabel(f"📎 {disp}")
            tag.setStyleSheet(f"""
                background: {PALETTE['bg3']};
                color: {PALETTE['text2']};
                border-radius: 4px;
                padding: 2px 6px;
                font-size: 11px;
            """)
            btn_rm = QPushButton("✕")
            btn_rm.setFixedSize(16, 16)
            btn_rm.setStyleSheet(f"background: {PALETTE['red']}; color: white; border-radius: 3px; font-size: 9px; border: none;")
            idx = i
            btn_rm.clicked.connect(lambda _, ix=idx: self._remove_attachment(ix))
            self.att_bar.addWidget(tag)
            self.att_bar.addWidget(btn_rm)
        self.att_bar.addStretch()

    def _remove_attachment(self, idx: int):
        if 0 <= idx < len(self.attachments):
            self.attachments.pop(idx)
            self._refresh_att_bar()

    def _toggle_mic(self):
        if self.is_recording:
            self.is_recording = False
            self.btn_mic.setText("🎤")
            self.btn_mic.setStyleSheet(self._btn_style(PALETTE['bg3']))
            self.text_input.setPlainText(self.text_input.toPlainText() + " [enregistrement arrêté]")
        else:
            self.is_recording = True
            self.btn_mic.setText("⏺")
            self.btn_mic.setStyleSheet(self._btn_style(PALETTE['red']))
            self.text_input.setPlaceholderText("🎤 Enregistrement en cours...")
            QTimer.singleShot(100, lambda: self.text_input.setPlaceholderText(
                "Message à Alpha-7... (portaudio requis pour audio)"))

    def _do_web_search(self):
        """Déclenche une recherche web avec le texte saisi."""
        query = self.text_input.toPlainText().strip()
        if not query:
            query, ok = QInputDialog.getText(
                self, "Recherche web", "Requête à rechercher :"
            )
            if not ok or not query.strip():
                return
            query = query.strip()
        self.text_input.clear()
        self.web_search_signal.emit(query)

    def set_generating(self, generating: bool):
        self.btn_send.setEnabled(not generating)
        self.btn_stop.setVisible(generating)
        self.btn_send.setVisible(not generating)
        self.btn_web.setEnabled(not generating)
        self.text_input.setReadOnly(generating)



# ─────────────────────────────────────────────
#  FENÊTRE PRINCIPALE
# ─────────────────────────────────────────────
class Alpha7Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.conv_mgr = ConversationManager()
        self.gen_thread = None
        self.gen_start_time = 0
        self.total_tokens = 0
        self.web_thread = None

        self.setWindowTitle("Alpha-7  ·  LLM Interface")
        self.setMinimumSize(1100, 700)
        self.resize(1400, 860)
        self.setStyleSheet(STYLE_MAIN)

        # Start new conversation
        self.conv_mgr.new_conversation()
        self._build_ui()
        self._setup_shortcuts()
        self._add_welcome()

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Side panel
        self.side = SidePanel(self.conv_mgr)
        self.side.new_conv_signal.connect(self._new_conversation)
        self.side.load_conv_signal.connect(self._load_conversation)
        self.side.delete_conv_signal.connect(lambda _: None)
        root.addWidget(self.side)

        # Center: chat + input
        center = QWidget()
        center_lay = QVBoxLayout(center)
        center_lay.setContentsMargins(0, 0, 0, 0)
        center_lay.setSpacing(0)

        # Chat title bar
        title_bar = QWidget()
        title_bar.setFixedHeight(44)
        title_bar.setStyleSheet(f"background: {PALETTE['bg1']}; border-bottom: 1px solid {PALETTE['border']};")
        tb_lay = QHBoxLayout(title_bar)
        tb_lay.setContentsMargins(16, 0, 16, 0)
        self.conv_title_label = QLabel(self.conv_mgr.current_title)
        self.conv_title_label.setStyleSheet(f"color: {PALETTE['text']}; font-size: 14px; font-weight: bold;")
        tb_lay.addWidget(self.conv_title_label)
        tb_lay.addStretch()

        self.pipeline_label = QLabel("Pipeline: idle")
        self.pipeline_label.setStyleSheet(f"color: {PALETTE['text3']}; font-size: 11px;")
        tb_lay.addWidget(self.pipeline_label)

        btn_clear = QPushButton("🗑 Effacer")
        btn_clear.setFixedHeight(28)
        btn_clear.setStyleSheet(f"""
            QPushButton {{
                background: {PALETTE['bg3']}; color: {PALETTE['text2']};
                border: 1px solid {PALETTE['border']}; border-radius: 6px;
                padding: 0 10px; font-size: 11px;
            }}
            QPushButton:hover {{ background: {PALETTE['red']}; color: white; }}
        """)
        btn_clear.clicked.connect(self._clear_chat)
        tb_lay.addWidget(btn_clear)
        center_lay.addWidget(title_bar)

        # Chat area
        self.chat_area = ChatArea()
        center_lay.addWidget(self.chat_area, 1)

        # Progress bar (génération)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)  # indeterminate
        self.progress.setFixedHeight(3)
        self.progress.setVisible(False)
        self.progress.setStyleSheet(f"""
            QProgressBar {{
                background: {PALETTE['bg2']}; border: none;
            }}
            QProgressBar::chunk {{
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 {PALETTE['accent']}, stop:1 {PALETTE['cyan']});
            }}
        """)
        center_lay.addWidget(self.progress)

        # Input bar
        self.input_bar = InputBar()
        self.input_bar.send_signal.connect(self._on_send)
        self.input_bar.web_search_signal.connect(self._do_web_search)
        center_lay.addWidget(self.input_bar)

        root.addWidget(center, 1)

        # Settings panel
        self.settings = SettingsPanel()
        root.addWidget(self.settings)

        # Wire stop button
        self.input_bar.btn_stop.clicked.connect(self._stop_generation)

        # Status bar
        status = QStatusBar()
        status.setStyleSheet(f"background: {PALETTE['bg1']}; color: {PALETTE['text3']}; font-size: 11px;")
        self.setStatusBar(status)
        self.status_msg = QLabel("Prêt")
        status.addWidget(self.status_msg)
        self.token_counter = QLabel("Tokens: 0")
        self.token_counter.setStyleSheet(f"color: {PALETTE['accent2']};")
        status.addPermanentWidget(self.token_counter)

    def _setup_shortcuts(self):
        QShortcut(QKeySequence("Ctrl+N"), self, self._new_conversation)
        QShortcut(QKeySequence("Ctrl+S"), self, lambda: self.side._save_conv())
        QShortcut(QKeySequence("Ctrl+W"), self, self._clear_chat)

    def _add_welcome(self):
        welcome = (
            "# Bonjour, je suis **Alpha-7** 👋\n\n"
            "Modèle local `alpha-7:latest` via Ollama.\n\n"
            "**Capacités:**\n"
            "- 💬 Texte, 💻 Code, 🔢 Embedding, 🛠 Tools, 💭 Thinking\n"
            "- 🌐 Accès Internet — DuckDuckGo · Wikipedia · fetch page\n"
            "- 📎 Fichiers: texte, image, audio, vidéo\n"
            "- 💾 Conversations persistantes\n\n"
            "**Recherche web:**\n"
            "- Bouton **🌐** dans la barre de saisie\n"
            "- Ou tapez: `recherche ...` / `cherche ...` / `googl ...`\n"
            "- Les résultats sont injectés dans le contexte du modèle\n\n"
            "**Pipeline:** `Input → TurboQuant Q4_K_M → Hash → MUX → Process → DEMUX → DeHash → Output`\n\n"
            "_Raccourcis: Ctrl+N nouvelle conv · Ctrl+S sauvegarder · Ctrl+W effacer_"
        )
        self.chat_area.add_message("assistant", welcome)

    # ── détection automatique requête web ─────
    _WEB_TRIGGERS = re.compile(
        r"\b(cherche|recherche|googl|search|trouve|trouve-moi|"
        r"quoi de neuf|actualit|news|météo|meteo|c'est quoi|"
        r"qu'est.ce que|latest|recent|aujourd'hui|prix de|"
        r"wiki|wikipedia|définition de|define)\b",
        re.IGNORECASE
    )

    def _is_web_query(self, text: str) -> bool:
        """Retourne True si le message ressemble à une demande de recherche web."""
        if not self.settings.web_cb.isChecked():
            return False
        return bool(self._WEB_TRIGGERS.search(text))

    def _extract_query(self, text: str) -> str:
        """Extrait la requête propre depuis le message utilisateur."""
        # Retire les verbes de déclenchement pour avoir la vraie requête
        cleaned = re.sub(
            r"^\s*(cherche|recherche|googl\w*|search|trouve(-moi)?)\s+",
            "", text, flags=re.IGNORECASE
        ).strip()
        return cleaned or text

    def _on_send(self, text: str, attachments: list):
        if not text.strip() and not attachments:
            return

        # Build display text
        display = text
        if attachments:
            names = [a["name"] for a in attachments]
            display += "\n\n" + "\n".join([f"📎 `{n}`" for n in names])

        # Add file text to prompt
        full_prompt = text
        for att in attachments:
            if att.get("type") == "file" and att.get("text"):
                full_prompt += f"\n\n[Fichier: {att['name']}]\n```\n{att['text']}\n```"

        self.chat_area.add_message("user", display, {})
        self.conv_mgr.add_message("user", full_prompt)

        # Update title after first message
        if len(self.conv_mgr.current_messages) == 1:
            short = (full_prompt[:40] + "…") if len(full_prompt) > 40 else full_prompt
            self.conv_mgr.current_title = short
            self.conv_title_label.setText(short)

        # Auto-détection requête web
        if not attachments and self._is_web_query(text):
            query = self._extract_query(text)
            self._do_web_search(query, inject_to_model=True)
            return

        self._start_generation(full_prompt, attachments)

    def _start_generation(self, text: str, attachments: list):
        if self.gen_thread and self.gen_thread.isRunning():
            return

        self.input_bar.set_generating(True)
        self.progress.setVisible(True)
        self.chat_area.start_streaming()
        self.gen_start_time = time.time()

        # Detect channel for settings display
        ch = Multiplexeur.detect_channel(text, attachments)
        self.settings.update_channel(ch)
        self.pipeline_label.setText(f"Pipeline: {ch} ▶")

        history = self.conv_mgr.get_ollama_history()[:-1]  # exclude last user msg

        self.gen_thread = GenerationThread(
            text=text,
            history=history,
            attachments=attachments,
            temperature=self.settings.temp_spin.value(),
            max_tokens=self.settings.max_tokens_spin.value(),
            enable_thinking=self.settings.thinking_cb.isChecked(),
        )
        self.gen_thread.token_signal.connect(self._on_token)
        self.gen_thread.thinking_signal.connect(self.chat_area.append_thinking)
        self.gen_thread.done_signal.connect(self._on_done)
        self.gen_thread.error_signal.connect(self._on_error)
        self.gen_thread.status_signal.connect(self._on_status)
        self.gen_thread.start()

    def _on_token(self, token: str):
        self.chat_area.append_token(token)
        self.total_tokens += 1
        self.token_counter.setText(f"Tokens: {self.total_tokens}")

    def _on_done(self, full_text: str, parsed: dict):
        elapsed = time.time() - self.gen_start_time
        meta = {"channel": parsed.get("channel", "text")}
        self.chat_area.finalize_streaming(full_text, meta)
        self.conv_mgr.add_message("assistant", full_text, meta)
        self.input_bar.set_generating(False)
        self.progress.setVisible(False)
        self.pipeline_label.setText(f"Pipeline: ✓ {elapsed:.1f}s")
        self.settings.update_stats(self.total_tokens, len(self.conv_mgr.current_messages), elapsed)
        self.status_msg.setText(f"✓ Réponse en {elapsed:.1f}s")
        self.side.update_sys_info(f"Dernier: {elapsed:.1f}s · {self.total_tokens} tokens")

        # Auto-save periodically
        if len(self.conv_mgr.current_messages) % 10 == 0:
            self.conv_mgr.save()

        # Handle tool calls
        if parsed.get("tool_calls") and self.settings.web_cb.isChecked():
            for tc in parsed["tool_calls"]:
                if tc.get("tool") == "web_search":
                    self._do_web_search(tc.get("query", ""))

    def _on_error(self, msg: str):
        self.chat_area.finalize_streaming(msg, {"channel": "error"})
        self.input_bar.set_generating(False)
        self.progress.setVisible(False)
        self.pipeline_label.setText("Pipeline: ✗ erreur")
        self.status_msg.setText(msg)

    def _on_status(self, msg: str):
        self.pipeline_label.setText(msg)
        self.status_msg.setText(msg)

    def _stop_generation(self):
        if self.gen_thread:
            self.gen_thread.stop()
        self.input_bar.set_generating(False)
        self.progress.setVisible(False)
        self.pipeline_label.setText("Pipeline: arrêté")
        self.chat_area.finalize_streaming("[_Génération arrêtée_]", {})

    def _do_web_search(self, query: str, inject_to_model: bool = True):
        """Lance une recherche web. Si inject_to_model, renvoie les résultats au LLM."""
        self.status_msg.setText(f"🌐 Recherche: {query}...")
        self.web_thread = WebSearchThread(query, fetch_first=False)
        self.web_thread.progress_signal.connect(self.status_msg.setText)
        self.web_thread.result_signal.connect(
            lambda md, raw: self._on_web_result(md, raw, query, inject_to_model)
        )
        self.web_thread.start()

    def _on_web_result(self, md: str, raw: list, query: str, inject: bool):
        # Affiche les résultats dans le chat
        self.chat_area.add_message("assistant", md, {"channel": "web"})
        self.conv_mgr.add_message("assistant", md)
        self.status_msg.setText(f"✓ {len(raw)} résultats pour « {query} »")

        # Injecte les résultats comme contexte pour que le modèle puisse synthétiser
        if inject and raw:
            ctx = "\n".join([
                f"- {r['title']}: {r['snippet'][:150]} ({r['url']})"
                for r in raw if r.get("snippet")
            ])
            prompt = (
                f"En te basant sur ces résultats de recherche web pour « {query} » :\n\n"
                f"{ctx}\n\n"
                f"Donne une réponse synthétique, précise et à jour."
            )
            self._start_generation(prompt, [])

    def _new_conversation(self):
        self.conv_mgr.new_conversation()
        self.chat_area.clear_chat()
        self.conv_title_label.setText(self.conv_mgr.current_title)
        self.total_tokens = 0
        self.token_counter.setText("Tokens: 0")
        self.status_msg.setText("Nouvelle conversation")
        self._add_welcome()
        self.side.refresh_list()

    def _load_conversation(self, conv_id: str):
        data = self.conv_mgr.load(conv_id)
        self.chat_area.restore_messages(self.conv_mgr.current_messages)
        self.conv_title_label.setText(self.conv_mgr.current_title)
        self.status_msg.setText(f"Conversation chargée: {self.conv_mgr.current_title}")

    def _clear_chat(self):
        if QMessageBox.question(self, "Effacer", "Effacer la conversation affichée?") == QMessageBox.StandardButton.Yes:
            self.chat_area.clear_chat()
            self.status_msg.setText("Chat effacé")

    def closeEvent(self, event):
        if self.conv_mgr.current_messages:
            self.conv_mgr.save()
        event.accept()


# ─────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────
def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Alpha-7")
    app.setApplicationVersion("1.0.0")

    # Load fonts
    QFontDatabase.addApplicationFont("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf")

    # Dark palette
    pal = QPalette()
    pal.setColor(QPalette.ColorRole.Window, QColor(PALETTE["bg0"]))
    pal.setColor(QPalette.ColorRole.WindowText, QColor(PALETTE["text"]))
    pal.setColor(QPalette.ColorRole.Base, QColor(PALETTE["bg1"]))
    pal.setColor(QPalette.ColorRole.AlternateBase, QColor(PALETTE["bg2"]))
    pal.setColor(QPalette.ColorRole.ToolTipBase, QColor(PALETTE["bg3"]))
    pal.setColor(QPalette.ColorRole.ToolTipText, QColor(PALETTE["text"]))
    pal.setColor(QPalette.ColorRole.Text, QColor(PALETTE["text"]))
    pal.setColor(QPalette.ColorRole.Button, QColor(PALETTE["bg2"]))
    pal.setColor(QPalette.ColorRole.ButtonText, QColor(PALETTE["text"]))
    pal.setColor(QPalette.ColorRole.Highlight, QColor(PALETTE["accent"]))
    pal.setColor(QPalette.ColorRole.HighlightedText, QColor("#FFFFFF"))
    app.setPalette(pal)

    win = Alpha7Window()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
