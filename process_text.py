# -*- coding: utf-8 -*-
"""
Unified text extraction & counting for multiple formats.
Exactly preserves your original tokenization/stopwords/ngram behavior.

Public API surface (used by other modules):
  - extract_items_from_path(path: Path) -> List[Tuple[str, str]]
      Extracts ALL supported texts from a file (leaf or archive), with nested
      archive recursion. Returns [(basename_no_ext, plain_text)].

  - extract_items_from_member(name: str, data: bytes, depth: int = 0)
      Lower-level version for recursion: same return as above.

  - PROCESSABLE_EXTS, ARCHIVE_EXTS, MIN_TEXT_BYTES, MAX_ARCHIVE_DEPTH
      Constants for callers.

  - process_path(path: str, claim_basename: Callable[[str], bool])
      Your original n-gram entry point (unchanged semantics).

Notes:
- MOBI handled via the PyPI 'mobi' package; EXTH spam is suppressed at the call
  site inside mobi itself, but we fail loudly on true errors.
- EPUB uses ebooklib + lxml; spine order respected when present.
- RTF uses striprtf.
- PDF (only when produced by MOBI/EPUB fallbacks) uses pdfminer.six if present,
  otherwise silently skips PDF fallback.
"""

from __future__ import annotations

import io
import os
import re
import zipfile
import urllib.parse
import shutil
import logging
import importlib
import subprocess
from tempfile import TemporaryDirectory
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Tuple
from collections import Counter
from io import BytesIO, StringIO

DEBUG_PT         = "0"  # verbose debug for extractors
MOBI_KEEP_TMP    = "0"       # keep mobi temp dir for inspection
MOBI_STRICT      = "0"         # raise on mobi with no candidates
logger = logging.getLogger("process_text")
if DEBUG_PT and not logger.handlers:
    logging.basicConfig(level=logging.DEBUG, format="[process_text] %(message)s")

# saving controls (set by main.py)
SAVE_PROCESSED      = os.getenv("SAVE_PROCESSED", "0")       # "1" to enable


# ── Core constants exported ────────────────────────────────────────────────────

PROCESSABLE_EXTS = {".txt", ".rtf", ".epub", ".mobi"}
ARCHIVE_EXTS     = {".zip", ".rar", ".7z"}

MIN_TEXT_BYTES     = 30 * 1024   # after extraction
MAX_ARCHIVE_DEPTH  = 3           # safety cap for nested archives

# ── Your original settings (for n-gram pipeline) ───────────────────────────────
from nltk.corpus import stopwords
STOP_WORDS = set(stopwords.words("english"))
TOKEN_RE   = re.compile(r"[a-zA-Z']+")
GUTEN_RE   = re.compile(r"gutenberg", re.IGNORECASE)



# ── Utilities ──────────────────────────────────────────────────────────────────

def _debug(msg: str):
    if DEBUG_PT:
        logger.debug(msg)

def _ls_tree(root: Path, max_entries: int = 200) -> str:
    """Return a small ls-style listing for debugging."""
    lines = []
    count = 0
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        t = "d" if p.is_dir() else "f"
        lines.append(f"{t}\t{rel}")
        count += 1
        if count >= max_entries:
            lines.append("… (truncated)")
            break
    return "\n".join(lines) if lines else "(empty)"

def _lazy_import(modname: str, pip_name: str):
    try:
        return importlib.import_module(modname)
    except Exception as e:
        raise RuntimeError(f"Missing dependency '{pip_name}'. Install with: pip install {pip_name}") from e

def _basename_key(name: str) -> str:
    """De-dupe key = filename (basename) with extension stripped."""
    return Path(name).name.rsplit(".", 1)[0]

def _decode_bytes(data: bytes) -> str:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("latin-1", errors="ignore")

def _external_7z_list_to_bytes(archive_path: Path) -> List[Tuple[str, bytes]]:
    """
    Use system '7z x' to extract to a temp dir, then read files back to bytes.
    Requires 7z in PATH. Returns list of (relative_name, bytes).
    """
    results: List[Tuple[str, bytes]] = []
    with TemporaryDirectory() as td:
        out_dir = Path(td) / "out"
        out_dir.mkdir(parents=True, exist_ok=True)
        # -bd = no progress, -y = assume Yes on all queries, -oDIR = output dir
        cmd = ["7z", "x", "-bd", "-y", f"-o{out_dir}", str(archive_path)]
        try:
            run = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except FileNotFoundError:
            raise RuntimeError("7z not found in PATH; install p7zip-full or 7-Zip.")  # surface clearly
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"7z extraction failed: {e.stderr.decode('utf-8', 'ignore') or e}") from e

        for f in sorted(out_dir.rglob("*")):
            if f.is_file():
                rel = str(f.relative_to(out_dir))
                results.append((rel, f.read_bytes()))
    return results

def _external_rar_list_to_bytes(archive_path: Path) -> List[Tuple[str, bytes]]:
    """
    Try external 'unrar x' (or 'bsdtar -xf') into a temp dir, read back bytes.
    """
    results: List[Tuple[str, bytes]] = []
    with TemporaryDirectory() as td:
        out_dir = Path(td) / "out"
        out_dir.mkdir(parents=True, exist_ok=True)

        # Prefer unrar
        try:
            run = subprocess.run(
                ["unrar", "x", "-y", "-idq", str(archive_path), str(out_dir)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True
            )
        except FileNotFoundError:
            # Fallback to bsdtar
            try:
                run = subprocess.run(
                    ["bsdtar", "-xf", str(archive_path), "-C", str(out_dir)],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True
                )
            except FileNotFoundError:
                raise RuntimeError("Neither 'unrar' nor 'bsdtar' found in PATH.")  # surface clearly
            except subprocess.CalledProcessError as e:
                raise RuntimeError(f"bsdtar failed: {e.stderr.decode('utf-8', 'ignore') or e}") from e
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"unrar failed: {e.stderr.decode('utf-8', 'ignore') or e}") from e

        for f in sorted(out_dir.rglob("*")):
            if f.is_file():
                rel = str(f.relative_to(out_dir))
                results.append((rel, f.read_bytes()))
    return results


def midpoint_trim(text: str, fallback_frac: float = 0.10) -> str:
    """
    Keep center block between the latest 'gutenberg' at/before midpoint and the
    earliest 'gutenberg' after midpoint. If not found on both sides, trim 10%
    off both ends as a fallback.
    """
    if not text:
        return text
    L = len(text)
    mid = L // 2
    matches = list(GUTEN_RE.finditer(text))
    if matches:
        pre = None
        for m in matches:
            if m.end() <= mid:
                pre = m
            else:
                break
        post = None
        for m in matches:
            if m.start() >= mid:
                post = m
                break
        if pre is not None and post is not None and pre.end() < post.start():
            start = pre.end()
            end = post.start()
            if start < end:
                return text[start:end]
    # Fallback: cut 10% from both ends
    cut = int(L * fallback_frac)
    if cut * 2 >= L:
        return text
    return text[cut:L - cut]

def tokenize(text: str) -> List[str]:
    toks = [t.strip("'").lower() for t in TOKEN_RE.findall(text)]
    toks = [t for t in toks if t and t not in STOP_WORDS]
    return toks

def ngrams(seq: List[str], n: int) -> List[Tuple[str, ...]]:
    return [tuple(seq[i:i+n]) for i in range(len(seq) - n + 1)]

# ── HTML → text helper with explicit newline policy ───────────────────────────

_BLOCK_TAGS = {
    "address","article","aside","blockquote","canvas","dd","div","dl","dt",
    "fieldset","figcaption","figure","footer","form","h1","h2","h3","h4","h5","h6",
    "header","hr","li","main","nav","noscript","ol","output","p","pre","section",
    "table","tfoot","thead","tbody","tr","td","th","ul","video"
}

def _html_bytes_to_text(html_bytes: bytes, lxml_html) -> str:
    """
    Parse HTML and insert newlines after block-level elements and <br>.
    Returns a string with \n and \n\n preserved appropriately.
    """
    try:
        doc = lxml_html.fromstring(html_bytes)
    except Exception:
        # Best-effort fallback: decode as text
        return _decode_bytes(html_bytes)

    for el in doc.iter():
        if not isinstance(el.tag, str):
            continue
        tag = el.tag.lower()

        if tag == "br":
            el.tail = ("\n" + (el.tail or ""))
        elif tag in _BLOCK_TAGS:
            # Ensure a blank line after blocks (paragraph separation)
            el.tail = ("\n\n" + (el.tail or ""))

    text = doc.text_content()

    # Normalize whitespace a bit without destroying intentional paragraphing
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)            # strip trailing spaces before newline
    text = re.sub(r"\n{3,}", "\n\n", text)            # collapse >=3 blank lines → 2
    text = re.sub(r"[ \t]{2,}", " ", text)            # collapse long runs of spaces
    return text.strip()


def normalize_quotes(text: str) -> str:
    """
    Map curly / exotic quotes and apostrophes to plain ASCII ' and ".
    """
    mapping = {
        ord("\u2018"): "'",  # ‘
        ord("\u2019"): "'",  # ’
        ord("\u201B"): "'",  # ‛
        ord("\u201A"): "'",  # ‚ (low-9 single)
        ord("\u2032"): "'",  # ′ prime
        ord("\u02BC"): "'",  # ʼ modifier letter apostrophe
        ord("\uFF07"): "'",  # ＇ fullwidth apostrophe
        ord("\u0060"): "'",  # ` backtick → apostrophe (closer to intent for prose)

        ord("\u201C"): '"',  # “
        ord("\u201D"): '"',  # ”
        ord("\u201E"): '"',  # „ (low-9 double)
        ord("\u201F"): '"',  # ‟
        ord("\u2033"): '"',  # ″ double prime
        ord("\u00AB"): '"',  # «
        ord("\u00BB"): '"',  # »
        ord("\uFF02"): '"',  # ＂ fullwidth quotation mark
    }
    return text.translate(mapping)

def _postprocess_text(text: str, *, trim: bool, normalize: bool, trim_frac: float | None = None) -> str:
    if normalize:
        text = normalize_quotes(text)
    if trim:
        text = midpoint_trim(text, fallback_frac=(0.10 if trim_frac is None else float(trim_frac)))
    return text



# ── Bytes→text leaf extractors ────────────────────────────────────────────────

def _leaf_txt(name: str, data: bytes, *, trim: bool = True, normalize: bool = True, trim_frac: float | None = None) -> List[Tuple[str, str]]:
    text = _decode_bytes(data)
    text = _postprocess_text(text, trim=trim, normalize=normalize, trim_frac=trim_frac)
    return [(_basename_key(Path(name).name), text)]





def _leaf_rtf(name: str, data: bytes, *, trim: bool = True, normalize: bool = True, trim_frac: float | None = None) -> List[Tuple[str, str]]:
    striprtf = _lazy_import("striprtf", "striprtf")
    from striprtf.striprtf import rtf_to_text
    raw = _decode_bytes(data)
    text = rtf_to_text(raw)
    text = _postprocess_text(text, trim=trim, normalize=normalize, trim_frac=trim_frac)
    return [(_basename_key(Path(name).name), text)]



def _leaf_epub(name: str, data: bytes, *, trim: bool = True, normalize: bool = True, trim_frac: float | None = None) -> List[Tuple[str, str]]:

    """
    Extract text from an EPUB payload (bytes). Uses a temp file path for ebooklib,
    respects spine order when present, then postprocesses (normalize quotes, optional trim).
    """
    ebooklib_mod = _lazy_import("ebooklib", "ebooklib")
    lxml_html = _lazy_import("lxml.html", "lxml")
    from ebooklib import epub as epubmod

    # Some ebooklib builds expect a filesystem path; write to temp file.
    with TemporaryDirectory() as td:
        tmp = Path(td) / "book.epub"
        tmp.write_bytes(data)
        book = epubmod.read_epub(str(tmp))

    # ITEM_DOCUMENT constant is defined on the top-level ebooklib module
    ITEM_DOCUMENT = getattr(ebooklib_mod, "ITEM_DOCUMENT", 9)  # 9 is the known value upstream

    # Collect all document items and index by id for spine ordering
    id_to_item = {it.get_id(): it for it in book.get_items_of_type(ITEM_DOCUMENT)}
    chunks: List[str] = []

    # Respect spine if present; otherwise, fall back to all document items
    spine = getattr(book, "spine", None)
    if spine:
        for entry in spine:
            idref = None
            # Typical spine entry is a tuple like ('idref', {'idref': 'chap1'})
            if isinstance(entry, tuple):
                if len(entry) > 1 and isinstance(entry[1], dict):
                    idref = entry[1].get("idref")
                elif len(entry) > 0 and isinstance(entry[0], str):
                    # some variants store just the idref name at index 0
                    idref = entry[0]
            elif isinstance(entry, dict):
                idref = entry.get("idref")
            elif isinstance(entry, str):
                idref = entry

            if not idref:
                continue

            it = id_to_item.get(idref)
            if not it:
                continue
            try:
                html_bytes = it.get_content()
                chunks.append(_html_bytes_to_text(html_bytes, lxml_html))

            except Exception:
                continue
    else:
        # Fallback: all document items
        for it in id_to_item.values():
            try:
                html_bytes = it.get_content()
                chunks.append(_html_bytes_to_text(html_bytes, lxml_html))

            except Exception:
                continue

    if not chunks:
        return []
    text = "\n\n".join(chunks)
    text = _postprocess_text(text, trim=trim, normalize=normalize, trim_frac=trim_frac)

    return [(_basename_key(Path(name).name), text)]


def _leaf_mobi(name: str, data: bytes, *, trim: bool = True, normalize: bool = True) -> List[Tuple[str, str]]:
    """
    Unpack MOBI via PyPI 'mobi' → pick EPUB/HTML/PDF → extract plain text.
    Proper usage per docs: tempdir, outpath = mobi.extract("file.mobi")
    Adds debug:
      - PROCESS_TEXT_DEBUG=1 → verbose logs + tree listing of outputs
      - MOBI_KEEP_TMP=1      → do NOT delete tempdir (prints path)
      - MOBI_STRICT=1 (default) → raise if no usable candidates found
    """
    mobi = _lazy_import("mobi", "mobi")
    lxml_html = _lazy_import("lxml.html", "lxml")
    from tempfile import TemporaryDirectory

    out: List[Tuple[str, str]] = []

    def _choose_candidate(root: Path, out_fs: Path) -> Tuple[Path, str]:
        """
        Return (path, kind) where kind ∈ {"epub","html","pdf"} based on priority.
        If out_fs is a file, test it first; if directory, search recursively.
        """
        # 1) If file, try it
        if out_fs.is_file():
            ext = out_fs.suffix.lower()
            if ext == ".epub":
                return out_fs, "epub"
            if ext in (".html", ".xhtml", ".htm"):
                return out_fs, "html"
            if ext == ".pdf":
                return out_fs, "pdf"

        # 2) Directory scan, priority order
        if out_fs.is_dir():
            for globpat, kind in (("**/*.epub", "epub"),
                                  ("**/*.xhtml", "html"),
                                  ("**/*.html", "html"),
                                  ("**/*.htm",  "html"),
                                  ("**/*.pdf",  "pdf")):
                hits = sorted(out_fs.glob(globpat))
                if hits:
                    return hits[0], kind  # first stable order

        # 3) Some mobi.extract() variants place the payload next to tempdir
        #    Try scanning the whole temp root as a fallback.
        for globpat, kind in (("**/*.epub", "epub"),
                              ("**/*.xhtml", "html"),
                              ("**/*.html", "html"),
                              ("**/*.htm",  "html"),
                              ("**/*.pdf",  "pdf")):
            hits = sorted(root.glob(globpat))
            if hits:
                return hits[0], kind

        return Path(), ""

    # Write MOBI bytes to a real file; mobi.extract expects a path string
    with TemporaryDirectory() as td_in:
        td_path = Path(td_in)
        in_path = td_path / "in.mobi"
        in_path.write_bytes(data)

        _debug(f"MOBI: starting extract for {name} at {in_path}")

        # Call mobi.extract() exactly per upstream usage
        try:
            tempdir_str, outpath_str = mobi.extract(str(in_path))
        except Exception as e:
            _debug(f"MOBI: mobi.extract raised: {e!r}")
            raise

        # Normalize to Paths
        tempdir = Path(tempdir_str) if isinstance(tempdir_str, str) else Path(str(tempdir_str))
        out_fs  = Path(outpath_str) if isinstance(outpath_str, str) else Path(str(outpath_str))

        # Some implementations may return file:// URLs; normalize them
        if str(out_fs).startswith("file://"):
            out_fs = Path(urllib.parse.urlparse(str(out_fs)).path)

        _debug(f"MOBI: tempdir={tempdir}  outpath={out_fs}")

        # Optional listing for debugging
        if DEBUG_PT:
            # List both the reported outpath and the tempdir, since payloads can land in either
            if out_fs.exists():
                base = out_fs if out_fs.is_dir() else out_fs.parent
                _debug("MOBI: outpath tree:\n" + _ls_tree(base))
            if tempdir.exists():
                _debug("MOBI: tempdir tree:\n" + _ls_tree(tempdir))

        # Choose a candidate (EPUB > HTML > PDF)
        chosen, kind = _choose_candidate(tempdir, out_fs)

        if not chosen or not kind:
            msg = (f"MOBI: no usable extracted payload for {name}. "
                   f"outpath={out_fs}  tempdir={tempdir}")
            if DEBUG_PT:
                msg += "\n(Hint: set MOBI_KEEP_TMP=1 to preserve tempdir for manual inspection)"
            if MOBI_STRICT:
                # Keep tempdir if requested
                if MOBI_KEEP_TMP and tempdir.exists():
                    _debug(f"MOBI_KEEP_TMP=1 — preserving tempdir at: {tempdir}")
                    # prevent cleanup by exiting the context with early return/raise
                    # by moving the directory out to a stable parent next to td_path
                    preserved = tempdir.parent / (tempdir.name + "_KEPT")
                    try:
                        if preserved.exists():
                            shutil.rmtree(preserved, ignore_errors=True)
                        shutil.move(str(tempdir), str(preserved))
                        msg += f"\nPreserved at: {preserved}"
                    except Exception as e:
                        msg += f"\n(Preserve failed: {e})"
                raise RuntimeError(msg)
            # Non-strict mode → just return []
            if MOBI_KEEP_TMP and tempdir.exists():
                _debug(f"MOBI_KEEP_TMP=1 — preserving tempdir at: {tempdir}")
                preserved = tempdir.parent / (tempdir.name + "_KEPT")
                try:
                    if preserved.exists():
                        shutil.rmtree(preserved, ignore_errors=True)
                    shutil.move(str(tempdir), str(preserved))
                    _debug(f"Preserved at: {preserved}")
                except Exception as e:
                    _debug(f"(Preserve failed: {e})")
            return out

        _debug(f"MOBI: chosen={chosen} kind={kind}")

        # Parse chosen payload
        try:
            blob = chosen.read_bytes()
            if kind == "epub":
                out.extend(_leaf_epub(name, blob, trim=trim, normalize=normalize, trim_frac=trim_frac))

            elif kind == "html":
                try:
                    text = _html_bytes_to_text(blob, lxml_html)
                    text = _postprocess_text(text, trim=trim, normalize=normalize, trim_frac=trim_frac)

                    out.append((_basename_key(Path(name).name), text))

                except Exception as e:
                    _debug(f"MOBI: HTML parse failed: {e!r}")
            elif kind == "pdf":
                try:
                    from pdfminer.high_level import extract_text
                    text = extract_text(BytesIO(blob)) or ""
                    if text:
                        text = _postprocess_text(text, trim=trim, normalize=normalize, trim_frac=trim_frac)

                        out.append((_basename_key(Path(name).name), text))
                except Exception as e:
                    _debug(f"MOBI: PDF parse failed (pdfminer?): {e!r}")
        finally:
            # Honor keep-tmp request
            if MOBI_KEEP_TMP and tempdir.exists():
                _debug(f"MOBI_KEEP_TMP=1 — preserving tempdir at: {tempdir}")
                preserved = tempdir.parent / (tempdir.name + "_KEPT")
                try:
                    if preserved.exists():
                        shutil.rmtree(preserved, ignore_errors=True)
                    shutil.move(str(tempdir), str(preserved))
                    _debug(f"Preserved at: {preserved}")
                except Exception as e:
                    _debug(f"(Preserve failed: {e})")
            # else: TemporaryDirectory context will clean up

    return out


# Map leaf extensions → handler (single source of truth)
_LEAF_HANDLERS = {
    ".txt":  _leaf_txt,
    ".rtf":  _leaf_rtf,
    ".epub": _leaf_epub,
    ".mobi": _leaf_mobi,
}

# ── Recursive member extractor (bytes in → [(base, text)] out) ────────────────

def extract_items_from_member(name: str, data: bytes, depth: int = 0, *, trim: bool = True, normalize: bool = True, trim_frac: float | None = None) -> List[Tuple[str, str]]:

    """
    Recursively extract a single member's bytes by extension.
    Returns a list of (basename_no_ext, plain_text).
    """
    ext = Path(name).suffix.lower()

    # Leaf types
    if ext in _LEAF_HANDLERS:
        return _LEAF_HANDLERS[ext](name, data, trim=trim, normalize=normalize, trim_frac=trim_frac)



    # Recurse into archives
    if ext in ARCHIVE_EXTS and depth < MAX_ARCHIVE_DEPTH:
        out: List[Tuple[str, str]] = []
        if ext == ".zip":
            with zipfile.ZipFile(BytesIO(data), "r") as zf2:
                for info2 in sorted(zf2.infolist(), key=lambda z: z.filename):
                    if info2.is_dir():
                        continue
                    inner_name = info2.filename
                    inner_data = zf2.read(info2)
                    out.extend(extract_items_from_member(inner_name, inner_data, depth + 1, trim=trim, normalize=normalize, trim_frac=trim_frac))

        elif ext == ".rar":
            rarfile = _lazy_import("rarfile", "rarfile")
            out: List[Tuple[str, str]] = []
            # Many RARs need a real file (seekable); write to temp file.
            with TemporaryDirectory() as td:
                tmp = Path(td) / "in.rar"
                tmp.write_bytes(data)
                try:
                    with rarfile.RarFile(str(tmp)) as rf2:
                        for info2 in sorted(rf2.infolist(), key=lambda i: i.filename):
                            if info2.isdir():
                                continue
                            inner_name = info2.filename
                            inner_data = rf2.read(info2)
                            out.extend(extract_items_from_member(inner_name, inner_data, depth + 1, trim=trim, normalize=normalize, trim_frac=trim_frac))

                    return out
                except Exception as e:
                    _debug(f"RAR via rarfile failed ({e!r}); trying external tool…")
                    # External fallback: unrar / bsdtar
                    pairs = _external_rar_list_to_bytes(tmp)
                    for inner_name, inner_data in pairs:
                        out.extend(extract_items_from_member(inner_name, inner_data, depth + 1, trim=trim, normalize=normalize, trim_frac=trim_frac))
                    return out

        elif ext == ".7z":
            out: List[Tuple[str, str]] = []
            # Try external 7z first (most robust).
            with TemporaryDirectory() as td:
                tmp = Path(td) / "in.7z"
                tmp.write_bytes(data)
                try:
                    pairs = _external_7z_list_to_bytes(tmp)  # [(name, bytes)]
                except Exception as ext_err:
                    _debug(f"7z external failed ({ext_err!r}); trying py7zr.readall()…")
                    py7zr = _lazy_import("py7zr", "py7zr")
                    try:
                        with py7zr.SevenZipFile(str(tmp), "r") as z2:
                            blobs = z2.readall()  # dict[name] = BytesIO
                        pairs = [(name, buf.read()) for name, buf in blobs.items()]
                    except Exception as e:
                        raise RuntimeError(f"Unable to extract 7z: {e}") from e

                for inner_name, inner_data in sorted(pairs, key=lambda x: x[0]):
                    out.extend(extract_items_from_member(inner_name, inner_data, depth + 1, trim=trim, normalize=normalize, trim_frac=trim_frac))

            return out


    # Unknown/unsupported
    return []

# ── File-level extractor (Path in → [(base, text)] out) ───────────────────────

def extract_items_from_path(p: Path, *, trim: bool = True, normalize: bool = True, trim_frac: float | None = None) -> List[Tuple[str, str]]:


    """
    Extract ALL supported texts from a file (leaf or archive).
    Returns [(basename_no_ext, plain_text)].
    """
    ext = p.suffix.lower()
    if ext in _LEAF_HANDLERS:
        return _LEAF_HANDLERS[ext](p.name, p.read_bytes(), trim=trim, normalize=normalize, trim_frac=trim_frac)


    if ext in ARCHIVE_EXTS:
        out: List[Tuple[str, str]] = []
        if ext == ".zip":
            with zipfile.ZipFile(p, "r") as zf:
                for info in sorted(zf.infolist(), key=lambda z: z.filename):
                    if info.is_dir():
                        continue
                    out.extend(extract_items_from_member(info.filename, zf.read(info), depth=0, trim=trim, normalize=normalize, trim_frac=trim_frac))

        elif ext == ".rar":
            rarfile = _lazy_import("rarfile", "rarfile")
            out: List[Tuple[str, str]] = []
            try:
                with rarfile.RarFile(str(p)) as rf:
                    for info in sorted(rf.infolist(), key=lambda i: i.filename):
                        if info.isdir():
                            continue
                        out.extend(extract_items_from_member(info.filename, rf.read(info), depth=0, trim=trim, normalize=normalize, trim_frac=trim_frac))

                return out
            except Exception as e:
                _debug(f"RAR via rarfile failed ({e!r}); trying external tool…")
                pairs = _external_rar_list_to_bytes(p)
                for name, data in sorted(pairs, key=lambda x: x[0]):
                    out.extend(extract_items_from_member(name, data, depth=0, trim=trim, normalize=normalize, trim_frac=trim_frac))
                return out

        elif ext == ".7z":
            out: List[Tuple[str, str]] = []
            try:
                pairs = _external_7z_list_to_bytes(p)  # [(name, bytes)]
            except Exception as ext_err:
                _debug(f"7z external failed ({ext_err!r}); trying py7zr.readall()…")
                py7zr = _lazy_import("py7zr", "py7zr")
                try:
                    with py7zr.SevenZipFile(str(p), "r") as z:
                        blobs = z.readall()  # dict[name] = BytesIO
                    pairs = [(name, buf.read()) for name, buf in blobs.items()]
                except Exception as e:
                    raise RuntimeError(f"Unable to extract 7z: {e}") from e

            for name, data in sorted(pairs, key=lambda x: x[0]):
                out.extend(extract_items_from_member(name, data, depth=0, trim=trim, normalize=normalize, trim_frac=trim_frac))

            return out

        return out
    raise RuntimeError(f"Unsupported extension: {ext}")

def process_path(
    path: str,
    claim_basename: Callable[[str], bool],
    *,
    save_enabled: bool = False,
    input_root: Path | str | None = None,
    output_root: Path | str | None = None,
    trim: bool = True,
    trim_frac: float | None = None,
    normalize: bool = True,
):
    """
    Extract plain text from .txt, .zip, .rar, .7z, .mobi, .epub, .rtf
    De-dup by basename (no ext). Skip < 30 KB after extraction.
    Returns: (chars, words, bigrams_counter, trigrams_counter)

    If save_enabled=True, write ONE file per original input to:
        <output_root>/<relative/dir>/<orig_stem>_PROCESSED.txt
    where <relative/dir> is the path under <input_root>.
    """
    p = Path(path)
    extracted = extract_items_from_path(p, trim=trim, normalize=normalize, trim_frac=trim_frac)

    total_chars = 0
    total_words = 0
    bigrams = Counter()
    trigrams = Counter()

    # validate save configuration early
    if save_enabled:
        if input_root is None or output_root is None:
            raise RuntimeError("save_enabled=True requires input_root and output_root.")
        in_root = Path(input_root).resolve()
        out_root = Path(output_root).resolve()
        try:
            rel = p.resolve().relative_to(in_root)  # fail loudly if outside
        except Exception as e:
            raise RuntimeError(f"Input file {p} is outside configured input_root {in_root}") from e
        out_dir = out_root / rel.parent
    else:
        in_root = out_root = out_dir = None  # type: ignore[assignment]

    saved_chunks: List[str] = []

    for (key, text) in extracted:
        if not claim_basename(key):
            continue
        if len(text.encode("utf-8")) < MIN_TEXT_BYTES:
            continue

        tokens = tokenize(text)
        total_chars += len(text)
        total_words += len(tokens)
        bigrams.update(" ".join(ng) for ng in ngrams(tokens, 2))
        trigrams.update(" ".join(ng) for ng in ngrams(tokens, 3))

        if save_enabled:
            saved_chunks.append(text)

    if save_enabled and saved_chunks:
        assert out_dir is not None
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{p.stem}_PROCESSED.txt"
        out_path.write_text("\n\n".join(saved_chunks), encoding="utf-8")

    return total_chars, total_words, bigrams, trigrams




# Local contextlib import (used above in MOBI)
import contextlib  # keep at end to avoid shadowing in tools that scan imports
